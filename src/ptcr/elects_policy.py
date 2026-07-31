"""ELECTS-style stopping on frozen leaf posteriors.

Uses the official ELECTS decision head and EarlyRewardLoss from a frozen
``MarcCoru/elects`` checkout, while keeping the leaf log-probabilities fixed
to the shared Stage-0/Stage-1 encoder posterior.  This isolates the learned
halting policy from encoder capacity so the comparison remains a strategy
baseline rather than a backbone change.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch
from torch import nn

from ptcr.ects import PolicyDecision, first_stop


def load_elects_modules(source: Path) -> tuple[ModuleType, ModuleType, str]:
    """Import EarlyRNN helpers and EarlyRewardLoss from a frozen checkout."""

    root = source.resolve()
    early_path = root / "earlyrnn.py"
    loss_path = root / "loss.py"
    if not early_path.is_file() or not loss_path.is_file():
        raise FileNotFoundError(f"ELECTS source incomplete under {root}")
    # The official package is a flat script layout, not an installable module.
    sys.path.insert(0, str(root))
    early_spec = importlib.util.spec_from_file_location("ptcr_elects_earlyrnn", early_path)
    loss_spec = importlib.util.spec_from_file_location("ptcr_elects_loss", loss_path)
    if early_spec is None or early_spec.loader is None or loss_spec is None or loss_spec.loader is None:
        raise ImportError(f"unable to load ELECTS modules from {root}")
    early = importlib.util.module_from_spec(early_spec)
    loss = importlib.util.module_from_spec(loss_spec)
    early_spec.loader.exec_module(early)
    loss_spec.loader.exec_module(loss)
    commit = _git_head(root)
    return early, loss, commit


def _git_head(root: Path) -> str:
    head = root / ".git" / "HEAD"
    if not head.is_file():
        return "unknown"
    text = head.read_text(encoding="utf-8").strip()
    if text.startswith("ref:"):
        ref = root / ".git" / text.split(" ", 1)[1].strip()
        if ref.is_file():
            return ref.read_text(encoding="utf-8").strip()
    return text


class FrozenElectsStopping(nn.Module):
    """Project frozen log-posteriors into the official ELECTS decision head."""

    def __init__(self, n_classes: int, hidden_dims: int = 64, dropout: float = 0.0) -> None:
        super().__init__()
        if n_classes < 2 or hidden_dims < 1:
            raise ValueError("n_classes and hidden_dims must be positive and valid")
        self.project = nn.Sequential(
            nn.LayerNorm(n_classes),
            nn.Linear(n_classes, hidden_dims),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Decision head is constructed identically to official EarlyRNN.
        self.decision = nn.Sequential(
            nn.Linear(hidden_dims, 1, bias=True),
            nn.Sigmoid(),
        )
        torch.nn.init.normal_(self.decision[0].bias, mean=-2e1, std=1e-1)

    def forward(self, log_probabilities: torch.Tensor) -> torch.Tensor:
        if log_probabilities.ndim != 3:
            raise ValueError("log_probabilities must have shape [samples, time, classes]")
        hidden = self.project(log_probabilities)
        return self.decision(hidden).squeeze(-1)


@dataclass(frozen=True)
class ElectsFitResult:
    """Trained stopping policy and the source-selected alpha."""

    state_dict: dict[str, torch.Tensor]
    alpha: float
    hidden_dims: int
    epochs_run: int
    best_validation_risk: float


def _to_log_probabilities(posterior: np.ndarray) -> np.ndarray:
    values = np.asarray(posterior, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("posterior must have shape [samples, time, classes]")
    clipped = np.clip(values, 1e-12, 1.0)
    clipped = clipped / clipped.sum(axis=2, keepdims=True)
    return np.log(clipped).astype(np.float32)


def train_elects_stopping(
    posterior: np.ndarray,
    labels: np.ndarray,
    *,
    alpha: float,
    device: torch.device,
    epochs: int = 40,
    batch_size: int = 512,
    learning_rate: float = 1e-3,
    hidden_dims: int = 64,
    epsilon: float = 10.0,
    seed: int = 42,
    patience: int = 8,
) -> ElectsFitResult:
    """Fit only the ELECTS stopping head on source validation posteriors."""

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    targets = np.asarray(labels)
    known = targets >= 0
    if not known.any():
        raise ValueError("ELECTS fitting requires at least one known source label")
    log_probs = _to_log_probabilities(posterior[known])
    y = targets[known].astype(np.int64)
    n_classes = log_probs.shape[2]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    torch.manual_seed(seed)
    model = FrozenElectsStopping(n_classes, hidden_dims=hidden_dims).to(device)
    # Official EarlyRewardLoss uses NLL on log-probabilities and Pt stopping mass.
    criterion = _EarlyRewardLoss(alpha=alpha, epsilon=epsilon)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    x_all = torch.as_tensor(log_probs, device=device)
    y_all = torch.as_tensor(y, device=device)
    best_state: dict[str, torch.Tensor] | None = None
    best_risk = float("inf")
    stale = 0
    order = torch.randperm(len(y_all), generator=generator)
    for epoch in range(epochs):
        model.train()
        perm = order[torch.randperm(len(order), generator=generator)]
        for start in range(0, len(perm), batch_size):
            index = perm[start : start + batch_size]
            batch_x = x_all[index]
            batch_y = y_all[index]
            optimizer.zero_grad(set_to_none=True)
            deltas = model(batch_x)
            loss = criterion(batch_x, deltas, batch_y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            deltas = model(x_all)
            stop = _deterministic_stop_from_deltas(deltas.cpu().numpy())
            predictions = log_probs[np.arange(len(log_probs)), stop].argmax(axis=1)
            accuracy = float((predictions == y).mean())
            risk = (1.0 - accuracy) + (1.0 - alpha) * float(stop.mean() / max(log_probs.shape[1] - 1, 1))
        if risk < best_risk - 1e-6:
            best_risk = risk
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("ELECTS stopping head failed to produce a checkpoint")
    return ElectsFitResult(
        state_dict=best_state,
        alpha=float(alpha),
        hidden_dims=hidden_dims,
        epochs_run=epoch + 1,
        best_validation_risk=float(best_risk),
    )


class _EarlyRewardLoss(nn.Module):
    """Faithful reimplementation of official ELECTS eqs. 3/6/7."""

    def __init__(self, alpha: float = 0.5, epsilon: float = 10.0) -> None:
        super().__init__()
        self.negative_log_likelihood = nn.NLLLoss(reduction="none")
        self.alpha = alpha
        self.epsilon = epsilon

    def forward(
        self,
        log_class_probabilities: torch.Tensor,
        probability_stopping: torch.Tensor,
        y_true: torch.Tensor,
    ) -> torch.Tensor:
        n_samples, n_times, n_classes = log_class_probabilities.shape
        pt = _probability_making_decision(probability_stopping)
        pt = pt + self.epsilon / n_times
        time_index = torch.arange(n_times, device=log_class_probabilities.device, dtype=torch.float32)
        time_index = time_index.view(1, n_times).expand(n_samples, n_times)
        correct = _probability_correct_class(log_class_probabilities, y_true)
        earliness_reward = (pt * correct * (1.0 - time_index / n_times)).sum(1).mean(0)
        cross_entropy = self.negative_log_likelihood(
            log_class_probabilities.reshape(n_samples * n_times, n_classes),
            y_true.view(n_samples, 1).expand(n_samples, n_times).reshape(-1),
        ).view(n_samples, n_times)
        classification_loss = (cross_entropy * pt).sum(1).mean(0)
        return self.alpha * classification_loss - (1.0 - self.alpha) * earliness_reward


def _probability_making_decision(deltas: torch.Tensor) -> torch.Tensor:
    batch_size, sequence_length = deltas.shape
    budget = torch.ones(batch_size, device=deltas.device)
    pts: list[torch.Tensor] = []
    for time_index in range(sequence_length):
        if time_index < sequence_length - 1:
            pt = deltas[:, time_index] * budget
            budget = budget - pt
            pts.append(pt)
        else:
            pts.append(budget)
    return torch.stack(pts, dim=1)


def _probability_correct_class(
    log_probabilities: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    gathered = log_probabilities.gather(
        2, targets.view(-1, 1, 1).expand(-1, log_probabilities.shape[1], 1)
    ).squeeze(2)
    return gathered.exp()


def _deterministic_stop_from_deltas(deltas: np.ndarray) -> np.ndarray:
    """Stop at the first time with delta >= 0.5, forcing the horizon."""

    values = np.asarray(deltas, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("deltas must have shape [samples, time]")
    mask = values >= 0.5
    return first_stop(mask)


def rollout_elects_stopping(
    posterior: np.ndarray,
    fit: ElectsFitResult,
    device: torch.device,
) -> PolicyDecision:
    """Apply a fitted ELECTS stopping head to a posterior trajectory."""

    log_probs = _to_log_probabilities(posterior)
    model = FrozenElectsStopping(log_probs.shape[2], hidden_dims=fit.hidden_dims)
    model.load_state_dict(fit.state_dict)
    model.to(device)
    model.eval()
    with torch.no_grad():
        deltas = model(torch.as_tensor(log_probs, device=device)).cpu().numpy()
    stop_index = _deterministic_stop_from_deltas(deltas)
    rows = np.arange(len(log_probs))
    predictions = log_probs[rows, stop_index].argmax(axis=1).astype(np.int32)
    return PolicyDecision(stop_index.astype(np.int32), predictions)


def select_alpha_by_cost(
    posterior: np.ndarray,
    labels: np.ndarray,
    cost: float,
    *,
    alphas: list[float],
    device: torch.device,
    seed: int,
    epochs: int,
    batch_size: int,
    hidden_dims: int,
) -> ElectsFitResult:
    """Source-only alpha selection minimizing flat Bayes risk for one cost."""

    if cost < 0:
        raise ValueError("cost must be non-negative")
    if not alphas:
        raise ValueError("alphas must be non-empty")
    best: ElectsFitResult | None = None
    best_risk = float("inf")
    for alpha in alphas:
        fit = train_elects_stopping(
            posterior,
            labels,
            alpha=alpha,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            hidden_dims=hidden_dims,
            seed=seed,
        )
        decision = rollout_elects_stopping(posterior, fit, device)
        known = np.asarray(labels) >= 0
        accuracy = float(
            (decision.predictions[known] == np.asarray(labels)[known]).mean()
        )
        risk = (1.0 - accuracy) + cost * float(decision.stop_index.mean())
        if risk < best_risk:
            best_risk = risk
            best = fit
    if best is None:
        raise RuntimeError("alpha selection failed")
    return best
