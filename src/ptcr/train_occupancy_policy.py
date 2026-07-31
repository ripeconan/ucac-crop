"""Monotone-publish occupancy policy.

v1 (settle = K repeated one-edge transitions) collapsed to ROOT: the K-fold
transition chain vanishes gradients and the policy gets stuck at the info=0
ROOT absorbing state (AUCST=0). v2 replaces it with monotone-publish:

  * per cutoff, the policy scores EVERY node from h_t (h_t + node_emb + mass);
  * the occupancy is masked to the subtree reachable from q_{t-1}
    (reach[v] = sum_u q_{t-1}[u] * 1[u is ancestor-or-self of v]);
  * q_t = softmax(logits + log reach), a single differentiable step.

This preserves irreversible hold-or-descend semantics and a multi-level jump
in one cutoff matching HSC) without K-fold gradient vanishing. soft AUCST uses
the SAME trapezoid formula as the hard evaluator. Risk is equal-weight per
cutoff (formal wrong-branch evaluator). Deployment risk is a descend bias
subtracted as bias*info (deeper nodes discouraged as bias grows).

CatCrops transformer + FlatLabelTree confusion tree. --freeze-encoder for E0
(frozen baseline) vs Ejoint (decision-aware joint fine-tune).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ptcr.catcrops_data import (
    PADDING_DAY,
    PackedCatCropsDataset,
    build_catcrops_protocol,
    collate_catcrops_sequences,
)
from ptcr.confusion_tree import build_confusion_tree, load_tree_artifact
from ptcr.models import _date_features, build_leaf_model
from ptcr.tseg import (
    hierarchical_trajectory_metrics,
    monotone_project_tree,
    same_tree_hsc_climbing,
)

MONTH_ENDS = (30, 58, 89, 119, 150, 180, 211, 242, 272, 303, 333, 364)
RISK_TARGET = 0.10


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _autocast(device: torch.device) -> Any:
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


class TransformerFeatureExtractor(nn.Module):
    """Reuse a TemporalTransformer's components to emit the CLS feature."""

    def __init__(self, leaf_model: nn.Module) -> None:
        super().__init__()
        self.m = leaf_model
        for p in self.m.parameters():
            p.requires_grad_(False)

    def forward(self, data: torch.Tensor, dates: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        m = self.m
        tokens = m.input_projection(m.input_norm(data))
        tokens = tokens + _date_features(m.date_embedding, m.date_encoding, dates, valid)
        cls = m.cls_token.expand(data.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        padding_mask = torch.cat(
            [torch.zeros((data.shape[0], 1), dtype=torch.bool, device=data.device), ~valid], dim=1
        )
        encoded = m.encoder(tokens, src_key_padding_mask=padding_mask)
        return encoded[:, 0]


class OccupancyPolicy(nn.Module):
    """Monotone-publish occupancy over the tree.

    Per cutoff the policy scores every node from h_t; q_t is the softmax of
    those scores restricted to the subtree reachable from q_{t-1}. This is a
    single differentiable step (no K-fold transition), supports multi-level
    jumps, and structurally guarantees irreversible hold-or-descend.
    """

    def __init__(self, hierarchy, d_model: int, d_hidden: int = 128) -> None:
        super().__init__()
        parent = np.asarray(hierarchy.parent, dtype=np.int64)
        self.V = len(parent)
        # is_ancestor_or_self[u, v] = u is an ancestor of v or u == v.
        is_anc = np.eye(self.V, dtype=bool)
        for v in range(self.V):
            cur = v
            while cur > 0:
                cur = int(parent[cur])
                is_anc[cur, v] = True
        self.register_buffer("subtree_mask", torch.from_numpy(is_anc.astype(np.float32)))
        self.register_buffer(
            "descendants", torch.from_numpy(np.asarray(hierarchy.descendants, dtype=np.float32))
        )
        self.register_buffer(
            "info", torch.from_numpy(np.asarray(hierarchy.information_coverage, dtype=np.float32))
        )
        self.d_model = d_model
        self.node_emb = nn.Embedding(self.V, d_hidden)
        self.publish_net = nn.Sequential(
            nn.Linear(d_model + d_hidden + 2, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, 1),
        )
        self.descend_bias = nn.Parameter(torch.zeros(1))
        n_classes = int(np.asarray(hierarchy.descendants).shape[1])
        self.leaf_head = nn.Linear(d_model, n_classes)

    def posterior(
        self,
        h_t: torch.Tensor,
        posterior_temperature: float = 1.0,
        posterior_logit_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not math.isfinite(posterior_temperature) or posterior_temperature <= 0:
            raise ValueError("posterior_temperature must be finite and positive")
        logits = self.leaf_head(h_t).float() / posterior_temperature
        if posterior_logit_bias is not None:
            if posterior_logit_bias.shape != (logits.shape[1],):
                raise ValueError("posterior logit bias shape differs from class count")
            logits = logits + posterior_logit_bias[None, :]
        return torch.softmax(logits, dim=1)

    def publish_logits(
        self,
        h_t: torch.Tensor,
        posterior_temperature: float = 1.0,
        posterior_logit_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n = h_t.shape[0]
        posterior = self.posterior(
            h_t,
            posterior_temperature=posterior_temperature,
            posterior_logit_bias=posterior_logit_bias,
        )  # [N, C]
        mass = posterior @ self.descendants.T  # [N, V]
        # is v on the predicted (argmax) leaf's ancestor path? This is the
        # signal HSC climbing actually uses (descend along the argmax path to
        # the deepest mass>=theta node); without it the policy cannot tell
        # WHICH deep node is worth publishing and plateaus far below HSC.
        argmax_leaf = posterior.argmax(dim=1)  # [N]
        is_on_path = self.descendants[:, argmax_leaf].T  # [N, V]
        path_input = is_on_path.unsqueeze(-1)
        mass_input = mass.unsqueeze(-1)
        node = self.node_emb.weight.unsqueeze(0).expand(n, -1, -1)
        rep = h_t.unsqueeze(1).expand(-1, self.V, -1)
        x = torch.cat([rep, node, mass_input, path_input], dim=-1)
        return self.publish_net(x).squeeze(-1)  # [N, V]

    def rollout(
        self,
        feature_fn,
        data,
        dates,
        labels,
        temperature: float,
        descend_bias: float,
        posterior_temperature: float = 1.0,
        posterior_logit_bias: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        n = data.shape[0]
        device = data.device
        q = torch.zeros(n, self.V, device=device)
        q[:, 0] = 1.0  # root
        cutoff_days = MONTH_ENDS
        info = self.info
        correct_vy = self.descendants[:, labels].T  # [N, V]
        soft_risk_sum = torch.zeros(n, device=device)
        leaf_ce = torch.zeros(n, device=device)
        correct_info_seq: list[torch.Tensor] = []
        posterior_seq: list[torch.Tensor] = []
        raw_logits_seq: list[torch.Tensor] = []
        for t, cutoff in enumerate(cutoff_days):
            valid = dates.ne(PADDING_DAY) & dates.le(cutoff)
            h_t = feature_fn(data, dates, valid)
            posterior = self.posterior(h_t, posterior_temperature, posterior_logit_bias)
            raw_logits = self.publish_logits(h_t, posterior_temperature, posterior_logit_bias)
            logits = raw_logits / max(temperature, 1e-3)
            if descend_bias != 0.0:
                logits = logits - descend_bias * info[None, :]  # discourage deep nodes
            reach = q @ self.subtree_mask  # [N, V]: reach[v] = mass whose subtree contains v
            logits = logits + torch.log(reach.clamp_min(1e-12))
            q = torch.softmax(logits.float(), dim=1)
            correct_info_t = (q * correct_vy * info[None, :]).sum(1)
            wrong_t = (q * (1.0 - correct_vy)).sum(1)
            correct_info_seq.append(correct_info_t)
            soft_risk_sum = soft_risk_sum + wrong_t
            leaf_logits = self.leaf_head(h_t)
            leaf_ce = leaf_ce + nn.functional.cross_entropy(leaf_logits, labels, reduction="none")
            posterior_seq.append(posterior.detach())
            raw_logits_seq.append(raw_logits)
        x_w = torch.tensor(
            np.diff(np.array([0, *cutoff_days], dtype=np.float64)).astype(np.float32),
            device=device,
        )
        seq = torch.stack(correct_info_seq, dim=1)
        soft_aucst = torch.zeros(n, device=device)
        prev = torch.zeros(n, device=device)
        for t in range(len(cutoff_days)):
            soft_aucst = soft_aucst + x_w[t] * (prev + seq[:, t]) * 0.5
            prev = seq[:, t]
        soft_aucst = soft_aucst / float(cutoff_days[-1])
        soft_risk = soft_risk_sum / len(cutoff_days)
        leaf_ce = leaf_ce / len(cutoff_days)
        return {
            "soft_aucst": soft_aucst,
            "soft_risk": soft_risk,
            "leaf_ce": leaf_ce,
            "posterior_seq": posterior_seq,
            "raw_logits_seq": raw_logits_seq,
        }

    def hard_trajectory(
        self,
        feature_fn,
        data,
        dates,
        descend_bias: float,
        posterior_temperature: float = 1.0,
        posterior_logit_bias: torch.Tensor | None = None,
    ) -> np.ndarray:
        n = data.shape[0]
        device = data.device
        node = torch.zeros(n, dtype=torch.long, device=device)
        traj = np.empty((n, len(MONTH_ENDS)), dtype=np.int32)
        eye = torch.eye(self.V, device=device)
        with torch.no_grad():
            for t, cutoff in enumerate(MONTH_ENDS):
                valid = dates.ne(PADDING_DAY) & dates.le(cutoff)
                h_t = feature_fn(data, dates, valid)
                logits = self.publish_logits(h_t, posterior_temperature, posterior_logit_bias)
                if descend_bias != 0.0:
                    logits = logits - descend_bias * self.info[None, :]
                reach = eye[node] @ self.subtree_mask  # [N, V]: subtree of current node
                logits = logits.masked_fill(reach < 0.5, torch.finfo(logits.dtype).min)
                node = logits.argmax(1)
                traj[:, t] = node.cpu().numpy()
        return traj


def _trajectory_aucst(
    hierarchy, traj: np.ndarray, labels: np.ndarray
) -> tuple[float, float, float]:
    desc = np.asarray(hierarchy.descendants)
    info = np.asarray(hierarchy.information_coverage)
    correct_specificity = []
    wrongs = []
    for t in range(traj.shape[1]):
        sel = traj[:, t]
        correct = desc[sel, labels]
        score = float((correct * info[sel]).mean())
        correct_specificity.append(score)
        wrongs.append(float((1 - correct).mean()))
    x = np.array([0, *MONTH_ENDS], dtype=np.float64)
    y = np.array([0.0, *correct_specificity], dtype=np.float64)
    aucst = float(np.trapezoid(y, x) / x[-1])
    mean_wrong = float(np.mean(wrongs))
    mean_final_info = float((desc[traj[:, -1], labels] * info[traj[:, -1]]).mean())
    return aucst, mean_wrong, mean_final_info


@torch.no_grad()
def _encoder_posterior(leaf_model, loader, num_classes, device):
    posts = []
    labels_acc = []
    leaf_model.eval()
    for data, dates, lbl in loader:
        data = data.to(device, non_blocking=True)
        dates = dates.to(device, non_blocking=True)
        per_cutoff = []
        for cutoff in MONTH_ENDS:
            valid = dates.ne(PADDING_DAY) & dates.le(cutoff)
            with _autocast(device):
                logits = leaf_model(data, dates, valid)
            per_cutoff.append(torch.softmax(logits.float(), dim=1))
        posts.append(torch.stack(per_cutoff, dim=1).cpu().numpy())
        labels_acc.append(lbl.numpy())
    return np.concatenate(posts, axis=0), np.concatenate(labels_acc, axis=0)


def _load_common_tree_posterior(logits_dirs: list[Path], protocol) -> tuple[np.ndarray, np.ndarray]:
    """Average source-validation logits from aligned frozen backbone caches."""

    if not logits_dirs:
        raise ValueError("at least one tree logits directory is required")
    mean_logits: np.ndarray | None = None
    labels: np.ndarray | None = None
    for directory in logits_dirs:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if tuple(int(value) for value in metadata["classes"]) != tuple(protocol.classes):
            raise ValueError(f"tree logits class order differs: {directory}")
        cached_indices = np.load(directory / "validation_indices.npy")
        if not np.array_equal(cached_indices, protocol.validation_indices):
            raise ValueError(f"tree logits validation split differs: {directory}")
        cached_labels = np.load(directory / "validation_labels.npy").astype(np.int64)
        if labels is None:
            labels = cached_labels
        elif not np.array_equal(labels, cached_labels):
            raise ValueError(f"tree logits validation labels differ: {directory}")
        logits = np.load(directory / "validation_logits.npy", mmap_mode="r")
        if mean_logits is None:
            mean_logits = np.zeros(logits.shape, dtype=np.float32)
        elif logits.shape != mean_logits.shape:
            raise ValueError(f"tree logits shapes differ: {directory}")
        mean_logits += np.asarray(logits, dtype=np.float32) / len(logits_dirs)
    if mean_logits is None or labels is None:
        raise RuntimeError("failed to load common-tree posterior")
    shifted = mean_logits - mean_logits.max(axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    posterior = exponent / exponent.sum(axis=-1, keepdims=True)
    return posterior, labels


def _apply_posterior_transform(
    posterior: np.ndarray, temperature: float, logit_bias: np.ndarray
) -> np.ndarray:
    values = np.log(np.clip(np.asarray(posterior, dtype=np.float32), 1e-12, 1.0))
    values = values / np.float32(temperature) + np.asarray(logit_bias, dtype=np.float32)
    values -= values.max(axis=-1, keepdims=True)
    exponent = np.exp(values)
    return exponent / exponent.sum(axis=-1, keepdims=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--tree-logits-dir",
        action="append",
        type=Path,
        default=[],
        help=(
            "Optional aligned source-validation logit cache; repeat to build one "
            "common tree from mean logits while retaining the run's own posterior"
        ),
    )
    parser.add_argument(
        "--tree-artifact",
        type=Path,
        help="Frozen target-adaptation hierarchy and posterior transform artifact",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history", choices=["current_year", "two_year"], default="current_year")
    parser.add_argument(
        "--target-mode", choices=["all", "exclude_same_id"], default="exclude_same_id"
    )
    parser.add_argument("--features", choices=["s2", "s2_cp"], default="s2")
    parser.add_argument("--model", choices=["transformer", "tempcnn", "gru"], default="transformer")
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--encoder-learning-rate", type=float, default=3e-5)
    parser.add_argument("--policy-learning-rate", type=float, default=3e-4)
    parser.add_argument("--ce-weight", type=float, default=0.3)
    parser.add_argument("--rho-train", type=float, default=0.08)
    parser.add_argument("--lambda-init", type=float, default=1.0)
    parser.add_argument("--lambda-lr", type=float, default=0.05)
    parser.add_argument("--temp-start", type=float, default=1.0)
    parser.add_argument("--temp-end", type=float, default=0.3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--imitation-epochs",
        type=int,
        default=0,
        help="First N epochs: HSC imitation (CE vs HSC climbing teacher, fixed posterior+theta); "
        "remaining: decision loss (-AUCST+risk). Imitation must reach HSC AUCST, then decision "
        "fine-tune tests if it can EXCEED HSC.",
    )
    args = parser.parse_args()

    if args.tree_artifact is not None and args.tree_logits_dir:
        raise ValueError("tree-artifact and tree-logits-dir are mutually exclusive")

    _seed_everything(args.seed)
    device = torch.device(args.device)
    protocol = build_catcrops_protocol(
        args.packed_root, validation_fraction=0.2, seed=42, target_mode=args.target_mode
    )
    datasets = {
        split: PackedCatCropsDataset(
            args.packed_root,
            getattr(protocol, f"{split.replace('target_test', 'test')}_indices"),
            protocol.classes,
            history=args.history,
            features=args.features,
        )
        for split in ("train", "validation", "target_test")
    }
    common = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
        "collate_fn": collate_catcrops_sequences,
    }
    loaders = {k: DataLoader(v, shuffle=(k == "train"), **common) for k, v in datasets.items()}

    input_channels = 10 if args.features == "s2" else 11
    leaf_model = build_leaf_model(
        args.model,
        input_channels,
        len(protocol.classes),
        args.d_model,
        args.layers,
        args.heads,
        args.feedforward,
        args.dropout,
        5,
        "fourier",
    ).to(device)
    ckpt = torch.load(args.baseline_checkpoint, map_location=device, weights_only=True)
    leaf_model.load_state_dict(ckpt["model"])
    extractor = TransformerFeatureExtractor(leaf_model).to(device)

    val_post, val_tree_labels = _encoder_posterior(
        leaf_model, loaders["validation"], len(protocol.classes), device
    )
    adaptation_metadata: dict[str, Any] | None = None
    posterior_temperature = 1.0
    posterior_logit_bias_np = np.zeros(len(protocol.classes), dtype=np.float32)
    if args.tree_artifact is not None:
        hierarchy, adaptation_metadata = load_tree_artifact(args.tree_artifact)
        if hierarchy.n_classes != len(protocol.classes):
            raise ValueError("tree artifact class count differs from protocol")
        if adaptation_metadata["source_checkpoint_sha256"] != _file_sha256(
            args.baseline_checkpoint
        ):
            raise ValueError("tree artifact was fitted to a different backbone checkpoint")
        posterior_temperature = float(adaptation_metadata["temperature"])
        posterior_logit_bias_np = np.asarray(adaptation_metadata["logit_bias"], dtype=np.float32)
        if posterior_logit_bias_np.shape != (len(protocol.classes),):
            raise ValueError("tree artifact logit bias has the wrong class count")
        val_post = _apply_posterior_transform(
            val_post, posterior_temperature, posterior_logit_bias_np
        )
    elif args.tree_logits_dir:
        tree_post, tree_labels = _load_common_tree_posterior(args.tree_logits_dir, protocol)
        hierarchy = build_confusion_tree(tree_post, tree_labels, early_fraction=0.5)
    else:
        hierarchy = build_confusion_tree(val_post, val_tree_labels, early_fraction=0.5)
    posterior_logit_bias = torch.as_tensor(
        posterior_logit_bias_np, dtype=torch.float32, device=device
    )
    # calibrate HSC theta on validation (the fixed imitation teacher threshold)
    hsc_theta = 0.5
    best_src_auc = -1.0
    for _thr in np.linspace(0.01, 0.99, 99):
        _nodes = np.stack(
            [
                same_tree_hsc_climbing(hierarchy, val_post[:, t, :], float(_thr))
                for t in range(len(MONTH_ENDS))
            ],
            axis=1,
        )
        _proj = monotone_project_tree(hierarchy, _nodes)
        _m = hierarchical_trajectory_metrics(hierarchy, _proj, val_tree_labels, list(MONTH_ENDS))
        if (
            _m["mean_wrong_branch_rate"] <= 0.10 + 1e-9
            and _m["auc_correct_information_time"] > best_src_auc
        ):
            best_src_auc = _m["auc_correct_information_time"]
            hsc_theta = float(_thr)
    print(
        json.dumps({"step": "hsc_theta_calibrated", "theta": hsc_theta, "val_aucst": best_src_auc}),
        flush=True,
    )
    policy = OccupancyPolicy(hierarchy, args.d_model).to(device)
    try:
        policy.leaf_head.weight.data.copy_(leaf_model.head.weight.data)
        policy.leaf_head.bias.data.copy_(leaf_model.head.bias.data)
    except (AttributeError, RuntimeError) as exc:
        print(
            json.dumps(
                {
                    "step": "leaf_head_initialization_skipped",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            ),
            flush=True,
        )
    if args.freeze_encoder:
        # E0: also freeze the posterior head so mass/argmax_leaf/is_on_path use
        # the FIXED baseline posterior that produces HSC=0.6211. Previously
        # policy.leaf_head kept training (it is in policy.parameters()), which
        # drifted the very signals read by the scorer.
        policy.leaf_head.weight.requires_grad_(False)
        policy.leaf_head.bias.requires_grad_(False)
    else:
        for p in leaf_model.parameters():
            p.requires_grad_(True)

    groups = [
        {
            "params": [p for p in policy.parameters() if p.requires_grad],
            "lr": args.policy_learning_rate,
        }
    ]
    if not args.freeze_encoder:
        groups.append({"params": leaf_model.parameters(), "lr": args.encoder_learning_rate})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-2)

    def feature_fn(data, dates, valid):
        return extractor(data, dates, valid)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(
        json.dumps(
            {
                **vars(args),
                "classes": protocol.classes,
                "n_nodes": hierarchy.n_nodes,
                "posterior_temperature": posterior_temperature,
                "posterior_logit_bias": posterior_logit_bias_np.tolist(),
                "adaptation_metadata": adaptation_metadata,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    lam = args.lambda_init
    best_score = -math.inf
    for epoch in range(args.epochs):
        use_imitation = epoch < args.imitation_epochs
        # dynamic freeze: imitation freezes encoder + leaf_head (fixed posterior/teacher);
        # decision unfreezes them for Ejoint (decision-aware). E0 stays frozen throughout.
        train_encoder = (not use_imitation) and (not args.freeze_encoder)
        for _p in leaf_model.parameters():
            _p.requires_grad_(train_encoder)
        policy.leaf_head.weight.requires_grad_(train_encoder)
        policy.leaf_head.bias.requires_grad_(train_encoder)
        policy.train()
        if not args.freeze_encoder:
            leaf_model.train()
            extractor.m.train()
        temp = args.temp_start + (args.temp_end - args.temp_start) * epoch / max(args.epochs - 1, 1)
        loss_sum = 0.0
        metric_acc: dict[str, float] = {}
        count = 0
        started = time.time()
        for data, dates, labels in loaders["train"]:
            data = data.to(device, non_blocking=True)
            dates = dates.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device):
                out = policy.rollout(
                    feature_fn,
                    data,
                    dates,
                    labels,
                    temp,
                    0.0,
                    posterior_temperature,
                    posterior_logit_bias,
                )
                u = out["soft_aucst"].mean()
                r = out["soft_risk"].mean()
                ce = out["leaf_ce"].mean()
                if use_imitation:
                    im = torch.zeros((), device=device)
                    for _t in range(len(MONTH_ENDS)):
                        _teacher = same_tree_hsc_climbing(
                            hierarchy, out["posterior_seq"][_t].cpu().numpy(), hsc_theta
                        )
                        _teacher = torch.as_tensor(_teacher, dtype=torch.long, device=device)
                        im = im + nn.functional.cross_entropy(out["raw_logits_seq"][_t], _teacher)
                    loss = im / len(MONTH_ENDS)
                else:
                    aug = 0.5 * torch.relu(r - args.rho_train) ** 2
                    loss = -u + args.ce_weight * ce + lam * (r - args.rho_train) + aug
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            if not args.freeze_encoder:
                nn.utils.clip_grad_norm_(leaf_model.parameters(), 1.0)
            optimizer.step()
            if not use_imitation:
                lam = max(0.0, lam + args.lambda_lr * (float(r.detach()) - args.rho_train))
                lam = min(lam, 100.0)
            loss_sum += float(loss.detach()) * len(labels)
            count += len(labels)
            for key, value in {
                "u": float(u.detach()),
                "r": float(r.detach()),
                "ce": float(ce.detach()),
                "lam": lam,
            }.items():
                metric_acc[key] = metric_acc.get(key, 0.0) + value * len(labels)
        metric_avg = {k: v / max(count, 1) for k, v in metric_acc.items()}
        # Validation must keep the frozen backbone deterministic.  More
        # importantly, _eval_hard extracts features once and reuses the raw
        # node logits for every descend-bias candidate.
        leaf_model.eval()
        extractor.m.eval()
        val = _eval_hard(
            policy,
            feature_fn,
            loaders["validation"],
            hierarchy,
            device,
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            posterior_temperature,
            posterior_logit_bias,
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / count,
            "train_metrics": metric_avg,
            "temp": temp,
            "val_hard": val,
            "seconds": time.time() - started,
        }
        with (args.output / "epochs.jsonl").open("a", encoding="utf-8") as h:
            h.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        feasible = [v for v in val if v["mean_wrong"] <= 0.10]
        score = max((v["aucst"] for v in feasible), default=-1.0)
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "policy": policy.state_dict(),
                    "leaf_model": leaf_model.state_dict(),
                    "classes": protocol.classes,
                    "epoch": epoch + 1,
                },
                args.output / "best.pt",
            )
    print(json.dumps({"status": "complete", "best_val_score": best_score}), flush=True)


@torch.no_grad()
def _hard_trajectory_from_logits(
    raw_logits: np.ndarray,
    information: np.ndarray,
    subtree_mask: np.ndarray,
    descend_bias: float,
) -> np.ndarray:
    """Roll out one bias from cached node logits without encoder inference."""
    values = np.asarray(raw_logits, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError("raw_logits must have shape [sample, cutoff, node]")
    n, cutoffs, _ = values.shape
    node = np.zeros(n, dtype=np.int64)
    trajectory = np.empty((n, cutoffs), dtype=np.int32)
    rows = np.arange(n)
    for cutoff in range(cutoffs):
        score = values[:, cutoff] - descend_bias * information[None, :]
        reachable = subtree_mask[node]
        score = np.where(reachable >= 0.5, score, -np.inf)
        node = score.argmax(axis=1)
        trajectory[rows, cutoff] = node
    return trajectory


@torch.no_grad()
def _eval_hard(
    policy,
    feature_fn,
    loader,
    hierarchy,
    device,
    biases,
    posterior_temperature: float = 1.0,
    posterior_logit_bias: torch.Tensor | None = None,
):
    policy.eval()
    bias_values = [float(value) for value in biases]
    all_traj: dict[float, list[np.ndarray]] = {value: [] for value in bias_values}
    all_labels: list[np.ndarray] = []
    information = policy.info.detach().cpu().numpy().astype(np.float32, copy=False)
    subtree_mask = policy.subtree_mask.detach().cpu().numpy().astype(np.float32, copy=False)
    for data, dates, labels in loader:
        data = data.to(device, non_blocking=True)
        dates = dates.to(device, non_blocking=True)
        raw_sequence: list[np.ndarray] = []
        for cutoff in MONTH_ENDS:
            valid = dates.ne(PADDING_DAY) & dates.le(cutoff)
            h_t = feature_fn(data, dates, valid)
            raw_sequence.append(
                policy.publish_logits(h_t, posterior_temperature, posterior_logit_bias)
                .float()
                .cpu()
                .numpy()
            )
        raw_logits = np.stack(raw_sequence, axis=1)
        for bias in bias_values:
            all_traj[bias].append(
                _hard_trajectory_from_logits(raw_logits, information, subtree_mask, bias)
            )
        all_labels.append(labels.numpy())

    labels = np.concatenate(all_labels, axis=0)
    results = []
    for bias in bias_values:
        traj = np.concatenate(all_traj[bias], axis=0)
        aucst, wrong, mfi = _trajectory_aucst(hierarchy, traj, labels)
        results.append(
            {
                "bias": bias,
                "aucst": aucst,
                "mean_wrong": wrong,
                "mean_final_info": mfi,
            }
        )
    return results


if __name__ == "__main__":
    main()
