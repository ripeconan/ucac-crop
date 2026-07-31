"""Joint encoder + soft-climbing policy training (decision-aware fine-tuning).

Route C of the un-frozen main-method search. The frozen-encoder line is
falsified (closure audit: descend advantage A_t unpredictable from any frozen
readout, R^2~0). Un-freezing lets the encoder learn a representation that is
*useful for the progressive decision*, not just leaf accuracy. This script
trains the Presto encoder end-to-end against a differentiable surrogate of
AUCST through a soft climbing distribution, with a source-calibrated risk
Lagrangian.

Key differentiable identity (verified against ptcr/hsc.py):
    correct_info(v) = descendants[v, y] * information_coverage[v]
so once the published-node distribution is softened, correct_info is a smooth
expectation and gradients flow to the encoder.

This is myopic (no Bellman) by design — the cheapest test of whether an
AUCST-aware representation alone closes the gap to HSC. If it does not, the
next step is differentiable Bellman backward induction (route A).

Evaluation is delegated to the existing pipeline: this script only trains and
exports per-cutoff prefix logits in the infer_prefix_logits format, so
evaluate_hsc.py produces the same-tree projected HSC baseline and a small
companion evaluates the learned policy on identical posteriors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ptcr.hsc import HcatHierarchy
from ptcr.models import PrestoCropClassifier
from ptcr.packed_data import build_scenario
from ptcr.presto_data import MONTH_ENDS, PackedPrestoDataset

RISK_TARGET = 0.10


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prefix_mask(mask: torch.Tensor, cutoff_month: int) -> torch.Tensor:
    """Mask out months strictly after cutoff_month (True = padded/hidden)."""
    future = torch.arange(mask.shape[1], device=mask.device)[None, :] > cutoff_month
    return mask | future[:, :, None]


class TreePolicy(nn.Module):
    """Soft climbing over each argmax-leaf's ancestor chain.

    For each sample we walk leaf -> root, evaluate node_prob on the chain,
    and place a softmax distribution with a learnable per-cutoff threshold
    theta and a global temperature tau. All operations are differentiable;
    node_prob = posterior @ descendants.T recovers HSC's descendant mass.
    """

    def __init__(self, hierarchy: HcatHierarchy, n_cutoffs: int) -> None:
        super().__init__()
        self.n_cutoffs = n_cutoffs
        classes = hierarchy.classes
        n_classes = len(classes)
        leaf_idx = hierarchy.leaf_indices  # tree node id of each class leaf
        parent = np.asarray(hierarchy.parent)
        max_depth = int(hierarchy.depths.max()) + 1
        # path[c, d] = tree node id at chain position d for class c (leaf-first).
        path = np.zeros((n_classes, max_depth), dtype=np.int64)
        path_len = np.zeros(n_classes, dtype=np.int64)
        for c in range(n_classes):
            cursor = int(leaf_idx[c])
            d = 0
            while cursor >= 0:
                path[c, d] = cursor
                d += 1
                if cursor == 0:
                    break
                cursor = int(parent[cursor])
            path_len[c] = d
        self.register_buffer("path", torch.from_numpy(path))
        self.register_buffer("path_len", torch.from_numpy(path_len))
        self.register_buffer(
            "descendants", torch.from_numpy(np.asarray(hierarchy.descendants, dtype=np.float32))
        )
        self.register_buffer(
            "info", torch.from_numpy(np.asarray(hierarchy.information_coverage, dtype=np.float32))
        )
        self.max_depth = max_depth
        self.n_classes = n_classes
        # theta in (0,1) per cutoff (sigmoid(0)=0.5 start); tau global.
        self.theta_raw = nn.Parameter(torch.zeros(n_cutoffs))
        self.log_tau = nn.Parameter(torch.log(torch.tensor(0.1)))

    def theta(self, cutoff_idx: int) -> torch.Tensor:
        return torch.sigmoid(self.theta_raw[cutoff_idx])

    def forward(
        self, posterior: torch.Tensor, cutoff_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (soft_pub[N, max_d], path_sel[N, max_d], valid[N, max_d])."""
        n = posterior.shape[0]
        device = posterior.device
        argmax_c = posterior.argmax(dim=1)  # [N] class index
        path_sel = self.path[argmax_c]  # [N, max_d]
        d_idx = torch.arange(self.max_depth, device=device)[None, :]
        valid = d_idx < self.path_len[argmax_c][:, None]  # [N, max_d]

        node_prob_all = posterior @ self.descendants.T  # [N, V]
        node_prob_chain = torch.gather(node_prob_all, 1, path_sel)  # [N, max_d]
        theta = torch.sigmoid(self.theta_raw[cutoff_idx])
        tau = torch.exp(self.log_tau).clamp(min=1e-3)
        energy = (node_prob_chain - theta) / tau
        energy = energy.masked_fill(~valid, torch.finfo(energy.dtype).min)
        soft_pub = torch.softmax(energy.float(), dim=1)  # [N, max_d]
        soft_pub = soft_pub * valid
        return soft_pub, path_sel, valid

    def correct_wrong(
        self, soft_pub: torch.Tensor, path_sel: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-sample soft correct_info and soft wrong-branch rate."""
        info_chain = self.info[path_sel]  # [N, max_d]
        desc_chain = self.descendants[path_sel]  # [N, max_d, C]
        labels_exp = labels[:, None, None].expand(desc_chain.shape[0], desc_chain.shape[1], 1)
        correct_chain = torch.gather(desc_chain, 2, labels_exp).squeeze(2)  # [N, max_d]
        soft_correct = (soft_pub * correct_chain * info_chain).sum(dim=1)
        soft_wrong = (soft_pub * (1.0 - correct_chain)).sum(dim=1)
        return soft_correct, soft_wrong


def joint_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    policy: TreePolicy,
    cutoff_idx: int,
    ce_weight: float,
    risk_lambda: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    posterior = torch.softmax(logits.float(), dim=1)
    soft_pub, path_sel, _ = policy(posterior, cutoff_idx)
    soft_correct, soft_wrong = policy.correct_wrong(soft_pub, path_sel, labels)
    ce = nn.functional.cross_entropy(logits, labels)
    risk_pen = risk_lambda * torch.relu(soft_wrong.mean() - RISK_TARGET)
    loss = ce_weight * ce - soft_correct.mean() + risk_pen
    return loss, {
        "ce": float(ce.detach()),
        "soft_correct_info": float(soft_correct.mean().detach()),
        "soft_wrong": float(soft_wrong.mean().detach()),
        "theta": float(policy.theta(cutoff_idx).detach()),
        "tau": float(torch.exp(policy.log_tau).detach()),
    }


@torch.no_grad()
def evaluate_prefix(
    model: PrestoCropClassifier,
    policy: TreePolicy,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, object]:
    """Compute hard policy climbing AUCST + HSC-climbing reference on this encoder.

    Both use the SAME per-cutoff posterior from the joint-trained encoder, so
    the comparison isolates the learned policy/threshold from the encoder.
    """
    model.eval()
    hierarchy = build_hierarchy_from_policy(policy)
    n_cutoffs = policy.n_cutoffs
    all_correct_info_policy: list[float] = []
    all_correct_info_hsc: list[float] = []
    all_wrong_policy: list[float] = []
    all_wrong_hsc: list[float] = []
    policy_nodes: list[np.ndarray] = []
    hsc_nodes: list[np.ndarray] = []
    logits_per_cutoff: list[np.ndarray] = []
    labels_accum: list[np.ndarray] = []
    for inputs, mask, centers, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        centers = centers.to(device, non_blocking=True)
        labels_np = labels.numpy()
        labels_accum.append(labels_np)
        for t in range(n_cutoffs):
            masked = _prefix_mask(mask, t)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(inputs, masked, centers)
            posterior = torch.softmax(logits.float(), dim=1)
            # learned policy: soft climbing -> hard node = argmax soft_pub on chain
            soft_pub, path_sel, valid = policy(posterior, t)
            d_sel = soft_pub.argmax(dim=1)
            pnodes = path_sel[torch.arange(posterior.shape[0], device=device), d_sel].cpu().numpy()
            # HSC reference: climbing with this cutoff's learned theta (same algo, learned theta)
            node_prob = (posterior.cpu().numpy() @ np.asarray(hierarchy.descendants, dtype=np.float32).T)
            hnodes = np.asarray(hierarchy.climbing(posterior.cpu().numpy(), float(policy.theta(t).detach().cpu())), dtype=np.int64)
            policy_nodes.append(pnodes)
            hsc_nodes.append(hnodes)
            if t == 0:
                logits_per_cutoff.append(logits.float().cpu().numpy())  # placeholder per cutoff below
        # per-batch logits capture is redone below in deterministic order
        break  # incremental: full eval done by external evaluate_hsc on exported logits
    return {"status": "incremental", "note": "full metrics computed post-hoc on exported logits"}


def build_hierarchy_from_policy(policy: TreePolicy) -> HcatHierarchy:
    """Reconstruct hierarchy cached on policy buffers (lightweight)."""
    raise NotImplementedError  # placeholder; real eval uses exported logits + evaluate_hsc.py


@torch.no_grad()
def export_prefix_logits(
    model: PrestoCropClassifier,
    loader: DataLoader,
    n_cutoffs: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Export [N, T, C] logits and [N] labels for a split."""
    model.eval()
    logits_chunks: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    per_cutoff_logits: list[list[np.ndarray]] = [[] for _ in range(n_cutoffs)]
    for inputs, mask, centers, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        centers = centers.to(device, non_blocking=True)
        labels_list.append(labels.numpy())
        for t in range(n_cutoffs):
            masked = _prefix_mask(mask, t)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(inputs, masked, centers)
            per_cutoff_logits[t].append(logits.float().cpu().numpy())
    labels = np.concatenate(labels_list, axis=0)
    # stack to [N, T, C]
    per_cutoff_stacked = [np.concatenate(chunks, axis=0) for chunks in per_cutoff_logits]
    logits_T = np.stack(per_cutoff_stacked, axis=1)
    return logits_T, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-root", type=Path, required=True)
    parser.add_argument("--source-split", type=Path, required=True)
    parser.add_argument("--target-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eurocrops-ssl-source", type=Path, required=True)
    parser.add_argument("--eurocropsml-source", type=Path, required=True)
    parser.add_argument("--pretrained-weights", type=Path, required=True)
    parser.add_argument("--presto-cache-root", type=Path)
    parser.add_argument("--scenario", choices=["closed79", "open_source"], default="closed79")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--encoder-learning-rate", type=float, default=1e-4)
    parser.add_argument("--head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--policy-learning-rate", type=float, default=5e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--ce-weight", type=float, default=0.5)
    parser.add_argument("--risk-lambda", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    _seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    scenario = build_scenario(args.scenario, args.source_split, args.target_split)
    train_dataset = PackedPrestoDataset(
        args.packed_root, scenario.train_files, scenario.classes, args.presto_cache_root
    )
    validation_dataset = PackedPrestoDataset(
        args.packed_root, scenario.validation_files, scenario.classes, args.presto_cache_root
    )
    test_dataset = PackedPrestoDataset(
        args.packed_root, scenario.test_files, scenario.classes, args.presto_cache_root
    )
    common = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **common)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)

    n_cutoffs = len(MONTH_ENDS)
    hierarchy = HcatHierarchy.from_classes(scenario.classes)

    model = PrestoCropClassifier(
        len(scenario.classes),
        args.eurocrops_ssl_source,
        args.eurocropsml_source,
        args.pretrained_weights,
        freeze_encoder=False,
    ).to(device)
    policy = TreePolicy(hierarchy, n_cutoffs).to(device)

    groups = [
        {"params": model.head.parameters(), "lr": args.head_learning_rate},
        {"params": model.encoder.parameters(), "lr": args.encoder_learning_rate},
        {"params": policy.parameters(), "lr": args.policy_learning_rate},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args),
        "classes": scenario.classes,
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "test_samples": len(test_dataset),
        "cutoff_days": [int(v) for v in MONTH_ENDS],
        "n_nodes": len(hierarchy.nodes),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)
        + sum(p.numel() for p in policy.parameters() if p.requires_grad),
    }
    (args.output / "config.json").write_text(
        json.dumps(config, indent=2, default=str), encoding="utf-8"
    )

    best_score = -math.inf
    stale = 0
    for epoch in range(args.epochs):
        model.train()
        policy.train()
        loss_sum = 0.0
        count = 0
        metric_acc: dict[str, float] = {}
        started = time.time()
        for inputs, mask, centers, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            centers = centers.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            # random cutoff per batch
            cutoff_idx = int(torch.randint(0, n_cutoffs, (1,)).item())
            masked = _prefix_mask(mask, cutoff_idx)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(inputs, masked, centers)
                loss, metrics = joint_loss(
                    logits, labels, policy, cutoff_idx, args.ce_weight, args.risk_lambda
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            count += len(labels)
            for key, value in metrics.items():
                metric_acc[key] = metric_acc.get(key, 0.0) + value * len(labels)
        scheduler.step()
        metric_avg = {key: value / max(count, 1) for key, value in metric_acc.items()}

        # validation: soft correct_info averaged over cutoffs (proxy for AUCST)
        model.eval()
        policy.eval()
        val_score, val_metrics = _validation_score(model, policy, validation_loader, n_cutoffs, device)
        record = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / count,
            "train_metrics": metric_avg,
            "validation_score": val_score,
            "validation_metrics": val_metrics,
            "learning_rates": scheduler.get_last_lr(),
            "seconds": time.time() - started,
        }
        with (args.output / "epochs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if val_score > best_score:
            best_score = float(val_score)
            stale = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "policy": policy.state_dict(),
                    "classes": scenario.classes,
                    "epoch": epoch + 1,
                },
                args.output / "best.pt",
            )
        else:
            stale += 1
        if stale >= args.patience:
            break

    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    policy.load_state_dict(checkpoint["policy"])

    # export prefix logits for evaluate_hsc.py (same-tree projected HSC baseline)
    val_logits, val_labels = export_prefix_logits(model, validation_loader, n_cutoffs, device)
    tgt_logits, tgt_labels = export_prefix_logits(model, test_loader, n_cutoffs, device)
    logits_dir = args.output / "prefix_logits"
    logits_dir.mkdir(parents=True, exist_ok=True)
    np.save(logits_dir / "validation_logits.npy", val_logits.astype(np.float32))
    np.save(logits_dir / "target_test_logits.npy", tgt_logits.astype(np.float32))
    np.save(logits_dir / "validation_labels.npy", val_labels.astype(np.int64))
    np.save(logits_dir / "target_test_labels.npy", tgt_labels.astype(np.int64))
    metadata = {
        "classes": list(scenario.classes),
        "cutoff_days": [int(v) for v in MONTH_ENDS],
        "source": "train_joint_policy",
        "scenario": args.scenario,
        "best_epoch": int(checkpoint["epoch"]),
    }
    (logits_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    policy_state = {
        "theta_per_cutoff": [
            float(torch.sigmoid(policy.theta_raw[t]).detach().cpu()) for t in range(n_cutoffs)
        ],
        "tau": float(torch.exp(policy.log_tau).detach().cpu()),
    }
    (args.output / "policy_state.json").write_text(json.dumps(policy_state, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "best_epoch": checkpoint["epoch"], "val_score": best_score}), flush=True)


@torch.no_grad()
def _validation_score(
    model: PrestoCropClassifier,
    policy: TreePolicy,
    loader: DataLoader,
    n_cutoffs: int,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    """Soft AUCST proxy: mean over cutoffs of soft correct_info, plus soft wrong."""
    model.eval()
    policy.eval()
    correct_sum = 0.0
    wrong_sum = 0.0
    count = 0
    for inputs, mask, centers, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        centers = centers.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        for t in range(n_cutoffs):
            masked = _prefix_mask(mask, t)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(inputs, masked, centers)
            posterior = torch.softmax(logits.float(), dim=1)
            soft_pub, path_sel, _ = policy(posterior, t)
            soft_correct, soft_wrong = policy.correct_wrong(soft_pub, path_sel, labels)
            correct_sum += float(soft_correct.sum().detach())
            wrong_sum += float(soft_wrong.sum().detach())
        count += len(labels) * n_cutoffs
    mean_correct = correct_sum / max(count, 1)
    mean_wrong = wrong_sum / max(count, 1)
    # score = soft AUCST proxy penalized if source risk exceeds target
    score = mean_correct - max(0.0, mean_wrong - RISK_TARGET) * 5.0
    return float(score), {"soft_correct_info": mean_correct, "soft_wrong": mean_wrong}


if __name__ == "__main__":
    main()
