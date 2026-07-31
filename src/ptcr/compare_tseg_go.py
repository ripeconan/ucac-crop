#!/usr/bin/env python3
"""TSEG go/no-go: paired cluster bootstrap vs same-tree projected HSC @0.1.

The comparison is intentionally hierarchical and on the *same* tree (induced
confusion tree for CatCrops), so any TSEG gain cannot be attributed to a
different tree or a flat-leaf metric.  Per-sample AUCST is the time-integrated
correct-information curve; we bootstrap its paired mean difference by
resampling whole parcel clusters, pooling the three model seeds.

GO requires, on every history protocol:
  * relative AUCST gain >= 5% over same-tree projected HSC, AND
  * the 95% bootstrap CI lower bound > 0.

Output: ``runs/stage1/tseg/catcrops/go_comparison.json`` plus a one-line
GO / NO-GO verdict.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ptcr.statistics import paired_cluster_bootstrap

CUTOFFS = [30, 58, 89, 119, 150, 180, 211, 242, 272, 303, 333, 364]
RISK_TAG = "0.1"


def _info_from_descendants(desc: np.ndarray) -> np.ndarray:
    counts = desc.sum(axis=1).astype(np.float64)
    n_classes = desc.shape[1]
    counts = np.maximum(counts, 1.0)
    info = 1.0 - np.log2(counts) / np.log2(n_classes)
    return info.astype(np.float64)


def _load_tree(artifacts: Path) -> SimpleNamespace:
    desc = np.load(artifacts / "tree_descendants.npy")
    info = _info_from_descendants(desc)
    return SimpleNamespace(descendants=desc, information_coverage=info)


def _per_sample_aucst(tree: SimpleNamespace, traj: np.ndarray, labels: np.ndarray) -> np.ndarray:
    desc = tree.descendants
    info = tree.information_coverage
    correct = desc[traj, labels[:, None]]
    ci = (correct * info[traj]).astype(np.float64)
    x = np.asarray([0, *CUTOFFS], dtype=np.float64)
    y = np.concatenate([np.zeros((ci.shape[0], 1)), ci], axis=1)
    area = 0.5 * np.sum((y[:, 1:] + y[:, :-1]) * np.diff(x)[None, :], axis=1)
    return area / x[-1]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: compare_tseg_go <stage-root> [version]")
    stage = Path(sys.argv[1])
    version = sys.argv[2] if len(sys.argv) > 2 else "tseg"
    cat_logits = stage / "catcrops_logits"
    rows = []
    pooled: dict[str, dict] = {}
    for history in ("current_year", "two_year"):
        pieces = []
        for seed in (42, 0, 7):
            name = f"transformer_{history}_seed{seed}"
            logits = cat_logits / name
            run_dir = stage / version / "catcrops" / name / "exclude_same_id"
            artifacts = run_dir / "artifacts"
            cand_p = artifacts / "tseg_target_trajectory.npy"
            hsc_p = artifacts / f"hsc_proj_{RISK_TAG.replace('.', 'p')}_target_trajectory.npy"
            if not cand_p.is_file() or not hsc_p.is_file():
                print("missing", cand_p)
                continue
            tree = _load_tree(artifacts)
            labels = np.load(logits / "target_test_labels.npy")
            mask = np.load(logits / "target_exclude_same_id_mask.npy")
            labels = labels[mask]
            regions = np.load(logits / "target_test_regions.npy")[mask]
            parcels = np.load(logits / "target_test_parcel_ids.npy")[mask]
            clusters = np.char.add(np.char.add(regions.astype(str), "|"), parcels.astype(str))
            cand = _per_sample_aucst(tree, np.load(cand_p).astype(np.int32), labels)
            base = _per_sample_aucst(tree, np.load(hsc_p).astype(np.int32), labels)
            boot = paired_cluster_bootstrap(cand, base, clusters, replicates=10000, seed=42)
            rel = boot["mean_difference"] / max(abs(float(base.mean())), 1e-12)
            metrics = json.loads((run_dir / "metrics.json").read_text())
            row = {
                "history": history,
                "seed": seed,
                "tseg_aucst": float(cand.mean()),
                "hsc_proj_aucst": float(base.mean()),
                "delta": boot["mean_difference"],
                "rel": rel,
                "ci": [boot["lower"], boot["upper"]],
                "tseg_wrong": metrics["tseg"]["target_test"]["mean_wrong_branch_rate"],
                "hsc_wrong": metrics["same_tree_hsc"][RISK_TAG]["target_projected"]["mean_wrong_branch_rate"],
                "tseg_illegal_jump": metrics["tseg"]["target_test"]["illegal_jump_rate"],
            }
            rows.append(row)
            pieces.append((cand, base, clusters))
            print(
                f"{name}: tseg={row['tseg_aucst']:.4f} hsc={row['hsc_proj_aucst']:.4f} "
                f"d={row['delta']:+.4f} rel={row['rel']*100:+.2f}% ci=[{boot['lower']:+.4f},{boot['upper']:+.4f}] "
                f"wrong tseg={row['tseg_wrong']:.3f} hsc={row['hsc_wrong']:.3f}"
            )
        if pieces:
            cand = np.mean(np.stack([p[0] for p in pieces]), axis=0)
            base = np.mean(np.stack([p[1] for p in pieces]), axis=0)
            boot = paired_cluster_bootstrap(cand, base, pieces[0][2], replicates=10000, seed=42)
            rel = boot["mean_difference"] / max(abs(float(base.mean())), 1e-12)
            go = bool(rel >= 0.05 and boot["lower"] > 0)
            pooled[history] = {**boot, "relative_gain": rel, "go_5pct": go}
            print(
                f"POOLED {history}: d={boot['mean_difference']:+.4f} rel={rel*100:+.2f}% "
                f"ci=[{boot['lower']:+.4f},{boot['upper']:+.4f}] go5={go}"
            )
    out = stage / version / "catcrops" / "go_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    verdict = bool(pooled and all(v["go_5pct"] for v in pooled.values()))
    payload = {"rows": rows, "pooled": pooled, "verdict_go": verdict, "criterion": "rel>=5% & CI_lower>0 on every history"}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out)
    print("VERDICT", "GO" if verdict else "NO-GO")


if __name__ == "__main__":
    main()
