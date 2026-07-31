"""One-seed Stop&Hop feasibility adaptation on frozen crop posteriors.

Official Stop&Hop has no license file at the frozen commit.  This adapter does
not vendor the upstream sources; it imports them at runtime from the pinned
checkout, trains only the halting policy over frozen calibrated posteriors, and
records success or structured failure evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ptcr.ects import PolicyDecision, policy_metrics
from ptcr.evaluate_firmbound_gp import _calibrated_posteriors


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def _load_stophop(source: Path) -> tuple[Any, str]:
    root = source.resolve()
    package = root / "src"
    if not package.is_dir():
        raise FileNotFoundError(f"Stop&Hop source not found: {root}")
    sys.path.insert(0, str(root))
    from src.model import StopAndHopPretrained  # type: ignore

    return StopAndHopPretrained, _git_head(root)


def _save_decision(
    root: Path,
    prefix: str,
    decision: PolicyDecision,
    records: dict[str, dict[str, int | str]],
) -> None:
    for suffix, values, dtype in (
        ("stop_index", decision.stop_index, np.int8),
        ("predictions", decision.predictions, np.int16),
    ):
        path = root / f"{prefix}_{suffix}.npy"
        np.save(path, np.asarray(values, dtype=dtype))
        records[path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}


def _batch_iter(n_samples: int, batch_size: int, seed: int, drop_last: bool):
    generator = np.random.default_rng(seed)
    order = generator.permutation(n_samples)
    limit = n_samples - (n_samples % batch_size) if drop_last else n_samples
    for start in range(0, limit, batch_size):
        yield order[start : start + batch_size]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits-dir", type=Path, required=True)
    parser.add_argument("--stophop-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument("--target-mask", type=Path)
    parser.add_argument("--costs", type=float, nargs="+", default=[0.001, 0.005, 0.01])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--nhid", type=int, default=64)
    parser.add_argument("--lam", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.artifacts_dir is not None and args.artifacts_dir.exists() and any(
        args.artifacts_dir.iterdir()
    ):
        raise FileExistsError(f"refusing to overwrite non-empty artifacts: {args.artifacts_dir}")

    result: dict[str, Any] = {
        "baseline": (
            "Stop&HopPretrained policy-only adaptation on frozen calibrated "
            "leaf posteriors; prefix embeddings are a learned projection of the "
            "posterior; official repository has no license at the frozen commit"
        ),
        "status": "RUNNING",
    }
    try:
        StopAndHopPretrained, commit = _load_stophop(args.stophop_source)
        result["official_source"] = str(args.stophop_source.resolve())
        result["official_commit"] = commit
        result["license_note"] = "no license file in frozen StopAndHop checkout"

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

        metadata = json.loads((args.logits_dir / "metadata.json").read_text(encoding="utf-8"))
        cutoffs = [int(value) for value in metadata["cutoff_days"]]
        validation_logits = np.load(args.logits_dir / "validation_logits.npy", mmap_mode="r")
        target_logits = np.load(args.logits_dir / "target_test_logits.npy", mmap_mode="r")
        validation_labels = np.load(args.logits_dir / "validation_labels.npy")
        target_labels = np.load(args.logits_dir / "target_test_labels.npy")
        target_view = "all"
        if args.target_mask is not None:
            mask = np.load(args.target_mask)
            target_logits = np.asarray(target_logits[mask])
            target_labels = target_labels[mask]
            target_view = args.target_mask.stem

        # Official buffers are CPU-oriented; keep the feasibility run on CPU.
        device = torch.device("cpu")
        validation, target, scales = _calibrated_posteriors(
            validation_logits, target_logits, validation_labels, device
        )
        known = validation_labels >= 0
        if int(known.sum()) < args.batch_size:
            raise ValueError("not enough known validation samples for Stop&Hop batch size")

        n_classes = validation.shape[2]
        n_times = validation.shape[1]
        projector = nn.Sequential(
            nn.LayerNorm(n_classes),
            nn.Linear(n_classes, args.nhid),
            nn.GELU(),
        )
        # Official model freezes classification logits and trains the policy only.
        config = {
            "n_epochs": args.epochs,
            "n_layers": 1,
            "batch_size": args.batch_size,
            "nhid": args.nhid,
        }
        data_setting = {
            "N_FEATURES": args.nhid,
            "N_CLASSES": n_classes,
            "nsteps": n_times,
        }
        # Lambda is waiting-cost style regularization inside the official policy.
        # We fit one policy per requested cost by setting lam = cost * T.
        result.update(
            {
                "source_run": metadata["source_run"],
                "cutoff_days": cutoffs,
                "inverse_temperatures": scales,
                "seed": args.seed,
                "target_view": target_view,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "nhid": args.nhid,
                "costs": {},
            }
        )
        artifact_records: dict[str, dict[str, int | str]] = {}
        if args.artifacts_dir is not None:
            args.artifacts_dir.mkdir(parents=True, exist_ok=True)

        times = torch.as_tensor(
            np.asarray(cutoffs, dtype=np.float32)[None, :].repeat(args.batch_size, axis=0),
            dtype=torch.float32,
        )

        for cost in args.costs:
            policy = StopAndHopPretrained(
                config, data_setting, std=0.1, lam=float(cost) * n_times
            )
            parameters = list(projector.parameters()) + list(policy.parameters())
            optimizer = torch.optim.Adam(parameters, lr=1e-3)
            val_post = torch.as_tensor(validation[known], dtype=torch.float32)
            val_y = torch.as_tensor(validation_labels[known], dtype=torch.long)
            finite_losses: list[float] = []
            for epoch in range(args.epochs):
                policy.train()
                projector.train()
                epoch_losses: list[float] = []
                for index in _batch_iter(len(val_y), args.batch_size, args.seed + epoch, True):
                    batch_post = val_post[index]
                    batch_y = val_y[index]
                    embeddings = projector(batch_post)
                    # Official forward expects list/tuple of three tensors.
                    logits_out, _, _ = policy(
                        (embeddings, torch.log(batch_post.clamp_min(1e-12)), times),
                        epoch=epoch,
                        test=False,
                    )
                    loss = policy.computeLoss(logits_out, batch_y)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"non-finite Stop&Hop loss at epoch {epoch}")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    epoch_losses.append(float(loss.detach()))
                finite_losses.append(float(np.mean(epoch_losses)))

            def _rollout(posterior: np.ndarray) -> PolicyDecision:
                policy.eval()
                projector.eval()
                stop_index = np.full(len(posterior), n_times - 1, dtype=np.int32)
                predictions = np.zeros(len(posterior), dtype=np.int32)
                with torch.no_grad():
                    for start in range(0, len(posterior), args.batch_size):
                        stop = min(start + args.batch_size, len(posterior))
                        # Official policy state is fixed to configured batch size.
                        # Pad the final partial batch rather than changing upstream.
                        chunk = posterior[start:stop]
                        pad = args.batch_size - len(chunk)
                        if pad:
                            chunk = np.concatenate(
                                [chunk, np.repeat(chunk[-1:], pad, axis=0)], axis=0
                            )
                        post_t = torch.as_tensor(chunk, dtype=torch.float32)
                        emb = projector(post_t)
                        logits_out, _, _ = policy(
                            (emb, torch.log(post_t.clamp_min(1e-12)), times),
                            epoch=args.epochs - 1,
                            test=True,
                        )
                        halt = policy.halt_points.detach().cpu().numpy().astype(np.int64)
                        # halt_points are 1-based inclusive in the official code.
                        local_stop = np.clip(halt - 1, 0, n_times - 1)
                        local_pred = logits_out.detach().cpu().numpy().argmax(axis=1)
                        usable = stop - start
                        stop_index[start:stop] = local_stop[:usable]
                        predictions[start:stop] = local_pred[:usable]
                return PolicyDecision(stop_index, predictions)

            validation_decision = _rollout(validation)
            target_decision = _rollout(target)
            result["costs"][str(cost)] = {
                "mean_train_loss_last_epoch": finite_losses[-1],
                "train_loss_curve": finite_losses,
                "validation": policy_metrics(
                    validation, validation_labels, validation_decision, cutoffs, cost
                ),
                "target_test": policy_metrics(
                    target, target_labels, target_decision, cutoffs, cost
                ),
            }
            if args.artifacts_dir is not None:
                tag = str(cost).replace(".", "p")
                state_path = args.artifacts_dir / f"stophop_cost_{tag}_state.pt"
                torch.save(
                    {
                        "projector": projector.state_dict(),
                        "policy": policy.state_dict(),
                        "lam": float(cost) * n_times,
                    },
                    state_path,
                )
                artifact_records[state_path.name] = {
                    "bytes": state_path.stat().st_size,
                    "sha256": _sha256(state_path),
                }
                _save_decision(
                    args.artifacts_dir,
                    f"stophop_cost_{tag}_validation",
                    validation_decision,
                    artifact_records,
                )
                _save_decision(
                    args.artifacts_dir,
                    f"stophop_cost_{tag}_target_test",
                    target_decision,
                    artifact_records,
                )
            print(json.dumps({"cost": cost, "loss": finite_losses[-1]}), flush=True)

        result["status"] = "PASS"
        if args.artifacts_dir is not None:
            manifest = {
                "status": "PASS",
                "source_logits": str(args.logits_dir),
                "target_view": target_view,
                "artifacts": artifact_records,
            }
            (args.artifacts_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            (args.artifacts_dir / "_SUCCESS").write_text("ok\n", encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - feasibility audit must record failures
        result["status"] = "FAIL"
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        if args.artifacts_dir is not None:
            args.artifacts_dir.mkdir(parents=True, exist_ok=True)
            (args.artifacts_dir / "FAILURE.json").write_text(
                json.dumps(result, indent=2), encoding="utf-8"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(args.output)}), flush=True)
    if result["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
