"""One-batch forward/backward memory smoke for a ZueriCrop screen model."""

from __future__ import annotations

import argparse
import json

import torch

from ptcr.zuericrop_models import build_zuericrop_model


def memory_smoke(
    architecture: str,
    *,
    batch_size: int,
    timesteps: int,
    channels: int,
    hidden_dim: int,
    device: str,
) -> dict[str, float | int | str]:
    selected = torch.device(device)
    if selected.type != "cuda":
        raise ValueError("the formal memory smoke requires a CUDA device")
    torch.cuda.set_device(selected)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(selected)
    class_counts = {"coarse": 5, "middle": 16, "fine": 48}
    model = build_zuericrop_model(
        architecture,
        channels,
        class_counts,
        fine_to_middle=torch.arange(48) % 16,
        fine_to_coarse=torch.arange(48) % 5,
        hidden_dim=hidden_dim,
    ).to(selected)
    inputs = torch.randn(batch_size, timesteps, channels, 24, 24, device=selected)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        outputs = model(inputs)
        loss = sum(value.float().square().mean() for value in outputs.values())
    loss.backward()
    torch.cuda.synchronize(selected)
    result: dict[str, float | int | str] = {
        "status": "PASS",
        "architecture": architecture,
        "batch_size": batch_size,
        "timesteps": timesteps,
        "channels": channels,
        "hidden_dim": hidden_dim,
        "device": str(selected),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(selected) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(selected) / 2**20,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--architecture",
        choices=("causal_convgru", "hierarchical_multistage_convgru"),
        required=True,
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--timesteps", type=int, default=71)
    parser.add_argument("--channels", type=int, default=9)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    memory_smoke(
        args.architecture,
        batch_size=args.batch_size,
        timesteps=args.timesteps,
        channels=args.channels,
        hidden_dim=args.hidden_dim,
        device=args.device,
    )


if __name__ == "__main__":
    main()
