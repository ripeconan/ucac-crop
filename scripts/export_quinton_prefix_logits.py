#!/usr/bin/env python3
"""Export field-level progressive logits from Quinton et al. checkpoints.

The large official archive is read directly so the fast replication does not
depend on completion of the multi-day full extraction.  Each field is scored
only by the official cross-validation fold that held that field out.
"""

from __future__ import annotations

import argparse
import binascii
import calendar
import hashlib
import io
import json
import pickle
import struct
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import torch

ARCHIVE_ROOT = "data_pse"
YEARS = ("2018", "2019", "2020")
N_FOLDS = 5
N_PIXELS = 64
N_DATES = 36


def _hash_u64(value: str, salt: str = "") -> int:
    raw = hashlib.sha256(f"{salt}:{value}".encode()).digest()
    return int.from_bytes(raw[:8], "little", signed=False)


def official_fold_by_field(field_ids: list[str], seed: int = 1) -> dict[str, int]:
    """Reproduce source/learning/loader.py's shuffled, non-shuffled KFold."""
    ordered = np.asarray(sorted(field_ids), dtype=object)
    shuffled_indices = np.arange(len(ordered))
    rng = np.random.RandomState(seed)
    rng.shuffle(shuffled_indices)
    fold_for_index = np.empty(len(ordered), dtype=np.int8)
    for fold, positions in enumerate(np.array_split(np.arange(len(ordered)), N_FOLDS)):
        fold_for_index[shuffled_indices[positions]] = fold
    return {str(field_id): int(fold_for_index[i]) for i, field_id in enumerate(ordered)}


def deterministic_subset(field_ids: list[str], limit: int | None, salt: str) -> list[str]:
    ordered = sorted(field_ids, key=lambda field_id: (_hash_u64(field_id, salt), field_id))
    return ordered if limit is None else ordered[:limit]


def physical_block_subset(
    field_ids_in_archive_order: list[str], limit: int | None, salt: str, n_blocks: int = 200
) -> list[str]:
    """Label-blind coverage sample with mostly sequential ZIP reads.

    The physical member sequence is divided into evenly spaced strata.  One
    deterministic contiguous mini-block is taken per stratum.  This avoids the
    severe HDD seek amplification of a globally hashed sample while covering
    the complete archive rather than a single local slice.
    """
    values = list(field_ids_in_archive_order)
    if limit is None or limit >= len(values):
        return values
    n_blocks = max(1, min(n_blocks, limit))
    base, remainder = divmod(limit, n_blocks)
    counts = [base + (block < remainder) for block in range(n_blocks)]
    boundaries = np.linspace(0, len(values), n_blocks + 1, dtype=int)
    selected: list[str] = []
    for block, count in enumerate(counts):
        lo, hi = int(boundaries[block]), int(boundaries[block + 1])
        if count > hi - lo:
            raise ValueError("physical stratum is smaller than its requested mini-block")
        room = hi - lo - count
        offset = _hash_u64(str(block), salt) % (room + 1)
        selected.extend(values[lo + offset : lo + offset + count])
    if len(selected) != limit or len(set(selected)) != limit:
        raise AssertionError("physical block subset is not the requested unique sample")
    return selected


def inference_batches(indices: list[int], batch_size: int) -> list[list[int]]:
    """Build eval batches while avoiding an upstream PSE batch-size-2 bug.

    The official PixelSetEncoder tests ``len(extra) == 2`` to distinguish an
    ``(extra, mask)`` tuple from a tensor.  A tensor whose batch dimension is
    exactly two therefore loses that dimension.  Splitting only such batches
    into singletons preserves eval-mode per-field outputs without changing the
    model or the sample.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    batches: list[list[int]] = []
    for begin in range(0, len(indices), batch_size):
        batch = indices[begin : begin + batch_size]
        if len(batch) == 2:
            batches.extend(([batch[0]], [batch[1]]))
        else:
            batches.append(batch)
    return batches


def acquisition_dates(
    year: str, raw_dates: dict[str, dict[str, str]]
) -> tuple[np.ndarray, np.ndarray]:
    reference = date(int(year), 9, 1)
    calendar_dates: list[date] = []
    positions: list[int] = []
    for mmdd in raw_dates[year].values():
        observed = date(int(year), int(mmdd[:2]), int(mmdd[2:]))
        calendar_dates.append(observed)
        positions.append((observed - reference).days)
    return np.asarray(calendar_dates, dtype=object), np.asarray(positions, dtype=np.int64)


def month_prefix_lengths(calendar_dates: np.ndarray, year: int) -> np.ndarray:
    lengths = []
    for month in range(1, 13):
        cutoff = date(year, month, calendar.monthrange(year, month)[1])
        lengths.append(int(sum(observed <= cutoff for observed in calendar_dates)))
    return np.asarray(lengths, dtype=np.int16)


def sample_pixels(
    x0: np.ndarray, field_id: str, n_pixels: int = N_PIXELS
) -> tuple[np.ndarray, np.ndarray]:
    n_available = int(x0.shape[-1])
    if n_available > n_pixels:
        rng = np.random.RandomState(_hash_u64(field_id, "pixels") % (2**32 - 1))
        indices = rng.choice(n_available, size=n_pixels, replace=False)
        return x0[:, :, indices], np.ones(n_pixels, dtype=np.float32)
    if n_available == n_pixels:
        return x0, np.ones(n_pixels, dtype=np.float32)
    x = np.zeros((*x0.shape[:2], n_pixels), dtype=x0.dtype)
    mask = np.zeros(n_pixels, dtype=np.float32)
    if n_available == 0:
        mask[0] = 1.0
        return x, mask
    x[:, :, :n_available] = x0
    x[:, :, n_available:] = x0[:, :, :1]
    mask[:n_available] = 1.0
    return x, mask


def normalize_pixels(x: np.ndarray, norm: tuple[list[float], list[float]]) -> np.ndarray:
    mean, std = (np.asarray(part, dtype=np.float32) for part in norm)
    return ((x.swapaxes(1, 2).astype(np.float32) - mean) / std).swapaxes(1, 2)


@dataclass
class FieldInput:
    x: np.ndarray
    pixel_mask: np.ndarray
    geometry: np.ndarray
    previous_crop: np.ndarray


def prepare_field(
    x0: np.ndarray,
    field_id: str,
    geomfeat: dict[str, list[float]],
    geom_mean: np.ndarray,
    geom_std: np.ndarray,
    previous_label: int,
    num_classes: int,
    norm: tuple[list[float], list[float]],
) -> FieldInput:
    sampled, pixel_mask = sample_pixels(x0, field_id)
    sampled = normalize_pixels(sampled, norm)
    if sampled.shape[0] > N_DATES:
        raise ValueError(f"{field_id}: {sampled.shape[0]} acquisitions exceed lms={N_DATES}")
    x = np.zeros((N_DATES, sampled.shape[1], sampled.shape[2]), dtype=np.float32)
    x[: sampled.shape[0]] = sampled
    geometry_one = (np.asarray(geomfeat[field_id], dtype=np.float32) - geom_mean) / geom_std
    geometry = np.repeat(geometry_one[None, :], N_DATES, axis=0)
    previous_crop = np.zeros(num_classes, dtype=np.float32)
    previous_crop[previous_label] = 1.0
    return FieldInput(x=x, pixel_mask=pixel_mask, geometry=geometry, previous_crop=previous_crop)


def model_from_config(
    source: Path, config: dict, checkpoint: Path, history: bool, device: torch.device
):
    sys.path.insert(0, str(source))
    from models.stclassifier import PseLTae  # pylint: disable=import-error,import-outside-toplevel

    model_config = {
        "input_dim": config["input_dim"],
        "mlp1": config["mlp1"],
        "pooling": config["pooling"],
        "mlp2": config["mlp2"],
        "n_head": config["n_head"],
        "d_k": config["d_k"],
        "mlp3": config["mlp3"],
        "dropout": config["dropout"],
        "T": config["T"],
        "len_max_seq": config["lms"],
        "mlp4": config["mlp4"],
        "d_model": config["d_model"],
        "with_extra": bool(config["geomfeat"]),
        "extra_size": 4,
        "with_temp_feat": history,
    }
    model = PseLTae(**model_config).to(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def batch_logits(
    model,
    fields: list[FieldInput],
    positions: np.ndarray,
    prefix_lengths: np.ndarray,
    history: bool,
    device: torch.device,
) -> np.ndarray:
    x_all = torch.from_numpy(np.stack([field.x for field in fields])).to(device)
    base_mask = torch.from_numpy(np.stack([field.pixel_mask for field in fields])).to(device)
    geom = torch.from_numpy(np.stack([field.geometry for field in fields])).to(device)
    previous = torch.from_numpy(np.stack([field.previous_crop for field in fields])).to(device)
    outputs = []
    with torch.inference_mode():
        for prefix in prefix_lengths:
            x = x_all.clone()
            if prefix < N_DATES:
                x[:, int(prefix) :] = 0
            mask = base_mask[:, None, :].repeat(1, N_DATES, 1)
            dates = np.zeros((len(fields), N_DATES), dtype=np.int64)
            dates[:, : int(prefix)] = positions[: int(prefix)]
            model_input = {
                "input": ((x, mask), geom),
                "dates": torch.from_numpy(dates).to(device),
            }
            if history:
                model_input["temp_feat"] = previous
            outputs.append(model(model_input).float().cpu().numpy())
    return np.stack(outputs, axis=1)


def archive_member(year: str, field_id: str) -> str:
    return f"{ARCHIVE_ROOT}/DATA/{year}/{field_id}.npy"


_LOCAL_HEADER = struct.Struct("<4s5H3L2H")


def _local_data_start(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> int:
    archive.fp.seek(info.header_offset)
    header = archive.fp.read(_LOCAL_HEADER.size)
    if len(header) != _LOCAL_HEADER.size:
        raise EOFError(f"short local ZIP header for {info.filename}")
    values = _LOCAL_HEADER.unpack(header)
    if values[0] != b"PK\x03\x04":
        raise ValueError(f"invalid local ZIP header for {info.filename}")
    return info.header_offset + _LOCAL_HEADER.size + int(values[9]) + int(values[10])


def bulk_read_members(archive: zipfile.ZipFile, infos: list[zipfile.ZipInfo]) -> list[bytes]:
    """Read a physically contiguous member block with one large filesystem read."""
    if not infos:
        return []
    infos = sorted(infos, key=lambda info: info.header_offset)
    span_start = infos[0].header_offset
    last_start = _local_data_start(archive, infos[-1])
    span_end = last_start + infos[-1].compress_size
    archive.fp.seek(span_start)
    block = archive.fp.read(span_end - span_start)
    if len(block) != span_end - span_start:
        raise EOFError("short contiguous ZIP block read")
    outputs: list[bytes] = []
    for info in infos:
        header_offset = info.header_offset - span_start
        values = _LOCAL_HEADER.unpack_from(block, header_offset)
        if values[0] != b"PK\x03\x04":
            raise ValueError(f"invalid in-block ZIP header for {info.filename}")
        data_start = info.header_offset + _LOCAL_HEADER.size + int(values[9]) + int(values[10])
        if info.flag_bits & 1:
            raise ValueError(f"encrypted ZIP member is unsupported: {info.filename}")
        relative = data_start - span_start
        compressed = block[relative : relative + info.compress_size]
        if info.compress_type == zipfile.ZIP_STORED:
            raw = compressed
        elif info.compress_type == zipfile.ZIP_DEFLATED:
            raw = zlib.decompress(compressed, -15)
        else:
            raise ValueError(
                f"unsupported compression type {info.compress_type} for {info.filename}"
            )
        if len(raw) != info.file_size:
            raise ValueError(f"uncompressed size mismatch for {info.filename}")
        if (binascii.crc32(raw) & 0xFFFFFFFF) != info.CRC:
            raise ValueError(f"CRC mismatch for {info.filename}")
        outputs.append(raw)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--metadata-root", type=Path, required=True)
    parser.add_argument("--model-kind", choices=("current", "history", "both"), required=True)
    parser.add_argument("--year", default="2019", choices=YEARS)
    parser.add_argument("--max-fields", type=int, default=10_000)
    parser.add_argument("--sample-salt", default="quinton-fast-v1")
    parser.add_argument(
        "--exclude-npz",
        type=Path,
        help="Prior export whose field_ids must be excluded before sampling.",
    )
    parser.add_argument(
        "--selection-mode",
        choices=("physical_blocks", "hash"),
        default="physical_blocks",
    )
    parser.add_argument("--physical-blocks", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--second-device", default="cuda:1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-history", type=Path)
    parser.add_argument("--progress-every", type=int, default=512)
    parser.add_argument(
        "--stream-by-fold",
        action="store_true",
        help="Read members in fold order instead of preloading selected members by ZIP offset.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    both = args.model_kind == "both"
    history = args.model_kind == "history"
    if both and args.output_history is None:
        raise ValueError("--output-history is required with --model-kind both")
    model_dir = args.source / "models_saved" / ("Mdec" if history else "Mmixed")
    config = json.loads((model_dir / "conf.json").read_text())
    meta = args.metadata_root / "META"
    labels = json.loads((meta / "labels.json").read_text())
    raw_dates = json.loads((meta / "dates.json").read_text())
    geomfeat = json.loads((meta / "geomfeat.json").read_text())
    with (args.metadata_root / "normvals_tot.pkl").open("rb") as handle:
        norm = pickle.load(handle)

    year = args.year
    previous_year = str(int(year) - 1)
    calendar_dates, positions = acquisition_dates(year, raw_dates)
    prefix_lengths = month_prefix_lengths(calendar_dates, int(year))

    geometry_values = np.asarray(list(geomfeat.values()), dtype=np.float64)
    geom_mean = geometry_values.mean(axis=0).astype(np.float32)
    geom_std = geometry_values.std(axis=0, ddof=1).astype(np.float32)
    device = torch.device(args.device)
    history_dir = args.source / "models_saved" / "Mdec"
    history_config = json.loads((history_dir / "conf.json").read_text()) if both else None
    second_device = torch.device(args.second_device)
    started = time.monotonic()

    with zipfile.ZipFile(args.archive) as archive:
        member_prefix = f"{ARCHIVE_ROOT}/DATA/{year}/"
        available_archive_order = [
            name[len(member_prefix) : -4]
            for name in archive.NameToInfo
            if name.startswith(member_prefix) and name.endswith(".npy")
        ]
        available = sorted(available_archive_order)
        eligible = sorted(
            set(available) & set(labels[year]) & set(labels[previous_year]) & set(geomfeat)
        )
        excluded: set[str] = set()
        if args.exclude_npz is not None:
            with np.load(args.exclude_npz, allow_pickle=False) as exclusion:
                excluded = set(exclusion["field_ids"].astype(str).tolist())
            eligible = [field_id for field_id in eligible if field_id not in excluded]
        print(
            f"available={len(available)} eligible={len(eligible)} excluded={len(excluded)} "
            f"labels={len(labels[year])}",
            flush=True,
        )
        # Official loader shuffles the sorted on-disk field list, not labels.json.
        fold_map = official_fold_by_field(available, config["rdm_seed"])
        if args.selection_mode == "hash":
            selected = deterministic_subset(
                eligible, args.max_fields, f"{args.sample_salt}:{year}:hash"
            )
        else:
            eligible_set = set(eligible)
            selected = physical_block_subset(
                [field_id for field_id in available_archive_order if field_id in eligible_set],
                args.max_fields,
                f"{args.sample_salt}:{year}:physical-blocks",
                n_blocks=args.physical_blocks,
            )
        all_logits = np.empty((len(selected), 12, config["num_classes"]), dtype=np.float32)
        history_logits = np.empty_like(all_logits) if both else None
        preloaded: dict[str, np.ndarray] | None = None
        if not args.stream_by_fold:
            preloaded = {}
            ordered_members = sorted(
                (
                    (field_id, archive.getinfo(archive_member(year, field_id)))
                    for field_id in selected
                ),
                key=lambda pair: pair[1].header_offset,
            )
            if args.selection_mode == "physical_blocks":
                member_groups = np.array_split(
                    np.asarray(ordered_members, dtype=object), args.physical_blocks
                )
            else:
                member_groups = [np.asarray([pair], dtype=object) for pair in ordered_members]
            index = 0
            for member_group in member_groups:
                pairs = [(str(pair[0]), pair[1]) for pair in member_group.tolist()]
                raw_members = bulk_read_members(archive, [pair[1] for pair in pairs])
                for (field_id, _), raw in zip(pairs, raw_members):
                    preloaded[field_id] = np.load(io.BytesIO(raw), allow_pickle=False)
                index += len(pairs)
                if index % args.progress_every == 0 or index == len(ordered_members):
                    elapsed = time.monotonic() - started
                    print(
                        f"phase=preload done={index}/{len(ordered_members)} "
                        f"elapsed={elapsed / 60:.1f}m rate={index / max(elapsed, 1e-6):.1f} fields/s",
                        flush=True,
                    )
        executor = ThreadPoolExecutor(max_workers=2) if both else None
        total_done = 0
        for fold in range(N_FOLDS):
            sample_indices = [
                i for i, field_id in enumerate(selected) if fold_map[field_id] == fold
            ]
            checkpoint = model_dir / f"Fold_{fold + 1}" / "model.pth.tar"
            model = model_from_config(args.source, config, checkpoint, history, device)
            history_model = None
            if both:
                history_model = model_from_config(
                    args.source,
                    history_config,
                    history_dir / f"Fold_{fold + 1}" / "model.pth.tar",
                    True,
                    second_device,
                )
            completed = 0
            for indices in inference_batches(sample_indices, args.batch_size):
                fields = []
                for sample_index in indices:
                    field_id = selected[sample_index]
                    if preloaded is None:
                        raw = archive.read(archive_member(year, field_id))
                        x0 = np.load(io.BytesIO(raw), allow_pickle=False)
                    else:
                        x0 = preloaded[field_id]
                    fields.append(
                        prepare_field(
                            x0,
                            field_id,
                            geomfeat,
                            geom_mean,
                            geom_std,
                            int(labels[previous_year][field_id]),
                            int(config["num_classes"]),
                            norm,
                        )
                    )
                if both:
                    current_future = executor.submit(
                        batch_logits,
                        model,
                        fields,
                        positions,
                        prefix_lengths,
                        False,
                        device,
                    )
                    history_future = executor.submit(
                        batch_logits,
                        history_model,
                        fields,
                        positions,
                        prefix_lengths,
                        True,
                        second_device,
                    )
                    all_logits[indices] = current_future.result()
                    history_logits[indices] = history_future.result()
                else:
                    all_logits[indices] = batch_logits(
                        model, fields, positions, prefix_lengths, history, device
                    )
                completed += len(indices)
                total_done += len(indices)
                if completed % args.progress_every < len(indices) or completed == len(
                    sample_indices
                ):
                    elapsed = time.monotonic() - started
                    rate = total_done / max(elapsed, 1e-6)
                    print(
                        f"kind={args.model_kind} fold={fold + 1}/5 fold_done={completed}/{len(sample_indices)} "
                        f"elapsed={elapsed / 60:.1f}m rate={rate:.1f} fields/s",
                        flush=True,
                    )
            del model
            if history_model is not None:
                del history_model
            torch.cuda.empty_cache()
        if executor is not None:
            executor.shutdown(wait=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        logits=all_logits,
        labels=np.asarray([labels[year][field_id] for field_id in selected], dtype=np.int16),
        previous_labels=np.asarray(
            [labels[previous_year][field_id] for field_id in selected], dtype=np.int16
        ),
        field_ids=np.asarray(selected),
        official_folds=np.asarray([fold_map[field_id] for field_id in selected], dtype=np.int8),
        prefix_lengths=prefix_lengths,
        acquisition_dates=np.asarray([observed.isoformat() for observed in calendar_dates]),
        year=np.asarray(year),
        model_kind=np.asarray(args.model_kind),
        selection_mode=np.asarray(args.selection_mode),
        physical_blocks=np.asarray(args.physical_blocks),
        sample_salt=np.asarray(args.sample_salt),
        excluded_field_count=np.asarray(len(excluded)),
    )
    if both:
        args.output_history.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output_history,
            logits=history_logits,
            labels=np.asarray([labels[year][field_id] for field_id in selected], dtype=np.int16),
            previous_labels=np.asarray(
                [labels[previous_year][field_id] for field_id in selected], dtype=np.int16
            ),
            field_ids=np.asarray(selected),
            official_folds=np.asarray([fold_map[field_id] for field_id in selected], dtype=np.int8),
            prefix_lengths=prefix_lengths,
            acquisition_dates=np.asarray([observed.isoformat() for observed in calendar_dates]),
            year=np.asarray(year),
            model_kind=np.asarray("history"),
            selection_mode=np.asarray(args.selection_mode),
            physical_blocks=np.asarray(args.physical_blocks),
            sample_salt=np.asarray(args.sample_salt),
            excluded_field_count=np.asarray(len(excluded)),
        )
    print(
        f"wrote={args.output} fields={len(selected)} elapsed={(time.monotonic() - started) / 60:.1f}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
