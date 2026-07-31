"""Pure, dependency-light helpers shared by NRW B0 packing and training."""
from __future__ import annotations

import hashlib
import subprocess
from datetime import date, timedelta
from pathlib import Path

S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def grid_dates(year: int, step_days: int) -> list[date]:
    current = date(year, 1, 1)
    output = []
    while current.year == year:
        output.append(current)
        current += timedelta(days=step_days)
    return output
