"""Writers for aggregate result tables (rows indexed by parameter setting, never by date)."""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Sequence

from src import config


def results_path(name: str) -> str:
    """Path of ``name`` inside the results directory (created if missing)."""
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    return os.path.join(config.RESULTS_DIR, name)


def write_table(name: str, rows: Sequence[dict[str, Any]]) -> str:
    """Write a list of homogeneous dict rows as CSV; returns the path."""
    if not rows:
        raise ValueError("no rows to write")
    path = results_path(name)
    cols = list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    return path


def write_json(name: str, obj: dict[str, Any]) -> str:
    """Write a summary dict as JSON; returns the path."""
    path = results_path(name)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=float)
    return path
