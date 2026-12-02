"""Validate supervised SimCSE triplet CSV files (sent0, sent1, sent2)."""

from __future__ import annotations

import csv
from pathlib import Path


EXPECTED_HEADER = ["sent0", "sent1", "sent2"]


def validate_file(path: str | Path) -> int:
    """Validate header and non-empty 3-column triplets; return triplet count."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Training file not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"Training file is empty: {csv_path}") from exc
        if header != EXPECTED_HEADER:
            raise ValueError(f"Expected header {EXPECTED_HEADER}, got {header}")

        count = 0
        for line_no, row in enumerate(reader, start=2):
            if len(row) != 3:
                raise ValueError(f"{csv_path}:{line_no}: expected 3 columns, got {len(row)}")
            if not all(cell.strip() for cell in row):
                raise ValueError(f"{csv_path}:{line_no}: empty field in triplet")
            count += 1

    if count == 0:
        raise ValueError(f"Training file has no data rows: {csv_path}")
    return count
