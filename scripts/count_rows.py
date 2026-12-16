"""Print data-row counts for every CSV / CSV.GZ table under a directory (stdlib only)."""

from __future__ import annotations

import csv
import gzip
import sys
from pathlib import Path


def count_rows(path: Path) -> int:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader, None)  # header
        return sum(1 for _ in reader)


def main(root: str) -> None:
    csv.field_size_limit(10**9)
    files = sorted(p for p in Path(root).rglob("*") if p.name.endswith((".csv", ".csv.gz")))
    if not files:
        print(f"No CSV files found under {root}")
        sys.exit(1)
    for p in files:
        print(f"{count_rows(p):>10,d}  {p.relative_to(root).as_posix()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
