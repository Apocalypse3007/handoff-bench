#!/usr/bin/env bash
# Download the MIMIC-IV Demo v2.2 and eICU-CRD Demo v2.0.1 tables used by HandoffBench (open access, ODbL).
# Idempotent: files already matching the official PhysioNet SHA256SUMS.txt are skipped; partial files resume.
# Sources and file lists live in configs/data.yaml. Prints row counts per table afterwards.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/Scripts/python.exe"
[[ -x "$PY" ]] || PY="$ROOT/.venv/bin/python"
[[ -x "$PY" ]] || { echo "ERROR: project venv not found; run 'uv venv --python 3.11 .venv && make install'" >&2; exit 1; }

cd "$ROOT"
"$PY" -m handoffbench.cli data download
"$PY" -I "$ROOT/scripts/count_rows.py" "$ROOT/data/raw"
