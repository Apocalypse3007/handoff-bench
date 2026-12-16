#!/usr/bin/env bash
# Download MIMIC-IV Demo v2.2 and eICU-CRD Demo v2.0.1 from PhysioNet (open access, ODbL).
# Idempotent: wget -N skips files that are already up to date, -c resumes partial files.
# Prints row counts per table afterwards.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW"

WGET="$(command -v wget || true)"
if [[ -z "$WGET" && -x /c/msys64/usr/bin/wget ]]; then WGET=/c/msys64/usr/bin/wget; fi
if [[ -z "$WGET" ]]; then
  echo "ERROR: wget not found. Install it (e.g. msys2 'pacman -S wget') and re-run." >&2
  exit 1
fi

cd "$RAW"
"$WGET" -q -r -N -c -np -nH --cut-dirs=3 -R "index.html*" https://physionet.org/files/mimic-iv-demo/2.2/ -P mimic_demo
"$WGET" -q -r -N -c -np -nH --cut-dirs=3 -R "index.html*" https://physionet.org/files/eicu-crd-demo/2.0.1/ -P eicu_demo

PY="$ROOT/.venv/Scripts/python.exe"
[[ -x "$PY" ]] || PY="$ROOT/.venv/bin/python"
[[ -x "$PY" ]] || PY="$(command -v python3 || command -v python)"
"$PY" -I "$ROOT/scripts/count_rows.py" "$RAW"
