#!/usr/bin/env bash
set -euo pipefail

# Reproducible seed-controlled benchmark suite for HiBSO.
# Run from the root of `ready_HiBSO/code/` after installing dependencies and downloading public data.

echo "[1/4] Verifying public external datasets..."
python scripts/download_public_data.py --verify-only

echo "[2/4] Running unit tests..."
pytest tests/ -q

echo "[3/4] Running fast synthetic smoke test..."
python scripts/run_smoke_test.py

echo "[4/4] Verifying manuscript metrics against frozen registry..."
if [ -f "../latex/main.tex" ]; then
  python scripts/verify_facts.py --latex ../latex
else
  echo "Skipping verify_facts.py (../latex/main.tex not found in standalone clone)"
fi

echo "Done."

