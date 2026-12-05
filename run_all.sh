#!/usr/bin/env bash
# Run the whole pipeline: every notebook in numerical order, saving results into the notebooks.
# Usage (from the running-hr folder):  ./run_all.sh
# Requires data/raw/endomondoHR_proper.json (see data/README.md).
set -euo pipefail
cd "$(dirname "$0")/notebooks"

for nb in [0-9][0-9]_*.ipynb; do
    echo "=== $(date +%H:%M:%S)  running $nb"
    uv run python -m nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.kernel_name=python3 \
        --ExecutePreprocessor.timeout=-1 \
        "$nb"
done
echo "=== $(date +%H:%M:%S)  all notebooks finished"
