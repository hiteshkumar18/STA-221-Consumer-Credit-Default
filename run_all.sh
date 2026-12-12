#!/usr/bin/env bash
# Run the whole pipeline in order. Needs data/application_train.csv and data/bureau.csv.
# Set N_JOBS to use more CPU cores (default 2).
set -euo pipefail
cd "$(dirname "$0")"

python src/01_prepare.py
for fam in xgb ridge rf lasso enet; do
    python src/02_tune.py "$fam"
done
python src/03_imbalance.py   # needs best_ridge.json and best_xgb.json from 02_tune.py
python src/04_evaluate.py    # needs every family's oof_/test_ .npy and model_ .joblib files
