# STA 221 — Predicting consumer credit default (Home Credit)

Data: Kaggle "Home Credit Default Risk" — `application_train.csv` and `bureau.csv`
(https://www.kaggle.com/c/home-credit-default-risk/data). Put both in a `data/` folder
at the top of the repository.

Requirements: Python 3.10+ and the packages in `requirements.txt`
(`pip install -r requirements.txt`). scikit-learn must be 1.8 or newer: the lasso and
elastic-net models set their penalty with `l1_ratio` only, which older versions ignore.

Run everything with `./run_all.sh`, or step by step in this order:

    python src/01_prepare.py            # clean, bureau roll-up, 80/20 stratified split
    python src/02_tune.py xgb           # 5-fold CV tuning + test predictions, one family per call
    python src/02_tune.py ridge
    python src/02_tune.py rf
    python src/02_tune.py lasso
    python src/02_tune.py enet
    python src/03_imbalance.py          # none vs class weights vs SMOTE; no-demographics ablation
    python src/04_evaluate.py           # bootstrap CIs, calibration, thresholds, SHAP, fairness, figures

Random forest and XGBoost use 2 CPU cores by default. To use more, set `N_JOBS`, e.g.
`N_JOBS=8 python src/02_tune.py xgb`.

Outputs in `artifacts/`: `results.json` (every number on the slides), `cv_*.json` (all CV
configurations), `best_*.json`, `imbalance_cv.json`, `fairness_table.csv`, `prep_log.json`.
Figures in `figures/`.

Each step reads files written by the ones before it: `03_imbalance.py` needs `best_ridge.json`
and `best_xgb.json`, and `04_evaluate.py` needs the out-of-fold and test predictions
(`oof_*.npy`, `test_*.npy`) and fitted models (`model_*.joblib`) for all five families. Those
files, and the train/test parquet files, are gitignored, so on a fresh clone the figures and
`results.json` can only be rebuilt by running the whole pipeline.

Leakage rules: all tuning by stratified 5-fold CV on training data; preprocessing and SMOTE
fitted inside folds; XGBoost early stopping uses 10% of each fold's training part, never the
validation fold; calibrators and decision thresholds fitted on out-of-fold training
predictions; the test set is only scored.

Design notes:

- Linear models drop `FLAG_OWN_CAR`: it duplicates the missing-value indicator for
  `OWN_CAR_AGE` (car age is missing almost exactly when there is no car). Tree models keep it.
- The no-demographics ablation (`--no-protected`, `best_xgb_noprot.json`) removes only
  `CODE_GENDER`, `AGE_YEARS` and `EMPLOYED_TO_AGE` (see `PROTECTED` in `src/features.py`).
  Education, family status and other possible proxies stay in. The fairness table also
  reports education groups, but education is not removed in the ablation.
- In `03_imbalance.py`, XGBoost with SMOTE uses the linear-model preprocessing (log, impute,
  scale), because SMOTE cannot handle missing values. The XGBoost "none" and "class_weight"
  rows use the tree preprocessing, so the SMOTE row differs from them in preprocessing as
  well as in resampling.
