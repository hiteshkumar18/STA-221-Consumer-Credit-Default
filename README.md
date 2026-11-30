# STA 221 — Predicting consumer credit default (Home Credit)

Data: Kaggle "Home Credit Default Risk" — `application_train.csv` and `bureau.csv`
(https://www.kaggle.com/c/home-credit-default-risk/data). Put both in a `data/` folder
at the top of the repository.

Requirements: Python 3.10+, pandas, pyarrow, scikit-learn (≥1.4), xgboost, shap, imbalanced-learn, matplotlib, joblib.

Run in order:

    python src/01_prepare.py            # clean, bureau roll-up, 80/20 stratified split
    python src/02_tune.py xgb           # 5-fold CV tuning + test predictions, one family per call
    python src/02_tune.py ridge
    python src/02_tune.py rf
    python src/02_tune.py lasso
    python src/02_tune.py enet
    python src/03_imbalance.py          # none vs class weights vs SMOTE; no-demographics ablation
    python src/04_evaluate.py           # bootstrap CIs, calibration, thresholds, SHAP, fairness, figures

Runtime: about 3 hours on 2 CPU cores (XGBoost and Random Forest tuning dominate).

Outputs in `artifacts/`: `results.json` (every number on the slides), `cv_*.json` (all CV
configurations), `best_*.json`, `imbalance_cv.json`, `fairness_table.csv`, `prep_log.json`.
Figures in `figures/`.

Leakage rules: all tuning by stratified 5-fold CV on training data; preprocessing and SMOTE
fitted inside folds; calibrators and decision thresholds fitted on out-of-fold training
predictions; the test set is only scored.
