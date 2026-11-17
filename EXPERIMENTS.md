# Experiment log

Results of the extra experiments on the `experiments/hyperparams-and-splits` branch.
The baseline is the submitted run: 80/20 split, seed 221 (see `artifacts/results.json`).

## 1. Revised hyperparameter grids (`02_tune.py --v2`)

| Model | v1 best params | v1 CV AUC | v1 test AUC | v2 best params | v2 CV AUC | v2 test AUC |
|---|---|---|---|---|---|---|
| Ridge LR | C=0.01 | 0.7567 | 0.7491 | | | |
| Lasso LR | C=0.1 | 0.7568 | 0.7491 | | | |
| Elastic Net LR | C=0.1, l1_ratio=0.5 | 0.7534 | 0.7462 | | | |
| Random Forest | leaf=20, sqrt | 0.7555 | 0.7484 | | | |
| XGBoost | depth 4, lr 0.1, 499 trees | 0.7752 | 0.7681 | | | |

Model selection used CV AUC only; the test column is reported, not used for choosing.

## 2. Split sensitivity (`05_split_sensitivity.py`)

Test AUC across 3 seeds per test size, with the tuned v1 hyperparameters:

| Model | Test share | Mean AUC | SD | Min | Max |
|---|---|---|---|---|---|
| Ridge LR | 0.1 | | | | |
| Ridge LR | 0.2 | | | | |
| Ridge LR | 0.3 | | | | |
| XGBoost | 0.1 | | | | |
| XGBoost | 0.2 | | | | |
| XGBoost | 0.3 | | | | |

Training-size curve: see `figures/split_sensitivity.png`.

## Notes

- 
