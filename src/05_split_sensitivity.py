"""How much do the headline results depend on the particular train/test split?

Part A (split sensitivity): re-split the cleaned data with several test sizes and seeds,
refit Ridge LR and XGBoost with their tuned hyperparameters, and score each test set.

Part B (training-size curve): keep the original test set fixed and refit on stratified
subsamples of the training set, to see how much the models gain from more data.

Hyperparameters are read from best_ridge.json / best_xgb.json and not re-tuned, so the test
set is still only scored. Outputs: split_sensitivity.json in ART_DIR (default artifacts/)
and figures/split_sensitivity.png.

    python src/05_split_sensitivity.py                 # full run
    python src/05_split_sensitivity.py --seeds 1 2     # fewer repeats
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ART, SEED, Y, linear_preprocessor, load, tree_preprocessor

ap = argparse.ArgumentParser()
ap.add_argument("--test-sizes", type=float, nargs="+", default=[0.1, 0.2, 0.3])
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--train-fracs", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
ap.add_argument("--params-dir", default=str(Path(__file__).resolve().parents[1] / "artifacts"),
                help="folder holding best_ridge.json and best_xgb.json (default: the submitted ones)")
args = ap.parse_args()

FIG = Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
PAR = Path(args.params_dir)
ridge_p = json.load(open(PAR / "best_ridge.json"))["best_params"]
xgb_p = json.load(open(PAR / "best_xgb.json"))["best_params"]

tr0, te0, feats = load()
full = pd.concat([tr0, te0], ignore_index=True)


def fit_score(model, tr, te):
    t0 = time.time()
    if model == "ridge":
        pre = linear_preprocessor(tr, feats)
        m = LogisticRegression(C=ridge_p["C"], max_iter=3000)
    else:
        pre = tree_preprocessor(tr, feats)
        m = XGBClassifier(learning_rate=xgb_p.get("learning_rate", 0.1), tree_method="hist",
                          n_jobs=2, random_state=SEED,
                          **{k: v for k, v in xgb_p.items() if k != "learning_rate"})
    m.fit(pre.fit_transform(tr[feats]), tr[Y].values)
    p = m.predict_proba(pre.transform(te[feats]))[:, 1]
    yt = te[Y].values
    return dict(model=model, n_train=len(tr), n_test=len(te),
                auc=roc_auc_score(yt, p), prauc=average_precision_score(yt, p),
                brier=brier_score_loss(yt, p), secs=round(time.time() - t0, 1))


out = dict(split=[], train_size=[])
dest = ART / "split_sensitivity.json"

# Part A: different test sizes and seeds
for ts in args.test_sizes:
    for seed in args.seeds:
        tr, te = train_test_split(full, test_size=ts, stratify=full[Y], random_state=seed)
        for model in ["ridge", "xgb"]:
            row = dict(test_size=ts, seed=seed, **fit_score(model, tr, te))
            out["split"].append(row)
            print(json.dumps(row), flush=True)
            json.dump(out, open(dest, "w"), indent=2)

# Part B: smaller training sets, original test set
for frac in args.train_fracs:
    tr = tr0 if frac >= 1 else train_test_split(
        tr0, train_size=frac, stratify=tr0[Y], random_state=SEED)[0]
    for model in ["ridge", "xgb"]:
        row = dict(train_frac=frac, **fit_score(model, tr, te0))
        out["train_size"].append(row)
        print(json.dumps(row), flush=True)
        json.dump(out, open(dest, "w"), indent=2)

# Summary and figure
a = pd.DataFrame(out["split"])
summ = (a.groupby(["model", "test_size"]).auc.agg(["mean", "std", "min", "max"])
        .reset_index().to_dict(orient="records"))
out["split_summary"] = summ
json.dump(out, open(dest, "w"), indent=2)

names = {"ridge": "Ridge LR", "xgb": "XGBoost"}
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for i, model in enumerate(["ridge", "xgb"]):
    d = a[a.model == model]
    off = (i - 0.5) * 0.012
    ax[0].scatter(d.test_size + off, d.auc, label=names[model], alpha=0.8)
b = pd.DataFrame(out["train_size"])
for model in ["ridge", "xgb"]:
    d = b[b.model == model].sort_values("n_train")
    ax[1].plot(d.n_train, d.auc, marker="o", label=names[model])
ax[0].set(xlabel="Test-set share", ylabel="Test AUC", title="AUC across re-splits (one dot per seed)")
ax[1].set(xlabel="Training rows", ylabel="Test AUC (original test set)", title="Training-size curve",
          xscale="log")
for x in ax:
    x.legend(frameon=False)
    x.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "split_sensitivity.png", dpi=150)
print(json.dumps(summ, indent=2))
