import json
import sys
import time
from pathlib import Path

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ART, N_JOBS, SEED, Y, linear_preprocessor, load, tree_preprocessor

ridge = json.loads((ART / "best_ridge.json").read_text())["best_params"]
xgbp = json.loads((ART / "best_xgb.json").read_text())["best_params"]
tr, te, feats = load()
X, y = tr[feats], tr[Y].values
folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
pos_w = float((y == 0).sum() / (y == 1).sum())


def lr(w):
    return LogisticRegression(C=ridge["C"], max_iter=3000, class_weight="balanced" if w else None)


def xgb(w):
    return XGBClassifier(learning_rate=0.1, tree_method="hist", n_jobs=N_JOBS, random_state=SEED,
                         scale_pos_weight=pos_w if w else 1.0, **xgbp)


ONLY = sys.argv[1:] or ["ridge", "xgb"]
# Keep earlier rows for models not re-run in this call.
IMB = ART / "imbalance_cv.json"
prev = json.loads(IMB.read_text()) if IMB.exists() else []
rows = [r for r in prev if r["model"] not in ONLY]
for model in [m for m in ["ridge", "xgb"] if m in ONLY]:
    for strat in ["none", "class_weight", "smote"]:
        t0, fm = time.time(), []
        for tri, vai in folds:
            pre = (linear_preprocessor if (model == "ridge" or strat == "smote") else tree_preprocessor)(X.iloc[tri], feats)
            Xtr = pre.fit_transform(X.iloc[tri]); Xva = pre.transform(X.iloc[vai]); ytr = y[tri]
            if strat == "smote":
                Xtr, ytr = SMOTE(random_state=SEED, k_neighbors=5).fit_resample(Xtr, ytr)
            m = (lr if model == "ridge" else xgb)(strat == "class_weight").fit(Xtr, ytr)
            p = m.predict_proba(Xva)[:, 1]
            fm.append(dict(auc=roc_auc_score(y[vai], p), prauc=average_precision_score(y[vai], p),
                           brier=brier_score_loss(y[vai], p), mean_pred=float(p.mean())))
        row = dict(model=model, strategy=strat, secs=round(time.time() - t0, 1),
                   **{f"{k}_mean": float(np.mean([f[k] for f in fm])) for k in fm[0]},
                   **{f"{k}_sd": float(np.std([f[k] for f in fm], ddof=1)) for k in fm[0]})
        rows.append(row)
        print(json.dumps(row), flush=True)
        IMB.write_text(json.dumps(rows, indent=2))

if "xgb" not in ONLY:
    sys.exit(0)
tr2, te2, feats2 = load(protected=False)
X2 = tr2[feats2]
oof = np.zeros(len(y))
for tri, vai in folds:
    pre = tree_preprocessor(X2.iloc[tri], feats2)
    m = xgb(False).fit(pre.fit_transform(X2.iloc[tri]), y[tri])
    oof[vai] = m.predict_proba(pre.transform(X2.iloc[vai]))[:, 1]
pre = tree_preprocessor(X2, feats2)
m = xgb(False).fit(pre.fit_transform(X2), y)
pt = m.predict_proba(pre.transform(te2[feats2]))[:, 1]
np.save(ART / "oof_xgb_noprot.npy", oof)
np.save(ART / "test_xgb_noprot.npy", pt)
ablation = dict(cv_auc=roc_auc_score(y, oof), test_auc=roc_auc_score(te2[Y], pt), n_features=len(feats2))
(ART / "best_xgb_noprot.json").write_text(json.dumps(ablation, indent=2))
print("ablation done", roc_auc_score(te2[Y], pt), flush=True)
