import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ART, SEED, Y, linear_preprocessor, load, tree_preprocessor

fam = sys.argv[1]
protected = "--no-protected" not in sys.argv
# --v2 runs the revised search spaces below and saves under *_v2 names,
# leaving the original v1 results untouched.
V2 = "--v2" in sys.argv
tag = fam + ("" if protected else "_noprot") + ("_v2" if V2 else "")
tr, te, feats = load(protected=protected)
X, y = tr[feats], tr[Y].values
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
folds = list(skf.split(X, y))


def grid_v2():
    # Centred on the v1 winners, and extended where a v1 winner sat on the edge of its grid.
    if fam == "ridge":  # v1 best C=0.01: finer steps around it
        return [dict(C=c) for c in [0.003, 0.01, 0.03, 0.1]]
    if fam == "lasso":  # v1 best C=0.1 was the largest value tried
        return [dict(C=c) for c in [0.05, 0.1, 0.2, 0.5]]
    if fam == "enet":  # v1 fixed l1_ratio=0.5; now vary it too
        return [dict(C=c, l1_ratio=r) for c in [0.1, 0.3] for r in [0.2, 0.8]]
    if fam == "rf":  # v1 best min_samples_leaf=20 was the smallest tried; more trees
        return [dict(n_estimators=500, min_samples_leaf=l, max_features=f)
                for l in [5, 10, 20] for f in ["sqrt", 0.1]]
    if fam == "xgb":  # half the learning rate, more draws, space around v1 best
        space = dict(max_depth=[3, 4, 5], min_child_weight=[5, 10, 20],
                     subsample=[0.8, 0.9, 1.0], colsample_bytree=[0.5, 0.7],
                     reg_lambda=[5, 10, 20], gamma=[0.5, 1, 2])
        return [dict(p, learning_rate=0.05)
                for p in ParameterSampler(space, n_iter=10, random_state=SEED)]


def grid():
    if V2:
        return grid_v2()
    if fam == "ridge":
        return [dict(C=c) for c in [0.001, 0.01, 0.1, 1.0]]
    if fam == "lasso":
        return [dict(C=c) for c in [0.005, 0.02, 0.1]]
    if fam == "enet":
        return [dict(C=c, l1_ratio=0.5) for c in [0.005, 0.02, 0.1]]
    if fam == "rf":
        return [dict(min_samples_leaf=l, max_features=f) for l in [20, 60] for f in ["sqrt", 0.2]]
    if fam == "xgb":
        space = dict(max_depth=[3, 4, 5, 6], min_child_weight=[1, 10, 40],
                     subsample=[0.7, 0.9], colsample_bytree=[0.4, 0.7],
                     reg_lambda=[1, 10], gamma=[0, 1])
        return list(ParameterSampler(space, n_iter=6, random_state=SEED))


def make(params):
    if fam == "ridge":
        est, pre = LogisticRegression(C=params["C"], max_iter=3000), linear_preprocessor
    elif fam == "lasso":
        est = LogisticRegression(C=params["C"], l1_ratio=1, solver="liblinear", tol=1e-3)
        pre = linear_preprocessor
    elif fam == "enet":
        est = LogisticRegression(C=params["C"], l1_ratio=params["l1_ratio"], solver="saga",
                                 max_iter=100, tol=3e-3)
        pre = linear_preprocessor
    elif fam == "rf":
        est = RandomForestClassifier(max_samples=0.5, n_jobs=2, random_state=SEED,
                                     **{"n_estimators": 300, **params})
        pre = tree_preprocessor
    elif fam == "xgb":
        lr = params.get("learning_rate", 0.1)
        est = XGBClassifier(n_estimators=params.get("n_estimators", 1500 if lr >= 0.1 else 3000),
                            learning_rate=lr, tree_method="hist", n_jobs=2, random_state=SEED,
                            eval_metric="auc",
                            early_stopping_rounds=None if "n_estimators" in params else (50 if lr >= 0.1 else 100),
                            **{k: v for k, v in params.items() if k not in ("n_estimators", "learning_rate")})
        pre = tree_preprocessor
    return Pipeline([("pre", pre(tr, feats)), ("m", est)])


def metrics(yt, p):
    return dict(auc=roc_auc_score(yt, p), prauc=average_precision_score(yt, p),
                brier=brier_score_loss(yt, p))


results = []
best = None
for params in grid():
    t0 = time.time()
    fold_m, oof, iters = [], np.zeros(len(y)), []
    for tri, vai in folds:
        pipe = make(params)
        if fam == "xgb":
            pre = pipe.named_steps["pre"].fit(X.iloc[tri])
            Xtr, Xva = pre.transform(X.iloc[tri]), pre.transform(X.iloc[vai])
            m = pipe.named_steps["m"]
            m.fit(Xtr, y[tri], eval_set=[(Xva, y[vai])], verbose=False)
            iters.append(m.best_iteration + 1)
            p = m.predict_proba(Xva, iteration_range=(0, m.best_iteration + 1))[:, 1]
        else:
            pipe.fit(X.iloc[tri], y[tri])
            p = pipe.predict_proba(X.iloc[vai])[:, 1]
        oof[vai] = p
        fold_m.append(metrics(y[vai], p))
    row = dict(params=params, secs=round(time.time() - t0, 1),
               **{f"{k}_mean": float(np.mean([f[k] for f in fold_m])) for k in fold_m[0]},
               **{f"{k}_sd": float(np.std([f[k] for f in fold_m], ddof=1)) for k in fold_m[0]})
    if iters:
        row["best_iters"] = iters
    results.append(row)
    print(json.dumps(row), flush=True)
    if best is None or row["auc_mean"] > best[0]["auc_mean"]:
        best = (row, oof)
    json.dump(results, open(ART / f"cv_{tag}.json", "w"), indent=2)

row, oof = best
params = dict(row["params"])
if fam == "xgb":
    params["n_estimators"] = int(np.mean(row["best_iters"]))
final = make(params).fit(X, y)
p_test = final.predict_proba(te[feats])[:, 1]
np.save(ART / f"oof_{tag}.npy", oof)
np.save(ART / f"test_{tag}.npy", p_test)
joblib.dump(final, ART / f"model_{tag}.joblib", compress=3)
summary = dict(family=tag, best_params=params, cv=row, test=metrics(te[Y].values, p_test))
json.dump(summary, open(ART / f"best_{tag}.json", "w"), indent=2)
print("BEST", json.dumps(summary), flush=True)
