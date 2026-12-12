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
from sklearn.model_selection import ParameterSampler, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ART, N_JOBS, SEED, Y, linear_preprocessor, load, tree_preprocessor

fam = sys.argv[1]
protected = "--no-protected" not in sys.argv
tag = fam + ("" if protected else "_noprot")
tr, te, feats = load(protected=protected)
X, y = tr[feats], tr[Y].values
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
folds = list(skf.split(X, y))


def grid():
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


def make(params, df):
    # df: the rows the preprocessor is fitted on. Column choices made from data (which
    # columns get log1p) must come from the same rows, never from a validation fold.
    if fam == "ridge":
        est, pre = LogisticRegression(C=params["C"], max_iter=3000), linear_preprocessor
    elif fam == "lasso":
        est = LogisticRegression(C=params["C"], l1_ratio=1, solver="liblinear", tol=1e-3)
        pre = linear_preprocessor
    elif fam == "enet":
        est = LogisticRegression(C=params["C"], l1_ratio=params["l1_ratio"], solver="saga",
                                 max_iter=1000, tol=1e-3)
        pre = linear_preprocessor
    elif fam == "rf":
        est = RandomForestClassifier(n_estimators=300, max_samples=0.5, n_jobs=N_JOBS,
                                     random_state=SEED, **params)
        pre = tree_preprocessor
    elif fam == "xgb":
        est = XGBClassifier(n_estimators=params.get("n_estimators", 1500), learning_rate=0.1,
                            tree_method="hist", n_jobs=N_JOBS, random_state=SEED,
                            eval_metric="auc", early_stopping_rounds=None if "n_estimators" in params else 50,
                            **{k: v for k, v in params.items() if k != "n_estimators"})
        pre = tree_preprocessor
    return Pipeline([("pre", pre(df, feats)), ("m", est)])


def metrics(yt, p):
    return dict(auc=roc_auc_score(yt, p), prauc=average_precision_score(yt, p),
                brier=brier_score_loss(yt, p))


results = []
best = None
for params in grid():
    t0 = time.time()
    fold_m, oof, iters, solver_iters = [], np.zeros(len(y)), [], []
    for tri, vai in folds:
        pipe = make(params, X.iloc[tri])
        if fam == "xgb":
            # Early stopping gets its own rows, held out from the fold's training part.
            # Stopping on the validation fold and then scoring that same fold would make the
            # CV AUC (and the OOF predictions used for calibration) optimistic.
            fit_i, stop_i = train_test_split(tri, test_size=0.1, stratify=y[tri], random_state=SEED)
            pre = pipe.named_steps["pre"].fit(X.iloc[fit_i])
            Xfit, Xstop, Xva = (pre.transform(X.iloc[i]) for i in (fit_i, stop_i, vai))
            m = pipe.named_steps["m"]
            m.fit(Xfit, y[fit_i], eval_set=[(Xstop, y[stop_i])], verbose=False)
            iters.append(m.best_iteration + 1)
            p = m.predict_proba(Xva, iteration_range=(0, m.best_iteration + 1))[:, 1]
        else:
            pipe.fit(X.iloc[tri], y[tri])
            p = pipe.predict_proba(X.iloc[vai])[:, 1]
            if hasattr(pipe.named_steps["m"], "n_iter_"):
                solver_iters.append(int(np.max(pipe.named_steps["m"].n_iter_)))
        oof[vai] = p
        fold_m.append(metrics(y[vai], p))
    row = dict(params=params, secs=round(time.time() - t0, 1),
               **{f"{k}_mean": float(np.mean([f[k] for f in fold_m])) for k in fold_m[0]},
               **{f"{k}_sd": float(np.std([f[k] for f in fold_m], ddof=1)) for k in fold_m[0]})
    if iters:
        row["best_iters"] = iters
    if solver_iters:
        # A fold whose solver used all max_iter iterations did not converge.
        max_iter = pipe.named_steps["m"].max_iter
        row["solver_iters"] = solver_iters
        row["converged"] = all(n < max_iter for n in solver_iters)
    results.append(row)
    print(json.dumps(row), flush=True)
    if best is None or row["auc_mean"] > best[0]["auc_mean"]:
        best = (row, oof)
    (ART / f"cv_{tag}.json").write_text(json.dumps(results, indent=2))

row, oof = best
params = dict(row["params"])
if fam == "xgb":
    params["n_estimators"] = int(np.mean(row["best_iters"]))
final = make(params, X).fit(X, y)
p_test = final.predict_proba(te[feats])[:, 1]
np.save(ART / f"oof_{tag}.npy", oof)
np.save(ART / f"test_{tag}.npy", p_test)
joblib.dump(final, ART / f"model_{tag}.joblib", compress=3)
summary = dict(family=tag, best_params=params, cv=row, test=metrics(te[Y].values, p_test))
(ART / f"best_{tag}.json").write_text(json.dumps(summary, indent=2))
print("BEST", json.dumps(summary), flush=True)
