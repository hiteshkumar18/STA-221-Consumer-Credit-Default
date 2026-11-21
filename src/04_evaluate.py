import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ART, SEED, Y, load

FIG = ART.parent / "figures"
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)
tr, te, feats = load()
y_tr, y_te = tr[Y].values, te[Y].values
BASE = float(y_tr.mean())

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 14,
    "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.facecolor": "white"})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


FAMS = [("ridge", "Ridge LR"), ("lasso", "Lasso LR"), ("enet", "Elastic Net LR"),
        ("rf", "Random Forest"), ("xgb", "XGBoost")]
oof = {f: np.load(ART / f"oof_{f}.npy") for f, _ in FAMS}
pte = {f: np.load(ART / f"test_{f}.npy") for f, _ in FAMS}
best = {f: json.load(open(ART / f"best_{f}.json")) for f, _ in FAMS}
out = {}


def ece(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); q[0], q[-1] = -1, 2
    idx = np.digitize(p, q[1:-1])
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


B = 1000
boot_idx = [rng.integers(0, len(y_te), len(y_te)) for _ in range(B)]
tab = []
for f, name in FAMS:
    p = pte[f]
    aucs = np.array([roc_auc_score(y_te[i], p[i]) for i in boot_idx])
    tab.append(dict(model=name, cv_auc=best[f]["cv"]["auc_mean"], cv_auc_sd=best[f]["cv"]["auc_sd"],
                    test_auc=roc_auc_score(y_te, p), auc_lo=float(np.percentile(aucs, 2.5)),
                    auc_hi=float(np.percentile(aucs, 97.5)),
                    test_prauc=average_precision_score(y_te, p), test_brier=brier_score_loss(y_te, p),
                    params=best[f]["best_params"],
                    n_nonzero=(int((joblib.load(ART / f"model_{f}.joblib").named_steps["m"].coef_ != 0).sum())
                               if f in ("ridge", "lasso", "enet") else None)))
    out.setdefault("boot_auc", {})[f] = aucs
out["discrimination"] = tab
best_lr = max(["ridge", "lasso", "enet"], key=lambda f: roc_auc_score(y_te, pte[f]))
out["best_lr"] = best_lr
diffs = {}
for f in ["xgb", "rf"]:
    d = np.array([roc_auc_score(y_te[i], pte[f][i]) - roc_auc_score(y_te[i], pte[best_lr][i])
                  for i in boot_idx])
    diffs[f] = dict(diff=float(roc_auc_score(y_te, pte[f]) - roc_auc_score(y_te, pte[best_lr])),
                    lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                    p_le_0=float((d <= 0).mean()))
out["auc_diff_vs_best_lr"] = diffs
out.pop("boot_auc")

fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
for k, (f, name) in enumerate(FAMS):
    fpr, tpr, _ = roc_curve(y_te, pte[f]); pr, rc, _ = precision_recall_curve(y_te, pte[f])
    lab = f"{name} ({roc_auc_score(y_te, pte[f]):.3f})"
    ax[0].plot(fpr, tpr, color=C[k], lw=2, label=lab)
    keep = rc > 0.003
    ax[1].plot(rc[keep], pr[keep], color=C[k], lw=2, label=f"{name} ({average_precision_score(y_te, pte[f]):.3f})")
ax[0].plot([0, 1], [0, 1], color="#9c9c9c", lw=1, ls="--")
ax[1].axhline(BASE, color="#9c9c9c", lw=1, ls="--")
ax[1].text(0.02, BASE - 0.012, f"no-skill line = default rate {BASE:.1%}", ha="left", va="top", color=TXT2, fontsize=10)
ax[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve (test, AUC)")
ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve (test, PR-AUC)", ylim=(0, 0.8))
for a in ax: a.legend(loc="lower right" if a is ax[0] else "upper right", fontsize=10)
save(fig, "roc_pr")

def fit_cal(f, method):
    s = oof[f]
    if method == "platt":
        lg = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))
        m = LogisticRegression(C=1e6).fit(lg.reshape(-1, 1), y_tr)
        return lambda p: m.predict_proba(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1))[:, 1]
    m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y_tr)
    return m.predict


cal = []
calibrated = {}
for f, name in FAMS:
    row = dict(model=name, raw_brier=brier_score_loss(y_te, pte[f]), raw_ece=ece(y_te, pte[f]),
               raw_mean_pred=float(pte[f].mean()))
    for meth in ["platt", "isotonic"]:
        fn = fit_cal(f, meth); pc = fn(pte[f])
        calibrated[(f, meth)] = (fn, pc)
        row[f"{meth}_brier"] = brier_score_loss(y_te, pc); row[f"{meth}_ece"] = ece(y_te, pc)
        row[f"{meth}_auc"] = roc_auc_score(y_te, pc)
    cal.append(row)
out["calibration"] = cal
out["test_default_rate"] = float(y_te.mean())
out["brier_null"] = brier_score_loss(y_te, np.full(len(y_te), BASE))


def rel_curve(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); q[0], q[-1] = -1, 2
    idx = np.digitize(p, q[1:-1])
    return (np.array([p[idx == b].mean() for b in range(bins)]),
            np.array([y[idx == b].mean() for b in range(bins)]))


fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
for a, (f, title) in zip(ax, [("rf", "Random Forest"), ("xgb", "XGBoost")]):
    for k, (lab, p) in enumerate([("Raw", pte[f]), ("Platt", calibrated[(f, "platt")][1]),
                                  ("Isotonic", calibrated[(f, "isotonic")][1])]):
        mx, my = rel_curve(y_te, p)
        a.plot(mx, my, "-o", color=C[k], lw=2, ms=7, mec="white", mew=1.5,
               label=f"{lab}  (Brier {brier_score_loss(y_te, p):.4f}, ECE {ece(y_te, p):.4f})")
    a.plot([0, 0.6], [0, 0.6], color="#9c9c9c", lw=1, ls="--")
    a.set(xlim=(0, 0.6), ylim=(0, 0.6), xlabel="Mean predicted probability (decile)",
          ylabel="Observed default rate", title=f"{title}: reliability on test set")
    a.legend(loc="upper left", fontsize=10)
save(fig, "calibration")

best_tree = max(["xgb", "rf"], key=lambda f: roc_auc_score(y_te, pte[f]))
out["best_tree"] = best_tree
fn_iso = calibrated[(best_tree, "isotonic")][0]
oof_cal = fn_iso(oof[best_tree]); te_cal = calibrated[(best_tree, "isotonic")][1]


def confusion(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return tp, fp, fn, tn


def stats(y, p, t, ratio):
    tp, fp, fn, tn = confusion(y, p, t)
    return dict(threshold=float(t), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                fpr=fp / max(fp + tn, 1), flag_rate=(tp + fp) / len(y),
                accuracy=(tp + tn) / len(y), cost_per_app=(ratio * fn + fp) / len(y))


thr = {}
grid_t = np.linspace(0.01, 0.6, 300)
for ratio in [3, 5, 10]:
    costs = [(ratio * confusion(y_tr, oof_cal, t)[2] + confusion(y_tr, oof_cal, t)[1]) for t in grid_t]
    t_star = float(grid_t[int(np.argmin(costs))])
    thr[ratio] = dict(theory=1 / (1 + ratio), chosen_on_oof=t_star,
                      test_at_chosen=stats(y_te, te_cal, t_star, ratio),
                      test_at_050=stats(y_te, te_cal, 0.5, ratio),
                      test_approve_all_cost=ratio * float(y_te.mean()))
out["thresholds"] = thr

fig, ax = plt.subplots(figsize=(8.5, 5))
ratio = 5
tc = [stats(y_te, te_cal, t, ratio)["cost_per_app"] for t in grid_t]
ax.plot(grid_t, tc, color=C[0], lw=2)
ax.axvline(thr[5]["chosen_on_oof"], color=C[1], lw=2)
ax.axvline(0.5, color="#9c9c9c", lw=1, ls="--")
ax.axhline(ratio * y_te.mean(), color="#9c9c9c", lw=1, ls=":")
ax.text(thr[5]["chosen_on_oof"] + 0.01, max(tc) * 0.98, f"chosen t = {thr[5]['chosen_on_oof']:.2f}\n(from training OOF)",
        color=TXT, fontsize=10, va="top")
ax.text(0.505, min(tc) + 0.02, "default t = 0.50", color=TXT2, fontsize=10)
ax.text(0.59, ratio * y_te.mean() + 0.005, "approve everyone", color=TXT2, fontsize=10, ha="right", va="bottom")
ax.set(xlabel="Decision threshold on calibrated P(default)", ylabel="Expected cost per application\n(in units of one false-positive cost)",
       title="Test-set cost with FN:FP cost ratio 5:1")
save(fig, "threshold_cost")

GROUPS = [
    ("External credit scores", lambda c: c.startswith("EXT_SOURCE")),
    ("Bureau enquiries", lambda c: c.startswith("AMT_REQ_CREDIT_BUREAU")),
    ("Credit bureau history", lambda c: c.startswith("BUR_")),
    ("Demographics", lambda c: c.split("_")[0] in ("CODE", "CNT") or c.startswith(("AGE_YEARS", "NAME_EDUCATION", "NAME_FAMILY"))),
    ("Employment & income type", lambda c: c.startswith(("YEARS_EMPLOYED", "EMPLOYED", "NAME_INCOME", "OCCUPATION", "ORGANIZATION"))),
    ("Loan terms & affordability", lambda c: c.startswith(("AMT_", "CREDIT_TO", "ANNUITY_TO", "PAYMENT_RATE", "INCOME_PER", "NAME_CONTRACT"))),
    ("Social-circle defaults", lambda c: "SOCIAL_CIRCLE" in c),
    ("Region & address", lambda c: c.startswith(("REGION", "REG_", "LIVE_"))),
    ("Documents provided", lambda c: c.startswith("FLAG_DOCUMENT")),
    ("Housing & assets", lambda c: c.endswith(("_AVG", "_MODE")) or c.startswith(("FLAG_OWN", "NAME_HOUSING", "OWN_CAR"))),
    ("Contact & ID records", lambda c: c.startswith(("FLAG_", "YEARS_"))),
    ("Application timing", lambda c: c.startswith(("WEEKDAY", "HOUR", "NAME_TYPE_SUITE"))),
]


def group_of(c):
    c = c.replace("missingindicator_", "")
    for g, rule in GROUPS:
        if rule(c):
            return g
    return "Other"


xgb_pipe = joblib.load(ART / f"model_{best_tree}.joblib")
names = list(xgb_pipe.named_steps["pre"].get_feature_names_out())
samp = te.sample(5000, random_state=SEED)
Xs = xgb_pipe.named_steps["pre"].transform(samp[feats])
if best_tree == "xgb":
    sv = shap.TreeExplainer(xgb_pipe.named_steps["m"]).shap_values(Xs)
else:
    sv = shap.TreeExplainer(xgb_pipe.named_steps["m"]).shap_values(Xs)[..., 1]
mean_abs = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False)
grp = mean_abs.groupby([group_of(c) for c in mean_abs.index]).sum().sort_values(ascending=False)
out["shap_top15"] = mean_abs.head(15).round(4).to_dict()
out["shap_groups"] = (grp / grp.sum()).round(4).to_dict()

lr_pipe = joblib.load(ART / f"model_{best_lr}.joblib")
coef = pd.Series(lr_pipe.named_steps["m"].coef_[0], index=lr_pipe.named_steps["pre"].get_feature_names_out())
abs_coef = coef.abs().sort_values(ascending=False)
out["lr_top15"] = coef[abs_coef.index[:15]].round(4).to_dict()
lr_grp = abs_coef.groupby([group_of(c) for c in abs_coef.index]).sum()
out["lr_groups"] = (lr_grp / lr_grp.sum()).round(4).to_dict()
shared = [c for c in mean_abs.index[:20] if c in abs_coef.index]
out["top20_overlap"] = dict(shared=len(set(mean_abs.index[:20]) & set(abs_coef.index[:20])),
                            names=sorted(set(mean_abs.index[:20]) & set(abs_coef.index[:20])))

PRETTY = {"EXT_SOURCE_1": "External score 1", "EXT_SOURCE_2": "External score 2",
          "EXT_SOURCE_3": "External score 3", "PAYMENT_RATE": "Payment rate (annuity/credit)",
          "CREDIT_TO_GOODS": "Credit / goods price", "AMT_GOODS_PRICE": "Goods price",
          "AMT_CREDIT": "Credit amount", "AMT_ANNUITY": "Annuity amount", "AGE_YEARS": "Age (years)",
          "YEARS_EMPLOYED": "Years employed", "CODE_GENDER_M": "Sex = male", "CODE_GENDER_F": "Sex = female",
          "YEARS_ID_PUBLISH": "Years since ID issued", "EMPLOYED_TO_AGE": "Employed / age",
          "BUR_YEARS_SINCE_LAST": "Years since last bureau loan", "BUR_ACTIVE_DEBT_RATIO": "Bureau active debt ratio",
          "BUR_MAX_AMT_OVERDUE_EVER": "Bureau max overdue (ever)", "OWN_CAR_AGE": "Car age",
          "NAME_EDUCATION_TYPE_Higher education": "Education = higher",
          "YEARS_LAST_PHONE_CHANGE": "Years since phone change", "YEARS_REGISTRATION": "Years since registration",
          "BUR_ACTIVE_SHARE": "Share of bureau loans active", "BUR_ACTIVE_DEBT": "Bureau active debt",
          "BUR_N_ACTIVE": "No. active bureau loans", "NAME_CONTRACT_TYPE_Revolving loans": "Revolving loan",
          "FLAG_DOCUMENT_3": "Document 3 provided", "REGION_RATING_CLIENT_W_CITY": "Region rating (w/ city)",
          "DAYS_EMPLOYED": "Days employed", "BUR_YEARS_SINCE_FIRST": "Years since first bureau loan",
          "INCOME_PER_PERSON": "Income per person", "AMT_INCOME_TOTAL": "Income",
          "NAME_INCOME_TYPE_Working": "Income type = working", "FLAG_OWN_CAR_N": "Owns no car",
          "FLAG_OWN_CAR_Y": "Owns car", "BUR_SUM_DEBT": "Bureau total debt",
          "ANNUITY_TO_INCOME": "Annuity / income", "CREDIT_TO_INCOME": "Credit / income",
          "TOTALAREA_MODE": "Total area (building)", "DEF_30_CNT_SOCIAL_CIRCLE": "Social circle 30-day defaults",
          "BUR_N_CARDS": "No. bureau credit cards", "BUR_SUM_CARD_LIMIT": "Bureau card limit",
          "NAME_FAMILY_STATUS_Married": "Married", "BUR_SUM_CREDIT": "Bureau total credit",
          "FLAG_OWN_REALTY_Y": "Owns real estate", "CODE_GENDER_M": "Sex = male",
          "NAME_CONTRACT_TYPE_Revolving loans": "Revolving loan (vs cash)"}
SPECIAL = {"missingindicator_OWN_CAR_AGE": "No car (car age missing)",
           "missingindicator_EXT_SOURCE_1": "External score 1 missing",
           "missingindicator_EXT_SOURCE_3": "External score 3 missing"}


def pretty(c):
    if c in SPECIAL:
        return SPECIAL[c]
    if c.startswith("missingindicator_"):
        return PRETTY.get(c[17:], c[17:]) + " missing"
    if c in PRETTY:
        return PRETTY[c]
    for pre, lab in [("ORGANIZATION_TYPE_", "Employer: "), ("OCCUPATION_TYPE_", "Occupation: "),
                     ("NAME_INCOME_TYPE_", "Income type: "), ("NAME_EDUCATION_TYPE_", "Education: "),
                     ("NAME_FAMILY_STATUS_", "Family: "), ("NAME_HOUSING_TYPE_", "Housing: ")]:
        if c.startswith(pre):
            return lab + c[len(pre):]
    return c
out["pretty_shap_top15"] = {pretty(k): v for k, v in out["shap_top15"].items()}
out["pretty_lr_top15"] = {pretty(k): v for k, v in out["lr_top15"].items()}

fig, ax = plt.subplots(1, 2, figsize=(14, 6.2))
top = mean_abs.head(12)[::-1]
ax[0].barh([pretty(c) for c in top.index], top.values, color=C[0], height=0.6)
ax[0].set(title=f"{'XGBoost' if best_tree == 'xgb' else 'Random Forest'}: mean |SHAP| (top 12)",
          xlabel="Mean |SHAP value| (log-odds)")
topc = coef[abs_coef.index[:12]][::-1]
ax[1].barh([pretty(c) for c in topc.index], topc.values,
           color=[C[7] if v > 0 else C[0] for v in topc.values], height=0.6)
ax[1].axvline(0, color="#9c9c9c", lw=1)
ax[1].set(title=f"{dict(FAMS)[best_lr]}: standardized coefficients (top 12)",
          xlabel="Coefficient (log-odds per SD)   red = raises risk, blue = lowers")
for a in ax: a.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "importance")

fig, ax = plt.subplots(figsize=(9, 5.2))
g2 = (grp / grp.sum())[::-1]
ax.barh(g2.index, g2.values * 100, color=C[0], height=0.6)
for i, v in enumerate(g2.values * 100):
    ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=10, color=TXT)
ax.set(title="Share of total |SHAP| by feature group", xlabel="% of total mean |SHAP|")
ax.grid(axis="y", visible=False)
save(fig, "shap_groups")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for a, col in zip(ax, ["EXT_SOURCE_3", "EXT_SOURCE_2", "PAYMENT_RATE"]):
    j = names.index(col)
    a.scatter(Xs[:, j], sv[:, j], s=6, alpha=0.35, color=C[0], edgecolors="none")
    a.axhline(0, color="#9c9c9c", lw=1)
    a.set(title=pretty(col), xlabel="Feature value", ylabel="SHAP (log-odds)")
fig.tight_layout()
save(fig, "shap_dependence")

t5 = thr[5]["chosen_on_oof"]
noprot = np.load(ART / "test_xgb_noprot.npy")
noprot_oof = np.load(ART / "oof_xgb_noprot.npy")
iso_np = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(noprot_oof, y_tr)
noprot_cal = iso_np.predict(noprot)
costs_np = [(5 * confusion(y_tr, iso_np.predict(noprot_oof), t)[2] + confusion(y_tr, iso_np.predict(noprot_oof), t)[1]) for t in grid_t]
t5_np = float(grid_t[int(np.argmin(costs_np))])
out["ablation"] = dict(json.load(open(ART / "best_xgb_noprot.json")), threshold=t5_np,
                       full_test_auc=roc_auc_score(y_te, pte["xgb"]))

fair = []
for gcol, label in [("GRP_SEX", "Sex"), ("GRP_AGE", "Age"), ("GRP_EDU", "Education")]:
    order = {"GRP_AGE": ["<30", "30-44", "45-59", "60+"],
             "GRP_EDU": ["Lower secondary", "Secondary", "Incomplete higher", "Higher"]}
    for g in order.get(gcol, sorted(te[gcol].unique(), key=str)):
        m = (te[gcol] == g).values
        if m.sum() < 200:
            continue
        yy = y_te[m]
        row = dict(attr=label, group=g, n=int(m.sum()), default_rate=float(yy.mean()))
        for tag, p, t in [("full", te_cal[m], t5), ("noprot", noprot_cal[m], t5_np)]:
            tp, fp, fn, tn = confusion(yy, p, t)
            row.update({f"{tag}_auc": roc_auc_score(yy, p), f"{tag}_mean_pred": float(p.mean()),
                        f"{tag}_fnr": fn / max(tp + fn, 1), f"{tag}_fpr": fp / max(fp + tn, 1),
                        f"{tag}_flag_rate": (tp + fp) / len(yy)})
        fair.append(row)
out["fairness"] = fair
fdf = pd.DataFrame(fair)
fdf.to_csv(ART / "fairness_table.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
for a, (metric, title) in zip(ax, [("fpr", "False positive rate\n(good customers wrongly flagged)"),
                                   ("fnr", "False negative rate\n(defaulters missed)"),
                                   ("auc", "ROC-AUC within group")]):
    labels = [f"{r.attr}: {r.group}" for r in fdf.itertuples()]
    yv = np.arange(len(fdf))[::-1]
    a.barh(yv + 0.18, fdf[f"full_{metric}"], height=0.34, color=C[0], label="With demographics")
    a.barh(yv - 0.18, fdf[f"noprot_{metric}"], height=0.34, color=C[1], label="Without sex & age")
    a.set_yticks(yv); a.set_yticklabels(labels if a is ax[0] else [""] * len(labels), fontsize=10)
    a.set_title(title, fontsize=12); a.grid(axis="y", visible=False)
    if metric == "auc": a.set_xlim(0.6, 0.85)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=11, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout()
save(fig, "fairness")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
d = tr.copy()
d["ext3_dec"] = pd.qcut(d.EXT_SOURCE_3, 10, labels=False) + 1
r = d.groupby("ext3_dec").TARGET.mean()
ax[0].bar(r.index, r.values * 100, color=C[0], width=0.7)
ax[0].set(title="Default rate by External score 3 decile", xlabel="Decile (1 = lowest score)", ylabel="Default rate (%)")
r = d.groupby("GRP_AGE").TARGET.mean().reindex(["<30", "30-44", "45-59", "60+"])
ax[1].bar(r.index, r.values * 100, color=C[0], width=0.6)
ax[1].set(title="Default rate by age group", xlabel="Age", ylabel="Default rate (%)")
r = d.groupby("GRP_EDU").TARGET.mean().sort_values()
ax[2].barh(r.index, r.values * 100, color=C[0], height=0.6)
ax[2].set(title="Default rate by education", xlabel="Default rate (%)")
for a in ax[:2]: a.grid(axis="x", visible=False)
ax[2].grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "eda")
out["eda"] = dict(
    ext3_decile_rates=d.groupby("ext3_dec").TARGET.mean().round(4).to_dict(),
    age_rates=d.groupby("GRP_AGE").TARGET.mean().round(4).to_dict(),
    edu_rates=d.groupby("GRP_EDU").TARGET.mean().round(4).to_dict(),
    sex_rates=d.groupby("GRP_SEX").TARGET.mean().round(4).to_dict(),
    sex_share=d.GRP_SEX.value_counts(normalize=True).round(4).to_dict())

json.dump(out, open(ART / "results.json", "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:6000])
