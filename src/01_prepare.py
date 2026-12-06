import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ap = argparse.ArgumentParser(description="Clean data, add bureau features, split train/test.")
ap.add_argument("--test-size", type=float, default=0.2, help="share of rows held out for testing")
ap.add_argument("--split-seed", type=int, default=221, help="random seed for the train/test split")
args = ap.parse_args()

SEED = args.split_seed
DATA = Path(__file__).resolve().parents[1] / "data"
OUT = Path(os.environ.get("ART_DIR", Path(__file__).resolve().parents[1] / "artifacts"))
OUT.mkdir(parents=True, exist_ok=True)
log = {}

app = pd.read_csv(DATA / "application_train.csv")
log["raw_rows"], log["raw_cols"] = app.shape
log["raw_default_rate"] = float(app.TARGET.mean())
log["duplicate_ids"] = int(app.SK_ID_CURR.duplicated().sum())

log["gender_xna_dropped"] = int((app.CODE_GENDER == "XNA").sum())
app = app[app.CODE_GENDER != "XNA"].copy()

anom = app.DAYS_EMPLOYED == 365243
log["days_employed_anomaly_rows"] = int(anom.sum())
log["days_employed_anomaly_default_rate"] = float(app.loc[anom, "TARGET"].mean())
log["days_employed_normal_default_rate"] = float(app.loc[~anom, "TARGET"].mean())
app["EMPLOYED_ANOM"] = anom.astype(int)
app.loc[anom, "DAYS_EMPLOYED"] = np.nan

app["AGE_YEARS"] = -app.DAYS_BIRTH / 365.25
app["YEARS_EMPLOYED"] = -app.DAYS_EMPLOYED / 365.25
app["YEARS_REGISTRATION"] = -app.DAYS_REGISTRATION / 365.25
app["YEARS_ID_PUBLISH"] = -app.DAYS_ID_PUBLISH / 365.25
app["YEARS_LAST_PHONE_CHANGE"] = -app.DAYS_LAST_PHONE_CHANGE / 365.25
app = app.drop(columns=["DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION",
                        "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE"])

dup_cols = [c for c in app.columns if c.endswith("_MODE") or c.endswith("_MEDI")]
keep_mode = ["TOTALAREA_MODE", "FONDKAPREMONT_MODE", "HOUSETYPE_MODE",
             "WALLSMATERIAL_MODE", "EMERGENCYSTATE_MODE"]
drop_dup = [c for c in dup_cols if c not in keep_mode]
log["dropped_mode_medi_cols"] = len(drop_dup)
app = app.drop(columns=drop_dup)

app["CREDIT_TO_INCOME"] = app.AMT_CREDIT / app.AMT_INCOME_TOTAL
app["ANNUITY_TO_INCOME"] = app.AMT_ANNUITY / app.AMT_INCOME_TOTAL
app["PAYMENT_RATE"] = app.AMT_ANNUITY / app.AMT_CREDIT
app["CREDIT_TO_GOODS"] = app.AMT_CREDIT / app.AMT_GOODS_PRICE
app["INCOME_PER_PERSON"] = app.AMT_INCOME_TOTAL / app.CNT_FAM_MEMBERS
app["EMPLOYED_TO_AGE"] = app.YEARS_EMPLOYED / app.AGE_YEARS

bur = pd.read_csv(DATA / "bureau.csv")
log["bureau_rows"] = int(len(bur))
bur["IS_ACTIVE"] = (bur.CREDIT_ACTIVE == "Active").astype(int)
bur["IS_CARD"] = (bur.CREDIT_TYPE == "Credit card").astype(int)
bur["IS_OVERDUE"] = (bur.CREDIT_DAY_OVERDUE > 0).astype(int)
bur["YEARS_CREDIT"] = -bur.DAYS_CREDIT / 365.25
g = bur.groupby("SK_ID_CURR")
agg = pd.DataFrame({
    "BUR_N_LOANS": g.size(),
    "BUR_N_ACTIVE": g.IS_ACTIVE.sum(),
    "BUR_N_CARDS": g.IS_CARD.sum(),
    "BUR_N_OVERDUE_NOW": g.IS_OVERDUE.sum(),
    "BUR_MAX_DAYS_OVERDUE": g.CREDIT_DAY_OVERDUE.max(),
    "BUR_MAX_AMT_OVERDUE_EVER": g.AMT_CREDIT_MAX_OVERDUE.max(),
    "BUR_SUM_AMT_OVERDUE": g.AMT_CREDIT_SUM_OVERDUE.sum(),
    "BUR_SUM_DEBT": g.AMT_CREDIT_SUM_DEBT.sum(),
    "BUR_SUM_CREDIT": g.AMT_CREDIT_SUM.sum(),
    "BUR_SUM_CARD_LIMIT": g.AMT_CREDIT_SUM_LIMIT.sum(),
    "BUR_N_PROLONG": g.CNT_CREDIT_PROLONG.sum(),
    "BUR_YEARS_SINCE_FIRST": g.YEARS_CREDIT.max(),
    "BUR_YEARS_SINCE_LAST": g.YEARS_CREDIT.min(),
}).reset_index()
act = bur[bur.IS_ACTIVE == 1].groupby("SK_ID_CURR").agg(
    BUR_ACTIVE_DEBT=("AMT_CREDIT_SUM_DEBT", "sum"),
    BUR_ACTIVE_CREDIT=("AMT_CREDIT_SUM", "sum")).reset_index()
agg = agg.merge(act, on="SK_ID_CURR", how="left")
agg["BUR_ACTIVE_DEBT_RATIO"] = agg.BUR_ACTIVE_DEBT / agg.BUR_ACTIVE_CREDIT.replace(0, np.nan)
agg["BUR_ACTIVE_SHARE"] = agg.BUR_N_ACTIVE / agg.BUR_N_LOANS
agg = agg.drop(columns=["BUR_ACTIVE_CREDIT"])

app = app.merge(agg, on="SK_ID_CURR", how="left")
app["BUR_NO_HISTORY"] = app.BUR_N_LOANS.isna().astype(int)
log["share_no_bureau_history"] = float(app.BUR_NO_HISTORY.mean())
log["default_rate_no_bureau"] = float(app.loc[app.BUR_NO_HISTORY == 1, "TARGET"].mean())
for c in ["BUR_N_LOANS", "BUR_N_ACTIVE", "BUR_N_CARDS", "BUR_N_OVERDUE_NOW", "BUR_N_PROLONG"]:
    app[c] = app[c].fillna(0)

app = app.replace([np.inf, -np.inf], np.nan)

app["GRP_SEX"] = app.CODE_GENDER.map({"F": "Female", "M": "Male"})
app["GRP_AGE"] = pd.cut(app.AGE_YEARS, [0, 30, 45, 60, 100],
                        labels=["<30", "30-44", "45-59", "60+"], right=False).astype(str)
app["GRP_EDU"] = app.NAME_EDUCATION_TYPE.replace({
    "Secondary / secondary special": "Secondary",
    "Higher education": "Higher",
    "Incomplete higher": "Incomplete higher",
    "Lower secondary": "Lower secondary",
    "Academic degree": "Higher"})

log["clean_rows"], log["clean_cols"] = app.shape
log["missing_share_top"] = (app.isna().mean().sort_values(ascending=False)
                            .head(10).round(3).to_dict())
log["n_cols_with_missing"] = int((app.isna().mean() > 0).sum())

log["test_size"], log["split_seed"] = args.test_size, args.split_seed
tr, te = train_test_split(app, test_size=args.test_size, stratify=app.TARGET, random_state=SEED)
log["train_rows"], log["test_rows"] = len(tr), len(te)
log["train_default_rate"], log["test_default_rate"] = float(tr.TARGET.mean()), float(te.TARGET.mean())
tr.to_parquet(OUT / "train.parquet", index=False)
te.to_parquet(OUT / "test.parquet", index=False)
json.dump(log, open(OUT / "prep_log.json", "w"), indent=2, default=str)
print(json.dumps(log, indent=2, default=str))
