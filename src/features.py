import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ART = Path(__file__).resolve().parents[1] / "artifacts"
SEED = 221
# CPU cores for random forest and XGBoost. The published results used 2.
N_JOBS = int(os.environ.get("N_JOBS", "2"))
ID, Y = "SK_ID_CURR", "TARGET"
GRP = ["GRP_SEX", "GRP_AGE", "GRP_EDU"]
PROTECTED = ["CODE_GENDER", "AGE_YEARS", "EMPLOYED_TO_AGE"]


def load(protected=True):
    tr = pd.read_parquet(ART / "train.parquet")
    te = pd.read_parquet(ART / "test.parquet")
    feats = [c for c in tr.columns if c not in [ID, Y] + GRP]
    if not protected:
        feats = [c for c in feats if c not in PROTECTED]
    return tr, te, feats


def split_types(df, feats):
    cat = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
    num = [c for c in feats if c not in cat]
    return cat, num


def skewed_nonneg(df, num):
    out = []
    for c in num:
        s = df[c].dropna()
        if len(s) and s.min() >= 0 and s.nunique() > 20 and s.skew() > 2:
            out.append(c)
    return out


def linear_preprocessor(df, feats):
    """Build the linear-model preprocessor. Which columns get log1p is decided from df, so pass
    only the rows the pipeline will be fitted on (the training part of a fold)."""
    feats = [c for c in feats if c != "FLAG_OWN_CAR"]
    cat, num = split_types(df, feats)
    logc = skewed_nonneg(df, num)
    rest = [c for c in num if c not in logc]
    num_pipe = lambda log: Pipeline(
        ([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))] if log else [])
        + [("imp", SimpleImputer(strategy="median", add_indicator=True)),
           ("sc", StandardScaler())])
    return ColumnTransformer([
        ("log", num_pipe(True), logc),
        ("num", num_pipe(False), rest),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", drop="if_binary",
                                               min_frequency=0.005, sparse_output=False))]), cat),
    ], verbose_feature_names_out=False)


def tree_preprocessor(df, feats):
    cat, num = split_types(df, feats)
    return ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                               min_frequency=0.005, sparse_output=False))]), cat),
    ], verbose_feature_names_out=False)
