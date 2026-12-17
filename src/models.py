"""Candidate models for batch-duration prediction.

Baselines are deliberately simple and mirror what a planner could do by hand. Models use fixed, regularised hyper-parameters:
with only 38 batches a hyper-parameter search would overfit the cross-validation folds, so none is run (documented in the report).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.data_prep import FEATURE_SETS

SEED = 42
try:                                   # XGBoost is a candidate when installed (see requirements.txt); the pipeline still runs without it
    from xgboost import XGBRegressor
    HAVE_XGB = True
except ImportError:                    # pragma: no cover
    HAVE_XGB = False


class MinBatchTimeBaseline(BaseEstimator, RegressorMixin):
    """Predict the product's minimum batch time, i.e. assume a batch never has downtime. Nothing is learned."""
    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.asarray(X["min_batch_time"], dtype=float)


class MinPlusMeanExcessBaseline(BaseEstimator, RegressorMixin):
    """Predict minimum batch time + the average excess time seen in training. One learned number; the strongest 'by hand' rule."""
    def fit(self, X, y):
        self.mean_excess_ = float(np.mean(np.asarray(y, dtype=float) - np.asarray(X["min_batch_time"], dtype=float)))
        return self

    def predict(self, X):
        return np.asarray(X["min_batch_time"], dtype=float) + self.mean_excess_


class MeanBaseline(DummyRegressor):
    def __init__(self):
        super().__init__(strategy="mean")


BASELINES = {
    "baseline_mean_duration": ("Predict the average training duration", lambda: MeanBaseline(), ["min_batch_time"]),
    "baseline_min_batch_time": ("Predict the minimum batch time (assumes no downtime)", lambda: MinBatchTimeBaseline(), ["min_batch_time"]),
    "baseline_min_plus_mean_excess": ("Minimum batch time + average training excess", lambda: MinPlusMeanExcessBaseline(), ["min_batch_time"]),
}

FAMILIES = ["linear", "ridge", "tree", "rf"] + (["xgb"] if HAVE_XGB else [])
FAMILY_NAMES = {"linear": "Linear Regression", "ridge": "Ridge Regression", "tree": "Decision Tree", "rf": "Random Forest", "xgb": "XGBoost"}
SIMPLICITY_ORDER = {"linear": 0, "ridge": 1, "tree": 2, "rf": 3, "xgb": 4}          # used by the one-standard-error rule
HYPERPARAMS = {
    "linear": {},
    "ridge": {"alpha": 3.0},
    "tree": {"max_depth": 3, "min_samples_leaf": 4},
    "rf": {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 3},
    "xgb": {"n_estimators": 150, "max_depth": 2, "learning_rate": 0.05, "subsample": 0.8, "min_child_weight": 3, "reg_lambda": 5.0},
}


def make_regressor(family: str):
    p = HYPERPARAMS[family]
    if family == "linear":
        return LinearRegression()
    if family == "ridge":
        return Ridge(**p)
    if family == "tree":
        return DecisionTreeRegressor(random_state=SEED, **p)
    if family == "rf":
        return RandomForestRegressor(random_state=SEED, n_jobs=1, **p)
    if family == "xgb":
        return XGBRegressor(random_state=SEED, n_jobs=1, objective="reg:squarederror", **p)
    raise ValueError(family)


def make_pipeline(family: str, feature_set: str) -> Pipeline:
    fs = FEATURE_SETS[feature_set]
    scale = StandardScaler() if family in ("linear", "ridge") else "passthrough"
    steps = [("num", scale, fs["num"])]
    if fs["cat"]:
        steps.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), fs["cat"]))
    return Pipeline([("prep", ColumnTransformer(steps, remainder="drop")), ("model", make_regressor(family))])


def candidates() -> dict:
    """name -> dict(kind, family, feature_set, build). Baselines first, then every family x feature set."""
    out = {}
    for name, (desc, build, cols) in BASELINES.items():
        out[name] = {"kind": "baseline", "family": name, "feature_set": "min_batch_time only", "description": desc, "build": build, "columns": cols, "deployable": True}
    for fs_name, fs in FEATURE_SETS.items():
        for fam in FAMILIES:
            out[f"{fam}__{fs_name}"] = {"kind": "model", "family": fam, "feature_set": fs_name, "description": f"{FAMILY_NAMES[fam]} on {fs_name}",
                                        "build": (lambda f=fam, s=fs_name: make_pipeline(f, s)), "columns": fs["num"] + fs["cat"], "deployable": fs["deployable"]}
    return out
