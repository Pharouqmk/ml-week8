"""Tests for the validation harness (so the reported numbers can be trusted)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.evaluate import leave_one_out, paired_comparison, regression_metrics, repeated_cv, walk_forward
from src.models import MinBatchTimeBaseline, MinPlusMeanExcessBaseline


def test_regression_metrics_match_sklearn():
    rng = np.random.default_rng(0); y = rng.normal(100, 20, 40); p = y + rng.normal(0, 5, 40)
    m = regression_metrics(y, p)
    assert abs(m["mae"] - mean_absolute_error(y, p)) < 1e-9 and abs(m["rmse"] - mean_squared_error(y, p) ** .5) < 1e-9 and abs(m["r2"] - r2_score(y, p)) < 1e-9


def test_cv_never_trains_on_the_batch_it_predicts():
    X = pd.DataFrame({"x": np.arange(30.0)}); y = np.arange(30.0) * 2
    r = repeated_cv(LinearRegression(), X, y, n_repeats=3)
    assert not np.isnan(r["oof"]).any() and r["mae"] < 1e-9                 # exact linear signal recovered only through held-out predictions
    assert leave_one_out(LinearRegression(), X, y)["mae"] < 1e-9


def test_walk_forward_uses_only_the_past():
    X = pd.DataFrame({"x": np.arange(10.0)}); y = np.array([1.0] * 9 + [1000.0])      # a huge LAST value must not influence earlier predictions
    w = walk_forward(LinearRegression(), X, y, start=5)
    assert w["index"] == [5, 6, 7, 8, 9] and np.allclose(w["pred"][:4], 1.0)


def test_baselines():
    X = pd.DataFrame({"min_batch_time": [60.0, 60.0, 98.0]}); y = np.array([80.0, 100.0, 120.0])
    assert list(MinBatchTimeBaseline().fit(X, y).predict(X)) == [60, 60, 98]
    b = MinPlusMeanExcessBaseline().fit(X, y)
    assert abs(b.mean_excess_ - (20 + 40 + 22) / 3) < 1e-9 and abs(b.predict(X)[0] - (60 + 82 / 3)) < 1e-9


def test_paired_comparison_sign_convention():
    base = np.array([10.0, 12, 9, 11, 10, 13]); better = base - 3
    r = paired_comparison(base, better)
    assert r["mean_gain_min"] == 3 and r["ci95_low"] > 0 and r["batches_model_better"] == 6
    same = paired_comparison(base, base)
    assert same["mean_gain_min"] == 0 and same["wilcoxon_p"] == 1.0
