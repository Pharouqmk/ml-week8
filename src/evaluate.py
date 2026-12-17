"""Validation harness for a tiny data set (38 batches): repeated K-fold, leave-one-out and walk-forward, plus paired comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import LeaveOneOut, RepeatedKFold

N_SPLITS, N_REPEATS, WALK_START = 5, 20, 20


def regression_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = y - p
    ss_res, ss_tot = float(np.sum(err ** 2)), float(np.sum((y - y.mean()) ** 2))
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))), "r2": 1.0 - ss_res / ss_tot}


def _fit_predict(model, Xtr, ytr, Xte):
    return np.asarray(clone(model).fit(Xtr, ytr).predict(Xte), float)


def repeated_cv(model, X: pd.DataFrame, y, seed: int = 42, n_splits: int = N_SPLITS, n_repeats: int = N_REPEATS) -> dict:
    """Pooled out-of-fold predictions for each repeat (each batch is predicted once per repeat by a model that never saw it).
    Metrics are computed per repeat on all 38 batches, then averaged; SD across repeats shows split-to-split noise."""
    y = np.asarray(y, float)
    oof = np.full((n_repeats, len(y)), np.nan)
    for i, (tr, te) in enumerate(RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(X)):
        oof[i // n_splits, te] = _fit_predict(model, X.iloc[tr], y[tr], X.iloc[te])
    per_rep = [regression_metrics(y, oof[r]) for r in range(n_repeats)]
    out = {k: float(np.mean([m[k] for m in per_rep])) for k in ("mae", "rmse", "r2")}
    out.update({f"{k}_sd": float(np.std([m[k] for m in per_rep], ddof=1)) for k in ("mae", "rmse", "r2")})
    abs_err = np.abs(y - oof).mean(axis=0)                                     # per-batch mean absolute error over repeats
    out["mae_se"] = float(abs_err.std(ddof=1) / np.sqrt(len(y)))              # standard error of the MAE over the 38 batches
    out["oof"], out["abs_err_by_batch"] = oof, abs_err
    return out


def leave_one_out(model, X: pd.DataFrame, y) -> dict:
    y = np.asarray(y, float)
    pred = np.empty(len(y))
    for tr, te in LeaveOneOut().split(X):
        pred[te] = _fit_predict(model, X.iloc[tr], y[tr], X.iloc[te])
    return {**regression_metrics(y, pred), "pred": pred}


def walk_forward(model, X: pd.DataFrame, y, start: int = WALK_START) -> dict:
    """Expanding-window, one-step-ahead: train on batches 0..i-1 (the past), predict batch i. Honest about time order."""
    y = np.asarray(y, float)
    idx = list(range(start, len(y)))
    pred = np.array([_fit_predict(model, X.iloc[:i], y[:i], X.iloc[[i]])[0] for i in idx])
    return {**regression_metrics(y[idx], pred), "pred": pred, "index": idx}


def paired_comparison(abs_err_baseline, abs_err_model, n_boot: int = 5000, seed: int = 42) -> dict:
    """Positive mean_gain = the model has lower absolute error than the baseline on the same batches. Bootstrap 95% CI + Wilcoxon signed-rank."""
    d = np.asarray(abs_err_baseline, float) - np.asarray(abs_err_model, float)
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    try:
        p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    return {"mean_gain_min": float(d.mean()), "ci95_low": float(np.percentile(boots, 2.5)), "ci95_high": float(np.percentile(boots, 97.5)),
            "wilcoxon_p": p, "batches_model_better": int((d > 0).sum()), "batches_baseline_better": int((d < 0).sum()), "n": int(len(d))}
