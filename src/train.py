"""Train, validate, compare and track the batch-duration models.

Run from the project root:
    python src/train.py --reset          # full run with MLflow tracking (mlflow.db + mlartifacts/); --reset starts the store from scratch
    python src/train.py --no-mlflow      # same experiments without MLflow (quick check)

Outputs: models/duration_model.joblib, models/model_card.json, reports/experiment_results.json, reports/model_comparison.csv,
         reports/mlflow_runs_export.csv, images/fig_*.png, docs/model_evaluation_report.md
Validation: with 38 batches a hold-out set would be only ~8 batches, so every model is judged by repeated 5-fold CV (20 repeats),
leave-one-out and walk-forward (train on the past, predict the next batch). No hyper-parameter search is run (it would overfit the folds).
"""
from __future__ import annotations

import argparse
import json
import platform
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_prep import FEATURE_DECISIONS, FEATURE_SETS, TARGET, efficiency_by, export_processed, reconcile   # noqa: E402
from src.evaluate import N_REPEATS, N_SPLITS, WALK_START, leave_one_out, paired_comparison, repeated_cv, regression_metrics, walk_forward   # noqa: E402
from src.models import FAMILY_NAMES, HAVE_XGB, HYPERPARAMS, SEED, SIMPLICITY_ORDER, candidates, make_pipeline   # noqa: E402
from src.predictor import DISCLAIMER, ALL_REQUEST_FIELDS, REQUEST_FIELD_FOR_FEATURE   # noqa: E402

EXPERIMENT = "batch-duration-regression"
MODEL_PATH, CARD_PATH = ROOT / "models" / "duration_model.joblib", ROOT / "models" / "model_card.json"
PALETTE = {"baseline": "#9aa0a6", "model": "#1f77b4", "selected": "#d62728", "leak": "#ff7f0e"}


# ------------------------------------------------------------------ tracking (MLflow, or a no-op stand-in for quick checks)
class NullRun:
    run_id = None
    def tags(self, d): pass
    def params(self, d): pass
    def metrics(self, d, prefix=""): pass
    def figure(self, fig, name): pass
    def log_json(self, obj, name): pass
    def model(self, pipe, X_example, y_example): pass


class MlflowRun(NullRun):
    def __init__(self, mlflow, run):
        self.m, self.run_id = mlflow, run.info.run_id

    def tags(self, d): self.m.set_tags({k: str(v) for k, v in d.items()})
    def params(self, d): self.m.log_params({k: str(v) for k, v in d.items()})
    def metrics(self, d, prefix=""):
        for k, v in d.items():
            self.m.log_metric(f"{prefix}{k}", float(v))
    def figure(self, fig, name): self.m.log_figure(fig, name)
    def log_json(self, obj, name): self.m.log_dict(obj, name)

    def model(self, pipe, X_example, y_example):
        import mlflow.sklearn
        from mlflow.models import infer_signature
        mlflow.sklearn.log_model(pipe, name="model", signature=infer_signature(X_example, y_example), serialization_format="cloudpickle")


class Tracker:
    def __init__(self, use_mlflow: bool, tracking_uri: str | None = None):
        self.use, self.uri = use_mlflow, None
        if use_mlflow:
            import mlflow
            self.m = mlflow
            self.uri = tracking_uri or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
            mlflow.set_tracking_uri(self.uri)
            if mlflow.get_experiment_by_name(EXPERIMENT) is None:
                mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlartifacts").as_uri())
            mlflow.set_experiment(EXPERIMENT)

    def start(self, name: str):
        if not self.use:
            return _NullCtx()
        return _MlCtx(self.m, name)


class _NullCtx:
    def __enter__(self): return NullRun()
    def __exit__(self, *a): return False


class _MlCtx:
    def __init__(self, m, name): self.m, self.name = m, name
    def __enter__(self):
        self.ctx = self.m.start_run(run_name=self.name)
        return MlflowRun(self.m, self.ctx.__enter__())
    def __exit__(self, *a): return self.ctx.__exit__(*a)


def make_portable(db_path: Path, root: Path):
    """Strip the machine-specific absolute path from artifact locations so mlflow.db + mlartifacts/ still work after the folder is moved or zipped."""
    prefix = f"file://{root.as_posix()}/"
    con = sqlite3.connect(db_path)
    for table, col in [("experiments", "artifact_location"), ("runs", "artifact_uri"), ("logged_models", "artifact_location")]:
        try:
            con.execute(f"UPDATE {table} SET {col} = REPLACE({col}, ?, '') WHERE {col} LIKE ?", (prefix, prefix + "%"))
        except sqlite3.OperationalError:
            pass
    con.commit(); con.close()


# ------------------------------------------------------------------ evaluation
def evaluate_candidate(spec: dict, batch: pd.DataFrame, y: np.ndarray) -> dict:
    X = batch[spec["columns"]]
    model = spec["build"]()
    cv, loo, walk = repeated_cv(model, X, y, seed=SEED), leave_one_out(model, X, y), walk_forward(model, X, y)
    return {"cv": cv, "loo": loo, "walk": walk}


def public(r: dict) -> dict:
    """Drop the numpy arrays so the result can be written to JSON."""
    return {"cv": {k: v for k, v in r["cv"].items() if k not in ("oof", "abs_err_by_batch")},
            "loo": {k: v for k, v in r["loo"].items() if k != "pred"},
            "walk": {k: v for k, v in r["walk"].items() if k not in ("pred", "index")}}


def log_eval(run, ev: dict):
    run.metrics({k: v for k, v in ev["cv"].items() if k in ("mae", "mae_sd", "mae_se", "rmse", "rmse_sd", "r2", "r2_sd") and not isinstance(v, np.ndarray)}, "cv_")
    run.metrics({k: v for k, v in ev["loo"].items() if k in ("mae", "rmse", "r2")}, "loo_")
    run.metrics({k: v for k, v in ev["walk"].items() if k in ("mae", "rmse", "r2")}, "walk_")


def select_model(results: dict, specs: dict) -> tuple[str, dict]:
    """One-standard-error rule: among deployable ML models whose CV MAE is within 1 SE of the best, take the simplest
    (fewest features, then simplest family). With 38 batches, differences inside 1 SE are noise, so complexity is not rewarded."""
    pool = {n: r for n, r in results.items() if specs[n]["kind"] == "model" and specs[n]["deployable"]}
    best_name = min(pool, key=lambda n: pool[n]["cv"]["mae"])
    limit = pool[best_name]["cv"]["mae"] + pool[best_name]["cv"]["mae_se"]
    eligible = [n for n in pool if pool[n]["cv"]["mae"] <= limit]
    chosen = min(eligible, key=lambda n: (len(specs[n]["columns"]), SIMPLICITY_ORDER[specs[n]["family"]], pool[n]["cv"]["mae"]))
    return chosen, {"best_cv_mae_model": best_name, "best_cv_mae": pool[best_name]["cv"]["mae"], "one_se_limit": limit, "eligible": eligible}


def figures(results, specs, selected, batch, y, loo_pred_sel, loo_pred_base) -> dict:
    figs = {}
    names = sorted(results, key=lambda n: results[n]["cv"]["mae"])
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(names) + 1.2))
    cols = [PALETTE["selected"] if n == selected else PALETTE[specs[n]["kind"]] for n in names]
    ax.barh(range(len(names)), [results[n]["cv"]["mae"] for n in names], xerr=[results[n]["cv"]["mae_se"] for n in names], color=cols, capsize=2)
    ax.set_yticks(range(len(names))); ax.set_yticklabels([n.replace("__", "  |  ") for n in names], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("Cross-validated MAE, minutes (bars = ±1 standard error over the 38 batches)")
    ax.set_title("Every model vs the baselines: lower is better\ngrey = baseline, blue = ML model, red = selected"); fig.tight_layout()
    figs["fig_model_comparison.png"] = fig

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    for ax, pred, title in [(axes[0], loo_pred_base, "Baseline: minimum time + average excess"), (axes[1], loo_pred_sel, f"Selected: {selected.replace('__', ' | ')}")]:
        for prod, g in batch.groupby("product"):
            ax.scatter(y[g.index], pred[g.index], label=prod, s=34, alpha=.85)
        lim = [min(y.min(), pred.min()) - 5, max(y.max(), pred.max()) + 5]
        ax.plot(lim, lim, "k--", lw=1); ax.set_title(title, fontsize=10); ax.set_xlabel("Actual duration (min)")
    axes[0].set_ylabel("Leave-one-out predicted duration (min)"); axes[1].legend(fontsize=7, title="product")
    fig.suptitle("Predicted vs actual (each batch predicted by a model that never saw it)"); fig.tight_layout()
    figs["fig_pred_vs_actual.png"] = fig

    res = y - loo_pred_sel
    fig, ax = plt.subplots(figsize=(7, 4)); ax.hist(res, bins=14, color=PALETTE["model"], edgecolor="white")
    ax.axvline(0, color="k", lw=1); ax.set_xlabel("Actual - predicted (min), leave-one-out"); ax.set_ylabel("Batches")
    ax.set_title(f"Residuals of the selected model (SD {res.std(ddof=1):.1f} min): downtime is not predictable from planning data"); ax.title.set_fontsize(9); fig.tight_layout()
    figs["fig_residuals.png"] = fig
    return figs


# ------------------------------------------------------------------ main experiment
def run_experiments(use_mlflow: bool = True, tracking_uri: str | None = None, write_outputs: bool = True) -> dict:
    prep = export_processed()
    batch = prep["batch"].reset_index(drop=True)
    y = batch[TARGET].to_numpy(float)
    tracker = Tracker(use_mlflow, tracking_uri)
    specs = candidates()
    if not HAVE_XGB:
        print("NOTE: xgboost is not installed; XGBoost candidates are skipped. Install it (pip install -r requirements.txt) to include them.")
    print(f"{len(batch)} batches | {len(specs)} candidates | CV = {N_REPEATS}x repeated {N_SPLITS}-fold, LOO, walk-forward from batch #{WALK_START + 1}")

    results, arrays = {}, {}
    for name, spec in specs.items():
        ev = evaluate_candidate(spec, batch, y)
        results[name] = ev
        arrays[name] = {"loo_pred": ev["loo"]["pred"], "abs_err": ev["cv"]["abs_err_by_batch"], "oof": ev["cv"]["oof"]}
        with tracker.start(name) as run:
            run.tags({"run_kind": "baseline" if spec["kind"] == "baseline" else "candidate", "model_family": spec["family"], "feature_set": spec["feature_set"],
                      "deployable": spec["deployable"], "valid": "true", "target": TARGET})
            hp = HYPERPARAMS.get(spec["family"], {})
            run.params({"model_family": spec["family"], "feature_set": spec["feature_set"], "features": ",".join(spec["columns"]), "hyperparameters": json.dumps(hp),
                        "n_batches": len(batch), "validation": f"{N_REPEATS}x repeated {N_SPLITS}-fold CV + leave-one-out + walk-forward", "tuning": "none (fixed, regularised)"})
            log_eval(run, ev)
        print(f"  {name:36s} CV MAE {ev['cv']['mae']:6.2f} ±{ev['cv']['mae_se']:.2f} | RMSE {ev['cv']['rmse']:6.2f} | R2 {ev['cv']['r2']:6.3f} | LOO MAE {ev['loo']['mae']:6.2f}")

    # ---- leakage demonstration: what happens if post-batch downtime is (wrongly) used as a feature
    leak_X = batch[["min_batch_time", "downtime_recorded_min"]]
    leak_model = LinearRegression()
    leak = {"cv": repeated_cv(leak_model, leak_X, y, seed=SEED), "loo": leave_one_out(leak_model, leak_X, y), "walk": walk_forward(leak_model, leak_X, y)}
    with tracker.start("LEAKAGE_DEMO_do_not_use_downtime_feature") as run:
        run.tags({"run_kind": "leakage_demo", "valid": "false", "deployable": "false", "note": "uses downtime minutes recorded AFTER the batch: not available before production"})
        run.params({"features": "min_batch_time,downtime_recorded_min", "model_family": "linear", "why": "demonstrates target leakage; excluded from selection"})
        log_eval(run, leak)
    print(f"  {'LEAKAGE_DEMO (invalid)':36s} CV MAE {leak['cv']['mae']:6.2f} | R2 {leak['cv']['r2']:6.3f}  <- too good to be true: downtime is only known after the batch")

    # ---- selection
    selected, sel_info = select_model(results, specs)
    sel_spec = specs[selected]
    base_name = "baseline_min_plus_mean_excess"
    paired = {b: paired_comparison(arrays[b]["abs_err"], arrays[selected]["abs_err"], seed=SEED) for b in BASELINES_FOR_PAIRING}
    paired["best_ml_vs_selected"] = paired_comparison(arrays[selected]["abs_err"], arrays[sel_info["best_cv_mae_model"]]["abs_err"], seed=SEED)
    print(f"\nSELECTED: {selected}  (best raw CV MAE: {sel_info['best_cv_mae_model']}; one-SE limit {sel_info['one_se_limit']:.2f})")
    for b, pc in paired.items():
        print(f"  vs {b:34s} gain {pc['mean_gain_min']:+.2f} min  95% CI [{pc['ci95_low']:+.2f}, {pc['ci95_high']:+.2f}]  Wilcoxon p={pc['wilcoxon_p']:.3f}")

    # ---- final model: refit on all 38 batches (no hold-out exists at this size; validation numbers above are the honest estimates)
    X_all = batch[sel_spec["columns"]]
    final_model = sel_spec["build"]().fit(X_all, y)
    oof_resid = (y[None, :] - arrays[selected]["oof"]).ravel()
    q_low, q_high = float(np.quantile(oof_resid, 0.10)), float(np.quantile(oof_resid, 0.90))
    fs = FEATURE_SETS[sel_spec["feature_set"]]
    required = ["product"] + [REQUEST_FIELD_FOR_FEATURE[f] for f in fs["num"] + fs["cat"] if f != "min_batch_time"]
    n_by_product = batch.groupby("product").size().to_dict()
    products = batch.drop_duplicates("product").set_index("product")[["flavor", "size", "min_batch_time"]]
    card = {
        "model_name": f"{FAMILY_NAMES[sel_spec['family']]} ({sel_spec['feature_set']})", "version": "1.0.0", "family": sel_spec["family"], "feature_set": sel_spec["feature_set"],
        "task": "regression: predict actual batch duration (minutes) before production starts", "target": TARGET,
        "features": {"numeric": fs["num"], "categorical": fs["cat"]},
        "request_fields_required": list(dict.fromkeys(required)), "request_fields_optional": [f for f in ALL_REQUEST_FIELDS if f not in required],
        "allowed_products": {p: {"flavor": r.flavor, "size": r["size"], "min_batch_time": int(r.min_batch_time), "training_batches": int(n_by_product[p])} for p, r in products.iterrows()},
        "allowed_operators": sorted(batch["operator"].unique().tolist()),
        "interval": {"level": 0.8, "residual_low": q_low, "residual_high": q_high, "method": "10th and 90th percentile of cross-validated residuals (actual - predicted)"},
        "validation": {"repeated_cv": public(results[selected])["cv"], "leave_one_out": public(results[selected])["loo"], "walk_forward": public(results[selected])["walk"],
                       "baselines_repeated_cv": {b: public(results[b])["cv"] for b in BASELINES_FOR_PAIRING}, "paired_vs_baselines": paired},
        "training": {"n_batches": int(len(batch)), "date_range": [str(batch["date"].min().date()), str(batch["date"].max().date())], "fit_on": "all 38 batches (no hold-out is possible at this size)"},
        "limitations": ["Only 38 batches from 29 Aug - 3 Sep 2024: results are indicative, not conclusive.",
                        "Only 5 batches of the 2 L product and 1 of OR-600: size/product effects rest on very few batches.",
                        "The model mainly learns bottle size (minimum batch time); operator, schedule and history features did not improve cross-validated error.",
                        "About 36% of actual production time is downtime (equipment, inventory, operator events) that is recorded only after the batch and cannot be known in advance.",
                        "Operators handled different products, so operator coefficients are confounded and must not be read as performance."],
        "disclaimer": DISCLAIMER, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "libraries": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    figs = figures(results, specs, selected, batch, y, arrays[selected]["loo_pred"], arrays[base_name]["loo_pred"])

    with tracker.start(f"FINAL_{selected}_SELECTED") as run:
        run.tags({"run_kind": "final", "best": "true", "valid": "true", "deployable": "true", "model_family": sel_spec["family"], "feature_set": sel_spec["feature_set"],
                  "selection_rule": "one-standard-error rule on repeated-CV MAE"})
        run.params({"model_family": sel_spec["family"], "feature_set": sel_spec["feature_set"], "features": ",".join(sel_spec["columns"]), "hyperparameters": json.dumps(HYPERPARAMS[sel_spec["family"]]),
                    "fit_on": "all 38 batches", "selected_from": selected})
        log_eval(run, results[selected])
        for b, pc in paired.items():
            run.metrics({"mean_gain_min": pc["mean_gain_min"], "ci95_low": pc["ci95_low"], "ci95_high": pc["ci95_high"], "wilcoxon_p": pc["wilcoxon_p"]}, f"paired_vs_{b}_")
        for fname, fig in figs.items():
            run.figure(fig, fname)
        run.log_json(card, "model_card.json"); run.log_json({"feature_decisions": FEATURE_DECISIONS}, "feature_decisions.json")
        run.model(final_model, X_all.head(5), final_model.predict(X_all.head(5)))
        final_run_id = run.run_id

    R = {"n": int(len(batch)), "validation": {"n_splits": N_SPLITS, "n_repeats": N_REPEATS, "walk_forward_start_batch": WALK_START + 1},
         "xgboost_included": HAVE_XGB, "selected": selected, "selection": sel_info, "paired": paired, "mlflow_final_run_id": final_run_id,
         "candidates": {n: {"kind": specs[n]["kind"], "family": specs[n]["family"], "feature_set": specs[n]["feature_set"], "deployable": specs[n]["deployable"],
                            "description": specs[n]["description"], "features": specs[n]["columns"], **public(results[n])} for n in specs},
         "leakage_demo": public(leak), "context": {**reconcile(batch), "efficiency_by_operator": efficiency_by(batch, "operator").to_dict("records"),
                                                  "efficiency_by_product": efficiency_by(batch, "product").to_dict("records")},
         "quality_checks": prep["quality"].to_dict("records"), "feature_decisions": FEATURE_DECISIONS, "model_card_path": "models/model_card.json"}

    if write_outputs:
        (ROOT / "models").mkdir(exist_ok=True); (ROOT / "reports").mkdir(exist_ok=True); (ROOT / "images").mkdir(exist_ok=True)
        joblib.dump(final_model, MODEL_PATH); CARD_PATH.write_text(json.dumps(card, indent=2))
        (ROOT / "reports" / "experiment_results.json").write_text(json.dumps(R, indent=2))
        rows = [{"candidate": n, "kind": v["kind"], "family": v["family"], "feature_set": v["feature_set"], "deployable": v["deployable"],
                 "cv_mae": v["cv"]["mae"], "cv_mae_sd": v["cv"]["mae_sd"], "cv_mae_se": v["cv"]["mae_se"], "cv_rmse": v["cv"]["rmse"], "cv_r2": v["cv"]["r2"],
                 "loo_mae": v["loo"]["mae"], "loo_rmse": v["loo"]["rmse"], "loo_r2": v["loo"]["r2"],
                 "walk_mae": v["walk"]["mae"], "walk_rmse": v["walk"]["rmse"], "walk_r2": v["walk"]["r2"], "selected": n == selected} for n, v in R["candidates"].items()]
        pd.DataFrame(rows).sort_values("cv_mae").round(4).to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
        for fname, fig in figs.items():
            fig.savefig(ROOT / "images" / fname, dpi=130, bbox_inches="tight")
        if use_mlflow:
            tracker.m.search_runs(experiment_names=[EXPERIMENT], order_by=["start_time ASC"]).to_csv(ROOT / "reports" / "mlflow_runs_export.csv", index=False)
            if tracker.uri == f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}":
                make_portable(ROOT / "mlflow.db", ROOT)
        try:
            from scripts.make_report import build_report
            build_report()
        except Exception as e:                          # the report is a convenience; never fail training because of it
            print("report not rebuilt:", e)
    for fig in figs.values():
        plt.close(fig)
    if write_outputs:
        print(f"\nModel saved to {MODEL_PATH.relative_to(ROOT)}; card at {CARD_PATH.relative_to(ROOT)}; report at docs/model_evaluation_report.md")
    return R


BASELINES_FOR_PAIRING = ["baseline_min_plus_mean_excess", "baseline_mean_duration", "baseline_min_batch_time"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracking-uri", default=None)
    ap.add_argument("--no-mlflow", action="store_true", help="skip MLflow tracking (quick check)")
    ap.add_argument("--reset", action="store_true", help="delete mlflow.db and mlartifacts/ first so a rerun does not duplicate every run")
    a = ap.parse_args()
    if a.reset and not a.no_mlflow:
        import shutil
        (ROOT / "mlflow.db").unlink(missing_ok=True); shutil.rmtree(ROOT / "mlartifacts", ignore_errors=True)
        print("reset: removed mlflow.db and mlartifacts/")
    run_experiments(use_mlflow=not a.no_mlflow, tracking_uri=a.tracking_uri)


if __name__ == "__main__":
    main()
