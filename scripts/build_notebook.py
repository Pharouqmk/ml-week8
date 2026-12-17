"""Builds notebooks/Manufacturing_Duration_Prediction.ipynb with real, executed outputs (no Jupyter needed).
Run from the project root:   python scripts/build_notebook.py
You can also just open the notebook in Jupyter and use Run All; the cells are ordinary Python."""
import ast
import base64
import contextlib
import io
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "Manufacturing_Duration_Prediction.ipynb"
CELLS = []


def md(t): CELLS.append(("markdown", t.strip("\n")))
def code(t): CELLS.append(("code", t.strip("\n")))


md("""
# Predicting Soda-Bottling Batch Duration (Proof of Concept)
**AnalystLab Africa · Week 8 · Track 3: Machine Learning Engineering**

**Question.** Can information a planner has *before* a batch starts (product, size, operator, planned start, recent history) estimate how long the batch will actually take?

**Honest framing.** There are only **38 batches** from one 6-day period. This notebook is an educational proof of concept: the aim is a correct, leak-free, well-validated workflow, not a production model.

Contents: 1 Load and inspect · 2 Data quality · 3 Duration, excess and efficiency · 4 Downtime reshape and the leakage trap · 5 EDA · 6 Feature decisions · 7 Baselines and models · 8 Selection · 9 Predictions · 10 Conclusions
""")
code("""
import sys, warnings, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
warnings.filterwarnings("ignore")
ROOT = Path("..").resolve(); sys.path.insert(0, str(ROOT))
from src.data_prep import *
from src.evaluate import *
from src.models import candidates, make_pipeline, FAMILY_NAMES
from src.train import evaluate_candidate, select_model, public
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30); sns.set_theme(style="whitegrid")
""")
md("## 1. Load and inspect the four tables")
code("""
tables = load_tables()
for name, df in tables.items():
    print(f"{name:20s} shape {df.shape}")
tables["line_productivity"].head(3)
""")
code("""
print(tables["products"].to_string(index=False)); print()
print(tables["downtime_factors"].to_string(index=False))
""")
md("""
**Things found in the raw workbook** (all handled in `src/data_prep.py`):
- *Line downtime* is wide (one column per factor) and has a banner row (`Downtime factor`) above the real header, so a default read mislabels the columns.
- `End Time` of the last batch is stored as a 1900-01-01 datetime (an Excel artefact), the only batch that crosses midnight.
- Start/End times have no date, so elapsed time must use 24-hour wrap-around arithmetic.
""")
md("## 2. Data quality checks")
code("""
batch = build_batch_table(tables)
qc = quality_checks(tables, batch)
qc[["check", "passed", "detail"]]
""")
md("""
Everything passes except one **documented finding**: batch 422148 starts at 22:55 on 3 Sep, exactly 24 h after the previous batch ended on 2 Sep. Its Date is probably the *finish* date. Duration is unaffected (computed from clock times) and no feature uses this batch's day. The record is kept and flagged, not silently edited.
""")
md("## 3. Actual duration, minimum time, excess and efficiency")
code("""
print("Midnight batch:"); print(batch.loc[batch.crosses_midnight, ["batch", "start_time", "end_time", "duration_min"]].to_string(index=False))
r = reconcile(batch); print(); print(json.dumps(r, indent=2))
print(f"\\nEfficiency = standard / actual = {r['total_standard_min']:.0f} / {r['total_actual_min']:.0f} = {r['overall_efficiency_pct']:.2f}%  (never actual / standard)")
""")
code("""
pd.concat([efficiency_by(batch, "product"), efficiency_by(batch, "operator").rename(columns={"operator": "product"})], keys=["by product", "by operator"])
""")
md("## 4. Downtime: long format, reconciliation, and the leakage trap")
code("""
long = downtime_long(tables["line_downtime_wide"], tables["downtime_factors"])
print(f"{len(long)} recorded (batch, factor) rows; wide table had {tables['line_downtime_wide'].shape[1]} factor columns x {len(tables['line_downtime_wide'])} batches")
top = long.groupby(["factor_description", "operator_error"]).downtime_min.agg(events="count", minutes="sum").reset_index().sort_values("minutes", ascending=False)
top["share_pct"] = (top.minutes / top.minutes.sum() * 100).round(1); top
""")
code("""
print("Batches where recorded downtime == excess time:", int((batch.downtime_minus_excess == 0).sum()), "of", len(batch))
print("Blank downtime rows:", int((tables["line_downtime_wide"].notna().sum(axis=1) == 0).sum()), "| zero-excess batches:", int((batch.excess_min == 0).sum()))
""")
md("""
**Key finding for the ML design.** Recorded downtime equals excess time for *every* batch, so `duration = minimum time + downtime` exactly. Downtime is therefore a perfect, useless predictor: it is only known after the batch ends. Any model that sees it is cheating, which is demonstrated in section 7. Blank cells are safely read as 0 minutes: the 3 blank rows are exactly the 3 zero-excess batches.
""")
md("## 5. Exploratory analysis")
code("""
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
sns.histplot(batch.duration_min, bins=14, ax=ax[0], color="#1f77b4"); ax[0].set_title("Actual batch duration (min)")
sns.boxplot(data=batch, x="product", y="duration_min", ax=ax[1], color="#9ecae1"); sns.stripplot(data=batch, x="product", y="duration_min", ax=ax[1], color="k", size=3)
ax[1].set_title("Duration by product"); ax[1].tick_params(axis="x", rotation=30)
sns.boxplot(data=batch, x="operator", y="excess_min", ax=ax[2], color="#fdd0a2"); sns.stripplot(data=batch, x="operator", y="excess_min", ax=ax[2], color="k", size=3); ax[2].set_title("Excess time by operator")
plt.tight_layout(); plt.savefig(ROOT / "images" / "fig_eda_distributions.png", dpi=130, bbox_inches="tight")
print(batch.duration_min.describe().round(1).to_string())
""")
code("""
print(pd.crosstab(batch.operator, batch["product"], margins=True)); print()
print(batch.groupby("size").agg(batches=("batch", "count"), mean_duration=("duration_min", "mean"), sd_duration=("duration_min", "std"), mean_excess=("excess_min", "mean")).round(1))
""")
md("""
- Duration clusters by **bottle size**: 600 ml batches (n = 33) average about 94 min, 2 L batches (n = 5) about 153 min.
- Within the 600 ml group the spread is still large (SD about 20 min). That spread is downtime.
- **Operators are confounded with products** (Mac never ran CO-600; Dee never ran LE-600 or CO-2L; each operator handled only 8 to 11 batches), so operator differences cannot be read as skill.
""")
md("## 6. Feature decisions")
code("""
pd.DataFrame(FEATURE_DECISIONS, columns=["column", "decision", "reason"])
""")
code("""
print("min_batch_time vs size_litres correlation: %.3f (redundant, one carries the other)" % batch[["min_batch_time", "size_litres"]].corr().iloc[0, 1])
# flavour ablation promised in the feature table: does flavour add anything beyond minimum batch time?
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import Ridge
y = batch[TARGET].to_numpy()
flav = Pipeline([("p", ColumnTransformer([("n", "passthrough", ["min_batch_time"]), ("c", OneHotEncoder(handle_unknown="ignore"), ["flavor"])])), ("m", Ridge(3.0))])
for label, mdl, cols in [("min_batch_time only", make_pipeline("ridge", "A_min_batch_time"), ["min_batch_time"]), ("+ flavour", flav, ["min_batch_time", "flavor"])]:
    cv = repeated_cv(mdl, batch[cols], y); print(f"{label:22s} CV MAE {cv['mae']:.2f} +/- {cv['mae_se']:.2f}  R2 {cv['r2']:.3f}")
""")
md("""
## 7. Baselines and models
Validation for 38 batches: **20x repeated 5-fold CV** (primary), **leave-one-out**, and **walk-forward** (train on the past, predict the next batch). No hyper-parameter search is run because it would overfit the folds. Every candidate uses the same pre-production features only.
""")
code("""
specs = candidates(); results = {}
for name, spec in specs.items():
    results[name] = evaluate_candidate(spec, batch, y)
table = pd.DataFrame([{"candidate": n, "kind": specs[n]["kind"], "deployable": specs[n]["deployable"], "CV MAE": r["cv"]["mae"], "SE": r["cv"]["mae_se"], "CV RMSE": r["cv"]["rmse"],
                       "CV R2": r["cv"]["r2"], "LOO MAE": r["loo"]["mae"], "LOO R2": r["loo"]["r2"], "Walk-fwd MAE": r["walk"]["mae"]} for n, r in results.items()]).sort_values("CV MAE")
table.round(2).reset_index(drop=True)
""")
code("""
leak_X = batch[["min_batch_time", "downtime_recorded_min"]]
from sklearn.linear_model import LinearRegression
leak = repeated_cv(LinearRegression(), leak_X, y)
print(f"LEAKAGE DEMO (invalid): adding recorded downtime -> CV MAE {leak['mae']:.4f} min, R2 {leak['r2']:.4f}")
print("Perfect scores are a warning sign, not a success: downtime is only known after the batch ends.")
""")
md("## 8. Model selection and comparison with the baselines")
code("""
selected, info = select_model(results, specs)
print("Best raw CV MAE (ML):", info["best_cv_mae_model"], round(info["best_cv_mae"], 2), "| one-SE limit:", round(info["one_se_limit"], 2))
print("Eligible within 1 SE:", info["eligible"]); print("SELECTED (simplest eligible):", selected)
rows = []
for b in ["baseline_min_plus_mean_excess", "baseline_mean_duration", "baseline_min_batch_time"]:
    pc = paired_comparison(results[b]["cv"]["abs_err_by_batch"], results[selected]["cv"]["abs_err_by_batch"]); rows.append({"baseline": b, **{k: round(v, 3) for k, v in pc.items()}})
pd.DataFrame(rows)
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True, sharey=True)
for a, nm, ttl in [(ax[0], "baseline_min_plus_mean_excess", "Baseline: minimum time + average excess"), (ax[1], selected, "Selected: " + selected)]:
    p = results[nm]["loo"]["pred"]
    for prod, g in batch.groupby("product"): a.scatter(y[g.index], p[g.index], label=prod, s=34)
    lim = [55, 215]; a.plot(lim, lim, "k--", lw=1); a.set_title(ttl, fontsize=10); a.set_xlabel("Actual duration (min)")
ax[0].set_ylabel("Leave-one-out prediction (min)"); ax[1].legend(fontsize=7); plt.tight_layout()
""")
md("""
**Reading the results.**
- Against *"minimum time only"* (assume no downtime) the model is far better: it learns that batches take longer than their minimum.
- Against *"minimum time + average excess"* the gain is about zero. The selected linear model **is** essentially that rule, with bottle size as the only signal.
- Operator, planned start hour, weekend and previous-batch history did **not** lower cross-validated error for any algorithm; with 38 batches they add noise faster than signal.
- The remaining error (about 19 min MAE) is downtime, which planning data cannot predict.
""")
md("## 9. Using the deployed model (same code path as the API)")
code("""
import joblib
from src.predictor import predict_from_request
model = joblib.load(ROOT / "models" / "duration_model.joblib"); card = json.loads((ROOT / "models" / "model_card.json").read_text())
for payload in [{"product": "CO-600"}, {"product": "CO-2L", "operator": "Mac", "planned_start_time": "22:55", "production_date": "2024-09-02"}, {"product": "XX-9"}]:
    resp, errors = predict_from_request(model, card, payload)
    print(payload, "->", {k: resp[k] for k in ("predicted_duration_minutes", "likely_range_minutes", "predicted_efficiency_pct")} if resp else {"errors": errors})
""")
md("""
## 10. Conclusions and limitations
1. A leak-free pipeline, three validation methods and baselines were built; the selected model is a simple size-based regression.
2. It does **not** beat a one-line planning rule, which is the honest and useful result: with this data, ML adds explainability and a deployment path, not accuracy.
3. About 36% of production time is downtime (machine adjustment, machine failure and inventory shortage are about 58% of it). Reducing and recording downtime matters more than modelling duration.
4. **Before real deployment** the company needs months of batches (hundreds), more 2 L and rare-product batches, structured planned-vs-unplanned stop codes, a true hold-out period and drift monitoring.
5. Operator is confounded with product; this model must not be used to judge operators.
""")


# ------------------------------------------------------------------ minimal notebook executor (so outputs are real and embedded)
def run():
    os.chdir(ROOT / "notebooks")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns, cells, n = {"__name__": "__main__"}, [], 0
    for kind, src in CELLS:
        lines = src.split("\n")
        source = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        if kind == "markdown":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": source})
            continue
        n += 1
        outs, buf = [], io.StringIO()
        tree = ast.parse(src)
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        value, err = None, None
        with contextlib.redirect_stdout(buf):
            try:
                exec(compile(tree, "<cell>", "exec"), ns)
                if last is not None:
                    value = eval(compile(last, "<cell>", "eval"), ns)
            except Exception:
                err = traceback.format_exc()
        if buf.getvalue():
            outs.append({"output_type": "stream", "name": "stdout", "text": buf.getvalue().splitlines(True)})
        if err:
            print(err)
            raise SystemExit(f"cell {n} failed")
        if value is not None:
            data = {"text/plain": repr(value).splitlines(True)}
            if hasattr(value, "_repr_html_"):
                data["text/html"] = value._repr_html_().splitlines(True)
            outs.append({"output_type": "execute_result", "execution_count": n, "data": data, "metadata": {}})
        for num in plt.get_fignums():
            bio = io.BytesIO(); plt.figure(num).savefig(bio, format="png", dpi=110, bbox_inches="tight")
            outs.append({"output_type": "display_data", "data": {"image/png": base64.b64encode(bio.getvalue()).decode(), "text/plain": ["<Figure>"]}, "metadata": {}})
        plt.close("all")
        cells.append({"cell_type": "code", "execution_count": n, "metadata": {}, "outputs": outs, "source": source})
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT), f"({len(cells)} cells, {n} code cells executed)")


if __name__ == "__main__":
    run()
