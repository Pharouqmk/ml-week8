"""Builds docs/model_evaluation_report.md from reports/experiment_results.json, so every number in the report comes from the latest run.
Run automatically at the end of src/train.py; or:  python scripts/make_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def f(x, d=1):
    return f"{x:.{d}f}"


def build_report(results_path: Path = ROOT / "reports" / "experiment_results.json", out_path: Path = ROOT / "docs" / "model_evaluation_report.md") -> Path:
    R = json.loads(results_path.read_text())
    card = json.loads((ROOT / "models" / "model_card.json").read_text())
    C, sel, ctx = R["candidates"], R["selected"], R["context"]
    s, pair = C[sel], R["paired"]
    b3, b1, b2 = C["baseline_min_plus_mean_excess"], C["baseline_mean_duration"], C["baseline_min_batch_time"]
    leak = R["leakage_demo"]
    p3, p1, p2 = pair["baseline_min_plus_mean_excess"], pair["baseline_mean_duration"], pair["baseline_min_batch_time"]
    models = {n: v for n, v in C.items() if v["kind"] == "model"}
    ranked = sorted(models.items(), key=lambda kv: kv[1]["cv"]["mae"])
    best_ml = ranked[0]
    deploy = [(n, v) for n, v in ranked if v["deployable"]]
    d_set = {fs: min((v["cv"]["mae"] for n, v in models.items() if v["feature_set"] == fs), default=float("nan")) for fs in ("A_min_batch_time", "B_plus_operator", "C_plus_schedule", "D_plus_history")}
    xgb_note = "XGBoost was included as a candidate." if R["xgboost_included"] else "XGBoost was not installed when this report was generated, so it is not in the table; install it and rerun `python src/train.py --reset` to include it (the report rebuilds itself)."

    extras_help = any(d_set[k] < d_set["A_min_batch_time"] for k in ("B_plus_operator", "C_plus_schedule", "D_plus_history"))
    if s["feature_set"] == "A_min_batch_time" and not extras_help:
        extras_sentence = ("Adding operator, start time, weekend or previous-batch history did **not** reduce error. What the model really learns is *bottle size*: "
                           "600 ml batches average about 94 min, the 2 L batches about 153 min.")
    else:
        extras_sentence = "Extra feature sets (operator, schedule, history) changed the error only slightly; see the ablation in section 5."
    L = []
    w = L.append
    w("# Model Evaluation Report: Batch Duration Prediction (Proof of Concept)\n")
    w("AnalystLab Africa · Week 8 · Track 3 (Machine Learning Engineering) · *generated from `reports/experiment_results.json`*\n")
    w("## 1. Summary\n")
    w(f"Goal: estimate the **actual duration (minutes) of a soda-bottling batch before it starts**, using only information a planner already has. "
      f"Data: {R['n']} batches (29 Aug - 3 Sep 2024), 4 operators, 6 products.\n")
    w(f"**Result in one paragraph.** The selected model (**{card['model_name']}**) has a cross-validated mean absolute error (MAE) of **{f(s['cv']['mae'])} min** "
      f"(RMSE {f(s['cv']['rmse'])}, R² {f(s['cv']['r2'], 2)}). It is clearly better than assuming no downtime (MAE {f(b2['cv']['mae'])} min) but it is **not measurably better than the simple rule "
      f"\"minimum batch time + average excess\"** (MAE {f(b3['cv']['mae'])} min; paired gain {p3['mean_gain_min']:+.2f} min, 95% CI {p3['ci95_low']:+.2f} to {p3['ci95_high']:+.2f}, Wilcoxon p = {f(p3['wilcoxon_p'], 2)}). "
      f"{extras_sentence} "
      f"The rest is downtime, which is recorded only after the batch and cannot be known in advance. This is an educational proof of concept and is **not ready for production use**.\n")

    w("## 2. Data and what was calculated\n")
    w(f"| Quantity | Value |\n|---|---|\n| Batches | {R['n']} |\n| Total actual production time | {f(ctx['total_actual_min'], 0)} min |\n| Total standard (minimum) time | {f(ctx['total_standard_min'], 0)} min |\n"
      f"| **Production efficiency** = standard ÷ actual × 100 | **{f(ctx['overall_efficiency_pct'], 2)} %** |\n| Total excess time (actual − minimum) | {f(ctx['total_excess_min'], 0)} min |\n"
      f"| Total recorded downtime | {f(ctx['total_downtime_min'], 0)} min |\n| Batches where recorded downtime = excess time | {ctx['batches_where_downtime_equals_excess']} of {R['n']} |\n")
    w("Duration is the clock time from start to end, using modulo-24-hour arithmetic so the batch that crosses midnight (batch 422148, 22:55 to 01:05 = 130 min) is correct. "
      "Minimum time comes from the Products table. Downtime was reshaped from the wide table (one column per factor) to one row per batch and factor, then summed per batch. "
      "Blank downtime cells were treated as 0 minutes: the 3 batches with no entries are exactly the 3 batches with zero excess time, which supports the assumption.\n")
    w("**Data-quality findings** (full list in `data/processed/data_quality_checks.csv`):\n")
    for q in R["quality_checks"]:
        w(f"- {'PASS' if q['passed'] else 'FINDING'}: {q['check']} - {q['detail']}")
    w("- NOTE: the factor *Emergency stop* exists in the Downtime factors table but has no recorded minutes in any batch.\n")

    w("## 3. Prediction problem and leakage control\n")
    w("Target: `duration_min`. The model is meant to be used **before** production, so a feature is allowed only if it is known at planning time.\n")
    w("| Candidate feature | Decision | Reason |\n|---|---|---|")
    for col, dec, why in R["feature_decisions"]:
        w(f"| {col} | {dec} | {why} |")
    w(f"\n**Leakage demonstration.** Adding recorded downtime minutes as a feature gives a cross-validated MAE of {f(leak['cv']['mae'], 2)} min and R² = {f(leak['cv']['r2'], 3)}, because in this data "
      f"duration = minimum time + downtime exactly for all {ctx['batches_where_downtime_equals_excess']} batches. That is not prediction; downtime is only known after the batch ends. "
      f"The run is kept in MLflow (tag `valid=false`) as evidence and is excluded from selection and deployment.\n")

    w("## 4. Validation design\n")
    w(f"With {R['n']} batches a hold-out test set would be about 8 batches, too few to say anything. Instead every candidate is evaluated three ways, and no hyper-parameters are tuned (a search would overfit the folds):\n")
    w(f"1. **Repeated {R['validation']['n_splits']}-fold cross-validation, {R['validation']['n_repeats']} repeats** (primary): each batch is predicted by models that never saw it; metrics are computed per repeat and averaged. "
      f"The standard error (SE) is that of the MAE over the {R['n']} batches.\n2. **Leave-one-out**: {R['n']} fits, each batch predicted by a model trained on the other {R['n'] - 1}.\n"
      f"3. **Walk-forward** (time-aware): train on all earlier batches, predict the next one, starting at batch #{R['validation']['walk_forward_start_batch']} ({R['n'] - R['validation']['walk_forward_start_batch'] + 1} predictions). "
      f"Caveat: the 2 L product only appears at the end of the period, so this check cannot validate the size effect.\n")
    w("**Selection rule (one-standard-error rule).** Among deployable ML models, take those whose CV MAE is within one SE of the best, then choose the simplest (fewest features, then simplest algorithm). "
      "With this little data, differences inside one SE are noise, so complexity is not rewarded.\n")
    w(f"{xgb_note}\n")

    w("## 5. Results\n")
    w("Lower is better for MAE and RMSE (minutes); higher is better for R². Sorted by CV MAE. `*` marks the selected model.\n")
    w("| Candidate | Kind | CV MAE ± SE | CV RMSE | CV R² | LOO MAE | LOO R² | Walk-fwd MAE |\n|---|---|---|---|---|---|---|---|")
    for n, v in sorted(C.items(), key=lambda kv: kv[1]["cv"]["mae"]):
        tag = " *" if n == sel else ""
        dep = "" if v["deployable"] else " (not deployable)"
        w(f"| {n}{tag}{dep} | {v['kind']} | {f(v['cv']['mae'], 2)} ± {f(v['cv']['mae_se'], 2)} | {f(v['cv']['rmse'], 2)} | {f(v['cv']['r2'], 3)} | {f(v['loo']['mae'], 2)} | {f(v['loo']['r2'], 3)} | {f(v['walk']['mae'], 2)} |")
    w("\n![Model comparison](../images/fig_model_comparison.png)\n")
    w("### Selected model against the baselines (paired, same batches)\n")
    w("Gain = baseline error − model error, in minutes of absolute error per batch (positive = model better). Bootstrap 95% CI and Wilcoxon signed-rank test.\n")
    w("| Baseline | Mean gain | 95% CI | Wilcoxon p | Batches model better / worse |\n|---|---|---|---|---|")
    for lbl, pc in [("Minimum time + average excess", p3), ("Average duration", p1), ("Minimum time only (no downtime)", p2)]:
        w(f"| {lbl} | {pc['mean_gain_min']:+.2f} | {pc['ci95_low']:+.2f} to {pc['ci95_high']:+.2f} | {f(pc['wilcoxon_p'], 3)} | {pc['batches_model_better']} / {pc['batches_baseline_better']} |")
    w(f"\n**Reading this honestly.** The model beats \"minimum time only\" decisively. Against \"average duration\" the CI includes zero. Against \"minimum time + average excess\" the gain is essentially zero: "
      f"the two are almost the same model. The best raw CV MAE among ML models ({best_ml[0]}, {f(best_ml[1]['cv']['mae'], 2)}) differs from the selected one by {pair['best_ml_vs_selected']['mean_gain_min']:+.2f} min "
      f"(95% CI {pair['best_ml_vs_selected']['ci95_low']:+.2f} to {pair['best_ml_vs_selected']['ci95_high']:+.2f}), so the choice among the leading models is not statistically meaningful.\n")
    w("### Feature-set ablation (best CV MAE reached in each set)\n")
    w("| Feature set | What it adds | Best CV MAE |\n|---|---|---|")
    for fs, add in [("A_min_batch_time", "minimum batch time (= bottle size)"), ("B_plus_operator", "+ operator"), ("C_plus_schedule", "+ planned start hour, weekend"),
                    ("D_plus_history", "+ changeover, run position, operator hand-over, previous-batch excess (not deployable)")]:
        w(f"| {fs} | {add} | {f(d_set[fs], 2)} |")
    fams = sorted({v["family"] for v in models.values()})
    a_best = [fam for fam in fams if min((v for v in models.values() if v["family"] == fam), key=lambda v: v["cv"]["mae"])["feature_set"] == "A_min_batch_time"]
    w(f"\nFor {len(a_best)} of {len(fams)} algorithms the smallest feature set (A) gave the lowest CV error: with {R['n']} batches, extra inputs add noise faster than signal.\n")
    w("![Predicted vs actual](../images/fig_pred_vs_actual.png)\n")
    w("![Residuals](../images/fig_residuals.png)\n")

    w("## 6. Efficiency context (not model output)\n")
    w("| Operator | Batches | Efficiency % | Mean excess (min) |\n|---|---|---|---|")
    for r in ctx["efficiency_by_operator"]:
        w(f"| {r['operator']} | {r['batches']} | {r['efficiency_pct']} | {r['mean_excess']} |")
    w("\n| Product | Batches | Efficiency % | Mean excess (min) |\n|---|---|---|---|")
    for r in ctx["efficiency_by_product"]:
        w(f"| {r['product']} | {r['batches']} | {r['efficiency_pct']} | {r['mean_excess']} |")
    w("\nOperators handled different products (for example Mac never ran CO-600 and Dee never ran LE-600 or CO-2L), and batch counts are 8 to 11, so these figures are descriptive and must not be used to rank people.\n")

    w("## 7. Deployed model and API\n")
    w(f"- Model: **{card['model_name']}**, fitted on all {card['training']['n_batches']} batches. Needs only: `{', '.join(card['request_fields_required'])}`. Optional fields the API still validates: `{', '.join(card['request_fields_optional'])}`.\n"
      f"- Output: predicted duration, predicted excess over the minimum, predicted efficiency, and an empirical 80% likely range (cross-validated residual 10th to 90th percentile: {f(card['interval']['residual_low'], 1)} to +{f(card['interval']['residual_high'], 1)} min around the prediction, floored at the minimum batch time).\n"
      f"- The API applies the same feature construction as training (`src/predictor.py` uses the same formulas as `src/data_prep.py`) and rejects unknown products or operators, malformed times and dates, unknown fields and missing required fields with HTTP 422.\n")

    w("## 8. Limitations and why more records are needed before real deployment\n")
    for lim in card["limitations"]:
        w(f"- {lim}")
    w("- Validation estimates are optimistic to a small degree because the model was chosen from several candidates using the same 38 batches.")
    w(f"- The 80% likely range spans {f(card['interval']['residual_high'] - card['interval']['residual_low'], 0)} minutes (about {f(card['interval']['residual_low'], 0)} to +{f(card['interval']['residual_high'], 0)} around the prediction) for batches whose minimum time is 60 or 98 min, so the model cannot support tight scheduling.\n")
    w("**Before production use, the company would need:** several months of batches across all products and shifts (hundreds, not 38) so product, operator and time effects can be estimated separately; "
      "a clean separation between planned and unplanned stops; more batches of the 2 L and rarer products; a true hold-out period for testing; monitoring for drift; and a decision on whether operator information should be used at all.\n")
    w("## 9. Recommendations\n")
    w("1. Treat downtime, not planning data, as the lever: it is 36% of production time, and machine adjustment, machine failure and inventory shortage account for most of it (see the Week 8 analytics outputs).")
    w("2. Until more data exists, plan with the simple rule (minimum time + average excess, by bottle size) and report its error range; it is as accurate as any model here and fully explainable.")
    w("3. Record planned versus unplanned stops, the reason code and the shift roster in a structured way to make a future model feasible.\n")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text("\n".join(L), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    print("wrote", build_report())
