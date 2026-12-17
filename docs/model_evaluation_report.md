# Model Evaluation Report: Batch Duration Prediction (Proof of Concept)

AnalystLab Africa · Week 8 · Track 3 (Machine Learning Engineering) · *generated from `reports/experiment_results.json`*

## 1. Summary

Goal: estimate the **actual duration (minutes) of a soda-bottling batch before it starts**, using only information a planner already has. Data: 38 batches (29 Aug - 3 Sep 2024), 4 operators, 6 products.

**Result in one paragraph.** The selected model (**Linear Regression (A_min_batch_time)**) has a cross-validated mean absolute error (MAE) of **19.3 min** (RMSE 23.7, R² 0.36). It is clearly better than assuming no downtime (MAE 36.5 min) but it is **not measurably better than the simple rule "minimum batch time + average excess"** (MAE 19.1 min; paired gain -0.24 min, 95% CI -2.68 to +1.92, Wilcoxon p = 0.91). Adding operator, start time, weekend or previous-batch history did **not** reduce error. What the model really learns is *bottle size*: 600 ml batches average about 94 min, the 2 L batches about 153 min. The rest is downtime, which is recorded only after the batch and cannot be known in advance. This is an educational proof of concept and is **not ready for production use**.

## 2. Data and what was calculated

| Quantity | Value |
|---|---|
| Batches | 38 |
| Total actual production time | 3858 min |
| Total standard (minimum) time | 2470 min |
| **Production efficiency** = standard ÷ actual × 100 | **64.02 %** |
| Total excess time (actual − minimum) | 1388 min |
| Total recorded downtime | 1388 min |
| Batches where recorded downtime = excess time | 38 of 38 |

Duration is the clock time from start to end, using modulo-24-hour arithmetic so the batch that crosses midnight (batch 422148, 22:55 to 01:05 = 130 min) is correct. Minimum time comes from the Products table. Downtime was reshaped from the wide table (one column per factor) to one row per batch and factor, then summed per batch. Blank downtime cells were treated as 0 minutes: the 3 batches with no entries are exactly the 3 batches with zero excess time, which supports the assumption.

**Data-quality findings** (full list in `data/processed/data_quality_checks.csv`):

- PASS: 38 batches, 4 operators, 6 products, 12 factors - 38 batches, 4 operators, 6 products, 12 factors
- PASS: No duplicate batch IDs (Line productivity) - 0 duplicates
- PASS: No duplicate batch IDs (Line downtime) - 0 duplicate keys
- PASS: Same batch IDs in both tables - 0 IDs differ
- PASS: Every product ID exists in Products - 0 unknown
- PASS: Downtime columns are exactly the factor IDs - [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
- PASS: No missing values in Line productivity - 0 missing cells
- PASS: Excel time artefact found and handled - 1 End Time cell(s) stored as 1900-01-01 datetime; clock time extracted
- PASS: Midnight-crossing batches handled - 1 batch(es): [422148]
- PASS: All durations positive and plausible (< 6 h) - min 60, max 205 minutes
- PASS: No negative excess time (no batch faster than its minimum) - min excess 0
- PASS: Batch IDs are in clock order - batch IDs increase with date + start time (used for previous-batch features)
- PASS: Blank downtime rows correspond to zero-excess batches - 3 batches with no downtime entries vs 3 batches with zero excess: blank = 0 minutes is supported
- PASS: Recorded downtime reconciles with excess time - downtime - excess = 0 for 38/38 batches (total downtime 1388 min, total excess 1388 min)
- FINDING: Date field consistent with start time chain - batch(es) [422148] start exactly 24 h after the previous batch ended: the Date appears to be the day the batch finished, not started. Duration is unaffected (computed from clock times); no feature uses the day of these batches
- NOTE: the factor *Emergency stop* exists in the Downtime factors table but has no recorded minutes in any batch.

## 3. Prediction problem and leakage control

Target: `duration_min`. The model is meant to be used **before** production, so a feature is allowed only if it is known at planning time.

| Candidate feature | Decision | Reason |
|---|---|---|
| min_batch_time | INCLUDE (sets A-D) | Standard time for the product, known before production. Also encodes bottle size: 60 min = 600 ml, 98 min = 2 L (perfectly collinear with size). |
| size / size_litres | EXCLUDE | Redundant: identical to min_batch_time in this data (every 600 ml product is 60 min, the only 2 L product is 98 min). |
| flavor | EXCLUDE | 5 flavours over 38 batches (Orange has 1 batch); flavour adds no information beyond product and cannot be estimated reliably. Tested in the notebook ablation. |
| product | EXCLUDE (as ID) | Six levels, one with a single batch; its measurable effect is already carried by min_batch_time. Used for grouping and reporting only. |
| operator | INCLUDE (sets B-D) | Rostered before the batch. Confounded with product (e.g. Mac never ran CO-600) so any effect is not a performance judgement of the person. |
| start_hour | INCLUDE (sets C-D) | Planned start time of day, known in advance (captures shift / fatigue patterns if any). |
| is_weekend | INCLUDE (sets C-D) | Known from the production date. Day-of-week as a number is not used (only 5 distinct dates). |
| changeover | INCLUDE (set D) | 1 when the product differs from the previous batch; known from the production plan. Needs line context, so not deployable via the API. |
| run_position | INCLUDE (set D) | Position of the batch inside a run of the same product (1 = first). Known from the plan. Needs line context. |
| operator_handover | INCLUDE (set D) | 1 when the operator differs from the previous batch. Known from the roster. Needs line context. |
| prev_batch_excess_min | INCLUDE (set D) | Excess minutes of the previous batch: known the moment the next batch starts (0 for the first batch). Needs line context. |
| batch (ID) | EXCLUDE | Sequential identifier = a proxy for calendar time. It has no causal meaning and would not generalise. |
| date | EXCLUDE | Only 5 dates; would let a model memorise days. is_weekend keeps the useful part. |
| end_time / duration_min | EXCLUDE (target / leakage) | duration_min is the target; end time is only known after the batch finishes. |
| excess_min / efficiency_pct | EXCLUDE (leakage) | Computed from the target. |
| downtime minutes (any factor, total, operator-error) | EXCLUDE (leakage) | Recorded after the batch. In this data excess_min equals recorded downtime for all 38 batches, so duration = min_batch_time + downtime exactly: a model that sees downtime is not predicting, it is subtracting. |

**Leakage demonstration.** Adding recorded downtime minutes as a feature gives a cross-validated MAE of 0.00 min and R² = 1.000, because in this data duration = minimum time + downtime exactly for all 38 batches. That is not prediction; downtime is only known after the batch ends. The run is kept in MLflow (tag `valid=false`) as evidence and is excluded from selection and deployment.

## 4. Validation design

With 38 batches a hold-out test set would be about 8 batches, too few to say anything. Instead every candidate is evaluated three ways, and no hyper-parameters are tuned (a search would overfit the folds):

1. **Repeated 5-fold cross-validation, 20 repeats** (primary): each batch is predicted by models that never saw it; metrics are computed per repeat and averaged. The standard error (SE) is that of the MAE over the 38 batches.
2. **Leave-one-out**: 38 fits, each batch predicted by a model trained on the other 37.
3. **Walk-forward** (time-aware): train on all earlier batches, predict the next one, starting at batch #21 (18 predictions). Caveat: the 2 L product only appears at the end of the period, so this check cannot validate the size effect.

**Selection rule (one-standard-error rule).** Among deployable ML models, take those whose CV MAE is within one SE of the best, then choose the simplest (fewest features, then simplest algorithm). With this little data, differences inside one SE are noise, so complexity is not rewarded.

XGBoost was included as a candidate.

## 5. Results

Lower is better for MAE and RMSE (minutes); higher is better for R². Sorted by CV MAE. `*` marks the selected model.

| Candidate | Kind | CV MAE ± SE | CV RMSE | CV R² | LOO MAE | LOO R² | Walk-fwd MAE |
|---|---|---|---|---|---|---|---|
| baseline_min_plus_mean_excess | baseline | 19.08 ± 2.26 | 23.58 | 0.364 | 19.06 | 0.372 | 20.39 |
| ridge__A_min_batch_time | model | 19.23 ± 2.21 | 23.60 | 0.363 | 19.18 | 0.369 | 23.98 |
| linear__A_min_batch_time * | model | 19.33 ± 2.21 | 23.68 | 0.358 | 19.21 | 0.367 | 24.11 |
| xgb__A_min_batch_time | model | 19.68 ± 2.27 | 24.51 | 0.311 | 19.18 | 0.370 | 26.24 |
| ridge__C_plus_schedule | model | 19.95 ± 2.34 | 24.84 | 0.294 | 19.31 | 0.325 | 25.07 |
| ridge__B_plus_operator | model | 19.97 ± 2.41 | 25.03 | 0.283 | 19.67 | 0.303 | 24.41 |
| xgb__B_plus_operator | model | 20.11 ± 2.55 | 26.04 | 0.220 | 18.99 | 0.318 | 27.89 |
| xgb__C_plus_schedule | model | 20.27 ± 2.44 | 25.92 | 0.228 | 19.02 | 0.331 | 23.40 |
| rf__A_min_batch_time | model | 20.49 ± 2.63 | 26.27 | 0.210 | 19.47 | 0.308 | 26.32 |
| linear__B_plus_operator | model | 20.54 ± 2.51 | 25.96 | 0.229 | 20.06 | 0.265 | 25.33 |
| ridge__D_plus_history (not deployable) | model | 20.55 ± 2.25 | 25.26 | 0.269 | 19.77 | 0.328 | 24.93 |
| xgb__D_plus_history (not deployable) | model | 20.58 ± 2.69 | 27.12 | 0.154 | 19.21 | 0.260 | 25.46 |
| rf__D_plus_history (not deployable) | model | 21.10 ± 2.86 | 27.90 | 0.107 | 19.87 | 0.232 | 26.81 |
| tree__A_min_batch_time | model | 21.11 ± 2.49 | 26.92 | 0.167 | 19.21 | 0.367 | 28.48 |
| rf__B_plus_operator | model | 21.13 ± 2.85 | 27.76 | 0.116 | 19.39 | 0.251 | 28.12 |
| rf__C_plus_schedule | model | 21.17 ± 2.74 | 27.46 | 0.135 | 19.69 | 0.266 | 26.46 |
| linear__C_plus_schedule | model | 21.22 ± 2.54 | 26.82 | 0.176 | 20.32 | 0.229 | 26.58 |
| tree__B_plus_operator | model | 21.53 ± 2.74 | 28.49 | 0.066 | 18.41 | 0.337 | 30.11 |
| linear__D_plus_history (not deployable) | model | 22.31 ± 2.31 | 27.42 | 0.138 | 20.85 | 0.254 | 30.90 |
| tree__C_plus_schedule | model | 22.86 ± 2.41 | 29.19 | 0.020 | 21.15 | 0.239 | 29.20 |
| baseline_mean_duration | baseline | 23.29 ± 3.23 | 30.57 | -0.069 | 23.14 | -0.055 | 28.48 |
| tree__D_plus_history (not deployable) | model | 24.37 ± 2.64 | 31.49 | -0.141 | 21.95 | 0.162 | 30.91 |
| baseline_min_batch_time | baseline | 36.53 ± 3.75 | 43.07 | -1.121 | 36.53 | -1.121 | 37.78 |

![Model comparison](../images/fig_model_comparison.png)

### Selected model against the baselines (paired, same batches)

Gain = baseline error − model error, in minutes of absolute error per batch (positive = model better). Bootstrap 95% CI and Wilcoxon signed-rank test.

| Baseline | Mean gain | 95% CI | Wilcoxon p | Batches model better / worse |
|---|---|---|---|---|
| Minimum time + average excess | -0.24 | -2.68 to +1.92 | 0.909 | 21 / 17 |
| Average duration | +3.96 | -0.43 to +8.86 | 0.194 | 21 / 17 |
| Minimum time only (no downtime) | +17.20 | +9.62 to +24.26 | 0.000 | 30 / 8 |

**Reading this honestly.** The model beats "minimum time only" decisively. Against "average duration" the CI includes zero. Against "minimum time + average excess" the gain is essentially zero: the two are almost the same model. The best raw CV MAE among ML models (ridge__A_min_batch_time, 19.23) differs from the selected one by +0.09 min (95% CI -0.39 to +0.62), so the choice among the leading models is not statistically meaningful.

### Feature-set ablation (best CV MAE reached in each set)

| Feature set | What it adds | Best CV MAE |
|---|---|---|
| A_min_batch_time | minimum batch time (= bottle size) | 19.23 |
| B_plus_operator | + operator | 19.97 |
| C_plus_schedule | + planned start hour, weekend | 19.95 |
| D_plus_history | + changeover, run position, operator hand-over, previous-batch excess (not deployable) | 20.55 |

For 5 of 5 algorithms the smallest feature set (A) gave the lowest CV error: with 38 batches, extra inputs add noise faster than signal.

![Predicted vs actual](../images/fig_pred_vs_actual.png)

![Residuals](../images/fig_residuals.png)

## 6. Efficiency context (not model output)

| Operator | Batches | Efficiency % | Mean excess (min) |
|---|---|---|---|
| Charlie | 11 | 66.84 | 34.91 |
| Dee | 11 | 64.08 | 33.64 |
| Dennis | 8 | 63.17 | 37.75 |
| Mac | 8 | 60.94 | 41.5 |

| Product | Batches | Efficiency % | Mean excess (min) |
|---|---|---|---|
| CO-2L | 5 | 63.89 | 55.4 |
| CO-600 | 15 | 64.56 | 32.93 |
| DC-600 | 4 | 67.61 | 28.75 |
| LE-600 | 6 | 68.05 | 28.17 |
| OR-600 | 1 | 44.44 | 75.0 |
| RB-600 | 7 | 61.95 | 36.86 |

Operators handled different products (for example Mac never ran CO-600 and Dee never ran LE-600 or CO-2L), and batch counts are 8 to 11, so these figures are descriptive and must not be used to rank people.

## 7. Deployed model and API

- Model: **Linear Regression (A_min_batch_time)**, fitted on all 38 batches. Needs only: `product`. Optional fields the API still validates: `operator, planned_start_time, production_date`.
- Output: predicted duration, predicted excess over the minimum, predicted efficiency, and an empirical 80% likely range (cross-validated residual 10th to 90th percentile: -32.5 to +28.9 min around the prediction, floored at the minimum batch time).
- The API applies the same feature construction as training (`src/predictor.py` uses the same formulas as `src/data_prep.py`) and rejects unknown products or operators, malformed times and dates, unknown fields and missing required fields with HTTP 422.

## 8. Limitations and why more records are needed before real deployment

- Only 38 batches from 29 Aug - 3 Sep 2024: results are indicative, not conclusive.
- Only 5 batches of the 2 L product and 1 of OR-600: size/product effects rest on very few batches.
- The model mainly learns bottle size (minimum batch time); operator, schedule and history features did not improve cross-validated error.
- About 36% of actual production time is downtime (equipment, inventory, operator events) that is recorded only after the batch and cannot be known in advance.
- Operators handled different products, so operator coefficients are confounded and must not be read as performance.
- Validation estimates are optimistic to a small degree because the model was chosen from several candidates using the same 38 batches.
- The 80% likely range spans 61 minutes (about -32 to +29 around the prediction) for batches whose minimum time is 60 or 98 min, so the model cannot support tight scheduling.

**Before production use, the company would need:** several months of batches across all products and shifts (hundreds, not 38) so product, operator and time effects can be estimated separately; a clean separation between planned and unplanned stops; more batches of the 2 L and rarer products; a true hold-out period for testing; monitoring for drift; and a decision on whether operator information should be used at all.

## 9. Recommendations

1. Treat downtime, not planning data, as the lever: it is 36% of production time, and machine adjustment, machine failure and inventory shortage account for most of it (see the Week 8 analytics outputs).
2. Until more data exists, plan with the simple rule (minimum time + average excess, by bottle size) and report its error range; it is as accurate as any model here and fully explainable.
3. Record planned versus unplanned stops, the reason code and the shift roster in a structured way to make a future model feasible.
