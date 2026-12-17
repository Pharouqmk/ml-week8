# Requirements traceability: Week 8, Track 3 (Machine Learning Engineering)

Status key: **Done** = produced and verified in my build environment. **Run locally** = code is written and tested as far as possible, but needs the packages (MLflow, FastAPI, XGBoost) to produce the final evidence on your machine.

## Tasks
| Brief requirement | Where | Status |
|---|---|---|
| T1 Load and inspect the production tables | `src/data_prep.py::load_tables`, notebook §1 | Done |
| T1 Join the relevant tables | `build_batch_table` (batch + products + downtime aggregates) | Done |
| T1 Calculate actual duration (midnight handled) | `minutes_between`; test `test_minutes_between_normal_and_midnight`; batch 422148 = 130 min | Done |
| T1 Minimum production time and excess time | `excess_min = duration − min_batch_time`; tests | Done |
| T1 Prepare features, handle missing values, encode categoricals | `add_features`; `models.make_pipeline` (OneHotEncoder, scaling); no missing in model inputs (test) | Done |
| T1 Investigate data leakage | Excess = recorded downtime for 38/38 batches; `FEATURE_DECISIONS`; `LEAKAGE_DEMO` run; test `test_features_contain_no_post_batch_information` | Done |
| T2 Regression target = actual batch duration (min) | `TARGET = "duration_min"` | Done |
| T2 No post-batch information as inputs | Feature sets A–D contain pre-production fields only; API rejects `downtime_minutes` etc. | Done |
| T3 Distribution, product, operator relationships | notebook §5, `images/fig_eda_distributions.png` | Done |
| T3 Reason for including/excluding each feature | `FEATURE_DECISIONS` (also report §3, notebook §6) | Done |
| T4 Simple baseline + comparison models | 3 baselines; Linear, Ridge, Tree, RF on 4 feature sets; XGBoost when installed | Done (XGBoost: Run locally) |
| T4 MAE, RMSE, R² | `evaluate.regression_metrics` (tested against scikit-learn) | Done |
| T4 Appropriate validation for 38 rows; limitations; no production claim | Repeated CV, LOO, walk-forward, one-SE rule; report §4 and §8 | Done |
| T5 MLflow: experiments, parameters, metrics, comparison, saved model | `Tracker` in `src/train.py` (code path executed against a recording stub; same API calls as the Week 7 project) | Run locally |
| T6 API: structured input, validation, same preprocessing, prediction, invalid inputs | `app/main.py` + `src/predictor.py` | Predictor logic Done (30 pure-Python tests pass, 10 of them on the predictor); HTTP layer Run locally |
| T7 Test API with valid and invalid inputs | `tests/test_api.py` (11 invalid cases), `scripts/make_api_evidence.py` | Run locally |
| T7 Model assumptions, training-data limits, run instructions, need for more records | `model_card.json`, report §8, README | Done |

## Deliverables
| # | Deliverable | File |
|---|---|---|
| 1 | Python training scripts / notebook | `src/train.py`, `notebooks/Manufacturing_Duration_Prediction.ipynb` |
| 2 | Data preparation and feature engineering workflow | `src/data_prep.py`, `data/processed/*` |
| 3 | Baseline and comparison models | `src/models.py`, `reports/model_comparison.csv` |
| 4 | Model evaluation report | `docs/model_evaluation_report.md` (rebuilt automatically after each training run) |
| 5 | MLflow experiment records or screenshots | `mlflow.db`, `mlartifacts/`, `reports/mlflow_runs_export.csv` after `python src/train.py --reset`; take screenshots of the MLflow UI |
| 6 | FastAPI application | `app/main.py` |
| 7 | API testing evidence | `reports/test_results.txt` (pytest) and `reports/api_test_evidence.md` after you run them; screenshots of `/docs` |
| 8 | README documentation | `README.md` |

## Assignment "important considerations" cross-check
| Consideration | How it is handled |
|---|---|
| Small dataset, not conclusive | Stated in README, report and API disclaimer; no hold-out; repeated CV/LOO/walk-forward |
| Operator comparison with different batch counts and products | Operator–product cross-tab shown; operator treated as confounded; not used to rank people |
| Compare duration with the product's own minimum time | Excess and efficiency use per-product minimum time |
| Batches crossing midnight | Modulo-24h arithmetic; tested |
| Do not call every delay operator error | Operator-error downtime taken from the Downtime factors table (776 min "Yes" vs 612 min "No") |
| Long-format reshape before joining | `downtime_long`; 61 recorded batch–factor rows |
| Blank downtime investigated and documented | Blank = 0; supported because the 3 blank batches are exactly the 3 zero-excess batches |
| Recorded downtime vs excess time differences explained | They match exactly for all 38 batches (so downtime is leakage) |
| No fabricated or inflated data | No augmentation, no synthetic rows |
| State when records are insufficient | Report §8 and `model_card.limitations` |
| Efficiency = standard ÷ actual × 100, not reversed | 2470 ÷ 3858 = 64.02% (tested) |
| Do not add downtime to duration | Downtime is never added; reconciled instead |
