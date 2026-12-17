# Soda-Bottling Batch Duration Prediction (Proof of Concept)

AnalystLab Africa · Experience Lab Internship · Week 8 · Track 3: Machine Learning Engineering

## What this is
A regression prototype that estimates the **actual duration (minutes) of a production batch before it starts**, from planning information only. It covers the full ML lifecycle: data preparation, leakage control, feature engineering, baselines, model comparison, MLflow tracking, FastAPI deployment, tests and documentation.

**Honest headline:** with only 38 batches, no ML model beats the simple rule "minimum batch time + average excess" (cross-validated MAE about 19 min for both). The selected model is a linear regression on minimum batch time, effectively a bottle-size effect. It is an educational proof of concept, **not production-ready**. See `docs/model_evaluation_report.md`.

## Data (`data/raw/`)
`Manufacturing_Line_Productivity.xlsx` (4 tables: Line productivity, Products, Downtime factors, Line downtime) and `data_dictionary_mlp.csv`. 38 batches, 4 operators, 6 products, 12 downtime factors, 29 Aug to 3 Sep 2024.

Calculations follow the brief: duration = End − Start with midnight wrap-around; excess = duration − minimum batch time; efficiency = total standard ÷ total actual × 100 (overall **64.02%**). Recorded downtime equals excess time for all 38 batches, so downtime is **never** used as a feature (target leakage; demonstrated in the notebook and as an invalid MLflow run).

## Project structure
```
ml-week8/
├── src/        data_prep.py (load, clean, reshape, features, quality checks) · models.py · evaluate.py · train.py · predictor.py
├── app/main.py FastAPI service
├── scripts/    make_report.py · build_notebook.py · make_api_evidence.py
├── tests/      test_data_prep.py · test_evaluation.py · test_predictor.py · test_api.py
├── notebooks/  Manufacturing_Duration_Prediction.ipynb (executed)
├── data/       raw/ (inputs) · processed/ (batch_level, downtime_long, model_table, data_quality_checks)
├── docs/       model_evaluation_report.md · requirements_traceability.md · api_examples.json · assignment PDF
├── reports/    experiment_results.json · model_comparison.csv · (after your run) mlflow_runs_export.csv, api_test_evidence.md, test_results.txt
├── models/     duration_model.joblib · model_card.json
└── images/     figures
```

## Setup and run (from the project root)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/train.py --reset            # ~2 min: all candidates, MLflow tracking, saves model + card + report + figures
pytest -v | tee reports/test_results.txt
python scripts/make_api_evidence.py    # saves request/response evidence to reports/api_test_evidence.md

mlflow ui --backend-store-uri sqlite:///mlflow.db       # http://127.0.0.1:5000  (experiment: batch-duration-regression)
uvicorn app.main:app --reload                           # http://127.0.0.1:8000/docs
python scripts/build_notebook.py       # optional: rebuild the executed notebook (or open it in Jupyter and Run All)
```
`--reset` clears `mlflow.db` and `mlartifacts/` so a rerun does not duplicate runs. `--no-mlflow` runs everything without tracking.

Example call:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"product": "CO-2L", "operator": "Mac", "planned_start_time": "22:55", "production_date": "2024-09-02"}'
```
Invalid input (unknown product, bad time or date, unknown field such as `downtime_minutes`, missing product) returns HTTP 422 with `{"error": ..., "details": [{"field", "problem"}]}` and no prediction.

## Method
1. **Prepare:** read the four tables, parse the banner-row Line downtime sheet, handle the Excel time artefact and the midnight batch, reshape downtime to one row per batch and factor, join, compute duration/excess/efficiency, run 15 data-quality checks (`data/processed/data_quality_checks.csv`). Blank downtime = 0 minutes (validated: blank rows are exactly the zero-excess batches).
2. **Features (pre-production only):** A minimum batch time (= bottle size) · B + operator · C + planned start hour, weekend · D + changeover, run position, operator hand-over, previous-batch excess (not deployable via the API). Every include/exclude decision is in the report.
3. **Validate:** 20x repeated 5-fold CV (primary), leave-one-out, walk-forward. No hyper-parameter search (it would overfit 38 rows). Selection by the one-standard-error rule (simplest model within 1 SE of the best).
4. **Compare:** 3 baselines (mean, minimum time, minimum time + average excess) and Linear, Ridge, Decision Tree, Random Forest (and XGBoost when installed) on each feature set; paired bootstrap and Wilcoxon tests against the baselines.
5. **Track:** each candidate is an MLflow run with parameters and CV/LOO/walk-forward MAE, RMSE, R²; the final run logs the model, signature, model card and figures. A `LEAKAGE_DEMO` run (tag `valid=false`) shows what happens if downtime is used.
6. **Deploy:** FastAPI wraps `src/predictor.py`, which uses the same feature formulas as training. Output includes the predicted duration, an empirical 80% likely range, predicted excess and efficiency, and warnings.

## Limitations
38 batches, one 6-day period; 5 batches of the 2 L product and 1 of OR-600; operators confounded with products (never use this to judge people); about 36% of time is downtime that cannot be known beforehand; validation is optimistic by a small amount because the model was chosen from several candidates on the same data. Before real use: months of data, planned vs unplanned stop codes, a true hold-out, drift monitoring.

## Tools and attribution
Python, pandas, NumPy, SciPy, scikit-learn, XGBoost, MLflow, FastAPI, Pydantic, pytest, Matplotlib, seaborn. Data supplied by AnalystLab Africa. AI assistance (Claude) was used for code review and documentation.
