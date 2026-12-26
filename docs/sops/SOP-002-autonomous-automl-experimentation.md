# SOP-002: Running Autonomous AutoML Experimentation Pipelines

**SOP ID:** SOP-002  
**Owner:** Applied ML Engineering  
**Applies To:** Autonomous AutoML Agent runs initiated via API, CLI, SDK, or AutoML Studio UI.

---

## 1. Objective
Ensure every autonomous ML modeling run follows disciplined data validation, signal-sufficiency checking, leakage prevention, reproducible experiment tracking, and holdout test verification.

## 2. Step-by-Step Procedure
1. **Dataset Upload & Versioning:** Upload the dataset (CSV, Parquet, JSON, or Excel) via `POST /api/v1/automl/datasets/upload` or select a registered dataset URI. Verify SHA-256 fingerprint generation.
2. **Configure Run Parameters:** Submit `POST /api/v1/automl/runs` specifying:
   - `dataset_path` (required)
   - `target_column` (optional — auto-detected if omitted)
   - `problem_type` (optional — auto-inferred: `binary_classification`, `multiclass_classification`, `regression`, `clustering`, `anomaly_detection`, `time_series_forecasting`)
   - `time_budget_seconds` (e.g., 30–300s) and `max_iterations` (default 3)
   - `auto_deploy` (default `false` in production; requires human approval gate)
3. **Review Sufficiency & Profiling Stage:** Inspect `profile_json` and `sufficiency_json`.
   - If `sufficient == false` (e.g., pure noise or < 30 valid rows), **do not override blindly**—review the diagnostic recommendations and remediate the upstream dataset.
   - Verify any flagged leakage columns were automatically excluded before training.
4. **Inspect Iterative Leaderboard & Agent Trace:** Review `agent_trace_json` and `leaderboard_json` to confirm:
   - Baseline CV candidates (Sklearn, XGBoost, LightGBM, CatBoost) ran on training folds only.
   - Feature engineering / FLAML AutoML / Optuna pruned HPO improved CV performance over baseline.
   - The winning model was evaluated once on the untouched holdout test split.
5. **Verify Reproducibility Artifacts:** Confirm the run links to a valid `mlflow_run_id`, saved model artifact URI, SHAP/feature-importance report, and generated `dvc.yaml` + `params.yaml` snapshot.

## 3. Escalation
If holdout score drops > 10% below cross-validation score (overfitting alert), reject deployment and trigger additional regularization or data review.
