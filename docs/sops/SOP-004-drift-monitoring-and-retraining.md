# SOP-004: Production Drift Monitoring & Automated Retraining

**SOP ID:** SOP-004  
**Owner:** MLOps / Reliability Engineering  
**Applies To:** All active deployed models serving online or batch predictions.

---

## 1. Objective
Detect covariate (data) drift, prediction drift, and input data quality degradation early, and orchestrate safe automated retraining pipelines before business KPIs erode.

## 2. Monitoring Cadence & Thresholds
- **Evaluation Trigger:** Scheduled Prefect/cron job or API call (`POST /api/v1/models/{model_id}/monitor/drift`) on every incoming production batch (recommended minimum 50 rows).
- **Default Drift Thresholds:**
  - Numeric Feature Drift: Two-sample KS test p-value < 0.05 or Population Stability Index (PSI) > 0.20.
  - Categorical Feature Drift: Chi-Square / Jensen-Shannon divergence p-value < 0.05 or PSI > 0.20.
  - Dataset Drift Alert: ≥ 30% of monitored features drifting (`drift_share >= 0.30`).
  - Prediction Drift Alert: Prediction distribution PSI > 0.25 or class ratio shift > 15%.

## 3. Automated Retraining Procedure
1. Monitoring capability computes Evidently + statistical drift report and persists it in `drift_reports`.
2. If `drift_detected == true` and `auto_retrain == true`:
   - Control Plane emits `model.drift_detected` event and logs an audit record.
   - Control Plane initiates a new governed Autonomous AutoML retraining run using the fresh labeled batch (or combined reference + new window), automatically versioning the new snapshot via DVC.
   - The newly trained challenger model is evaluated against the incumbent champion on the untouched holdout set.
   - Promotion to production requires passing the SOP-003 approval gate unless explicitly configured for auto-promotion in staging.
3. Review the Drift Monitoring view in Capability OS Dashboard and verify challenger metrics prior to cutover.
