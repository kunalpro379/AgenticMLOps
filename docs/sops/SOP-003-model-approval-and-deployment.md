# SOP-003: Model Governance, Human Approval & Production Deployment

**SOP ID:** SOP-003  
**Owner:** ML Governance & Security Approval Board  
**Applies To:** All promotions of trained ML models to live REST serving or batch scoring pipelines.

---

## 1. Objective
Enforce human-in-the-loop accountability before any autonomously trained model serves production predictions.

## 2. Approval Checklist
Before approving a deployment request in `GET /api/v1/approvals`:
1. **Sufficiency & Validation:** Confirm Pandera data validation passed with zero critical schema violations and no unmitigated target leakage.
2. **Holdout Verification:** Confirm untouched test set metrics meet business acceptance thresholds (e.g., ROC-AUC / F1 / R² / RMSE).
3. **Explainability Review:** Inspect top SHAP / feature importances to verify model decisions align with domain logic and do not rely on proxy/prohibited features.
4. **Lineage Check:** Verify MLflow run ID, DVC dataset SHA-256, and package manifest integrity are present.

## 3. Deployment & Smoke Test Procedure
1. Request deployment via `POST /api/v1/automl/runs/{run_id}/deploy`. When approval gating is enabled, a `PENDING` approval record is created and deployment pauses.
2. An actor with role `approver` or `admin` submits `POST /api/v1/approvals/{approval_id}/decision` with `{"decision": "approved", "reason": "..."}`.
3. Capability OS activates the serving endpoint at `/api/v1/models/{model_id}/predict` and `/api/v1/models/{model_id}/predict/batch` and snapshots reference training statistics for drift monitoring.
4. Execute a smoke prediction request with valid sample payload and verify HTTP `200`, prediction schema, probabilities (for classification), and latency < 100ms.
5. **Rollback:** If anomalies appear post-deployment, switch model status to `retired` and promote the previous verified MLflow version.
