# Google Colab Remote Compute & 12-Stage Autonomous MLOps Architecture

**Document ID:** HLD-COLAB-MLOPS-002  
**Version:** 1.0

---

## 1. End-to-End Architecture

Capability OS treats a user's own **Google Colab GPU/CPU instance** as a first-class, isolated Execution Runtime (`RuntimeType.COLAB`) bound to their Google account via OAuth 2.0 + PKCE (`drive.file` scope).

```mermaid
flowchart LR
    User["User (Logged in with Google OAuth2 + PKCE)"] --> UI["Capability OS Dashboard"]
    UI --> CP["Control Plane (/api/v1/auth/google, /colab, /mlops)"]
    CP --> Drive["User Google Drive (CapabilityOS_MLOps/*.ipynb & artifacts)"]
    Drive --> Colab["User's Google Colab Instance (T4 / L4 / A100 / CPU)"]
    Colab -- "Outbound HTTPS Polling (X-Colab-Pair-Token)" --> CP
    Colab -- "Heartbeats + GPU Telemetry + Live Logs + Models" --> CP
    CP --> Gate["Model Quality Gate + Champion vs. Challenger"]
    Gate --> Router["Canary / Shadow / Champion Serving Router + Instant Rollback"]
    Router --> Drift["Evidently AI Drift Monitor"]
    Drift -- "Drift > 30% -> Auto Self-Heal Retrain on Colab" --> CP
```

---

## 2. Why Outbound Colab Worker Pairing Works Safely Everywhere
- Google Colab VMs operate behind NAT without exposing inbound public ports.
- Capability OS generates a unique SHA-256-hashed **Colab Pair Token** (`X-Colab-Pair-Token`) embedded into a generated `nbformat 4` `.ipynb` bootstrap notebook.
- When the user signs in with Google, syncs or uploads the `.ipynb` into their own Google Colab runtime, and clicks **Runtime → Run all**:
  1. Cell 1 mounts the user's Google Drive (`/content/drive/MyDrive/CapabilityOS_MLOps/`) so every trained model, MLflow artifact, and DVC snapshot persists inside their own Google storage.
  2. Cell 2 installs the AutoML/MLOps stack (`flaml`, `optuna`, `xgboost`, `lightgbm`, `catboost`, `shap`, `mlflow`, `evidently`, `pandera`, `polars`, `duckdb`).
  3. Cell 3 detects GPU/VRAM/RAM (`nvidia-smi` + `psutil`), registers with `POST /api/v1/colab/sessions/{id}/register`, sends periodic heartbeats, polls `GET /api/v1/colab/sessions/{id}/next-job`, executes the full training + FLAML + Optuna + Stacking Ensemble job directly on the user's Colab GPU, streams progress logs, and posts normalized results back to the Control Plane!

---

## 3. The 12-Stage Fully Autonomous MLOps Lifecycle

1. **Data Contract & Versioning:** Polars/DuckDB ingestion + SHA-256 fingerprint.
2. **Data Profiling & Sufficiency Gate:** Auto problem/target detection, leakage scan, and signal-vs-dummy gate.
3. **Pandera Data Quality Validation:** Dynamic schema, null, infinity, and outlier checks.
4. **Executable Colab `.ipynb` Compilation & Google Drive Sync:** Generates a reproducible self-contained GPU pipeline notebook (`GET /api/v1/mlops/runs/{id}/notebook.ipynb`) and syncs it to Drive when OAuth token is present.
5. **Feature Store Registration:** Persists versioned `FeatureSet` metadata (`raw_columns`, `engineered_features`, `dataset_sha256`).
6. **Colab Remote Compute / Local Training, FLAML, Optuna & Stacking Meta-Ensemble:** Runs multi-family baselines + automated feature engineering + FLAML AutoML + Optuna pruned HPO + `StackingEnsembleAdapter` (LightGBM + XGBoost + CatBoost + RandomForest).
7. **Untouched Holdout Evaluation, Latency SLA & SHAP Explainability:** Evaluates champion candidate once on untouched test split, benchmarks `ms/row` inference latency, computes SHAP attributions, logs MLflow run & DVC `dvc.yaml`.
8. **Model Quality Gate:** Enforces 4 hard gates (minimum holdout score, overfitting gap guard, inference latency SLA ≤ 50ms/row, and SHAP+MLflow+DVC provenance).
9. **Champion vs. Challenger Comparison:** Compares newly trained challenger against active Production Champion (`PROMOTE_FIRST_CHAMPION`, `PROMOTE_CANARY`, `SHADOW_EVAL`, or `KEEP_CHAMPION`).
10. **Governed Canary / Shadow Rollout:** Enforces RBAC/ABAC & Human Approval Gates, then routes weighted traffic (e.g., 80% Champion / 20% Canary) via `/api/v1/mlops/models/{id}/predict-canary`, with 1-click **Promote 100%** and **Instant Rollback**.
11. **Continuous Evidently Drift Monitoring:** Evaluates covariate & prediction drift against the saved labeled reference snapshot.
12. **Self-Healing Autonomous Retraining:** When drift breaches threshold, `/api/v1/mlops/models/{id}/self-heal` automatically dispatches a new 12-stage Challenger pipeline onto the user's connected Colab instance!
