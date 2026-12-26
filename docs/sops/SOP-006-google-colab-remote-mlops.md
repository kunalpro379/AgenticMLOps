# SOP-006: Connecting User Google Colab Instances & Running Autonomous MLOps Pipelines

**SOP ID:** SOP-006  
**Owner:** MLOps & Platform Engineering  
**Applies To:** All users executing Autonomous MLOps pipelines on their personal or enterprise Google Colab GPU/CPU instances.

---

## 1. Prerequisites
- Active Capability OS tenant credentials (role `engineer`, `approver`, or `admin`).
- Google Account with access to Google Colab & Google Drive.
- (Production OAuth Mode) Set `CAPABILITY_OS_GOOGLE_CLIENT_ID`, `CAPABILITY_OS_GOOGLE_CLIENT_SECRET`, and `CAPABILITY_OS_PUBLIC_CONTROL_PLANE_URL` in environment settings.

## 2. Step-by-Step Procedure
1. **Sign In with Google:**
   - Open the **Colab Compute** tab in the Dashboard (or call `GET /api/v1/auth/google/login` / `POST /api/v1/auth/google/connect-local`).
   - Authorize `openid`, `email`, `profile`, and `https://www.googleapis.com/auth/drive.file` scopes.
2. **Create a Paired Colab Session:**
   - Click **Generate Colab Pair Token & Bootstrap Notebook** (`POST /api/v1/colab/sessions`).
   - Either click **Open Google Colab** (if Drive OAuth sync is active) OR download `capability_os_colab_worker_<id>.ipynb` and upload it into Google Colab (`File -> Upload notebook`).
3. **Start the Colab Runtime:**
   - In Google Colab, select **Runtime → Change runtime type → T4 / L4 / A100 GPU**, then click **Runtime → Run all**.
   - Verify the instance transitions to `connected` in the **Connected Google Colab Fleet** table with live GPU model, VRAM, RAM, and heartbeat timestamps.
4. **Launch the 12-Stage Autonomous MLOps Pipeline:**
   - Open the **Autonomous MLOps** tab, select the dataset, set **Execution Compute Target** to `User's Paired Google Colab Instance (Remote GPU)`, choose `Canary Rollout`, and click **Run Full Autonomous MLOps Pipeline**.
   - Monitor live Colab job progress, 12-stage pipeline checks, Model Quality Gate scorecard, and Champion-vs-Challenger lift.
5. **Canary Validation, Promotion, or Rollback:**
   - Verify Canary inference via `POST /api/v1/mlops/models/{id}/predict-canary`.
   - Click **Promote 100%** (`POST /api/v1/mlops/models/{id}/promote`) as `approver`/`admin` to cut over full production traffic, or click **Rollback** (`POST /api/v1/mlops/models/{id}/rollback`) to immediately restore the previous Champion.
6. **Self-Healing Retraining on Drift:**
   - When Evidently detects covariate or prediction drift (`POST /api/v1/mlops/models/{id}/self-heal`), verify a new `triggered_by=drift_self_heal` pipeline automatically dispatches onto the connected Colab instance and enters Canary evaluation.
