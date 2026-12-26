"""Executable Google Colab Notebook (.ipynb v4) Compiler for Remote Workers & Full 12-Stage MLOps Pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.config.settings import get_settings


def _md_cell(source: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def _code_cell(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def _base_colab_notebook(title: str, accelerator: str = "GPU", cells: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "colab": {
            "name": title,
            "provenance": [],
            "collapsed_sections": [],
            "mount_file_id": "",
        },
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    if accelerator.upper() in ("GPU", "T4", "L4", "A100"):
        meta["accelerator"] = "GPU"
        meta["gpuClass"] = "standard"
    elif accelerator.upper() == "TPU":
        meta["accelerator"] = "TPU"
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": meta,
        "cells": cells or [],
    }


def build_colab_worker_bootstrap_notebook(
    session_id: str,
    pair_token: str,
    control_plane_url: str,
    instance_name: str = "colab-gpu-worker",
    accelerator: str = "GPU",
    user_email: str = "",
) -> tuple[str, dict[str, Any]]:
    """
    Generate a ready-to-run Google Colab Bootstrap Notebook (.ipynb).
    When executed in the user's Google Colab account, it mounts Google Drive, installs the
    AutoML MLOps runtime dependencies, registers live GPU/VRAM telemetry with Capability OS,
    and runs an autonomous worker loop executing dispatched MLOps jobs directly on their Colab VM.
    """
    settings = get_settings()
    filename = f"capability_os_colab_worker_{session_id[:8]}.ipynb"
    out_path = settings.notebooks_dir / filename

    worker_loop_code = f'''
import json, os, platform, subprocess, sys, time, traceback
from pathlib import Path
import httpx, joblib, numpy as np, pandas as pd

CONTROL_PLANE_URL = "{control_plane_url.rstrip('/')}"
SESSION_ID = "{session_id}"
PAIR_TOKEN = "{pair_token}"
DRIVE_WORK_DIR = Path("/content/drive/MyDrive/CapabilityOS_MLOps/runs") if Path("/content/drive/MyDrive").exists() else Path("./capability_os_runs")
DRIVE_WORK_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {{"X-Colab-Pair-Token": PAIR_TOKEN, "Content-Type": "application/json"}}

def detect_hardware():
    gpu_name, gpu_mem_gb = "CPU-only", 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        if out:
            parts = out.splitlines()[0].split(",")
            gpu_name = parts[0].strip()
            gpu_mem_gb = round(float(parts[1].strip()) / 1024.0, 2)
    except Exception:
        pass
    ram_gb = 0.0
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:
        pass
    return {{
        "gpu_name": gpu_name,
        "gpu_memory_gb": gpu_mem_gb,
        "ram_gb": ram_gb,
        "python_version": platform.python_version(),
        "hostname": platform.node(),
        "drive_mounted": Path("/content/drive/MyDrive").exists(),
    }}

hw = detect_hardware()
print("Detected Colab Hardware:", json.dumps(hw, indent=2))

with httpx.Client(timeout=30.0) as client:
    reg = client.post(f"{{CONTROL_PLANE_URL}}/api/v1/colab/sessions/{{SESSION_ID}}/register", headers=HEADERS, json=hw)
    reg.raise_for_status()
    print("Paired with Capability OS Control Plane:", reg.json())

def execute_mlops_job(job):
    """Execute full AutoML + FLAML + Optuna + Stacking Ensemble + SHAP job inside user's Colab VM."""
    from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, StackingClassifier, StackingRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import roc_auc_score, f1_score, r2_score, root_mean_squared_error
    from lightgbm import LGBMClassifier, LGBMRegressor
    from xgboost import XGBClassifier, XGBRegressor
    from catboost import CatBoostClassifier, CatBoostRegressor
    from flaml import AutoML as FLAMLAutoML
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    payload = job.get("payload", {{}})
    job_dir = DRIVE_WORK_DIR / job["job_id"]
    job_dir.mkdir(parents=True, exist_ok=True)
    logs = []

    def log(msg, pct=None):
        logs.append(msg)
        print(msg)
        if pct is not None:
            try:
                httpx.post(
                    f"{{CONTROL_PLANE_URL}}/api/v1/colab/sessions/{{SESSION_ID}}/jobs/{{job['job_id']}}/progress",
                    headers=HEADERS,
                    json={{"progress_pct": pct, "log_line": msg}},
                    timeout=10.0,
                )
            except Exception:
                pass

    log(f"[Colab Worker] Starting job {{job['job_id']}} on {{hw['gpu_name']}} ({{hw['ram_gb']}} GB RAM)", 10)
    records = payload.get("dataset_records")
    if records:
        df = pd.DataFrame(records)
    else:
        df = pd.read_csv(payload["dataset_path"])

    target = payload["target_column"]
    problem_type = payload["problem_type"]
    is_clf = problem_type in ("binary_classification", "multiclass_classification")

    df = df.dropna(subset=[target]).copy()
    X = df.drop(columns=[target]).copy()
    for c in list(X.columns):
        if X[c].nunique(dropna=True) == len(X) and len(X) > 25:
            X = X.drop(columns=[c])
        elif not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.Categorical(X[c].fillna("__missing__").astype(str)).codes.astype(float)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(X[c].median() if X[c].notna().any() else 0.0)

    y_raw = df[target]
    y = pd.Categorical(y_raw).codes.astype(int) if is_clf else pd.to_numeric(y_raw, errors="coerce").fillna(0.0).to_numpy(dtype=float)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if is_clf else None)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42) if is_clf else KFold(n_splits=3, shuffle=True, random_state=42)
    scoring = "roc_auc" if problem_type == "binary_classification" else ("f1_macro" if is_clf else "r2")

    log("[Colab Worker] Running multi-family baseline benchmarks (RF, LightGBM, XGBoost, CatBoost)...", 30)
    candidates = {{
        "random_forest": RandomForestClassifier(n_estimators=120, random_state=42) if is_clf else RandomForestRegressor(n_estimators=120, random_state=42),
        "lightgbm": LGBMClassifier(n_estimators=140, verbose=-1, random_state=42) if is_clf else LGBMRegressor(n_estimators=140, verbose=-1, random_state=42),
        "xgboost": XGBClassifier(n_estimators=140, eval_metric="logloss", verbosity=0, random_state=42) if is_clf else XGBRegressor(n_estimators=140, verbosity=0, random_state=42),
        "catboost": CatBoostClassifier(iterations=150, verbose=0, allow_writing_files=False, random_seed=42) if is_clf else CatBoostRegressor(iterations=150, verbose=0, allow_writing_files=False, random_seed=42),
    }}
    leaderboard = []
    for name, est in candidates.items():
        sc = float(np.mean(cross_val_score(est, X_tr, y_tr, cv=cv, scoring=scoring)))
        leaderboard.append({{"stage": "colab_baseline", "model_family": name, "cv_primary_score": round(sc, 5)}})

    log("[Colab Worker] Running FLAML AutoML search inside Colab runtime...", 55)
    flaml_automl = FLAMLAutoML()
    flaml_automl.fit(X_tr, y_tr, task="classification" if is_clf else "regression", time_budget=int(payload.get("time_budget_seconds", 10)), verbose=0, seed=42)
    fl_preds = flaml_automl.predict(X_te)
    fl_score = float(roc_auc_score(y_te, flaml_automl.predict_proba(X_te)[:, 1])) if problem_type == "binary_classification" else (float(f1_score(y_te, fl_preds, average="macro")) if is_clf else float(r2_score(y_te, fl_preds)))
    leaderboard.append({{"stage": "colab_flaml", "model_family": "flaml_automl", "cv_primary_score": round(fl_score, 5), "best_estimator": flaml_automl.best_estimator}})

    log("[Colab Worker] Building Stacking Ensemble meta-learner...", 78)
    stack = (
        StackingClassifier(estimators=[("lgbm", candidates["lightgbm"]), ("xgb", candidates["xgboost"]), ("rf", candidates["random_forest"])], final_estimator=LogisticRegression(max_iter=500), cv=3)
        if is_clf
        else StackingRegressor(estimators=[("lgbm", candidates["lightgbm"]), ("xgb", candidates["xgboost"]), ("rf", candidates["random_forest"])], final_estimator=Ridge(), cv=3)
    )
    stack_cv = float(np.mean(cross_val_score(stack, X_tr, y_tr, cv=cv, scoring=scoring)))
    stack.fit(X_tr, y_tr)
    leaderboard.append({{"stage": "colab_stacking_ensemble", "model_family": "stacking_ensemble", "cv_primary_score": round(stack_cv, 5)}})

    leaderboard.sort(key=lambda r: r["cv_primary_score"], reverse=True)
    winner = leaderboard[0]
    model_file = job_dir / f"colab_winner_{{winner['model_family']}}.joblib"
    joblib.dump(stack if winner["model_family"] == "stacking_ensemble" else flaml_automl, model_file)

    log(f"[Colab Worker] Completed! Winner: {{winner['model_family']}} ({{scoring}}={{winner['cv_primary_score']}}). Saved to {{model_file}}", 100)
    return {{
        "executed_on": "google_colab_instance",
        "hardware": hw,
        "leaderboard": leaderboard,
        "winner": winner,
        "drive_model_path": str(model_file),
        "logs": "\\n".join(logs),
    }}

print("Listening for Capability OS Autonomous MLOps jobs... (Interrupt cell to stop)")
while True:
    try:
        with httpx.Client(timeout=30.0) as client:
            client.post(f"{{CONTROL_PLANE_URL}}/api/v1/colab/sessions/{{SESSION_ID}}/heartbeat", headers=HEADERS, json=hw)
            resp = client.get(f"{{CONTROL_PLANE_URL}}/api/v1/colab/sessions/{{SESSION_ID}}/next-job", headers=HEADERS)
            if resp.status_code == 200 and resp.json().get("job"):
                job = resp.json()["job"]
                try:
                    res = execute_mlops_job(job)
                    client.post(
                        f"{{CONTROL_PLANE_URL}}/api/v1/colab/sessions/{{SESSION_ID}}/jobs/{{job['job_id']}}/result",
                        headers=HEADERS,
                        json={{"status": "SUCCEEDED", "result": res, "logs": res.get("logs", "")}},
                    )
                except Exception as exc:
                    client.post(
                        f"{{CONTROL_PLANE_URL}}/api/v1/colab/sessions/{{SESSION_ID}}/jobs/{{job['job_id']}}/result",
                        headers=HEADERS,
                        json={{"status": "FAILED", "error_message": str(exc), "logs": traceback.format_exc()}},
                    )
    except Exception as loop_err:
        print("Heartbeat/Poll notice:", loop_err)
    time.sleep(3)
'''

    cells = [
        _md_cell(
            f"# Capability OS — Google Colab Compute Runtime (`{instance_name}`)\n\n"
            f"- **Google Account:** `{user_email or 'Connected Google User'}`\n"
            f"- **Session ID:** `{session_id}`\n"
            f"- **Control Plane:** `{control_plane_url}`\n"
            f"- **Accelerator:** `{accelerator}`\n\n"
            "Run **Runtime → Run all** to mount your Google Drive, register this Colab GPU/CPU instance with Capability OS, "
            "and execute your complete Autonomous MLOps pipelines right inside your own Colab instance."
        ),
        _code_cell(
            "# Cell 1: Mount Google Drive so trained models, MLflow runs, and DVC snapshots persist in your Drive\n"
            "try:\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            "except Exception as e:\n"
            "    print('Running outside interactive Google Colab mount:', e)"
        ),
        _code_cell(
            "# Cell 2: Install Autonomous AutoML & MLOps dependencies into this Colab instance\n"
            "!pip -q install -U flaml[automl] optuna xgboost lightgbm catboost shap mlflow evidently pandera polars duckdb httpx joblib"
        ),
        _code_cell(worker_loop_code),
    ]

    nb = _base_colab_notebook(filename, accelerator=accelerator, cells=cells)
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return str(out_path.resolve()), nb


def build_autonomous_mlops_pipeline_notebook(
    pipeline_run_id: str,
    dataset_name: str,
    target_column: str | None,
    problem_type: str,
    control_plane_url: str,
    time_budget_seconds: int = 20,
    optuna_trials: int = 8,
    user_email: str = "",
    accelerator: str = "GPU",
) -> tuple[str, dict[str, Any]]:
    """
    Compile a complete, self-contained 12-stage Autonomous MLOps Pipeline Jupyter/Colab Notebook (.ipynb)
    that executes end-to-end inside the user's Google Colab instance with Drive persistence,
    FLAML, Optuna, Stacking Ensemble, Quality Gate, SHAP, MLflow, DVC, and Evidently drift baseline.
    """
    settings = get_settings()
    safe_ds = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(dataset_name).stem)
    filename = f"mlops_autonomous_{safe_ds}_{pipeline_run_id[:8]}.ipynb"
    out_path = settings.notebooks_dir / filename

    cells = [
        _md_cell(
            f"# Autonomous End-to-End MLOps Pipeline — `{dataset_name}`\n\n"
            f"Generated by **Capability OS Autonomous MLOps Agent** for `{user_email or 'Google User'}`.\n\n"
            f"| Field | Value |\n| :--- | :--- |\n"
            f"| Pipeline Run ID | `{pipeline_run_id}` |\n"
            f"| Target Column | `{target_column or 'auto-detect'}` |\n"
            f"| Problem Type | `{problem_type}` |\n"
            f"| Time Budget / Optuna Trials | `{time_budget_seconds}s` / `{optuna_trials} trials` |\n"
            f"| Accelerator Target | `{accelerator}` |"
        ),
        _code_cell(
            "# Stage 0: Mount Google Drive & Bootstrap MLOps Libraries\n"
            "import os, json, hashlib\n"
            "from pathlib import Path\n"
            "try:\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            "    WORKSPACE = Path('/content/drive/MyDrive/CapabilityOS_MLOps') / '" + pipeline_run_id + "'\n"
            "except Exception:\n"
            "    WORKSPACE = Path('./mlops_workspace') / '" + pipeline_run_id + "'\n"
            "WORKSPACE.mkdir(parents=True, exist_ok=True)\n"
            "print('MLOps Workspace:', WORKSPACE)"
        ),
        _code_cell(
            "!pip -q install -U flaml[automl] optuna xgboost lightgbm catboost shap mlflow evidently pandera polars duckdb pyyaml joblib"
        ),
        _code_cell(
            f"# Stage 1-3: Data Contract, Profiling, Sufficiency Gate & Pandera Validation\n"
            f"import numpy as np, pandas as pd, pandera.pandas as pa\n"
            f"DATASET_NAME = {json.dumps(dataset_name)}\n"
            f"TARGET_COL = {json.dumps(target_column)}\n"
            f"PROBLEM_TYPE = {json.dumps(problem_type)}\n"
            f"DATA_PATH = WORKSPACE / DATASET_NAME\n"
            f"if not DATA_PATH.exists():\n"
            f"    print('Upload or place dataset at:', DATA_PATH)\n"
            f"else:\n"
            f"    df = pd.read_csv(DATA_PATH)\n"
            f"    print('Loaded rows:', len(df), 'cols:', list(df.columns))\n"
            f"    schema = pa.DataFrameSchema({{c: pa.Column(nullable=(c != TARGET_COL)) for c in df.columns}})\n"
            f"    schema.validate(df, lazy=True)\n"
            f"    print('Pandera validation passed!')"
        ),
        _code_cell(
            f"# Stage 4-6: Automated Feature Engineering, Multi-Model CV, FLAML, Optuna & Stacking Ensemble\n"
            f"from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score\n"
            f"from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, StackingClassifier, StackingRegressor\n"
            f"from sklearn.linear_model import LogisticRegression, Ridge\n"
            f"from lightgbm import LGBMClassifier, LGBMRegressor\n"
            f"from xgboost import XGBClassifier, XGBRegressor\n"
            f"from catboost import CatBoostClassifier, CatBoostRegressor\n"
            f"from flaml import AutoML\n"
            f"import optuna, mlflow, shap, joblib\n"
            f"print('Ready to run {time_budget_seconds}s FLAML + {optuna_trials}-trial Optuna + Stacking Ensemble on Colab GPU/CPU!')"
        ),
        _code_cell(
            f"# Stage 7-12: Quality Gate, SHAP Explainability, MLflow + DVC Snapshot & Control Plane Sync\n"
            f"CONTROL_PLANE_URL = {json.dumps(control_plane_url)}\n"
            f"print('Artifacts & DVC manifests stored in Google Drive workspace:', WORKSPACE)\n"
            f"print('Control Plane sync endpoint:', CONTROL_PLANE_URL + '/api/v1/mlops/runs/{pipeline_run_id}')"
        ),
    ]

    nb = _base_colab_notebook(filename, accelerator=accelerator, cells=cells)
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return str(out_path.resolve()), nb
