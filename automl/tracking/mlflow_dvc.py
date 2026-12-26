"""MLflow Experiment Tracking & Model Registry + DVC Reproducibility Manifest Generator."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import yaml

from core.config.settings import get_settings


class MLflowTracker:
    """Logs AutoML experiments, parameters, metrics, artifacts, and registers winning models in MLflow."""

    def __init__(self, tracking_uri: str | None = None) -> None:
        settings = get_settings()
        self.tracking_uri = tracking_uri or settings.mlflow_tracking_uri
        mlflow.set_tracking_uri(self.tracking_uri)

    def log_experiment_run(
        self,
        experiment_name: str,
        run_name: str,
        params: dict[str, Any],
        metrics: dict[str, Any],
        tags: dict[str, str] | None = None,
        artifact_paths: list[str | Path] | None = None,
    ) -> dict[str, str]:
        mlflow.set_tracking_uri(self.tracking_uri)
        exp = mlflow.get_experiment_by_name(experiment_name)
        if exp is None:
            exp_id = mlflow.create_experiment(experiment_name)
        else:
            exp_id = exp.experiment_id

        with mlflow.start_run(experiment_id=exp_id, run_name=run_name) as run:
            safe_params: dict[str, str] = {}
            for k, v in params.items():
                if v is not None:
                    safe_params[str(k)[:240]] = str(v)[:450]
            if safe_params:
                mlflow.log_params(safe_params)

            numeric_metrics: dict[str, float] = {}
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    numeric_metrics[str(k)[:240]] = float(v)
            if numeric_metrics:
                mlflow.log_metrics(numeric_metrics)

            if tags:
                mlflow.set_tags({str(k): str(v) for k, v in tags.items()})

            for art in artifact_paths or []:
                p = Path(art)
                if p.exists() and p.is_file():
                    mlflow.log_artifact(str(p))

            return {
                "experiment_id": str(exp_id),
                "run_id": str(run.info.run_id),
                "tracking_uri": self.tracking_uri,
            }

    def list_runs(self, experiment_name: str, max_results: int = 25) -> list[dict[str, Any]]:
        mlflow.set_tracking_uri(self.tracking_uri)
        exp = mlflow.get_experiment_by_name(experiment_name)
        if exp is None:
            return []
        df = mlflow.search_runs(experiment_ids=[exp.experiment_id], max_results=max_results)
        if df.empty:
            return []
        records: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            records.append(
                {
                    "run_id": row.get("run_id"),
                    "status": row.get("status"),
                    "metrics": {
                        k.replace("metrics.", ""): float(v)
                        for k, v in row.items()
                        if str(k).startswith("metrics.") and v == v
                    },
                    "params": {
                        k.replace("params.", ""): str(v)
                        for k, v in row.items()
                        if str(k).startswith("params.") and v == v
                    },
                }
            )
        return records


class DVCReproducibilityManager:
    """Generates DVC-compatible pipeline specs (dvc.yaml, params.yaml, dataset.dvc) for full reproducibility."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or get_settings().dvc_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _md5_file(path: Path) -> str:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def create_snapshot(
        self,
        run_id: str,
        dataset_path: str | Path,
        model_artifact_path: str | Path,
        params: dict[str, Any],
        metrics: dict[str, Any],
    ) -> dict[str, Any]:
        snap_dir = self.base_dir / run_id
        snap_dir.mkdir(parents=True, exist_ok=True)

        ds_path = Path(dataset_path)
        mdl_path = Path(model_artifact_path)

        ds_md5 = self._md5_file(ds_path) if ds_path.exists() else ""
        mdl_md5 = self._md5_file(mdl_path) if mdl_path.exists() else ""

        params_file = snap_dir / "params.yaml"
        params_file.write_text(yaml.safe_dump(params, sort_keys=True), encoding="utf-8")

        metrics_file = snap_dir / "metrics.json"
        metrics_file.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

        dataset_dvc = {
            "outs": [
                {
                    "md5": ds_md5,
                    "size": ds_path.stat().st_size if ds_path.exists() else 0,
                    "path": str(ds_path.resolve()),
                }
            ],
            "meta": {"recorded_at": datetime.now(timezone.utc).isoformat(), "run_id": run_id},
        }
        (snap_dir / "dataset.dvc").write_text(yaml.safe_dump(dataset_dvc, sort_keys=False), encoding="utf-8")

        dvc_yaml = {
            "stages": {
                "profile_and_validate": {
                    "cmd": f"python -m automl.agent.cli --dataset {ds_path} --stage validate",
                    "deps": [str(ds_path.resolve())],
                    "params": ["params.yaml"],
                },
                "train_and_evaluate": {
                    "cmd": f"python -m automl.agent.cli --dataset {ds_path} --run-id {run_id}",
                    "deps": [str(ds_path.resolve())],
                    "params": ["params.yaml"],
                    "outs": [str(mdl_path.resolve())],
                    "metrics": [{"metrics.json": {"cache": False}}],
                },
            }
        }
        dvc_yaml_path = snap_dir / "dvc.yaml"
        dvc_yaml_path.write_text(yaml.safe_dump(dvc_yaml, sort_keys=False), encoding="utf-8")

        return {
            "snapshot_dir": str(snap_dir.resolve()),
            "dvc_yaml_path": str(dvc_yaml_path.resolve()),
            "dataset_md5": ds_md5,
            "model_md5": mdl_md5,
            "params_path": str(params_file.resolve()),
            "metrics_path": str(metrics_file.resolve()),
        }
