"""Evidently AI + Statistical Data/Prediction Drift Monitoring & Automated Retraining Trigger."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sqlalchemy.orm import Session

from automl.deployment.serving import AutoMLModelBundle
from automl.ingestion.loader import load_dataframe
from core.config.settings import get_settings
from core.domain.models import ActorContext
from core.events.bus import DomainEvent, get_event_bus
from core.exceptions.errors import NotFoundError
from infrastructure.database.models import DeployedModelORM, DriftReportORM
from modules.security.service import AuditService


def _compute_psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 5 or len(cur) < 5:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_counts / max(1, len(ref)), 1e-4, 1.0)
    cur_pct = np.clip(cur_counts / max(1, len(cur)), 1e-4, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def evaluate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    bundle: AutoMLModelBundle | None = None,
    drift_share_threshold: float = 0.30,
    report_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Detect covariate (feature) drift, prediction drift, and data quality degradation
    using Evidently 0.7 DataDriftPreset augmented with KS/PSI statistical verification.
    """
    feature_cols = [
        c for c in reference_df.columns
        if c in current_df.columns and (bundle is None or c != bundle.target_column)
    ]
    if bundle is not None and bundle.feature_pipeline.raw_input_columns:
        feature_cols = [c for c in bundle.feature_pipeline.raw_input_columns if c in reference_df.columns and c in current_df.columns]

    ref_sub = reference_df[feature_cols].copy()
    cur_sub = current_df[feature_cols].copy()

    # 1. Run Evidently Report when possible
    evidently_summary: dict[str, Any] = {"engine": "statistical_ks_psi"}
    report_artifact_path: str | None = None
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report(metrics=[DataDriftPreset()])
        snapshot = report.run(reference_data=ref_sub, current_data=cur_sub)
        ev_dict = snapshot.dict()
        evidently_summary = {
            "engine": "evidently_0.7",
            "metrics_count": len(ev_dict.get("metrics", [])),
        }
        if report_dir is not None:
            report_dir.mkdir(parents=True, exist_ok=True)
            html_path = report_dir / "evidently_drift_report.html"
            json_path = report_dir / "evidently_drift_report.json"
            try:
                snapshot.save_html(str(html_path))
                report_artifact_path = str(html_path.resolve())
            except Exception:
                pass
            json_path.write_text(json.dumps(ev_dict, default=str, indent=2), encoding="utf-8")
            if report_artifact_path is None:
                report_artifact_path = str(json_path.resolve())
    except Exception as exc:
        evidently_summary["fallback_note"] = str(exc)

    # 2. Exact per-column statistical drift & data quality diagnostics
    feature_drifts: dict[str, Any] = {}
    quality_issues: list[str] = []
    drifted_count = 0

    for col in feature_cols:
        r_col = ref_sub[col]
        c_col = cur_sub[col]
        cur_null_ratio = float(c_col.isna().mean())
        ref_null_ratio = float(r_col.isna().mean())
        if cur_null_ratio - ref_null_ratio > 0.15:
            quality_issues.append(
                f"Missingness spike in '{col}': {ref_null_ratio:.1%} -> {cur_null_ratio:.1%}"
            )

        if pd.api.types.is_numeric_dtype(r_col) and not pd.api.types.is_bool_dtype(r_col):
            r_vals = pd.to_numeric(r_col, errors="coerce").dropna().to_numpy(dtype=float)
            c_vals = pd.to_numeric(c_col, errors="coerce").dropna().to_numpy(dtype=float)
            if len(r_vals) >= 5 and len(c_vals) >= 5:
                ks_stat, p_val = ks_2samp(r_vals, c_vals)
                psi = _compute_psi(r_vals, c_vals)
                drifted = bool(p_val < 0.05 and (psi > 0.20 or ks_stat > 0.25))
            else:
                ks_stat, p_val, psi, drifted = 0.0, 1.0, 0.0, False
            if drifted:
                drifted_count += 1
            feature_drifts[col] = {
                "type": "numeric",
                "ks_stat": round(float(ks_stat), 4),
                "p_value": round(float(p_val), 6),
                "psi": round(float(psi), 4),
                "drifted": drifted,
                "ref_mean": round(float(np.mean(r_vals)), 4) if len(r_vals) else 0.0,
                "cur_mean": round(float(np.mean(c_vals)), 4) if len(c_vals) else 0.0,
            }
        else:
            r_dist = r_col.fillna("__missing__").astype(str).value_counts(normalize=True)
            c_dist = c_col.fillna("__missing__").astype(str).value_counts(normalize=True)
            cats = sorted(set(r_dist.index) | set(c_dist.index))
            p_arr = np.array([max(1e-4, float(r_dist.get(k, 0.0))) for k in cats])
            q_arr = np.array([max(1e-4, float(c_dist.get(k, 0.0))) for k in cats])
            psi = float(np.sum((q_arr - p_arr) * np.log(q_arr / p_arr)))
            unseen = sorted(set(c_dist.index) - set(r_dist.index))
            if unseen:
                quality_issues.append(f"Unseen categories in '{col}': {unseen[:5]}")
            drifted = bool(psi > 0.20)
            if drifted:
                drifted_count += 1
            feature_drifts[col] = {
                "type": "categorical",
                "psi": round(psi, 4),
                "unseen_categories": unseen[:10],
                "drifted": drifted,
            }

    drift_share = round(drifted_count / max(1, len(feature_cols)), 4)

    # 3. Prediction Drift Check
    prediction_drift_score = 0.0
    if bundle is not None:
        try:
            ref_preds = np.asarray(
                bundle.predict_records(ref_sub.to_dict(orient="records"))["predictions"],
                dtype=float,
            )
            cur_preds = np.asarray(
                bundle.predict_records(cur_sub.to_dict(orient="records"))["predictions"],
                dtype=float,
            )
            prediction_drift_score = round(_compute_psi(ref_preds, cur_preds), 4)
            if prediction_drift_score == 0.0:
                # Binary class ratio delta fallback
                prediction_drift_score = round(abs(float(np.mean(cur_preds) - np.mean(ref_preds))), 4)
        except Exception:
            prediction_drift_score = 0.0

    drift_detected = bool(
        drift_share >= drift_share_threshold or prediction_drift_score >= 0.25
    )

    return {
        "drift_detected": drift_detected,
        "drift_share": drift_share,
        "drifted_feature_count": drifted_count,
        "total_features_monitored": len(feature_cols),
        "prediction_drift_score": prediction_drift_score,
        "data_quality_issues": quality_issues,
        "feature_drifts": feature_drifts,
        "evidently": evidently_summary,
        "report_artifact_path": report_artifact_path,
        "should_retrain": drift_detected,
    }


class DriftMonitoringService:
    """Monitors deployed models, persists drift reports, and triggers governed autonomous retraining."""

    def __init__(self) -> None:
        self._audit = AuditService()
        self._bus = get_event_bus()

    def monitor_deployed_model(
        self,
        db: Session,
        actor: ActorContext,
        model_id: str,
        current_records: list[dict[str, Any]] | None = None,
        current_dataset_path: str | None = None,
        auto_retrain: bool = False,
        retrain_callback: Any | None = None,
    ) -> dict[str, Any]:
        model = (
            db.query(DeployedModelORM)
            .filter(DeployedModelORM.id == model_id, DeployedModelORM.tenant_id == actor.tenant_id)
            .first()
        )
        if model is None:
            raise NotFoundError(f"Deployed model '{model_id}' not found")

        if not model.reference_data_path or not Path(model.reference_data_path).exists():
            raise NotFoundError("Reference dataset snapshot not found for deployed model")

        ref_df = load_dataframe(model.reference_data_path)
        if current_dataset_path:
            cur_df = load_dataframe(current_dataset_path)
        elif current_records:
            cur_df = pd.DataFrame(current_records)
        else:
            raise ValueError("Provide either 'current_records' or 'current_dataset_path'")

        bundle = AutoMLModelBundle.load(model.model_artifact_path)
        settings = get_settings()
        report_dir = settings.artifacts_dir / actor.tenant_id / f"drift_{model.id}"

        result = evaluate_drift(
            reference_df=ref_df,
            current_df=cur_df,
            bundle=bundle,
            drift_share_threshold=settings.automl_drift_share_threshold,
            report_dir=report_dir,
        )

        retraining_triggered = False
        retraining_run_id: str | None = None

        if result["drift_detected"]:
            self._bus.publish(
                DomainEvent(
                    event_type="model.drift_detected",
                    tenant_id=actor.tenant_id,
                    resource_id=model.id,
                    payload={
                        "drift_share": result["drift_share"],
                        "prediction_drift_score": result["prediction_drift_score"],
                    },
                )
            )
            if auto_retrain and retrain_callback is not None:
                # Save combined / fresh retraining dataset snapshot if labeled target is present
                retrain_path = current_dataset_path
                if retrain_path is None:
                    retrain_file = report_dir / "retrain_batch.csv"
                    if model.target_column and model.target_column in cur_df.columns:
                        merged = pd.concat([ref_df, cur_df], ignore_index=True)
                    else:
                        merged = ref_df
                    merged.to_csv(retrain_file, index=False)
                    retrain_path = str(retrain_file.resolve())

                retrain_run = retrain_callback(
                    db=db,
                    actor=actor,
                    dataset_path=retrain_path,
                    target_column=model.target_column,
                    problem_type=model.problem_type,
                )
                retraining_triggered = True
                retraining_run_id = retrain_run.get("id")

        report_row = DriftReportORM(
            tenant_id=actor.tenant_id,
            deployed_model_id=model.id,
            drift_detected=result["drift_detected"],
            drift_share=result["drift_share"],
            prediction_drift_score=result["prediction_drift_score"],
            data_quality_issues_json=result["data_quality_issues"],
            feature_drifts_json=result["feature_drifts"],
            report_artifact_path=result["report_artifact_path"],
            retraining_triggered=retraining_triggered,
            retraining_run_id=retraining_run_id,
        )
        db.add(report_row)
        db.flush()

        self._audit.record(
            db,
            actor,
            action="model.drift_evaluated",
            resource_type="deployed_model",
            resource_id=model.id,
            details={
                "drift_detected": result["drift_detected"],
                "drift_share": result["drift_share"],
                "retraining_triggered": retraining_triggered,
                "retraining_run_id": retraining_run_id,
            },
        )
        return {
            "report_id": report_row.id,
            "deployed_model_id": model.id,
            **result,
            "retraining_triggered": retraining_triggered,
            "retraining_run_id": retraining_run_id,
            "created_at": report_row.created_at.isoformat() if report_row.created_at else None,
        }

    def list_reports(self, db: Session, tenant_id: str, model_id: str) -> list[dict[str, Any]]:
        rows = (
            db.query(DriftReportORM)
            .filter(DriftReportORM.tenant_id == tenant_id, DriftReportORM.deployed_model_id == model_id)
            .order_by(DriftReportORM.created_at.desc())
            .all()
        )
        return [
            {
                "report_id": r.id,
                "deployed_model_id": r.deployed_model_id,
                "drift_detected": r.drift_detected,
                "drift_share": r.drift_share,
                "prediction_drift_score": r.prediction_drift_score,
                "data_quality_issues": r.data_quality_issues_json,
                "feature_drifts": r.feature_drifts_json,
                "report_artifact_path": r.report_artifact_path,
                "retraining_triggered": r.retraining_triggered,
                "retraining_run_id": r.retraining_run_id,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
