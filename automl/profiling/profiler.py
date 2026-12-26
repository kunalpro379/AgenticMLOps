"""Data Profiler, Automatic Problem/Target Classifier, Leakage Detector & Information Sufficiency Gate."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from core.config.settings import get_settings
from core.domain.models import ProblemType

_TARGET_HINTS = (
    "target",
    "label",
    "churn",
    "outcome",
    "class",
    "price",
    "sale_price",
    "sales",
    "daily_sales",
    "revenue",
    "fraud",
    "default",
    "y",
)


def _is_id_like(col_name: str, series: pd.Series) -> bool:
    lower = col_name.lower()
    if lower in ("id", "uuid", "guid") or lower.endswith("_id"):
        if series.nunique(dropna=True) >= 0.85 * max(1, len(series)):
            return True
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        if series.nunique(dropna=True) == len(series) and len(series) > 25:
            return True
    return False


def _detect_datetime_columns(df: pd.DataFrame) -> list[str]:
    dt_cols: list[str] = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            dt_cols.append(col)
        elif pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            if any(h in col.lower() for h in ("date", "time", "timestamp", "dt")):
                parsed = pd.to_datetime(s.dropna().head(50), errors="coerce")
                if len(parsed) > 0 and parsed.notna().mean() > 0.85:
                    dt_cols.append(col)
    return dt_cols


def infer_target_column(df: pd.DataFrame, requested_target: str | None = None) -> str | None:
    if requested_target:
        if requested_target not in df.columns:
            raise ValueError(f"Requested target column '{requested_target}' not found in dataset")
        return requested_target
    for col in df.columns:
        if col.lower() in _TARGET_HINTS:
            return col
    # Heuristic: last non-ID, non-datetime column
    dt_cols = set(_detect_datetime_columns(df))
    for col in reversed(df.columns):
        if col not in dt_cols and not _is_id_like(col, df[col]):
            return col
    return None


def infer_problem_type(
    df: pd.DataFrame,
    target_column: str | None,
    requested_problem_type: str | None = None,
) -> tuple[ProblemType, str]:
    """Identify ML problem type and optimal primary evaluation metric."""
    if requested_problem_type:
        pt = ProblemType(requested_problem_type)
        return pt, default_metric_for_problem(pt)

    if target_column is None:
        return ProblemType.CLUSTERING, "silhouette"

    dt_cols = _detect_datetime_columns(df)
    target = df[target_column].dropna()
    nunique = int(target.nunique())

    if dt_cols and pd.api.types.is_numeric_dtype(target) and nunique > 15:
        # Monotonic date index with numeric target -> forecasting
        dt_series = pd.to_datetime(df[dt_cols[0]], errors="coerce").dropna()
        if len(dt_series) >= 30 and dt_series.nunique() >= 0.8 * len(dt_series):
            return ProblemType.TIME_SERIES_FORECASTING, "r2"

    if (
        pd.api.types.is_bool_dtype(target)
        or pd.api.types.is_object_dtype(target)
        or isinstance(target.dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(target)
    ):
        if nunique == 2:
            return ProblemType.BINARY_CLASSIFICATION, "roc_auc"
        return ProblemType.MULTICLASS_CLASSIFICATION, "f1_macro"

    if pd.api.types.is_integer_dtype(target) and nunique <= 20 and (nunique / max(1, len(target))) < 0.2:
        if nunique == 2:
            return ProblemType.BINARY_CLASSIFICATION, "roc_auc"
        return ProblemType.MULTICLASS_CLASSIFICATION, "f1_macro"

    return ProblemType.REGRESSION, "r2"


def default_metric_for_problem(problem_type: ProblemType) -> str:
    return {
        ProblemType.BINARY_CLASSIFICATION: "roc_auc",
        ProblemType.MULTICLASS_CLASSIFICATION: "f1_macro",
        ProblemType.REGRESSION: "r2",
        ProblemType.TIME_SERIES_FORECASTING: "r2",
        ProblemType.CLUSTERING: "silhouette",
        ProblemType.ANOMALY_DETECTION: "anomaly_separation",
    }[problem_type]


def profile_dataset(
    df: pd.DataFrame,
    target_column: str | None = None,
    requested_problem_type: str | None = None,
) -> dict[str, Any]:
    """Generate comprehensive statistical schema, quality issues, leakage & target analysis."""
    target = infer_target_column(df, target_column)
    problem_type, primary_metric = infer_problem_type(df, target, requested_problem_type)
    dt_cols = _detect_datetime_columns(df)

    columns_meta: list[dict[str, Any]] = []
    id_columns: list[str] = []
    constant_columns: list[str] = []
    high_missing_columns: list[str] = []
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    quality_issues: list[str] = []

    n_rows = len(df)
    dup_rows = int(df.duplicated().sum())
    if dup_rows > 0:
        quality_issues.append(f"Found {dup_rows} duplicate rows ({dup_rows / max(1, n_rows):.1%})")

    for col in df.columns:
        s = df[col]
        null_count = int(s.isna().sum())
        null_pct = round(null_count / max(1, n_rows), 4)
        nunique = int(s.nunique(dropna=True))

        is_id = col != target and _is_id_like(col, s)
        is_const = nunique <= 1
        if is_id:
            id_columns.append(col)
        if is_const and col != target:
            constant_columns.append(col)
            quality_issues.append(f"Column '{col}' is constant (<= 1 unique value)")
        if null_pct > 0.35:
            high_missing_columns.append(col)
            quality_issues.append(f"Column '{col}' has high missingness ({null_pct:.1%})")
        elif null_pct > 0:
            quality_issues.append(f"Column '{col}' has {null_count} missing values ({null_pct:.1%})")

        col_info: dict[str, Any] = {
            "name": col,
            "dtype": str(s.dtype),
            "null_count": null_count,
            "null_ratio": null_pct,
            "nunique": nunique,
            "is_id": is_id,
            "is_datetime": col in dt_cols,
            "is_constant": is_const,
        }

        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            clean = s.dropna()
            if col != target and not is_id:
                numeric_cols.append(col)
            if len(clean) > 0:
                col_info.update(
                    {
                        "mean": round(float(clean.mean()), 4),
                        "std": round(float(clean.std(ddof=0)), 4),
                        "min": round(float(clean.min()), 4),
                        "median": round(float(clean.median()), 4),
                        "max": round(float(clean.max()), 4),
                        "skew": round(float(clean.skew()), 4) if len(clean) > 2 else 0.0,
                    }
                )
        else:
            if col != target and not is_id and col not in dt_cols:
                categorical_cols.append(col)
            top_vals = s.dropna().astype(str).value_counts().head(5).to_dict()
            col_info["top_values"] = {str(k): int(v) for k, v in top_vals.items()}

        columns_meta.append(col_info)

    # Class imbalance check
    class_balance: dict[str, Any] = {}
    if target and problem_type in (
        ProblemType.BINARY_CLASSIFICATION,
        ProblemType.MULTICLASS_CLASSIFICATION,
    ):
        vc = df[target].dropna().value_counts(normalize=True)
        class_balance = {str(k): round(float(v), 4) for k, v in vc.items()}
        min_ratio = float(vc.min()) if len(vc) else 0.0
        if min_ratio < 0.25:
            quality_issues.append(
                f"Target '{target}' exhibits class imbalance (minority ratio={min_ratio:.2%})"
            )

    # Leakage scan
    leakage_columns: list[str] = []
    if target and target in df.columns:
        y_clean = df[target]
        for col in numeric_cols:
            pair = pd.concat([df[col], pd.to_numeric(y_clean, errors="coerce")], axis=1).dropna()
            if len(pair) >= 20 and pair.iloc[:, 0].std() > 0 and pair.iloc[:, 1].std() > 0:
                corr = abs(float(pair.iloc[:, 0].corr(pair.iloc[:, 1])))
                if corr >= 0.995:
                    leakage_columns.append(col)
                    quality_issues.append(
                        f"Potential target leakage in '{col}' (|corr|={corr:.4f} with '{target}')"
                    )

    return {
        "row_count": n_rows,
        "column_count": len(df.columns),
        "duplicate_rows": dup_rows,
        "target_column": target,
        "problem_type": problem_type.value,
        "primary_metric": primary_metric,
        "datetime_columns": dt_cols,
        "id_columns": id_columns,
        "constant_columns": constant_columns,
        "high_missing_columns": high_missing_columns,
        "leakage_columns": leakage_columns,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "class_balance": class_balance,
        "quality_issues": quality_issues,
        "columns": columns_meta,
    }


def assess_information_sufficiency(
    df: pd.DataFrame,
    profile: dict[str, Any],
) -> dict[str, Any]:
    """
    Information Sufficiency Gate: prevents blindly training models on insufficient,
    degenerate, or pure-noise datasets.
    """
    settings = get_settings()
    reasons: list[str] = []
    warnings: list[str] = []

    n_rows = len(df)
    target = profile.get("target_column")
    problem_type = ProblemType(profile["problem_type"])

    if n_rows < settings.automl_min_rows:
        reasons.append(f"Dataset has only {n_rows} rows (minimum required: {settings.automl_min_rows}).")

    drop_cols = set(profile.get("id_columns", [])) | set(profile.get("constant_columns", [])) | set(profile.get("leakage_columns", []))
    if target:
        drop_cols.add(target)
    usable_features = [c for c in df.columns if c not in drop_cols]
    if not usable_features:
        reasons.append("No usable non-ID, non-constant features remain after cleaning.")

    if problem_type in (ProblemType.CLUSTERING, ProblemType.ANOMALY_DETECTION):
        return {
            "sufficient": len(reasons) == 0,
            "signal_score": 1.0 if len(reasons) == 0 else 0.0,
            "baseline_vs_dummy_lift": 0.0,
            "max_mutual_information": 0.0,
            "reasons": reasons,
            "warnings": warnings,
        }

    if not target or target not in df.columns:
        reasons.append("Supervised task requires a valid target column.")
        return {
            "sufficient": False,
            "signal_score": 0.0,
            "baseline_vs_dummy_lift": 0.0,
            "max_mutual_information": 0.0,
            "reasons": reasons,
            "warnings": warnings,
        }

    clean_df = df.dropna(subset=[target]).copy()
    if len(clean_df) < settings.automl_min_rows:
        reasons.append(f"Only {len(clean_df)} rows have non-null target values.")

    y_raw = clean_df[target]
    if problem_type in (ProblemType.BINARY_CLASSIFICATION, ProblemType.MULTICLASS_CLASSIFICATION):
        vc = y_raw.value_counts()
        if len(vc) < 2:
            reasons.append("Target column has fewer than 2 distinct classes.")
        elif int(vc.min()) < 3:
            reasons.append(f"Minority class has only {int(vc.min())} samples (need >= 3 for CV).")
    elif problem_type in (ProblemType.REGRESSION, ProblemType.TIME_SERIES_FORECASTING):
        if float(pd.to_numeric(y_raw, errors="coerce").std(ddof=0) or 0.0) <= 1e-12:
            reasons.append("Numeric target has zero variance.")

    if reasons:
        return {
            "sufficient": False,
            "signal_score": 0.0,
            "baseline_vs_dummy_lift": 0.0,
            "max_mutual_information": 0.0,
            "reasons": reasons,
            "warnings": warnings,
        }

    # Build quick encoded probe matrix
    X_probe = clean_df[usable_features].copy()
    for c in X_probe.columns:
        if pd.api.types.is_numeric_dtype(X_probe[c]):
            X_probe[c] = X_probe[c].fillna(X_probe[c].median() if X_probe[c].notna().any() else 0.0)
        elif c in profile.get("datetime_columns", []):
            dt = pd.to_datetime(X_probe[c], errors="coerce")
            X_probe[c] = (dt.astype("int64") // 10**9).fillna(0).astype(float)
        else:
            X_probe[c] = pd.Categorical(X_probe[c].fillna("__missing__").astype(str)).codes.astype(float)

    # Time series checks autocorrelation / lag signal too
    if problem_type == ProblemType.TIME_SERIES_FORECASTING:
        y_num = pd.to_numeric(y_raw, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        lag1_corr = abs(float(np.corrcoef(y_num[:-1], y_num[1:])[0, 1])) if len(y_num) > 5 else 0.0
        if lag1_corr > 0.25:
            return {
                "sufficient": True,
                "signal_score": round(lag1_corr, 4),
                "baseline_vs_dummy_lift": round(lag1_corr, 4),
                "max_mutual_information": round(lag1_corr, 4),
                "reasons": [],
                "warnings": warnings,
            }

    try:
        if problem_type in (ProblemType.BINARY_CLASSIFICATION, ProblemType.MULTICLASS_CLASSIFICATION):
            y_enc = pd.Categorical(y_raw).codes
            mi = mutual_info_classif(X_probe, y_enc, random_state=42)
            max_mi = float(np.max(mi)) if len(mi) else 0.0
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            scoring = "roc_auc" if problem_type == ProblemType.BINARY_CLASSIFICATION else "f1_macro"
            dummy_score = float(np.mean(cross_val_score(DummyClassifier(strategy="most_frequent"), X_probe, y_enc, cv=cv, scoring=scoring)))
            probe_model = RandomForestClassifier(n_estimators=40, max_depth=6, random_state=42, n_jobs=1)
            probe_score = float(np.mean(cross_val_score(probe_model, X_probe, y_enc, cv=cv, scoring=scoring)))
            lift = probe_score - dummy_score
            if lift < 0.05 or (lift < 0.08 and max_mi < 0.03):
                reasons.append(
                    f"Dataset shows no statistically learnable signal over random baseline "
                    f"(probe {scoring}={probe_score:.3f} vs dummy={dummy_score:.3f}, max_MI={max_mi:.3f})."
                )
        else:
            y_num = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
            mi = mutual_info_regression(X_probe, y_num, random_state=42)
            max_mi = float(np.max(mi)) if len(mi) else 0.0
            cv = KFold(n_splits=3, shuffle=True, random_state=42)
            dummy_score = float(np.mean(cross_val_score(DummyRegressor(strategy="mean"), X_probe, y_num, cv=cv, scoring="r2")))
            probe_model = RandomForestRegressor(n_estimators=40, max_depth=6, random_state=42, n_jobs=1)
            probe_score = float(np.mean(cross_val_score(probe_model, X_probe, y_num, cv=cv, scoring="r2")))
            lift = probe_score - dummy_score
            if lift < 0.05 or (lift < 0.08 and max_mi < 0.03):
                reasons.append(
                    f"Dataset shows negligible predictive signal for regression "
                    f"(probe R2={probe_score:.3f} vs dummy={dummy_score:.3f}, max_MI={max_mi:.3f})."
                )
    except Exception as exc:
        warnings.append(f"Sufficiency probe encountered non-fatal issue: {exc}")
        max_mi = 0.1
        lift = 0.1

    signal_score = round(max(0.0, min(1.0, 0.5 * max(0.0, lift) + 0.5 * min(1.0, max_mi * 2.0))), 4)
    return {
        "sufficient": len(reasons) == 0,
        "signal_score": signal_score,
        "baseline_vs_dummy_lift": round(lift, 4),
        "max_mutual_information": round(max_mi, 4),
        "reasons": reasons,
        "warnings": warnings,
    }
