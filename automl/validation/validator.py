"""Pandera-backed Data Validation & Data Quality Auditor."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pandera.pandas as pa


def validate_dataset_with_pandera(
    df: pd.DataFrame,
    target_column: str | None = None,
) -> dict[str, Any]:
    """Dynamically build and execute a Pandera DataFrameSchema plus outlier/missingness checks."""
    schema_cols: dict[str, pa.Column] = {}
    outlier_summary: dict[str, float] = {}
    warnings: list[str] = []

    for col in df.columns:
        s = df[col]
        is_target = col == target_column
        nullable = not is_target
        checks: list[pa.Check] = []
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            clean = s.dropna()
            if len(clean) >= 10:
                q1, q3 = float(clean.quantile(0.25)), float(clean.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    low, high = q1 - 3.0 * iqr, q3 + 3.0 * iqr
                    outlier_ratio = float(((clean < low) | (clean > high)).mean())
                    if outlier_ratio > 0:
                        outlier_summary[col] = round(outlier_ratio, 4)
                    if outlier_ratio > 0.05:
                        warnings.append(f"Column '{col}' has {outlier_ratio:.1%} extreme IQR outliers")
        schema_cols[col] = pa.Column(nullable=nullable, coerce=False, checks=checks)

    schema = pa.DataFrameSchema(schema_cols, strict=False)
    schema_errors: list[str] = []
    passed = True
    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        passed = False
        for _, row in err.failure_cases.head(15).iterrows():
            schema_errors.append(
                f"column={row.get('column')} check={row.get('check')} failure={row.get('failure_case')}"
            )
    except Exception as exc:
        passed = False
        schema_errors.append(str(exc))

    # Check infinite values
    inf_cols: list[str] = []
    for col in df.select_dtypes(include=[np.number]).columns:
        if np.isinf(df[col]).any():
            inf_cols.append(col)
            warnings.append(f"Column '{col}' contains infinite values")

    return {
        "validator": "pandera",
        "passed": passed and len(inf_cols) == 0,
        "row_count": len(df),
        "column_count": len(df.columns),
        "schema_errors": schema_errors,
        "infinite_value_columns": inf_cols,
        "outlier_ratios": outlier_summary,
        "warnings": warnings,
    }
