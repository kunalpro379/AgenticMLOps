"""Leakage-free AutoML Preprocessing, Automated Feature Engineering & Feature Selection Pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from core.domain.models import ProblemType


@dataclass
class AutoMLFeaturePipeline:
    """
    Serializable, leakage-free feature transformation & engineering pipeline.
    Fits strictly on training splits and reproduces identical transformations on test & live inference rows.
    """

    drop_columns: list[str] = field(default_factory=list)
    datetime_columns: list[str] = field(default_factory=list)
    numeric_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    enable_feature_engineering: bool = False
    max_features: int = 80

    # Learned state
    numeric_medians: dict[str, float] = field(default_factory=dict)
    numeric_means: dict[str, float] = field(default_factory=dict)
    numeric_stds: dict[str, float] = field(default_factory=dict)
    skewed_positive_cols: list[str] = field(default_factory=list)
    category_maps: dict[str, dict[str, int]] = field(default_factory=dict)
    frequency_maps: dict[str, dict[str, float]] = field(default_factory=dict)
    interaction_pairs: list[tuple[str, str]] = field(default_factory=list)
    selected_features: list[str] = field(default_factory=list)
    raw_input_columns: list[str] = field(default_factory=list)
    engineered_feature_names: list[str] = field(default_factory=list)

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray | None = None,
        problem_type: ProblemType = ProblemType.BINARY_CLASSIFICATION,
    ) -> AutoMLFeaturePipeline:
        df = X.copy()
        self.raw_input_columns = [c for c in df.columns if c not in self.drop_columns]
        df = df[self.raw_input_columns]

        self.numeric_columns = []
        self.categorical_columns = []
        for col in df.columns:
            if col in self.datetime_columns:
                continue
            if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
                self.numeric_columns.append(col)
            else:
                self.categorical_columns.append(col)

        for col in self.numeric_columns:
            clean = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            med = float(clean.median()) if clean.notna().any() else 0.0
            filled = clean.fillna(med)
            self.numeric_medians[col] = med
            self.numeric_means[col] = float(filled.mean())
            std = float(filled.std(ddof=0))
            self.numeric_stds[col] = std if std > 1e-12 else 1.0
            if self.enable_feature_engineering and filled.min() >= 0 and len(filled) > 10:
                if abs(float(filled.skew())) > 1.25:
                    self.skewed_positive_cols.append(col)

        for col in self.categorical_columns:
            vals = df[col].fillna("__missing__").astype(str)
            uniques = sorted(vals.unique().tolist())
            self.category_maps[col] = {val: idx for idx, val in enumerate(uniques)}
            vc = vals.value_counts(normalize=True).to_dict()
            self.frequency_maps[col] = {str(k): float(v) for k, v in vc.items()}

        # Pick top interaction/ratio numeric pairs if feature engineering is active
        self.interaction_pairs = []
        if self.enable_feature_engineering and len(self.numeric_columns) >= 2:
            top_nums = self.numeric_columns[: min(5, len(self.numeric_columns))]
            for i in range(len(top_nums)):
                for j in range(i + 1, len(top_nums)):
                    if len(self.interaction_pairs) < 5:
                        self.interaction_pairs.append((top_nums[i], top_nums[j]))

        transformed = self._transform_internal(df)

        # Feature Selection: drop near-zero variance and prune to max_features via mutual info
        non_const = [c for c in transformed.columns if transformed[c].nunique(dropna=True) > 1]
        if not non_const:
            non_const = list(transformed.columns)

        if len(non_const) > self.max_features and y is not None:
            try:
                if problem_type in (
                    ProblemType.BINARY_CLASSIFICATION,
                    ProblemType.MULTICLASS_CLASSIFICATION,
                ):
                    mi = mutual_info_classif(transformed[non_const], y, random_state=42)
                else:
                    mi = mutual_info_regression(transformed[non_const], y, random_state=42)
                ranked = [c for _, c in sorted(zip(mi, non_const), reverse=True)]
                self.selected_features = ranked[: self.max_features]
            except Exception:
                self.selected_features = non_const[: self.max_features]
        else:
            self.selected_features = non_const

        self.engineered_feature_names = [
            c for c in self.selected_features if c not in self.raw_input_columns
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col in self.raw_input_columns:
            if col not in df.columns:
                df[col] = np.nan
        df = df[self.raw_input_columns]
        out = self._transform_internal(df)
        for col in self.selected_features:
            if col not in out.columns:
                out[col] = 0.0
        return out[self.selected_features].astype(float)

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: np.ndarray | None = None,
        problem_type: ProblemType = ProblemType.BINARY_CLASSIFICATION,
    ) -> pd.DataFrame:
        self.fit(X, y=y, problem_type=problem_type)
        return self.transform(X)

    def _transform_internal(self, df: pd.DataFrame) -> pd.DataFrame:
        feats: dict[str, np.ndarray] = {}

        # Datetime decomposition
        for col in self.datetime_columns:
            if col in df.columns:
                dt = pd.to_datetime(df[col], errors="coerce")
                feats[f"{col}__year"] = dt.dt.year.fillna(0).to_numpy(dtype=float)
                feats[f"{col}__month"] = dt.dt.month.fillna(0).to_numpy(dtype=float)
                feats[f"{col}__dayofweek"] = dt.dt.dayofweek.fillna(0).to_numpy(dtype=float)
                feats[f"{col}__dayofyear"] = dt.dt.dayofyear.fillna(0).to_numpy(dtype=float)
                feats[f"{col}__is_weekend"] = (dt.dt.dayofweek >= 5).fillna(False).to_numpy(dtype=float)

        # Numeric imputation + engineered skew/missing flags
        filled_nums: dict[str, np.ndarray] = {}
        for col in self.numeric_columns:
            raw = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            med = self.numeric_medians.get(col, 0.0)
            arr = raw.fillna(med).to_numpy(dtype=float)
            feats[col] = arr
            filled_nums[col] = arr
            if self.enable_feature_engineering:
                if raw.isna().any():
                    feats[f"{col}__is_missing"] = raw.isna().to_numpy(dtype=float)
                if col in self.skewed_positive_cols:
                    feats[f"{col}__log1p"] = np.log1p(np.clip(arr, a_min=0.0, a_max=None))

        # Categorical ordinal + frequency encoding (handles unseen categories safely)
        for col in self.categorical_columns:
            vals = df[col].fillna("__missing__").astype(str)
            cmap = self.category_maps.get(col, {})
            fmap = self.frequency_maps.get(col, {})
            feats[col] = vals.map(lambda v: cmap.get(v, -1)).to_numpy(dtype=float)
            if self.enable_feature_engineering:
                feats[f"{col}__freq"] = vals.map(lambda v: fmap.get(v, 0.0)).to_numpy(dtype=float)

        # Numeric ratio & multiplicative interactions
        if self.enable_feature_engineering:
            for c1, c2 in self.interaction_pairs:
                if c1 in filled_nums and c2 in filled_nums:
                    a1, a2 = filled_nums[c1], filled_nums[c2]
                    feats[f"{c1}__x__{c2}"] = a1 * a2
                    denom = np.where(np.abs(a2) > 1e-6, a2, 1.0)
                    feats[f"{c1}__div__{c2}"] = np.clip(a1 / denom, -1e6, 1e6)

        return pd.DataFrame(feats, index=df.index)
