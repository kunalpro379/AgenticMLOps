"""Unified ModelAdapter backends: Scikit-learn, XGBoost, LightGBM, CatBoost, and FLAML AutoML."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from flaml import AutoML as FLAMLAutoML
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from core.domain.models import ProblemType
from core.exceptions.errors import ValidationError
from core.interfaces.contracts import ModelAdapter

warnings.filterwarnings("ignore", category=UserWarning)


def _normalize_importances(values: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    arr = np.abs(np.asarray(values, dtype=float).ravel())
    if len(arr) != len(feature_names):
        return {}
    total = float(arr.sum())
    if total > 0:
        arr = arr / total
    pairs = sorted(zip(feature_names, arr.tolist()), key=lambda x: x[1], reverse=True)
    return {k: round(float(v), 5) for k, v in pairs}


class SklearnModelAdapter(ModelAdapter):
    """Covers classical Scikit-learn models (Linear, RandomForest, ExtraTrees, GBDT, KMeans, IsolationForest)."""

    def __init__(self, variant: str = "random_forest") -> None:
        self._variant = variant

    @property
    def family_name(self) -> str:
        return self._variant

    def supports(self, problem_type: ProblemType) -> bool:
        if self._variant == "kmeans":
            return problem_type == ProblemType.CLUSTERING
        if self._variant == "isolation_forest":
            return problem_type == ProblemType.ANOMALY_DETECTION
        if self._variant == "logistic_regression":
            return problem_type in (
                ProblemType.BINARY_CLASSIFICATION,
                ProblemType.MULTICLASS_CLASSIFICATION,
            )
        if self._variant == "ridge":
            return problem_type in (ProblemType.REGRESSION, ProblemType.TIME_SERIES_FORECASTING)
        return problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
            ProblemType.REGRESSION,
            ProblemType.TIME_SERIES_FORECASTING,
        )

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        problem_type: ProblemType,
        params: dict[str, Any] | None = None,
        time_budget: int | None = None,
    ) -> dict[str, Any]:
        p = dict(params or {})
        is_clf = problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
        )
        if self._variant == "logistic_regression":
            est = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            C=float(p.get("C", 1.0)),
                            max_iter=500,
                            class_weight=p.get("class_weight", "balanced"),
                            random_state=42,
                        ),
                    ),
                ]
            )
            est.fit(X_train, y_train)
        elif self._variant == "ridge":
            est = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", Ridge(alpha=float(p.get("alpha", 1.0)), random_state=42)),
                ]
            )
            est.fit(X_train, y_train)
        elif self._variant == "random_forest":
            cls = RandomForestClassifier if is_clf else RandomForestRegressor
            kw: dict[str, Any] = {
                "n_estimators": int(p.get("n_estimators", 120)),
                "max_depth": p.get("max_depth", 10),
                "min_samples_leaf": int(p.get("min_samples_leaf", 2)),
                "random_state": 42,
                "n_jobs": 1,
            }
            if is_clf:
                kw["class_weight"] = p.get("class_weight", "balanced")
            est = cls(**kw)
            est.fit(X_train, y_train)
        elif self._variant == "extra_trees":
            cls = ExtraTreesClassifier if is_clf else ExtraTreesRegressor
            est = cls(
                n_estimators=int(p.get("n_estimators", 120)),
                max_depth=p.get("max_depth", 12),
                random_state=42,
                n_jobs=1,
            )
            est.fit(X_train, y_train)
        elif self._variant == "gradient_boosting":
            cls = GradientBoostingClassifier if is_clf else GradientBoostingRegressor
            est = cls(
                n_estimators=int(p.get("n_estimators", 100)),
                learning_rate=float(p.get("learning_rate", 0.08)),
                max_depth=int(p.get("max_depth", 4)),
                random_state=42,
            )
            est.fit(X_train, y_train)
        elif self._variant == "kmeans":
            est = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", KMeans(n_clusters=int(p.get("n_clusters", 4)), random_state=42, n_init="auto")),
                ]
            )
            est.fit(X_train)
        elif self._variant == "isolation_forest":
            est = IsolationForest(
                n_estimators=int(p.get("n_estimators", 100)),
                contamination=p.get("contamination", "auto"),
                random_state=42,
            )
            est.fit(X_train)
        else:
            raise ValidationError(f"Unknown sklearn variant '{self._variant}'")

        return {"model": est, "best_params": p, "metadata": {"library": "scikit-learn", "variant": self._variant}}

    def predict(self, model: Any, X: Any) -> Any:
        return model.predict(X)

    def predict_proba(self, model: Any, X: Any) -> Any | None:
        if hasattr(model, "predict_proba"):
            try:
                return model.predict_proba(X)
            except Exception:
                return None
        return None

    def feature_importances(self, model: Any, feature_names: list[str]) -> dict[str, float]:
        est = model.named_steps["model"] if hasattr(model, "named_steps") else model
        if hasattr(est, "feature_importances_"):
            return _normalize_importances(est.feature_importances_, feature_names)
        if hasattr(est, "coef_"):
            coef = np.asarray(est.coef_)
            if coef.ndim > 1:
                coef = np.mean(np.abs(coef), axis=0)
            return _normalize_importances(coef, feature_names)
        return {}


class XGBoostModelAdapter(ModelAdapter):
    """XGBoost classifier & regressor adapter."""

    @property
    def family_name(self) -> str:
        return "xgboost"

    def supports(self, problem_type: ProblemType) -> bool:
        return problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
            ProblemType.REGRESSION,
            ProblemType.TIME_SERIES_FORECASTING,
        )

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        problem_type: ProblemType,
        params: dict[str, Any] | None = None,
        time_budget: int | None = None,
    ) -> dict[str, Any]:
        p = {
            "n_estimators": 140,
            "max_depth": 5,
            "learning_rate": 0.07,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": 2,
            **(params or {}),
        }
        if problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
        ):
            eval_metric = "logloss" if problem_type == ProblemType.BINARY_CLASSIFICATION else "mlogloss"
            est = XGBClassifier(eval_metric=eval_metric, verbosity=0, **p)
        else:
            est = XGBRegressor(verbosity=0, **p)
        est.fit(X_train, y_train)
        return {"model": est, "best_params": p, "metadata": {"library": "xgboost"}}

    def predict(self, model: Any, X: Any) -> Any:
        return model.predict(X)

    def predict_proba(self, model: Any, X: Any) -> Any | None:
        return model.predict_proba(X) if hasattr(model, "predict_proba") else None

    def feature_importances(self, model: Any, feature_names: list[str]) -> dict[str, float]:
        return _normalize_importances(model.feature_importances_, feature_names)


class LightGBMModelAdapter(ModelAdapter):
    """LightGBM fast gradient boosting adapter."""

    @property
    def family_name(self) -> str:
        return "lightgbm"

    def supports(self, problem_type: ProblemType) -> bool:
        return problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
            ProblemType.REGRESSION,
            ProblemType.TIME_SERIES_FORECASTING,
        )

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        problem_type: ProblemType,
        params: dict[str, Any] | None = None,
        time_budget: int | None = None,
    ) -> dict[str, Any]:
        p = {
            "n_estimators": 140,
            "num_leaves": 31,
            "learning_rate": 0.07,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_samples": 10,
            "random_state": 42,
            "n_jobs": 2,
            "verbose": -1,
            **(params or {}),
        }
        if problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
        ):
            est = LGBMClassifier(**p)
        else:
            est = LGBMRegressor(**p)
        est.fit(X_train, y_train)
        return {"model": est, "best_params": {k: v for k, v in p.items() if k != "verbose"}, "metadata": {"library": "lightgbm"}}

    def predict(self, model: Any, X: Any) -> Any:
        return model.predict(X)

    def predict_proba(self, model: Any, X: Any) -> Any | None:
        return model.predict_proba(X) if hasattr(model, "predict_proba") else None

    def feature_importances(self, model: Any, feature_names: list[str]) -> dict[str, float]:
        return _normalize_importances(model.feature_importances_, feature_names)


class CatBoostModelAdapter(ModelAdapter):
    """CatBoost symmetric-tree gradient boosting adapter."""

    @property
    def family_name(self) -> str:
        return "catboost"

    def supports(self, problem_type: ProblemType) -> bool:
        return problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
            ProblemType.REGRESSION,
            ProblemType.TIME_SERIES_FORECASTING,
        )

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        problem_type: ProblemType,
        params: dict[str, Any] | None = None,
        time_budget: int | None = None,
    ) -> dict[str, Any]:
        p = {
            "iterations": 160,
            "depth": 5,
            "learning_rate": 0.08,
            "random_seed": 42,
            "verbose": 0,
            "allow_writing_files": False,
            **(params or {}),
        }
        if problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
        ):
            est = CatBoostClassifier(**p)
        else:
            est = CatBoostRegressor(**p)
        est.fit(X_train, y_train)
        return {
            "model": est,
            "best_params": {k: v for k, v in p.items() if k not in ("verbose", "allow_writing_files")},
            "metadata": {"library": "catboost"},
        }

    def predict(self, model: Any, X: Any) -> Any:
        preds = np.asarray(model.predict(X))
        return preds.ravel()

    def predict_proba(self, model: Any, X: Any) -> Any | None:
        return model.predict_proba(X) if hasattr(model, "predict_proba") else None

    def feature_importances(self, model: Any, feature_names: list[str]) -> dict[str, float]:
        return _normalize_importances(model.get_feature_importance(), feature_names)


class FLAMLModelAdapter(ModelAdapter):
    """Microsoft FLAML cost-frugal AutoML search adapter."""

    @property
    def family_name(self) -> str:
        return "flaml_automl"

    def supports(self, problem_type: ProblemType) -> bool:
        return problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
            ProblemType.REGRESSION,
            ProblemType.TIME_SERIES_FORECASTING,
        )

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        problem_type: ProblemType,
        params: dict[str, Any] | None = None,
        time_budget: int | None = None,
    ) -> dict[str, Any]:
        p = dict(params or {})
        budget = int(time_budget or p.get("time_budget", 10))
        is_clf = problem_type in (
            ProblemType.BINARY_CLASSIFICATION,
            ProblemType.MULTICLASS_CLASSIFICATION,
        )
        task = "classification" if is_clf else "regression"
        metric = (
            "roc_auc"
            if problem_type == ProblemType.BINARY_CLASSIFICATION
            else ("macro_f1" if problem_type == ProblemType.MULTICLASS_CLASSIFICATION else "r2")
        )
        estimator_list = p.get("estimator_list", ["lgbm", "xgboost", "rf", "extra_tree"])

        automl = FLAMLAutoML()
        automl.fit(
            X_train=X_train,
            y_train=y_train,
            task=task,
            metric=metric,
            time_budget=max(4, budget),
            estimator_list=estimator_list,
            n_jobs=2,
            verbose=0,
            seed=42,
        )
        return {
            "model": automl,
            "best_params": dict(automl.best_config or {}),
            "metadata": {
                "library": "flaml",
                "best_estimator": automl.best_estimator,
                "best_loss": float(automl.best_loss) if automl.best_loss is not None else None,
                "time_budget": budget,
            },
        }

    def predict(self, model: Any, X: Any) -> Any:
        return model.predict(X)

    def predict_proba(self, model: Any, X: Any) -> Any | None:
        if hasattr(model, "predict_proba"):
            try:
                return model.predict_proba(X)
            except Exception:
                return None
        return None

    def feature_importances(self, model: Any, feature_names: list[str]) -> dict[str, float]:
        inner = getattr(model, "model", None)
        est = getattr(inner, "estimator", inner)
        if est is not None and hasattr(est, "feature_importances_"):
            return _normalize_importances(est.feature_importances_, feature_names)
        return {}


class ModelAdapterRegistry:
    """Dynamic registry of ModelAdapter backends."""

    def __init__(self) -> None:
        self._adapters: dict[str, ModelAdapter] = {}

    def register(self, adapter: ModelAdapter) -> None:
        self._adapters[adapter.family_name] = adapter

    def get(self, family_name: str) -> ModelAdapter:
        if family_name not in self._adapters:
            raise ValidationError(f"Unknown model adapter '{family_name}'")
        return self._adapters[family_name]

    def supported_for(self, problem_type: ProblemType) -> list[ModelAdapter]:
        return [a for a in self._adapters.values() if a.supports(problem_type)]

    def names(self) -> list[str]:
        return list(self._adapters.keys())


def build_default_model_registry() -> ModelAdapterRegistry:
    reg = ModelAdapterRegistry()
    reg.register(SklearnModelAdapter("logistic_regression"))
    reg.register(SklearnModelAdapter("ridge"))
    reg.register(SklearnModelAdapter("random_forest"))
    reg.register(SklearnModelAdapter("extra_trees"))
    reg.register(SklearnModelAdapter("gradient_boosting"))
    reg.register(SklearnModelAdapter("kmeans"))
    reg.register(SklearnModelAdapter("isolation_forest"))
    reg.register(XGBoostModelAdapter())
    reg.register(LightGBMModelAdapter())
    reg.register(CatBoostModelAdapter())
    reg.register(FLAMLModelAdapter())
    try:
        from automl.mlops.ensemble import StackingEnsembleAdapter

        reg.register(StackingEnsembleAdapter())
    except Exception:
        pass
    return reg
