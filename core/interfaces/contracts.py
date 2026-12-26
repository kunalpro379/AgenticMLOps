"""Universal abstract contracts for Adapters, Runtimes, Repositories, and ML ModelAdapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from core.domain.models import (
    CapabilityManifest,
    CapabilitySourceType,
    ExecutionContext,
    ExecutionRequest,
    ExecutionResult,
    ProblemType,
    RuntimeType,
    ValidationReport,
)


@dataclass
class PreparedEnvironment:
    """Normalized execution environment metadata prepared by an ExecutionRuntime."""

    runtime_type: RuntimeType
    working_dir: str
    artifact_dir: str
    env_vars: dict[str, str] = field(default_factory=dict)
    image: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class CapabilityAdapter(ABC):
    """Normalizes discovery, validation, and invocation across disparate capability sources."""

    @abstractmethod
    def source_type(self) -> CapabilitySourceType:
        """Return the source type handled by this adapter."""

    @abstractmethod
    def discover(self, source_config: dict[str, Any]) -> list[CapabilityManifest]:
        """Inspect an external/internal source and emit normalized CapabilityManifests."""

    @abstractmethod
    def validate(self, manifest: CapabilityManifest) -> ValidationReport:
        """Validate source-specific manifest metadata, schemas, and security constraints."""

    @abstractmethod
    def execute(
        self,
        manifest: CapabilityManifest,
        inputs: dict[str, Any],
        context: ExecutionContext,
    ) -> dict[str, Any]:
        """Execute a capability using source-specific protocol mechanics."""


class ExecutionRuntime(ABC):
    """Isolated execution environment abstraction for the Data Plane."""

    @abstractmethod
    def runtime_type(self) -> RuntimeType:
        """Return the runtime type handled by this implementation."""

    @abstractmethod
    def prepare(
        self,
        manifest: CapabilityManifest,
        context: ExecutionContext,
    ) -> PreparedEnvironment:
        """Prepare sandbox, paths, environment, or container image."""

    @abstractmethod
    def execute(
        self,
        request: ExecutionRequest,
        env: PreparedEnvironment,
    ) -> ExecutionResult:
        """Execute a request inside the prepared boundary and return normalized ExecutionResult."""

    @abstractmethod
    def terminate(self, execution_id: str) -> bool:
        """Attempt immediate termination of a running execution."""


class CapabilityRepository(ABC):
    """Authoritative persistence contract for capabilities and immutable versions."""

    @abstractmethod
    def register(
        self,
        tenant_id: str,
        manifest: CapabilityManifest,
        source_id: str | None = None,
    ) -> dict[str, Any]:
        """Register a new capability and its initial immutable version."""

    @abstractmethod
    def get(
        self,
        tenant_id: str,
        capability_id: str,
        version: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch capability metadata and requested/latest version manifest."""

    @abstractmethod
    def search(
        self,
        tenant_id: str,
        query: str,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query tenant-scoped active capabilities."""


class ModelAdapter(ABC):
    """Unified ML training backend interface decoupling agent orchestration from ML libraries."""

    @property
    @abstractmethod
    def family_name(self) -> str:
        """Unique model family identifier (e.g., 'xgboost', 'lightgbm', 'catboost', 'flaml')."""

    @abstractmethod
    def supports(self, problem_type: ProblemType) -> bool:
        """Return True if this adapter supports the given ML problem type."""

    @abstractmethod
    def fit(
        self,
        X_train: Any,
        y_train: Any,
        problem_type: ProblemType,
        params: dict[str, Any] | None = None,
        time_budget: int | None = None,
    ) -> dict[str, Any]:
        """Fit a model and return {'model': estimator, 'best_params': dict, 'metadata': dict}."""

    @abstractmethod
    def predict(self, model: Any, X: Any) -> Any:
        """Generate predictions on feature matrix X."""

    @abstractmethod
    def predict_proba(self, model: Any, X: Any) -> Any | None:
        """Generate class probabilities when applicable, else None."""

    @abstractmethod
    def feature_importances(self, model: Any, feature_names: list[str]) -> dict[str, float]:
        """Extract normalized feature importance mapping."""
