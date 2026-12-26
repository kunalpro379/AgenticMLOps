"""Unit tests for Capability OS Control Plane: manifests, discovery, dependencies, DAG compiler, and AutoML profiler."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from automl.profiling.profiler import assess_information_sufficiency, profile_dataset
from core.domain.models import ActorContext, ActorRole, CapabilityManifest, CapabilitySourceType, DependencySpec
from core.exceptions.errors import DependencyResolutionError, WorkflowCompilationError
from infrastructure.database.session import DatabaseManager
from modules.capabilities.service import CapabilityRegistryService
from modules.composition.compiler import DAGCompiler
from modules.dependencies.service import DependencyResolver
from modules.discovery.service import HybridDiscoveryService


def test_manifest_sha256_deterministic_and_immutable():
    m1 = CapabilityManifest(name="cap_a", version="1.0.0", description="Train XGBoost model")
    m2 = CapabilityManifest(name="cap_a", version="1.0.0", description="Train XGBoost model")
    m3 = CapabilityManifest(name="cap_a", version="1.0.0", description="Tampered description")
    assert m1.compute_sha256() == m2.compute_sha256()
    assert m1.compute_sha256() != m3.compute_sha256()


def test_dependency_resolver_approves_valid_and_blocks_unapproved():
    resolver = DependencyResolver()
    res = resolver.resolve([DependencySpec(package="xgboost", constraint=">=2.0.0"), DependencySpec(package="flaml")])
    assert res["status"] == "resolved"
    assert res["selected_runtime_image"] == "capability-os/ml-runtime:1.0"
    assert res["sbom"]["bomFormat"] == "CycloneDX"

    with pytest.raises(DependencyResolutionError):
        resolver.resolve([DependencySpec(package="malicious-backdoor-pkg")])


def test_dag_compiler_parallel_waves_and_cycle_detection():
    compiler = DAGCompiler()
    plan = compiler.compile(
        {
            "nodes": [
                {"id": "ingest", "capability": "c_ingest"},
                {"id": "profile", "capability": "c_profile", "depends_on": ["ingest"]},
                {"id": "validate", "capability": "c_validate", "depends_on": ["ingest"]},
                {"id": "train", "capability": "c_train", "depends_on": ["profile", "validate"]},
            ]
        }
    )
    assert plan.waves == [["ingest"], ["profile", "validate"], ["train"]]

    resolved = compiler.resolve_inputs(
        {"path": "$inputs.dataset", "target": "$steps.profile.output.target_column"},
        {"dataset": "/tmp/a.csv"},
        {"profile": {"target_column": "churn"}},
    )
    assert resolved == {"path": "/tmp/a.csv", "target": "churn"}

    with pytest.raises(WorkflowCompilationError):
        compiler.compile(
            {
                "nodes": [
                    {"id": "a", "capability": "c1", "depends_on": ["b"]},
                    {"id": "b", "capability": "c2", "depends_on": ["a"]},
                ]
            }
        )


def test_hybrid_discovery_ranks_relevant_and_filters_by_permission(tmp_path):
    db_mgr = DatabaseManager(f"sqlite:///{tmp_path / 'unit.db'}")
    db_mgr.create_tables()
    tenant_id, _ = db_mgr.bootstrap_default_tenant()

    admin = ActorContext(tenant_id=tenant_id, actor_id="admin", actor_role=ActorRole.ADMIN)
    viewer = ActorContext(tenant_id=tenant_id, actor_id="viewer", actor_role=ActorRole.VIEWER)

    reg = CapabilityRegistryService()
    disc = HybridDiscoveryService()

    with db_mgr.session() as db:
        reg.register(
            db,
            admin,
            CapabilityManifest(
                name="read_profiler",
                version="1.0.0",
                source=CapabilitySourceType.PYTHON,
                category="machine_learning.profiling",
                description="Profile tabular dataset schema and quality",
                permissions=["dataset.read"],
                entrypoint="automl.capabilities_pack:cap_profile_and_sufficiency",
            ),
        )
        reg.register(
            db,
            admin,
            CapabilityManifest(
                name="deploy_model_prod",
                version="1.0.0",
                source=CapabilitySourceType.INTERNAL,
                category="machine_learning.deployment",
                description="Deploy production ML model endpoint",
                permissions=["model.deploy"],
                entrypoint="automl.capabilities_pack:cap_deploy_production_gate",
            ),
        )

        # Admin sees deploy capability; Viewer MUST NOT see deploy capability due to policy deny
        admin_hits = disc.search(db, admin, query="deploy production model", top_k=5)
        assert admin_hits[0]["name"] == "deploy_model_prod"

        viewer_hits = disc.search(db, viewer, query="deploy production model", top_k=5)
        assert all(h["name"] != "deploy_model_prod" for h in viewer_hits)


def test_information_sufficiency_gate_rejects_pure_noise_and_accepts_signal():
    rng = np.random.default_rng(7)
    noise_df = pd.DataFrame(
        {
            "x1": rng.normal(size=180),
            "x2": rng.normal(size=180),
            "target": rng.integers(0, 2, size=180),
        }
    )
    prof_noise = profile_dataset(noise_df, target_column="target")
    suff_noise = assess_information_sufficiency(noise_df, prof_noise)
    assert suff_noise["sufficient"] is False

    x = rng.normal(size=180)
    sig_df = pd.DataFrame({"x1": x, "x2": rng.normal(size=180), "target": (x > 0).astype(int)})
    prof_sig = profile_dataset(sig_df, target_column="target")
    suff_sig = assess_information_sufficiency(sig_df, prof_sig)
    assert suff_sig["sufficient"] is True
