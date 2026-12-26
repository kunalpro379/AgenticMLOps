"""Security tests: Tenant isolation, RBAC/ABAC denial, SSRF blocking, CLI injection blocking, and secret redaction."""

from __future__ import annotations

import pytest

from core.domain.models import ActorContext, ActorRole, CapabilityManifest, CapabilitySourceType, RuntimeSpec, RuntimeType
from core.exceptions.errors import PolicyDeniedError, SecurityViolationError, TenantIsolationError
from infrastructure.database.session import DatabaseManager
from modules.adapters.factory import CLIAdapter, OpenAPIAdapter, _validate_egress_url
from modules.capabilities.service import CapabilityRegistryService
from modules.credentials.service import CredentialManager
from modules.execution.service import ExecutionManager
from modules.security.service import AuditService


def test_cross_tenant_capability_and_credential_isolation(tmp_path):
    db_mgr = DatabaseManager(f"sqlite:///{tmp_path / 'sec.db'}")
    db_mgr.create_tables()
    t1_id, _ = db_mgr.bootstrap_default_tenant()

    from infrastructure.database.models import TenantORM

    with db_mgr.session() as db:
        t2 = TenantORM(name="Tenant Two", slug="tenant-two", status="active")
        db.add(t2)
        db.flush()
        t2_id = t2.id

    a1 = ActorContext(tenant_id=t1_id, actor_id="u1", actor_role=ActorRole.ADMIN)
    a2 = ActorContext(tenant_id=t2_id, actor_id="u2", actor_role=ActorRole.ADMIN)

    creds = CredentialManager()
    reg = CapabilityRegistryService()

    with db_mgr.session() as db:
        conn = creds.create_connection(db, a1, name="stripe", provider="stripe", secrets={"api_key": "sk_live_secret_123"})
        # Tenant 1 can resolve its own secret
        resolved = creds.resolve_secret_ref(db, t1_id, conn["secret_ref"])
        assert resolved["api_key"] == "sk_live_secret_123"
        # Tenant 2 MUST BE BLOCKED from resolving Tenant 1's secret
        with pytest.raises(TenantIsolationError):
            creds.resolve_secret_ref(db, t2_id, conn["secret_ref"])

        # Audit log redacts raw secret strings
        logs = AuditService().list_logs(db, t1_id)
        assert all("sk_live_secret_123" not in str(l.details_json) for l in logs)

        # Tenant 2 cannot see Tenant 1 capabilities
        reg.register(
            db,
            a1,
            CapabilityManifest(
                name="t1_private_cap",
                description="Private capability",
                entrypoint="automl.capabilities_pack:cap_ingest_dataset",
            ),
        )
        assert len(reg.list_capabilities(db, t2_id)) == 0


def test_viewer_denied_mutation_and_ssrf_and_unapproved_cli_blocked(tmp_path):
    db_mgr = DatabaseManager(f"sqlite:///{tmp_path / 'sec2.db'}")
    db_mgr.create_tables()
    t1_id, _ = db_mgr.bootstrap_default_tenant()

    admin = ActorContext(tenant_id=t1_id, actor_id="admin", actor_role=ActorRole.ADMIN)
    viewer = ActorContext(tenant_id=t1_id, actor_id="viewer", actor_role=ActorRole.VIEWER)

    reg = CapabilityRegistryService()
    exec_mgr = ExecutionManager()

    with db_mgr.session() as db:
        reg.register(
            db,
            admin,
            CapabilityManifest(
                name="sensitive_deploy",
                description="Deploy model",
                category="machine_learning.deployment",
                permissions=["model.deploy"],
                requires_approval=True,
                entrypoint="automl.capabilities_pack:cap_deploy_production_gate",
            ),
        )
        with pytest.raises(PolicyDeniedError):
            exec_mgr.execute_capability(db, viewer, "sensitive_deploy", {"automl_run_id": "r1"})

    # SSRF metadata host unconditionally blocked
    with pytest.raises(SecurityViolationError):
        _validate_egress_url("http://169.254.169.254/latest/meta-data/", allowed_domains=[])

    # Unlisted domain blocked when allowlist declared
    with pytest.raises(SecurityViolationError):
        _validate_egress_url("https://evil.attacker.example/exfil", allowed_domains=["api.trusted.example"])

    # Unapproved CLI binary blocked
    cli = CLIAdapter()
    with pytest.raises(SecurityViolationError):
        cli.discover({"commands": [{"name": "bad_rm", "binary": "rm", "base_args": ["-rf"]}]})
