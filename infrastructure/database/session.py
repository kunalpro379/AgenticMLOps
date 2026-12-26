"""Database engine, session factory, and bootstrap initialization."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from core.config.settings import Settings, get_settings
from infrastructure.database.models import Base, PolicyORM, ProjectORM, TenantORM


class DatabaseManager:
    """Manages SQLAlchemy engine and transactional sessions."""

    def __init__(self, database_url: str | None = None) -> None:
        settings = get_settings()
        self.database_url = database_url or settings.database_url
        connect_args = {}
        if self.database_url.startswith("sqlite"):
            connect_args = {"check_same_thread": False, "timeout": 15}
        self.engine: Engine = create_engine(
            self.database_url,
            connect_args=connect_args,
            future=True,
            pool_pre_ping=True,
        )
        if self.database_url.startswith("sqlite"):
            @event.listens_for(self.engine, "connect")
            def _set_sqlite_pragma(dbapi_connection, _connection_record):
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA busy_timeout=15000")
                cursor.close()

        self.session_factory = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )

    def create_tables(self) -> None:
        Base.metadata.create_all(bind=self.engine)
        if self.database_url.startswith("sqlite"):
            with self.engine.begin() as conn:
                cols = {
                    row[1]
                    for row in conn.exec_driver_sql("PRAGMA table_info(deployed_models)").fetchall()
                }
                if "stage" not in cols:
                    conn.exec_driver_sql("ALTER TABLE deployed_models ADD COLUMN stage VARCHAR(32) NOT NULL DEFAULT 'champion'")
                if "traffic_weight" not in cols:
                    conn.exec_driver_sql("ALTER TABLE deployed_models ADD COLUMN traffic_weight FLOAT NOT NULL DEFAULT 1.0")
                if "rollback_parent_id" not in cols:
                    conn.exec_driver_sql("ALTER TABLE deployed_models ADD COLUMN rollback_parent_id VARCHAR(36)")

    def drop_tables(self) -> None:
        Base.metadata.drop_all(bind=self.engine)

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        db = self.session_factory()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def bootstrap_default_tenant(self, settings: Settings | None = None) -> tuple[str, str]:
        """Ensure default enterprise tenant, project, and baseline RBAC/ABAC policies exist."""
        cfg = settings or get_settings()
        with self.session() as db:
            tenant = db.query(TenantORM).filter(TenantORM.slug == cfg.default_tenant_slug).first()
            if tenant is None:
                tenant = TenantORM(
                    name=cfg.default_tenant_name,
                    slug=cfg.default_tenant_slug,
                    status="active",
                    plan="enterprise",
                )
                db.add(tenant)
                db.flush()

            project = (
                db.query(ProjectORM)
                .filter(ProjectORM.tenant_id == tenant.id, ProjectORM.name == "Autonomous AutoML")
                .first()
            )
            if project is None:
                project = ProjectORM(
                    tenant_id=tenant.id,
                    name="Autonomous AutoML",
                    description="Default enterprise project for Autonomous AutoML & Capability OS workflows.",
                )
                db.add(project)
                db.flush()

            existing_policies = db.query(PolicyORM).filter(PolicyORM.tenant_id == tenant.id).count()
            if existing_policies == 0:
                db.add_all(
                    [
                        PolicyORM(
                            tenant_id=tenant.id,
                            name="deny-viewer-mutations",
                            effect="deny",
                            roles_json=["viewer"],
                            permissions_json=[
                                "model.write",
                                "model.deploy",
                                "capability.register",
                                "workflow.write",
                                "cli.exec",
                            ],
                            categories_json=[],
                            priority=10,
                            enabled=True,
                        ),
                        PolicyORM(
                            tenant_id=tenant.id,
                            name="require-approval-production-deploy",
                            effect="require_approval",
                            roles_json=["agent", "engineer"],
                            permissions_json=["model.deploy"],
                            categories_json=["machine_learning.deployment"],
                            priority=20,
                            enabled=True,
                        ),
                        PolicyORM(
                            tenant_id=tenant.id,
                            name="allow-authorized-execution",
                            effect="allow",
                            roles_json=["admin", "engineer", "approver", "agent", "viewer"],
                            permissions_json=["*"],
                            categories_json=["*"],
                            priority=100,
                            enabled=True,
                        ),
                    ]
                )

            return tenant.id, project.id


_db_manager: DatabaseManager | None = None


def get_db_manager(database_url: str | None = None) -> DatabaseManager:
    global _db_manager
    if _db_manager is None or (database_url is not None and _db_manager.database_url != database_url):
        _db_manager = DatabaseManager(database_url=database_url)
        _db_manager.create_tables()
    return _db_manager
