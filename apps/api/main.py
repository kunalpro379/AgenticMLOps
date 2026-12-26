"""FastAPI Application Factory for Capability OS Control Plane & Autonomous AutoML Platform."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from apps.api.routes_automl import router as automl_router
from apps.api.routes_control_plane import router as control_plane_router
from apps.api.routes_mlops_colab import router as mlops_colab_router
from automl.capabilities_pack import register_builtin_automl_capabilities
from automl.ingestion.loader import ensure_sample_datasets
from core.config.settings import get_settings
from core.domain.models import ActorContext, ActorRole
from core.exceptions.errors import CapabilityOSError
from infrastructure.database.session import DatabaseManager, get_db_manager
from infrastructure.telemetry.logging import configure_logging, correlation_id_ctx


def create_app(database_url: str | None = None) -> FastAPI:
    settings = get_settings()
    configure_logging()
    db_mgr = DatabaseManager(database_url=database_url) if database_url else get_db_manager()
    db_mgr.create_tables()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        tenant_id, project_id = db_mgr.bootstrap_default_tenant(settings)
        ensure_sample_datasets()
        actor = ActorContext(
            tenant_id=tenant_id,
            project_id=project_id,
            actor_id="system-bootstrap",
            actor_role=ActorRole.ADMIN,
        )
        with db_mgr.session() as db:
            register_builtin_automl_capabilities(db, actor)
        app.state.default_tenant_id = tenant_id
        app.state.default_project_id = project_id
        yield

    app = FastAPI(
        title="Capability OS — Universal Agent Capability Platform & Autonomous AutoML",
        version=settings.app_version,
        description=(
            "Enterprise Universal Agent Capability Platform (UACP) with Hybrid Deferred Discovery, "
            "Isolated Execution Runtimes, DAG Composition, RBAC/ABAC Governance, and an "
            "Autonomous LangGraph AutoML Engineering Platform."
        ),
        lifespan=lifespan,
    )
    app.state.db_manager = db_mgr

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def correlation_middleware(request: Request, call_next):
        corr_id = request.headers.get("X-Correlation-ID") or f"req_{uuid4().hex[:12]}"
        request.state.correlation_id = corr_id
        token = correlation_id_ctx.set(corr_id)
        try:
            response = await call_next(request)
            response.headers["X-Correlation-ID"] = corr_id
            return response
        finally:
            correlation_id_ctx.reset(token)

    @app.exception_handler(CapabilityOSError)
    async def domain_error_handler(request: Request, exc: CapabilityOSError):
        corr_id = getattr(request.state, "correlation_id", None)
        return JSONResponse(status_code=exc.http_status, content=exc.to_dict(correlation_id=corr_id))

    app.include_router(control_plane_router)
    app.include_router(automl_router)
    app.include_router(mlops_colab_router)

    # Serve built React dashboard if present
    dist_dir = Path(__file__).resolve().parents[1] / "dashboard" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="dashboard")

    return app


app = create_app()
