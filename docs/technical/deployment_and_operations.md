# Deployment & Operations Guide

**Document ID:** OPS-UACP-001  
**Version:** 1.0

---

## 1. Environments

| Environment | Infrastructure | Orchestration | Database | Artifact Store |
| :--- | :--- | :--- | :--- | :--- |
| **Local Dev** | Python `.venv` + Vite | Direct CLI / `docker-compose.yml` | SQLite / Postgres container | Local FS / MinIO |
| **CI / Testing** | Ephemeral containers | Pytest + Testcontainers | In-memory / temp SQLite + Postgres | Temp FS |
| **Staging / Prod** | Kubernetes (`deployment/kubernetes/`) | HPA + separate ML/API node pools | Managed PostgreSQL 16 + `pgvector` (Primary + Replica) | S3 / MinIO + Vault |

---

## 2. Local Quickstart (Zero-Friction)

### Option A: Direct Local Execution
```bash
# 1. Start Control Plane API & Model Serving
cd /home/antigravity/capability_os
.venv/bin/uvicorn capability_os.apps.api.main:app --host 0.0.0.0 --port 8000 --reload

# 2. Start React + TypeScript Dashboard
cd /home/antigravity/capability_os/apps/dashboard
npm run dev
```

### Option B: Docker Compose Full Stack (`deployment/docker-compose.yml`)
Starts PostgreSQL (`pgvector/pgvector:pg16`), Redis, MinIO, MLflow Tracking Server, Capability OS Control Plane API, Execution Worker, and React Management Dashboard.
```bash
docker compose -f deployment/docker-compose.yml up --build
```

---

## 3. Kubernetes Production Topology (`deployment/kubernetes/`)
- `control-plane-deployment.yaml`: Stateless API pods (min 3 replicas, HPA on CPU/RPS, readiness/liveness probes on `/api/v1/health`).
- `worker-ml-deployment.yaml`: Dedicated ML worker pods with higher CPU/memory requests/limits, non-root `securityContext`, `readOnlyRootFilesystem: true`, dropped Linux capabilities.
- `dashboard-deployment.yaml`: Nginx-served static React production bundle.
- `network-policy.yaml`: Restricts execution workers from accessing control-plane secret stores or unapproved external egress.

---

## 4. Service Level Objectives (SLOs) & Monitoring

| Metric | Target SLO | Alert Condition |
| :--- | :--- | :--- |
| Control Plane Availability | 99.9% | 5xx rate > 1% for 5m |
| Registry / Metadata p95 Latency | < 300 ms | p95 > 400 ms for 5m |
| Hybrid Discovery p95 Latency | < 1000 ms | p95 > 1200 ms for 5m |
| Execution Worker Heartbeat | < 30s interval | Stale lease > 90s triggers reconciliation |
| Production Model Drift Share | < 0.30 (30% columns) | Triggers automated retraining + Slack/audit alert |

---

## 5. Backup, Disaster Recovery & Reproducibility
- **PostgreSQL:** Automated daily point-in-time recovery (PITR) backups.
- **MLflow + DVC Artifacts:** Replicated to versioned S3 buckets; every trained model is reproducible via its generated `dvc.yaml`, `params.yaml`, dataset SHA-256 hash, and MLflow run ID.
