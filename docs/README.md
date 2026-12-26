# Capability OS & Autonomous AutoML Platform — Documentation Hub

Welcome to the official enterprise documentation suite for **Capability OS** — a **Universal Agent Capability Platform (UACP)** powering an **Autonomous AutoML & ML Engineering Platform**.

> **Core Principle:** *The Agent decides WHAT to do. The Capability Platform decides HOW to discover, validate, govern, and execute it.*

---

## Documentation Directory

### 1. Business Documentation (`docs/business/`)
- [**Business Requirements Document (BRD)**](./business/BRD.md) — Executive objectives, problem statement, strategic goals, KPIs, regulatory & security requirements, and stakeholder matrix.
- [**Product Requirements Document (PRD)**](./business/PRD.md) — Functional requirements, user stories, UX workflows, platform capabilities, and AutoML agent acceptance criteria.
- [**Business Case & ROI Model**](./business/business_case.md) — Total cost of ownership (TCO), build-vs-buy trade-offs, target enterprise personas, and adoption roadmap.

### 2. Concept & Philosophy Documentation (`docs/concepts/`)
- [**Vision & Architecture Philosophy**](./concepts/vision_and_architecture_philosophy.md) — Why Capability OS replaces hardcoded agent toolkits, Control Plane vs. Data Plane separation, and framework independence.
- [**Deferred Discovery & Dynamic Capability Acquisition**](./concepts/deferred_discovery_and_capability_os.md) — Hybrid semantic + keyword discovery, schema/permission filtering, and context-window efficiency.
- [**Autonomous Experimentation Loop**](./concepts/autonomous_experimentation_loop.md) — How the AutoML agent profiles data, checks information sufficiency, selects `ModelAdapter` backends, interprets MLflow metrics, diagnoses weaknesses, tunes via FLAML/Optuna, deploys, and self-heals on drift.

### 3. Technical Architecture Documentation (`docs/technical/`)
- [**High-Level Design (HLD)**](./technical/HLD.md) — System context, planes, component topology, technology stack, and scaling model.
- [**Low-Level Design (LLD)**](./technical/LLD.md) — Domain modules, class contracts (`CapabilityAdapter`, `ExecutionRuntime`, `CapabilityRepository`, `ModelAdapter`), DAG compiler, and execution state machine.
- [**Database ERD & Schema Specification**](./technical/database_erd_and_schema.md) — Full relational schema (PostgreSQL + pgvector / SQLite dev), RLS tenant isolation, indexes, and capability manifest specification.
- [**API Specification**](./technical/api_specification.md) — Complete `/api/v1` REST, SSE, MCP, and Model Serving endpoint contract.
- [**Security & Governance Architecture**](./technical/security_architecture.md) — OIDC/RBAC/ABAC, prompt-injection defense, secret references, container/sandbox isolation, SBOM/supply chain, and immutable audit trails.
- [**Deployment & Operations Guide**](./technical/deployment_and_operations.md) — Docker Compose development stack, Kubernetes production topology, Terraform IaC, observability, backups, and NFRs.
- [**Google Colab Compute & 12-Stage Autonomous MLOps Architecture**](./technical/colab_mlops_architecture.md) — Google OAuth2 + PKCE, Google Drive sync, Colab GPU worker bridge, executable `.ipynb` compilation, Feature Store, Stacking Ensembles, Quality Gates, Canary rollout & Instant Rollback.

### 4. Statement of Work (`docs/sow/`)
- [**Statement of Work (SOW)**](./sow/SOW.md) — Formal scope of delivery, phased milestones, deliverables, acceptance criteria, roles & responsibilities, assumptions, and risk register.

### 5. Standard Operating Procedures (`docs/sops/`)
- [**SOP-001: Capability Onboarding & Manifest Certification**](./sops/SOP-001-capability-onboarding.md)
- [**SOP-002: Running Autonomous AutoML Experimentation Pipelines**](./sops/SOP-002-autonomous-automl-experimentation.md)
- [**SOP-003: Model Governance, Human Approval & Production Deployment**](./sops/SOP-003-model-approval-and-deployment.md)
- [**SOP-004: Production Drift Monitoring & Automated Retraining**](./sops/SOP-004-drift-monitoring-and-retraining.md)
- [**SOP-005: Security Incident Response & Audit Verification**](./sops/SOP-005-security-audit-and-incident-response.md)
- [**SOP-006: Connecting User Google Colab Instances & Autonomous MLOps Pipelines**](./sops/SOP-006-google-colab-remote-mlops.md)

### 6. Execution Plan
- [**Master Implementation Plan**](./implementation_plan.md) — Phased implementation plan covering Phases 1 through 6 and end-to-end verification matrix.
