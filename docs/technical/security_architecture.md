# Security & Governance Architecture

**Document ID:** SEC-UACP-001  
**Version:** 1.0  
**Classification:** Enterprise Baseline

---

## 1. Threat Model

An enterprise Capability OS faces five high-severity threat classes:
1. **Prompt Injection via Untrusted Metadata/Outputs:** Malicious instructions embedded in CSV column headers, OpenAPI descriptions, READMEs, or MCP server responses attempting to escalate privileges or call unauthorized tools.
2. **Arbitrary Code Execution / Container Escape:** Compromised Python or ML workloads attempting to read control-plane database secrets, environment variables, or host files.
3. **Cross-Tenant Data & Secret Leakage:** Tenant A discovering, invoking, or inspecting artifacts/credentials belonging to Tenant B.
4. **Supply Chain Compromise:** Malicious or vulnerable PyPI packages dynamically installed at runtime.
5. **Unapproved Production Model Promotion:** An autonomous agent deploying an unverified, biased, or degraded ML model directly to customer-facing traffic.

---

## 2. Defense-in-Depth Controls

| Security Domain | Control Implementation in Capability OS |
| :--- | :--- |
| **Authentication** | OIDC / OAuth 2.0 JWT ready + tenant-scoped API keys stored strictly as salted SHA-256 hashes |
| **Authorization (RBAC + ABAC)** | Centralized `PolicyEngine` evaluates `(tenant_id, actor_role, capability.category, capability.permissions, context attributes)` before discovery visibility AND again before execution |
| **Tenant Isolation** | Mandatory `tenant_id` scoping on every ORM query + PostgreSQL RLS migration + tenant-isolated artifact storage prefixes |
| **Manifest Integrity** | Every published capability version is hashed (`SHA-256`) and marked immutable; agents cannot alter manifests via API or prompts |
| **Secret Management** | `CredentialManager` encrypts credentials at rest (Fernet/AES-128-CBC+HMAC or Vault reference); secrets are injected only into scoped runtime contexts and redacted from logs, outputs, and memory |
| **Execution Sandboxing** | Isolated Python subprocess runtime strips sensitive parent env vars, enforces `resource.setrlimit` memory/CPU bounds and hard timeouts; production deployments use Docker/gVisor/Firecracker microVMs with read-only rootfs and non-root UID |
| **Network Egress Policy** | Capabilities declare `network.allowed_domains`; API/OpenAPI runtime validates outbound hosts against allowlists and blocks SSRF to private metadata IPs (`169.254.169.254`, `127.0.0.1` unless explicitly whitelisted for local testing) |
| **Package Supply Chain** | `DependencyResolver` checks every dependency against an approved package catalog, verifies version constraints, and generates CycloneDX-compatible SBOM metadata |
| **Human Approval Gates** | Capabilities declaring `requires_approval: true` or matching `require_approval` ABAC policies halt in `WAITING_APPROVAL` until an `approver`/`admin` submits an audited decision |
| **Immutable Audit Log** | Append-only `audit_logs` table records actor, role, tenant, action, resource, outcome, correlation ID, and timestamp for every privileged and execution event |

---

## 3. Prompt-Injection Hygiene Rules
- Discovery descriptions and tool outputs are length-bounded and treated strictly as structured JSON data, never evaluated via `eval`/`exec`.
- The Autonomous AutoML Agent selects capabilities only from Control-Plane-verified manifests and cannot invent arbitrary shell commands or request permissions beyond its assigned agent role.
