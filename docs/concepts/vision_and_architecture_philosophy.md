# Vision & Architecture Philosophy: Capability OS

**Document ID:** CON-UACP-001  
**Version:** 1.0

---

## 1. The Core Shift: From Hardcoded Tool Agents to Capability OS

Most AI agent architectures treat tools as static Python functions bound directly to an LLM prompt. That approach collapses as soon as an organization needs an agent capable of data engineering, classical ML, gradient boosting, deep learning, AutoML, MLOps tracking, external SaaS APIs, MCP servers, and CLI utilities.

**Capability OS** introduces a clean operating-system abstraction for AI agents:

$$\text{Capability} = \text{Tool} + \text{Schema} + \text{Dependencies} + \text{Runtime} + \text{Permissions}$$

Under this paradigm:
- **The Agent decides WHAT to do:** It interprets business goals, diagnoses intermediate evidence, plans hypotheses, and chooses which capability categories it needs next.
- **The Capability Platform decides HOW to discover and execute it:** It resolves manifests, verifies permissions and approvals, checks package dependencies, selects isolated runtimes, collects normalized outputs/artifacts, and records telemetry & audit events.

---

## 2. Control Plane vs. Data Plane Separation

Borrowed from resilient cloud-native infrastructure (Kubernetes, AWS, Envoy), Capability OS strictly separates governance from execution:

```mermaid
flowchart TB
    subgraph Agents["Agent Applications (Framework-Independent)"]
        A1["Autonomous AutoML Agent (LangGraph)"]
        A2["External MCP Clients"]
        A3["Custom SDK / OpenAI Agents"]
    end

    subgraph ControlPlane["Capability Control Plane"]
        REG["Capability Registry & Versions"]
        DISC["Hybrid Discovery Engine"]
        DEP["Dependency Resolver"]
        POL["Policy, RBAC/ABAC & Approvals"]
        COMP["DAG Composition Engine"]
        MEM["Operational & Knowledge Memory"]
    end

    subgraph DataPlane["Execution Data Plane"]
        PY["Isolated Python Sandbox Runtime"]
        CNT["Container / MicroVM Runtime"]
        MCP["MCP Connector Runtime"]
        API["REST / OpenAPI Runtime"]
        CLI["Allowlisted CLI Runtime"]
        WFL["Prefect / Workflow Runtime"]
    end

    Agents --> ControlPlane
    ControlPlane --> DataPlane
```

### Why This Separation Is Non-Negotiable
1. **Blast-Radius Containment:** A compromised or crashing ML training job in the Data Plane cannot mutate the Capability Registry, read another tenant's credentials, or alter Control Plane policies.
2. **Independent Scaling:** Metadata queries and hybrid semantic searches scale horizontally on stateless API replicas, while heavy FLAML/Optuna/XGBoost jobs run on dedicated CPU/GPU worker pools.
3. **Fault Isolation:** A transient registry restart does not terminate in-flight long-running training jobs; workers checkpoint state and reconcile upon recovery.

---

## 3. Framework Independence

LangGraph is an outstanding state-machine orchestrator for agent intelligence, retries, and human-in-the-loop pauses—but **the Capability Registry, Discovery Engine, and Execution Runtime have zero dependency on LangGraph**.

Any agent framework interacts with Capability OS through:
- **REST/SSE API** (`/api/v1`)
- **Python Agent SDK** (`CapabilityOSClient`)
- **Model Context Protocol (MCP) Server** (exposing `discover_capabilities`, `inspect_capability`, `execute_capability`, `compose_workflow`)
- **LangGraph Tool Bridge** (`integrations/langgraph`)

---

## 4. Zero-Trust Prompt-Injection Resilience

In an agentic platform, *descriptions, dataset column names, README files, package metadata, and external MCP responses are untrusted inputs*. Capability OS enforces four invariants:
1. **Immutable Signed Manifests:** Published capability versions carry a cryptographic SHA-256 digest and cannot be modified by agent prompts.
2. **Permission-First Discovery:** Semantic similarity can never override RBAC/ABAC permissions or tenant boundaries.
3. **Human Approval Gates:** High-impact operations (e.g., `model.deploy`, destructive writes) pause in `WAITING_APPROVAL` until an authorized human signs off.
4. **Zero-Leak Credential References:** Capabilities receive scoped secret references resolved only at runtime, never echoed back into LLM context or operational memory.
