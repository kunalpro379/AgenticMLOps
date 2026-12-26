# Concept: Deferred Discovery & Dynamic Capability Acquisition

**Document ID:** CON-UACP-002  
**Version:** 1.0

---

## 1. The Problem with Eager Tool Binding

When an autonomous ML platform supports 26+ capability categories (ingestion, profiling, Pandera validation, feature engineering, Scikit-learn, XGBoost, LightGBM, CatBoost, FLAML, Optuna, SHAP, MLflow, DVC, Prefect, Serving, Evidently, plus external MCP/OpenAPI/CLI tools), binding every tool upfront causes:
- **Context Saturation:** Dozens of JSON schemas consume thousands of tokens on every turn.
- **Selection Degradation:** LLMs confuse overlapping tools (e.g., `train_xgboost_classifier` vs. `train_flaml_automl` vs. `tune_optuna_model`).
- **Version Drift:** Hardcoded client definitions fall out of sync with server capabilities.

---

## 2. How Deferred Discovery Works in Capability OS

Instead of loading 100 tools at startup, an agent starts with **three meta-capabilities**:
1. `discover_capabilities(query, category, required_permissions, top_k)`
2. `load_capability_schema(capability_id, version)`
3. `execute_capability(capability_id, version, inputs)`

```mermaid
sequenceDiagram
    participant Agent as Autonomous Agent
    participant Disc as Discovery Engine
    participant Pol as Policy Engine
    participant Reg as Capability Registry
    participant Exec as Execution Engine

    Agent->>Disc: Search("binary classification gradient boosting tabular")
    Disc->>Reg: Fetch active capabilities for Tenant
    Disc->>Pol: Filter strictly by RBAC/ABAC & Runtime compatibility
    Pol-->>Disc: Permitted candidate set
    Disc->>Disc: Hybrid scoring (Vector Semantic + Keyword + Reliability + Latency)
    Disc-->>Agent: Top-K ranked capability summaries (compact metadata)
    Agent->>Reg: Load full input/output JSON schema for selected capability
    Reg-->>Agent: Signed manifest & JSON Schema
    Agent->>Exec: Execute(capability_id, version, validated inputs)
    Exec-->>Agent: Normalized ExecutionResult + artifacts + metrics
```

---

## 3. Hybrid Ranking Formula

Candidates that pass **hard security & compatibility gates** (tenant scope, active status, user permissions, runtime availability, optional schema match) are ranked by a transparent composite score:

$$\text{Score}(c, q) = 0.45 \cdot S_{\text{semantic}}(c, q) + 0.25 \cdot S_{\text{keyword}}(c, q) + 0.10 \cdot S_{\text{category}}(c, q) + 0.12 \cdot R_{\text{reliability}}(c) + 0.08 \cdot L_{\text{latency}}(c)$$

Where:
- $S_{\text{semantic}}$ is cosine similarity over dense embeddings or TF-IDF normalized vectors.
- $S_{\text{keyword}}$ is BM25 / token-overlap match across capability name, tags, and description.
- $S_{\text{category}}$ boosts exact hierarchical category prefix matches (e.g., `machine_learning.classification`).
- $R_{\text{reliability}}$ is pulled live from **Operational Memory** (rolling execution success rate with Bayesian prior so newly registered capabilities are not starved).
- $L_{\text{latency}}$ favors lower p95 execution latency when capabilities are otherwise equivalent.

---

## 4. Universal Source Normalization

Whether a tool originates from a Python ML library, an MCP server, an OpenAPI 3.x specification, a CLI binary, or an internal platform service, its adapter normalizes it into the exact same `CapabilityManifest` and `ExecutionResult` contract. The agent discovers and invokes all of them identically.
