# SOP-001: Capability Onboarding & Manifest Certification

**SOP ID:** SOP-001  
**Owner:** Platform Engineering  
**Applies To:** All Python, Internal, MCP, OpenAPI, CLI, and SDK capabilities registered in Capability OS.

---

## 1. Objective
Establish a repeatable, secure process for registering new capabilities, verifying dependencies, validating JSON schemas, and publishing immutable versions into the Capability Registry.

## 2. Prerequisites
- Active Tenant ID and Actor credentials with role `engineer` or `admin`.
- Approved dependency packages listed in the Platform Package Catalog.
- Defined input and output JSON Schemas (Draft 2020-12 compatible).

## 3. Step-by-Step Procedure
1. **Author Capability Manifest:** Create a YAML or JSON manifest specifying `name`, semantic `version`, `source`, `category`, `description`, `runtime`, `entrypoint`, `dependencies`, `permissions`, `input_schema`, `output_schema`, `network.allowed_domains`, and `limits`.
2. **Validate Dependencies:** Call `POST /api/v1/dependencies/resolve` with the manifest's `dependencies` list. Confirm `status == "resolved"` and verify no unapproved packages or version conflicts exist.
3. **Register Capability:** Submit the manifest to `POST /api/v1/capabilities/register` (or connect an external MCP/OpenAPI source via `POST /api/v1/sources/connect`).
4. **Verify Provenance Hash:** Record the returned `manifest_sha256` digest and verify the capability appears in `POST /api/v1/discovery/search` for permitted roles and is hidden from unauthorized roles.
5. **Run Contract Smoke Execution:** Trigger a dry-run execution via `POST /api/v1/executions` with synthetic test inputs and confirm `status == "SUCCEEDED"` and output schema compliance.
6. **Version Upgrades:** Never overwrite an existing version. Publish breaking or additive updates via `POST /api/v1/capabilities/{id}/versions` with an incremented semver (`1.1.0`, `2.0.0`).

## 4. Verification & Audit
Confirm a `capability.registered` entry exists in `GET /api/v1/audit-logs` with actor identity and correlation ID.
