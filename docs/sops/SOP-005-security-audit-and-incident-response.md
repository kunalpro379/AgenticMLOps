# SOP-005: Security Incident Response & Audit Verification

**SOP ID:** SOP-005  
**Owner:** Security Operations & Platform Governance  
**Applies To:** All tenants, agents, capability sources, and execution workers.

---

## 1. Objective
Define rapid containment, root-cause investigation, and audit verification procedures for policy violations, suspected prompt injection, anomalous capability executions, or credential exposure alerts.

## 2. Detection Triggers
- Repeated `POLICY_DENIED` or `CROSS_TENANT_ACCESS_DENIED` events in `audit_logs`.
- Execution runtime timeout spikes, memory limit kills, or blocked SSRF/egress domain attempts.
- Manifest SHA-256 verification mismatch detected at runtime preparation.

## 3. Containment & Investigation Steps
1. **Isolate Affected Agent or Capability:** Disable offending capability (`status = "deprecated"`) or attach a `deny` policy in `POST /api/v1/policies` targeting the affected capability/actor.
2. **Terminate In-Flight Workloads:** Call `POST /api/v1/executions/{id}/cancel` for any active suspicious execution.
3. **Rotate Scoped Credentials:** Rotate any affected connection secret in `CredentialManager` / Vault immediately; confirm no secret value appears in execution logs or operational memory.
4. **Forensic Audit Reconstruction:** Query `GET /api/v1/audit-logs` filtered by `correlation_id`, `tenant_id`, and `actor_id` to reconstruct the complete timeline of discovery, policy evaluation, execution, and approval events.
5. **Post-Incident Hardening:** Add a regression test case under `tests/security/` verifying the exploit path is permanently blocked before restoring service.
