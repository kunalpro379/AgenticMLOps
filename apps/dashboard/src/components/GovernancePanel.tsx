import React, { useState } from 'react';
import { api } from '../api/client';

interface Props {
  approvals: any[];
  policies: any[];
  workflows: any[];
  auditLogs: any[];
  onRefresh: () => void;
}

export const GovernancePanel: React.FC<Props> = ({
  approvals,
  policies,
  workflows,
  auditLogs,
  onRefresh,
}) => {
  const [busyId, setBusyId] = useState<string | null>(null);
  const [msg, setMsg] = useState<{ kind: 'success' | 'error'; text: string } | null>(null);

  async function decide(id: string, decision: 'approved' | 'rejected') {
    setBusyId(id);
    setMsg(null);
    try {
      const res = await api.decideApproval(
        id,
        decision,
        decision === 'approved' ? 'Approved after model card & SHAP review' : 'Rejected by governance board'
      );
      setMsg({
        kind: 'success',
        text: res.deployed_model
          ? `Approval ${decision} — model live at ${res.deployed_model.endpoint_path}`
          : `Approval ${id.slice(0, 8)} marked ${decision}.`,
      });
      onRefresh();
    } catch (err: any) {
      setMsg({ kind: 'error', text: err.message });
    } finally {
      setBusyId(null);
    }
  }

  return (
    <div>
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Human-in-the-Loop Approval Queue ({approvals.length})</h2>
          <span className="topbar-sub">Requires Approver or Admin role to approve production promotions</span>
        </div>
        {msg && <div className={`alert alert-${msg.kind}`}>{msg.text}</div>}
        {approvals.length === 0 ? (
          <p className="topbar-sub">No approval requests in queue.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Resource</th>
                  <th>Summary</th>
                  <th>Requested By</th>
                  <th>Status</th>
                  <th>Decision</th>
                </tr>
              </thead>
              <tbody>
                {approvals.map((a) => (
                  <tr key={a.id}>
                    <td className="mono">{a.resource_type}</td>
                    <td>{a.summary}</td>
                    <td>{a.requested_by}</td>
                    <td>
                      <span
                        className={`badge ${
                          a.status === 'approved'
                            ? 'badge-success'
                            : a.status === 'pending'
                            ? 'badge-warn'
                            : 'badge-danger'
                        }`}
                      >
                        {a.status}
                      </span>
                    </td>
                    <td>
                      {a.status === 'pending' ? (
                        <div style={{ display: 'flex', gap: 6 }}>
                          <button
                            className="btn btn-primary"
                            disabled={busyId === a.id}
                            onClick={() => decide(a.id, 'approved')}
                          >
                            Approve
                          </button>
                          <button
                            className="btn btn-danger"
                            disabled={busyId === a.id}
                            onClick={() => decide(a.id, 'rejected')}
                          >
                            Reject
                          </button>
                        </div>
                      ) : (
                        <span className="topbar-sub">{a.decided_by || '—'}</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <div className="two-col" style={{ marginTop: 18 }}>
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">RBAC / ABAC Policies ({policies.length})</h2>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Priority</th>
                  <th>Policy Name</th>
                  <th>Effect</th>
                  <th>Roles</th>
                </tr>
              </thead>
              <tbody>
                {policies.map((p) => (
                  <tr key={p.id}>
                    <td className="mono">{p.priority}</td>
                    <td className="mono">{p.name}</td>
                    <td>
                      <span
                        className={`badge ${
                          p.effect === 'deny'
                            ? 'badge-danger'
                            : p.effect === 'require_approval'
                            ? 'badge-warn'
                            : 'badge-success'
                        }`}
                      >
                        {p.effect}
                      </span>
                    </td>
                    <td className="mono">{(p.roles || []).join(', ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div style={{ marginTop: 18 }}>
            <div className="field-label">Registered DAG Workflows ({workflows.length})</div>
            {workflows.length === 0 ? (
              <p className="topbar-sub">No custom DAG workflows registered yet (POST /api/v1/workflows).</p>
            ) : (
              workflows.map((w) => (
                <div key={w.id} style={{ padding: '8px 10px', background: 'var(--bg-canvas)', borderRadius: 6, marginBottom: 6 }}>
                  <strong className="mono">{w.name}</strong> v{w.version} — {(w.dag?.nodes || []).length} nodes
                </div>
              ))
            )}
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Immutable Audit Log ({auditLogs.length})</h2>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Action</th>
                  <th>Actor</th>
                  <th>Resource</th>
                  <th>Outcome</th>
                </tr>
              </thead>
              <tbody>
                {auditLogs.slice(0, 20).map((a) => (
                  <tr key={a.id}>
                    <td className="mono" style={{ fontSize: '0.78rem' }}>{a.action}</td>
                    <td>{a.actor_id} ({a.actor_role})</td>
                    <td className="mono" style={{ fontSize: '0.76rem' }}>{a.resource_type}</td>
                    <td>
                      <span className={`badge ${a.outcome === 'denied' ? 'badge-danger' : 'badge-neutral'}`}>
                        {a.outcome}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
};
