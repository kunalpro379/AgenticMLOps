import React from 'react';

interface OverviewProps {
  metrics: any;
  capabilitiesCount: number;
  modelsCount: number;
  pendingApprovalsCount: number;
  automlRuns: any[];
  auditLogs: any[];
  knowledge: any[];
}

export const OverviewPanel: React.FC<OverviewProps> = ({
  metrics,
  capabilitiesCount,
  modelsCount,
  pendingApprovalsCount,
  automlRuns,
  auditLogs,
  knowledge,
}) => {
  const exec = metrics?.executions || {};
  const lat = metrics?.latency_ms || {};
  const billing = metrics?.billing || {};

  return (
    <div>
      <section className="kpi-grid" aria-label="Platform key metrics">
        <div className="card">
          <div className="kpi-label">Registered Capabilities</div>
          <div className="kpi-value">{capabilitiesCount}</div>
          <div className="kpi-hint">Signed SHA-256 manifests</div>
        </div>
        <div className="card">
          <div className="kpi-label">Total Executions</div>
          <div className="kpi-value">{exec.total ?? 0}</div>
          <div className="kpi-hint">
            Success rate: {((exec.success_rate ?? 1) * 100).toFixed(1)}%
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Execution Latency (p95)</div>
          <div className="kpi-value">{lat.p95 ?? 0} ms</div>
          <div className="kpi-hint">p50: {lat.p50 ?? 0} ms</div>
        </div>
        <div className="card">
          <div className="kpi-label">Active Models & Runs</div>
          <div className="kpi-value">
            {modelsCount} / {automlRuns.length}
          </div>
          <div className="kpi-hint">
            Pending approvals: {pendingApprovalsCount}
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Metered Compute</div>
          <div className="kpi-value">${(billing.total_estimated_cost_usd ?? 0).toFixed(4)}</div>
          <div className="kpi-hint">{billing.total_compute_units ?? 0} compute units</div>
        </div>
      </section>

      <div className="two-col">
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Recent Autonomous AutoML Runs</h2>
            <span className="badge badge-info">{automlRuns.length} total</span>
          </div>
          {automlRuns.length === 0 ? (
            <p className="topbar-sub">
              No AutoML runs yet. Open <strong>AutoML Studio</strong> to launch an autonomous LangGraph experiment.
            </p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Dataset</th>
                    <th>Problem</th>
                    <th>Winner</th>
                    <th>Holdout</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {automlRuns.slice(0, 8).map((r) => (
                    <tr key={r.id}>
                      <td><strong>{r.dataset_name}</strong></td>
                      <td className="mono">{r.problem_type || '—'}</td>
                      <td className="mono">{r.best_model?.model_family || '—'}</td>
                      <td className="mono">
                        {r.best_model?.holdout_metrics?.primary_score ?? '—'}
                      </td>
                      <td>
                        <span
                          className={`badge ${
                            r.status === 'DEPLOYED' || r.status === 'COMPLETED'
                              ? 'badge-success'
                              : r.status === 'AWAITING_APPROVAL'
                              ? 'badge-warn'
                              : 'badge-danger'
                          }`}
                        >
                          {r.status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Agent Knowledge Memory & Audit Activity</h2>
          </div>
          {knowledge.length > 0 && (
            <div style={{ marginBottom: 16 }}>
              <div className="field-label">Learned AutoML Strategies</div>
              {knowledge.slice(0, 4).map((k) => (
                <div
                  key={k.id}
                  style={{
                    padding: '8px 10px',
                    borderRadius: 6,
                    background: 'var(--bg-canvas)',
                    marginBottom: 6,
                    fontSize: '0.82rem',
                  }}
                >
                  <div>{k.summary}</div>
                  <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                    {k.key} · reused {k.usage_count}x
                  </div>
                </div>
              ))}
            </div>
          )}
          <div className="field-label">Recent Immutable Audit Log</div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Action</th>
                  <th>Actor</th>
                  <th>Outcome</th>
                </tr>
              </thead>
              <tbody>
                {auditLogs.slice(0, 8).map((a) => (
                  <tr key={a.id}>
                    <td className="mono">{a.action}</td>
                    <td>{a.actor_id} ({a.actor_role})</td>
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
