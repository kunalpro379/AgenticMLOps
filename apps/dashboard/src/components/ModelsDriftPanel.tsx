import React, { useEffect, useState } from 'react';
import { api } from '../api/client';

interface Props {
  models: any[];
  onRefresh: () => void;
}

export const ModelsDriftPanel: React.FC<Props> = ({ models, onRefresh }) => {
  const [selectedId, setSelectedId] = useState<string>('');
  const [payloadText, setPayloadText] = useState(
    JSON.stringify(
      [
        {
          tenure_months: 6,
          monthly_charges: 95.0,
          total_charges: 570.0,
          support_tickets: 4,
          contract_type: 'month_to_month',
          payment_method: 'electronic_check',
          monthly_usage_gb: 18.5,
        },
      ],
      null,
      2
    )
  );
  const [predictionOut, setPredictionOut] = useState<any | null>(null);
  const [driftOut, setDriftOut] = useState<any | null>(null);
  const [autoRetrain, setAutoRetrain] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedId && models.length > 0) {
      setSelectedId(models[0].id);
    }
  }, [models, selectedId]);

  const selectedModel = models.find((m) => m.id === selectedId);

  async function handlePredict() {
    if (!selectedId) return;
    setError(null);
    setBusy(true);
    try {
      const records = JSON.parse(payloadText);
      const res = await api.predictModel(selectedId, Array.isArray(records) ? records : [records]);
      setPredictionOut(res);
      onRefresh();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleDriftCheck() {
    if (!selectedId) return;
    setError(null);
    setBusy(true);
    try {
      const res = await api.monitorDrift(selectedId, {
        simulate_drift: true,
        auto_retrain: autoRetrain,
      });
      setDriftOut(res);
      onRefresh();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Deployed Serving Endpoints ({models.length})</h2>
        </div>
        {models.length === 0 ? (
          <p className="topbar-sub">
            No models deployed yet. Run an experiment in <strong>AutoML Studio</strong> and approve its deployment.
          </p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model Name</th>
                  <th>Family</th>
                  <th>Problem Type</th>
                  <th>Serving Endpoint</th>
                  <th>Predictions</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m) => (
                  <tr
                    key={m.id}
                    className="clickable"
                    onClick={() => setSelectedId(m.id)}
                    style={selectedId === m.id ? { background: 'var(--accent-primary-soft)' } : undefined}
                  >
                    <td><strong>{m.name}</strong> v{m.version}</td>
                    <td className="mono">{m.model_family}</td>
                    <td className="mono">{m.problem_type}</td>
                    <td className="mono">{m.endpoint_path}</td>
                    <td className="mono">{m.prediction_count}</td>
                    <td><span className="badge badge-success">{m.status}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {selectedModel && (
        <div className="two-col" style={{ marginTop: 18 }}>
          <section className="card">
            <div className="card-header">
              <h2 className="card-title">Live Online Prediction Tester</h2>
              <span className="mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                POST {selectedModel.endpoint_path}
              </span>
            </div>
            {error && <div className="alert alert-error">{error}</div>}
            <div className="field-label">JSON Feature Records</div>
            <textarea
              id="predict-json-textarea"
              className="textarea"
              rows={9}
              value={payloadText}
              onChange={(e) => setPayloadText(e.target.value)}
            />
            <div style={{ marginTop: 12 }}>
              <button id="run-predict-btn" className="btn btn-primary" onClick={handlePredict} disabled={busy}>
                Run Live Prediction
              </button>
            </div>
            {predictionOut && (
              <div style={{ marginTop: 14 }}>
                <div className="field-label">Prediction Response</div>
                <pre className="code-box">{JSON.stringify(predictionOut, null, 2)}</pre>
              </div>
            )}
          </section>

          <section className="card">
            <div className="card-header">
              <h2 className="card-title">Evidently AI Drift Monitor & Auto-Retraining</h2>
            </div>
            <p className="topbar-sub" style={{ marginTop: 0 }}>
              Evaluates incoming production features against reference training distributions using Evidently 0.7 + KS/PSI tests and triggers governed retraining when drift breaches 30%.
            </p>
            <div style={{ display: 'flex', alignItems: 'center', gap: 14, marginBottom: 14, flexWrap: 'wrap' }}>
              <label style={{ fontSize: '0.84rem', display: 'inline-flex', gap: 6, alignItems: 'center' }}>
                <input type="checkbox" checked={autoRetrain} onChange={(e) => setAutoRetrain(e.target.checked)} />
                Trigger Auto-Retrain on Drift
              </label>
              <button id="run-drift-check-btn" className="btn btn-primary" onClick={handleDriftCheck} disabled={busy}>
                {busy ? 'Evaluating Drift...' : 'Simulate Drifted Batch & Evaluate'}
              </button>
            </div>

            {driftOut && (
              <div>
                <div className={`alert ${driftOut.drift_detected ? 'alert-warn' : 'alert-success'}`}>
                  <strong>{driftOut.drift_detected ? 'DRIFT DETECTED' : 'NO SIGNIFICANT DRIFT'}</strong> —
                  Feature drift share: {(driftOut.drift_share * 100).toFixed(1)}% ·
                  Prediction drift: {driftOut.prediction_drift_score}
                  {driftOut.retraining_triggered && (
                    <div>Automated Retraining Run Triggered: <span className="mono">{driftOut.retraining_run_id}</span></div>
                  )}
                </div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Feature</th>
                        <th>PSI</th>
                        <th>KS / p-val</th>
                        <th>Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(driftOut.feature_drifts || {}).map(([col, stat]: [string, any]) => (
                        <tr key={col}>
                          <td className="mono">{col}</td>
                          <td className="mono">{stat.psi}</td>
                          <td className="mono">{stat.ks_stat !== undefined ? `${stat.ks_stat} (p=${stat.p_value})` : 'cat'}</td>
                          <td>
                            <span className={`badge ${stat.drifted ? 'badge-danger' : 'badge-success'}`}>
                              {stat.drifted ? 'Drifted' : 'Stable'}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
};
