import React, { useEffect, useState } from 'react';
import { api } from '../api/client';

interface Props {
  datasets: any[];
  runs: any[];
  onRefresh: () => void;
}

export const AutoMLStudio: React.FC<Props> = ({ datasets, runs, onRefresh }) => {
  const [datasetPath, setDatasetPath] = useState('');
  const [targetCol, setTargetCol] = useState('');
  const [timeBudget, setTimeBudget] = useState(12);
  const [optunaTrials, setOptunaTrials] = useState(6);
  const [enableFlaml, setEnableFlaml] = useState(true);
  const [enableOptuna, setEnableOptuna] = useState(true);
  const [autoDeploy, setAutoDeploy] = useState(false);

  const [selectedRun, setSelectedRun] = useState<any | null>(null);
  const [running, setRunning] = useState(false);
  const [deploying, setDeploying] = useState(false);
  const [feedback, setFeedback] = useState<{ kind: 'success' | 'warn' | 'error'; text: string } | null>(null);

  useEffect(() => {
    if (!datasetPath && datasets.length > 0) {
      setDatasetPath(datasets[0].path);
    }
  }, [datasets, datasetPath]);

  useEffect(() => {
    if (!selectedRun && runs.length > 0) {
      setSelectedRun(runs[0]);
    }
  }, [runs, selectedRun]);

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setFeedback(null);
    try {
      const up = await api.uploadDataset(file);
      setDatasetPath(up.path);
      setFeedback({ kind: 'success', text: `Uploaded ${up.filename} (${up.rows} rows, ${up.columns.length} columns)` });
      onRefresh();
    } catch (err: any) {
      setFeedback({ kind: 'error', text: err.message });
    }
  }

  async function handleRunAgent(e: React.FormEvent) {
    e.preventDefault();
    if (!datasetPath) return;
    setRunning(true);
    setFeedback(null);
    try {
      const result = await api.launchAutoMLRun({
        dataset_path: datasetPath,
        target_column: targetCol.trim() || null,
        problem_type: null,
        time_budget_seconds: timeBudget,
        optuna_trials: optunaTrials,
        enable_flaml: enableFlaml,
        enable_optuna: enableOptuna,
        auto_deploy: autoDeploy,
      });
      setSelectedRun(result);
      if (result.status === 'REJECTED_INSUFFICIENT_DATA') {
        setFeedback({ kind: 'warn', text: `Information Sufficiency Gate halted training: ${result.error_message}` });
      } else if (result.status === 'AWAITING_APPROVAL') {
        setFeedback({ kind: 'warn', text: `Model trained! Production deployment paused for human approval (${result.approval_id}).` });
      } else {
        setFeedback({ kind: 'success', text: `Autonomous AutoML run completed (${result.best_model?.model_family}).` });
      }
      onRefresh();
    } catch (err: any) {
      setFeedback({ kind: 'error', text: err.message });
    } finally {
      setRunning(false);
    }
  }

  async function handleDeployWinner() {
    if (!selectedRun) return;
    setDeploying(true);
    setFeedback(null);
    try {
      const res = await api.deployAutoMLRun(selectedRun.id);
      if (res.status === 'AWAITING_APPROVAL') {
        setFeedback({
          kind: 'warn',
          text: `Approval requested (${res.approval_id}). Switch to Approver/Admin role in the Governance tab to approve live deployment.`,
        });
      } else {
        setFeedback({
          kind: 'success',
          text: `Model deployed live at ${res.deployed_model?.endpoint_path}`,
        });
      }
      onRefresh();
    } catch (err: any) {
      setFeedback({ kind: 'error', text: err.message });
    } finally {
      setDeploying(false);
    }
  }

  const topFeatures: { feature: string; importance: number }[] =
    selectedRun?.explainability?.top_features || [];

  return (
    <div>
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Launch Autonomous LangGraph AutoML Experiment</h2>
          <label className="btn" style={{ cursor: 'pointer' }}>
            Upload CSV / Parquet
            <input type="file" accept=".csv,.parquet,.json" onChange={handleFileUpload} style={{ display: 'none' }} />
          </label>
        </div>

        {feedback && (
          <div className={`alert alert-${feedback.kind}`}>{feedback.text}</div>
        )}

        <form onSubmit={handleRunAgent}>
          <div className="form-grid">
            <div>
              <label className="field-label" htmlFor="automl-dataset-select">Dataset</label>
              <select
                id="automl-dataset-select"
                className="select"
                value={datasetPath}
                onChange={(e) => setDatasetPath(e.target.value)}
              >
                {datasets.map((d) => (
                  <option key={d.path} value={d.path}>
                    {d.name} ({d.rows} rows · {d.source})
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="automl-target-input">Target Column (optional)</label>
              <input
                id="automl-target-input"
                className="input"
                value={targetCol}
                onChange={(e) => setTargetCol(e.target.value)}
                placeholder="Auto-detect if blank"
              />
            </div>
            <div>
              <label className="field-label" htmlFor="automl-budget-input">Time Budget (sec)</label>
              <input
                id="automl-budget-input"
                type="number"
                className="input"
                min={6}
                max={300}
                value={timeBudget}
                onChange={(e) => setTimeBudget(Number(e.target.value))}
              />
            </div>
            <div>
              <label className="field-label" htmlFor="automl-optuna-input">Optuna Trials</label>
              <input
                id="automl-optuna-input"
                type="number"
                className="input"
                min={2}
                max={50}
                value={optunaTrials}
                onChange={(e) => setOptunaTrials(Number(e.target.value))}
              />
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 18, flexWrap: 'wrap' }}>
            <label style={{ fontSize: '0.84rem', display: 'inline-flex', gap: 6, alignItems: 'center' }}>
              <input type="checkbox" checked={enableFlaml} onChange={(e) => setEnableFlaml(e.target.checked)} />
              FLAML AutoML Search
            </label>
            <label style={{ fontSize: '0.84rem', display: 'inline-flex', gap: 6, alignItems: 'center' }}>
              <input type="checkbox" checked={enableOptuna} onChange={(e) => setEnableOptuna(e.target.checked)} />
              Optuna Pruned HPO
            </label>
            <label style={{ fontSize: '0.84rem', display: 'inline-flex', gap: 6, alignItems: 'center' }}>
              <input type="checkbox" checked={autoDeploy} onChange={(e) => setAutoDeploy(e.target.checked)} />
              Request Production Deploy
            </label>
            <button id="automl-launch-btn" type="submit" className="btn btn-primary" disabled={running}>
              {running ? 'Agent Experimenting...' : 'Run Autonomous AutoML Agent'}
            </button>
          </div>
        </form>
      </section>

      <div className="two-col" style={{ marginTop: 18 }}>
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Experiment History ({runs.length})</h2>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>Task</th>
                  <th>Winner</th>
                  <th>Score</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => (
                  <tr
                    key={r.id}
                    className="clickable"
                    onClick={() => setSelectedRun(r)}
                    style={selectedRun?.id === r.id ? { background: 'var(--accent-primary-soft)' } : undefined}
                  >
                    <td><strong>{r.dataset_name}</strong></td>
                    <td className="mono" style={{ fontSize: '0.76rem' }}>{r.problem_type || '—'}</td>
                    <td className="mono">{r.best_model?.model_family || '—'}</td>
                    <td className="mono">{r.best_model?.holdout_metrics?.primary_score ?? '—'}</td>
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
        </section>

        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Autonomous Agent Trace & Model Card</h2>
            {selectedRun && selectedRun.status === 'COMPLETED' && (
              <button
                id="automl-deploy-winner-btn"
                className="btn btn-primary"
                onClick={handleDeployWinner}
                disabled={deploying}
              >
                {deploying ? 'Deploying...' : 'Deploy Winning Model'}
              </button>
            )}
          </div>

          {!selectedRun ? (
            <p className="topbar-sub">Select or run an autonomous experiment to inspect the LangGraph reasoning trace, leaderboard, SHAP importances, and MLflow/DVC provenance.</p>
          ) : (
            <div>
              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 14 }}>
                <span className="badge badge-info">Target: {selectedRun.target_column || 'unsupervised'}</span>
                <span className="badge badge-neutral">
                  Sufficiency Signal: {selectedRun.sufficiency?.signal_score ?? '—'}
                </span>
                {selectedRun.mlflow_run_id && (
                  <span className="badge badge-neutral mono">MLflow: {selectedRun.mlflow_run_id.slice(0, 10)}</span>
                )}
                {selectedRun.dvc_manifest_path && (
                  <span className="badge badge-success">DVC Reproducible</span>
                )}
              </div>

              {selectedRun.leaderboard && selectedRun.leaderboard.length > 0 && (
                <div style={{ marginBottom: 18 }}>
                  <div className="field-label">Model Comparison Leaderboard (Cross-Validation)</div>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Stage</th>
                          <th>Family</th>
                          <th>FE</th>
                          <th>CV Score</th>
                        </tr>
                      </thead>
                      <tbody>
                        {selectedRun.leaderboard.map((row: any, idx: number) => (
                          <tr key={idx}>
                            <td>{row.stage}</td>
                            <td className="mono" style={{ fontWeight: idx === 0 ? 700 : 400 }}>
                              {row.model_family}
                            </td>
                            <td>{row.feature_engineering ? 'Yes' : 'No'}</td>
                            <td className="mono">{row.cv_primary_score}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {topFeatures.length > 0 && (
                <div style={{ marginBottom: 18 }}>
                  <div className="field-label">
                    Explainability ({selectedRun.explainability?.method})
                  </div>
                  {topFeatures.slice(0, 7).map((item) => (
                    <div className="bar-row" key={item.feature}>
                      <span className="mono" style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>
                        {item.feature}
                      </span>
                      <div className="bar-track">
                        <div className="bar-fill" style={{ width: `${Math.min(100, item.importance * 100)}%` }} />
                      </div>
                      <span className="mono">{(item.importance * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              )}

              <div className="field-label">LangGraph Autonomous Reasoning Trace</div>
              <ul className="trace-list">
                {(selectedRun.agent_trace || []).map((t: any) => (
                  <li className="trace-item" key={t.step}>
                    <div className="mono" style={{ fontSize: '0.76rem', fontWeight: 600, color: 'var(--accent-primary)' }}>
                      {t.step}. {t.stage}
                    </div>
                    <div style={{ fontSize: '0.83rem', color: 'var(--text-secondary)' }}>{t.decision}</div>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
