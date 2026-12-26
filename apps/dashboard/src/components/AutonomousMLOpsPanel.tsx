import React, { useEffect, useState } from 'react';
import { api } from '../api/client';

interface Props {
  datasets: any[];
  colabSessions: any[];
  mlopsRuns: any[];
  models: any[];
  featureSets: any[];
  onRefresh: () => void;
}

export const AutonomousMLOpsPanel: React.FC<Props> = ({
  datasets,
  colabSessions,
  mlopsRuns,
  models,
  featureSets,
  onRefresh,
}) => {
  const [datasetPath, setDatasetPath] = useState('');
  const [targetCol, setTargetCol] = useState('');
  const [executionTarget, setExecutionTarget] = useState('colab_remote');
  const [colabSessionId, setColabSessionId] = useState('');
  const [rolloutStrategy, setRolloutStrategy] = useState('canary');
  const [canaryWeight, setCanaryWeight] = useState(0.2);
  const [enableStacking, setEnableStacking] = useState(true);
  const [enableFlaml, setEnableFlaml] = useState(true);
  const [enableOptuna, setEnableOptuna] = useState(true);

  const [selectedRun, setSelectedRun] = useState<any | null>(null);
  const [busy, setBusy] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [livePct, setLivePct] = useState(0);
  const [liveStageLabel, setLiveStageLabel] = useState('');
  const [liveGpu, setLiveGpu] = useState<string | null>(null);
  const [liveLogs, setLiveLogs] = useState<string[]>([]);
  const [liveStages, setLiveStages] = useState<any[]>([]);
  const [notice, setNotice] = useState<{ kind: 'success' | 'warn' | 'error'; text: string } | null>(null);

  useEffect(() => {
    if (!datasetPath && datasets.length > 0) setDatasetPath(datasets[0].path);
  }, [datasets, datasetPath]);

  useEffect(() => {
    const connected = colabSessions.find((s) => s.status === 'connected' || s.status === 'busy');
    if (!colabSessionId && connected) setColabSessionId(connected.session_id);
  }, [colabSessions, colabSessionId]);

  useEffect(() => {
    if (!selectedRun && mlopsRuns.length > 0) setSelectedRun(mlopsRuns[0]);
  }, [mlopsRuns, selectedRun]);

  async function handleLaunchPipeline(e: React.FormEvent) {
    e.preventDefault();
    if (!datasetPath) return;
    setBusy(true);
    setStreaming(true);
    setLivePct(5);
    setLiveStageLabel('queued_for_execution');
    setLiveGpu(null);
    setLiveLogs([]);
    setLiveStages([]);
    setNotice(null);

    try {
      const queued = await api.launchMLOpsRun({
        dataset_path: datasetPath,
        target_column: targetCol.trim() || null,
        execution_target: executionTarget,
        colab_session_id: colabSessionId || null,
        rollout_strategy: rolloutStrategy,
        canary_weight: canaryWeight,
        time_budget_seconds: 12,
        optuna_trials: 4,
        enable_flaml: enableFlaml,
        enable_optuna: enableOptuna,
        enable_stacking: enableStacking,
        auto_deploy: true,
        async_mode: true,
      });

      setSelectedRun(queued);
      setNotice({
        kind: 'success',
        text: `Pipeline ${queued.id.slice(0, 8)} launched in background — streaming live progress via SSE...`,
      });

      const es = new EventSource(`/api/v1/mlops/runs/${queued.id}/stream`);
      es.addEventListener('stage_update', (ev: MessageEvent) => {
        const data = JSON.parse(ev.data);
        setLivePct((prev) => Math.max(prev, data.overall_pct ?? prev));
        setLiveStageLabel(data.current_stage || data.status);
        if (data.new_stages?.length) {
          setLiveStages((prev) => [...prev, ...data.new_stages]);
        }
      });
      es.addEventListener('colab_progress', (ev: MessageEvent) => {
        const data = JSON.parse(ev.data);
        if (data.gpu_name) setLiveGpu(`${data.gpu_name} (${data.gpu_memory_gb ?? 0} GB VRAM)`);
        const mappedPct = Math.min(90, 35 + Math.round((data.progress_pct || 0) * 0.55));
        setLivePct((prev) => Math.max(prev, mappedPct));
        if (data.new_logs) {
          const lines = String(data.new_logs)
            .split('\n')
            .filter((l: string) => l.trim().length > 0);
          setLiveLogs((prev) => [...prev, ...lines]);
        }
      });
      es.addEventListener('done', (ev: MessageEvent) => {
        const finalRun = JSON.parse(ev.data);
        setSelectedRun(finalRun);
        setLivePct(100);
        setLiveStageLabel(finalRun.status);
        setStreaming(false);
        setBusy(false);
        setNotice({
          kind: finalRun.status === 'DEPLOYED' || finalRun.status === 'READY_IN_COLAB' ? 'success' : 'warn',
          text: `Autonomous MLOps Pipeline finished in background: ${finalRun.status}`,
        });
        es.close();
        onRefresh();
      });
      es.onerror = () => {
        es.close();
        setStreaming(false);
        setBusy(false);
        onRefresh();
      };
    } catch (err: any) {
      setNotice({ kind: 'error', text: err.message });
      setStreaming(false);
      setBusy(false);
    }
  }

  async function handlePromote(modelId: string) {
    setBusy(true);
    setNotice(null);
    try {
      const res = await api.promoteModel(modelId);
      setNotice({ kind: 'success', text: `Promoted ${res.name} to 100% Production Champion!` });
      onRefresh();
    } catch (err: any) {
      setNotice({ kind: 'error', text: err.message });
    } finally {
      setBusy(false);
    }
  }

  async function handleRollback(modelId: string) {
    setBusy(true);
    setNotice(null);
    try {
      const res = await api.rollbackModel(modelId);
      setNotice({ kind: 'warn', text: `Instant Rollback complete — restored Champion ${res.restored_champion.name}` });
      onRefresh();
    } catch (err: any) {
      setNotice({ kind: 'error', text: err.message });
    } finally {
      setBusy(false);
    }
  }

  async function handleSelfHeal(modelId: string) {
    setBusy(true);
    setNotice(null);
    try {
      const res = await api.selfHealModel(modelId, executionTarget, colabSessionId || null);
      setNotice({
        kind: 'success',
        text: `Self-Healing Drift Check: drift_share=${(res.drift_share * 100).toFixed(1)}% · Auto-Retrain Run=${res.retraining_run_id}`,
      });
      onRefresh();
    } catch (err: any) {
      setNotice({ kind: 'error', text: err.message });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      {notice && <div className={`alert alert-${notice.kind}`}>{notice.text}</div>}

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Launch 12-Stage End-to-End Autonomous MLOps Pipeline</h2>
          <span className="topbar-sub">
            Executes on your paired Google Colab GPU instance or exports a Drive-synced .ipynb
          </span>
        </div>

        <form onSubmit={handleLaunchPipeline}>
          <div className="form-grid">
            <div>
              <label className="field-label" htmlFor="mlops-dataset">Dataset</label>
              <select
                id="mlops-dataset"
                className="select"
                value={datasetPath}
                onChange={(e) => setDatasetPath(e.target.value)}
              >
                {datasets.map((d) => (
                  <option key={d.path} value={d.path}>
                    {d.name} ({d.rows} rows)
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="mlops-target">Target Column</label>
              <input
                id="mlops-target"
                className="input"
                value={targetCol}
                onChange={(e) => setTargetCol(e.target.value)}
                placeholder="Auto-detect"
              />
            </div>
            <div>
              <label className="field-label" htmlFor="mlops-exec-target">Execution Compute Target</label>
              <select
                id="mlops-exec-target"
                className="select"
                value={executionTarget}
                onChange={(e) => setExecutionTarget(e.target.value)}
              >
                <option value="colab_remote">User&apos;s Paired Google Colab Instance (Remote GPU)</option>
                <option value="colab_notebook">Compile &amp; Export Self-Contained Colab .ipynb</option>
                <option value="local">Local Isolated Compute Runtime</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="mlops-rollout">Rollout Strategy</label>
              <select
                id="mlops-rollout"
                className="select"
                value={rolloutStrategy}
                onChange={(e) => setRolloutStrategy(e.target.value)}
              >
                <option value="canary">Canary Rollout (Weighted Traffic Split)</option>
                <option value="shadow">Shadow Deployment (0% Customer Traffic)</option>
                <option value="direct">Direct 100% Champion Promotion</option>
              </select>
            </div>
            {executionTarget === 'colab_remote' && (
              <div>
                <label className="field-label" htmlFor="mlops-colab-sess">Colab Instance</label>
                <select
                  id="mlops-colab-sess"
                  className="select"
                  value={colabSessionId}
                  onChange={(e) => setColabSessionId(e.target.value)}
                >
                  <option value="">Auto-select connected Colab instance</option>
                  {colabSessions.map((s) => (
                    <option key={s.session_id} value={s.session_id}>
                      {s.instance_name} ({s.status} · {s.gpu_name})
                    </option>
                  ))}
                </select>
              </div>
            )}
            {rolloutStrategy === 'canary' && (
              <div>
                <label className="field-label" htmlFor="mlops-canary-weight">Canary Traffic Weight</label>
                <input
                  id="mlops-canary-weight"
                  type="number"
                  step="0.05"
                  min="0.05"
                  max="0.50"
                  className="input"
                  value={canaryWeight}
                  onChange={(e) => setCanaryWeight(Number(e.target.value))}
                />
              </div>
            )}
          </div>

          <div style={{ display: 'flex', gap: 16, alignItems: 'center', flexWrap: 'wrap' }}>
            <label style={{ fontSize: '0.84rem', display: 'inline-flex', gap: 6, alignItems: 'center' }}>
              <input type="checkbox" checked={enableStacking} onChange={(e) => setEnableStacking(e.target.checked)} />
              Stacking Meta-Ensemble
            </label>
            <label style={{ fontSize: '0.84rem', display: 'inline-flex', gap: 6, alignItems: 'center' }}>
              <input type="checkbox" checked={enableFlaml} onChange={(e) => setEnableFlaml(e.target.checked)} />
              FLAML AutoML
            </label>
            <label style={{ fontSize: '0.84rem', display: 'inline-flex', gap: 6, alignItems: 'center' }}>
              <input type="checkbox" checked={enableOptuna} onChange={(e) => setEnableOptuna(e.target.checked)} />
              Optuna Pruned HPO
            </label>
            <button id="mlops-launch-btn" type="submit" className="btn btn-primary" disabled={busy}>
              {busy ? 'Running in Background (Streaming)...' : 'Run Full Autonomous MLOps Pipeline'}
            </button>
          </div>
        </form>

        {(streaming || liveLogs.length > 0) && (
          <div style={{ marginTop: 18, paddingTop: 14, borderTop: '1px solid var(--border-subtle)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
              <div style={{ fontSize: '0.84rem', fontWeight: 600 }}>
                Live Background Stream — <span className="mono">{liveStageLabel}</span>
                {liveGpu && <span className="badge badge-info" style={{ marginLeft: 10 }}>{liveGpu}</span>}
              </div>
              <span className="mono" style={{ fontWeight: 700, color: 'var(--accent-primary)' }}>{livePct}%</span>
            </div>
            <div className="bar-track" style={{ height: 11, marginBottom: 12 }}>
              <div className="bar-fill" style={{ width: `${livePct}%` }} />
            </div>
            {liveLogs.length > 0 && (
              <div>
                <div className="field-label">Real-Time Google Colab Instance Logs (SSE)</div>
                <pre className="code-box" style={{ maxHeight: 200 }}>
                  {liveLogs.join('\n')}
                </pre>
              </div>
            )}
          </div>
        )}
      </section>

      <div className="two-col" style={{ marginTop: 18 }}>
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">MLOps Pipeline Runs ({mlopsRuns.length})</h2>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>Compute</th>
                  <th>Trigger</th>
                  <th>Quality Gate</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {mlopsRuns.map((r) => (
                  <tr
                    key={r.id}
                    className="clickable"
                    onClick={() => setSelectedRun(r)}
                    style={selectedRun?.id === r.id ? { background: 'var(--accent-primary-soft)' } : undefined}
                  >
                    <td><strong>{r.dataset_name}</strong></td>
                    <td className="mono">{r.execution_target}</td>
                    <td className="mono">{r.triggered_by}</td>
                    <td>
                      {r.quality_gate?.passed !== undefined ? (
                        <span className={`badge ${r.quality_gate.passed ? 'badge-success' : 'badge-danger'}`}>
                          {r.quality_gate.passed ? 'PASSED' : 'FAILED'}
                        </span>
                      ) : (
                        '—'
                      )}
                    </td>
                    <td>
                      <span className={`badge ${r.status === 'DEPLOYED' || r.status === 'READY_IN_COLAB' ? 'badge-success' : 'badge-warn'}`}>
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
            <h2 className="card-title">Pipeline Stage Timeline &amp; Quality Scorecard</h2>
            {selectedRun?.notebook_path && (
              <div style={{ display: 'flex', gap: 6 }}>
                <a className="btn" href={`/api/v1/mlops/runs/${selectedRun.id}/notebook.ipynb`} download>
                  Download .ipynb
                </a>
                {selectedRun.colab_launch_url && (
                  <a className="btn btn-primary" href={selectedRun.colab_launch_url} target="_blank" rel="noreferrer">
                    Open in Colab
                  </a>
                )}
              </div>
            )}
          </div>

          {!selectedRun ? (
            <p className="topbar-sub">Select or launch an Autonomous MLOps pipeline run to inspect all 12 lifecycle stages, quality gates, and champion comparisons.</p>
          ) : (
            <div>
              {selectedRun.quality_gate?.checks && (
                <div style={{ marginBottom: 16 }}>
                  <div className="field-label">Model Quality Gate Checks</div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    {selectedRun.quality_gate.checks.map((c: any) => (
                      <span key={c.name} className={`badge ${c.passed ? 'badge-success' : 'badge-danger'}`}>
                        {c.name}: {String(c.observed)} ({c.threshold})
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {selectedRun.champion_comparison?.decision && (
                <div style={{ marginBottom: 14, padding: '10px 12px', borderRadius: 8, background: 'var(--bg-canvas)', fontSize: '0.84rem' }}>
                  <strong>Champion vs. Challenger:</strong> {selectedRun.champion_comparison.decision} — {selectedRun.champion_comparison.reason}
                </div>
              )}

              <ul className="trace-list">
                {((streaming && liveStages.length > 0 ? liveStages : selectedRun.stages) || []).map((st: any) => (
                  <li className="trace-item" key={`${st.order}-${st.stage}`}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <span className="mono" style={{ fontSize: '0.78rem', fontWeight: 600 }}>
                        {st.stage}
                      </span>
                      <span className={`badge ${st.status === 'PASSED' ? 'badge-success' : st.status === 'FAILED' || st.status === 'REJECTED' ? 'badge-danger' : 'badge-warn'}`}>
                        {st.status}
                      </span>
                    </div>
                    <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: 2 }}>
                      {st.summary}
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </div>

      <div className="two-col" style={{ marginTop: 18 }}>
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Champion / Canary Fleet &amp; Instant Rollback</h2>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Stage &amp; Traffic</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m) => (
                  <tr key={m.id}>
                    <td>
                      <strong>{m.name}</strong> v{m.version}
                      <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                        {m.model_family} · {m.status}
                      </div>
                    </td>
                    <td>
                      <span className={`badge ${m.stage === 'champion' ? 'badge-success' : m.stage === 'canary' ? 'badge-info' : 'badge-neutral'}`}>
                        {m.stage} ({Math.round((m.traffic_weight ?? 1) * 100)}%)
                      </span>
                    </td>
                    <td>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                        {m.stage !== 'champion' && m.status === 'active' && (
                          <button className="btn btn-primary" onClick={() => handlePromote(m.id)} disabled={busy}>
                            Promote 100%
                          </button>
                        )}
                        {m.rollback_parent_id && m.status === 'active' && (
                          <button className="btn btn-danger" onClick={() => handleRollback(m.id)} disabled={busy}>
                            Rollback
                          </button>
                        )}
                        {m.status === 'active' && (
                          <button className="btn" onClick={() => handleSelfHeal(m.id)} disabled={busy}>
                            Self-Heal Drift
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Versioned Feature Store ({featureSets.length})</h2>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Feature Set</th>
                  <th>Version</th>
                  <th>Engineered Features</th>
                  <th>Dataset SHA-256</th>
                </tr>
              </thead>
              <tbody>
                {featureSets.slice(0, 10).map((fs) => (
                  <tr key={fs.id}>
                    <td className="mono"><strong>{fs.name}</strong></td>
                    <td className="mono">v{fs.version}</td>
                    <td className="mono">{(fs.engineered_features || []).length} engineered / {(fs.raw_columns || []).length} raw</td>
                    <td className="mono" style={{ fontSize: '0.74rem' }}>{(fs.dataset_sha256 || '').slice(0, 12)}</td>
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
