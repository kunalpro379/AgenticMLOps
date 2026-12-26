import React, { useState } from 'react';
import { api } from '../api/client';

interface Props {
  capabilities: any[];
  onRefresh: () => void;
}

export const CapabilityExplorer: React.FC<Props> = ({ capabilities, onRefresh }) => {
  const [query, setQuery] = useState('');
  const [results, setResults] = useState<any[] | null>(null);
  const [selected, setSelected] = useState<any | null>(null);
  const [execInput, setExecInput] = useState('{}');
  const [execResult, setExecResult] = useState<any | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const displayed = results ?? capabilities;

  async function handleSearch(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const res = await api.discover(query);
      setResults(res.results);
      if (res.results.length > 0) {
        setSelected(res.results[0]);
      }
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleExecute() {
    if (!selected) return;
    setError(null);
    setExecResult(null);
    setLoading(true);
    try {
      const parsed = JSON.parse(execInput);
      const res = await api.executeCapability(selected.name, parsed);
      setExecResult(res);
      onRefresh();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Hybrid Semantic & Permission-Filtered Discovery</h2>
          <span className="topbar-sub">
            Deferred loading — strictly filtered by RBAC/ABAC before ranking
          </span>
        </div>
        <form onSubmit={handleSearch} style={{ display: 'flex', gap: 10 }}>
          <input
            id="discovery-query-input"
            className="input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Describe what the agent needs (e.g., 'optuna hyperparameter tuning pruning', 'pandera data validation', 'evidently drift')..."
          />
          <button id="discovery-search-btn" type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? 'Searching...' : 'Discover'}
          </button>
          {results !== null && (
            <button
              type="button"
              className="btn"
              onClick={() => {
                setQuery('');
                setResults(null);
              }}
            >
              Reset
            </button>
          )}
        </form>
        {error && <div className="alert alert-error" style={{ marginTop: 12 }}>{error}</div>}
      </section>

      <div className="two-col" style={{ marginTop: 18 }}>
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">
              {results !== null ? `Ranked Discovery Matches (${displayed.length})` : `Registry Catalog (${displayed.length})`}
            </h2>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Capability</th>
                  <th>Category</th>
                  <th>Source / Runtime</th>
                  {results !== null && <th>Score</th>}
                </tr>
              </thead>
              <tbody>
                {displayed.map((cap) => (
                  <tr
                    key={cap.id}
                    className="clickable"
                    onClick={() => {
                      setSelected(cap);
                      setExecResult(null);
                    }}
                    style={selected?.id === cap.id ? { background: 'var(--accent-primary-soft)' } : undefined}
                  >
                    <td>
                      <div className="mono" style={{ fontWeight: 600 }}>{cap.name}</div>
                      <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                        v{cap.version} {cap.requires_approval ? '· Approval Gated' : ''}
                      </div>
                    </td>
                    <td className="mono" style={{ fontSize: '0.78rem' }}>{cap.category}</td>
                    <td>
                      <span className="badge badge-neutral">{cap.source}</span>
                    </td>
                    {results !== null && (
                      <td className="mono" style={{ fontWeight: 600, color: 'var(--accent-primary)' }}>
                        {cap.discovery_score?.toFixed(3)}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Signed Manifest Inspector & Direct Executor</h2>
          </div>
          {!selected ? (
            <p className="topbar-sub">Select a capability from the table to inspect its signed SHA-256 manifest and execute it.</p>
          ) : (
            <div>
              <div style={{ marginBottom: 12 }}>
                <div className="mono" style={{ fontWeight: 700, fontSize: '0.96rem' }}>
                  {selected.name}@{selected.version}
                </div>
                <p style={{ margin: '4px 0 8px', fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
                  {selected.description}
                </p>
                <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                  SHA-256: {selected.manifest_sha256}
                </div>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 8 }}>
                  {(selected.permissions || []).map((p: string) => (
                    <span key={p} className="badge badge-info">{p}</span>
                  ))}
                </div>
              </div>

              <div className="field-label">Input JSON Payload</div>
              <textarea
                id="capability-exec-input"
                className="textarea"
                rows={4}
                value={execInput}
                onChange={(e) => setExecInput(e.target.value)}
              />
              <div style={{ marginTop: 10, marginBottom: 14 }}>
                <button
                  id="capability-exec-btn"
                  className="btn btn-primary"
                  onClick={handleExecute}
                  disabled={loading}
                >
                  Execute via Control Plane
                </button>
              </div>

              {execResult && (
                <div style={{ marginBottom: 14 }}>
                  <div className="field-label">Normalized ExecutionResult</div>
                  <pre className="code-box">{JSON.stringify(execResult, null, 2)}</pre>
                </div>
              )}

              <div className="field-label">Immutable Manifest Contract</div>
              <pre className="code-box">{JSON.stringify(selected.manifest || selected, null, 2)}</pre>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
