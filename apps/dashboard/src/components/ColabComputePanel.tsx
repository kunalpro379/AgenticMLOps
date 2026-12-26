import React, { useState } from 'react';
import { api } from '../api/client';

interface Props {
  googleAuth: { connected: boolean; oauth_configured: boolean; session: any | null };
  colabSessions: any[];
  colabJobs: any[];
  onRefresh: () => void;
}

export const ColabComputePanel: React.FC<Props> = ({
  googleAuth,
  colabSessions,
  colabJobs,
  onRefresh,
}) => {
  const [email, setEmail] = useState('ml-engineer@gmail.com');
  const [name, setName] = useState('ML Engineer');
  const [accessToken, setAccessToken] = useState('');
  const [instanceName, setInstanceName] = useState('colab-t4-primary');
  const [accelerator, setAccelerator] = useState('GPU');
  const [controlPlaneUrl, setControlPlaneUrl] = useState(window.location.origin);

  const [createdSession, setCreatedSession] = useState<any | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ kind: 'success' | 'warn' | 'error'; text: string } | null>(null);

  async function handleGoogleOAuthRedirect() {
    setBusy(true);
    setNotice(null);
    try {
      const res = await api.getGoogleLoginUrl();
      if (res.oauth_configured) {
        window.open(res.authorization_url, '_blank', 'noopener,noreferrer');
        setNotice({ kind: 'success', text: 'Opened Google OAuth 2.0 consent flow in a new tab.' });
      } else {
        setNotice({
          kind: 'warn',
          text: 'Server Google OAuth client credentials (CAPABILITY_OS_GOOGLE_CLIENT_ID/SECRET) are not set yet. Connect your Google account below in Local/BYO-Token mode.',
        });
      }
    } catch (err: any) {
      setNotice({ kind: 'error', text: err.message });
    } finally {
      setBusy(false);
    }
  }

  async function handleConnectLocalGoogle(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setNotice(null);
    try {
      const sess = await api.connectGoogleLocal(email, name, accessToken.trim() || undefined);
      setNotice({ kind: 'success', text: `Connected Google Account: ${sess.email} (${sess.auth_mode})` });
      onRefresh();
    } catch (err: any) {
      setNotice({ kind: 'error', text: err.message });
    } finally {
      setBusy(false);
    }
  }

  async function handleDisconnectGoogle() {
    setBusy(true);
    try {
      await api.googleLogout();
      setNotice({ kind: 'success', text: 'Disconnected Google session.' });
      onRefresh();
    } catch (err: any) {
      setNotice({ kind: 'error', text: err.message });
    } finally {
      setBusy(false);
    }
  }

  async function handleCreateColabSession(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setNotice(null);
    try {
      const created = await api.createColabSession({
        instance_name: instanceName,
        accelerator_type: accelerator,
        control_plane_url: controlPlaneUrl,
      });
      setCreatedSession(created);
      setNotice({
        kind: 'success',
        text: `Colab session '${created.instance_name}' created! Download or open its bootstrap notebook in Google Colab to pair your GPU instance.`,
      });
      onRefresh();
    } catch (err: any) {
      setNotice({ kind: 'error', text: err.message });
    } finally {
      setBusy(false);
    }
  }

  async function handleSimulateWorker() {
    if (!createdSession?.session_id || !createdSession?.pair_token) return;
    setBusy(true);
    setNotice(null);
    try {
      const res = await api.startSimulatedColabWorker(
        createdSession.session_id,
        createdSession.pair_token,
        accelerator === 'GPU' ? 'Tesla T4 (Colab GPU Runtime)' : 'Colab High-RAM CPU'
      );
      setNotice({
        kind: 'success',
        text: `Colab Worker connected live (${res.session.gpu_name}) and actively polling for Autonomous MLOps jobs!`,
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

      <div className="two-col">
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">1. Google Account & Drive Binding</h2>
            <span className={`badge ${googleAuth.connected ? 'badge-success' : 'badge-warn'}`}>
              {googleAuth.connected ? 'Google Connected' : 'Not Signed In'}
            </span>
          </div>

          {googleAuth.connected && googleAuth.session ? (
            <div>
              <div style={{ marginBottom: 14 }}>
                <div style={{ fontWeight: 600 }}>{googleAuth.session.name}</div>
                <div className="mono" style={{ fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
                  {googleAuth.session.email}
                </div>
                <div style={{ display: 'flex', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
                  <span className="badge badge-info">Mode: {googleAuth.session.auth_mode}</span>
                  <span className="badge badge-neutral">
                    Drive Sync: {googleAuth.session.has_drive_token ? 'Live OAuth Token' : 'Local Export Ready'}
                  </span>
                </div>
              </div>
              <button className="btn btn-danger" onClick={handleDisconnectGoogle} disabled={busy}>
                Sign Out Google Account
              </button>
            </div>
          ) : (
            <div>
              <p className="topbar-sub" style={{ marginTop: 0 }}>
                Sign in with your Google account so Capability OS syncs executable MLOps notebooks to your Google Drive and dispatches training runs directly into your own Google Colab instances.
              </p>
              <div style={{ marginBottom: 14 }}>
                <button
                  id="google-oauth-signin-btn"
                  className="btn btn-primary"
                  onClick={handleGoogleOAuthRedirect}
                  disabled={busy}
                >
                  Sign in with Google (OAuth 2.0 + PKCE)
                </button>
              </div>
              <form onSubmit={handleConnectLocalGoogle}>
                <div className="form-grid">
                  <div>
                    <label className="field-label" htmlFor="google-email-input">Google Email</label>
                    <input
                      id="google-email-input"
                      className="input"
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                      required
                    />
                  </div>
                  <div>
                    <label className="field-label" htmlFor="google-name-input">Display Name</label>
                    <input
                      id="google-name-input"
                      className="input"
                      value={name}
                      onChange={(e) => setName(e.target.value)}
                    />
                  </div>
                </div>
                <div style={{ marginBottom: 12 }}>
                  <label className="field-label" htmlFor="google-token-input">
                    Optional Google Drive OAuth Access Token (for live 1-click Drive upload)
                  </label>
                  <input
                    id="google-token-input"
                    type="password"
                    className="input"
                    value={accessToken}
                    onChange={(e) => setAccessToken(e.target.value)}
                    placeholder="Leave blank for local .ipynb export mode"
                  />
                </div>
                <button id="google-connect-local-btn" type="submit" className="btn" disabled={busy}>
                  Connect Google Workspace Profile
                </button>
              </form>
            </div>
          )}
        </section>

        <section className="card">
          <div className="card-header">
            <h2 className="card-title">2. Pair a Google Colab Instance</h2>
          </div>
          <form onSubmit={handleCreateColabSession}>
            <div className="form-grid">
              <div>
                <label className="field-label" htmlFor="colab-instance-name">Instance Name</label>
                <input
                  id="colab-instance-name"
                  className="input"
                  value={instanceName}
                  onChange={(e) => setInstanceName(e.target.value)}
                  required
                />
              </div>
              <div>
                <label className="field-label" htmlFor="colab-accel-select">Accelerator</label>
                <select
                  id="colab-accel-select"
                  className="select"
                  value={accelerator}
                  onChange={(e) => setAccelerator(e.target.value)}
                >
                  <option value="GPU">GPU (Tesla T4 / L4 / A100)</option>
                  <option value="CPU">High-RAM CPU</option>
                  <option value="TPU">Google TPU</option>
                </select>
              </div>
            </div>
            <div style={{ marginBottom: 12 }}>
              <label className="field-label" htmlFor="colab-cp-url">Control Plane URL (reachable by your Colab VM)</label>
              <input
                id="colab-cp-url"
                className="input mono"
                value={controlPlaneUrl}
                onChange={(e) => setControlPlaneUrl(e.target.value)}
              />
            </div>
            <button id="colab-create-session-btn" type="submit" className="btn btn-primary" disabled={busy}>
              Generate Colab Pair Token & Bootstrap Notebook
            </button>
          </form>

          {createdSession && (
            <div style={{ marginTop: 16, paddingTop: 14, borderTop: '1px solid var(--border-subtle)' }}>
              <div className="field-label">Paired Session Ready — Run in Google Colab</div>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 10 }}>
                <a
                  className="btn btn-primary"
                  href={`/api/v1/colab/sessions/${createdSession.session_id}/bootstrap.ipynb`}
                  download
                >
                  Download Colab Worker (.ipynb)
                </a>
                {createdSession.colab_launch_url && (
                  <a
                    className="btn"
                    href={createdSession.colab_launch_url}
                    target="_blank"
                    rel="noreferrer"
                  >
                    Open Google Colab
                  </a>
                )}
                <button
                  id="colab-simulate-worker-btn"
                  className="btn"
                  onClick={handleSimulateWorker}
                  disabled={busy}
                >
                  Connect Local Colab Simulator Worker
                </button>
              </div>
              <pre className="code-box">
{`SESSION_ID: ${createdSession.session_id}
PAIR_TOKEN: ${createdSession.pair_token}
${createdSession.colab_bootstrap_snippet}`}
              </pre>
            </div>
          )}
        </section>
      </div>

      <section className="card" style={{ marginTop: 18 }}>
        <div className="card-header">
          <h2 className="card-title">Connected Google Colab Fleet ({colabSessions.length})</h2>
        </div>
        {colabSessions.length === 0 ? (
          <p className="topbar-sub">No Colab instances paired yet. Generate a Colab bootstrap notebook above to attach your GPU runtime.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Instance</th>
                  <th>Google User</th>
                  <th>Hardware / GPU</th>
                  <th>Status</th>
                  <th>Bootstrap Notebook</th>
                </tr>
              </thead>
              <tbody>
                {colabSessions.map((s) => (
                  <tr key={s.session_id}>
                    <td>
                      <strong className="mono">{s.instance_name}</strong>
                      <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                        {s.session_id.slice(0, 12)}
                      </div>
                    </td>
                    <td>{s.user_email}</td>
                    <td className="mono">
                      {s.gpu_name} · {s.gpu_memory_gb}GB VRAM · {s.ram_gb}GB RAM
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          s.status === 'connected'
                            ? 'badge-success'
                            : s.status === 'busy'
                            ? 'badge-info'
                            : 'badge-warn'
                        }`}
                      >
                        {s.status}
                      </span>
                    </td>
                    <td>
                      <a
                        className="btn"
                        href={`/api/v1/colab/sessions/${s.session_id}/bootstrap.ipynb`}
                        download
                      >
                        Download .ipynb
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {colabJobs.length > 0 && (
        <section className="card" style={{ marginTop: 18 }}>
          <div className="card-header">
            <h2 className="card-title">Remote Colab Compute Jobs ({colabJobs.length})</h2>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Job ID</th>
                  <th>Type</th>
                  <th>Progress</th>
                  <th>Status</th>
                  <th>Logs</th>
                </tr>
              </thead>
              <tbody>
                {colabJobs.slice(0, 10).map((j) => (
                  <tr key={j.job_id}>
                    <td className="mono">{j.job_id.slice(0, 10)}</td>
                    <td className="mono">{j.job_type}</td>
                    <td className="mono">{j.progress_pct}%</td>
                    <td>
                      <span className={`badge ${j.status === 'SUCCEEDED' ? 'badge-success' : j.status === 'FAILED' ? 'badge-danger' : 'badge-info'}`}>
                        {j.status}
                      </span>
                    </td>
                    <td style={{ maxWidth: 420, fontSize: '0.76rem' }} className="mono">
                      {(j.logs || '').split('\n').slice(-1)[0] || '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
};
