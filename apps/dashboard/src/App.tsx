import { useCallback, useEffect, useState } from 'react';
import { api, setApiContext, type ActorRole } from './api/client';
import { AutoMLStudio } from './components/AutoMLStudio';
import { AutonomousMLOpsPanel } from './components/AutonomousMLOpsPanel';
import { CapabilityExplorer } from './components/CapabilityExplorer';
import { ColabComputePanel } from './components/ColabComputePanel';
import { GovernancePanel } from './components/GovernancePanel';
import { ModelsDriftPanel } from './components/ModelsDriftPanel';
import { OverviewPanel } from './components/OverviewPanel';

type Tab = 'overview' | 'colab' | 'mlops' | 'capabilities' | 'automl' | 'models' | 'governance';

const TAB_TITLES: Record<Tab, { title: string; subtitle: string }> = {
  overview: {
    title: 'Control Plane Overview',
    subtitle: 'Universal Agent Capability Platform & Autonomous MLOps telemetry',
  },
  colab: {
    title: 'Google Login & Colab Compute Fleet',
    subtitle: 'Bind your Google account, sync Drive notebooks, and run full pipelines on your Google Colab GPUs',
  },
  mlops: {
    title: 'Autonomous 12-Stage MLOps Pipeline',
    subtitle: 'Feature Store, Colab GPU training, Stacking Ensembles, Quality Gates, Champion-vs-Challenger & Canary Rollout',
  },
  capabilities: {
    title: 'Capability Registry & Hybrid Discovery',
    subtitle: 'Dynamic deferred discovery across Python, Colab, MCP, OpenAPI, CLI & Internal sources',
  },
  automl: {
    title: 'Autonomous AutoML Studio',
    subtitle: 'LangGraph agent over FLAML, Optuna, XGBoost, LightGBM, CatBoost, SHAP, MLflow & DVC',
  },
  models: {
    title: 'Model Serving & Evidently Drift Monitor',
    subtitle: 'Live REST/batch prediction endpoints with automated drift-triggered retraining',
  },
  governance: {
    title: 'Governance, Approvals & Audit Trail',
    subtitle: 'RBAC/ABAC security policies, human approval gates, workflows & immutable audit logs',
  },
};

export function App() {
  const [tab, setTab] = useState<Tab>('overview');
  const [role, setRole] = useState<ActorRole>('admin');
  const [statusError, setStatusError] = useState<string | null>(null);

  const [metrics, setMetrics] = useState<any>(null);
  const [capabilities, setCapabilities] = useState<any[]>([]);
  const [datasets, setDatasets] = useState<any[]>([]);
  const [automlRuns, setAutomlRuns] = useState<any[]>([]);
  const [mlopsRuns, setMlopsRuns] = useState<any[]>([]);
  const [models, setModels] = useState<any[]>([]);
  const [approvals, setApprovals] = useState<any[]>([]);
  const [policies, setPolicies] = useState<any[]>([]);
  const [workflows, setWorkflows] = useState<any[]>([]);
  const [auditLogs, setAuditLogs] = useState<any[]>([]);
  const [knowledge, setKnowledge] = useState<any[]>([]);
  const [googleAuth, setGoogleAuth] = useState<{ connected: boolean; oauth_configured: boolean; session: any | null }>({
    connected: false,
    oauth_configured: false,
    session: null,
  });
  const [colabSessions, setColabSessions] = useState<any[]>([]);
  const [colabJobs, setColabJobs] = useState<any[]>([]);
  const [featureSets, setFeatureSets] = useState<any[]>([]);

  const loadAll = useCallback(async () => {
    setStatusError(null);
    try {
      const [m, caps, ds, runs, mdls, apps, pols, wfs, logs, know, gauth, csess, cjobs, mruns, fsets] = await Promise.all([
        api.metrics(),
        api.listCapabilities(),
        api.listDatasets(),
        api.listAutoMLRuns(),
        api.listModels(),
        api.listApprovals(),
        api.listPolicies(),
        api.listWorkflows(),
        api.listAuditLogs(),
        api.listKnowledge(),
        api.getGoogleSession(),
        api.listColabSessions(),
        api.listColabJobs(),
        api.listMLOpsRuns(),
        api.listFeatureSets(),
      ]);
      setMetrics(m);
      setCapabilities(caps.capabilities || []);
      setDatasets(ds.datasets || []);
      setAutomlRuns(runs.runs || []);
      setModels(mdls.models || []);
      setApprovals(apps.approvals || []);
      setPolicies(pols.policies || []);
      setWorkflows(wfs.workflows || []);
      setAuditLogs(logs.audit_logs || []);
      setKnowledge(know.knowledge || []);
      setGoogleAuth(gauth);
      setColabSessions(csess.sessions || []);
      setColabJobs(cjobs.jobs || []);
      setMlopsRuns(mruns.runs || []);
      setFeatureSets(fsets.feature_sets || []);
    } catch (err: any) {
      setStatusError(`Control Plane API unreachable or returned error: ${err.message}`);
    }
  }, []);

  useEffect(() => {
    setApiContext({ role, actorId: `${role}@enterprise.io` });
    loadAll();
  }, [role, loadAll]);

  const pendingApprovals = approvals.filter((a) => a.status === 'pending').length;
  const connectedColabs = colabSessions.filter((s) => s.status === 'connected' || s.status === 'busy').length;

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Primary navigation">
        <div className="brand">
          <div className="brand-mark">
            <span className="brand-square">OS</span>
            <span>Capability OS</span>
          </div>
          <div className="brand-sub">UACP + Autonomous MLOps</div>
        </div>

        <div className="nav-group-label">Control Plane</div>
        <button id="nav-overview" className={`nav-btn ${tab === 'overview' ? 'active' : ''}`} onClick={() => setTab('overview')}>
          <span>Overview</span>
        </button>
        <button id="nav-capabilities" className={`nav-btn ${tab === 'capabilities' ? 'active' : ''}`} onClick={() => setTab('capabilities')}>
          <span>Capability Registry</span>
          <span className="nav-badge">{capabilities.length}</span>
        </button>

        <div className="nav-group-label">Google Colab &amp; MLOps</div>
        <button id="nav-colab" className={`nav-btn ${tab === 'colab' ? 'active' : ''}`} onClick={() => setTab('colab')}>
          <span>Colab Compute</span>
          <span className="nav-badge">{connectedColabs}/{colabSessions.length}</span>
        </button>
        <button id="nav-mlops" className={`nav-btn ${tab === 'mlops' ? 'active' : ''}`} onClick={() => setTab('mlops')}>
          <span>Autonomous MLOps</span>
          <span className="nav-badge">{mlopsRuns.length}</span>
        </button>
        <button id="nav-automl" className={`nav-btn ${tab === 'automl' ? 'active' : ''}`} onClick={() => setTab('automl')}>
          <span>AutoML Studio</span>
          <span className="nav-badge">{automlRuns.length}</span>
        </button>
        <button id="nav-models" className={`nav-btn ${tab === 'models' ? 'active' : ''}`} onClick={() => setTab('models')}>
          <span>Models &amp; Drift</span>
          <span className="nav-badge">{models.length}</span>
        </button>

        <div className="nav-group-label">Enterprise Trust</div>
        <button id="nav-governance" className={`nav-btn ${tab === 'governance' ? 'active' : ''}`} onClick={() => setTab('governance')}>
          <span>Governance &amp; Audit</span>
          {pendingApprovals > 0 && <span className="nav-badge">{pendingApprovals}</span>}
        </button>

        <div className="sidebar-footer">
          <div>Control Plane v1.0.0</div>
          <div className="mono" style={{ marginTop: 2 }}>Colab · LangGraph · MLflow</div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div>
            <h1>{TAB_TITLES[tab].title}</h1>
            <div className="topbar-sub">{TAB_TITLES[tab].subtitle}</div>
          </div>
          <div className="topbar-controls">
            <button
              id="topbar-google-status"
              className="btn"
              onClick={() => setTab('colab')}
              title="Manage Google account and Colab compute instances"
            >
              {googleAuth.connected && googleAuth.session
                ? `Google: ${googleAuth.session.email}`
                : 'Sign in with Google'}
            </button>
            <label htmlFor="actor-role-select" style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
              RBAC Role:
            </label>
            <select
              id="actor-role-select"
              className="select"
              style={{ width: 132 }}
              value={role}
              onChange={(e) => setRole(e.target.value as ActorRole)}
            >
              <option value="admin">Admin</option>
              <option value="engineer">Engineer</option>
              <option value="approver">Approver</option>
              <option value="agent">Agent</option>
              <option value="viewer">Viewer</option>
            </select>
            <button id="global-refresh-btn" className="btn" onClick={loadAll}>
              Refresh
            </button>
          </div>
        </header>

        <main className="content">
          {statusError && <div className="alert alert-error">{statusError}</div>}

          {tab === 'overview' && (
            <OverviewPanel
              metrics={metrics}
              capabilitiesCount={capabilities.length}
              modelsCount={models.length}
              pendingApprovalsCount={pendingApprovals}
              automlRuns={automlRuns}
              auditLogs={auditLogs}
              knowledge={knowledge}
            />
          )}
          {tab === 'colab' && (
            <ColabComputePanel
              googleAuth={googleAuth}
              colabSessions={colabSessions}
              colabJobs={colabJobs}
              onRefresh={loadAll}
            />
          )}
          {tab === 'mlops' && (
            <AutonomousMLOpsPanel
              datasets={datasets}
              colabSessions={colabSessions}
              mlopsRuns={mlopsRuns}
              models={models}
              featureSets={featureSets}
              onRefresh={loadAll}
            />
          )}
          {tab === 'capabilities' && (
            <CapabilityExplorer capabilities={capabilities} onRefresh={loadAll} />
          )}
          {tab === 'automl' && (
            <AutoMLStudio datasets={datasets} runs={automlRuns} onRefresh={loadAll} />
          )}
          {tab === 'models' && <ModelsDriftPanel models={models} onRefresh={loadAll} />}
          {tab === 'governance' && (
            <GovernancePanel
              approvals={approvals}
              policies={policies}
              workflows={workflows}
              auditLogs={auditLogs}
              onRefresh={loadAll}
            />
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
