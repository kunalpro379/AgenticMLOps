export type ActorRole = 'engineer' | 'approver' | 'admin' | 'agent' | 'viewer';

export interface ApiHeadersConfig {
  role: ActorRole;
  actorId: string;
}

let currentConfig: ApiHeadersConfig = {
  role: 'engineer',
  actorId: 'rohan@enterprise.io',
};

export function setApiContext(cfg: ApiHeadersConfig) {
  currentConfig = cfg;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {
    'X-Actor-Role': currentConfig.role,
    'X-Actor-ID': currentConfig.actorId,
    ...(init?.headers as Record<string, string> | undefined),
  };
  if (init?.body && !(init.body instanceof FormData) && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json';
  }
  const resp = await fetch(`/api/v1${path}`, { ...init, headers });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const msg = data?.error?.message || data?.detail || `Request failed (${resp.status})`;
    throw new Error(msg);
  }
  return data as T;
}

export const api = {
  health: () => request<{ status: string; service: string; version: string }>('/health'),
  metrics: () => request<any>('/observability/metrics'),
  listCapabilities: () => request<{ count: number; capabilities: any[] }>('/capabilities'),
  discover: (query: string, category?: string) =>
    request<{ query: string; count: number; results: any[] }>('/discovery/search', {
      method: 'POST',
      body: JSON.stringify({ query, category: category || null, top_k: 12, include_full_schema: true }),
    }),
  executeCapability: (capability: string, inputs: Record<string, any>) =>
    request<any>('/executions', {
      method: 'POST',
      body: JSON.stringify({ capability, inputs, sync: true }),
    }),
  listExecutions: () => request<{ count: number; executions: any[] }>('/executions?limit=30'),
  listDatasets: () => request<{ datasets: any[] }>('/automl/datasets'),
  uploadDataset: (file: File) => {
    const form = new FormData();
    form.append('file', file);
    return request<any>('/automl/datasets/upload', { method: 'POST', body: form });
  },
  launchAutoMLRun: (payload: {
    dataset_path: string;
    target_column?: string | null;
    problem_type?: string | null;
    time_budget_seconds: number;
    optuna_trials: number;
    enable_flaml: boolean;
    enable_optuna: boolean;
    auto_deploy: boolean;
  }) =>
    request<any>('/automl/runs', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  listAutoMLRuns: () => request<{ count: number; runs: any[] }>('/automl/runs'),
  deployAutoMLRun: (runId: string, modelName?: string) =>
    request<any>(`/automl/runs/${runId}/deploy`, {
      method: 'POST',
      body: JSON.stringify({ model_name: modelName || null }),
    }),
  listModels: () => request<{ count: number; models: any[] }>('/models'),
  predictModel: (modelId: string, records: Record<string, any>[]) =>
    request<any>(`/models/${modelId}/predict`, {
      method: 'POST',
      body: JSON.stringify({ records }),
    }),
  monitorDrift: (modelId: string, payload: { simulate_drift: boolean; auto_retrain: boolean; current_records?: any[] }) =>
    request<any>(`/models/${modelId}/monitor/drift`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  listDriftReports: (modelId: string) => request<{ count: number; reports: any[] }>(`/models/${modelId}/drift-reports`),
  listWorkflows: () => request<{ count: number; workflows: any[] }>('/workflows'),
  listApprovals: () => request<{ count: number; approvals: any[] }>('/approvals'),
  decideApproval: (approvalId: string, decision: 'approved' | 'rejected', reason: string) =>
    request<any>(`/approvals/${approvalId}/decision`, {
      method: 'POST',
      body: JSON.stringify({ decision, reason }),
    }),
  listPolicies: () => request<{ policies: any[] }>('/policies'),
  listAuditLogs: () => request<{ count: number; audit_logs: any[] }>('/audit-logs?limit=50'),
  listKnowledge: () => request<{ knowledge: any[] }>('/memory/knowledge'),

  // Google OAuth 2.0
  getGoogleLoginUrl: () => request<{ oauth_configured: boolean; authorization_url: string; state: string }>('/auth/google/login'),
  getGoogleSession: () => request<{ connected: boolean; oauth_configured: boolean; session: any | null }>('/auth/google/session'),
  connectGoogleLocal: (email: string, name: string, accessToken?: string) =>
    request<any>('/auth/google/connect-local', {
      method: 'POST',
      body: JSON.stringify({ email, name, access_token: accessToken || null }),
    }),
  googleLogout: () => request<any>('/auth/google/logout', { method: 'POST' }),

  // Google Colab Compute Fleet
  createColabSession: (payload: { instance_name: string; accelerator_type: string; control_plane_url?: string }) =>
    request<any>('/colab/sessions', { method: 'POST', body: JSON.stringify(payload) }),
  listColabSessions: () => request<{ count: number; sessions: any[] }>('/colab/sessions'),
  listColabJobs: () => request<{ count: number; jobs: any[] }>('/colab/jobs'),
  startSimulatedColabWorker: (sessionId: string, pairToken: string, gpuName = 'Tesla T4 (Colab GPU)') =>
    request<any>(`/colab/sessions/${sessionId}/simulate-worker`, {
      method: 'POST',
      body: JSON.stringify({ pair_token: pairToken, gpu_name: gpuName, gpu_memory_gb: 15.0 }),
    }),

  // 12-Stage Autonomous MLOps Pipeline, Feature Store & Canary/Rollback
  launchMLOpsRun: (payload: {
    dataset_path: string;
    target_column?: string | null;
    execution_target: string;
    colab_session_id?: string | null;
    rollout_strategy: string;
    canary_weight: number;
    time_budget_seconds: number;
    optuna_trials: number;
    enable_flaml: boolean;
    enable_optuna: boolean;
    enable_stacking: boolean;
    auto_deploy: boolean;
    async_mode?: boolean;
  }) => request<any>('/mlops/runs', { method: 'POST', body: JSON.stringify(payload) }),
  listMLOpsRuns: () => request<{ count: number; runs: any[] }>('/mlops/runs'),
  listFeatureSets: () => request<{ count: number; feature_sets: any[] }>('/mlops/feature-sets'),
  promoteModel: (modelId: string) => request<any>(`/mlops/models/${modelId}/promote`, { method: 'POST' }),
  rollbackModel: (modelId: string) => request<any>(`/mlops/models/${modelId}/rollback`, { method: 'POST' }),
  selfHealModel: (modelId: string, executionTarget: string, colabSessionId?: string | null) =>
    request<any>(`/mlops/models/${modelId}/self-heal`, {
      method: 'POST',
      body: JSON.stringify({
        simulate_drift: true,
        execution_target: executionTarget,
        colab_session_id: colabSessionId || null,
        rollout_strategy: 'canary',
      }),
    }),
};
