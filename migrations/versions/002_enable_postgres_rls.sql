-- PostgreSQL Row-Level Security (RLS) & pgvector Extension Migration
-- Apply on PostgreSQL 16+ production databases after base schema creation.

CREATE EXTENSION IF NOT EXISTS vector;

DO $$
DECLARE
    tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'users',
        'projects',
        'agents',
        'capability_sources',
        'capabilities',
        'connections',
        'executions',
        'policies',
        'approvals',
        'audit_logs',
        'workflows',
        'workflow_runs',
        'memory_entries',
        'billing_records',
        'automl_runs',
        'deployed_models',
        'drift_reports',
        'google_oauth_sessions',
        'colab_sessions',
        'colab_jobs',
        'feature_sets',
        'mlops_pipeline_runs'
    ]
    LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY;', tbl);
        EXECUTE format(
            'DROP POLICY IF EXISTS tenant_isolation_%I ON %I;',
            tbl, tbl
        );
        EXECUTE format(
            'CREATE POLICY tenant_isolation_%I ON %I USING (tenant_id = current_setting(''app.current_tenant_id'', true));',
            tbl, tbl
        );
    END LOOP;
END $$;
