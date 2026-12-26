"""Command-line interface for running Autonomous AutoML Agent experiments."""

from __future__ import annotations

import argparse
import json

from automl.agent.orchestrator import AutonomousAutoMLAgent
from automl.ingestion.loader import ensure_sample_datasets
from core.domain.models import ActorContext, ActorRole
from infrastructure.database.session import get_db_manager


def main() -> int:
    parser = argparse.ArgumentParser(description="Capability OS Autonomous AutoML Agent CLI")
    parser.add_argument("--dataset", required=False, help="Path to CSV/Parquet/JSON dataset (defaults to sample customer_churn)")
    parser.add_argument("--target", default=None, help="Target column name (auto-detected if omitted)")
    parser.add_argument("--problem-type", default=None, help="Optional problem type override")
    parser.add_argument("--time-budget", type=int, default=15, help="AutoML time budget in seconds")
    parser.add_argument("--optuna-trials", type=int, default=6, help="Number of Optuna HPO trials")
    parser.add_argument("--auto-deploy", action="store_true", help="Deploy model after run (admin role)")
    args = parser.parse_args()

    samples = ensure_sample_datasets()
    dataset_path = args.dataset or samples["customer_churn"]

    db_mgr = get_db_manager()
    tenant_id, project_id = db_mgr.bootstrap_default_tenant()
    actor = ActorContext(
        tenant_id=tenant_id,
        project_id=project_id,
        actor_id="cli-automl-operator",
        actor_role=ActorRole.ADMIN if args.auto_deploy else ActorRole.ENGINEER,
    )

    with db_mgr.session() as db:
        result = AutonomousAutoMLAgent().run(
            db=db,
            actor=actor,
            dataset_path=dataset_path,
            target_column=args.target,
            problem_type=args.problem_type,
            time_budget_seconds=args.time_budget,
            optuna_trials=args.optuna_trials,
            auto_deploy=args.auto_deploy,
        )
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
