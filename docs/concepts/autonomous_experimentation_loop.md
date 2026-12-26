# Concept: The Autonomous ML Experimentation Loop

**Document ID:** CON-UACP-003  
**Version:** 1.0

---

## 1. Beyond AutoML Wrappers: Autonomous Scientific Experimentation

An AutoML library runs a hyperparameter sweep over a predefined search space. An **Autonomous AutoML Agent** behaves like a senior ML engineer operating through disciplined scientific hypotheses:

1. **Never implement ML algorithms inside the LLM prompt.** Instead, dynamically discover and invoke verified ML capabilities registered in Capability OS.
2. **Never blindly train on garbage data.** Gate every run with an explicit **Information Sufficiency & Leakage Check**.
3. **Never touch the holdout test set during model selection.** Keep a strict stratified/temporal holdout test partition sealed until a single winning candidate is ready for final verification.
4. **Iterate with memory and compute discipline.** Read prior experiment metrics from MLflow, diagnose concrete weaknesses (underfitting, overfitting, class imbalance, high-variance features), propose targeted interventions (feature engineering, Optuna HPO, FLAML budget reallocation), and stop when marginal improvement falls below threshold or compute budget is reached.

---

## 2. State Machine of the Autonomous ML Orchestrator (LangGraph)

```mermaid
stateDiagram-v2
    [*] --> IngestAndProfile
    IngestAndProfile --> SufficiencyGate
    SufficiencyGate --> RejectedInsufficientData: No learnable signal / severe leakage
    SufficiencyGate --> ValidateAndPreprocess: Signal verified
    ValidateAndPreprocess --> DiscoverCapabilities
    DiscoverCapabilities --> BaselineExperiments
    BaselineExperiments --> DiagnoseAndPlan
    DiagnoseAndPlan --> FeatureEngineeringRound: Feature signal gap detected
    FeatureEngineeringRound --> HyperparameterTuning
    DiagnoseAndPlan --> HyperparameterTuning: Strong baseline, tune top families
    HyperparameterTuning --> CheckConvergence
    CheckConvergence --> DiagnoseAndPlan: Budget remaining & gain > epsilon
    CheckConvergence --> HoldoutEvaluationAndSHAP: Converged or budget reached
    HoldoutEvaluationAndSHAP --> RegisterMLflowAndDVC
    RegisterMLflowAndDVC --> ApprovalGate
    ApprovalGate --> DeployServingAPI: Approved
    ApprovalGate --> CompletedAwaitingApproval: Pending manual approval
    DeployServingAPI --> MonitorDrift
    MonitorDrift --> IngestAndProfile: Drift > threshold (Auto-Retrain)
    MonitorDrift --> [*]
    RejectedInsufficientData --> [*]
    CompletedAwaitingApproval --> [*]
```

---

## 3. Unified `ModelAdapter` Contract

FLAML excels at fast cost-frugal tabular search, Optuna excels at bespoke pruned HPO spaces, CatBoost shines on high-cardinality categoricals, XGBoost/LightGBM lead on structured numeric interactions, and Scikit-learn provides interpretable linear/tree baselines, clustering, and anomaly detection.

All trainers implement one unified `ModelAdapter` contract:
- `supports(problem_type, dataset_profile) -> bool`
- `fit(X_train, y_train, config) -> FittedModel`
- `predict(X) -> ndarray`
- `predict_proba(X) -> ndarray | None`
- `evaluate(X_val, y_val, problem_type) -> EvaluationMetrics`
- `feature_importances(feature_names) -> dict[str, float]`
- `save(path) / load(path)`

This allows adding PyTorch, Transformers, AutoGluon, or NeuralForecast later as plug-in adapters without changing a single line of agent orchestration logic.

---

## 4. Information Sufficiency Gate (Anti-Blind-Training Safeguard)

Before launching model training, the profiler & sufficiency evaluator checks:
- Minimum usable rows (e.g., ≥ 30 non-null target rows).
- Non-degenerate target (at least 2 classes with ≥ 2 samples each for classification; non-zero variance for regression).
- Feature-to-target signal probe (mutual information / fast permutation baseline vs. dummy classifier/regressor). If no feature carries statistically meaningful signal above random baseline (e.g., pure noise dataset where CV score ≈ dummy score within tolerance and max mutual information < threshold), the agent flags `insufficient_signal=True` and explains why training is aborted rather than deploying a meaningless model.
- Data leakage detection (features with near-1.0 correlation or exact target identity are flagged and automatically excluded or escalated).

---

## 5. Closed-Loop Production Monitoring & Self-Healing Retraining

Once a model is deployed:
1. Reference training distributions and prediction distributions are persisted with the model deployment.
2. Incoming production inference batches are evaluated via **Evidently** (and statistical fallback tests: Kolmogorov-Smirnov for numerics, Chi-Square/PSI for categoricals, Wasserstein/PSI for prediction shift).
3. When dataset drift share or prediction drift breaches policy thresholds, Capability OS emits a `model.drift_detected` event, logs an audit entry, and automatically triggers a governed retraining workflow with the new data snapshot versioned via DVC.
