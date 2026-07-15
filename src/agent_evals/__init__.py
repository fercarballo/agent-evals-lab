"""agent-evals-lab: golden tasks, pass^k vs. pass@k y un gate auto-validante.

Un laboratorio chico y sin dependencias para evaluar agentes con disciplina
de QA. No llama a ningún modelo: las políticas son deterministas y sirven de
controles (una perfecta, una inestable) para poner a prueba el harness y el
gate. Este ``__init__`` re-exporta la API pública para poder hacer
``from agent_evals import ...`` sin conocer la estructura interna de módulos.
"""

from __future__ import annotations

from agent_evals.gate import (
    GateReport,
    evaluate_gate,
    format_gate_report,
    run_gate,
)
from agent_evals.loop import (
    MAX_IDENTICAL_REPEATS,
    EpisodeResult,
    StepRecord,
    apply_action,
    check_trajectory,
    run_episode,
)
from agent_evals.metrics import pass_at_k, pass_hat_k, wilson_interval
from agent_evals.policies import (
    DONE,
    Action,
    AgentPolicy,
    FlakyPolicy,
    Observation,
    ScriptedPolicy,
    action_from_dict,
)
from agent_evals.runner import RunReport, TaskRunSummary, run_suite, run_task
from agent_evals.tasks import (
    InvalidTask,
    Task,
    VerifierResult,
    load_task,
    load_tasks,
    run_verifier,
    task_from_dict,
    verify_task,
)
from agent_evals.workspace import (
    ProcessResult,
    Workspace,
    WorkspaceError,
    WorkspaceEscape,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # métricas
    "pass_at_k",
    "pass_hat_k",
    "wilson_interval",
    # políticas
    "Action",
    "Observation",
    "AgentPolicy",
    "ScriptedPolicy",
    "FlakyPolicy",
    "DONE",
    "action_from_dict",
    # tareas
    "Task",
    "VerifierResult",
    "InvalidTask",
    "load_task",
    "load_tasks",
    "task_from_dict",
    "verify_task",
    "run_verifier",
    # workspace
    "Workspace",
    "WorkspaceError",
    "WorkspaceEscape",
    "ProcessResult",
    # loop
    "run_episode",
    "EpisodeResult",
    "StepRecord",
    "apply_action",
    "check_trajectory",
    "MAX_IDENTICAL_REPEATS",
    # runner
    "run_suite",
    "run_task",
    "RunReport",
    "TaskRunSummary",
    # gate
    "evaluate_gate",
    "run_gate",
    "format_gate_report",
    "GateReport",
]
