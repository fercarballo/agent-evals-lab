"""Runner: corre N tareas × k veces y agrega los resultados.

El runner es el corazón operativo del laboratorio: toma una lista de
golden tasks y una política, corre cada tarea ``k`` veces en workspaces
efímeros e independientes (vía ``run_episode``) y agrega todo en un
``RunReport``.

Cada corrida conserva su ``EpisodeResult`` completo —incluida la
trayectoria paso a paso—, así que el reporte no dice solo CUÁNTAS
corridas pasaron: guarda el CÓMO de cada una para poder auditarla.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from agent_evals.loop import EpisodeResult, run_episode
from agent_evals.policies import AgentPolicy
from agent_evals.tasks import Task


@dataclass(frozen=True)
class TaskRunSummary:
    """Agregado de las ``k`` corridas de UNA tarea."""

    task_id: str
    runs: int
    successes: int
    episodes: tuple[EpisodeResult, ...]

    @property
    def failures(self) -> int:
        """Corridas que NO pasaron."""
        return self.runs - self.successes

    @property
    def all_passed(self) -> bool:
        """pass^k a nivel de una tarea: TODAS las corridas pasaron."""
        return self.runs > 0 and self.successes == self.runs


@dataclass(frozen=True)
class RunReport:
    """Resultado de correr la suite entera: por tarea y en total."""

    policy_name: str
    k: int
    task_summaries: tuple[TaskRunSummary, ...]

    @property
    def total_runs(self) -> int:
        """n: total de corridas (Σ tareas × k)."""
        return sum(summary.runs for summary in self.task_summaries)

    @property
    def total_successes(self) -> int:
        """c: total de corridas exitosas en toda la suite."""
        return sum(summary.successes for summary in self.task_summaries)

    @property
    def total_failures(self) -> int:
        """Corridas fallidas en toda la suite."""
        return self.total_runs - self.total_successes

    @property
    def n_tasks(self) -> int:
        """Cantidad de tareas distintas evaluadas."""
        return len(self.task_summaries)

    def episodes(self) -> tuple[EpisodeResult, ...]:
        """Todas las trayectorias registradas, aplanadas para auditoría."""
        return tuple(
            episode
            for summary in self.task_summaries
            for episode in summary.episodes
        )


def run_task(task: Task, policy: AgentPolicy, k: int) -> TaskRunSummary:
    """Corre UNA tarea ``k`` veces y agrega el resultado.

    Cada corrida usa un ``run_index`` distinto (0..k-1): eso hace que una
    política estocástica-pero-determinista como ``FlakyPolicy`` produzca
    resultados reproducibles y a la vez variados entre corridas.
    """
    if k < 1:
        raise ValueError(f"k debe ser >= 1, llegó {k}")
    episodes: list[EpisodeResult] = []
    successes = 0
    for run_index in range(k):
        episode = run_episode(task, policy, run_index)
        episodes.append(episode)
        if episode.passed:
            successes += 1
    return TaskRunSummary(
        task_id=task.id,
        runs=k,
        successes=successes,
        episodes=tuple(episodes),
    )


def run_suite(tasks: Sequence[Task], policy: AgentPolicy, k: int) -> RunReport:
    """Corre TODAS las tareas ``k`` veces cada una y agrega el resultado."""
    if not tasks:
        raise ValueError("no hay tareas para correr")
    summaries = tuple(run_task(task, policy, k) for task in tasks)
    return RunReport(policy_name=policy.name, k=k, task_summaries=summaries)
