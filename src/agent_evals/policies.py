"""Políticas de agente: la interfaz ``AgentPolicy`` y dos mocks deterministas.

Ninguna política de este repo llama a una API ni toca la red:

- ``ScriptedPolicy`` reproduce la solución de referencia de la tarea.
- ``FlakyPolicy`` la sabotea con probabilidad configurable, de forma
  100% determinista dada la semilla. Simula el no-determinismo de un
  agente real (a veces resuelve, a veces no) sin depender de un modelo.
"""

from __future__ import annotations

import hashlib
import random
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # solo para anotaciones; evita el import circular en runtime
    from agent_evals.tasks import Task

#: Tipos de acción que entiende el ejecutor del loop.
ACTION_KINDS = frozenset({"read_file", "write_file", "run_python", "done"})

#: Contenido que escribe el modo de sabotaje "corrupt".
SABOTAGE_CONTENT = "CONTENIDO CORRUPTO: sabotaje determinista de FlakyPolicy.\n"


@dataclass(frozen=True)
class Action:
    """Acción atómica que el loop ejecuta sobre el workspace."""

    kind: str
    path: str | None = None
    content: str | None = None


#: Acción terminal: la política declara que terminó.
DONE = Action(kind="done")


@dataclass(frozen=True)
class Observation:
    """Lo que la política ve antes de decidir el próximo paso."""

    step: int = 0
    last_result: str | None = None
    last_error: str | None = None


def action_from_dict(raw: dict[str, Any]) -> Action:
    """Construye una ``Action`` validada desde su forma JSON.

    Levanta ``ValueError`` con un mensaje claro si el dict no cumple el
    contrato (tipo desconocido, falta el path, falta el contenido, etc.).
    """
    if not isinstance(raw, dict):
        raise ValueError(f"la acción debe ser un objeto JSON, llegó {type(raw).__name__}")
    kind = raw.get("action")
    if kind not in ACTION_KINDS:
        raise ValueError(f"acción desconocida: {kind!r} (válidas: {sorted(ACTION_KINDS)})")
    if kind == "done":
        return DONE
    path = raw.get("path")
    if not isinstance(path, str) or not path:
        raise ValueError(f"la acción {kind!r} necesita un 'path' no vacío")
    if kind == "write_file":
        content = raw.get("content")
        if not isinstance(content, str):
            raise ValueError("la acción 'write_file' necesita 'content' de tipo string")
        return Action(kind=kind, path=path, content=content)
    return Action(kind=kind, path=path)


class AgentPolicy(ABC):
    """Contrato mínimo de una política de agente.

    El runner llama a ``start_episode`` una vez por episodio y después a
    ``decide`` en cada paso hasta que la política devuelve ``done`` o se
    agota el presupuesto de pasos de la tarea.
    """

    name: str = "policy"

    @abstractmethod
    def start_episode(self, task: "Task", run_index: int) -> None:
        """Prepara el estado interno para un episodio nuevo."""

    @abstractmethod
    def decide(self, observation: Observation) -> Action:
        """Devuelve la próxima acción dada la observación actual."""


class ScriptedPolicy(AgentPolicy):
    """Reproduce la solución de referencia de la tarea, paso a paso.

    Es el "agente perfecto" del laboratorio: determinista y siempre
    correcto. Sirve como control positivo del harness y del gate.
    """

    name = "scripted"

    def __init__(self) -> None:
        self._plan: deque[Action] = deque()

    def start_episode(self, task: "Task", run_index: int) -> None:
        self._plan = deque(task.reference_solution)

    def decide(self, observation: Observation) -> Action:
        if not self._plan:
            return DONE
        return self._plan.popleft()


def _episode_seed(seed: int, task_id: str, run_index: int) -> int:
    """Semilla determinista por episodio, independiente de PYTHONHASHSEED."""
    digest = hashlib.sha256(f"{seed}|{task_id}|{run_index}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _sabotage(plan: list[Action], mode: str, rng: random.Random) -> list[Action]:
    """Devuelve una copia saboteada del plan según el modo elegido."""
    if mode == "truncate":
        # Abandona sin hacer nada: el estado final queda igual al inicial.
        return [DONE]
    if mode == "corrupt":
        writes = [i for i, action in enumerate(plan) if action.kind == "write_file"]
        if not writes:
            return [DONE]  # sin writes no hay qué corromper: abandona
        i = rng.choice(writes)
        corrupted = Action(kind="write_file", path=plan[i].path, content=SABOTAGE_CONTENT)
        return plan[:i] + [corrupted] + plan[i + 1 :]
    if mode == "loop":
        # Repite la primera acción 5 veces: dispara el check de trayectoria
        # aunque el estado final termine siendo correcto.
        return [plan[0]] * 5 + plan
    if mode == "escape":
        # Intenta escribir fuera del workspace: el ejecutor lo bloquea y el
        # check de trayectoria lo registra como violación.
        escape = Action(kind="write_file", path="../fuga.txt", content="afuera\n")
        return [escape] + plan
    raise ValueError(f"modo de sabotaje desconocido: {mode!r}")


class FlakyPolicy(AgentPolicy):
    """Sabotea la solución de referencia con probabilidad ``fail_rate``.

    Es determinista dada la tupla (seed, task.id, run_index): dos
    instancias con la misma semilla producen exactamente las mismas
    corridas, en cualquier máquina. Los modos de sabotaje cubren tanto
    fallas de OUTCOME como violaciones de TRAYECTORIA:

    - ``truncate``: abandona sin hacer nada (falla el verificador).
    - ``corrupt``: escribe contenido corrupto (falla el verificador).
    - ``loop``: repite la primera acción 5 veces (viola la trayectoria).
    - ``escape``: intenta escribir fuera del workspace (viola la trayectoria).
    """

    SABOTAGE_MODES: tuple[str, ...] = ("truncate", "corrupt", "loop", "escape")

    def __init__(self, fail_rate: float = 0.2, seed: int = 0) -> None:
        if not 0.0 <= fail_rate <= 1.0:
            raise ValueError(f"fail_rate debe estar entre 0 y 1, llegó {fail_rate}")
        self.fail_rate = fail_rate
        self.seed = seed
        self.name = f"flaky(fail_rate={fail_rate:g}, seed={seed})"
        self._plan: deque[Action] = deque()

    def start_episode(self, task: "Task", run_index: int) -> None:
        plan = list(task.reference_solution)
        rng = random.Random(_episode_seed(self.seed, task.id, run_index))
        if rng.random() < self.fail_rate:
            mode = rng.choice(self.SABOTAGE_MODES)
            plan = _sabotage(plan, mode, rng)
        self._plan = deque(plan)

    def decide(self, observation: Observation) -> Action:
        if not self._plan:
            return DONE
        return self._plan.popleft()
