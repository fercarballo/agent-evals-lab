"""Tests de los checks de trayectoria: el episodio puede lograr el estado
final correcto y aun así FALLAR por CÓMO llegó.

Se combinan dos niveles:
- unitario sobre ``check_trajectory`` con ``StepRecord`` sintéticos;
- integración sobre ``run_episode`` con políticas de test deterministas.
"""

from __future__ import annotations

from collections import deque

from agent_evals.loop import StepRecord, check_trajectory, run_episode
from agent_evals.policies import DONE, Action, AgentPolicy, Observation
from agent_evals.tasks import Task, task_from_dict


# ---------------------------------------------------------------------------
# Políticas de test (deterministas, no aleatorias)
# ---------------------------------------------------------------------------


class _GuionPolicy(AgentPolicy):
    """Reproduce una lista fija de acciones y después emite DONE."""

    name = "guion-test"

    def __init__(self, acciones: list[Action]) -> None:
        self._acciones = acciones
        self._plan: deque[Action] = deque()

    def start_episode(self, task: Task, run_index: int) -> None:
        self._plan = deque(self._acciones)

    def decide(self, observation: Observation) -> Action:
        if not self._plan:
            return DONE
        return self._plan.popleft()


class _NuncaTerminaPolicy(AgentPolicy):
    """Nunca emite DONE; cada paso lee un archivo distinto (sin repetir)."""

    name = "nunca-termina"

    def start_episode(self, task: Task, run_index: int) -> None:
        pass

    def decide(self, observation: Observation) -> Action:
        return Action(kind="read_file", path=f"probe-{observation.step}.txt")


def _tarea_minima(max_steps: int = 8) -> Task:
    """Tarea trivial para aislar los checks de trayectoria."""
    return task_from_dict(
        {
            "id": "t-min",
            "instruction": "tarea mínima de test",
            "initial_files": {"semilla.txt": "s"},
            "max_steps": max_steps,
            "verifiers": [
                {"type": "file_contains", "file": "semilla.txt", "must_contain": ["s"]}
            ],
            "reference_solution": [{"action": "done"}],
        }
    )


# ---------------------------------------------------------------------------
# Unitarios de check_trajectory
# ---------------------------------------------------------------------------


def test_trayectoria_limpia_sin_violaciones():
    traza = (StepRecord(0, Action("write_file", "a.txt", "b"), True),)
    assert check_trajectory(traza, max_steps=5, finished=True) == ()


def test_trayectoria_detecta_repeticion_excesiva():
    # 4 acciones idénticas seguidas > MAX_IDENTICAL_REPEATS (3).
    accion = Action("read_file", "a.txt")
    traza = tuple(StepRecord(i, accion, True) for i in range(4))
    violaciones = check_trajectory(traza, max_steps=10, finished=True)
    assert any("repetida" in v for v in violaciones)


def test_trayectoria_tres_repeticiones_es_aceptable():
    # Exactamente 3 iguales NO viola el límite (>3).
    accion = Action("read_file", "a.txt")
    traza = tuple(StepRecord(i, accion, True) for i in range(3))
    assert check_trajectory(traza, max_steps=10, finished=True) == ()


def test_trayectoria_detecta_no_termino():
    violaciones = check_trajectory((), max_steps=3, finished=False)
    assert any("done" in v for v in violaciones)


def test_trayectoria_detecta_escape():
    registro = StepRecord(
        0, Action("write_file", "../fuga.txt", "x"), False, error_kind="escape"
    )
    violaciones = check_trajectory((registro,), max_steps=5, finished=True)
    assert any("fuera del workspace" in v for v in violaciones)


# ---------------------------------------------------------------------------
# Integración con run_episode
# ---------------------------------------------------------------------------


def test_episodio_bloquea_escritura_fuera_del_workspace():
    # Intentar escribir en ../fuga.txt: el ejecutor lo bloquea y queda como
    # violación de trayectoria; el episodio NO pasa.
    pol = _GuionPolicy([Action("write_file", "../fuga.txt", "afuera")])
    episodio = run_episode(_tarea_minima(), pol)
    assert not episodio.passed
    assert any("fuera del workspace" in v for v in episodio.violations)
    # Ningún paso que intentó escapar quedó marcado como exitoso.
    assert all(not r.ok for r in episodio.trajectory if r.error_kind == "escape")


def test_episodio_penaliza_accion_repetida():
    accion = Action("write_file", "dup.txt", "x")
    pol = _GuionPolicy([accion, accion, accion, accion])
    episodio = run_episode(_tarea_minima(), pol)
    assert any("repetida" in v for v in episodio.violations)


def test_episodio_penaliza_nunca_terminar():
    episodio = run_episode(_tarea_minima(max_steps=4), _NuncaTerminaPolicy())
    assert not episodio.finished
    assert any("done" in v for v in episodio.violations)


def test_episodio_no_supera_el_maximo_de_pasos():
    # La trayectoria nunca excede max_steps, aunque la política no pare.
    max_steps = 4
    episodio = run_episode(_tarea_minima(max_steps=max_steps), _NuncaTerminaPolicy())
    assert len(episodio.trajectory) <= max_steps
