"""Tests de las políticas mock: ScriptedPolicy y FlakyPolicy."""

from __future__ import annotations

import pytest

from agent_evals.loop import run_episode
from agent_evals.policies import (
    FlakyPolicy,
    ScriptedPolicy,
    action_from_dict,
)


def test_scripted_resuelve_todas_las_tareas(tasks):
    # Control positivo: el "agente perfecto" pasa todas las golden tasks,
    # tanto en outcome como en trayectoria.
    for task in tasks:
        episodio = run_episode(task, ScriptedPolicy())
        assert episodio.passed, f"scripted no resolvió {task.id}: {episodio.violations}"
        assert episodio.outcome_ok
        assert episodio.finished
        assert episodio.violations == ()


def test_flaky_es_determinista(tasks):
    # Misma semilla -> misma secuencia de pass/fail, corrida a corrida.
    def secuencia() -> list[bool]:
        pol = FlakyPolicy(fail_rate=0.5, seed=0)
        return [
            run_episode(task, pol, run_index).passed
            for task in tasks
            for run_index in range(5)
        ]

    assert secuencia() == secuencia()


def test_flaky_fail_rate_cero_equivale_a_scripted(tasks):
    # Sin sabotaje, FlakyPolicy resuelve exactamente como ScriptedPolicy.
    pol = FlakyPolicy(fail_rate=0.0, seed=0)
    for task in tasks:
        assert run_episode(task, pol, 0).passed


def test_flaky_fail_rate_uno_siempre_falla(tasks):
    # Sabotaje garantizado: ninguna corrida pasa.
    pol = FlakyPolicy(fail_rate=1.0, seed=0)
    for task in tasks:
        for run_index in range(3):
            assert not run_episode(task, pol, run_index).passed


def test_flaky_patron_conocido(tasks):
    # Patrón determinista fijado (seed=0, fail_rate=0.5) sobre la primera
    # tarea, k=8. Si esto cambia, cambió la lógica de sabotaje o la semilla.
    pol = FlakyPolicy(fail_rate=0.5, seed=0)
    primera = tasks[0]
    resultados = [run_episode(primera, pol, run_index).passed for run_index in range(8)]
    assert resultados == [True, False, True, False, True, False, False, True]


def test_flaky_rechaza_fail_rate_invalido():
    with pytest.raises(ValueError):
        FlakyPolicy(fail_rate=1.5)


def test_action_from_dict_valida():
    escribir = action_from_dict({"action": "write_file", "path": "a.txt", "content": "x"})
    assert escribir.kind == "write_file"
    assert escribir.path == "a.txt"
    assert escribir.content == "x"
    assert action_from_dict({"action": "done"}).kind == "done"


@pytest.mark.parametrize(
    "crudo",
    [
        {"action": "borrar"},  # tipo desconocido
        {"action": "read_file"},  # falta path
        {"action": "write_file", "path": "a.txt"},  # falta content
        {"action": "write_file", "path": "", "content": "x"},  # path vacío
        "no soy un dict",  # ni siquiera es objeto
    ],
)
def test_action_from_dict_rechaza_invalidas(crudo):
    with pytest.raises(ValueError):
        action_from_dict(crudo)
