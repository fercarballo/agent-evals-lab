"""Tests del runner: correr N tareas × k veces y agregar, con trazas."""

from __future__ import annotations

import pytest

from agent_evals.policies import FlakyPolicy, ScriptedPolicy
from agent_evals.runner import run_suite, run_task


def test_run_suite_scripted_todo_verde(tasks):
    reporte = run_suite(tasks, ScriptedPolicy(), k=5)
    assert reporte.policy_name == "scripted"
    assert reporte.k == 5
    assert reporte.n_tasks == len(tasks)
    # 5 tareas × 5 corridas = 25, todas exitosas.
    assert reporte.total_runs == len(tasks) * 5
    assert reporte.total_successes == reporte.total_runs
    assert reporte.total_failures == 0
    # pass^k a nivel tarea: todas las tareas pasaron sus 5 corridas.
    assert all(summary.all_passed for summary in reporte.task_summaries)


def test_run_suite_registra_trayectorias(tasks):
    reporte = run_suite(tasks, ScriptedPolicy(), k=3)
    episodios = reporte.episodes()
    # Una entrada por (tarea, corrida), cada una con su trayectoria.
    assert len(episodios) == len(tasks) * 3
    for episodio in episodios:
        assert episodio.trajectory  # la traza no está vacía
        assert 0 <= episodio.run_index < 3
    # Los run_index cubren 0..k-1 dentro de cada tarea.
    for summary in reporte.task_summaries:
        indices = sorted(ep.run_index for ep in summary.episodes)
        assert indices == [0, 1, 2]


def test_run_suite_flaky_total_siempre_falla(tasks):
    reporte = run_suite(tasks, FlakyPolicy(fail_rate=1.0, seed=0), k=4)
    assert reporte.total_successes == 0
    assert reporte.total_failures == reporte.total_runs


def test_run_suite_flaky_parcial(tasks):
    # fail_rate intermedio: algunas pasan, algunas no (ni 0 ni total).
    reporte = run_suite(tasks, FlakyPolicy(fail_rate=0.5, seed=0), k=5)
    assert 0 < reporte.total_successes < reporte.total_runs


def test_run_task_rechaza_k_invalido(tasks):
    with pytest.raises(ValueError):
        run_task(tasks[0], ScriptedPolicy(), 0)


def test_run_suite_rechaza_suite_vacia():
    with pytest.raises(ValueError):
        run_suite([], ScriptedPolicy(), 5)
