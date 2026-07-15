"""Tests del gate — incluido "el gate que valida al gate".

El corazón del laboratorio: el gate tiene que ACEPTAR al control positivo
(ScriptedPolicy, confiable) y RECHAZAR al negativo (FlakyPolicy, inestable).
Si no discrimina entre esos dos, el gate no sirve para nada.
"""

from __future__ import annotations

import pytest

from agent_evals.gate import Z_GATE, evaluate_gate, run_gate
from agent_evals.metrics import wilson_interval
from agent_evals.policies import FlakyPolicy, ScriptedPolicy


def test_gate_acepta_scripted(tasks):
    reporte = evaluate_gate(tasks, ScriptedPolicy(), k=5, threshold=0.8)
    assert reporte.accepted
    assert reporte.n_success == reporte.n_runs  # 25/25
    # Con 25 corridas perfectas la cota inferior de Wilson (una cola) ≈ 0.9023.
    assert reporte.wilson_low == pytest.approx(0.902342, abs=1e-4)
    assert reporte.wilson_low >= 0.8
    # run_gate devuelve el código de salida de CI: 0 = aceptado.
    assert run_gate(tasks, ScriptedPolicy(), 5, 0.8) == 0


def test_gate_rechaza_flaky(tasks):
    # EL GATE QUE VALIDA AL GATE (control negativo).
    reporte = evaluate_gate(tasks, FlakyPolicy(fail_rate=0.5, seed=0), k=5, threshold=0.8)
    assert not reporte.accepted
    # 15/25 -> p̂=0.6, cota inferior de Wilson ≈ 0.4368, muy por debajo de 0.8.
    assert reporte.n_success == 15
    assert reporte.p_hat == pytest.approx(0.6)
    assert reporte.wilson_low < 0.8
    # run_gate devuelve 1 = rechazado.
    assert run_gate(tasks, FlakyPolicy(fail_rate=0.5, seed=0), 5, 0.8) == 1


def test_gate_discrimina_bueno_de_malo(tasks):
    # La propiedad esencial en un solo assert: acepta al bueno Y rechaza al malo.
    bueno = evaluate_gate(tasks, ScriptedPolicy(), 5, 0.8)
    malo = evaluate_gate(tasks, FlakyPolicy(fail_rate=0.5, seed=0), 5, 0.8)
    assert bueno.accepted and not malo.accepted


def test_gate_metricas_consistentes(tasks):
    reporte = evaluate_gate(tasks, ScriptedPolicy(), k=5, threshold=0.8)
    # n = tareas × k
    assert reporte.n_runs == reporte.n_tasks * reporte.k
    assert reporte.n_tasks == len(tasks)
    # p̂ = c/n
    assert reporte.p_hat == pytest.approx(reporte.n_success / reporte.n_runs)
    # wilson_low es exactamente la cota inferior de Wilson (una cola, z=Z_GATE).
    esperado = wilson_interval(reporte.n_success, reporte.n_runs, z=Z_GATE)[0]
    assert reporte.wilson_low == pytest.approx(esperado)


def test_gate_decision_es_la_cota_de_wilson(tasks):
    # accepted <=> wilson_low >= threshold, para varias políticas/umbrales.
    for policy in (ScriptedPolicy(), FlakyPolicy(fail_rate=0.5, seed=0)):
        for threshold in (0.5, 0.8, 0.95):
            reporte = evaluate_gate(tasks, policy, 5, threshold)
            assert reporte.accepted == (reporte.wilson_low >= threshold)


def test_gate_rechaza_threshold_invalido(tasks):
    with pytest.raises(ValueError):
        evaluate_gate(tasks, ScriptedPolicy(), 5, 1.5)
