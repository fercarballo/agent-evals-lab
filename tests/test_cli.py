"""Tests de la CLI: los comandos ``gate`` y ``demo`` vía ``main``."""

from __future__ import annotations

from agent_evals.__main__ import main


def test_cli_gate_scripted_sale_cero(tasks_dir):
    codigo = main(
        [
            "gate",
            "--policy",
            "scripted",
            "--k",
            "5",
            "--threshold",
            "0.8",
            "--tasks",
            str(tasks_dir),
        ]
    )
    assert codigo == 0


def test_cli_gate_flaky_sale_uno(tasks_dir):
    codigo = main(
        [
            "gate",
            "--policy",
            "flaky",
            "--fail-rate",
            "0.5",
            "--seed",
            "0",
            "--k",
            "5",
            "--threshold",
            "0.8",
            "--tasks",
            str(tasks_dir),
        ]
    )
    assert codigo == 1


def test_cli_demo_sale_cero(capsys):
    # El demo autovalidante: acepta al scripted y rechaza al flaky -> exit 0.
    codigo = main(["demo"])
    assert codigo == 0
    salida = capsys.readouterr().out
    assert "GATE VÁLIDO" in salida
    assert "ACEPTADO" in salida
    assert "RECHAZADO" in salida


def test_cli_gate_imprime_reporte(tasks_dir, capsys):
    main(["gate", "--policy", "scripted", "--tasks", str(tasks_dir)])
    salida = capsys.readouterr().out
    assert "Gate de confiabilidad" in salida
    assert "VEREDICTO" in salida
