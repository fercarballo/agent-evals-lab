"""CLI del laboratorio: ``python -m agent_evals``.

Dos comandos:

- ``gate``: corre el gate de confiabilidad sobre la suite de tareas y sale
  con 0 (aceptado) o 1 (rechazado). Ejemplo::

      python -m agent_evals gate --k 5 --threshold 0.8 --policy scripted
      python -m agent_evals gate --k 5 --threshold 0.8 --policy flaky

- ``demo``: el "gate que valida al gate". Corre el gate dos veces con los
  mismos parámetros: una con ``ScriptedPolicy`` (control positivo, debe
  ACEPTAR) y otra con ``FlakyPolicy`` (control negativo, debe RECHAZAR).
  Sale 0 solo si el gate discriminó bien entre las dos.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from agent_evals.gate import evaluate_gate, format_gate_report, run_gate
from agent_evals.policies import AgentPolicy, FlakyPolicy, ScriptedPolicy
from agent_evals.tasks import load_tasks

#: Parámetros del demo autovalidante. k=5 da n=tareas×5 corridas, suficiente
#: para que el intervalo de Wilson del agente perfecto supere 0.8.
DEMO_K = 5
DEMO_THRESHOLD = 0.8
#: fail_rate alto y explícito para que el rechazo del control negativo sea
#: robusto (no depende de una corrida afortunada).
DEMO_FAIL_RATE = 0.5
DEMO_SEED = 0


def default_tasks_dir() -> Path:
    """Ubica el directorio ``tasks/`` sin depender del cwd.

    Prueba primero ``./tasks`` (correr desde la raíz del repo) y después la
    ruta relativa al paquete instalado en modo editable. Si ninguno existe,
    devuelve la primera opción para que ``load_tasks`` falle con un mensaje
    claro.
    """
    candidatos = [
        Path.cwd() / "tasks",
        Path(__file__).resolve().parents[2] / "tasks",
    ]
    for candidato in candidatos:
        if candidato.is_dir():
            return candidato
    return candidatos[0]


def build_policy(name: str, fail_rate: float, seed: int) -> AgentPolicy:
    """Construye la política pedida por la CLI."""
    if name == "scripted":
        return ScriptedPolicy()
    if name == "flaky":
        return FlakyPolicy(fail_rate=fail_rate, seed=seed)
    raise ValueError(f"política desconocida: {name!r}")


def cmd_gate(args: argparse.Namespace) -> int:
    """Subcomando ``gate``: corre el gate y devuelve su código de salida."""
    tasks = load_tasks(args.tasks)
    policy = build_policy(args.policy, args.fail_rate, args.seed)
    return run_gate(tasks, policy, args.k, args.threshold)


def cmd_demo(args: argparse.Namespace) -> int:
    """Subcomando ``demo``: el gate que se valida a sí mismo.

    Acepta al control positivo (scripted) y rechaza al negativo (flaky);
    devuelve 0 solo si ocurrieron ambas cosas.
    """
    tasks = load_tasks(default_tasks_dir())

    print("=== GATE DEMO: el gate que se valida a sí mismo ===")
    print(f"    k={DEMO_K}  threshold={DEMO_THRESHOLD}  tareas={len(tasks)}")

    print("\n--- Control POSITIVO: ScriptedPolicy (debería ACEPTAR) ---")
    bueno = evaluate_gate(tasks, ScriptedPolicy(), DEMO_K, DEMO_THRESHOLD)
    print(format_gate_report(bueno))

    print("\n--- Control NEGATIVO: FlakyPolicy (debería RECHAZAR) ---")
    malo = evaluate_gate(
        tasks,
        FlakyPolicy(fail_rate=DEMO_FAIL_RATE, seed=DEMO_SEED),
        DEMO_K,
        DEMO_THRESHOLD,
    )
    print(format_gate_report(malo))

    valido = bueno.accepted and not malo.accepted
    print()
    if valido:
        print("GATE VÁLIDO: aceptó al agente confiable y rechazó al inestable.")
        return 0
    print("GATE ROTO: no discriminó correctamente entre las políticas.")
    return 1


def build_parser() -> argparse.ArgumentParser:
    """Arma el parser de argumentos de la CLI."""
    parser = argparse.ArgumentParser(
        prog="agent_evals",
        description="Laboratorio de evals de agentes: gate pass^k auto-validante.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gate = sub.add_parser("gate", help="corre el gate de confiabilidad")
    gate.add_argument("--k", type=int, default=5, help="corridas por tarea (default: 5)")
    gate.add_argument(
        "--threshold",
        type=float,
        default=0.8,
        help="umbral sobre el límite inferior de Wilson (default: 0.8)",
    )
    gate.add_argument(
        "--policy",
        choices=["scripted", "flaky"],
        default="scripted",
        help="política a evaluar (default: scripted)",
    )
    gate.add_argument(
        "--fail-rate",
        type=float,
        default=0.5,
        help="probabilidad de sabotaje de FlakyPolicy (default: 0.5)",
    )
    gate.add_argument("--seed", type=int, default=0, help="semilla de FlakyPolicy")
    gate.add_argument(
        "--tasks",
        type=Path,
        default=default_tasks_dir(),
        help="directorio con las tareas *.json",
    )
    gate.set_defaults(func=cmd_gate)

    demo = sub.add_parser("demo", help="corre el gate autovalidante (accept + reject)")
    demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada de la CLI. Devuelve el código de salida."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
