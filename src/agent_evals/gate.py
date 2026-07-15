"""Gate de CI: acepta o rechaza a un agente según su CONFIABILIDAD.

El gate corre la suite entera ``k`` veces por tarea (vía el runner),
junta todas las corridas en un modelo Bernoulli agregado (n corridas,
c éxitos, asumiendo una misma tasa p de éxito por corrida) y calcula:

- ``p̂ = c/n``: la tasa de éxito por corrida observada;
- el límite inferior de Wilson sobre p, cota UNILATERAL al 95%
  (``z = 1.6449``): cuán MAL puede ser p siendo todavía consistente con
  lo observado;
- ``pass^k`` y ``pass@k`` como métricas de contexto (confiabilidad vs.
  capacidad).

DECISIÓN (esto es lo que hace de "gate"): acepta —exit 0— si el límite
inferior de Wilson sobre p es ``>= threshold``; si no, rechaza —exit 1—.

Se usa el límite INFERIOR y no el punto estimado a propósito: un agente
no "pasa" por tener suerte en pocas corridas; tiene que haber evidencia
estadística de que su confiabilidad supera la barra. Como efecto
secundario honesto, con MUY pocas corridas el intervalo es tan ancho que
ni un agente perfecto llega al 0.8: no es un bug, es la estadística
negándose a certificar con datos insuficientes.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

from agent_evals.metrics import pass_at_k, pass_hat_k, wilson_interval
from agent_evals.policies import AgentPolicy
from agent_evals.runner import RunReport, run_suite
from agent_evals.tasks import Task

#: z para la cota unilateral al 95% (una cola). El gate mira el peor caso
#: de p, no el mejor, así que le alcanza una cola.
Z_GATE = 1.6449

#: z para el intervalo bilateral al 95% que se muestra como contexto.
Z_TWO_SIDED = 1.96


@dataclass(frozen=True)
class GateReport:
    """Todo lo que el gate computó y su veredicto."""

    policy_name: str
    k: int
    threshold: float
    n_tasks: int
    n_runs: int  # n
    n_success: int  # c
    p_hat: float
    wilson_low: float  # cota unilateral 95% (z=1.6449): MÉTRICA DE DECISIÓN
    wilson_ci: tuple[float, float]  # intervalo bilateral 95% (contexto)
    reliability: float  # pass^k
    capability: float  # pass@k
    accepted: bool
    run_report: RunReport


def evaluate_gate(
    tasks: list[Task] | tuple[Task, ...],
    policy: AgentPolicy,
    k: int,
    threshold: float,
) -> GateReport:
    """Corre la suite y decide si el agente pasa el gate.

    ``threshold`` se compara contra el LÍMITE INFERIOR de Wilson sobre la
    tasa de éxito por corrida, no contra el punto estimado.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold debe estar entre 0 y 1, llegó {threshold}")

    report = run_suite(tasks, policy, k)
    n = report.total_runs
    c = report.total_successes

    p_hat = c / n
    wilson_low = wilson_interval(c, n, z=Z_GATE)[0]
    wilson_ci = wilson_interval(c, n, z=Z_TWO_SIDED)
    reliability = pass_hat_k(n, c, k)
    capability = pass_at_k(n, c, k)
    accepted = wilson_low >= threshold

    return GateReport(
        policy_name=report.policy_name,
        k=k,
        threshold=threshold,
        n_tasks=report.n_tasks,
        n_runs=n,
        n_success=c,
        p_hat=p_hat,
        wilson_low=wilson_low,
        wilson_ci=wilson_ci,
        reliability=reliability,
        capability=capability,
        accepted=accepted,
        run_report=report,
    )


def format_gate_report(report: GateReport) -> str:
    """Formatea el ``GateReport`` como texto legible para la consola."""
    veredicto = "ACEPTADO" if report.accepted else "RECHAZADO"
    comparador = ">=" if report.accepted else "<"
    low, high = report.wilson_ci
    lineas = [
        f"Gate de confiabilidad — política: {report.policy_name}",
        f"  tareas:              {report.n_tasks}",
        f"  corridas (n):        {report.n_runs}   (k={report.k} por tarea)",
        f"  éxitos (c):          {report.n_success}",
        f"  p̂ (éxito/corrida):   {report.p_hat:.4f}",
        f"  Wilson 95% bilat.:   [{low:.4f}, {high:.4f}]",
        f"  Wilson 95% inf.:     {report.wilson_low:.4f}   <- métrica de "
        f"decisión (z={Z_GATE})",
        f"  pass^k (confiab.):   {report.reliability:.4f}",
        f"  pass@k (capacidad):  {report.capability:.4f}",
        f"  threshold:           {report.threshold:.4f}",
        f"  VEREDICTO:           {veredicto} "
        f"({report.wilson_low:.4f} {comparador} {report.threshold:.4f})",
    ]
    return "\n".join(lineas)


def run_gate(
    tasks: list[Task] | tuple[Task, ...],
    policy: AgentPolicy,
    k: int,
    threshold: float,
    stream: io.TextIOBase | None = None,
) -> int:
    """Evalúa el gate, imprime el reporte y devuelve el código de salida.

    Devuelve 0 si el agente fue aceptado, 1 si fue rechazado: el mismo
    contrato que espera un paso de CI.
    """
    report = evaluate_gate(tasks, policy, k, threshold)
    print(format_gate_report(report), file=stream)
    return 0 if report.accepted else 1
