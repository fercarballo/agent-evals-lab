"""Métricas de evaluación: pass@k, pass^k e intervalo de Wilson.

Todas las funciones trabajan sobre conteos observados (n corridas, c éxitos)
y son puro cálculo con stdlib. Acá no hay nada estimado "a ojo": cada número
que reporta el runner sale de estas fórmulas.

La distinción central del repo:

- pass@k mide capacidad: ¿al menos UNA de k corridas resuelve la tarea?
- pass^k mide confiabilidad: ¿TODAS las k corridas resuelven la tarea?

Para un agente con probabilidad p de éxito por corrida, en esperanza
pass@k ≈ 1 - (1-p)**k (crece con k) y pass^k ≈ p**k (decrece con k).
Con p = 0.9 y k = 5: pass@5 ≈ 0.99999, pero pass^5 ≈ 0.59.
"""

from __future__ import annotations

from math import comb, sqrt


def _validar_conteos(n: int, c: int, k: int) -> None:
    """Valida los conteos comunes a pass@k y pass^k."""
    if n <= 0:
        raise ValueError(f"n (corridas) debe ser positivo, llegó {n}")
    if not 0 <= c <= n:
        raise ValueError(f"c (éxitos) debe estar entre 0 y n={n}, llegó {c}")
    if not 1 <= k <= n:
        raise ValueError(f"k debe estar entre 1 y n={n}, llegó {k}")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Estimador insesgado de pass@k (Chen et al., 2021).

    Probabilidad de que AL MENOS UNA de k corridas muestreadas sin
    reposición (de las n observadas, con c éxitos) sea exitosa:

        pass@k = 1 - C(n-c, k) / C(n, k)

    Si las fallas observadas no alcanzan para llenar una muestra de k
    (n - c < k), es imposible que las k fallen todas y el valor es 1.
    """
    _validar_conteos(n, c, k)
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Estimador de pass^k: TODAS las k corridas muestreadas son exitosas.

    Es el análogo sin reposición de p**k:

        pass^k = C(c, k) / C(n, k)

    Esta es la métrica de confiabilidad. Un agente que resuelve la tarea
    el 90% de las veces tiene pass^5 ≈ 0.59: casi siempre puede alguna
    vez, pero no todas las veces.
    """
    _validar_conteos(n, c, k)
    if c < k:
        return 0.0
    return comb(c, k) / comb(n, k)


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de Wilson para una proporción binomial.

    Devuelve (límite inferior, límite superior) para la probabilidad de
    éxito por corrida, dado el conteo observado.

        centro = (p̂ + z²/2n) / (1 + z²/n)
        medio  = z·√(p̂(1-p̂)/n + z²/4n²) / (1 + z²/n)

    Con z = 1.96 es el intervalo bilateral del 95%. Con z = 1.6449 el
    límite inferior funciona como cota unilateral al 95%, que es lo que
    usa el gate: nos importa cuán MAL puede ser p, no cuán bien.

    Con trials = 0 devuelve (0.0, 1.0): sin datos no se afirma nada.
    """
    if trials < 0:
        raise ValueError(f"trials debe ser >= 0, llegó {trials}")
    if not 0 <= successes <= max(trials, 0):
        raise ValueError(
            f"successes debe estar entre 0 y trials={trials}, llegó {successes}"
        )
    if z <= 0:
        raise ValueError(f"z debe ser positivo, llegó {z}")
    if trials == 0:
        return (0.0, 1.0)

    p = successes / trials
    z2 = z * z
    denominador = 1.0 + z2 / trials
    centro = (p + z2 / (2.0 * trials)) / denominador
    medio = z * sqrt(p * (1.0 - p) / trials + z2 / (4.0 * trials * trials)) / denominador
    return (max(0.0, centro - medio), min(1.0, centro + medio))
