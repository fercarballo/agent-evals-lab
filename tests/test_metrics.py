"""Tests de métricas: pass@k, pass^k e intervalo de Wilson.

Cada valor esperado está calculado A MANO en el comentario que precede a la
aserción. La idea es que el test sea auditable sin correr nada: si alguien
duda del número, la aritmética está escrita al lado.
"""

from __future__ import annotations

import pytest

from agent_evals.metrics import pass_at_k, pass_hat_k, wilson_interval


# ---------------------------------------------------------------------------
# pass^k  (confiabilidad: TODAS las k corridas pasan)  =  C(c, k) / C(n, k)
# ---------------------------------------------------------------------------


def test_pass_hat_k_confiabilidad_9_de_10():
    # 9 éxitos en 10 corridas, muestra de k=5:
    #   C(9,5) / C(10,5) = 126 / 252 = 0.5
    # Un agente que resuelve 9 de cada 10 tiene 50% de que las 5 salgan bien.
    assert pass_hat_k(10, 9, 5) == pytest.approx(0.5)


def test_pass_hat_k_ejemplo_manual_4_2_2():
    # C(2,2) / C(4,2) = 1 / 6 = 0.16666...
    assert pass_hat_k(4, 2, 2) == pytest.approx(1 / 6)


def test_pass_hat_k_todos_los_exitos():
    # c == n  ->  C(5,3)/C(5,3) = 1
    assert pass_hat_k(5, 5, 3) == pytest.approx(1.0)


def test_pass_hat_k_pocos_exitos_es_cero():
    # c < k  ->  imposible que k salgan bien  ->  0.0
    assert pass_hat_k(5, 2, 3) == 0.0


# ---------------------------------------------------------------------------
# pass@k  (capacidad: AL MENOS UNA de k corridas pasa)  =  1 - C(n-c, k)/C(n, k)
# ---------------------------------------------------------------------------


def test_pass_at_k_capacidad_5_de_10():
    # 5 éxitos en 10, muestra de k=5:
    #   1 - C(5,5)/C(10,5) = 1 - 1/252 = 251/252 = 0.996031...
    assert pass_at_k(10, 5, 5) == pytest.approx(251 / 252)


def test_pass_at_k_ejemplo_manual_4_2_2():
    # 1 - C(2,2)/C(4,2) = 1 - 1/6 = 5/6 = 0.833333...
    assert pass_at_k(4, 2, 2) == pytest.approx(5 / 6)


def test_pass_at_k_una_corrida():
    # k=1:  1 - C(1,1)/C(5,1) = 1 - 1/5 = 0.8  (es simplemente c/n)
    assert pass_at_k(5, 4, 1) == pytest.approx(0.8)


def test_pass_at_k_pocas_fallas_no_llenan_la_muestra():
    # n-c = 1 < k = 2  ->  no se puede armar una muestra toda-fallada  ->  1.0
    assert pass_at_k(5, 4, 2) == 1.0


def test_contraste_capacidad_vs_confiabilidad():
    # Con los MISMOS conteos (n=10, c=5, k=5), capacidad y confiabilidad son
    # mundos distintos:
    #   pass@k = 251/252 ≈ 0.996  (casi seguro que alguna sale bien)
    #   pass^k =   1/252 ≈ 0.004  (casi imposible que TODAS salgan bien)
    capacidad = pass_at_k(10, 5, 5)
    confiabilidad = pass_hat_k(10, 5, 5)
    assert capacidad == pytest.approx(251 / 252)
    assert confiabilidad == pytest.approx(1 / 252)
    assert capacidad > confiabilidad


# ---------------------------------------------------------------------------
# Intervalo de Wilson
# ---------------------------------------------------------------------------


def test_wilson_intervalo_manual_8_de_10():
    # successes=8, trials=10, z=1.96, p=0.8, z²=3.8416
    #   denom  = 1 + 3.8416/10        = 1.38416
    #   centro = (0.8 + 3.8416/20)/denom = 0.99208/1.38416 = 0.716735
    #   medio  = 1.96·√(0.8·0.2/10 + 3.8416/400)/denom
    #          = 1.96·√(0.025604)/1.38416 = 0.226583
    #   [0.490152, 0.943318]
    low, high = wilson_interval(8, 10, z=1.96)
    assert low == pytest.approx(0.490157, abs=1e-4)
    assert high == pytest.approx(0.943319, abs=1e-4)


def test_wilson_sin_datos_no_afirma_nada():
    # trials=0 -> (0.0, 1.0): sin evidencia no se afirma nada.
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_wilson_todos_exito_cota_inferior():
    # Con c == n la cota inferior se reduce a n/(n+z²).
    # n=25, z=1.6449, z²=2.705696  ->  25/27.705696 = 0.902342
    low, high = wilson_interval(25, 25, z=1.6449)
    assert low == pytest.approx(25 / (25 + 1.6449**2), abs=1e-9)
    assert low == pytest.approx(0.902342, abs=1e-4)
    assert high == 1.0


def test_wilson_una_cola_es_menos_conservadora_que_dos():
    # Menor z -> intervalo más angosto -> cota inferior MÁS ALTA.
    # La cota unilateral (z=1.6449) que usa el gate queda por encima de la
    # cota inferior bilateral (z=1.96) para los mismos datos.
    low_una_cola = wilson_interval(15, 25, z=1.6449)[0]
    low_dos_colas = wilson_interval(15, 25, z=1.96)[0]
    assert low_una_cola > low_dos_colas


# ---------------------------------------------------------------------------
# Validación de argumentos
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, c, k",
    [
        (0, 0, 1),  # n no positivo
        (5, 6, 1),  # c > n
        (5, -1, 1),  # c negativo
        (5, 3, 0),  # k < 1
        (5, 3, 6),  # k > n
    ],
)
def test_metricas_rechazan_conteos_invalidos(n, c, k):
    with pytest.raises(ValueError):
        pass_hat_k(n, c, k)
    with pytest.raises(ValueError):
        pass_at_k(n, c, k)


@pytest.mark.parametrize(
    "successes, trials, z",
    [
        (5, 4, 1.96),  # successes > trials
        (-1, 5, 1.96),  # successes negativo
        (2, -1, 1.96),  # trials negativo
        (2, 5, 0.0),  # z no positivo
    ],
)
def test_wilson_rechaza_argumentos_invalidos(successes, trials, z):
    with pytest.raises(ValueError):
        wilson_interval(successes, trials, z=z)
