# agent-evals-lab

Un laboratorio chico —y sin dependencias en runtime— para evaluar agentes con
disciplina de QA: **golden tasks** que se verifican por el estado final del
disco, la distinción entre **capacidad** (`pass@k`) y **confiabilidad**
(`pass^k`), y un **gate de CI que se valida a sí mismo**.

No llama a ningún modelo ni toca la red. Las "políticas" son deterministas y
funcionan como controles: una que siempre resuelve (`ScriptedPolicy`) y una que
sabotea de forma reproducible (`FlakyPolicy`). Con esos dos controles el repo
puede demostrar que su propio gate discrimina un agente confiable de uno
inestable.

---

## Qué es

La idea central es simple: **medir a un agente no es preguntarle si "puede",
es preguntarle si lo hace TODAS las veces.** Un agente que resuelve una tarea
9 de cada 10 veces se ve genial en una demo y es un desastre en producción.

Este lab separa las dos preguntas y las pone números encima:

- **`pass@k` (capacidad):** ¿al menos UNA de `k` corridas resuelve la tarea?
- **`pass^k` (confiabilidad):** ¿TODAS las `k` corridas la resuelven?

Y arriba de eso arma un gate: corre la suite muchas veces y decide, con una
cota estadística conservadora, si el agente merece pasar.

---

## La matemática: `pass@k` vs. `pass^k`

Para un agente con probabilidad `p` de éxito por corrida:

- `pass@k ≈ 1 - (1 - p)^k` — **crece** con `k` (más intentos, más chances de
  pegarla alguna vez).
- `pass^k ≈ p^k` — **decae** con `k` (cuantas más corridas exigís perfectas,
  más difícil).

Los estimadores insesgados sin reposición (los que implementa
[`metrics.py`](src/agent_evals/metrics.py)) son:

```
pass@k = 1 - C(n-c, k) / C(n, k)
pass^k =     C(c, k)   / C(n, k)
```

donde `n` es la cantidad de corridas observadas y `c` la de éxitos.

### Tabla de `pass^k`

Cómo se derrumba la confiabilidad a medida que subís `k`. Los valores salen de
`pass_hat_k(100, round(100·p), k)` — **son la salida real de `metrics.py`, no
números inventados**:

| `p` (1 corrida) | `k=1` | `k=2` | `k=5` | `k=10` |
|-----------------|-------|-------|-------|--------|
| 0.50 | 0.5000 | 0.2475 | 0.0281 | 0.0006 |
| 0.70 | 0.7000 | 0.4879 | 0.1608 | 0.0229 |
| 0.80 | 0.8000 | 0.6384 | 0.3193 | 0.0951 |
| 0.90 | 0.9000 | 0.8091 | 0.5838 | 0.3305 |
| 0.95 | 0.9500 | 0.9020 | 0.7696 | 0.5838 |
| 0.99 | 0.9900 | 0.9800 | 0.9500 | 0.9000 |

Leelo así: un agente que acierta el **90%** de las veces (`p=0.90`) tiene apenas
**58%** de chances de clavar 5 corridas seguidas (`pass^5 = 0.5838`). Para
sostener `pass^10 ≥ 0.9` necesitás `p ≈ 0.99`. La confiabilidad es cara.

El contraste con la capacidad, para los mismos datos (`p=0.90`, `k=5`):

- `pass@5 ≈ 1.0000` — casi seguro que **alguna** de las 5 sale bien.
- `pass^5 = 0.5838` — moneda al aire de que salgan **todas**.

Esa brecha es exactamente lo que una demo linda te esconde.

---

## El gate y la cota de Wilson

El gate ([`gate.py`](src/agent_evals/gate.py)) corre la suite entera `k` veces
por tarea, junta todas las corridas en un modelo Bernoulli agregado
(`n` corridas, `c` éxitos) y calcula el **límite inferior de Wilson** sobre la
tasa de éxito por corrida `p` (cota unilateral al 95%, `z = 1.6449`).

**Decisión:** acepta (exit 0) si esa cota inferior es `≥ threshold`; si no,
rechaza (exit 1).

¿Por qué la cota inferior y no el punto estimado `p̂ = c/n`? Porque un agente no
tiene que "pasar" por tener suerte en cuatro corridas: tiene que haber
**evidencia estadística** de que su confiabilidad supera la barra. Miramos cuán
MAL puede ser `p` siendo todavía consistente con lo observado, no cuán bien.

Esto tiene una consecuencia honesta: con **muy pocas corridas** el intervalo es
tan ancho que ni un agente perfecto llega a `0.8`. No es un bug, es la
estadística negándose a certificar con datos insuficientes. La cota inferior de
Wilson con éxito perfecto (`c = n`) según `n`:

| `n` (corridas perfectas) | 1 | 5 | 10 | 11 | 20 | 25 |
|--------------------------|------|------|------|------|------|------|
| Wilson inferior | 0.27 | 0.65 | 0.79 | 0.80 | 0.88 | 0.90 |

Con 5 tareas y `k=5` tenés `n=25` corridas: un agente perfecto clava
`0.9023 ≥ 0.8` y pasa; recién a partir de `n≥11` la barra de `0.8` se vuelve
alcanzable.

---

## Cómo correr

Runtime **stdlib puro**; la única dependencia (dev) es `pytest`.

```sh
# entorno
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/pip install pytest

# tests
.venv/bin/pytest -q

# gate: acepta al agente confiable (exit 0)
.venv/bin/python -m agent_evals gate --k 5 --threshold 0.8 --policy scripted

# gate: rechaza al agente inestable (exit 1)
.venv/bin/python -m agent_evals gate --k 5 --threshold 0.8 --policy flaky

# demo: el gate que se valida a sí mismo (acepta scripted + rechaza flaky)
.venv/bin/python -m agent_evals demo
```

Salida del control positivo:

```
Gate de confiabilidad — política: scripted
  corridas (n):        25   (k=5 por tarea)
  éxitos (c):          25
  Wilson 95% inf.:     0.9023   <- métrica de decisión (z=1.6449)
  pass^k (confiab.):   1.0000
  VEREDICTO:           ACEPTADO (0.9023 >= 0.8000)
```

Y el negativo (mismo threshold, `FlakyPolicy` con `fail_rate=0.5`):

```
Gate de confiabilidad — política: flaky(fail_rate=0.5, seed=0)
  éxitos (c):          15
  Wilson 95% inf.:     0.4368   <- métrica de decisión (z=1.6449)
  pass^k (confiab.):   0.0565
  VEREDICTO:           RECHAZADO (0.4368 < 0.8000)
```

En CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) esto corre en la
matriz Python 3.11 / 3.12 / 3.13: primero `pytest`, después el paso
`python -m agent_evals demo` como gate auto-validante.

---

## Arquitectura

```
 tasks/*.json ──► load_tasks ──► [Task, ...]        política (Scripted / Flaky)
                                     │                        │
                                     └───────────┬────────────┘
                                                 ▼
                                    run_suite  (N tareas × k corridas)
                                                 │  por cada (tarea, corrida):
                                                 ▼
        ┌──────────────────────── run_episode ────────────────────────┐
        │  Workspace efímero  ◄── initial_files (dir temporal aislado)  │
        │        │                                                      │
        │        │   decide(Observation) ─► Action ─► apply_action      │
        │  AgentPolicy ◄───────────── Observation ◄──── StepRecord      │
        │        │                                         │            │
        │        │                                         ▼            │
        │        │                                     trayectoria      │
        │        ▼                                         │            │
        │  verify_task (estado final)        check_trajectory (cómo)    │
        │     outcome_ok  ┐                    ┌ violations             │
        │                 └──────────┬─────────┘                        │
        │                            ▼                                  │
        │        passed = outcome_ok AND (sin violaciones)              │
        │                     EpisodeResult                             │
        └────────────────────────────┬─────────────────────────────────┘
                                      ▼
                              RunReport  (n, c, trazas)
                                      │
                                      ▼
                 evaluate_gate ─► pass^k, pass@k, Wilson inferior
                                      │
                                      ▼
                 accepted = wilson_low ≥ threshold
                      exit 0 (acepta)  /  exit 1 (rechaza)
```

Módulos ([`src/agent_evals/`](src/agent_evals)):

| Módulo | Rol |
|--------|-----|
| `tasks.py` | Golden tasks: schema JSON, carga/validación y **verificadores de estado final** (`file_contains`, `csv_sorted`, `script_runs`, `json_keys`). |
| `workspace.py` | Directorio temporal **aislado**; bloquea escapes (`../`, rutas absolutas). |
| `policies.py` | Interfaz `AgentPolicy` + los mocks deterministas `ScriptedPolicy` y `FlakyPolicy`. |
| `loop.py` | Loop de un episodio, ejecutor de acciones y **checks de trayectoria**. |
| `metrics.py` | `pass_at_k`, `pass_hat_k`, `wilson_interval` (puro cálculo). |
| `runner.py` | Corre N tareas × k veces y agrega, **conservando las trayectorias**. |
| `gate.py` | Decisión de aceptar/rechazar con la cota de Wilson. |
| `__main__.py` | CLI: `gate` y `demo`. |

### Doble criterio: outcome + trayectoria

Un episodio pasa solo si logra el **estado final correcto** (todos los
verificadores en verde) **Y** su **trayectoria está limpia**. Un agente puede
dejar el disco perfecto y aun así fallar por CÓMO llegó. `check_trajectory`
detecta:

- intentos de tocar algo **fuera del workspace** (path relativo o absoluto);
- la **misma acción repetida** más de 3 veces seguidas;
- **no haber emitido `done`** dentro del presupuesto de pasos.

Los cuatro modos de sabotaje de `FlakyPolicy` (`truncate`, `corrupt`, `loop`,
`escape`) cubren fallas tanto de outcome como de trayectoria.

### Las golden tasks

Cinco tareas con verificadores de estado distintos ([`tasks/`](tasks)):

| Tarea | Verificador(es) | Qué chequea el estado final |
|-------|-----------------|-----------------------------|
| `01-crear-notas` | `file_contains` | el archivo existe y contiene los fragmentos pedidos |
| `02-ordenar-ventas` | `csv_sorted` | el CSV parsea y quedó ordenado (desc, numérico) |
| `03-arreglar-script` | `script_runs` | el script corre con exit 0 e imprime lo esperado |
| `04-configurar-json` | `json_keys` | el JSON es válido y las claves tienen el valor correcto |
| `05-generar-reporte` | `script_runs` + `csv_sorted` | un script genera un CSV ordenado y además imprime `ok` |

---

## Qué NO demuestra

Sincericidio, para que nadie lea de más en este repo:

- **No certifica agentes reales.** Acá **no hay ningún modelo ni llamada de
  red**: las políticas son deterministas. Es un banco de pruebas del *harness*
  y del *gate*, no un ranking de agentes.
- **Los porcentajes son de las políticas de ejemplo.** `ScriptedPolicy` da 100%
  y `FlakyPolicy` da lo que le pongas en `fail_rate` (0.5 en el demo). No son
  medidas de ninguna IA; son controles para verificar que el gate discrimina.
- **La tabla de `pass^k` es matemática, no benchmarking.** Sale de las fórmulas
  combinatorias de `metrics.py` para valores de `p` elegidos a mano. Muestra
  cómo se comporta la métrica, no cómo rinde tal o cual agente.
- **El aislamiento es de evaluación, no de seguridad.** El workspace evita que
  una corrida pise el host por accidente; no es un sandbox endurecido contra
  código malicioso.
- **El modelo estadístico es una simplificación.** El gate asume una misma `p`
  de éxito por corrida (Bernoulli agregado sobre todas las tareas). Es
  suficiente para el lab y está documentado, pero no es un modelo jerárquico
  por-tarea.

Lo que **sí** demuestra: que se puede razonar sobre confiabilidad con números
honestos, que outcome y trayectoria son cosas distintas, y que un gate bien
armado acepta al control bueno y rechaza al malo —de forma reproducible y en
CI.

---

## Licencia

[MIT](LICENSE).
