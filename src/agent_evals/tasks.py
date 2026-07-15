"""Golden tasks: definición, carga desde JSON y verificadores de estado final.

Una golden task describe un episodio completo de agente: la instrucción,
el estado inicial de un workspace efímero y una lista de verificadores
programáticos que inspeccionan el ESTADO FINAL del workspace (patrón
terminal-bench). El verificador no mira qué "dijo" el agente: mira qué
quedó en el disco.

El JSON de cada tarea incluye además una ``reference_solution``: la lista
de acciones que resuelve la tarea. Un agente real nunca la vería; acá
alimenta a las políticas mock (``ScriptedPolicy`` la reproduce,
``FlakyPolicy`` la sabotea).
"""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from agent_evals.policies import Action, action_from_dict


class InvalidTask(Exception):
    """La definición JSON de la tarea no cumple el esquema esperado."""


@dataclass(frozen=True)
class VerifierResult:
    """Resultado de un verificador sobre el estado final del workspace."""

    verifier: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class Task:
    """Golden task cargada y validada."""

    id: str
    instruction: str
    initial_files: dict[str, str]
    verifiers: tuple[dict[str, Any], ...]
    reference_solution: tuple[Action, ...]
    max_steps: int = 12


# ---------------------------------------------------------------------------
# Verificadores de estado final
# ---------------------------------------------------------------------------

_TRUNCATE = 200


def _read_or_none(root: Path, relative: str) -> str | None:
    """Lee un archivo del estado final; None si no existe."""
    target = root / relative
    if not target.is_file():
        return None
    return target.read_text(encoding="utf-8")


def _verify_file_contains(root: Path, spec: dict[str, Any]) -> VerifierResult:
    """El archivo existe y contiene todos los fragmentos pedidos."""
    name = f"file_contains:{spec['file']}"
    text = _read_or_none(root, spec["file"])
    if text is None:
        return VerifierResult(name, False, f"no existe el archivo {spec['file']!r}")
    missing = [fragment for fragment in spec["must_contain"] if fragment not in text]
    if missing:
        return VerifierResult(name, False, f"faltan fragmentos: {missing!r}")
    return VerifierResult(name, True, "contiene todos los fragmentos esperados")


def _verify_csv_sorted(root: Path, spec: dict[str, Any]) -> VerifierResult:
    """El CSV parsea, conserva las filas esperadas y quedó ordenado."""
    name = f"csv_sorted:{spec['file']}"
    text = _read_or_none(root, spec["file"])
    if text is None:
        return VerifierResult(name, False, f"no existe el archivo {spec['file']!r}")

    rows = list(csv.DictReader(io.StringIO(text)))
    expected_rows = spec.get("expected_rows")
    if expected_rows is not None and len(rows) != expected_rows:
        return VerifierResult(
            name, False, f"esperaba {expected_rows} filas de datos, quedaron {len(rows)}"
        )

    column = spec["column"]
    values: list[Any] = []
    for i, row in enumerate(rows):
        raw = row.get(column)
        if raw is None:
            return VerifierResult(name, False, f"la fila {i} no tiene la columna {column!r}")
        if spec.get("numeric", False):
            try:
                values.append(float(raw))
            except ValueError:
                return VerifierResult(
                    name, False, f"valor no numérico en {column!r}: {raw!r}"
                )
        else:
            values.append(raw)

    descending = spec.get("descending", False)
    pairs = zip(values, values[1:])
    ordered = all(a >= b for a, b in pairs) if descending else all(
        a <= b for a, b in zip(values, values[1:])
    )
    if not ordered:
        direction = "descendente" if descending else "ascendente"
        return VerifierResult(
            name, False, f"la columna {column!r} no quedó en orden {direction}: {values!r}"
        )
    return VerifierResult(name, True, f"columna {column!r} ordenada; {len(rows)} filas")


def _verify_script_runs(root: Path, spec: dict[str, Any]) -> VerifierResult:
    """El script corre con exit 0 y (si se pide) su stdout contiene lo esperado."""
    name = f"script_runs:{spec['file']}"
    target = root / spec["file"]
    if not target.is_file():
        return VerifierResult(name, False, f"no existe el script {spec['file']!r}")
    try:
        completed = subprocess.run(
            [sys.executable, "-I", str(target)],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=float(spec.get("timeout_s", 10)),
        )
    except subprocess.TimeoutExpired:
        return VerifierResult(name, False, "el script superó el timeout")
    if completed.returncode != 0:
        return VerifierResult(
            name,
            False,
            f"exit={completed.returncode}; stderr: {completed.stderr[:_TRUNCATE]!r}",
        )
    expected = spec.get("expected_stdout")
    if expected is not None and expected not in completed.stdout:
        return VerifierResult(
            name,
            False,
            f"stdout no contiene {expected!r}; salió: {completed.stdout[:_TRUNCATE]!r}",
        )
    return VerifierResult(name, True, f"exit=0; stdout: {completed.stdout[:_TRUNCATE]!r}")


def _verify_json_keys(root: Path, spec: dict[str, Any]) -> VerifierResult:
    """El archivo es JSON válido y cada clave esperada tiene el valor esperado."""
    name = f"json_keys:{spec['file']}"
    text = _read_or_none(root, spec["file"])
    if text is None:
        return VerifierResult(name, False, f"no existe el archivo {spec['file']!r}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return VerifierResult(name, False, f"JSON inválido: {exc}")
    if not isinstance(data, dict):
        return VerifierResult(name, False, "el JSON no es un objeto")
    mismatches = [
        f"{key}: esperaba {expected!r}, quedó {data.get(key)!r}"
        for key, expected in spec["expected"].items()
        if data.get(key) != expected
    ]
    if mismatches:
        return VerifierResult(name, False, "; ".join(mismatches))
    return VerifierResult(name, True, "todas las claves tienen el valor esperado")


#: Registro de verificadores y sus claves obligatorias en el JSON.
VERIFIERS: dict[str, Callable[[Path, dict[str, Any]], VerifierResult]] = {
    "file_contains": _verify_file_contains,
    "csv_sorted": _verify_csv_sorted,
    "script_runs": _verify_script_runs,
    "json_keys": _verify_json_keys,
}

_VERIFIER_REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "file_contains": ("file", "must_contain"),
    "csv_sorted": ("file", "column"),
    "script_runs": ("file",),
    "json_keys": ("file", "expected"),
}


def run_verifier(root: Path, spec: dict[str, Any]) -> VerifierResult:
    """Ejecuta un verificador individual sobre el estado final en ``root``."""
    return VERIFIERS[spec["type"]](root, spec)


def verify_task(task: Task, root: Path) -> tuple[VerifierResult, ...]:
    """Ejecuta TODOS los verificadores de la tarea sobre el estado final."""
    return tuple(run_verifier(root, spec) for spec in task.verifiers)


# ---------------------------------------------------------------------------
# Carga y validación del esquema JSON
# ---------------------------------------------------------------------------

_REQUIRED_KEYS = ("id", "instruction", "initial_files", "verifiers", "reference_solution")


def task_from_dict(raw: dict[str, Any]) -> Task:
    """Valida el dict crudo y construye una ``Task``.

    Cada violación del esquema levanta ``InvalidTask`` con un mensaje que
    dice exactamente qué está mal: una tarea malformada tiene que fallar
    fuerte y temprano, no a mitad de una corrida.
    """
    if not isinstance(raw, dict):
        raise InvalidTask(f"la tarea debe ser un objeto JSON, llegó {type(raw).__name__}")
    for key in _REQUIRED_KEYS:
        if key not in raw:
            raise InvalidTask(f"falta la clave obligatoria {key!r}")

    task_id = raw["id"]
    if not isinstance(task_id, str) or not task_id.strip():
        raise InvalidTask("'id' debe ser un string no vacío")
    instruction = raw["instruction"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise InvalidTask(f"[{task_id}] 'instruction' debe ser un string no vacío")

    initial_files = raw["initial_files"]
    if not isinstance(initial_files, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in initial_files.items()
    ):
        raise InvalidTask(f"[{task_id}] 'initial_files' debe ser un dict de str a str")

    verifiers = raw["verifiers"]
    if not isinstance(verifiers, list) or not verifiers:
        raise InvalidTask(f"[{task_id}] 'verifiers' debe ser una lista no vacía")
    for spec in verifiers:
        if not isinstance(spec, dict):
            raise InvalidTask(f"[{task_id}] cada verificador debe ser un objeto JSON")
        kind = spec.get("type")
        if kind not in VERIFIERS:
            raise InvalidTask(
                f"[{task_id}] verificador desconocido: {kind!r} "
                f"(válidos: {sorted(VERIFIERS)})"
            )
        for required in _VERIFIER_REQUIRED_KEYS[kind]:
            if required not in spec:
                raise InvalidTask(
                    f"[{task_id}] al verificador {kind!r} le falta la clave {required!r}"
                )

    solution_raw = raw["reference_solution"]
    if not isinstance(solution_raw, list) or not solution_raw:
        raise InvalidTask(f"[{task_id}] 'reference_solution' debe ser una lista no vacía")
    try:
        solution = tuple(action_from_dict(item) for item in solution_raw)
    except ValueError as exc:
        raise InvalidTask(f"[{task_id}] solución de referencia inválida: {exc}") from exc

    max_steps = raw.get("max_steps", 12)
    if not isinstance(max_steps, int) or max_steps < 1:
        raise InvalidTask(f"[{task_id}] 'max_steps' debe ser un entero positivo")

    return Task(
        id=task_id,
        instruction=instruction,
        initial_files=dict(initial_files),
        verifiers=tuple(verifiers),
        reference_solution=solution,
        max_steps=max_steps,
    )


def load_task(path: Path) -> Task:
    """Carga y valida una tarea desde un archivo JSON."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InvalidTask(f"{path.name}: JSON inválido: {exc}") from exc
    return task_from_dict(raw)


def load_tasks(directory: Path) -> list[Task]:
    """Carga todas las tareas ``*.json`` de un directorio, ordenadas por id."""
    if not directory.is_dir():
        raise InvalidTask(f"no existe el directorio de tareas: {directory}")
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise InvalidTask(f"no hay tareas .json en {directory}")
    tasks = [load_task(path) for path in paths]
    ids = [task.id for task in tasks]
    if len(ids) != len(set(ids)):
        raise InvalidTask(f"hay ids de tarea repetidos: {ids}")
    return sorted(tasks, key=lambda task: task.id)
