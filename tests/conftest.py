"""Fixtures compartidas: rutas del repo y la suite de tareas cargada."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_evals.tasks import Task, load_tasks

#: Raíz del repo (tests/ está un nivel debajo).
REPO_ROOT = Path(__file__).resolve().parents[1]
#: Directorio con las golden tasks *.json.
TASKS_DIR = REPO_ROOT / "tasks"


@pytest.fixture
def tasks_dir() -> Path:
    """Ruta al directorio de tareas del repo."""
    return TASKS_DIR


@pytest.fixture
def tasks() -> list[Task]:
    """Suite completa de golden tasks, cargada y validada."""
    return load_tasks(TASKS_DIR)
