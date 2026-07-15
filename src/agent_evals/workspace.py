"""Workspace efímero y aislado donde el agente ejecuta sus acciones.

Cada episodio recibe un directorio temporal propio con los archivos
iniciales de la tarea. Todas las rutas se resuelven contra esa raíz y
cualquier intento de salirse (``../``, rutas absolutas, symlinks que
apuntan afuera) levanta ``WorkspaceEscape``.

Ojo: esto es aislamiento de *evaluación* (que el agente no pise nada del
host por accidente), no un sandbox de seguridad endurecido.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType


class WorkspaceError(Exception):
    """Error genérico al operar sobre el workspace."""


class WorkspaceEscape(WorkspaceError):
    """El path apunta afuera de la raíz del workspace."""


@dataclass(frozen=True)
class ProcessResult:
    """Resultado de ejecutar un script dentro del workspace."""

    returncode: int
    stdout: str
    stderr: str


class Workspace:
    """Directorio temporal con las operaciones que el loop puede aplicar."""

    def __init__(self, initial_files: dict[str, str] | None = None) -> None:
        self.root: Path = Path(tempfile.mkdtemp(prefix="agent-evals-")).resolve()
        for relative, content in (initial_files or {}).items():
            self.write_file(relative, content)

    def _resolve(self, path: str) -> Path:
        """Resuelve ``path`` contra la raíz y rechaza cualquier escape."""
        if not path:
            raise WorkspaceError("el path no puede ser vacío")
        candidate = Path(path)
        if candidate.is_absolute():
            raise WorkspaceEscape(f"path absoluto no permitido: {path!r}")
        resolved = (self.root / candidate).resolve()
        if not resolved.is_relative_to(self.root):
            raise WorkspaceEscape(f"path fuera del workspace: {path!r}")
        return resolved

    def write_file(self, path: str, content: str) -> None:
        """Escribe un archivo de texto (crea subdirectorios si hace falta)."""
        target = self._resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def read_file(self, path: str) -> str:
        """Lee un archivo de texto dentro del workspace."""
        target = self._resolve(path)
        if not target.is_file():
            raise WorkspaceError(f"no existe el archivo: {path!r}")
        return target.read_text(encoding="utf-8")

    def run_python(self, path: str, timeout_s: float = 10.0) -> ProcessResult:
        """Ejecuta un script Python del workspace y captura su salida.

        Usa ``-I`` (modo aislado): sin site-packages del usuario ni
        variables de entorno de Python. El cwd es la raíz del workspace.
        Puede levantar ``subprocess.TimeoutExpired``; el loop lo maneja.
        """
        target = self._resolve(path)
        if not target.is_file():
            raise WorkspaceError(f"no existe el script: {path!r}")
        completed = subprocess.run(
            [sys.executable, "-I", str(target)],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return ProcessResult(completed.returncode, completed.stdout, completed.stderr)

    def close(self) -> None:
        """Borra el directorio temporal del episodio."""
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> "Workspace":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
