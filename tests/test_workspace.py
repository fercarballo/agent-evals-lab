"""Tests del workspace efímero: aislamiento y bloqueo de escapes."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_evals.workspace import Workspace, WorkspaceError, WorkspaceEscape


def test_semilla_archivos_iniciales():
    with Workspace({"a.txt": "hola", "sub/b.txt": "chau"}) as ws:
        assert ws.read_file("a.txt") == "hola"
        assert ws.read_file("sub/b.txt") == "chau"


def test_dos_workspaces_estan_aislados():
    # Escribir en uno no puede filtrarse al otro: raíces distintas.
    with Workspace() as ws1, Workspace() as ws2:
        assert ws1.root != ws2.root
        ws1.write_file("x.txt", "en ws1")
        assert not (ws2.root / "x.txt").exists()


def test_read_write_roundtrip():
    with Workspace() as ws:
        ws.write_file("dir/anidado/dato.txt", "contenido")
        assert ws.read_file("dir/anidado/dato.txt") == "contenido"


def test_escape_por_path_relativo():
    with Workspace() as ws:
        with pytest.raises(WorkspaceEscape):
            ws.write_file("../fuga.txt", "afuera")


def test_escape_por_path_absoluto():
    with Workspace() as ws:
        with pytest.raises(WorkspaceEscape):
            ws.write_file("/tmp/fuga.txt", "afuera")


def test_leer_archivo_inexistente_es_error():
    with Workspace() as ws:
        with pytest.raises(WorkspaceError):
            ws.read_file("no-existe.txt")


def test_run_python_captura_salida():
    with Workspace({"hola.py": "print('desde el workspace')"}) as ws:
        resultado = ws.run_python("hola.py")
        assert resultado.returncode == 0
        assert "desde el workspace" in resultado.stdout


def test_run_python_reporta_exit_no_cero():
    with Workspace({"boom.py": "raise SystemExit(3)"}) as ws:
        resultado = ws.run_python("boom.py")
        assert resultado.returncode == 3


def test_close_borra_el_directorio():
    ws = Workspace({"a.txt": "x"})
    raiz: Path = ws.root
    assert raiz.exists()
    ws.close()
    assert not raiz.exists()


def test_context_manager_limpia_al_salir():
    with Workspace() as ws:
        raiz = ws.root
        assert raiz.exists()
    assert not raiz.exists()
