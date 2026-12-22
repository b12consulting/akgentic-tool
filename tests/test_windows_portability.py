"""What must not depend on the platform: file bytes, rendered paths, the sandbox's user.

These specs run everywhere, but most can only fail on Windows.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from akgentic.tool.core.locks import atomic_write
from akgentic.tool.sandbox.docker import DockerBackend, _container_user
from akgentic.tool.workspace.documents.store import YamlDocumentStore
from akgentic.tool.workspace.lock import FileLockBackend, LockTicket
from akgentic.tool.workspace.read import _render_glob, _render_grep
from akgentic.tool.workspace.workspace import Filesystem

TREE_KEY = "u-alice/id/notes"
NON_ASCII = "é日本"


@pytest.fixture(autouse=True)
def _workspaces_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AKGENTIC_WORKSPACES_ROOT", str(tmp_path / "trees"))


def test_atomic_write_writes_text_as_its_utf8_bytes(tmp_path: Path) -> None:
    target = tmp_path / "record.yaml"

    atomic_write(target, f"{NON_ASCII}\n")

    assert target.read_bytes() == f"{NON_ASCII}\n".encode()


def test_a_record_holding_raw_utf8_is_read_back() -> None:
    """Written by hand: ``yaml.dump`` escapes non-ASCII, so a round trip proves nothing."""
    store = YamlDocumentStore()
    path = f"{NON_ASCII}.md"
    file = store._file(TREE_KEY, path)
    file.parent.mkdir(parents=True)
    file.write_bytes(f"path: {path}\n".encode())

    entry = store.get_document(TREE_KEY, path)

    assert entry is not None
    assert entry.path == path
    assert [summary.path for summary in store.list_summaries(TREE_KEY)] == [path]


def test_an_exec_marker_with_a_non_ascii_agent_name_is_read_back() -> None:
    backend = FileLockBackend()
    grant = backend.acquire(
        TREE_KEY, LockTicket(agent_id="a-1", agent_name=NON_ASCII, cmd="ls", budget_s=60)
    )

    held = backend.holder(TREE_KEY, 60)

    assert held is not None
    assert held.agent_name == NON_ASCII
    backend.release(TREE_KEY, grant.run_id)
    assert backend.holder(TREE_KEY, 60) is None


def test_a_childs_utf8_output_is_decoded() -> None:
    script = f"import sys; sys.stdout.buffer.write({NON_ASCII.encode()!r})"

    result = DockerBackend()._run([sys.executable, "-c", script], cwd=None, timeout=60)

    assert result.stdout == NON_ASCII


def test_glob_and_grep_render_forward_slashes(tmp_path: Path) -> None:
    workspace = Filesystem(str(tmp_path), "notes")
    workspace.write("docs/a.md", b"needle\n")

    assert _render_glob(workspace, "**/*.md", "", 10) == "docs/a.md"
    assert _render_grep(workspace, "needle", "", "", 10, 100) == "docs/a.md:1: needle"


def test_the_container_user_and_its_password_entry() -> None:
    expected = "1000:1000" if sys.platform == "win32" else f"{os.getuid()}:{os.getgid()}"
    assert _container_user() == expected

    passwd = Path(DockerBackend()._write_passwd_file())
    try:
        content = passwd.read_bytes()
    finally:
        passwd.unlink()

    assert f":x:{expected}:".encode() in content
    assert b"\r" not in content


def test_a_group_kill_ends_a_child_that_leads_no_group() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], text=True)
    try:
        DockerBackend._signal(child, True)
        assert child.wait(timeout=10) != 0
    finally:
        child.kill()
