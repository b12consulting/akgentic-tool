"""Text is UTF-8 whatever the host's default encoding is.

The specs run in a child under an ASCII locale. In this process the default is already
UTF-8 on most hosts, so a missing ``encoding=`` would go unseen.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_PRELUDE = r"""
import locale, sys
from pathlib import Path

assert locale.getpreferredencoding(False).lower().replace("-", "") != "utf8"
TREE_KEY = "u-alice/id/notes"
NON_ASCII = "\u00e9\u65e5\u672c"
"""

_RECORD = r"""
from akgentic.tool.workspace.documents.store import YamlDocumentStore

store = YamlDocumentStore()
file = store._file(TREE_KEY, NON_ASCII)
file.parent.mkdir(parents=True)
# By hand: ``yaml.dump`` escapes non-ASCII, so a round trip proves nothing.
file.write_bytes(f"path: {NON_ASCII}\n".encode("utf-8"))
entry = store.get_document(TREE_KEY, NON_ASCII)
assert entry is not None and entry.path == NON_ASCII
assert [summary.path for summary in store.list_summaries(TREE_KEY)] == [NON_ASCII]
"""

_MARKER = r"""
from akgentic.tool.workspace.lock import FileLockBackend, LockTicket

backend = FileLockBackend()
grant = backend.acquire(
    TREE_KEY, LockTicket(agent_id="a-1", agent_name=NON_ASCII, cmd="ls", budget_s=60)
)
held = backend.holder(TREE_KEY, 60)
assert held is not None and held.agent_name == NON_ASCII
backend.release(TREE_KEY, grant.run_id)
assert backend.holder(TREE_KEY, 60) is None
"""

_ATOMIC_WRITE = r"""
from akgentic.tool.core.locks import atomic_write

target = Path(sys.argv[1]) / "record.yaml"
atomic_write(target, NON_ASCII)
assert target.read_bytes() == NON_ASCII.encode("utf-8")
"""

_CHILD_OUTPUT = r"""
from akgentic.tool.sandbox.docker import DockerBackend

script = f"import sys; sys.stdout.buffer.write({NON_ASCII.encode('utf-8')!r})"
result = DockerBackend()._run([sys.executable, "-c", script], cwd=None, timeout=60)
assert result.stdout == NON_ASCII
"""


@pytest.mark.parametrize(
    "body",
    [_RECORD, _MARKER, _ATOMIC_WRITE, _CHILD_OUTPUT],
    ids=["document-record", "exec-marker", "atomic-write", "child-output"],
)
def test_text_is_utf8_under_an_ascii_locale(tmp_path: Path, body: str) -> None:
    script = tmp_path / "child.py"
    script.write_text(textwrap.dedent(_PRELUDE + body), encoding="utf-8")
    env = {
        **os.environ,
        "AKGENTIC_WORKSPACES_ROOT": str(tmp_path / "trees"),
        "LC_ALL": "C",
        "PYTHONUTF8": "0",
        "PYTHONCOERCECLOCALE": "0",
    }

    child = subprocess.run(
        [sys.executable, str(script), str(tmp_path)], capture_output=True, text=True, env=env
    )

    assert child.returncode == 0, child.stderr
