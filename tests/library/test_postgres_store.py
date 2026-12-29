"""What is proper to the Postgres store: its tables, and the script that creates them."""

from __future__ import annotations

import pytest

from akgentic.tool.library.backends.postgres import PostgresLibraryStore
from akgentic.tool.scripts.init_db import main
from tests.library.conftest import make_memory

ENV_VAR = "DB_CONN_STRING_PERSISTENCE"


def test_the_script_keeps_the_records(postgres_dsn: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_VAR, postgres_dsn)
    store = PostgresLibraryStore(postgres_dsn)
    memory = make_memory()
    store.insert(memory)

    assert main() == 0
    assert store.get(memory.id) == memory


def test_a_store_is_built_without_a_connection() -> None:
    PostgresLibraryStore("not a connection string")


def test_the_script_needs_its_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)

    assert main() == 2


@pytest.mark.parametrize(
    ("dsn", "code"),
    [
        pytest.param("postgres://user:s3cret@localhost/db", 2, id="other-scheme"),
        pytest.param("postgresql://user:s3cret%@localhost/db", 1, id="malformed"),
        pytest.param("postgresql://user:a@s3cret@localhost/db", 1, id="unescaped-at"),
    ],
)
def test_the_script_never_prints_the_password(
    dsn: str,
    code: int,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv(ENV_VAR, dsn)

    assert main() == code

    output = capfd.readouterr()
    assert ENV_VAR in caplog.text
    assert "s3cret" not in caplog.text + output.out + output.err
