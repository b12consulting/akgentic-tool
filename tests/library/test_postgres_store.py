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


def test_the_script_reports_a_database_that_does_not_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_VAR, "postgresql://user@127.0.0.1:1/db")

    assert main() == 1


def test_the_script_refuses_another_scheme_without_printing_it(
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv(ENV_VAR, "postgres://user:s3cret@localhost/db")

    assert main() == 2

    output = capfd.readouterr()
    assert ENV_VAR in caplog.text
    assert "s3cret" not in caplog.text + output.out + output.err
