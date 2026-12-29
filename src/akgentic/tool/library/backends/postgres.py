"""The library in a Postgres database, with one row per record."""

from __future__ import annotations

import uuid
from pathlib import Path

from nagra import Schema, Transaction  # type: ignore[import-untyped]
from psycopg.errors import UniqueViolation
from psycopg.types.json import Json

from ..models import AnyRecord, MemoryRecord, ScopeMatch, SkillSummary
from ._records import columns, name_taken, read_record, read_summary

_SCHEMA = Path(__file__).with_name("postgres_schema.toml")
_MEMORIES = "library_memories"
_SKILLS = "library_skills"


def init_db(dsn: str) -> None:
    """Create the missing tables and indexes. A deployment step: no store calls it."""
    schema = Schema()  # Never ``Schema.default``, which other packages fill.
    schema.load_toml(_SCHEMA)
    with Transaction(dsn) as transaction:
        schema.create_tables(trn=transaction)
        transaction.execute(
            f"CREATE INDEX IF NOT EXISTS library_memories_owner_idx ON {_MEMORIES} (owner)"
        )


class PostgresLibraryStore:
    """A ``LibraryStore`` in the database of *dsn*, whose tables ``init_db`` created."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def find_memories(
        self, *, owners: list[str], match: ScopeMatch | None = None
    ) -> list[MemoryRecord]:
        """See ``LibraryStore``."""
        records = map(read_record, self._find("data", _MEMORIES, owners, match))
        return [record for record in records if isinstance(record, MemoryRecord)]

    def find_skills(
        self, *, owners: list[str], match: ScopeMatch | None = None
    ) -> list[SkillSummary]:
        """See ``LibraryStore``."""
        # The cast is needed: Nagra creates a ``json`` column, even for ``jsonb``.
        found = self._find("data::jsonb - 'content'", _SKILLS, owners, match)
        return [read_summary(data) for data in found]

    def get(self, record_id: uuid.UUID) -> AnyRecord | None:
        """See ``LibraryStore``."""
        found = self._select(
            f"SELECT data FROM {_MEMORIES} WHERE id = %s "
            f"UNION ALL SELECT data FROM {_SKILLS} WHERE id = %s",
            [record_id, record_id],
        )
        return read_record(found[0]) if found else None

    def insert(self, record: AnyRecord) -> None:
        """See ``LibraryStore``."""
        row = {"id": record.id, **_row(record)}
        marks = ", ".join(["%s"] * len(row))
        self._write(
            record,
            f"INSERT INTO {_table(record)} ({', '.join(row)}) VALUES ({marks}) RETURNING id",
            [*row.values()],
        )

    def update(self, record: AnyRecord, *, expected_version: int) -> bool:
        """See ``LibraryStore``."""
        row = _row(record)
        changes = ", ".join(f"{column} = %s" for column in row)
        return self._write(
            record,
            f"UPDATE {_table(record)} SET {changes} WHERE id = %s AND version = %s RETURNING id",
            [*row.values(), record.id, expected_version],
        )

    def remove(self, record_id: uuid.UUID) -> None:
        """See ``LibraryStore``."""
        with Transaction(self._dsn) as transaction:
            for table in (_MEMORIES, _SKILLS):
                transaction.execute(f"DELETE FROM {table} WHERE id = %s", [record_id])

    def save_version(self, record: AnyRecord) -> None:
        """See ``LibraryStore``."""
        with Transaction(self._dsn) as transaction:
            transaction.execute(
                "INSERT INTO library_versions (record_id, version, data) VALUES (%s, %s, %s) "
                "ON CONFLICT (record_id, version) DO UPDATE SET data = EXCLUDED.data",
                [record.id, record.version, Json(record.model_dump(mode="json"))],
            )

    def list_versions(self, record_id: uuid.UUID) -> list[AnyRecord]:
        """See ``LibraryStore``."""
        found = self._select(
            "SELECT data FROM library_versions WHERE record_id = %s ORDER BY version DESC",
            [record_id],
        )
        return [read_record(data) for data in found]

    def remove_versions(self, record_id: uuid.UUID, *, keep: int = 0) -> None:
        """See ``LibraryStore``."""
        with Transaction(self._dsn) as transaction:
            transaction.execute(
                "DELETE FROM library_versions WHERE record_id = %s AND version NOT IN ("
                "SELECT version FROM library_versions WHERE record_id = %s "
                "ORDER BY version DESC LIMIT %s)",
                [record_id, record_id, keep],
            )

    def _find(
        self, selected: str, table: str, owners: list[str], match: ScopeMatch | None
    ) -> list[dict[str, object]]:
        sql = f"SELECT {selected} FROM {table} WHERE owner = ANY(%s)"
        parameters: list[object] = [owners]
        if match is not None:
            sql += " AND scope_id = ANY(%s) AND metadata_key = ANY(%s)"
            parameters += [["", *match.scope_ids], ["", *match.metadata_keys]]
        return self._select(sql, parameters)

    def _select(self, sql: str, parameters: list[object]) -> list[dict[str, object]]:
        """Return the only column of each row."""
        with Transaction(self._dsn) as transaction:
            return [data for (data,) in transaction.execute(sql, parameters)]

    def _write(self, record: AnyRecord, sql: str, parameters: list[object]) -> bool:
        """Return whether *sql* wrote a row."""
        try:
            with Transaction(self._dsn) as transaction:
                return transaction.execute(sql, parameters).fetchone() is not None
        except UniqueViolation as error:
            if isinstance(record, MemoryRecord):
                raise
            raise name_taken(record) from error


def _table(record: AnyRecord) -> str:
    return _MEMORIES if isinstance(record, MemoryRecord) else _SKILLS


def _row(record: AnyRecord) -> dict[str, object]:
    values = columns(record)
    return {**values, "data": Json(values["data"])}
