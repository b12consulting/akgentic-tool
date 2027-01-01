"""The library in a Mongo database, with one document per record."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from ..models import AnyRecord, MemoryRecord, ScopeMatch, SkillSummary
from ._records import columns, name_taken, read_record, read_summary


class MongoLibraryStore:
    """A ``LibraryStore`` in *db*. Creates its indexes, and raises if it cannot:
    the unique ones are what refuses a second record.
    """

    def __init__(self, db: Database[Any]) -> None:
        self._memories = db["library_memories"]
        self._skills = db["library_skills"]
        self._versions = db["library_versions"]
        self._memories.create_index("owner")
        self._skills.create_index(
            [("owner", 1), ("scope_id", 1), ("metadata_key", 1), ("name", 1)], unique=True
        )
        self._versions.create_index([("record_id", 1), ("version", 1)], unique=True)

    def find_memories(
        self, *, owners: list[str], match: ScopeMatch | None = None
    ) -> list[MemoryRecord]:
        """See ``LibraryStore``."""
        found = self._memories.find(_filter(owners, match))
        records = (read_record(document["data"]) for document in found)
        return [record for record in records if isinstance(record, MemoryRecord)]

    def find_skills(
        self, *, owners: list[str], match: ScopeMatch | None = None
    ) -> list[SkillSummary]:
        """See ``LibraryStore``."""
        found = self._skills.find(_filter(owners, match), {"data.content": 0})
        return [read_summary(document["data"]) for document in found]

    def get(self, record_id: uuid.UUID) -> AnyRecord | None:
        """See ``LibraryStore``."""
        key = {"_id": str(record_id)}
        document = self._memories.find_one(key) or self._skills.find_one(key)
        return read_record(document["data"]) if document else None

    def insert(self, record: AnyRecord) -> None:
        """See ``LibraryStore``."""
        with _name_check(record):
            self._collection(record).insert_one({"_id": str(record.id), **columns(record)})

    def update(self, record: AnyRecord, *, expected_version: int) -> bool:
        """See ``LibraryStore``."""
        expected = {"_id": str(record.id), "version": expected_version}
        with _name_check(record):
            result = self._collection(record).replace_one(expected, columns(record))
        return result.matched_count == 1

    def remove(self, record_id: uuid.UUID) -> None:
        """See ``LibraryStore``."""
        for collection in (self._memories, self._skills):
            collection.delete_one({"_id": str(record_id)})

    def save_version(self, record: AnyRecord) -> None:
        """See ``LibraryStore``."""
        key = {"record_id": str(record.id), "version": record.version}
        document = {**key, "data": record.model_dump(mode="json")}
        self._versions.replace_one(key, document, upsert=True)

    def list_versions(self, record_id: uuid.UUID) -> list[AnyRecord]:
        """See ``LibraryStore``."""
        found = self._versions.find({"record_id": str(record_id)}).sort("version", -1)
        return [read_record(document["data"]) for document in found]

    def remove_versions(self, record_id: uuid.UUID, *, keep: int = 0) -> None:
        """See ``LibraryStore``."""
        key = {"record_id": str(record_id)}
        for newest in self._versions.find(key).sort("version", -1).skip(keep).limit(1):
            self._versions.delete_many({**key, "version": {"$lte": newest["version"]}})

    def _collection(self, record: AnyRecord) -> Collection[Any]:
        return self._memories if isinstance(record, MemoryRecord) else self._skills


@contextmanager
def _name_check(record: AnyRecord) -> Iterator[None]:
    """Raise ``NameTakenError`` when the unique index refuses a skill."""
    try:
        yield
    except DuplicateKeyError as error:
        if isinstance(record, MemoryRecord):
            raise
        raise name_taken(record) from error


def _filter(owners: list[str], match: ScopeMatch | None) -> dict[str, object]:
    selected: dict[str, object] = {"owner": {"$in": owners}}
    if match is not None:
        selected["scope_id"] = {"$in": ["", *match.scope_ids]}
        selected["metadata_key"] = {"$in": ["", *match.metadata_keys]}
    return selected
