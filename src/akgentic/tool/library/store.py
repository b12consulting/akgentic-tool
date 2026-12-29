"""The store protocol, and the store that the host registered."""

from __future__ import annotations

import uuid
from typing import Protocol

from .models import AnyRecord, MemoryRecord, ScopeMatch, SkillSummary


class LibraryStore(Protocol):
    """Reads and writes. The rules are in ``Library``, except the two of ``update``."""

    def find_memories(
        self, *, owners: list[str], match: ScopeMatch | None = None
    ) -> list[MemoryRecord]:
        """Return the memories of *owners*, hidden ones included. No *match* returns all."""
        ...

    def find_skills(
        self, *, owners: list[str], match: ScopeMatch | None = None
    ) -> list[SkillSummary]:
        """Return the skills of *owners*, without their content. No *match* returns all."""
        ...

    def get(self, record_id: uuid.UUID) -> AnyRecord | None:
        """Return the current version of a record."""
        ...

    def insert(self, record: AnyRecord) -> None:
        """Add a record. Raises ``NameTakenError`` as ``update`` does."""
        ...

    def update(self, record: AnyRecord, *, expected_version: int) -> bool:
        """Replace a record if its stored version is *expected_version*, in one step.

        Returns ``False`` when it is not, or when the record is gone. Raises
        ``NameTakenError`` when another skill has the same owner, conditions and name.
        """
        ...

    def remove(self, record_id: uuid.UUID) -> None:
        """Remove a record, but not its earlier versions."""
        ...

    def save_version(self, record: AnyRecord) -> None:
        """Keep a copy of *record* under its version, replacing an existing one."""
        ...

    def list_versions(self, record_id: uuid.UUID) -> list[AnyRecord]:
        """Return the saved versions, newest first."""
        ...

    def remove_versions(self, record_id: uuid.UUID, *, keep: int = 0) -> None:
        """Remove the saved versions, except the *keep* newest."""
        ...


_store: LibraryStore | None = None


def register_library_store(store: LibraryStore) -> None:
    """Set the store of this process, replacing the previous one."""
    global _store
    _store = store


def unregister_library_store() -> None:
    """Forget the store of this process. For tests."""
    global _store
    _store = None


def get_library_store() -> LibraryStore | None:
    """Return the store of this process, or ``None`` when the host registered none."""
    return _store
