"""The library in a folder, with one YAML file per record."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

import yaml

from akgentic.core.utils.deserializer import deserialize_object
from akgentic.tool.core.locks import LOCKS_DIR_NAME, atomic_write, hold

from ..errors import NameTakenError
from ..models import (
    AnyRecord,
    LibraryRecord,
    MemoryRecord,
    ScopeMatch,
    SkillRecord,
    SkillSummary,
)

_MEMORIES = "memories"
_SKILLS = "skills"
_VERSIONS = "versions"


class YamlLibraryStore:
    """A ``LibraryStore`` in *root*, which is created at the first write.

    One lock covers every write: a unique name needs a look at all the skills.
    Reads take none, because a file is replaced in one step.
    """

    def __init__(self, root: Path) -> None:
        self._root = root

    def find_memories(
        self, *, owners: list[str], match: ScopeMatch | None = None
    ) -> list[MemoryRecord]:
        """See ``LibraryStore``."""
        return [
            record
            for record in _read_all(self._root / _MEMORIES, _record)
            if isinstance(record, MemoryRecord) and _is_selected(record, owners, match)
        ]

    def find_skills(
        self, *, owners: list[str], match: ScopeMatch | None = None
    ) -> list[SkillSummary]:
        """See ``LibraryStore``."""
        skills = _read_all(self._root / _SKILLS, _summary)
        return [skill for skill in skills if _is_selected(skill, owners, match)]

    def get(self, record_id: uuid.UUID) -> AnyRecord | None:
        """See ``LibraryStore``."""
        name = f"{record_id}.yaml"
        memory = _read(self._root / _MEMORIES / name, _record)
        return memory or _read(self._root / _SKILLS / name, _record)

    def insert(self, record: AnyRecord) -> None:
        """See ``LibraryStore``."""
        with self._lock():
            self._check_name(record)
            _write(self._path(record), record)

    def update(self, record: AnyRecord, *, expected_version: int) -> bool:
        """See ``LibraryStore``."""
        with self._lock():
            stored = self.get(record.id)
            if stored is None or stored.version != expected_version:
                return False
            self._check_name(record)
            _write(self._path(record), record)
            return True

    def remove(self, record_id: uuid.UUID) -> None:
        """See ``LibraryStore``."""
        with self._lock():
            for kind in (_MEMORIES, _SKILLS):
                (self._root / kind / f"{record_id}.yaml").unlink(missing_ok=True)

    def save_version(self, record: AnyRecord) -> None:
        """See ``LibraryStore``."""
        with self._lock():
            _write(self._versions(record.id) / f"{record.version}.yaml", record)

    def list_versions(self, record_id: uuid.UUID) -> list[AnyRecord]:
        """See ``LibraryStore``."""
        versions = _read_all(self._versions(record_id), _record)
        return sorted(versions, key=lambda record: record.version, reverse=True)

    def remove_versions(self, record_id: uuid.UUID, *, keep: int = 0) -> None:
        """See ``LibraryStore``."""
        with self._lock():
            paths = self._versions(record_id).glob("*.yaml")
            for path in sorted(paths, key=lambda path: int(path.stem), reverse=True)[keep:]:
                path.unlink()

    def _lock(self) -> AbstractContextManager[None]:
        """Hold the store's lock. Not reentrant: one public method takes it once."""
        return hold([self._root / LOCKS_DIR_NAME / "library"], on_failure=_raise)

    def _path(self, record: AnyRecord) -> Path:
        kind = _MEMORIES if isinstance(record, MemoryRecord) else _SKILLS
        return self._root / kind / f"{record.id}.yaml"

    def _versions(self, record_id: uuid.UUID) -> Path:
        return self._root / _VERSIONS / str(record_id)

    def _check_name(self, record: AnyRecord) -> None:
        """Refuse a skill whose owner, conditions and name are taken. The lock is held."""
        if isinstance(record, MemoryRecord):
            return
        for other in _read_all(self._root / _SKILLS, _summary):
            if other.id != record.id and _unique_key(other) == _unique_key(record):
                raise NameTakenError(
                    f"A skill named '{record.name}' already exists with the same conditions."
                )


def _raise(error: OSError) -> None:
    """``hold`` would otherwise continue without the lock."""
    raise error


def _unique_key(skill: SkillSummary) -> tuple[str, str, str, str]:
    return skill.owner, skill.scope.scope_id, skill.scope.metadata_key, skill.name


def _is_selected(record: LibraryRecord, owners: list[str], match: ScopeMatch | None) -> bool:
    return record.owner in owners and (match is None or match.matches(record.scope))


def _write(path: Path, record: AnyRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, yaml.safe_dump(record.model_dump(mode="json")))


def _read[R](path: Path, parse: Callable[[dict[str, object]], R]) -> R | None:
    """Return the record in *path*, or ``None`` if there is none. A damaged file raises."""
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return None
    return parse(yaml.safe_load(payload))


def _read_all[R](folder: Path, parse: Callable[[dict[str, object]], R]) -> list[R]:
    """Return the records in *folder*, without those removed since it was listed."""
    records = (_read(path, parse) for path in folder.glob("*.yaml"))
    return [record for record in records if record is not None]


def _summary(data: dict[str, object]) -> SkillSummary:
    """Drop the content, and the tag that would make this a full ``SkillRecord``."""
    kept = {key: value for key, value in data.items() if key not in ("content", "__model__")}
    return SkillSummary.model_validate(kept)


def _record(data: dict[str, object]) -> AnyRecord:
    """Return the class that the tag names. ``model_validate`` refuses a subclass here."""
    record = deserialize_object(data)
    if not isinstance(record, MemoryRecord | SkillRecord):
        raise ValueError("The file holds neither a memory nor a skill.")
    return record
