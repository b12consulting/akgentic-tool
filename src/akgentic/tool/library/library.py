"""``Library``: every rule on memories and skills, for the cards and for the API."""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime

from .errors import NotAllowedError, RecordChangedError, RecordNotFoundError, RuleRefusedError
from .models import (
    SCOPE_ID_PATTERN,
    SHARED_SCOPE,
    AnyRecord,
    Caller,
    LibraryRecord,
    MemoryRecord,
    MemorySelection,
    Scope,
    ScopeMatch,
    SkillRecord,
    SkillSelection,
    SkillSummary,
)
from .store import LibraryStore

MAX_TEXT = 300
MAX_CONTENT = 20_000
MAX_NAME = 100
MAX_DESCRIPTION = 300
MAX_TAG = 100
KEPT_VERSIONS = 20

# Owner, scope id, metadata key and name share one Postgres index entry, which holds
# 2,704 bytes at most. These two limits are therefore in bytes.
MAX_OWNER_BYTES = 255
MAX_METADATA_KEY_BYTES = 1024

# NUL and lone surrogates. Postgres stores some of them, and then fails to read a list.
_NOT_STORABLE = re.compile(r"[\x00\ud800-\udfff]")


class Library:
    """Applies every rule over *store*. The checks run in this order: found, allowed,
    unchanged, rules. A user never learns a rule about a record they may not change.
    """

    def __init__(self, store: LibraryStore) -> None:
        self._store = store

    # --- Choosing ---

    def select_memories(
        self,
        user_id: str,
        match: ScopeMatch,
        *,
        tags: list[str],
        limit: int,
        untagged: bool = True,
    ) -> MemorySelection:
        """Return the memories an agent loads, best first: those with one of *tags*, and
        those with none if *untagged*.
        """
        _refuse_shared_user(user_id)
        found = self._store.find_memories(owners=[user_id, SHARED_SCOPE], match=match)
        visible = [memory for memory in found if memory.deleted_at is None]
        wanted = {_clean_tag(tag) for tag in tags}
        others = {memory.tag for memory in visible if memory.tag} - wanted if wanted else set()
        chosen = [m for m in visible if m.tag not in others and (untagged or m.tag)]
        ranked = sorted(chosen, key=_load_order, reverse=True)
        loaded = ranked[:limit]
        return MemorySelection(
            memories=loaded, left_out=len(ranked) - len(loaded), other_tags=sorted(others)
        )

    def select_skills(self, user_id: str, match: ScopeMatch, *, limit: int) -> SkillSelection:
        """Return the skills an agent sees: one per name, best first."""
        by_name: dict[str, SkillSummary] = {}
        for skill in self._find_skills(user_id, match):
            by_name.setdefault(skill.name, skill)
        ranked = sorted(by_name.values(), key=_load_order, reverse=True)
        listed = ranked[:limit]
        return SkillSelection(skills=listed, left_out=len(ranked) - len(listed))

    def skills_named(self, user_id: str, match: ScopeMatch, name: str) -> list[SkillSummary]:
        """Return every skill of this name that an agent meets, the one it opens first."""
        return [skill for skill in self._find_skills(user_id, match) if skill.name == name]

    def _find_skills(self, user_id: str, match: ScopeMatch) -> list[SkillSummary]:
        """Return the skills an agent meets. The first of each name hides the others."""
        _refuse_shared_user(user_id)

        def priority(skill: SkillSummary) -> tuple[tuple[bool, bool, int], bool, int]:
            scope_id = skill.scope.scope_id
            position = match.scope_ids.index(scope_id) if scope_id else 0
            return _precision(skill.scope), skill.owner != SHARED_SCOPE, -position

        found = self._store.find_skills(owners=[user_id, SHARED_SCOPE], match=match)
        return sorted(found, key=priority, reverse=True)

    # --- Reading ---

    def list_memories(self, user_id: str) -> list[MemoryRecord]:
        """Return the user's memories, those an agent hid included."""
        _refuse_shared_user(user_id)
        return self._store.find_memories(owners=[user_id])

    def list_skills(self, user_id: str) -> list[SkillSummary]:
        """Return the user's skills and every shared one."""
        _refuse_shared_user(user_id)
        return self._store.find_skills(owners=[user_id, SHARED_SCOPE])

    def get(self, record_id: uuid.UUID, caller: Caller) -> AnyRecord:
        """Return a record of the caller, or a shared one. An agent must meet its conditions."""
        user_id = caller.author.user_id
        _refuse_shared_user(user_id)
        record = self._store.get(record_id)
        if record is None or record.owner not in (user_id, SHARED_SCOPE):
            raise _not_found(record_id)
        if caller.author.agent is not None and (
            _is_hidden(record) or not caller.match.matches(record.scope)
        ):
            raise _not_found(record_id)
        return record

    def list_versions(self, record_id: uuid.UUID, caller: Caller) -> list[AnyRecord]:
        """Return the earlier versions, newest first. A shared record's need an administrator."""
        record = self.get(record_id, caller)
        _check_may_write(record.owner, caller)
        return self._earlier_versions(record)

    # --- Writing ---

    def create(self, record: AnyRecord, caller: Caller) -> AnyRecord:
        """Store a new record and return it. Only its content, scope and owner are the caller's."""
        _refuse_shared_user(caller.author.user_id)
        _check_may_write(record.owner, caller)
        now = datetime.now(UTC)
        changes = _editable_fields(record) | {
            "id": uuid.uuid4(),
            "version": 1,
            "created_at": now,
            "updated_at": now,
            "author": caller.author,
            "proposal": None,
        }
        if isinstance(record, MemoryRecord):
            changes["deleted_at"] = None
        new = record.model_copy(update=changes)
        if isinstance(new, SkillRecord):
            new = new.model_copy(update={"based_on": self._shared_version(new)})
        elif new.owner == SHARED_SCOPE:
            raise RuleRefusedError("A memory cannot be shared.")
        self._check_rules(new)
        self._store.insert(new)
        return new

    def update(self, record: AnyRecord, caller: Caller, *, expected_version: int) -> AnyRecord:
        """Write the editable fields and the scope of *record* as a new version."""
        current = self.get(record.id, caller)
        if isinstance(current, MemoryRecord) != isinstance(record, MemoryRecord):
            raise _not_found(record.id)
        _check_may_write(current.owner, caller)
        _check_unchanged(current, expected_version)
        return self._write(current, _editable_fields(record), caller)

    def delete(self, record_id: uuid.UUID, caller: Caller) -> None:
        """Hide a memory when an agent asks. Remove the record for good when a person does."""
        record = self.get(record_id, caller)
        _check_may_write(record.owner, caller)
        if caller.author.agent is None:
            self._store.remove_versions(record_id)
            self._store.remove(record_id)
            # An update that ran in between has saved a version again.
            self._store.remove_versions(record_id)
        elif isinstance(record, MemoryRecord):
            self._write(record, {"deleted_at": datetime.now(UTC)}, caller)
        else:
            raise NotAllowedError("An agent may not delete a skill.")

    def restore(
        self, record_id: uuid.UUID, version: int, caller: Caller, *, expected_version: int
    ) -> AnyRecord:
        """Write *version*, earlier or current, as a new version that is not hidden."""
        current = self.get(record_id, caller)
        _check_may_write(current.owner, caller)
        if caller.author.agent is not None:
            raise NotAllowedError("An agent may not restore a record.")
        _check_unchanged(current, expected_version)
        for candidate in (current, *self._earlier_versions(current)):
            if candidate.version == version:
                changes = _editable_fields(candidate)
                if isinstance(current, MemoryRecord):
                    changes["deleted_at"] = None
                return self._write(current, changes, caller)
        raise RecordNotFoundError(f"Version {version} of this record does not exist.")

    def _write(self, current: AnyRecord, changes: dict[str, object], caller: Caller) -> AnyRecord:
        """Write *changes* over *current* as the next version, and return it."""
        written = {
            "version": current.version + 1,
            "updated_at": datetime.now(UTC),
            "author": caller.author,
        }
        new = current.model_copy(update=changes | written)
        if (
            isinstance(new, SkillRecord)
            and isinstance(current, SkillRecord)
            and (new.name, _conditions(new.scope)) != (current.name, _conditions(current.scope))
        ):
            new = new.model_copy(update={"based_on": self._shared_version(new)})
        self._check_rules(new)
        self._store.save_version(current)
        if not self._store.update(new, expected_version=current.version):
            if self._store.get(current.id) is not None:
                raise _changed()
            self._store.remove_versions(current.id)
            raise _not_found(current.id)
        self._store.remove_versions(current.id, keep=KEPT_VERSIONS)
        return new

    def _earlier_versions(self, current: AnyRecord) -> list[AnyRecord]:
        """Leave out a copy of the current version, kept by a write that stopped halfway."""
        versions = self._store.list_versions(current.id)
        return [record for record in versions if record.version < current.version]

    def _shared_version(self, skill: SkillRecord) -> int | None:
        """Return the version of the shared skill with this name and these conditions."""
        for shared in self._store.find_skills(owners=[SHARED_SCOPE]):
            if shared.name == skill.name and _conditions(shared.scope) == _conditions(skill.scope):
                return shared.version
        return None

    # --- Rules ---

    def _check_rules(self, record: AnyRecord) -> None:
        _require(
            1 <= len(record.owner.encode()) <= MAX_OWNER_BYTES,
            f"The owner must have 1 to {MAX_OWNER_BYTES} bytes.",
        )
        _check_scope(record.scope)
        _require(
            record.owner != SHARED_SCOPE or not record.scope.metadata,
            "A shared record cannot have a metadata condition.",
        )
        if isinstance(record, SkillRecord):
            _check_line("name", record.name, MAX_NAME)
            _check_line("description", record.description, MAX_DESCRIPTION)
            _require(
                bool(record.content.strip()) and len(record.content) <= MAX_CONTENT,
                f"The content must not be blank, and must have at most {MAX_CONTENT} characters.",
            )
            return
        _require(
            1 <= len(record.text) <= MAX_TEXT, f"The text must have 1 to {MAX_TEXT} characters."
        )
        if record.tag is not None:
            _check_line("tag", record.tag, MAX_TAG)
        if not _is_hidden(record):
            self._check_duplicate(record)

    def _check_duplicate(self, memory: MemoryRecord) -> None:
        for other in self._store.find_memories(owners=[memory.owner, SHARED_SCOPE]):
            if (
                other.id != memory.id
                and not _is_hidden(other)
                and other.text == memory.text
                and _conditions(other.scope) == _conditions(memory.scope)
            ):
                raise RuleRefusedError(
                    f"The memory {other.id} already has this text and these conditions."
                )


def _editable_fields(record: AnyRecord) -> dict[str, object]:
    """Return what a caller may change, cleaned. Nothing else is taken from their record."""
    if isinstance(record, MemoryRecord):
        texts = {"text": record.text.strip(), "tag": _clean_tag(record.tag or "") or None}
    else:
        texts = {
            "name": record.name.strip(),
            "description": record.description.strip(),
            "content": record.content,
        }
    # Here and not with the other rules: encoding such a metadata value would fail first.
    checked = [*texts.values(), *(item.value for item in record.scope.metadata)]
    _require(
        not any(_NOT_STORABLE.search(text) for text in checked if text),
        "A text contains a character that cannot be stored.",
    )
    return {"scope": record.scope, **texts}


def _clean_tag(tag: str) -> str:
    return tag.strip().lower()


def _conditions(scope: Scope) -> tuple[str, str]:
    return scope.scope_id, scope.metadata_key


def _precision(scope: Scope) -> tuple[bool, bool, int]:
    """Sort key: both conditions, then metadata, then scope id, then none. More keys first."""
    return bool(scope.metadata), bool(scope.scope_id), len(scope.metadata)


def _load_order(record: LibraryRecord) -> tuple[tuple[bool, bool, int], datetime]:
    return _precision(record.scope), record.updated_at


def _is_hidden(record: AnyRecord) -> bool:
    return isinstance(record, MemoryRecord) and record.deleted_at is not None


def _not_found(record_id: uuid.UUID) -> RecordNotFoundError:
    return RecordNotFoundError(f"The record {record_id} does not exist.")


def _changed() -> RecordChangedError:
    return RecordChangedError("The record changed since it was read. Read it again.")


def _refuse_shared_user(user_id: str) -> None:
    if user_id == SHARED_SCOPE:
        raise NotAllowedError(f"'{SHARED_SCOPE}' is not a user.")


def _check_may_write(owner: str, caller: Caller) -> None:
    """Allow the owner, and an administrator in person on a shared record."""
    if owner == SHARED_SCOPE:
        if not caller.is_admin or caller.author.agent is not None:
            raise NotAllowedError("A shared record is managed by administrators only.")
    elif owner != caller.author.user_id:
        raise NotAllowedError("A personal record belongs to the user who creates it.")


def _check_unchanged(current: AnyRecord, expected_version: int) -> None:
    if current.version != expected_version:
        raise _changed()


def _require(respected: bool, rule: str) -> None:
    if not respected:
        raise RuleRefusedError(rule)


def _check_line(field: str, value: str, limit: int) -> None:
    _require(
        len(value) <= limit and value.splitlines() == [value],
        f"The {field} must be one line of 1 to {limit} characters.",
    )


def _check_scope(scope: Scope) -> None:
    _require(
        not scope.scope_id or re.fullmatch(SCOPE_ID_PATTERN, scope.scope_id) is not None,
        "The scope id must have 1 to 128 letters, digits, '.', '_' or '-'.",
    )
    keys = [item.key for item in scope.metadata]
    # Any other character in a key could forge the joined string.
    _require(
        all(key.isidentifier() for key in keys) and len(set(keys)) == len(keys),
        "Each metadata key must be an identifier, used once.",
    )
    _require(all(item.value for item in scope.metadata), "A metadata value must not be empty.")
    _require(
        len(scope.metadata_key.encode()) <= MAX_METADATA_KEY_BYTES,
        f"The metadata conditions are too long: {MAX_METADATA_KEY_BYTES} bytes at most.",
    )
