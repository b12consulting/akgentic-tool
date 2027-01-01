"""What the backends share: a record as they store it, and as they read it back."""

from __future__ import annotations

from akgentic.core.utils.deserializer import deserialize_object

from ..errors import NameTakenError
from ..models import AnyRecord, MemoryRecord, SkillRecord, SkillSummary


def read_record(data: dict[str, object]) -> AnyRecord:
    """Return the class that the tag names. ``model_validate`` refuses a subclass here."""
    record = deserialize_object(data)
    if not isinstance(record, MemoryRecord | SkillRecord):
        raise ValueError("The stored data is neither a memory nor a skill.")
    return record


def read_summary(data: dict[str, object]) -> SkillSummary:
    """Drop the content, and the tag that would make this a full ``SkillRecord``."""
    kept = {key: value for key, value in data.items() if key not in ("content", "__model__")}
    return SkillSummary.model_validate(kept)


def name_taken(skill: SkillRecord) -> NameTakenError:
    """The refusal of a skill whose owner, conditions and name are taken."""
    return NameTakenError(f"A skill named '{skill.name}' already exists with the same conditions.")


def columns(record: AnyRecord) -> dict[str, object]:
    """Return the whole record as ``data``, and what a database filters or indexes."""
    values: dict[str, object] = {
        "owner": record.owner,
        "scope_id": record.scope.scope_id,
        "metadata_key": record.scope.metadata_key,
        "version": record.version,
        "data": record.model_dump(mode="json"),
    }
    if isinstance(record, SkillRecord):
        values["name"] = record.name
    return values
