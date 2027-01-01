"""The records of the library, and what a caller asks and gets."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from akgentic.core.utils.serializer import SerializableBaseModel
from akgentic.tool.core.metadata_key import join_metadata_pairs

SHARED_SCOPE = "_shared"
"""The owner of a shared record. Refused as a user id."""

ANONYMOUS_USER = "anonymous"
"""The user of a team that has none."""

SCOPE_ID_PATTERN = r"^[A-Za-z0-9._-]{1,128}$"


class MetadataValue(BaseModel):
    """One metadata condition.

    A plain model: core's reader drops a tagged list element whose class has moved,
    and a record that loses its condition would become common.
    """

    key: str
    value: str


class Scope(SerializableBaseModel):
    """Where a record applies. An empty field is no condition."""

    scope_id: str = ""
    metadata: list[MetadataValue] = []

    @property
    def metadata_key(self) -> str:
        """The conditions as ``join_metadata_key`` writes them for a team."""
        return join_metadata_pairs([(item.key, item.value) for item in self.metadata])


class Author(SerializableBaseModel):
    """Who wrote a version. ``agent`` is ``None`` for a person."""

    user_id: str
    team_id: uuid.UUID | None = None
    agent: str | None = None


class Proposal(SerializableBaseModel):
    """A request to share a personal record. Always absent for now."""

    status: Literal["pending", "refused"]
    at: datetime
    reason: str | None = None


class LibraryRecord(SerializableBaseModel):
    """What memories and skills have in common. ``owner`` is a user id or ``SHARED_SCOPE``."""

    id: uuid.UUID = Field(default_factory=uuid.uuid4)
    owner: str
    scope: Scope = Field(default_factory=Scope)
    author: Author
    proposal: Proposal | None = None
    version: int = 1
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MemoryRecord(LibraryRecord):
    """A short fact. ``deleted_at`` is set when an agent deleted it."""

    text: str
    tag: str | None = None
    deleted_at: datetime | None = None


class SkillSummary(LibraryRecord):
    """A skill without its content. ``based_on`` is the version of the shared skill it replaces."""

    name: str
    description: str
    based_on: int | None = None


class SkillRecord(SkillSummary):
    """A full skill."""

    content: str


type AnyRecord = MemoryRecord | SkillRecord


class ScopeMatch(SerializableBaseModel):
    """The conditions an agent meets. ``metadata_keys`` holds joined keys, one per level."""

    scope_ids: list[str] = []
    metadata_keys: list[str] = []

    def matches(self, scope: Scope) -> bool:
        """Whether every condition of *scope* is met."""
        return scope.scope_id in ("", *self.scope_ids) and scope.metadata_key in (
            "",
            *self.metadata_keys,
        )


class Caller(SerializableBaseModel):
    """Who calls the library, and whether their user is an administrator.

    ``match`` holds the conditions an agent meets. It is ignored for a person.
    """

    author: Author
    is_admin: bool = False
    match: ScopeMatch = ScopeMatch()


class MemorySelection(SerializableBaseModel):
    """The memories to load. ``left_out`` counts those over the limit."""

    memories: list[MemoryRecord]
    left_out: int
    other_tags: list[str]


class SkillSelection(SerializableBaseModel):
    """The skills to list. ``left_out`` counts those over the limit."""

    skills: list[SkillSummary]
    left_out: int
