"""The stores under test, and builders of records and callers."""

from __future__ import annotations

from pathlib import Path

import pytest

from akgentic.tool.library import (
    Author,
    Caller,
    LibraryStore,
    MemoryRecord,
    MetadataValue,
    Scope,
    SkillRecord,
)
from akgentic.tool.library.backends.yaml import YamlLibraryStore


@pytest.fixture(params=["yaml"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> LibraryStore:
    """An empty store of each backend."""
    assert request.param == "yaml"
    return YamlLibraryStore(tmp_path / "library")


def make_scope(scope_id: str = "", **metadata: str) -> Scope:
    values = [MetadataValue(key=key, value=value) for key, value in metadata.items()]
    return Scope(scope_id=scope_id, metadata=values)


def make_memory(text: str = "Likes short answers", **fields: object) -> MemoryRecord:
    values = {"owner": "alice", "author": Author(user_id="alice"), "text": text, **fields}
    return MemoryRecord.model_validate(values)


def make_skill(name: str = "refund", **fields: object) -> SkillRecord:
    values = {
        "owner": "alice",
        "author": Author(user_id="alice"),
        "name": name,
        "description": "How to refund",
        "content": "1. Check the order",
        **fields,
    }
    return SkillRecord.model_validate(values)


def make_caller(user_id: str = "alice", *, agent: str | None = None, admin: bool = False) -> Caller:
    return Caller(author=Author(user_id=user_id, agent=agent), is_admin=admin)
