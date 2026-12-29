"""The stores under test, and builders of records and callers."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import docker
import pytest
from docker.errors import DockerException
from nagra import Transaction
from pymongo import MongoClient
from testcontainers.mongodb import MongoDbContainer
from testcontainers.postgres import PostgresContainer

from akgentic.tool.library import (
    Author,
    Caller,
    LibraryStore,
    MemoryRecord,
    MetadataValue,
    Scope,
    ScopeMatch,
    SkillRecord,
)
from akgentic.tool.library.backends.mongo import MongoLibraryStore
from akgentic.tool.library.backends.postgres import PostgresLibraryStore, init_db
from akgentic.tool.library.backends.yaml import YamlLibraryStore

# These specs drop a database and truncate tables. They connect only to the containers
# started here, never to a database that already runs.


@pytest.fixture(scope="session")
def docker_daemon() -> None:
    """Skip without a Docker daemon, except in CI, where that is an error."""
    try:
        docker.from_env().ping()
    except DockerException as error:
        if "CI" in os.environ:
            raise
        pytest.skip(f"No Docker daemon to start a database in: {error}")


@pytest.fixture(scope="session")
def mongo_client(docker_daemon: None) -> Iterator[MongoClient[Any]]:
    with MongoDbContainer("mongo:7") as container, container.get_connection_client() as client:
        yield client


@pytest.fixture(scope="session")
def postgres_database(docker_daemon: None) -> Iterator[str]:
    with PostgresContainer("postgres:16-alpine", driver=None) as container:
        dsn = container.get_connection_url()
        init_db(dsn)
        yield dsn


@pytest.fixture
def postgres_dsn(postgres_database: str) -> str:
    """A database whose tables are empty."""
    with Transaction(postgres_database) as transaction:
        transaction.execute("TRUNCATE library_memories, library_skills, library_versions")
    return postgres_database


@pytest.fixture(params=["yaml", "mongo", "postgres"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> LibraryStore:
    """An empty store of each backend."""
    if request.param == "mongo":
        client = request.getfixturevalue("mongo_client")
        client.drop_database("library")
        return MongoLibraryStore(client["library"])
    if request.param == "postgres":
        return PostgresLibraryStore(request.getfixturevalue("postgres_dsn"))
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


def make_caller(
    user_id: str = "alice",
    *,
    agent: str | None = None,
    admin: bool = False,
    match: ScopeMatch | None = None,
) -> Caller:
    author = Author(user_id=user_id, agent=agent)
    return Caller(author=author, is_admin=admin, match=match or ScopeMatch())
