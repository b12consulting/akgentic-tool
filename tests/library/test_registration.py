"""The store of the process, set by the host."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from akgentic.tool.library import (
    get_library_store,
    register_library_store,
    unregister_library_store,
)
from akgentic.tool.library.backends.yaml import YamlLibraryStore


@pytest.fixture(autouse=True)
def _no_store_left() -> Iterator[None]:
    yield
    unregister_library_store()


def test_the_last_registered_store_is_returned(tmp_path: Path) -> None:
    first, second = YamlLibraryStore(tmp_path / "1"), YamlLibraryStore(tmp_path / "2")
    assert get_library_store() is None

    register_library_store(first)
    assert get_library_store() is first
    register_library_store(second)
    assert get_library_store() is second


def test_unregistering_twice_is_harmless(tmp_path: Path) -> None:
    register_library_store(YamlLibraryStore(tmp_path))

    unregister_library_store()
    unregister_library_store()

    assert get_library_store() is None
