"""What is proper to the YAML store: its files and its lock."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

from akgentic.tool.library import MemoryRecord
from akgentic.tool.library.backends import yaml as backend
from akgentic.tool.library.backends.yaml import YamlLibraryStore
from tests.library.conftest import make_memory, make_scope, make_skill


def test_each_record_is_a_file_named_by_its_id(tmp_path: Path) -> None:
    root = tmp_path / "library"
    store = YamlLibraryStore(root)
    memory, skill = make_memory(owner="../../alice"), make_skill("../../refund")
    assert not root.exists()

    store.insert(memory)
    store.insert(skill)
    store.save_version(skill)

    files = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    assert files == {
        f"memories/{memory.id}.yaml",
        f"skills/{skill.id}.yaml",
        f"versions/{skill.id}/1.yaml",
        "locks/library",
    }


def test_a_write_without_the_lock_is_refused(tmp_path: Path) -> None:
    (tmp_path / "locks").write_text("not a directory")
    memory = make_memory()

    with pytest.raises(OSError):
        YamlLibraryStore(tmp_path).insert(memory)

    assert YamlLibraryStore(tmp_path).get(memory.id) is None


def test_a_metadata_condition_is_stored_without_a_class_tag(tmp_path: Path) -> None:
    """Core's reader drops a tagged list element whose class has moved."""
    memory = make_memory(scope=make_scope(customer="acme"))
    YamlLibraryStore(tmp_path).insert(memory)

    data = yaml.safe_load((tmp_path / "memories" / f"{memory.id}.yaml").read_text())

    assert data["scope"]["metadata"] == [{"key": "customer", "value": "acme"}]


def test_a_damaged_file_is_an_error(tmp_path: Path) -> None:
    """Skipping it would look like a deletion."""
    store = YamlLibraryStore(tmp_path)
    memory = make_memory()
    store.insert(memory)
    (tmp_path / "memories" / f"{memory.id}.yaml").write_text("owner: alice")

    with pytest.raises(ValueError):
        store.find_memories(owners=["alice"])


def test_a_file_removed_during_a_listing_is_skipped(tmp_path: Path) -> None:
    store = YamlLibraryStore(tmp_path)
    memory = make_memory()
    store.insert(memory)
    (tmp_path / "memories" / "gone.yaml").symlink_to(tmp_path / "nowhere")

    assert store.find_memories(owners=["alice"]) == [memory]


def test_the_version_is_compared_inside_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The slow write leaves the second update time to compare too early."""
    store = YamlLibraryStore(tmp_path)
    memory = make_memory()
    store.insert(memory)
    write = backend.atomic_write

    def slow_write(target: Path, payload: str | bytes) -> None:
        time.sleep(0.3)
        write(target, payload)

    monkeypatch.setattr(backend, "atomic_write", slow_write)

    def update(text: str) -> bool:
        new: MemoryRecord = memory.model_copy(update={"version": 2, "text": text})
        return store.update(new, expected_version=1)

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(update, ["left", "right"])) == [False, True]
