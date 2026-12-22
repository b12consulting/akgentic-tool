"""Story 69-2: a listing reads summaries, from a stat-checked map — and nothing else does.

Every caller of a listing — the index-table render on every agent run, the
eviction pass on every fill, the reaper and reconciliation on every index pass,
the drain on every step — reads a handful of fields per record. The store
answers them with a frozen :class:`DocumentSummary`, served from one
process-wide map validated by ``(st_ino, st_mtime_ns, st_size)``, so a warm
listing stats every record and parses none.

**A parse is one call of ``store._parse_record``.** Every record parse in the
store goes through that one private function — a listing and a fresh read alike
— so the specs below count parses by patching it, and a spec asserting "0
parses" is asserting about the only parse there is.

**Every spec gets its own ``rag/`` directory**, because the workspaces root is a
fresh ``tmp_path`` each time: the map is process-wide, and a shared root would
let one spec's warm map answer another's listing.
"""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from akgentic.tool.workspace.documents import store as store_module
from akgentic.tool.workspace.documents.cache import DocumentCache
from akgentic.tool.workspace.documents.models import (
    EXTRACTOR_VERSION,
    DocumentExtract,
    ExtractSummary,
    RagFile,
    RagStatus,
    RowSummary,
)
from akgentic.tool.workspace.documents.store import (
    RAG_DIR_NAME,
    DocumentEntry,
    DocumentSummary,
    YamlDocumentStore,
)
from akgentic.tool.workspace.models import content_sha
from akgentic.tool.workspace.rag.context import render_index_state
from akgentic.tool.workspace.workspace import meta_dir_for
from tests.workspace.conftest import refuse_first_read

TREE_KEY = "scope-a/notes"
OTHER_TREE_KEY = "scope-b/notes"
FIVE = ("a.md", "b.md", "c.md", "d.md", "e.md")


@pytest.fixture
def roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the workspaces root at *tmp_path*, so this spec's ``rag/`` is its own."""
    monkeypatch.setenv("AKGENTIC_WORKSPACES_ROOT", str(tmp_path / "trees"))
    return tmp_path


@pytest.fixture
def parses(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The file name of every record parse from now on, in order."""
    seen: list[str] = []
    original = store_module._parse_record

    def counting(raw: str, file: Path) -> DocumentEntry | None:
        seen.append(file.name)
        return original(raw, file)

    monkeypatch.setattr(store_module, "_parse_record", counting)
    return seen


def _row(
    path: str,
    status: RagStatus = RagStatus.EMBEDDED,
    reason: str | None = None,
    updated_at: datetime | None = None,
) -> RagFile:
    """An index row for *path*, at a fixed stamp unless one is given."""
    return RagFile(
        path=path,
        status=status,
        indexed_sha="sha-1",
        chunk_count=2,
        reason=reason,
        updated_at=updated_at or datetime(2026, 12, 10, 12, 0, 0, 123456, tzinfo=UTC),
    )


def _extract(path: str, markdown: str | None = "# body") -> DocumentExtract:
    """A cached extraction for *path*."""
    return DocumentExtract(
        path=path,
        source_sha="sha-1",
        extractor_version=EXTRACTOR_VERSION,
        markdown=markdown,
        char_count=len(markdown) if markdown is not None else 0,
        extracted_at=datetime.now(UTC),
    )


def _record_file(path: str, tree_key: str = TREE_KEY) -> Path:
    """The file *path*'s record lives in — the digest-named file the store writes."""
    return meta_dir_for(tree_key) / RAG_DIR_NAME / f"{content_sha(path.encode())}.yaml"


def _seed(store: YamlDocumentStore, tree_key: str = TREE_KEY) -> None:
    """Five records with rows, written through the store."""
    for path in FIVE:
        store.put_document(tree_key, DocumentEntry(path=path, row=_row(path)))


def _listed(store: YamlDocumentStore, tree_key: str = TREE_KEY) -> dict[str, DocumentSummary]:
    """One listing, keyed by path."""
    return {summary.path: summary for summary in store.list_summaries(tree_key)}


def _row_of(summary: DocumentSummary) -> RowSummary:
    """*summary*'s row half, which every record seeded here has."""
    assert summary.row is not None, f"{summary.path} has no row"
    return summary.row


class TestTheSummaryModel:
    """What a listing answers: the fields its callers read, and nothing they do not."""

    def test_a_summary_carries_only_what_a_listing_reads(self) -> None:
        """No chunk list and no body: those are the bytes a listing exists to skip."""
        assert set(DocumentSummary.model_fields) == {"path", "row", "extract"}
        assert set(RowSummary.model_fields) == {"status", "chunk_count", "reason", "updated_at"}
        assert set(ExtractSummary.model_fields) == {"has_body", "char_count", "extracted_at"}

    def test_an_empty_body_is_still_a_body(self) -> None:
        """``has_body`` is ``markdown is not None`` — an empty extraction is a hit."""
        empty = DocumentSummary.of(DocumentEntry(path="a.md", extract=_extract("a.md", "")))
        dropped = DocumentSummary.of(DocumentEntry(path="a.md", extract=_extract("a.md", None)))

        assert empty.extract is not None and empty.extract.has_body is True
        assert dropped.extract is not None and dropped.extract.has_body is False

    def test_a_summary_cannot_be_changed_in_place(self) -> None:
        """The map hands one object to every caller in the process."""
        summary = DocumentSummary.of(DocumentEntry(path="a.md"))

        with pytest.raises(ValidationError):
            setattr(summary, "path", "b.md")  # noqa: B010 — assigning a frozen field is the test

    @pytest.mark.parametrize(
        ("half", "name", "value"),
        [("row", "status", RagStatus.FAILED), ("extract", "has_body", False)],
    )
    def test_neither_half_of_a_summary_can_be_changed_in_place(
        self, half: str, name: str, value: object
    ) -> None:
        """The halves are the objects the map shares, and each carries its own freeze.

        A frozen ``DocumentSummary`` refuses ``summary.row = ...`` and still lets
        ``summary.row.status = ...`` through, so the outer freeze proves nothing
        about the fields every listing caller actually reads.
        """
        summary = DocumentSummary.of(
            DocumentEntry(path="a.md", row=_row("a.md"), extract=_extract("a.md"))
        )
        target = getattr(summary, half)
        assert target is not None

        with pytest.raises(ValidationError):
            setattr(target, name, value)

    def test_a_record_with_neither_half_summarises_to_neither(self) -> None:
        """An absent half stays absent; it is never a default-filled summary."""
        summary = DocumentSummary.of(DocumentEntry(path="a.md"))

        assert summary.row is None
        assert summary.extract is None


class TestTheSummaryMap:
    """``YamlDocumentStore``'s process-wide map: one stat per record, a parse per change."""

    def test_a_warm_listing_parses_nothing(self, roots: Path, parses: list[str]) -> None:
        store = YamlDocumentStore()
        _seed(store)
        store.list_summaries(TREE_KEY)
        assert len(parses) == 5, "the cold listing is the positive control for the seam"
        parses.clear()

        listed = store.list_summaries(TREE_KEY)

        assert sorted(summary.path for summary in listed) == list(FIVE)
        assert parses == []

    def test_one_rewritten_record_costs_exactly_one_parse(
        self, roots: Path, parses: list[str]
    ) -> None:
        """The STOP condition's own spec: a rewrite re-parses that record and no other."""
        store = YamlDocumentStore()
        _seed(store)
        store.list_summaries(TREE_KEY)
        parses.clear()
        store.put_document(
            TREE_KEY,
            DocumentEntry(path="c.md", row=_row("c.md", RagStatus.FAILED, reason="rewritten")),
        )

        listed = _listed(store)

        assert len(parses) == 1, parses
        assert _row_of(listed["c.md"]).status is RagStatus.FAILED
        assert _row_of(listed["c.md"]).reason == "rewritten"

    @pytest.mark.parametrize("leg", ["inode", "mtime", "size"])
    def test_a_rewrite_is_seen_whichever_signature_leg_moved(self, roots: Path, leg: str) -> None:
        """Each case moves exactly one leg of ``(st_ino, st_mtime_ns, st_size)``.

        The preconditions read ``os.stat`` before and after and assert the other
        two legs did not move, so each case can only be satisfied by the leg it
        names. ``EMBEDDING`` and ``SPLITTING`` are both nine characters, which is
        what keeps a status flip the same size.
        """
        store = YamlDocumentStore()
        store.put_document(
            TREE_KEY,
            DocumentEntry(path="f.md", row=_row("f.md", RagStatus.EMBEDDING, reason="short")),
        )
        store.list_summaries(TREE_KEY)
        file = _record_file("f.md")
        before = os.stat(file)

        if leg == "inode":
            store.put_document(
                TREE_KEY,
                DocumentEntry(path="f.md", row=_row("f.md", RagStatus.SPLITTING, reason="short")),
            )
            os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
        elif leg == "mtime":
            file.write_bytes(file.read_bytes().replace(b"status: embedding", b"status: splitting"))
            os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        else:
            file.write_bytes(file.read_bytes().replace(b"reason: short", b"reason: rather longer"))
            os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = os.stat(file)

        legs = {
            "inode": (before.st_ino, after.st_ino),
            "mtime": (before.st_mtime_ns, after.st_mtime_ns),
            "size": (before.st_size, after.st_size),
        }
        for name, (old, new) in legs.items():
            assert (old != new) is (name == leg), f"leg {name} moved={old != new} in case {leg}"

        row = _row_of(_listed(store)["f.md"])
        if leg == "size":
            assert row.reason == "rather longer"
        else:
            assert row.status is RagStatus.SPLITTING

    def test_a_deleted_record_leaves_the_listing(self, roots: Path) -> None:
        """Evicted through the store, or unlinked behind its back — gone either way."""
        store = YamlDocumentStore()
        _seed(store)
        store.list_summaries(TREE_KEY)

        store.evict(TREE_KEY, "a.md")
        assert "a.md" not in _listed(store)

        _record_file("b.md").unlink()
        listed = _listed(store)

        assert "b.md" not in listed
        assert set(listed) == {"c.md", "d.md", "e.md"}

    def test_a_deleted_record_is_dropped_from_the_map(self, roots: Path) -> None:
        """A record gone from the directory is gone from the map after the next listing.

        The listing is driven by the glob, so a map that never pruned would still
        answer correctly — and grow by every record a tree ever had, for the life
        of the process. This reads the map itself, because no listing can show
        the difference.
        """
        store = YamlDocumentStore()
        _seed(store)
        store.list_summaries(TREE_KEY)
        gone = _record_file("b.md")
        gone.unlink()

        store.list_summaries(TREE_KEY)

        remembered = store_module._SUMMARIES[gone.parent].files
        assert set(remembered) == {_record_file(path) for path in FIVE if path != "b.md"}

    def test_a_record_removed_between_the_glob_and_the_stat_is_skipped_and_forgotten(
        self, roots: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An ``OSError`` on the stat skips the file **and** drops its remembered summary.

        The glob of this very listing still returned the file, so the prune at its
        end cannot reach it: only the skip can forget it. The map is read for the
        reason the spec above reads it — the listing answers the same either way.
        """
        store = YamlDocumentStore()
        _seed(store)
        store.list_summaries(TREE_KEY)
        removed = _record_file("b.md")
        globbed = store._record_files

        def glob_then_remove(tree_key: str) -> list[Path]:
            files = globbed(tree_key)
            removed.unlink()
            return files

        monkeypatch.setattr(store, "_record_files", glob_then_remove)

        listed = _listed(store)

        assert set(listed) == {"a.md", "c.md", "d.md", "e.md"}
        remembered = store_module._SUMMARIES[removed.parent].files
        assert set(remembered) == {_record_file(path) for path in FIVE if path != "b.md"}

    def test_a_record_refused_once_is_still_listed(
        self, roots: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = YamlDocumentStore()
        _seed(store)
        refused = refuse_first_read(monkeypatch, "open")

        assert set(_listed(store)) == set(FIVE)
        assert refused

    def test_the_map_is_shared_by_every_store_object(self, roots: Path, parses: list[str]) -> None:
        """One map per process: a second store object over the tree starts warm."""
        _seed(YamlDocumentStore())
        YamlDocumentStore().list_summaries(TREE_KEY)
        parses.clear()

        listed = YamlDocumentStore().list_summaries(TREE_KEY)

        assert len(listed) == 5
        assert parses == []

    def test_two_trees_never_prune_each_other(self, roots: Path, parses: list[str]) -> None:
        """Pruning is per tree: listing one tree never forgets another's records."""
        store = YamlDocumentStore()
        _seed(store, TREE_KEY)
        _seed(store, OTHER_TREE_KEY)
        store.list_summaries(TREE_KEY)
        store.list_summaries(OTHER_TREE_KEY)
        parses.clear()

        listed = store.list_summaries(TREE_KEY)

        assert len(listed) == 5
        assert parses == []

    def test_a_record_replaced_during_its_parse_is_re_read_next_time(
        self, roots: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The signature remembered is the descriptor's, so the replacement is not missed.

        The parse of ``f.md`` replaces ``f.md`` — atomically, through the store —
        and then parses the bytes it was handed, which are the old ones. A
        signature taken by path *after* the parse would pair the new inode with
        that old content, and every later listing would serve it.
        """
        store = YamlDocumentStore()
        store.put_document(TREE_KEY, DocumentEntry(path="f.md", row=_row("f.md")))
        target = _record_file("f.md").name
        original = store_module._parse_record
        replaced: list[str] = []

        def replacing(raw: str, file: Path) -> DocumentEntry | None:
            if file.name == target and not replaced:
                replaced.append(file.name)
                store.put_document(
                    TREE_KEY,
                    DocumentEntry(
                        path="f.md", row=_row("f.md", RagStatus.FAILED, reason="replaced")
                    ),
                )
            return original(raw, file)

        monkeypatch.setattr(store_module, "_parse_record", replacing)

        first = _listed(store)
        second = _listed(store)

        assert replaced == [target]
        assert _row_of(first["f.md"]).status is RagStatus.EMBEDDED
        assert _row_of(second["f.md"]).status is RagStatus.FAILED
        assert _row_of(second["f.md"]).reason == "replaced"

    def test_get_document_never_answers_from_the_map(self, roots: Path) -> None:
        """A fresh read is the disk's, whatever the map remembers.

        The rewrite here is forged: in place, the same size, and its mtime put
        back, so inode, size and mtime all read as before. **The listing cannot
        see it** — that is the recorded residual of a stat-checked map, and
        nothing in this package writes that way — so it is deliberately not
        asserted. What is asserted is the half that matters: ``get_document``,
        the read every write decides on, sees the new content.

        The record is listed **and** read before the forge, so a memo of either
        kind is warm when the forged bytes land — one the listing fills, and one
        ``get_document`` fills for itself behind the same signature check. A
        spec that only listed first would miss the second.
        """
        store = YamlDocumentStore()
        store.put_document(
            TREE_KEY, DocumentEntry(path="f.md", row=_row("f.md", RagStatus.EMBEDDING))
        )
        store.list_summaries(TREE_KEY)
        warm = store.get_document(TREE_KEY, "f.md")
        assert warm is not None and warm.row is not None
        assert warm.row.status is RagStatus.EMBEDDING
        file = _record_file("f.md")
        before = os.stat(file)

        file.write_bytes(file.read_bytes().replace(b"status: embedding", b"status: splitting"))
        os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = os.stat(file)
        assert (after.st_ino, after.st_mtime_ns, after.st_size) == (
            before.st_ino,
            before.st_mtime_ns,
            before.st_size,
        )

        entry = store.get_document(TREE_KEY, "f.md")

        assert entry is not None and entry.row is not None
        assert entry.row.status is RagStatus.SPLITTING

    def test_an_unparseable_record_is_parsed_and_warned_once_per_signature(
        self, roots: Path, parses: list[str], caplog: pytest.LogCaptureFixture
    ) -> None:
        """One corrupt record must not cost a parse and a WARNING on every agent run."""
        store = YamlDocumentStore()
        bad = _record_file("bad.md")
        bad.parent.mkdir(parents=True)
        bad.write_text(yaml.dump({"not_a_path": 17}))

        with caplog.at_level(logging.WARNING, logger=store_module.__name__):
            first = store.list_summaries(TREE_KEY)
            second = store.list_summaries(TREE_KEY)

        assert (first, second) == ([], [])
        assert parses == [bad.name]
        warnings = [r for r in caplog.records if "does not parse" in r.getMessage()]
        assert len(warnings) == 1

        store.put_document(TREE_KEY, DocumentEntry(path="bad.md", row=_row("bad.md")))

        assert set(_listed(store)) == {"bad.md"}

    def test_next_pending_reads_through_the_same_map(self, roots: Path, parses: list[str]) -> None:
        """The drain's filtered read costs a stat per record once the map is warm."""
        store = YamlDocumentStore()
        _seed(store)
        store.put_document(
            TREE_KEY, DocumentEntry(path="p.md", row=_row("p.md", RagStatus.PENDING))
        )
        store.list_summaries(TREE_KEY)
        parses.clear()

        waiting = store.next_pending(TREE_KEY, frozenset())

        assert waiting is not None
        assert waiting.path == "p.md"
        assert parses == []


class TestTheRenderReadBudget:
    """The index table on every agent run: a warm render parses no record."""

    def test_a_warm_render_parses_no_record(self, roots: Path, parses: list[str]) -> None:
        store = YamlDocumentStore()
        _seed(store)
        store.put_document(
            TREE_KEY,
            DocumentEntry(path="f.md", row=_row("f.md", RagStatus.FAILED, reason="boom")),
        )
        cache = DocumentCache(YamlDocumentStore(), TREE_KEY, 32, 2_000_000)
        first = render_index_state(cache, 20)
        parses.clear()

        second = render_index_state(cache, 20)

        assert parses == []
        assert second == first
        assert [row.path for row in second.rows] == [*FIVE, "f.md"]
        assert second.rows[-1].reason == "boom"
