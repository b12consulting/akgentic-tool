"""One cheap, timing-free test that keeps the document-listing benchmark from rotting.

The benchmark itself is ``tests/benchmarks/document_listing_cost.py``, which
pytest never collects: ``python_files`` matches ``test_*.py`` only. This module
is the harness's one caller.

**It asserts shape and counts, never time or bytes.** A timing or size
assertion tuned to pass on a shared runner has stopped being able to fail. What
it checks is that the harness still builds its tree, still measures every leg,
and still counts parses through the store's one parse function — the failures
that would otherwise sit undiscovered until somebody needed the number.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from akgentic.tool.workspace.documents.store import YamlDocumentStore
from tests.benchmarks.document_listing_cost import (
    TREE_KEY,
    ListingResult,
    TreeSpec,
    build_parser,
    render,
    rendered,
    run_benchmark,
    tree_entries,
)

SMOKE_SPEC = TreeSpec(records=12, bodied=3, target_mb=0.05, renders=3)
"""Twelve records, three bodied, about 50 kB — a fraction of a second."""


@pytest.fixture(scope="module")
def smoke_result(tmp_path_factory: pytest.TempPathFactory) -> ListingResult:
    """Run the harness once, tiny, and share the result across this module.

    ``run_benchmark`` sets and restores ``AKGENTIC_WORKSPACES_ROOT`` itself, so
    the tree stays inside the temporary directory handed here.
    """
    return run_benchmark(SMOKE_SPEC, base=tmp_path_factory.mktemp("listing-smoke"))


def test_the_tree_has_every_record(smoke_result: ListingResult) -> None:
    assert smoke_result.records == SMOKE_SPEC.records
    assert smoke_result.tree_bytes > 0


def test_a_cold_listing_parses_every_record(smoke_result: ListingResult) -> None:
    """The positive control for the parse count: the seam is reached at all."""
    assert smoke_result.cold_listing_parses == SMOKE_SPEC.records


def test_a_warm_render_parses_nothing(smoke_result: ListingResult) -> None:
    assert smoke_result.warm_render_parses == 0


def test_one_rewrite_costs_exactly_one_parse(smoke_result: ListingResult) -> None:
    assert smoke_result.rewrite_parses == 1


def test_the_map_retains_something(smoke_result: ListingResult) -> None:
    assert smoke_result.map_bytes > 0


def test_the_report_renders_every_measurement_and_rule(smoke_result: ListingResult) -> None:
    report = render(smoke_result)
    for label in ("cold listing", "cold render", "warm render", "one record rewritten"):
        assert label in report
    assert len(smoke_result.rules) == 3
    assert "VERDICT:" in report


def test_the_root_is_restored(smoke_result: ListingResult) -> None:
    """The harness never leaves the process pointed at its temporary tree."""
    assert "listing-smoke" not in os.environ.get("AKGENTIC_WORKSPACES_ROOT", "")


def test_the_parser_defaults_to_the_issue_tree() -> None:
    args = build_parser().parse_args([])
    assert (args.records, args.bodied, args.target_mb) == (449, 32, 18.4)


def test_the_calibration_renders_what_the_store_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tree is sized on ``rendered``, so it must be the bytes ``put_document`` writes.

    Over the first record of the tree, which carries a body and a chunk list, so
    a multi-line scalar and a nested sequence are both in the comparison.
    """
    monkeypatch.setenv("AKGENTIC_WORKSPACES_ROOT", str(tmp_path / "trees"))
    entry = next(tree_entries(SMOKE_SPEC, datetime.now(UTC)))
    assert entry.extract is not None and entry.row is not None and entry.row.chunks
    YamlDocumentStore().put_document(TREE_KEY, entry)
    (written,) = (tmp_path / "trees").rglob("*.yaml")

    assert rendered(entry) == written.read_text()
