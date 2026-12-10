"""What listing a tree's document records costs, now that a listing reads summaries.

The index table is rendered on **every agent run** of every agent carrying the
workspace card, and it lists every record under ``<meta>/rag/``. Before story
69-2 that listing parsed every record whole — chunk lists and extracted bodies
included — to read four fields per row. It now answers from a process-wide map
of summaries, validated per record by ``(st_ino, st_mtime_ns, st_size)``, so a
warm listing stats every record and parses only the ones that changed.

This harness builds the synthetic tree issue 460 was measured on — 449 records,
32 of them with an extracted body, 18.4 MB on disk — and measures:

1. a **cold** listing, with the tree's map entry forgotten first;
2. a **cold** render — the first agent run of a process;
3. the **warm** render: the median of N ``render_index_state`` runs, and how
   many records they parsed between them;
4. **one record rewritten** through ``put_document``, then a render: its time,
   and how many records it parsed;
5. the map's **retained memory** for the tree, by ``tracemalloc`` around a cold
   listing whose answer is then dropped;
6. for comparison, one fresh parse of every record — what each render cost
   before the map.

The three STOP conditions are fixed here, before any number was measured, and
printed beside the measurements.

**This is a script, not a test.** ``python_files = ["test_*.py"]`` does not match
this module, so pytest never collects it; the package's CI runs ``pytest tests/``
with no marker filter, so a marked benchmark would run on every push instead.
``tests/workspace/test_document_listing_benchmark_smoke.py`` runs it at a tiny
size and asserts its shape, so it cannot rot unnoticed.

Run it::

    PYTHONPATH=src python -m tests.benchmarks.document_listing_cost

**Setup** writes every record through ``YamlDocumentStore.put_document``, so the
bytes on disk are the shipped format — about nine seconds for the full tree on a
laptop. libyaml's emitter is deliberately not offered as a faster setup: it does
not write the same bytes for a multi-line body. **Every read in every
measurement is the store's own**, which parses with the pure-Python
``yaml.safe_load`` — libyaml is not used on the read path either.
"""

from __future__ import annotations

import argparse
import gc
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import BaseModel

from akgentic.tool.workspace.documents import store as store_module
from akgentic.tool.workspace.documents.cache import DocumentCache
from akgentic.tool.workspace.documents.models import (
    EXTRACTOR_VERSION,
    DocumentExtract,
    RagChunk,
    RagFile,
    RagStatus,
    chunk_id,
)
from akgentic.tool.workspace.documents.store import (
    DOCUMENT_FILE_SUFFIX,
    RAG_DIR_NAME,
    DocumentEntry,
    YamlDocumentStore,
)
from akgentic.tool.workspace.models import content_sha
from akgentic.tool.workspace.rag.context import render_index_state
from akgentic.tool.workspace.workspace import meta_dir_for

##
## The tree, and the thresholds — fixed before any number was measured
##

TREE_KEY = "anonymous/workspace/bench"
"""The tree every record is written under, inside the temporary root."""

STRIDE = 1050
"""Characters between two chunk starts — the splitter's stride on a real body."""

WORDS = (
    "revenue margin forecast customer policy contract supplier audit risk "
    "quarter budget headcount compliance invoice pricing roadmap"
).split()
"""The vocabulary a synthetic body is drawn from."""

MAX_DOCUMENTS = 32
"""The cache's row cap the render is built under — the card's default."""

MAX_DOCUMENT_CHARS = 2_000_000
"""The cache's character cap; the bodied records share it between them."""

MAX_PENDING_SHOWN = 20
"""The render's cap on ``PENDING`` rows — irrelevant here, every row is settled."""

REWRITTEN_RECORD = 40
"""Which record the rewrite measurement puts again, clamped to the tree's size."""

WARM_RENDER_BUDGET_MS = 50.0
"""STOP if the warm render's median exceeds this."""

REWRITE_PARSE_BUDGET = 1
"""STOP if one rewritten record costs more parses than this."""

MAP_BYTES_BUDGET = 5_000_000
"""STOP if the map retains more than this for the tree."""


class TreeSpec(BaseModel):
    """The synthetic tree, and how many warm renders to take the median of."""

    records: int = 449
    bodied: int = 32
    target_mb: float = 18.4
    renders: int = 21


class Environment(BaseModel):
    """The machine. A benchmark number without its machine is not evidence."""

    cpu: str
    cores: int
    system: str
    python: str
    package_commit: str


class RuleResult(BaseModel):
    """One STOP condition, its threshold, and what was measured against it."""

    rule: str
    threshold: str
    measured: str
    tripped: bool


class ListingResult(BaseModel):
    """Everything one run measured."""

    spec: TreeSpec
    environment: Environment
    setup_s: float
    records: int
    tree_bytes: int
    cold_listing_ms: float
    cold_listing_parses: int
    cold_render_ms: float
    warm_render_median_ms: float
    warm_render_max_ms: float
    warm_render_parses: int
    rewrite_render_ms: float
    rewrite_parses: int
    map_bytes: int
    full_parse_ms: float
    rules: list[RuleResult]

    @property
    def stopped(self) -> bool:
        """Whether any STOP condition tripped."""
        return any(rule.tripped for rule in self.rules)


##
## Building the tree
##


def _body(n_chars: int, seed: int) -> str:
    """A body of *n_chars* characters in 100-character lines, from :data:`WORDS`."""
    words: list[str] = []
    length = 0
    index = seed
    while length < n_chars:
        word = f"{WORDS[index % len(WORDS)]}{index % 97}"
        words.append(word)
        length += len(word) + 1
        index += 7
    text = " ".join(words)
    return "\n".join(text[k : k + 100] for k in range(0, len(text), 100))[:n_chars]


def _row(path: str, sha: str, n_chunks: int, now: datetime) -> RagFile:
    """A settled row carrying *n_chunks* chunks, shaped as the splitter emits them."""
    chunks = [
        RagChunk(
            chunk_id=chunk_id(TREE_KEY, path, sha, ordinal),
            ordinal=ordinal,
            start=ordinal * STRIDE,
            end=ordinal * STRIDE + 1200,
            heading_path=["Report", f"Section {ordinal // 10}"],
            start_line=ordinal * 11 + 1,
            end_line=ordinal * 11 + 12,
        )
        for ordinal in range(n_chunks)
    ]
    return RagFile(
        path=path,
        status=RagStatus.EMBEDDED,
        indexed_sha=sha,
        indexed_extractor_version=EXTRACTOR_VERSION,
        chunks=chunks,
        chunk_count=n_chunks,
        updated_at=now,
    )


def rendered(entry: DocumentEntry) -> str:
    """*entry* as the store renders it — what the tree's sizing is calibrated on.

    The smoke spec pins it against the bytes ``put_document`` writes, so a change
    to the store's rendering cannot leave the calibration measuring another.
    """
    return yaml.dump(entry.model_dump(mode="json"), default_flow_style=False)


def tree_entries(spec: TreeSpec, now: datetime) -> Iterator[DocumentEntry]:
    """The tree's records, sized so the whole tree lands near ``spec.target_mb``."""
    per_chunk = len(rendered(DocumentEntry(path="p", row=_row("p", "s", 100, now)))) / 100
    target = spec.target_mb * 1e6
    body_chars = min(MAX_DOCUMENT_CHARS // spec.bodied, int(target / 2 / spec.bodied))
    bodied_bytes = spec.bodied * (body_chars * 1.02 + (body_chars // STRIDE) * per_chunk)
    row_only = max(1, int((target - bodied_bytes) / per_chunk / (spec.records - spec.bodied)))
    for index in range(spec.records):
        path = f"docs/file-{index:04d}.pdf"
        sha = content_sha(path.encode())
        if index >= spec.bodied:
            yield DocumentEntry(path=path, row=_row(path, sha, row_only, now))
            continue
        markdown = _body(body_chars, index)
        extract = DocumentExtract(
            path=path,
            source_sha=sha,
            extractor_version=EXTRACTOR_VERSION,
            markdown=markdown,
            char_count=len(markdown),
            extracted_at=now,
        )
        yield DocumentEntry(
            path=path, row=_row(path, sha, max(1, len(markdown) // STRIDE), now), extract=extract
        )


def build_tree(store: YamlDocumentStore, spec: TreeSpec) -> None:
    """Write the tree through ``put_document``, so the bytes are the shipped format."""
    now = datetime.now(UTC)
    for entry in tree_entries(spec, now):
        store.put_document(TREE_KEY, entry)


def _rag_dir() -> Path:
    """The tree's record directory under the current workspaces root."""
    return meta_dir_for(TREE_KEY) / RAG_DIR_NAME


##
## Measuring
##


@contextmanager
def counting_parses() -> Iterator[list[str]]:
    """Count every record parse — the store's one parse function — for the block."""
    seen: list[str] = []
    original = store_module._parse_record

    def counting(raw: str, file: Path) -> DocumentEntry | None:
        seen.append(file.name)
        return original(raw, file)

    store_module._parse_record = counting
    try:
        yield seen
    finally:
        store_module._parse_record = original


def forget_tree() -> None:
    """Drop the tree's map entry, so the next listing is cold."""
    with store_module._SUMMARIES_LOCK:
        store_module._SUMMARIES.pop(_rag_dir(), None)


def _ms(action: Callable[[], object]) -> float:
    """Run *action* once and answer its wall time in milliseconds."""
    started = time.perf_counter()
    action()
    return (time.perf_counter() - started) * 1000


def retained_map_bytes(store: YamlDocumentStore) -> int:
    """What a cold listing leaves allocated once its answer is dropped — the map's share."""
    forget_tree()
    gc.collect()
    tracemalloc.start()
    try:
        listed = store.list_summaries(TREE_KEY)
        del listed
        gc.collect()
        current, _peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return current


def _full_parse(store: YamlDocumentStore) -> None:
    """Read and parse every record fresh — what each render did before the map."""
    for file in sorted(_rag_dir().glob(f"*{DOCUMENT_FILE_SUFFIX}")):
        store_module._parse_record(file.read_text(), file)


##
## The benchmark
##


def run_benchmark(spec: TreeSpec, base: Path | None = None) -> ListingResult:
    """Build the tree under a temporary workspaces root, measure, and restore the root."""
    previous = os.environ.get("AKGENTIC_WORKSPACES_ROOT")
    with tempfile.TemporaryDirectory(prefix="listing-bench-") as raw:
        os.environ["AKGENTIC_WORKSPACES_ROOT"] = str((base or Path(raw)) / "trees")
        try:
            return _measure(spec)
        finally:
            forget_tree()
            if previous is None:
                os.environ.pop("AKGENTIC_WORKSPACES_ROOT", None)
            else:
                os.environ["AKGENTIC_WORKSPACES_ROOT"] = previous


def _measure(spec: TreeSpec) -> ListingResult:
    """Every measurement, in order, over one freshly built tree."""
    store = YamlDocumentStore()
    started = time.perf_counter()
    build_tree(store, spec)
    setup_s = time.perf_counter() - started
    files = sorted(_rag_dir().glob(f"*{DOCUMENT_FILE_SUFFIX}"))
    cache = DocumentCache(store, TREE_KEY, MAX_DOCUMENTS, MAX_DOCUMENT_CHARS)

    forget_tree()
    with counting_parses() as cold_parses:
        cold_listing_ms = _ms(lambda: store.list_summaries(TREE_KEY))
    forget_tree()
    cold_render_ms = _ms(lambda: render_index_state(cache, MAX_PENDING_SHOWN))
    with counting_parses() as warm_parses:
        warm = [
            _ms(lambda: render_index_state(cache, MAX_PENDING_SHOWN)) for _ in range(spec.renders)
        ]
    rewritten = f"docs/file-{min(REWRITTEN_RECORD, spec.records - 1):04d}.pdf"
    entry = store.get_document(TREE_KEY, rewritten)
    assert entry is not None, f"{rewritten} was never written"
    store.put_document(TREE_KEY, entry)
    with counting_parses() as rewrite_parses:
        rewrite_render_ms = _ms(lambda: render_index_state(cache, MAX_PENDING_SHOWN))
    map_bytes = retained_map_bytes(store)
    full_parse_ms = _ms(lambda: _full_parse(store))

    result = ListingResult(
        spec=spec,
        environment=describe_environment(),
        setup_s=setup_s,
        records=len(files),
        tree_bytes=sum(file.stat().st_size for file in files),
        cold_listing_ms=cold_listing_ms,
        cold_listing_parses=len(cold_parses),
        cold_render_ms=cold_render_ms,
        warm_render_median_ms=statistics.median(warm),
        warm_render_max_ms=max(warm),
        warm_render_parses=len(warm_parses),
        rewrite_render_ms=rewrite_render_ms,
        rewrite_parses=len(rewrite_parses),
        map_bytes=map_bytes,
        full_parse_ms=full_parse_ms,
        rules=[],
    )
    return result.model_copy(update={"rules": evaluate_rules(result)})


def evaluate_rules(result: ListingResult) -> list[RuleResult]:
    """The three STOP conditions, against what was measured."""
    return [
        RuleResult(
            rule="warm index-table render",
            threshold=f"median <= {WARM_RENDER_BUDGET_MS:.0f} ms",
            measured=f"{result.warm_render_median_ms:.2f} ms",
            tripped=result.warm_render_median_ms > WARM_RENDER_BUDGET_MS,
        ),
        RuleResult(
            rule="one rewritten record, then a render",
            threshold=f"<= {REWRITE_PARSE_BUDGET} parse",
            measured=f"{result.rewrite_parses} parse(s)",
            tripped=result.rewrite_parses > REWRITE_PARSE_BUDGET,
        ),
        RuleResult(
            rule="summary map retained for the tree",
            threshold=f"<= {MAP_BYTES_BUDGET / 1e6:.0f} MB",
            measured=f"{result.map_bytes / 1e6:.3f} MB",
            tripped=result.map_bytes > MAP_BYTES_BUDGET,
        ),
    ]


##
## Environment
##


def _cpu_model() -> str:
    """Best-effort CPU name; the platform string when the probe is unavailable."""
    if sys.platform == "darwin":
        try:
            probe = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except OSError:
            return platform.processor() or platform.machine()
        if probe.returncode == 0 and probe.stdout.strip():
            return probe.stdout.strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text("utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _package_commit() -> str:
    """Return the short commit of the package this harness lives in."""
    package_root = Path(__file__).resolve().parents[2]
    try:
        probe = subprocess.run(
            ["git", "-C", str(package_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except OSError:
        return "unknown"
    return probe.stdout.strip() if probe.returncode == 0 else "unknown"


def describe_environment() -> Environment:
    """Stamp the machine."""
    return Environment(
        cpu=_cpu_model(),
        cores=os.cpu_count() or 0,
        system=platform.platform(),
        python=platform.python_version(),
        package_commit=_package_commit(),
    )


##
## Report
##


def render(result: ListingResult) -> str:
    """Render the whole result as text, the STOP conditions beside the measurements."""
    env = result.environment
    lines = [
        "=" * 78,
        "Document listing cost — the index table over a stat-checked summary map",
        "=" * 78,
        f"  cpu           {env.cpu} ({env.cores} cores)",
        f"  system        {env.system}",
        f"  python        {env.python}",
        f"  package       {env.package_commit}",
        f"  tree          {result.records} records, {result.spec.bodied} bodied, "
        f"{result.tree_bytes / 1e6:.1f} MB on disk",
        f"  setup         YamlDocumentStore.put_document, {result.setup_s:.1f} s",
        "  read path     the store's own reads; yaml.safe_load, libyaml not used",
        "",
        "Measurements",
        "-" * 78,
        f"  cold listing                 {result.cold_listing_ms:10.1f} ms"
        f"   {result.cold_listing_parses} parse(s)",
        f"  cold render                  {result.cold_render_ms:10.1f} ms",
        f"  warm render, median of {result.spec.renders:<3}  "
        f"{result.warm_render_median_ms:10.2f} ms   max {result.warm_render_max_ms:.2f} ms, "
        f"{result.warm_render_parses} parse(s) in all",
        f"  one record rewritten, render {result.rewrite_render_ms:10.2f} ms"
        f"   {result.rewrite_parses} parse(s)",
        f"  map retained for the tree    {result.map_bytes / 1e6:10.3f} MB",
        f"  full fresh parse (before)    {result.full_parse_ms:10.1f} ms",
        "",
        "STOP conditions (fixed before the run)",
        "-" * 78,
    ]
    for rule in result.rules:
        lines.append(f"  [{'TRIPPED' if rule.tripped else '  ok   '}] {rule.rule}")
        lines.append(f"            threshold: {rule.threshold}")
        lines.append(f"            measured:  {rule.measured}")
    lines += ["", f"VERDICT: {'STOP' if result.stopped else 'within every STOP condition'}", ""]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the command line — every knob the report has to name."""
    defaults = TreeSpec()
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--records", type=int, default=defaults.records)
    parser.add_argument("--bodied", type=int, default=defaults.bodied)
    parser.add_argument("--target-mb", type=float, default=defaults.target_mb)
    parser.add_argument("--renders", type=int, default=defaults.renders)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark and print the report. Exit 1 when a STOP condition tripped."""
    args = build_parser().parse_args(argv)
    spec = TreeSpec(
        records=args.records,
        bodied=args.bodied,
        target_mb=args.target_mb,
        renders=args.renders,
    )
    result = run_benchmark(spec)
    print(render(result))
    return 1 if result.stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
