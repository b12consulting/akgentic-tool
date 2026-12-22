"""What the workspace knows about a document — one file per document, not one map in memory.

The extraction cache and the retrieval index were two mappings on one actor's
persisted state, reachable only from the process holding that actor. They are one
file per source document under ``<meta>/rag/`` instead, so a second process over
the same mount reads the same cache with **no shared memory** (ADR-051 Decision
6).

**The two halves live in one file, deliberately.** ``documents`` and ``rag_index``
were keyed identically — the workspace-relative path — and every settle point
touched both: an index result caches the extraction *and* writes the row, and a
reader that needs both joins them on ``source_sha == indexed_sha`` and on the
extractor version beside it. Two files per
document would double every write and reintroduce the possibility of the halves
disagreeing about which bytes they describe. One file, two optional halves,
written whole.

**The file is named by a digest of the path, not of the content.** ADR-051
Decision 6 sketches ``<meta>/rag/<content_hash>.yaml``; that is not implementable
against the shipped code, and the divergence is deliberate. ``mark_paths_stale``
runs *because* the bytes changed, so at the moment it needs the row the old
digest is gone; a content-keyed name would also leak one file per historical
version of every file an agent edits, with no caller holding an old digest to
evict it. The digest here is a **safe, length-bounded file name** for a path that
contains ``/`` — never an identity. The readable ``path`` is stored in plain text
inside the file so a human debugging a tree can still find a document by grepping
the directory. Content versioning already lives *inside* the row:
``DocumentExtract.source_sha`` is compared on every hit,
``RagFile.indexed_sha`` on every report, and the digest is inside every chunk id.

**The metadata directory is a sibling of the tree, never a child of it.** It lives
under :func:`~akgentic.tool.workspace.workspace.meta_dir_for`'s directory, so no
read capability can name a cache file and no ``rm -rf`` from inside a sandboxed
run can reach one.
:meth:`~akgentic.tool.workspace.workspace.Filesystem._stage` is **not** reusable
for the write and that is not an oversight: it is root-confined by design and
therefore cannot reach ``<meta>``. The write goes through
:func:`~akgentic.tool.core.locks.atomic_write` instead, which every
capability that replaces a file under ``<meta>`` shares.

**Half of "there is no lock, and none is to be added" survives; half of it was
false.** The surviving half is the **extraction cache**: two agents contend only
when reprocessing the same source document, a lost update costs one
re-extraction, and ADR-045 §C5 established this cache may cost exactly that,
every byte here being derivable from the tree and disposable. For that half what
the concurrent case requires is not exclusion but **atomic replacement** —
``mkstemp`` plus ``Path.replace()`` means a reader never sees a partial file,
whichever writer wins.

The half that was false is the **index row** in the same file, and the argument
never transferred to it. A row is not derivable and a lost update to one is not
one re-extraction: two processes can both see an absent or ``PENDING`` row and
both spawn an ``IndexWorker`` for one file — **two paid embedding runs** — and a
whole-file replace can lose a ``superseded_chunk_ids`` list, **orphaning vectors
that have already been paid for**, with nothing raised. The mailbox used to
serialise this; nothing replaced it when the records moved to disk.

So there **is** a lock now, and it is per document: :meth:`DocumentStore.hold`,
an exclusive ``flock`` on ``<meta>/locks/record-<digest of path>``. Every
read-modify-write of one document's row runs inside that document's hold; the
extraction cache's writes deliberately do not, because that is the half the
original argument genuinely covers. ``<meta>/exec.lock`` is the exec lock and is
still not for this.

**Imports run one way only** — this module imports ``documents/models.py`` for
the two shipped record models and ``workspace/models.py`` / ``workspace.py`` for
the digest and :func:`meta_dir_for`. None of those may import this one, or the
pair becomes a cycle. This module is also deliberately **not** re-exported from
``documents/__init__.py``: that package is imported by ``workspace/models.py``,
so a re-export there would close the cycle at import time. The six public names
are re-exported from ``workspace/__init__.py`` instead.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol, runtime_checkable

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from akgentic.core.utils.serializer import SerializableBaseModel
from akgentic.tool.core import locks
from akgentic.tool.workspace.documents.models import (
    DocumentExtract,
    ExtractSummary,
    RagFile,
    RagStatus,
    RowSummary,
)
from akgentic.tool.workspace.models import content_sha
from akgentic.tool.workspace.workspace import meta_dir_for

if TYPE_CHECKING:
    from collections.abc import Iterator
    from contextlib import AbstractContextManager

logger = logging.getLogger(__name__)

RAG_DIR_NAME = "rag"
"""The directory under ``<meta>`` holding one file per source document.

Spelled once, and only here. A second spelling is a second directory over one
tree, which is how a cache silently stops hitting.
"""

DOCUMENT_FILE_SUFFIX = ".yaml"
"""Suffix of every file this store writes — and what a listing globs."""

RECORD_LOCK_PREFIX = "record-"
"""What a document record's lock file is named, before the digest of its path."""

RECORD_LOADER: type[yaml.SafeLoader] | type[yaml.CSafeLoader] = getattr(
    yaml, "CSafeLoader", yaml.SafeLoader
)
"""The loader of :func:`_parse_record`: libyaml's when PyYAML was built with it.

Same data as ``yaml.SafeLoader``, several times faster. A listing with no summary
to reuse, the first one of a process above all, parses every record of the tree,
and every read from disk parses one.
"""

DEFAULT_DOCUMENT_STORE = "yaml"
"""What ``AKGENTIC_DOCUMENT_STORE`` resolves to when it is unset or empty."""

DOCUMENT_STORE_ENV = "AKGENTIC_DOCUMENT_STORE"
"""Environment variable naming the registry entry to build."""


class DocumentEntry(SerializableBaseModel):
    """Everything the workspace knows about one source document, in one record.

    It **composes the two shipped models and invents nothing**. An earlier sketch
    proposed a ``ChunkEntry(chunk_id, text, status)``, which contradicts the
    shipped code twice over: :class:`~akgentic.tool.workspace.documents.models.RagChunk`
    is offsets and never text — deliberately, with the render path depending on
    it — and :class:`~akgentic.tool.workspace.documents.models.RagStatus` describes
    a **file**'s journey through the pipeline and means nothing applied to one
    chunk. A story that needed a new field on either half would be a different
    story.

    **Two ``None``s are ordinary, not a broken row.** A file queued for indexing
    but never read has a ``row`` and no ``extract``; a file read but never
    indexed has an ``extract`` and no ``row``.

    Attributes:
        path: Workspace-relative path of the source document. The key, always
            set, and stored in plain text so the directory stays greppable even
            though the file names are digests.
        extract: The cached extraction, or ``None`` when the document has never
            been read — or when the row cap dropped the entry and only the
            indexing half was written back.
        row: Where the document stands in the retrieval pipeline, or ``None``
            when it has never been queued.
    """

    path: str
    extract: DocumentExtract | None = None
    row: RagFile | None = None


class DocumentSummary(BaseModel):
    """What a listing reads of one record — the path, and each half summarised.

    Every caller of a listing reads a handful of fields per record: the render
    shows status, chunk count and reason; the eviction pass orders by
    ``extracted_at`` and weighs ``char_count``; the reaper and the drain select on
    status and age. None of them reads a body or a chunk list, and the chunk
    lists are most of a record's bytes. So a listing answers with these, and a
    caller that goes on to **write** re-reads the whole record first.

    **A plain ``BaseModel``, not a ``SerializableBaseModel``**: it is never
    persisted, never sent in a message and never reconstructed into a record.
    **Frozen**, because :class:`YamlDocumentStore`'s summary map hands the same
    object to every caller in the process.

    Attributes:
        path: Workspace-relative path of the source document.
        row: The index row's summary, or ``None`` when the record has no row.
        extract: The extraction's summary, or ``None`` when it has none.
    """

    model_config = ConfigDict(frozen=True)

    path: str
    row: RowSummary | None = None
    extract: ExtractSummary | None = None

    @classmethod
    def of(cls, entry: DocumentEntry) -> DocumentSummary:
        """Summarise *entry* — the one projection, for every backend and every fake.

        **A deliberate projection of a subset into a model that is never
        persisted**, so Golden Rule 12 — which governs re-deriving a *persisted*
        model, where naming fields silently drops the one added later — does not
        apply. Naming the fields is the point: a summary carries exactly what a
        listing reads, and a field added to a record does not belong here until a
        listing caller reads it.

        Args:
            entry: The record, read whole.

        Returns:
            Its summary. A half absent from *entry* is absent here too.
        """
        row, extract = entry.row, entry.extract
        return cls(
            path=entry.path,
            row=None
            if row is None
            else RowSummary(
                status=row.status,
                chunk_count=row.chunk_count,
                reason=row.reason,
                updated_at=row.updated_at,
            ),
            extract=None
            if extract is None
            else ExtractSummary(
                has_body=extract.markdown is not None,
                char_count=extract.char_count,
                extracted_at=extract.extracted_at,
            ),
        )


@runtime_checkable
class DocumentStore(Protocol):
    """Where one tree's document records live, and the whole of that surface.

    Six methods: read one, write one, remove one, list their summaries, find the
    next pending one, and hold one. There is deliberately no "write many" and no
    transaction — every caller writes one document at a time on its own turn,
    which is what makes a torn write cost one document rather than a batch.

    **The atomicity contract is :meth:`hold`, and it is a requirement on the
    backend rather than advice to the caller.** A read-modify-write of one
    document's *row* that has to exclude another process runs inside that
    document's hold, with the read taken **inside** it — a hold around a decision
    made on an earlier read serialises nothing. A backend that cannot serialise
    one document's read-modify-write across processes is not a valid registry
    entry: without it two processes both spawn an index worker for one file,
    which is two paid embedding runs, and a ``superseded_chunk_ids`` list is lost
    in a whole-file replace, which orphans vectors already paid for. The two
    contended sequences — the pending-spawn claim and the superseded clear — are
    held; so are ``index_paths``' accounted-for/enqueue pair and the reaper's
    re-queue, each on a row re-read inside the hold.

    The **extraction** half is deliberately outside that rule — the batch
    counters, ``DocumentCache.fill``, the cache eviction and the stale-marking
    all write without a hold. Once the spawn is exclusive, one process owns a file's
    in-flight lifecycle, so those have a single writer for the duration; and a
    cached extraction is derivable and disposable, which is the half of ADR-051
    Decision 6's argument that survives.

    **Two row writes are outside it as well, and saying so is the point of
    writing a contract down.** A worker's own report — the settle in
    ``_on_index_result`` and the ``FAILED`` transition in ``_fail`` — reads the
    row and writes it back without a hold, on the single-writer argument above.
    That argument is now *almost* always true rather than always true: deleting
    the reaper's per-process exemption means a row whose worker overruns the
    stale bound can be re-queued and re-claimed elsewhere, so a concurrent
    ``_enqueue`` can append superseded ids between that read and that write and
    lose them. The window is two statements and the cost is orphaned vectors
    rather than a wrong answer. It is not closed here because closing it is
    surgery rather than a wrap: ``_on_index_result`` goes on to call
    ``_drop_superseded``, which takes this hold, and ``_fail`` is itself called
    from inside the claim's hold — so a hold added naively at either site
    deadlocks against a second descriptor on the same file. It wants its own
    red-first cross-process spec, and is recorded as a deferred finding.

    ``@runtime_checkable`` buys an ``isinstance`` check on **method names only**
    — not a signature, not an argument count, not a return type — exactly as
    :class:`~akgentic.tool.workspace.lock.LockBackend`'s does. The real
    conformance check is mypy over ``src/``.

    Every registered backend is constructed with **no arguments**, so the registry
    can build any entry with no type switch; everything a backend needs arrives
    per call, in *tree_key*.
    """

    def get_document(self, tree_key: str, path: str) -> DocumentEntry | None:
        """Return the record for *path*, or ``None`` when there is none to read."""
        ...

    def put_document(self, tree_key: str, entry: DocumentEntry) -> None:
        """Write *entry*, replacing whatever was stored for its path."""
        ...

    def evict(self, tree_key: str, path: str) -> None:
        """Remove *path*'s record, if there is one."""
        ...

    def list_summaries(self, tree_key: str) -> list[DocumentSummary]:
        """Return a summary of every readable record for *tree_key*.

        The contract every backend honours:

        - **(a)** One summary per readable record. The order is not guaranteed;
          callers sort.
        - **(b)** A summary decides **no write**. A caller that writes re-reads
          the record with :meth:`get_document`, inside the hold where the write
          is held.
        - **(c)** A backend may cache summaries. Every answer must reflect every
          write completed before the call began, except that a network share may
          lag by its attribute-cache delay, and a stat-checked cache may miss two
          rewrites between listings that bring the first inode back at the same
          size within one mtime tick, until the next change. That miss is
          display-only, because every writer re-reads before writing.
          :meth:`get_document` never answers from such a cache, and no read
          inside a :meth:`hold` does.
        """
        ...

    def next_pending(self, tree_key: str, exclude: frozenset[str]) -> DocumentSummary | None:
        """Return one summary whose row is ``PENDING`` and whose path is not excluded.

        The filtered read the drain needs, so that spawning four workers no longer
        costs four full listings of every record on the tree. It answers a
        summary, under :meth:`list_summaries`' contract: the claim that follows
        re-reads the row inside its hold.

        *exclude* is **required and has no default**: it is what terminates the
        drain's loop after a claim is lost to another process, and a default would
        let a caller omit it and spin. The same principle
        ``resolve_workspace_path``'s ``workspace_sharable`` follows.

        Args:
            tree_key: The tree to look in.
            exclude: Paths this caller has already tried and lost.

        Returns:
            One matching summary, in no guaranteed order, or ``None``.
        """
        ...

    def hold(self, tree_key: str, path: str) -> AbstractContextManager[None]:
        """Hold *path*'s record exclusively, across processes, for the block.

        See the class docstring: this is the Protocol's atomicity contract, not a
        convenience. The hold is per **document**, so two files are worked on
        concurrently and only one file's read-modify-write is serialised.
        """
        ...


##
## The summary map — derived, stat-checked, process-wide, and for listings only
##
_Signature = tuple[int, int, int]
"""``(st_ino, st_mtime_ns, st_size)`` — what says a record file has not changed."""


class _Remembered(NamedTuple):
    """One record file's summary, at the signature its bytes were read at."""

    signature: _Signature
    summary: DocumentSummary | None
    """``None`` when the file did not parse at that signature."""


class _TreeSummaries:
    """One ``rag/`` directory's remembered summaries, and the lock that serialises them.

    Runtime state only — never a Pydantic field, never persisted, never sent.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.files: dict[Path, _Remembered] = {}


_SUMMARIES: dict[Path, _TreeSummaries] = {}
"""The process-wide map, keyed by a tree's ``rag/`` directory."""

_SUMMARIES_LOCK = threading.Lock()
"""Guards get-or-create of a tree's entry in :data:`_SUMMARIES`, and nothing else."""


def _parse_record(raw: str, file: Path) -> DocumentEntry | None:
    """Parse one record's text, or answer ``None`` with one WARNING naming *file*.

    **Every record parse in this module goes through here** — a fresh read and a
    listing alike — so there is one loader to change and one place a parse can
    be counted.
    """
    try:
        return DocumentEntry.model_validate(yaml.load(raw, Loader=RECORD_LOADER))
    except (yaml.YAMLError, ValidationError, TypeError):
        logger.warning(
            "Document record %s does not parse — treating it as a miss and leaving it "
            "in place; the entry is regenerable from the tree",
            file,
        )
        return None


def _signature(stat: os.stat_result) -> _Signature:
    """The three legs a rewrite of a record file moves."""
    return (stat.st_ino, stat.st_mtime_ns, stat.st_size)


def _tree_summaries(rag_dir: Path) -> _TreeSummaries:
    """Get or create *rag_dir*'s entry in the process-wide map."""
    with _SUMMARIES_LOCK:
        tree = _SUMMARIES.get(rag_dir)
        if tree is None:
            tree = _SUMMARIES[rag_dir] = _TreeSummaries()
        return tree


def _summary_of(tree: _TreeSummaries, file: Path) -> DocumentSummary | None:
    """*file*'s summary: remembered while its signature holds, re-read once it moves.

    The stat by path is a **lookup only**. What is remembered is the signature
    ``fstat`` reports on the descriptor the bytes are read from, taken before the
    read: a record replaced between the stat and the open then costs one extra
    parse next time, never a stale hit. Reading first and stat-ing the path
    afterwards is the bug this order exists to avoid — a replacement in between
    pairs the new inode's signature with the old content, and every later listing
    would serve that content until the next rewrite.

    Raises:
        OSError: Whatever the stat, the open or the read raised.
    """
    remembered = tree.files.get(file)
    if remembered is not None and remembered.signature == _signature(file.stat()):
        return remembered.summary
    with file.open(encoding="utf-8") as handle:
        signature = _signature(os.fstat(handle.fileno()))
        raw = handle.read()
    entry = _parse_record(raw, file)
    summary = DocumentSummary.of(entry) if entry is not None else None
    tree.files[file] = _Remembered(signature, summary)
    return summary


def _summary_or_skip(tree: _TreeSummaries, file: Path) -> DocumentSummary | None:
    """:func:`_summary_of`, with a file that cannot be stat'ed or opened skipped and forgotten.

    No warning, exactly as :meth:`YamlDocumentStore.get_document` misses on such a
    file: it was most often removed between the glob and the stat.
    """
    try:
        return locks.retry_while_open(lambda: _summary_of(tree, file))
    except OSError:
        tree.files.pop(file, None)
        return None


def _forget(file: Path) -> None:
    """Drop *file*'s remembered summary, if its tree was ever listed in this process."""
    with _SUMMARIES_LOCK:
        tree = _SUMMARIES.get(file.parent)
    if tree is None:
        return
    with tree.lock:
        tree.files.pop(file, None)


class YamlDocumentStore:
    """One YAML file per source document, under ``<meta>/rag/``.

    **It holds no per-tree state; what it keeps is derived, and shared.**
    Everything a record says comes from the disk, on each call, under *tree_key*
    — so one instance serves every tree. What the store keeps is a map of
    listing summaries, validated by ``(st_ino, st_mtime_ns, st_size)`` on every
    listing and shared by every instance in the process. It is disposable: drop
    it and the next listing re-parses.

    - **It answers listings only** — :meth:`list_summaries` and
      :meth:`next_pending`. :meth:`get_document`, :meth:`put_document`,
      :meth:`evict` and :meth:`hold` all go to disk, and every read that decides
      a write is fresh.
    - **The cross-process guard still means what it meant.** It puts through
      one object and reads through another; a second process over the same
      mount builds its own map from the same files, so the sharing is the
      disk's, never this process's memory.

    **What a listing cannot see, recorded rather than closed:**

    - **A network share.** On NFS a listing may lag another host's write by the
      client's attribute-cache delay.
    - **Inode reuse.** Another process may unlink a record and create one at the
      same path that reuses the inode, within one mtime tick, at the same size;
      that is not seen until the next change. In-process the case is closed:
      :meth:`evict` forgets the entry, and every write this package makes is an
      atomic replace, so a rewrite always moves the inode. Two rewrites between
      two listings can bring the first inode number back, and then only the same
      size inside the same mtime tick hides it.
    - **A forged in-place rewrite** that keeps all three legs is invisible to a
      listing. Nothing in this package writes that way, and :meth:`get_document`
      still reads it.
    - **One entry per tree.** The process map keeps one entry per tree ever
      listed, possibly empty after pruning, and is not bounded by the number of
      trees.

    **The lock scope is deliberate, and it is not pinned by a spec.** Each tree's
    map has a lock, held across the I/O for one whole listing or pending scan of
    that tree: a second render of the same tree waits for the first — a few
    milliseconds warm — instead of parsing the same changed file again, which is
    what "one parse per rewritten record" means under concurrency. Two trees
    never share a lock. "Thread 2 is blocked" is observable only with a timeout,
    and a timing spec is false-green on a slow runner — the limit
    ``TestConcurrentPutsEndWithOneWholeFile`` states for two threads in one
    interpreter.

    **Nothing here raises on a file it cannot read.** A file that does not parse,
    or that :class:`DocumentEntry` rejects, is one WARNING and a miss, and is
    **left in place**: removing a file we cannot read is how a cache turns a bad
    parse into data loss, and the entry is regenerable from the tree anyway. One
    corrupt file therefore costs one re-extraction rather than taking the
    retrieval capability down. A listing remembers such a file as unparseable at
    its signature, so it is parsed and warned about once per change, not on every
    agent run.
    """

    def get_document(self, tree_key: str, path: str) -> DocumentEntry | None:
        """Return the stored record for *path*, or ``None`` on any miss.

        Three ways to miss, one answer, because the caller re-derives in all
        three: no file, a file that is not YAML, and a mapping this model
        rejects.

        Args:
            tree_key: The three-segment ``<scope>/<kind>/<leaf>`` path
                :func:`~akgentic.tool.workspace.workspace.get_workspace` takes.
            path: Workspace-relative path of the source document.

        Returns:
            The record, or ``None``.
        """
        return self._read(self._file(tree_key, path))

    def put_document(self, tree_key: str, entry: DocumentEntry) -> None:
        """Write *entry* whole, atomically, replacing any previous record.

        The ``rag/`` directory is created **lazily, here** rather than at
        construction: a store is built for every card that binds, and a workspace
        that never reads a document must provision nothing. It is the reasoning
        :meth:`~akgentic.tool.workspace.lock.FileLockBackend.acquire` gives for
        its own lazy ``mkdir``.

        The write is temp-then-``replace()``: a reader either sees the previous
        file or the new one, never a half of either, and a serialisation or write
        that raises part-way leaves the previous file untouched and no ``.tmp``
        behind.

        Args:
            tree_key: The tree the document belongs to.
            entry: The record to store. Its ``path`` is the key.

        Raises:
            OSError: Whatever creating the directory or writing the file raised.
                The caller degrades — a cache that did not grow — and never lets
                it reach an agent.
        """
        target = self._file(tree_key, entry.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write(target, entry)

    def evict(self, tree_key: str, path: str) -> None:
        """Remove *path*'s file, and return quietly when there is nothing to remove.

        A missing file and a missing directory are both ordinary: eviction runs
        over a cap on a tree that may never have been written to.

        **The file's remembered summary is forgotten too.** Pruning on the next
        listing would drop it anyway; forgetting it here also covers a record
        evicted and re-created before any listing, whose new file could reuse the
        old inode number.
        """
        file = self._file(tree_key, path)
        locks.retry_while_open(lambda: file.unlink(missing_ok=True))
        _forget(file)

    def list_summaries(self, tree_key: str) -> list[DocumentSummary]:
        """Return a summary of every readable record under *tree_key*'s ``rag/`` directory.

        **One ``stat`` per record, and a parse only for a record that changed**
        since this process last read it — its ``(st_ino, st_mtime_ns, st_size)``
        moved. A warm listing of an unchanged tree parses nothing; one rewritten
        record costs one parse. Afterwards the entries of **this** tree whose
        file the glob no longer returned are dropped; no other tree's are
        touched.

        A missing directory is an **empty list**, not an error — a workspace that
        has never read a document has no directory, and that is the ordinary
        state rather than a failure. Unreadable files are skipped exactly as
        :meth:`get_document` misses on them.

        **The order is not guaranteed** and no caller may lean on it: a directory
        glob's order is the file system's. Every caller that needs an order sorts
        for itself — eviction by ``extract.extracted_at``, the render by ``path``.
        """
        tree = _tree_summaries(self._rag_dir(tree_key))
        with tree.lock:
            files = self._record_files(tree_key)
            listed = [_summary_or_skip(tree, file) for file in files]
            for gone in tree.files.keys() - set(files):
                del tree.files[gone]
        return [summary for summary in listed if summary is not None]

    def next_pending(self, tree_key: str, exclude: frozenset[str]) -> DocumentSummary | None:
        """Return the first ``PENDING`` summary not in *exclude*, looking no further.

        **It stops at the first match**, and short-circuiting is the whole of the
        saving — not a bound. It walks the same sorted files through the same
        summary map as :meth:`list_summaries`: one ``stat`` per record up to the
        first waiting one, and a parse only for a record that changed since this
        process last read it. One whose only pending path sorts last, or which is
        offered nothing at all, still stats the whole directory. It does not
        prune, because it does not see the whole directory. The order is the
        glob's and no caller may lean on it — the drain asks for *a* pending path,
        never a particular one.

        Args:
            tree_key: The tree to look in.
            exclude: Paths the caller has already tried and lost a claim on.

        Returns:
            One matching summary, or ``None`` when there is none left.
        """
        tree = _tree_summaries(self._rag_dir(tree_key))
        with tree.lock:
            for file in self._record_files(tree_key):
                summary = _summary_or_skip(tree, file)
                if summary is None or summary.path in exclude:
                    continue
                if summary.row is not None and summary.row.status is RagStatus.PENDING:
                    return summary
        return None

    @contextlib.contextmanager
    def hold(self, tree_key: str, path: str) -> Iterator[None]:
        """Take *path*'s record lock exclusively, and release it whatever happens.

        The hold itself is :func:`akgentic.tool.core.locks.hold`'s. What
        stays here is the file this family contends on — :meth:`_lock_file`
        composes :data:`RECORD_LOCK_PREFIX` with a digest of the path, one lock
        file per record.

        A ``<meta>`` whose locks directory cannot be created logs one WARNING and
        yields unserialised, which is ``CardGate._hold``'s stated choice copied
        rather than re-decided. Failing closed instead would wedge the whole
        retrieval pipeline on a tree whose ``<meta>`` went read-only mid-session,
        and the degradation is the behaviour that was on offer before this lock
        existed at all.

        Args:
            tree_key: The tree the document belongs to.
            path: Workspace-relative path of the source document.
        """

        def warn(exc: OSError) -> None:
            logger.warning(
                "Workspace %s: could not take the record lock for %s — proceeding unserialised",
                tree_key,
                path,
                exc_info=exc,
            )

        with locks.hold([self._lock_file(tree_key, path)], on_failure=warn):
            yield

    def _record_files(self, tree_key: str) -> list[Path]:
        """Every record file under *tree_key*'s ``rag/`` directory, sorted.

        A missing directory is an **empty list**, not an error: a workspace that
        has never read a document has no directory, and that is the ordinary state
        rather than a failure.
        """
        try:
            return sorted(self._rag_dir(tree_key).glob(f"*{DOCUMENT_FILE_SUFFIX}"))
        except OSError:
            return []

    def _lock_file(self, tree_key: str, path: str) -> Path:
        """The lock file *path*'s record is contended on — a sibling of the tree.

        Named by the same digest :meth:`_file` uses, **for safety rather than for
        identity**: a workspace-relative path carries slashes and may be longer
        than a filename may be. Two paths colliding would cost a spurious
        serialisation and never a lost update.
        """
        return (
            meta_dir_for(tree_key)
            / locks.LOCKS_DIR_NAME
            / f"{RECORD_LOCK_PREFIX}{content_sha(path.encode())}"
        )

    def _rag_dir(self, tree_key: str) -> Path:
        """The directory holding *tree_key*'s records — a sibling of the tree."""
        return meta_dir_for(tree_key) / RAG_DIR_NAME

    def _file(self, tree_key: str, path: str) -> Path:
        """The file *path*'s record lives in, named by a digest of the path.

        ``content_sha`` is reused rather than respelled: this package has one
        definition of a digest on purpose, and a second expression of one is how
        two callers end up disagreeing about a name.
        """
        return self._rag_dir(tree_key) / f"{content_sha(path.encode())}{DOCUMENT_FILE_SUFFIX}"

    def _read(self, file: Path) -> DocumentEntry | None:
        """Parse one record file, or answer ``None`` and leave it where it is.

        Always the disk, never the summary map: this is the read every write
        decides on. So a read that Windows refuses during a replace is retried: taken
        for a miss, it would make the next write drop the index row.
        """
        try:
            raw = locks.retry_while_open(lambda: file.read_text(encoding="utf-8"))
        except OSError:
            return None
        return _parse_record(raw, file)

    @staticmethod
    def _atomic_write(target: Path, entry: DocumentEntry) -> None:
        """Dump *entry* to a temp file beside *target*, then replace it in one step.

        The replace is :func:`akgentic.tool.core.locks.atomic_write`'s; what
        stays here is the **rendering**. The spine takes text and knows nothing
        about YAML, so the entry becomes a string first — ``yaml.dump`` with no
        stream returns exactly the bytes it would otherwise have written to one.
        """
        locks.atomic_write(
            target, yaml.dump(entry.model_dump(mode="json"), default_flow_style=False)
        )


DOCUMENT_STORE_CLASSES: dict[str, type[DocumentStore]] = {"yaml": YamlDocumentStore}
"""The registry, with the one entry this story ships.

Shaped like ``LOCK_BACKEND_CLASSES``: a mutable dict a deployment assigns its own
store into, resolved **at call time** so an entry registered after this module was
imported is still found. A Mongo or Postgres document store is a second entry here
and nothing else.
"""


def resolve_document_store() -> DocumentStore:
    """Build the store ``AKGENTIC_DOCUMENT_STORE`` names, defaulting to ``yaml``.

    Called at bind time, unconditionally, beside ``resolve_lock_backend`` — so a
    typo in the variable fails the bind in front of the admin who set it rather
    than at the first document read.

    An **empty** value falls back rather than being honoured: a compose file
    interpolating an unset variable and a bare ``FOO=`` in an env file both
    arrive here as ``""``, and neither is somebody asking for a store called the
    empty string.

    Returns:
        A fresh store. The instance holds no per-tree state — the summary map
        it lists through is process-wide, shared by every instance — so the
        caller may share one instance across every tree it binds.

    Raises:
        KeyError: If the variable names no registered store — a configuration
            error, deliberately at start-up.
    """
    name = os.environ.get(DOCUMENT_STORE_ENV) or DEFAULT_DOCUMENT_STORE
    return DOCUMENT_STORE_CLASSES[name]()
