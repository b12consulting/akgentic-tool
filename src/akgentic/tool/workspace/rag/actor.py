"""The retrieval pipeline — the actor-side half of this capability.

**This is the retrieval capability's mixin, and it lives under the capability**
(ADR-053 Decision 6), exactly as :mod:`akgentic.tool.workspace.execution.actor`
holds exec's. :class:`~akgentic.tool.workspace.actor.WorkspaceActor` imports
:class:`DocumentsMixin` from here and composes it; that import is the assembly
point doing its job and not a capability leak, which is why ``rag/`` stays
deletable without touching another capability.

**What this module knows about a document lives in a file, not in actor state.**
Both halves of one document — the cached extraction and the retrieval row — are
one :class:`~akgentic.tool.workspace.documents.store.DocumentEntry` under
``<meta>/rag/``, reached through the
:class:`~akgentic.tool.workspace.documents.cache.DocumentCache` the card builds
and announces at bind time (ADR-051 Decision 6). A second process over the same
mount therefore reads the same cache with no shared memory, and nothing here
sends a delta to anybody: the two state fields, both dirty sets, ``_persist``,
``_send_delta`` and the restore hook they existed for are gone.

**The extraction cache is not here, and what is left is precisely what needs a
mailbox.** Filling and reading an extraction is not dispatch, so it has to keep
working for a card that enables neither exec nor retrieval and therefore creates
no actor at all (ADR-053 Decision 6): the lookup, the fill, the eviction pass and
the stale-marking a mutation causes are all
:class:`~akgentic.tool.workspace.documents.cache.DocumentCache`'s, called
directly by the card. What this module keeps is **indexing** — the ``#index-``
and ``#embed-`` children a Pydantic card cannot parent, and the reports they send
back — and it reads and fills the same cache through the same object.

**A search and a listing are not here either, since story 57-1.** Both read the
document records and nothing else, so both are the card's, in
``rag/search.py`` and ``rag/context.py``, run on the calling agent's own thread
(ADR-053 Decision 6). What is left on this mailbox is exactly what needs one.

**There is exactly one writer of a row here, and it writes to disk on the turn it
is called.** :meth:`DocumentsMixin._put_row` goes through the cache's own
``put_row``, which reads the entry, copies it with the one half that changes, and
puts it back — never a field-by-field rebuild (Golden Rule 12). There is **no
dirty set and no batching**: the ``batches_landed`` counter that deliberately
persisted nothing on its own turn now writes, which costs
``ceil(chunks / EMBED_BATCH_SIZE)`` rewrites of one file and is accepted
deliberately. The alternative is in-memory write-behind state, which is exactly
what moving to files removes, and the counter has to survive a crash or its file
parks at ``EMBEDDING`` until the reaper.

**The rule that survives, unchanged and load-bearing: a read writes nothing.**
Reads are the majority of workspace traffic, and a document-cache **hit** is a
read: it performs one ``get_document`` and no write at all. A write on a *read*
path — of any kind, in any of these methods — is a defect until a decision says
otherwise.

**An unannounced cache is an ordinary state and every path degrades through
it**, never an ``assert`` and never a raise: a lost announcement means the cache
misses and the index looks empty, which is visible and recoverable by rebinding.
:meth:`DocumentsMixin._cache` is where that is said once — it hands back a cache
over no store rather than a ``None`` every delegate would have to branch on.

Everything on the ask path here is O(1)/O(n) dict work on the actor thread, plus
bounded file reads while queueing and bounded calls to the store the card
announced — which is a proxy over the team's ``#VectorStore`` or a cluster client
with no actor behind it, never a child of this actor
(:meth:`DocumentsMixin._resolve_store`) — and **no external round trip at all**.
``rag_search`` used to embed the query on this thread and then call ``search`` on
a store that may be a cluster client with no actor behind it, which made two
network calls on one turn of the mailbox that owns the write gate; while either
was in flight, ``request_exec``, ``exec_status`` and every worker report queued
behind it. Both happen in
:func:`~akgentic.tool.workspace.rag.search.search_documents` now, on the
**calling agent's own thread** — which is already blocked waiting for that answer
and blocks nobody else — and so does the keyword half that was left here when
they moved. Do not put a network call back on this turn, and do not bring a
search back to it. The two slow halves of indexing happen elsewhere too:
extraction and splitting in a ``#index-`` worker, embedding in an ``#embed-``
worker, and each batch's ``add()`` lands on its own turn when its worker reports.
Nothing here raises: an exception in a document handler would kill the actor
that owns the write gate, so a document path degrades — a miss, a file left
``FAILED``, a cache that did not grow — and never propagates.
"""

from __future__ import annotations

import contextlib
import logging
from datetime import UTC, datetime, timedelta
from enum import Enum
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from pathspec import GitIgnoreSpec

from akgentic.core.agent_config import BaseConfig
from akgentic.tool.workspace.documents.cache import DocumentCache
from akgentic.tool.workspace.documents.models import (
    EMBEDDING_STALE_AFTER_S,
    EXTRACTOR_VERSION,
    RAG_COLLECTION,
    NewFileMessage,
    RagFile,
    RagStatus,
)
from akgentic.tool.workspace.documents.store import DocumentEntry, DocumentSummary
from akgentic.tool.workspace.models import WorkspaceConfig, content_sha
from akgentic.tool.workspace.rag.params import DEFAULT_RAGIGNORE, RAGIGNORE_FILE
from akgentic.tool.workspace.readers import _MIME_MAP, TEXT_EXTENSIONS, DocumentReader
from akgentic.tool.workspace.workspace import Filesystem

if TYPE_CHECKING:
    from collections.abc import Iterator

    from akgentic.core.agent import Akgent
    from akgentic.core.agent_state import BaseState
    from akgentic.tool.vector_store.embedding_actor import EmbeddingError, EmbeddingResult
    from akgentic.tool.vector_store.protocol import (
        VectorStoreParam,
        VectorStoreService,
    )
    from akgentic.tool.vector_store.vector import VectorEntry
    from akgentic.tool.workspace.rag.params import WorkspaceRagIndex
    from akgentic.tool.workspace.rag.worker import IndexFailure, IndexResult

    # The mixin consumes the actor's own surface — ``createActor``, the two proxy
    # builders, ``myAddress``, ``config``, ``state`` and ``team_id``. Naming the
    # base under ``if TYPE_CHECKING:`` is how ``ExecMixin`` already reaches its
    # own; at runtime the mixin contributes only ``object``, so the MRO the actor
    # declares is unchanged and nothing here shadows a sibling.
    _DocumentsBase = Akgent[WorkspaceConfig, BaseState]
else:
    _DocumentsBase = object

logger = logging.getLogger(__name__)

_INDEXABLE_EXTENSIONS: frozenset[str] = TEXT_EXTENSIONS | (
    DocumentReader.extensions - frozenset(_MIME_MAP)
)
"""What ``workspace_rag_index`` will accept — the set the read path already draws.

Not invented here and deliberately not re-listed: it is exactly the extensions a
read can already turn into text, minus the image formats. An OCR'd photograph is
not what this index is for, and ``_MIME_MAP`` is already the set that names them.
``read/`` draws the same line for ``expand_media_refs``; a second copy of
either extension list would drift.
"""

_UNAVAILABLE = "Retrieval indexing is not available for this workspace."
"""What ``workspace_rag_index`` answers with no vector store wired.

A sentence rather than an exception: this actor owns the write gate, and a
retrieval capability that raises would be a way for a misconfigured deployment to
take the gate down with it.
"""

_CHUNK_REF_TYPE = "workspace_chunk"
"""``VectorEntry.ref_type`` for every chunk this package stores."""


class _Walk(NamedTuple):
    """What one ``index_paths`` walk found — a local of that call, never state."""

    supported: list[str]
    """Files of an indexable type, workspace-relative."""

    unsupported: int
    """Files the walk met whose type cannot be indexed."""

    ignored: int
    """Indexable files ``.ragignore`` excluded, among those the walk reached."""

    unlisted: list[str]
    """Sub-directories whose listing failed; their records are not reconciled."""

    reconcilable: bool
    """False when the top-level listing failed for any reason but absence."""


def _argument_opts_in(path: str, spec: GitIgnoreSpec) -> bool:
    """Whether *path* is itself ignored, directly or through an ignored ancestor.

    ``""`` never opts in: the whole tree is not a request for anything ignored.
    """
    if not path:
        return False
    parts = path.split("/")
    for depth in range(1, len(parts) + 1):
        if spec.match_file("/".join(parts[:depth]) + "/"):
            return True
    return spec.match_file(path)


def _within(path: str, scope: str) -> bool:
    """Whether *path* is *scope* or lies under it, by whole path segments."""
    return not scope or path == scope or path.startswith(f"{scope}/")


class _Spawn(Enum):
    """What one claim attempt did, and why a boolean no longer says enough.

    ``_spawn`` used to answer ``True``/``False`` and ``_drain`` stopped on any
    ``False``. With two processes draining one tree, "somebody else claimed it"
    became ordinary and has to *continue*, while a spawn that **raised** must
    still stop the pass — a process that cannot start actors should not keep
    trying to. One boolean cannot carry both.
    """

    STARTED = "started"
    """A worker is running for the path, and this process is counting it."""

    CLAIMED_ELSEWHERE = "claimed-elsewhere"
    """The row moved between the pending read and the hold. Try the next path."""

    FAILED = "failed"
    """The spawn raised, or retrieval is not configured. Stop the pass."""


class DocumentsMixin(_DocumentsBase):
    """The retrieval pipeline, over the cache the card announced.

    Declares no Pydantic field and no state field: everything it uses is owned by
    the actor and initialised in its ``on_start``, and what it *persists* lives on
    disk. It defines no sibling's method either — in particular not ``deliver``,
    ``fail`` or ``cache_capacity``, any of which would silently take over the
    deferred delivery path or resize the exec LRU, because this mixin precedes
    ``ExecMixin`` and ``DeferredResultActor`` in the MRO.

    **The seven retrieval slots below are annotated here and assigned in
    ``WorkspaceActor.on_start``**, which is ``ExecMixin``'s arrangement for its
    own eight rather than a divergence: this mixin has no ``on_start`` and adds
    nothing to the chain. ``_workspace`` is the eighth annotation and is not one
    of the seven — it is the tree itself, owned by the actor and read by the card
    side too. There is no ``_embedder`` among them and none is coming back — the
    actor's own query leg was the only reader it ever had, and that leg is the
    card's.
    """

    _workspace: Filesystem
    _rag_params: WorkspaceRagIndex | None
    _rag_reader: DocumentReader | None
    _rag_collection: VectorStoreParam | None
    _vs_proxy: VectorStoreService | None
    _vector_store: VectorStoreService | None
    _index_workers: int
    _document_cache: DocumentCache | None

    ##
    ## The store — six delegates onto the cache the card announced
    ##
    def configure_vector_store(self, store: VectorStoreService) -> None:
        """Take the engine the card resolved — **tell** path, last writer wins.

        The shape ``configure_lock`` and ``configure_document_cache`` already
        have. It lands **before** ``enable_rag``, which is what makes it
        impossible for this actor to turn retrieval on under a store it has not
        been given; the card orders the two announcements and this method holds
        nothing but the slot.

        Last writer wins, and a replacement is not disruptive: two retrieval
        cards on one tree resolve the same collection from the same team, and
        the first ``enable_rag`` has already fixed the parameters for the tree,
        so a second card's store is bound only if the first never was.

        Args:
            store: The engine this tree's chunks are written into and searched.
        """
        self._vector_store = store

    def configure_document_cache(self, cache: DocumentCache) -> None:
        """Take the cache the card built — **tell** path, last writer wins.

        The shape ``configure_exec`` and ``configure_lock`` already have: the card
        builds the object in ``observer()`` and announces it here, so this actor
        never inspects a card and never resolves configuration of its own. A
        second announcement from a second card simply replaces the first; two
        cards on one tree resolve the same store from the same environment, so
        there is nothing for a first-call-wins rule to protect.

        **It carries the two document caps as well as the store**, which is what
        retired ``WorkspaceConfig.max_documents`` and ``max_document_chars``.
        Those travelled through get-or-create, so the first card of a team to
        bind fixed them for every later card of that team, with nothing raised;
        an announcement is last-writer-wins like every other one here.

        Args:
            cache: This tree's records, its two caps, and the store behind them.
        """
        self._document_cache = cache

    def _cache(self) -> DocumentCache:
        """The announced cache, or an empty stand-in over no store.

        **A missing announcement is an ordinary state and must stay one.** Every
        document path already degrades to a miss when no card has announced a
        store, and the six delegates below would each need the same ``None``
        branch to say so; handing back a cache whose store is ``None`` says it
        once, in the one place that knows the tree key.
        """
        cache = self._document_cache
        if cache is not None:
            return cache
        return DocumentCache(None, self.config.workspace_path, 0, 0)

    def _entry(self, path: str) -> DocumentEntry:
        """Return *path*'s stored record, or a fresh empty one."""
        return self._cache().entry(path)

    def _summaries(self) -> list[DocumentSummary]:
        """A summary of every stored record for this tree, in no guaranteed order.

        **Two callers here** — :meth:`reap_abandoned_rows` and :meth:`_reconcile`,
        whose questions are both about every row on the tree at once. Both only
        **select** from it: a summary decides no write, so each re-reads the
        record it acts on inside that record's hold, where the write is held.

        Callers that need an order sort for themselves: a directory glob's order
        is the file system's, and leaning on it is how a render stops being stable
        across runs.
        """
        return self._cache().summaries()

    @contextlib.contextmanager
    def _hold_record(self, path: str) -> Iterator[None]:
        """Serialise *path*'s record against every other process, for the block.

        Args:
            path: Workspace-relative path of the source document.
        """
        with self._cache().hold(path):
            yield

    def _next_pending(self, exclude: frozenset[str]) -> DocumentSummary | None:
        """One record waiting to be claimed, summarised, or ``None`` — never a whole listing."""
        return self._cache().next_pending(exclude)

    def _release_worker_slot(self) -> None:
        """Give back the slot one ``#index-`` worker was occupying in this process.

        One spawn produces exactly one report — ``IndexResult`` or
        ``IndexFailure`` — from a worker this actor created, so the count is
        balanced by construction. The floor at zero is there because it is a
        *count* rather than the set it replaced: an unknown path used to be a
        harmless ``discard``, and nothing in a resource bound is worth taking the
        gate's actor below zero over.
        """
        self._index_workers = max(0, self._index_workers - 1)

    ##
    ## The one row writer
    ##
    def _put_row(self, path: str, row: RagFile) -> None:
        """Write *row* as *path*'s index half, on this turn.

        The only writer of a row on this side, and it writes through the one
        writer there is —
        :meth:`~akgentic.tool.workspace.documents.cache.DocumentCache.put_row`,
        where the extraction half is preserved by construction and the suite's
        ``ast`` canary looks.

        Args:
            path: Workspace-relative path the row describes.
            row: The row, already derived by ``model_copy(update=...)`` or built
                fresh — never rebuilt by naming fields.
        """
        self._cache().put_row(path, row)

    ##
    ## Retrieval — enabling it, and the collection that is created lazily
    ##
    def enable_rag(
        self,
        agent_id: str,
        params: WorkspaceRagIndex,
        reader: DocumentReader,
        collection: VectorStoreParam,
    ) -> None:
        """Turn retrieval on for this tree — **tell** path, once per card.

        The actor cannot take any of this from :class:`WorkspaceConfig`, because
        the first bind fixes that for every card on the tree and the card that
        binds a tree first is routinely one with no retrieval capability at all.
        So a retrieval-capable card announces itself here instead, at bind time,
        exactly as ``configure_exec`` does. **The actor never inspects a card**;
        it has no handle on one.

        **The arbitration is gone; the keep-first that remains is defensive.**
        Deciding which chunking a tree uses is the *tree's* now, published at
        ``<meta>/policy.yaml`` and enforced at bind: a card carrying different
        chunking is refused there, naming both values. **A second card whose
        parameters differ only in ``ragignore`` legitimately passes that gate** —
        the seed is not policy — and arrives here; it keeps the first card's list,
        which matters only while ``.ragignore`` is absent
        (:class:`~akgentic.tool.workspace.rag.TreePolicy`).

        The branch is kept rather than deleted, and narrowly. This actor **must
        never raise on a tell path** — it owns the write gate — so it cannot
        enforce anything itself; and a route that bypassed the bind gate (a direct
        ``enable_rag`` in a spec, a worker resolving a different ``<meta>`` root)
        would otherwise silently re-chunk a tree mid-flight. So the assignment
        stays idempotent, and what would have been an arbitration is one DEBUG
        line saying where the decision actually lives — logged only for a
        difference in chunking, never for a different seed list.

        This is also where the collection is created — **lazily, and never in
        ``on_start``**: a workspace with retrieval off must never create one. It
        follows ``PlanActor._acquire_vs_proxy`` with one deliberate divergence:
        where that actor *raises* when the team's store is absent, this one logs
        and degrades when no card has announced it a store. **It spawns no store
        child and never did on this path** — :meth:`_resolve_store` says so in as
        many words, and the constant that used to name what such a spawn raises
        went with the last reader of it. A missing vector
        store is a configuration error for a planning tool, whose whole purpose
        it is; here it must never be fatal, because this actor also owns the
        write gate.

        Args:
            agent_id: The announcing agent, for the log line only.
            params: The chunking configuration the whole tree will use.
            reader: The extraction configuration, which lives on the card.
            collection: The vector collection's backend, dimension and tenant.
        """
        try:
            if self._rag_params is not None:
                if self._rag_params.model_copy(update={"ragignore": None}) != params.model_copy(
                    update={"ragignore": None}
                ):
                    logger.debug(
                        "Workspace %s: the tree's published policy record is the authority "
                        "on chunking and this actor is already carrying it; agent %s "
                        "reached enable_rag with %s past the bind gate and keeps %s",
                        self.config.workspace_path,
                        agent_id,
                        params,
                        self._rag_params,
                    )
                return
            self._rag_params = params
            self._rag_reader = reader
            self._rag_collection = collection
            self._acquire_vs_proxy()
        except Exception:
            logger.warning(
                "Workspace %s: could not enable retrieval — it stays off",
                self.config.workspace_path,
                exc_info=True,
            )

    def _acquire_vs_proxy(self) -> None:
        """Resolve the storage engine, create the collection, and bind it.

        **The slot holds a ``VectorStoreService``, not necessarily a proxy.** A
        backend that needs an actor is reached through a proxy over the team's
        ``#VectorStore``; a cluster backend is a client with no actor behind it.
        Which one arrived is the card's decision and is invisible here: the four
        methods this actor calls are all in that protocol, so nothing below this
        line can tell the two apart. (The attribute keeps the name ``_vs_proxy``:
        renaming it to ``_store`` is ~200 mechanical private sites, routed to its
        own follow-up.)

        **Nothing is re-marked here, and nothing is to be re-added.** An earlier
        shape put every ``EMBEDDED`` row back to ``PENDING`` the moment an
        in-memory store child was created, because that child had no checkpoint
        and therefore held nothing the rows claimed. Both the rows
        and the index are on disk now and outlive every engine, so that premise is
        gone and porting the rule would blank a good cache on every process start
        — one full re-extraction and re-embedding of every indexed file, charged
        to whoever pays for embeddings. A guard in the suite goes red for anyone
        who re-adds it.

        **Every call through it is an ask.** ``create_collection`` has to be known
        to have worked before anything is added; ``remove`` re-raises a missing
        collection as a ``RetriableError`` this actor must see to keep the
        superseded ids for a later retry; and ``add`` is one ask per batch **on
        its own mailbox turn**, when that batch's worker reports — not thirty in a
        row on one turn, which is what made it a tell before the embedding
        pipeline moved to this actor.

        **No embedder is built here any more.** One was, from the card's own
        ``VectorStoreParam``, because the query leg embedded on this thread; that
        leg is the card's now and builds its own from the same param, so a second
        one here would be an object nobody reads. Every worker this actor spawns
        is still handed that param's model and provider, which is the only thing
        the embedding budget ever travelled as.

        **Every outage drops to degraded mode.** A store that was never announced
        and a ``create_collection`` that fails each log one WARNING and leave
        ``_vs_proxy`` ``None``, so ``workspace_rag_index`` answers a sentence;
        anything unexpected propagates to :meth:`enable_rag`, which keeps
        retrieval off and logs it with its traceback. The order is
        ``create_collection`` then bind — so a store whose ``create_collection``
        fails is simply not bound, and the card that announced it is unaffected.
        This actor also owns the write gate, so a missing store must never be
        fatal here the way it is for planning. **The up-front gate is no longer
        what protects a file from parking at ``EMBEDDING``**: the write happens
        on this actor's own turn
        inside a ``try``, so an ask that raises settles the file ``FAILED`` with
        the reason there and then.
        """
        if self._rag_collection is None:
            logger.warning(
                "Workspace %s: no collection configured — retrieval stays in degraded mode",
                self.config.workspace_path,
            )
            return
        store = self._resolve_store()
        if store is None:
            return
        try:
            store.create_collection(RAG_COLLECTION, self._rag_collection)
        except Exception as exc:
            logger.warning(
                "Workspace %s: create_collection(%s) failed: %s — degraded mode",
                self.config.workspace_path,
                RAG_COLLECTION,
                exc,
            )
            return
        self._vs_proxy = store

    def _resolve_store(self) -> VectorStoreService | None:
        """Return the engine the card announced, or ``None`` to stay degraded.

        **This actor receives a store; it does not make one.** It creates no
        child, names no backend, calls no factory and asks no orchestrator — the
        card resolved all of that in ``observer()`` and handed the object over
        through :meth:`configure_vector_store`, which is the shape
        ``configure_lock`` and ``configure_document_cache`` already have
        (ADR-051 Decision 8). Whether the object is a proxy over the team's
        ``#VectorStore`` or a cluster client is invisible here and must stay so:
        the four methods this actor calls are all in the ``VectorStoreService``
        protocol and nothing below this line can tell the two apart.

        A **lost announcement** is the degraded case, and it is the only one left:
        one WARNING naming the workspace, ``_vs_proxy`` at ``None``, and
        ``workspace_rag_index`` answering its unavailable sentence — visible, and
        recoverable by rebinding. Nothing here can raise, because nothing here
        does anything.

        Returns:
            The announced store, or ``None`` when none was announced.
        """
        store = self._vector_store
        if store is None:
            logger.warning(
                "Workspace %s: no vector store was announced — degraded mode",
                self.config.workspace_path,
            )
        return store

    ##
    ## workspace_rag_index — the spawn side
    ##
    def index_paths(self, path: str = "", force: bool = False) -> str:
        """Queue every candidate under *path* and return what was accepted.

        Returns **immediately**. Everything here is O(n) over the candidate list
        on the actor thread — validate, read-and-hash, set ``PENDING``, spawn up
        to the concurrency cap — and no extraction, split or embedding happens on
        this turn.

        The ``_vs_proxy`` gate here refuses the whole capability when no vector
        store is wired. It is **not** what protects a file from parking at
        ``EMBEDDING``: each batch is written on the turn its worker reports, and a
        write that raises settles that file ``FAILED`` there and then.

        **What is skipped is the tree's, read on every call** (ADR-056): the
        ``.ragignore`` at the root prunes the walk, and a *path* the list itself
        ignores opts its subtree back in. **What is gone leaves the index on the
        same pass** — every record under *path* that the walk did not return is
        reconciled away by :meth:`_reconcile`, before the drain.

        Args:
            path: A file, a directory, or ``""`` for the whole tree.
            force: Re-index a file that is already current at these bytes.

        Returns:
            The five counts, or the degraded-mode sentence.
        """
        if self._vs_proxy is None or self._rag_params is None:
            return _UNAVAILABLE
        self.reap_abandoned_rows()
        walk = self._candidates(path, self._ignore_spec())
        unsupported = walk.unsupported
        queued = current = 0
        for candidate in walk.supported:
            sha = self._digest(candidate)
            if sha is None:
                unsupported += 1
                continue
            # The test and the write are one read-modify-write of one record, so
            # they run inside that record's hold: without it an enqueue can race a
            # claim in another process and reset a run that is already in flight.
            with self._hold_record(candidate):
                if self._is_accounted_for(candidate, sha, force):
                    current += 1
                    continue
                self._enqueue(candidate, sha)
            queued += 1
        removed = self._reconcile(path, walk)
        self._drain()
        return (
            f"{queued} file(s) queued, {current} already current, {unsupported} unsupported, "
            f"{walk.ignored} ignored, {removed} removed"
        )

    def _is_accounted_for(self, path: str, sha: str, force: bool) -> bool:
        """Whether *path* at *sha* needs no new work.

        True for a file already ``EMBEDDED`` at these bytes, and for one whose run
        over these same bytes is still in flight — re-queueing the latter would
        reset a live run and spawn a second worker for it. ``force`` overrides
        both, which is the whole of what ``force`` means.
        """
        if force:
            return False
        row = self._entry(path).row
        if row is None or row.indexed_sha != sha:
            return False
        return row.status in _IN_FLIGHT or row.status is RagStatus.EMBEDDED

    def _enqueue(self, path: str, sha: str) -> None:
        """Put *path* at ``PENDING`` for *sha*, keeping the old ids to supersede.

        The previous chunk set's ids move to ``superseded_chunk_ids`` **before**
        ``chunks`` is cleared, because re-index is add-then-remove and the old ids
        have to survive somewhere for the duration. Ids left over from a removal
        that previously failed are kept, so a later re-index retries them.

        ``indexed_extractor_version`` is stamped here beside ``indexed_sha``, in
        both branches and for the same reason: the two together identify the
        extraction this row's offsets were cut from, and indexing is what starts
        producing them.
        """
        now = datetime.now(UTC)
        row = self._entry(path).row
        if row is None:
            self._put_row(
                path,
                RagFile(
                    path=path,
                    status=RagStatus.PENDING,
                    indexed_sha=sha,
                    indexed_extractor_version=EXTRACTOR_VERSION,
                    updated_at=now,
                ),
            )
            return
        superseded = list(row.superseded_chunk_ids)
        # The membership set is built once. Rebuilding it per chunk is O(n²) on
        # the actor's mailbox turn, and an 800-page document is ~1,900 chunks.
        seen = set(superseded)
        for chunk in row.chunks:
            if chunk.chunk_id not in seen:
                superseded.append(chunk.chunk_id)
                seen.add(chunk.chunk_id)
        self._put_row(
            path,
            row.model_copy(
                update={
                    "status": RagStatus.PENDING,
                    "indexed_sha": sha,
                    "indexed_extractor_version": EXTRACTOR_VERSION,
                    "chunks": [],
                    "chunk_count": 0,
                    "batches_expected": 0,
                    "batches_landed": 0,
                    "superseded_chunk_ids": superseded,
                    "reason": None,
                    "updated_at": now,
                }
            ),
        )

    def _drain(self) -> None:
        """Spawn workers for ``PENDING`` files up to **this process's** concurrency cap.

        It writes rows for paths its caller never named — ``EXTRACTION`` or
        ``SPLITTING`` on a spawn, ``FAILED`` on a spawn that raised — and each of
        those reaches the disk on this turn, so it answers nothing and no caller
        has to guess whether it moved anything.

        **One filtered read per spawn, not one full listing.** ``next_pending``
        answers with the first waiting record it finds and looks no further: one
        ``stat`` per record up to the first waiting one, and a parse only for a
        record that changed since this process last read it. It is a
        short-circuit and not a bound: a pass offered nothing still stats the
        whole directory. What it never does is build a thousand records to pick
        one. It answers a summary, and the claim re-reads the row inside its hold.
        The read is re-taken on every pass rather than snapshotted, because every
        spawn writes a row and a snapshot would re-offer a path already moved out
        of ``PENDING``.

        ``tried`` is **local to this pass and never instance state**: it holds the
        paths whose claim this process lost to another, so the loop moves on
        instead of being offered the same still-``PENDING``-looking record for
        ever. Instance state would carry a lost claim into the next call, where
        the path may legitimately be pending again.

        **A lost claim continues; a spawn that raised stops the pass.** "Somebody
        else claimed it" is ordinary once two processes drain one tree. A spawn
        that *raised* means this process cannot start actors, and it should not
        keep trying to.
        """
        from akgentic.tool.workspace.rag.worker import (  # noqa: PLC0415 — see _batch_size
            MAX_CONCURRENT_INDEX_WORKERS,
        )

        tried: set[str] = set()
        while self._index_workers < MAX_CONCURRENT_INDEX_WORKERS:
            waiting = self._next_pending(frozenset(tried))
            if waiting is None:
                return
            outcome = self._spawn(waiting.path)
            if outcome is _Spawn.FAILED:
                return
            if outcome is _Spawn.CLAIMED_ELSEWHERE:
                tried.add(waiting.path)

    def _spawn(self, path: str) -> _Spawn:
        """Claim *path* and start one ``#index-`` worker for it, under its record hold.

        **The whole claim runs inside ``hold``, on a row re-read inside it.** That
        re-read is the load-bearing line: a hold taken around a decision made on a
        read from *before* it serialises nothing, and the shape without it passes
        every sequential test while excluding nobody. Two processes draining one
        tree would otherwise both see ``PENDING`` and both spawn a worker for one
        file — two paid embedding runs.

        **The spawn is inside the hold too**, and that is deliberate rather than
        careless: a claim written and then not spawned is a row nobody carries
        until the reaper finds it ten minutes later. ``createActor`` plus a tell
        is microseconds, and no extraction, split or embedding happens behind it.

        The worker is spawned with ``createActor`` and handed everything it needs
        in one payload, including the card's extraction configuration. It is
        **not** a ``DeferredWorker`` and is deliberately not routed through
        ``DeferredResultActor.request()``: that mechanism's reports land in this
        actor's exec result cache.

        The status it moves to says which half of the work the worker actually
        has to do — ``EXTRACTION`` when the body has to be produced,
        ``SPLITTING`` when the cache could supply one.

        Returns:
            Which of the three things happened — see :class:`_Spawn`.
        """
        params, reader = self._rag_params, self._rag_reader
        if params is None or reader is None:
            return _Spawn.FAILED
        with self._hold_record(path):
            row = self._entry(path).row
            # RE-READ INSIDE THE HOLD. ``next_pending`` offered this path while it
            # was ``PENDING``; between that read and this hold another process may
            # have claimed it, re-queued it at other bytes, or dropped it.
            if row is None or row.indexed_sha is None or row.status is not RagStatus.PENDING:
                return _Spawn.CLAIMED_ELSEWHERE
            markdown = self._cache().lookup(path, row.indexed_sha, EXTRACTOR_VERSION)
            if not self._start_index_worker(path, row.indexed_sha, markdown, params, reader):
                return _Spawn.FAILED
            self._index_workers += 1
            self._put_row(
                path,
                row.model_copy(
                    update={
                        "status": (
                            RagStatus.SPLITTING if markdown is not None else RagStatus.EXTRACTION
                        ),
                        "updated_at": datetime.now(UTC),
                    }
                ),
            )
        return _Spawn.STARTED

    def _start_index_worker(
        self,
        path: str,
        source_sha: str,
        markdown: str | None,
        params: WorkspaceRagIndex,
        reader: DocumentReader,
    ) -> bool:
        """Create *path*'s worker and hand it its request, or fail the file.

        Split out of :meth:`_spawn` so the claim there reads as the sequence it is
        — re-read, decide, start, write. A spawn that raised leaves the file
        ``FAILED`` on this turn rather than at ``PENDING`` for ever, and says so
        to the caller, which stops the pass.

        Returns:
            Whether a worker is now running for *path*.
        """
        from akgentic.tool.workspace.rag.worker import (  # noqa: PLC0415 — see _batch_size
            IndexRequest,
            IndexWorker,
            index_worker_name,
        )

        scope = self.config.workspace_path
        try:
            address = self.createActor(
                IndexWorker, config=BaseConfig(name=index_worker_name(scope, path))
            )
            self.proxy_tell(address, IndexWorker).receiveMsg_IndexRequest(
                IndexRequest(
                    path=path,
                    scope=scope,
                    source_sha=source_sha,
                    markdown=markdown,
                    params=params,
                    reader=reader,
                )
            )
        except Exception as exc:
            logger.warning("Workspace %s: could not spawn an index worker for %s", scope, path)
            self._fail(path, source_sha, f"{type(exc).__name__}: {exc}")
            return False
        return True

    ##
    ## Candidate discovery — every path through ``Filesystem``, never its root
    ##
    def _ignore_spec(self) -> GitIgnoreSpec:
        """The tree's ``.ragignore``, compiled — **read on every call, kept nowhere**.

        The file is the tree's and anyone not ``read_only`` may edit it, so the
        spec is a local of one ``index_paths`` call and is never cached on the
        actor: a cache would answer an edit with yesterday's list.

        An absent file is ordinary and falls back silently to the list this actor
        was announced in ``enable_rag`` — the card's ``ragignore``, or
        :data:`~akgentic.tool.workspace.rag.params.DEFAULT_RAGIGNORE`. A file that
        cannot be read or does not parse falls back to the same list with one
        WARNING naming it. Nothing here raises: ``workspace_rag_index`` is
        reachable from a model.
        """
        try:
            raw = self._workspace.read(RAGIGNORE_FILE)
            # ``utf-8-sig``: an editor's byte-order mark would otherwise glue
            # itself to the first pattern, which then silently matches nothing.
            return GitIgnoreSpec.from_lines(raw.decode("utf-8-sig").splitlines())
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            # ``UnicodeDecodeError`` and pathspec's ``GitWildMatchPatternError``
            # are both ``ValueError``s.
            logger.warning(
                "Workspace %s: %s cannot be used (%s) — matching the announced list instead",
                self.config.workspace_path,
                RAGIGNORE_FILE,
                exc,
            )
        params = self._rag_params
        announced = params.ragignore if params is not None else None
        try:
            return GitIgnoreSpec.from_lines(DEFAULT_RAGIGNORE if announced is None else announced)
        except ValueError:
            logger.warning(
                "Workspace %s: the announced ragignore list does not parse — matching the default",
                self.config.workspace_path,
            )
            return GitIgnoreSpec.from_lines(DEFAULT_RAGIGNORE)

    def _candidates(self, path: str, spec: GitIgnoreSpec) -> _Walk:
        """Walk *path* under *spec* and say what was found, skipped and unreachable.

        Every path goes through :class:`~akgentic.tool.workspace.workspace.Filesystem`,
        whose every entry point validates internally. Joining onto its private
        root instead is the traversal bypass this package has already had to close
        once.

        **Naming an ignored path opts its subtree back in** (ADR-056 Decision 4):
        when *path* itself matches, or an ancestor directory of it does, the walk
        under it ignores the spec entirely. It is a rule about the argument and
        not per-entry matching, because a gitignore directory pattern also matches
        every descendant — per-entry matching would still exclude
        ``node_modules/x.js`` when the caller named ``node_modules``.

        A path that escapes, does not exist, or cannot be listed is **skipped with
        a log line**, never an error: ``workspace_rag_index`` is reachable from a
        model, and a raise here would land in the agent's next turn as a failure it
        cannot act on. Only a path that is **absent** lets the pass reconcile its
        scope; any other listing failure reconciles nothing, so a transient error
        never wipes an index.
        """
        unlisted: list[str] = []
        try:
            found, ignored = self._walk(
                path, None if _argument_opts_in(path, spec) else spec, unlisted
            )
        except NotADirectoryError:
            found, ignored = [path], 0  # a single file, which is a legal argument
        except OSError as exc:
            logger.info(
                "Workspace %s: %r is not indexable: %s",
                self.config.workspace_path,
                path,
                exc,
            )
            return _Walk([], 0, 0, [], reconcilable=isinstance(exc, FileNotFoundError))
        supported = [
            candidate
            for candidate in found
            if Path(candidate).suffix.lower() in _INDEXABLE_EXTENSIONS
        ]
        return _Walk(supported, len(found) - len(supported), ignored, unlisted, reconcilable=True)

    def _walk(
        self, root: str, spec: GitIgnoreSpec | None, unlisted: list[str]
    ) -> tuple[list[str], int]:
        """List every file under *root*, depth-first, and count what *spec* ignored.

        Dot-prefixed names are skipped whole, **before** the spec is consulted, so
        no negation in ``.ragignore`` can bring one back. That covers the
        atomic-write staging files (``.<name>.<32 hex>.tmp``), the vestigial
        extraction sidecars (``.<name>.md``) and ``.ragignore`` itself.

        **A matched directory is pruned, not filtered**: it is never listed, so
        ``node_modules/`` costs one match and no descent. The cost of that is the
        count — a file inside a pruned directory is never met, so it is not in the
        ignored count, which counts only matched files of an indexable type that
        the walk actually reached. Matching is on workspace-relative paths, a
        directory with a trailing ``/``.

        A sub-directory that cannot be listed is recorded in *unlisted* — a local
        of the caller, never instance state — so reconciliation leaves its records
        alone.

        Returns:
            Every file found, and how many indexable files *spec* excluded.
        """
        found: list[str] = []
        ignored = 0
        for entry in self._workspace.list(root):
            if entry.name.startswith("."):
                continue
            relative = f"{root}/{entry.name}" if root else entry.name
            if entry.is_dir:
                if spec is not None and spec.match_file(f"{relative}/"):
                    continue
                try:
                    below, skipped = self._walk(relative, spec, unlisted)
                except OSError:
                    unlisted.append(relative)
                    continue
                found.extend(below)
                ignored += skipped
            elif spec is not None and spec.match_file(relative):
                if Path(entry.name).suffix.lower() in _INDEXABLE_EXTENSIONS:
                    ignored += 1
            else:
                found.append(relative)
        return found, ignored

    ##
    ## Reconciliation — what the walk did not return leaves the index
    ##
    def _reconcile(self, scope: str, walk: _Walk) -> int:
        """Remove every record under *scope* the walk did not return, and count them.

        Deleted files, newly ignored ones and files of a type that is no longer
        indexable all look the same from here: a record with a row and no
        candidate (ADR-056 Decision 5). Scope matching is segment-aware —
        ``docs`` covers ``docs/a.md`` and never ``docs2/x.md``.

        Three things are left alone: a record with **no row**, which is the
        extraction cache's own business; a record under a directory whose listing
        **failed**; and the whole scope when the top-level listing failed for any
        reason other than absence. A transient ``EACCES`` must not wipe an index
        and force every file under it to be embedded again.

        **Removal is visible to every team on the tree**, as re-indexing already
        is: ``workspace_chunks`` rows belong to the tree, not to a team.

        **A failed cleanup never fails the pass.** A record whose eviction, hold
        or ``STALE`` write raises is logged, counted as not removed and left for
        the next pass; the remaining records are still reconciled and the caller
        still drains.
        """
        if not walk.reconcilable:
            return 0
        kept = set(walk.supported)
        removed = 0
        for summary in self._summaries():
            path = summary.path
            if summary.row is None or path in kept or not _within(path, scope):
                continue
            if any(_within(path, directory) for directory in walk.unlisted):
                continue
            try:
                forgotten = self._forget_gone(path)
            except Exception:
                logger.warning(
                    "Workspace %s: could not reconcile %s, which is no longer indexed — "
                    "the next pass retries",
                    self.config.workspace_path,
                    path,
                    exc_info=True,
                )
                continue
            if forgotten:
                removed += 1
        return removed

    def _forget_gone(self, path: str) -> bool:
        """Remove *path*'s chunks, then its record — or keep it ``STALE`` to retry.

        ``_drop_superseded``'s split, for its reason: the two record touches run
        under the hold and ``proxy.remove`` does not, because a network call inside
        a cross-process lock is how a lock becomes a bottleneck.

        **An in-flight row is never evicted** — a worker is carrying it, or it is
        waiting to be claimed, and the next pass gets it. The second hold re-reads
        and evicts only the row the first hold read: the file may have been
        re-created and re-indexed by another process while the ``remove`` was in
        flight, and evicting that row would orphan chunks nobody removed. A row
        that moved on is the next pass's to judge.

        A ``remove`` that fails keeps the record, with its chunk ids owed in
        ``superseded_chunk_ids`` and its status ``STALE``, so the next pass
        retries. It never fails the pass.

        Returns:
            Whether the record was evicted.
        """
        with self._hold_record(path):
            row = self._entry(path).row
            if row is None or row.status in _IN_FLIGHT:
                return False
            owed = list(dict.fromkeys([c.chunk_id for c in row.chunks] + row.superseded_chunk_ids))
        proxy = self._vs_proxy
        try:
            if owed:
                if proxy is None:
                    raise RuntimeError("no vector store is bound")
                proxy.remove(RAG_COLLECTION, owed, scope=self.config.workspace_path)
        except Exception as exc:
            logger.warning(
                "Workspace %s: could not remove %d chunk(s) of %s, which is no longer indexed: "
                "%s — the record is kept for the next pass to retry",
                self.config.workspace_path,
                len(owed),
                path,
                exc,
            )
            self._keep_owed(path, row, owed, f"{type(exc).__name__}: {exc}")
            return False
        with self._hold_record(path):
            current = self._entry(path).row
            if current is not None and current != row:
                return False
            self._cache().forget_document(path)
        return True

    def _keep_owed(self, path: str, read: RagFile, owed: list[str], reason: str) -> None:
        """Keep *path*'s record ``STALE``, its chunk ids owed for the next pass.

        Only when the row is still the one *read* before the ``remove``: a row
        re-indexed meanwhile holds its own chunks, and owing those would have the
        next re-index at the same bytes remove the vectors it has just added.
        """
        with self._hold_record(path):
            row = self._entry(path).row
            if row is None or row != read:
                return
            self._put_row(
                path,
                row.model_copy(
                    update={
                        "status": RagStatus.STALE,
                        "chunks": [],
                        "chunk_count": 0,
                        "superseded_chunk_ids": list(
                            dict.fromkeys([*row.superseded_chunk_ids, *owed])
                        ),
                        "reason": f"could not remove its chunks: {reason}",
                        "updated_at": datetime.now(UTC),
                    }
                ),
            )

    def _digest(self, path: str) -> str | None:
        """Return the digest of *path*'s current bytes, or ``None`` if unreadable."""
        try:
            return content_sha(self._workspace.read(path))
        except OSError as exc:
            logger.info(
                "Workspace %s: skipping %r while indexing: %s",
                self.config.workspace_path,
                path,
                exc,
            )
            return None

    ##
    ## The settle side
    ##
    def receiveMsg_IndexResult(self, msg: IndexResult) -> None:  # noqa: N802
        """TELL, from a worker. Take its chunks and issue the embedding batches."""
        try:
            self._on_index_result(msg)
        except Exception:
            logger.warning(
                "Workspace %s: could not record the index result for %s",
                self.config.workspace_path,
                msg.path,
                exc_info=True,
            )

    def _on_index_result(self, msg: IndexResult) -> None:
        """Record *msg* and issue its ``add()`` batches.

        A report whose row has moved on writes nothing itself, but the
        ``_drain`` it frees a slot for spawns the next file, and that spawn's
        row reaches the disk on this turn like any other.
        """
        self._release_worker_slot()
        entry = self._live_entry(msg.path, msg.source_sha)
        if entry is None:
            self._drain()
            return
        if msg.extracted:
            # The worker did the extraction, so the cache learns from it — a fill
            # like any other, and the one write in this method that is not the
            # file's own transition.
            self._cache().fill(msg.path, msg.source_sha, EXTRACTOR_VERSION, msg.markdown)
        if len(msg.texts) != len(msg.chunks):
            self._fail(msg.path, msg.source_sha, "the worker returned mismatched chunks and texts")
            self._drain()
            return
        batches = ceil(len(msg.chunks) / _batch_size())
        self._put_row(
            msg.path,
            entry.model_copy(
                update={
                    "status": RagStatus.EMBEDDING if msg.chunks else RagStatus.EMBEDDED,
                    "chunks": msg.chunks,
                    "chunk_count": len(msg.chunks),
                    "batches_expected": batches,
                    "batches_landed": 0,
                    "reason": None,
                    "updated_at": datetime.now(UTC),
                }
            ),
        )
        if msg.chunks:
            self._issue_batches(msg)
        else:
            # An empty document is indexed the moment it is split: there is
            # nothing to embed and nothing to wait for.
            self._drop_superseded(msg.path)
        self._drain()

    def _issue_batches(self, msg: IndexResult) -> None:
        """Spawn one ``#embed-`` worker per ``EMBED_BATCH_SIZE`` chunks of *msg*.

        The entries are built whole here and handed to the worker whole, so the
        ``scope``, ``path`` and ``ordinal`` every scoped removal and every scoped
        search filters on never leave this actor's own objects.
        ``batches_expected`` is already written by the caller, before the first
        worker is spawned.

        A spawn that raises fails the file and stops issuing. Every later report
        for that path is then dropped by the status guard, exactly as the first
        error for a file wins today.
        """
        from akgentic.tool.vector_store.vector import VectorEntry  # noqa: PLC0415 — optional extra

        entries = [
            VectorEntry(
                ref_type=_CHUNK_REF_TYPE,
                ref_id=chunk.chunk_id,
                text=text,
                vector=[],
                scope=self.config.workspace_path,
                path=msg.path,
                ordinal=chunk.ordinal,
            )
            for chunk, text in zip(msg.chunks, msg.texts, strict=True)
        ]
        size = _batch_size()
        for start in range(0, len(entries), size):
            if not self._spawn_embedding(msg.path, msg.source_sha, entries[start : start + size]):
                return

    def _spawn_embedding(self, path: str, source_sha: str, batch: list[VectorEntry]) -> bool:
        """Start one ``#embed-`` worker for *batch*, or fail *path* and say so.

        The model and the provider come from ``self._rag_collection`` — the card's
        own param, which is authoritative from this story on. The worker is
        spawned with ``createActor`` and handed the batch in one payload, the shape
        :meth:`_spawn` uses for an index worker.

        **Every exit either spawns or fails the file.** ``batches_expected`` is
        already written when this is called, so a return that neither starts a
        worker nor settles the row leaves the file at ``EMBEDDING`` waiting for a
        report that nobody will send, until the reaper reverts it ten minutes
        later and the whole extraction repeats.

        Returns:
            Whether a worker is now embedding *batch*.
        """
        from akgentic.tool.core.deferred import WORKER_ROLE  # noqa: PLC0415 — cycle
        from akgentic.tool.vector_store.embedding_actor import (  # noqa: PLC0415 — optional extra
            EmbeddingRequest,
            EmbeddingWorker,
            embedding_worker_name,
        )

        collection = self._rag_collection
        if collection is None:
            self._fail(path, source_sha, "retrieval has no collection parameters")
            return False
        request_id = str(uuid4())
        try:
            address = self.createActor(
                EmbeddingWorker,
                config=BaseConfig(
                    name=embedding_worker_name(RAG_COLLECTION, request_id), role=WORKER_ROLE
                ),
            )
            self.proxy_tell(address, EmbeddingWorker).receiveMsg_DeferredPayload(
                EmbeddingRequest(
                    deferred_key=request_id,
                    collection=RAG_COLLECTION,
                    entries=batch,
                    request_ref=path,
                    embedding_model=collection.embedding_model,
                    embedding_provider=collection.embedding_provider,
                )
            )
        except Exception as exc:
            logger.warning(
                "Workspace %s: could not spawn an embedding worker for %s: %s",
                self.config.workspace_path,
                path,
                exc,
            )
            self._fail(path, source_sha, f"{type(exc).__name__}: {exc}")
            return False
        return True

    def receiveMsg_IndexFailure(self, msg: IndexFailure) -> None:  # noqa: N802
        """TELL, from a worker. Mark the file ``FAILED`` and free its slot."""
        try:
            self._release_worker_slot()
            if self._live_entry(msg.path, msg.source_sha) is not None:
                self._fail(msg.path, msg.source_sha, msg.reason)
            self._drain()
        except Exception:
            logger.warning(
                "Workspace %s: could not record the index failure for %s",
                self.config.workspace_path,
                msg.path,
                exc_info=True,
            )

    def receiveMsg_EmbeddingResult(self, msg: EmbeddingResult) -> None:  # noqa: N802
        """TELL, from an ``#embed-`` worker. Write the batch, count it, settle at the last.

        **The write happens here, and this is where the epic's gate now lives.**
        One ask per worker report, on its own mailbox turn — never thirty on one
        turn. An ask that raises settles the file ``FAILED`` with the reason on
        this turn, so a batch that could not land can no longer leave a file
        sitting at ``EMBEDDING`` for the reaper to find ten minutes later.

        Only the **final** transition persists on the success path. A batch that
        lands without settling its file writes ``batches_landed`` through
        ``_put_row`` and sends nothing on its own turn: the row is dirty and rides
        on the next delta — this file's final transition, or any other path's —
        so a 1,900-chunk document costs one delta rather than thirty, and the
        store is never wrong about a status, only one counter behind.

        The **first** report that fails the file marks it ``FAILED``, and every
        later report for the same path is dropped without a second transition —
        the status guard below is what does it.
        """
        try:
            self._on_embedding_result(msg)
        except Exception:
            logger.warning(
                "Workspace %s: could not record an embedded batch",
                self.config.workspace_path,
                exc_info=True,
            )

    def receiveMsg_EmbeddingError(self, msg: EmbeddingError) -> None:  # noqa: N802
        """TELL, from an ``#embed-`` worker. Fail the file with the worker's reason."""
        try:
            self._on_embedding_error(msg)
        except Exception:
            logger.warning(
                "Workspace %s: could not record an embedding failure",
                self.config.workspace_path,
                exc_info=True,
            )

    def _counting_row(self, collection: str, path: str | None) -> RagFile | None:
        """Return the row *path* is counting batches into, or ``None`` to drop the report.

        A report for another collection, for a path this actor never queued, or
        for a file that has already left ``EMBEDDING`` — settled, failed, or
        re-queued at other bytes — belongs to nothing and is dropped.
        """
        if collection != RAG_COLLECTION or path is None:
            return None
        row = self._entry(path).row
        if row is None or row.status is not RagStatus.EMBEDDING:
            return None
        return row

    def _on_embedding_error(self, msg: EmbeddingError) -> None:
        """Fail the file one worker could not embed for."""
        entry = self._counting_row(msg.collection, msg.request_ref)
        if entry is None or msg.request_ref is None:
            return
        self._fail(msg.request_ref, entry.indexed_sha, msg.error)

    def _on_embedding_result(self, msg: EmbeddingResult) -> None:
        """Write one embedded batch, then apply it to the row that is counting it."""
        entry = self._counting_row(msg.collection, msg.request_ref)
        if entry is None or msg.request_ref is None:
            return
        path = msg.request_ref
        proxy = self._vs_proxy
        try:
            if proxy is None:
                raise RuntimeError("no vector store is bound")
            proxy.add(RAG_COLLECTION, msg.entries)
        except Exception as exc:
            self._fail(path, entry.indexed_sha, f"{type(exc).__name__}: {exc}")
            return
        landed = entry.batches_landed + 1
        if landed < entry.batches_expected:
            # Written on this turn, where it used to ride on the next delta. The
            # cost is one rewrite of this file per landing batch; the counter has
            # to survive a crash or the file parks at ``EMBEDDING`` until the
            # reaper, and the only state-free alternative is not persisting it.
            self._put_row(path, entry.model_copy(update={"batches_landed": landed}))
            return
        self._put_row(
            path,
            entry.model_copy(
                update={
                    "status": RagStatus.EMBEDDED,
                    "batches_landed": landed,
                    "updated_at": datetime.now(UTC),
                }
            ),
        )
        self._drop_superseded(path)

    def _drop_superseded(self, path: str) -> None:
        """Remove the previous chunk set, now that the new one has landed.

        **Add-then-remove, and never the other way round.** ``chunk_id`` includes
        the source digest, so the new ids cannot collide with the old ones — which
        is what makes this ordering safe, and what makes the other ordering leave a
        file absent from search for minutes while the list still calls it stale.

        The call is wrapped, because the store's ``remove`` re-raises a
        missing collection as a ``RetriableError``. A failure leaves
        ``superseded_chunk_ids`` populated so a later re-index retries it, and
        never fails the file: the worst case is a few orphaned vectors, and the
        alternative is a file that is ``FAILED`` because of a cleanup.

        **The two record touches run under the hold; ``proxy.remove`` does not.**
        That is ``_gated``'s split, for its reason: a network call inside a
        cross-process lock is how a lock becomes a bottleneck, and a doubled
        ``remove`` is idempotent. With ``_enqueue``'s append and this clear both
        serialised, the list cannot be lost — which is the whole of the orphan.

        **The clear subtracts what was actually removed rather than blanking the
        field**, because the list is not this call's to own: a concurrent
        ``_enqueue`` on the next turn appends the ids *it* has just superseded,
        and blanking would drop them with nothing removed and nothing raised.
        Sequentially there is nothing to subtract and the field still ends empty.
        """
        with self._hold_record(path):
            row = self._entry(path).row
            if row is None or not row.superseded_chunk_ids:
                return
            owed = list(row.superseded_chunk_ids)
        proxy = self._vs_proxy
        if proxy is None:
            return
        try:
            proxy.remove(RAG_COLLECTION, owed, scope=self.config.workspace_path)
        except Exception as exc:
            logger.warning(
                "Workspace %s: could not remove %d superseded chunk(s) of %s: %s — "
                "they are kept for the next re-index to retry",
                self.config.workspace_path,
                len(owed),
                path,
                exc,
            )
            return
        removed = set(owed)
        with self._hold_record(path):
            current = self._entry(path).row
            if current is None:
                return
            remaining = [
                stale_id for stale_id in current.superseded_chunk_ids if stale_id not in removed
            ]
            self._put_row(path, current.model_copy(update={"superseded_chunk_ids": remaining}))

    def _live_entry(self, path: str, source_sha: str) -> RagFile | None:
        """Return *path*'s row when it is still the one *source_sha* was indexing.

        A report whose file has since been re-indexed at other bytes belongs to a
        run nobody is waiting for, and applying it would overwrite the live run's
        chunk set with a stale one.
        """
        row = self._entry(path).row
        if row is None or row.indexed_sha != source_sha:
            logger.debug(
                "Workspace %s: dropping an index report for %s — the row has moved on",
                self.config.workspace_path,
                path,
            )
            return None
        return row

    def _fail(self, path: str, source_sha: str | None, reason: str) -> None:
        """Mark *path* ``FAILED``, keeping whatever chunks it already had.

        The chunk set is deliberately not cleared: a previously indexed file stays
        searchable at its previous content, which is what makes a failure a
        degradation rather than a loss.
        """
        row = self._entry(path).row
        if row is None or (source_sha is not None and row.indexed_sha != source_sha):
            return
        self._put_row(
            path,
            row.model_copy(
                update={
                    "status": RagStatus.FAILED,
                    "reason": reason,
                    "updated_at": datetime.now(UTC),
                }
            ),
        )

    ##
    ## The ``EMBEDDING`` bound, and the gate's staleness signal
    ##
    def reap_abandoned_rows(self) -> bool:
        """Re-queue every in-flight row no live worker is carrying, and say if any moved.

        **Runs at the top of ``index_paths``, and never on a turn path** — not in
        the context-state provider, not in the snapshot render, not in the gate.
        It is a mutation, and one that fired on every turn of every agent carrying
        the card would be both wasteful and a write from a render.

        **It is the backstop for every row a worker was carrying and no longer
        is, whichever process that worker belonged to.** Every other way a batch
        can fail arrives as a message — a worker that could not embed tells
        ``EmbeddingError``, and a write that could not land raises on the turn it
        is attempted. A worker that died silently reports neither, and its file
        would otherwise stay ``EXTRACTION``, ``SPLITTING`` or ``EMBEDDING`` for
        ever: :meth:`_drain` spawns ``PENDING`` only and :meth:`_is_accounted_for`
        counts in-flight as current, so nothing else would ever move it.

        **One predicate, and it is the age bound alone.** With the index in one
        actor's memory there was a moment called "restore" at which every
        in-flight row was abandoned *by construction*, and a separate hook
        re-queued them with no age bound; folding that into this method left a
        second discriminator beside the bound, ``_index_active``, exempting the
        rows this process was carrying. That exemption is **deleted**, and the
        deletion is a stated behaviour change rather than a tidy-up.

        It was silently false for every worker in another process — the case the
        records moved to disk to support — so it never answered the question it
        looked like it answered. Honestly stated, the rule is: a row older than
        :data:`~akgentic.tool.workspace.documents.models.EMBEDDING_STALE_AFTER_S`
        is re-queued, in this process exactly as in another. What that costs is a
        local worker still running past ten minutes being joined by a second one,
        and the duplicate is harmless because
        :func:`~akgentic.tool.workspace.documents.models.chunk_id` is
        deterministic and every backend now **upserts** a row rather than
        appending it.

        ``chunks`` and ``superseded_chunk_ids`` are kept — the superseded ids are
        still owed a removal, and the chunk set keeps the row's heading paths
        renderable until a worker replaces it.

        **It selects from summaries and re-queues on a row re-read inside the
        hold.** The question is about every row on the tree at once, so it lists
        — summaries, never records — and applies :func:`_abandoned` to each. A
        candidate is then re-read inside its record's hold, the **same**
        predicate re-applied to that row, and only then written. That closes the
        window the listing used to leave: a row written back from a listing
        overwrote one a worker in another process had settled since — an
        ``EMBEDDED`` row back at ``PENDING``, with the old chunk set. The two
        unheld row writes the ``DocumentStore`` docstring records are a different
        window and are not touched here.

        **It never runs inside another hold.** ``index_paths`` calls it first,
        outside every hold, and so must any other caller: a second ``flock``
        descriptor on a record this process already holds would block.

        Returns:
            Whether any row was re-queued.
        """
        cutoff = datetime.now(UTC) - timedelta(seconds=EMBEDDING_STALE_AFTER_S)
        now = datetime.now(UTC)
        requeued = 0
        for summary in self._summaries():
            listed = summary.row
            if listed is None or not _abandoned(listed.status, listed.updated_at, cutoff):
                continue
            with self._hold_record(summary.path):
                row = self._entry(summary.path).row
                if row is None or not _abandoned(row.status, row.updated_at, cutoff):
                    continue
                self._put_row(summary.path, _requeued(row, now))
            requeued += 1
        if requeued:
            logger.info(
                "Workspace %s: %d file(s) left in flight past %.0fs with no live worker "
                "are queued again",
                self.config.workspace_path,
                requeued,
                EMBEDDING_STALE_AFTER_S,
            )
        return requeued > 0

    ##
    ## The upload handler — reachable from outside the framework
    ##
    def receiveMsg_NewFileMessage(self, msg: NewFileMessage) -> None:  # noqa: N802
        """TELL, from whatever accepted an upload. Index the paths it names.

        **It never raises, and that is the most load-bearing property here**
        (ADR-045 §5, §2). This handler is reachable from *outside* the framework,
        and an exception on this turn would kill the actor that owns the write
        gate for the whole team. Same contract and same shape as
        :meth:`receiveMsg_IndexResult`: the body is a private method, this wraps
        it, and a failure logs and leaves the actor alive.

        It returns ``None`` and the sender does not wait. The frontend's upload
        must not block on extraction, and a 500-page PDF must not hold an HTTP
        request open; progress is observed through ``workspace_rag_list``.

        **Its documented "records and does not spawn" path is unreachable today,
        and that is a consequence to know rather than a regression to repair.**
        A tree with no retrieval capability has no actor at all since story 55-8,
        so a notification naming it reaches nobody — and no sender exists outside
        this package to send one anyway (verified across ``akgentic-infra``, both
        deployment tiers, ``-agent``, ``-catalog`` and the frontend). The branch
        stays because the *first* card on a tree may enable indexing while a later
        one does not, which is the case it was written for; it is not a reason to
        keep an actor alive for a card that dispatches nothing.
        """
        try:
            self._on_new_files(msg)
        except Exception:
            logger.warning(
                "Workspace %s: could not accept a new-file notification",
                self.config.workspace_path,
                exc_info=True,
            )

    def _on_new_files(self, msg: NewFileMessage) -> None:
        """Validate, hash, queue and spawn — O(n) over the path list, and no more.

        **An upload indexes where a gate write only marks ``STALE``, and the
        asymmetry is the decision rather than an omission** (ADR-045 §4, §5). An
        upload is one deliberate human act; an agent write is a stream of them,
        and auto-indexing each would spend embedding credits on content that is
        about to change again.

        **With no retrieval capability enabled it records and does not spawn.**
        The handler has no capability flag of its own — it is a message handler,
        not a tool — so the actor's test is the state ``enable_rag`` left behind.
        Writing the rows ``PENDING`` means enabling retrieval later picks the
        files up; spawning would spend embedding credits in a team that never
        opted in. **That path is idempotent at the live digest too**, and for a
        stronger reason than tidiness: the index is on disk, so a fresh process
        over the same tree sees ``EMBEDDED`` rows before any retrieval card has
        enabled anything. Re-queueing such a row here would clear its chunk set
        into ``superseded_chunk_ids`` that no proxy will ever remove — losing the
        heading paths a search renders. The rows stay as they are, and a later
        ``workspace_rag_index`` is what moves them.
        """
        candidates = self._uploaded_candidates(msg.paths)
        if not candidates:
            return
        if self._rag_params is None or self._vs_proxy is None:
            recorded = 0
            for path, sha in candidates:
                if self._is_accounted_for(path, sha, msg.force):
                    continue
                self._enqueue(path, sha)
                recorded += 1
            logger.info(
                "Workspace %s: recorded %d of %d new file(s) from %s as pending — "
                "retrieval is not enabled on this tree",
                self.config.workspace_path,
                recorded,
                len(candidates),
                msg.source,
            )
            return
        queued = 0
        for path, sha in candidates:
            if self._is_accounted_for(path, sha, msg.force):
                continue
            self._enqueue(path, sha)
            queued += 1
        logger.info(
            "Workspace %s: %d of %d new file(s) from %s were queued for indexing",
            self.config.workspace_path,
            queued,
            len(candidates),
            msg.source,
        )
        self._drain()

    def _uploaded_candidates(self, paths: list[str]) -> list[tuple[str, str]]:
        """Return ``(path, digest)`` for every named path that can be indexed.

        **Every path goes through** :class:`~akgentic.tool.workspace.workspace.Filesystem`,
        which validates internally — never ``backend._root / path``. An upload
        handler taking caller-supplied paths is the most escape-prone surface this
        decision adds, and joining onto the private root is the traversal bypass
        this package has already had to close once.

        Every rejection is a **log line and a skip**, never an error, and the four
        that matter are all ordinary: a path that escapes the root, one that does
        not exist because the message raced the upload's own write, one whose type
        cannot be indexed, and one that is not a usable path at all.
        """
        found: list[tuple[str, str]] = []
        for path in paths:
            try:
                if Path(path).suffix.lower() not in _INDEXABLE_EXTENSIONS:
                    logger.info(
                        "Workspace %s: %r is not an indexable type — skipped",
                        self.config.workspace_path,
                        path,
                    )
                    continue
                # ``_digest`` reads through ``Filesystem``, whose ``resolve_path``
                # raises ``PathEscapeError`` — a ``PermissionError``, and therefore
                # an ``OSError`` the digest already absorbs alongside a missing file.
                sha = self._digest(path)
            except Exception:
                logger.info(
                    "Workspace %s: skipping an unusable entry in a new-file notification",
                    self.config.workspace_path,
                    exc_info=True,
                )
                continue
            if sha is not None:
                found.append((path, sha))
        return found


_IN_FLIGHT = frozenset(
    {RagStatus.PENDING, RagStatus.EXTRACTION, RagStatus.SPLITTING, RagStatus.EMBEDDING}
)
"""Statuses meaning "a run over these bytes has not finished yet"."""

_CARRIED_BY_A_WORKER = _IN_FLIGHT - {RagStatus.PENDING}
"""Statuses a worker is carrying — the three a row can only leave by being reported.

**Not "orphaned on restore", which is what this was called and is no longer
true.** There is no restore any more, and therefore no moment at which every row
in one of these statuses is abandoned by construction: the records are on disk
and another process may be working on one of them right now.
:meth:`DocumentsMixin.reap_abandoned_rows` is what decides, and it needs exactly
one more fact than this set — the age bound. The per-process exemption that used
to sit beside it is gone: it could only ever speak for workers in *this* process,
which made it silently false for the case the records moved to disk to support.
"""


def _abandoned(status: RagStatus, updated_at: datetime, cutoff: datetime) -> bool:
    """Whether a row at *status*, last moved at *updated_at*, is one the reaper re-queues.

    **Spelled once, over the two fields a row summary and a row both carry**, so
    the reaper's selection from a listing and its re-check inside the hold cannot
    drift apart.
    """
    return status in _CARRIED_BY_A_WORKER and updated_at < cutoff


def _requeued(entry: RagFile, now: datetime) -> RagFile:
    """*entry* back at ``PENDING`` with both batch counters reset — its chunks kept.

    A copy with the four fields that change, never a rebuild (Golden Rule 12).
    One re-queue survives — :meth:`DocumentsMixin.reap_abandoned_rows` — where
    there were three, so this is now the shape that one uses rather than the
    agreement three had to keep.
    """
    return entry.model_copy(
        update={
            "status": RagStatus.PENDING,
            "batches_expected": 0,
            "batches_landed": 0,
            "updated_at": now,
        }
    )


def _batch_size() -> int:
    """Return ``EMBED_BATCH_SIZE``, read here rather than duplicated.

    **The cycle these three function-level imports existed for is gone, and they
    stay function-level anyway.** ``documents/worker.py`` imported ``card.params``
    at runtime and ``card`` imports this actor package, so the constant could not
    be reached from this module's import block at all. The worker is
    ``rag/worker.py`` now and takes its parameter from ``rag/params.py``, so
    hoisting the three would work — this module already imports ``rag.context``
    at the top, which executes the same package ``__init__``.

    Hoisting them is an optimisation with a real import-order risk and no
    behaviour to gain, so it is not taken here. The ``# noqa`` comments say what
    they are now rather than repeating a cycle that no longer exists.
    """
    from akgentic.tool.workspace.rag.worker import EMBED_BATCH_SIZE  # noqa: PLC0415 — see above

    return EMBED_BATCH_SIZE
