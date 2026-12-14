"""A search, whole — both legs, the fusion and the result, asked of the vector store.

**Nothing here holds a card, an actor or a proxy**, and nothing here imports
``card/``. The module is a pure function of *(cache, store, params, query)*: the
caller resolves those four and calls in, on whatever thread it is already on.
That is what makes "a search reaches no mailbox" a property of the code rather
than of a wiring convention — there is no mailbox in scope to reach.

**Both legs live here because a search has two, and splitting them is what went
wrong.** The *vector* leg — the query embed and the scoped similarity search —
moved onto the calling agent's thread in story 55-6 and sat in the capability's
wiring module; the *keyword* leg, the fusion and the render stayed on
``#Workspace`` behind a blocking ask, justified as *"the half whose inputs are
this actor's state and nothing else"*. That claim was false: the keyword leg
then read the document records off disk, through a
:class:`~akgentic.tool.workspace.documents.cache.DocumentCache` the card already
holds and built itself. So a search queued behind ``request_exec``,
``exec_status`` and every index worker's report, for work that is file reading —
and what needs a mailbox is a run whose report must land somewhere and the
children a Pydantic card cannot parent, which a search is neither (ADR-053
Decision 6). Leaving one leg in the wiring module while the other moved here
would have been the same split in a new place, so both are here.

**Both legs are answered by the vector store** (ADR-063 §1). The keyword leg is
``VectorStoreService.keyword_search``, over the text the store already holds for
every indexed chunk — so a search **lists no record**: it costs one embed, two
store queries and one record read per hit returned, for the hit's coordinates,
whatever the size of the tree. It used to parse every record of the tree to use
the few that still carried a cached body; the extraction cache is no longer on
this path at all.

**A search is still an ask.** Nothing here is ``async``, returns a future, spawns
a thread or acquires a lock: the calling agent is blocked for exactly as long as
the two store queries and the reads take.

**A read writes nothing.** Neither leg writes; building a hit reads one row. A
write on this path — of any kind, in any function here — is a defect until a
decision says otherwise.

**This module holds no gate.** The three degradation sentences belong to the
caller, which is the only layer that knows whether a card is bound at all; see
:meth:`~akgentic.tool.workspace.rag.RagFactories._rag_search_factory`, where the
ordering of them is load-bearing. What is here carries :data:`_NO_HITS` as the
result's ``note`` when at least one leg answered and nothing matched,
:data:`_UNAVAILABLE` when neither leg answered at all, and never raises out of a
leg.
"""

from __future__ import annotations

import logging
from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import BaseModel, field_serializer

from akgentic.tool.workspace.documents.models import RAG_COLLECTION

if TYPE_CHECKING:
    from akgentic.tool.vector_store.protocol import (
        SearchHit,
        VectorStoreParam,
        VectorStoreService,
    )
    from akgentic.tool.workspace.documents.cache import DocumentCache
    from akgentic.tool.workspace.documents.models import RagChunk

logger = logging.getLogger(__name__)

_NO_HITS = (
    "Nothing in the retrieval index matched that query. "
    "Use workspace_rag_list to see which files are indexed."
)
"""The ``note`` a search carries when retrieval works and nothing matched.

Deliberately **not** the unavailable sentence: "nothing matched" and "nothing is
indexed" are different problems with different next steps, and an agent handed
one sentence for both would retry the query when it should have indexed the tree.
"""

_UNAVAILABLE = "Retrieval indexing is not available for this workspace."
"""The ``note`` a search carries when neither leg answered — and the caller's gates' sentence.

Defined here, beside :data:`_NO_HITS`, because a search is now one of the places
that says it: when both legs *failed* — as opposed to both answering with nothing
— "nothing matched" would be an assertion about the data made when nothing was
asked. The capability's wiring imports it from here rather than spelling it
again, so the gate and the search cannot drift apart on the words.
"""


class MatchKind(StrEnum):
    """Which leg of the search answered for one hit.

    Total over the two legs: a hit is here because the vector leg supplied it,
    because the keyword leg did, or because both did. There is no fourth case —
    a fused key that resolves to neither leg becomes no hit at all.
    """

    SEMANTIC = "semantic"
    HYBRID = "hybrid"
    KEYWORD = "keyword"


class RagSearchHit(BaseModel):
    """One matched chunk, and everything needed to go and read around it.

    This is what replaced a rendered line. The point of the model is the four
    coordinate fields: an agent that has found the right passage can call
    ``workspace_read(path, offset=start_line, limit=end_line - start_line + 1)``
    and widen from there, instead of pulling a whole document back into its
    context window or re-parsing a string to find out where the passage lives.

    **Plain** :class:`~pydantic.BaseModel` **and not**
    ``SerializableBaseModel``: this model is serialised into a prompt and
    consumed, never persisted and reconstructed, so the ``__model__`` module-path
    discriminator that serializer stamps on every dump would buy nothing and
    would put this module's own import path in front of the model once per hit.

    **The** ``match`` **field is dumped as its bare value, and that is load
    bearing.** A plain ``model_dump()`` leaves an enum member as an instance, and
    this model rides into a persisted LLM history whose writer is an unsafe YAML
    dumper and whose reader is a safe loader — so a surviving ``MatchKind``
    instance is emitted as a ``!!python/object/apply:`` tag that the reader then
    refuses, taking the whole log with it. The serializer states that contract
    where it applies, leaving the attribute itself a real :class:`MatchKind` so
    ``hit.match is MatchKind.SEMANTIC`` keeps meaning something.

    Attributes:
        path: Workspace-relative path of the file the chunk is in.
        ordinal: Position of the chunk within its document, from zero. ``None``
            only when the vector store reported none either.
        chunk_count: How many chunks that document holds, so a reader knows
            where in the file this one falls. ``None`` when the row could not be
            resolved.
        start_line: The 1-indexed line of the extracted Markdown the chunk starts
            on. ``None`` when the row could not be resolved, **and** on a file
            indexed before ranges were recorded — ``workspace_rag_index(path,
            force=True)`` fills those in. It is never *refuse*.
        end_line: The 1-indexed line the chunk's last character falls on —
            inclusive both ends. ``None`` under the same two conditions.

            **The text of the hit is not the slice this range names.**
            ``compose_chunk_text`` prepends the heading path and re-synthesises a
            cut table's header row, so what was embedded is longer than the range
            and holds lines present in no document. Both statements are true and
            they are not reconciled: the range locates the chunk in its document,
            and :attr:`text` is what was matched.
        heading_path: The enclosing heading texts, outermost first. ``[]`` when
            the row could not be resolved, or when the chunk has none.
        score: The **raw** cosine of the vector leg, which is the only absolute
            number here. ``None`` — never ``0.0`` — on a keyword-only hit: the
            keyword leg is an indicator that fusion does not normalise, so there
            is no number to report, and ``0.0`` would read as *matched, badly*.
            The **fused** score is in no field at all; it is spent on the order
            of :attr:`RagSearchResult.hits` and means nothing outside one result.
        match: Which leg answered — see :class:`MatchKind`.
        text: The chunk's text as the vector store holds it — the vector hit's
            copy when there is one, the keyword hit's otherwise, and they are the
            same stored text. It never comes from the extraction cache, which is
            what keeps a file whose extraction body was evicted both searchable
            and readable.
    """

    path: str
    ordinal: int | None = None
    chunk_count: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    heading_path: list[str] = []
    score: float | None = None
    match: MatchKind
    text: str

    @field_serializer("match")
    def _dump_match_as_its_value(self, match: MatchKind) -> str:
        """Emit the string, never the member — see the class docstring."""
        return match.value


class RagSearchResult(BaseModel):
    """What a search answers — the hits, or the one sentence saying why not.

    Exactly one of the two carries the answer in practice: a search that matched
    has hits and no note, and a search that did not — nothing matched, retrieval
    is unavailable, the prefix was refused — has a note and no hits.

    Attributes:
        hits: The matched chunks, **best first** by the fused score. The budget
            is spent after filtering, so a fused key neither leg could resolve
            costs no slot.
        note: Why there is nothing to show, in the same words the callable used
            to answer bare. ``None`` when there are hits.
    """

    hits: list[RagSearchHit] = []
    note: str | None = None


def search_documents(
    cache: DocumentCache,
    store: VectorStoreService | None,
    resolved: VectorStoreParam | None,
    query: str,
    *,
    top_k: int,
    scope: str,
    path_prefix: str = "",
    alpha: float | None = None,
    score_threshold: float = 0.0,
) -> RagSearchResult:
    """Ask the store for both legs, fuse them, and answer a structured result.

    The two legs are combined by the one fusion rule the package shares. The
    vector leg is **not** routed through
    :func:`~akgentic.tool.vector_store.hybrid.semantic_scores`, and that is a
    correctness requirement rather than a preference: that helper takes no
    ``scope`` and no ``path_prefix``, and one ``workspace_chunks`` class holds
    every workspace of every team — a search through it would return another
    workspace's chunks. It also reduces its result to ``{ref_id: score}``,
    discarding the ``SearchHit`` that carries the text a hit answers with and the
    ``path`` / ``ordinal`` its coordinates are looked up by. ``fuse`` and the two
    constants are what this module reuses. The keyword leg is an **indicator**
    to ``fuse`` — keys only — exactly as it was when it ran over the records, so
    ranking stays one rule across the four backends whatever lexical score each
    one computes.

    **A search lists no record.** *cache* is read once per hit returned, by
    :func:`_locate_chunk`, for the hit's coordinates; the ``top_k`` budget is
    spent **after** filtering, so a hit neither leg could supply costs no slot
    and no read.

    **Every failure degrades and none of them raises**, and a failed leg is not
    an empty one. A leg that failed — or was never asked, because there is no
    store or no resolved param — answers ``None`` and has already logged its own
    warning; a leg that answered with nothing answers ``{}``. When **both** legs
    answered ``None`` the search answers :data:`_UNAVAILABLE`, not
    :data:`_NO_HITS`: "nothing matched" is not said when nothing was asked.

    Args:
        cache: This tree's document records, read for the coordinates of each hit.
        store: The engine the caller resolved, or ``None`` when it resolved none.
        resolved: The caller's resolved collection param, whose model and provider
            the query is embedded through, or ``None``.
        query: What to look for, in natural language.
        top_k: How many hits to answer with, clamped to at least one.
        scope: The resolved workspace path every query is scoped to.
        path_prefix: Restrict the search to paths starting with this. Already
            checked for metacharacters by the caller — see
            :data:`~akgentic.tool.vector_store.protocol.PATH_PREFIX_WILDCARDS`.
        alpha: Weight of the vector leg. ``None`` takes the fusion module's own
            default, which is the value the Weaviate client sends.
        score_threshold: Minimum **raw** cosine score, applied before fusion.

    Returns:
        A :class:`RagSearchResult` whose ``hits`` are best first; one with no hits
        and :data:`_NO_HITS` as its ``note`` when nothing matched; or one with
        :data:`_UNAVAILABLE` when neither leg answered.
    """
    from akgentic.tool.vector_store.hybrid import DEFAULT_ALPHA, fuse  # noqa: PLC0415

    budget = max(top_k, 1)
    vector_hits = _vector_hits(store, resolved, query, budget, scope, path_prefix, score_threshold)
    keyword_hits = _keyword_hits(store, query, budget, scope, path_prefix)
    if vector_hits is None and keyword_hits is None:
        return RagSearchResult(note=_UNAVAILABLE)
    hits = vector_hits or {}
    matches = keyword_hits or {}
    fused = fuse(
        list(matches),
        {ref_id: hit.score for ref_id, hit in hits.items()},
        alpha=DEFAULT_ALPHA if alpha is None else alpha,
    )
    found: list[RagSearchHit] = []
    for ref_id, _fused_score in sorted(fused.items(), key=lambda item: item[1], reverse=True):
        built = _hit(cache, hits.get(ref_id), matches.get(ref_id))
        if built is not None:
            found.append(built)
        if len(found) >= budget:
            break
    return RagSearchResult(hits=found) if found else RagSearchResult(note=_NO_HITS)


def _vector_hits(
    store: VectorStoreService | None,
    resolved: VectorStoreParam | None,
    query: str,
    top_k: int,
    scope: str,
    path_prefix: str,
    score_threshold: float,
) -> dict[str, SearchHit] | None:
    """Embed *query* and search the collection **within this workspace only**.

    **This is the whole external half of the vector leg, and it runs on the
    calling agent's thread.** Both round trips are here — the embed, and the
    ``search`` that on a cluster backend is a second HTTP call — because moving
    only the embed would leave a mailbox turn holding one of them, and a guard
    written against the embedder alone would go vacuous the moment it did.

    The ``scope`` predicate is mandatory on every workspace query (ADR-045 §5,
    §7) and both predicates go to the backend, so the ``top_k`` budget is never
    spent on another scope's objects. The call over-fetches by ``OVERFETCH``
    because fusion reorders and the caller drops what it cannot resolve.

    **A collection that was never created is the one failure with no gate ahead
    of it.** The actor used to search only once ``create_collection`` had
    succeeded; no card-side signal reproduces that, so a search against a
    collection that was never created reaches the backend and raises. The raise
    lands in the ``except`` below as a failed leg and one warning — the existing
    *every failure degrades* contract rather than a new hole. It is also the one
    state that **still spends**: one embed and one failing ``search`` per query,
    as it did before the move. The keyword leg's ``keyword_search`` raises there
    too, so the search answers the unavailable sentence — which is what the
    actor's gate used to answer, after discarding both round trips.

    **The caller's availability gate ahead of this function saves no round
    trip**, and the docstring this one replaces claimed that it did. That gate is
    ``store is not None and resolved is not None`` — precisely the condition the
    first branch below already short-circuits on, for free.

    **It never raises**, including out of building the embedder, which imports an
    optional extra.

    Args:
        store: The engine the caller resolved, or ``None`` when it resolved none.
        resolved: The caller's resolved collection param, whose model and provider
            the query is embedded through, or ``None``.
        query: What to look for, in natural language.
        top_k: The result budget, already clamped by the caller.
        scope: The resolved workspace path every query is scoped to.
        path_prefix: The caller's prefix, already checked for metacharacters.
        score_threshold: Minimum **raw** cosine score, applied before fusion.

    Returns:
        ``{ref_id: hit}`` for the hits at or above *score_threshold*, or ``None``
        when the leg failed or could not be asked.
    """
    if store is None or resolved is None:
        logger.warning(
            "Workspace %s: no vector store or no resolved param — the vector leg is not asked",
            scope,
        )
        return None
    try:
        from akgentic.tool.vector_store.embedding_actor import (  # noqa: PLC0415 — optional extra
            build_embedding_service,
        )
        from akgentic.tool.vector_store.hybrid import OVERFETCH  # noqa: PLC0415 — optional extra

        embedder = build_embedding_service(resolved.embedding_model, resolved.embedding_provider)
        vectors = embedder.embed([query])
        if not vectors:
            logger.warning(
                "Workspace %s: embedding a search query returned nothing — keyword only", scope
            )
            return None
        result = store.search(
            RAG_COLLECTION,
            vectors[0],
            top_k * OVERFETCH,
            scope=scope,
            path_prefix=path_prefix or None,
        )
    except Exception:
        logger.warning(
            "Workspace %s: the vector leg of a search failed — keyword only",
            scope,
            exc_info=True,
        )
        return None
    return {hit.ref_id: hit for hit in result.hits if hit.score >= score_threshold}


def _keyword_hits(
    store: VectorStoreService | None,
    query: str,
    top_k: int,
    scope: str,
    path_prefix: str,
) -> dict[str, SearchHit] | None:
    """Ask the store for the chunks whose stored text carries a query term.

    The lexical half of a search, answered by
    :meth:`~akgentic.tool.vector_store.protocol.VectorStoreService.keyword_search`
    over the text the store holds for **every** indexed chunk — so an exact term
    in a document nobody read recently is found, and no record is listed or
    parsed to find it. It needs no embedding, so it answers when the embedder is
    down. Same scope and prefix as the vector leg, the same ``OVERFETCH``, and
    on the caller's thread.

    The keys are ``chunk_id``s — the key space ``fuse`` combines on, and what
    ``SearchHit.ref_id`` carries. They are an **indicator** and not a score:
    ``fuse`` does not normalise this leg, whatever lexical score a backend sets.

    **It never raises.** A store call that fails is one warning and a failed leg;
    a blank query (no terms) is no call at all and an answered, empty leg — there
    is nothing to match, which is not a failure.

    Args:
        store: The engine the caller resolved, or ``None`` when it resolved none.
        query: What to look for; its whitespace-separated terms are matched.
        top_k: The result budget, already clamped by the caller.
        scope: The resolved workspace path every query is scoped to.
        path_prefix: The caller's prefix, already checked for metacharacters.

    Returns:
        ``{chunk_id: hit}``, ``{}`` for a blank query, or ``None`` when there is
        no store to ask or the store call failed.
    """
    if store is None:
        return None
    if not query.split():
        return {}
    try:
        from akgentic.tool.vector_store.hybrid import OVERFETCH  # noqa: PLC0415 — optional extra

        result = store.keyword_search(
            RAG_COLLECTION,
            query,
            top_k * OVERFETCH,
            scope=scope,
            path_prefix=path_prefix or None,
        )
    except Exception:
        logger.warning(
            "Workspace %s: the keyword leg of a search failed — vector only",
            scope,
            exc_info=True,
        )
        return None
    return {hit.ref_id: hit for hit in result.hits}


def _hit(
    cache: DocumentCache, vector_hit: SearchHit | None, keyword_hit: SearchHit | None
) -> RagSearchHit | None:
    """Build one fused hit — its coordinates, its score, its leg and its text.

    **The text is the store's**, from whichever leg supplied the hit — the vector
    hit's copy when there is one — and never a slice of the extraction cache:
    that is what keeps a file whose body was evicted searchable and readable. It
    is carried as the leg supplied it, with no strip: there are no blocks to read
    cleanly any more.

    **Every hit is located the same way**, keyword-only included: one
    :func:`_locate_chunk` read of its row, by the ``path`` and ``ordinal`` the
    store reported. A hit whose row will not resolve is still a hit. Its
    coordinates go ``None`` and its ``heading_path`` empty, and ``ordinal`` falls
    back to what the store itself reported — the chunk text is still the answer,
    and discarding the store's own ordinal would cost the caller the one
    coordinate it has left.

    Args:
        cache: This tree's document records, for the coordinate lookup.
        vector_hit: The vector hit, or ``None`` for a keyword-only match.
        keyword_hit: The keyword hit, or ``None`` for a vector-only hit.

    Returns:
        The hit, or ``None`` when neither leg supplied anything — which the
        caller skips without spending a result slot.
    """
    source = vector_hit if vector_hit is not None else keyword_hit
    if source is None:
        return None
    if vector_hit is None:
        kind = MatchKind.KEYWORD
    elif keyword_hit is not None:
        kind = MatchKind.HYBRID
    else:
        kind = MatchKind.SEMANTIC
    path = source.path or ""
    chunk, chunk_count = _locate_chunk(cache, path, source.ordinal)
    return RagSearchHit(
        path=path,
        ordinal=chunk.ordinal if chunk is not None else source.ordinal,
        chunk_count=chunk_count,
        start_line=chunk.start_line if chunk is not None else None,
        end_line=chunk.end_line if chunk is not None else None,
        heading_path=list(chunk.heading_path) if chunk is not None else [],
        score=vector_hit.score if vector_hit is not None else None,
        match=kind,
        text=source.text,
    )


def _locate_chunk(
    cache: DocumentCache, path: str, ordinal: int | None
) -> tuple[RagChunk | None, int | None]:
    """Return *path*'s chunk at *ordinal*, and its row's ``chunk_count``, in one read.

    Story 45-6 put ``path`` and ``ordinal`` on ``SearchHit`` precisely so that
    the chunk lookup is O(1) once the row is in hand. A hit whose ``path`` or
    ``ordinal`` is missing, whose ordinal is out of range, or whose stored chunk
    contradicts it, resolves to ``(None, None)`` and is answered with empty
    coordinates rather than being dropped — the chunk text is still the answer.

    **The count comes back with the chunk because the row is the expensive
    part.** ``cache.entry(path)`` is a YAML file opened and parsed
    (``DocumentStore.get_document`` → ``_read``), once per hit returned —
    keyword-only hits included, since neither leg holds a row; fetching
    ``chunk_count`` through a second ``entry()`` call would double a search's
    disk reads for one integer. These reads are the only ones a search makes.
    """
    if not path or ordinal is None:
        return None, None
    row = cache.entry(path).row
    if row is None or not 0 <= ordinal < len(row.chunks):
        return None, None
    chunk = row.chunks[ordinal]
    return (chunk, row.chunk_count) if chunk.ordinal == ordinal else (None, None)
