# WorkspaceTool

Filesystem access for LLM agents, one tree per resolved workspace path: read, list, glob, grep,
view images, write, edit, patch, delete, mkdir and run shell commands — every path anchored to one
workspace root that nothing can escape.

```python
from akgentic.tool import WorkspaceTool
```

| | |
|---|---|
| Module | `akgentic.tool.workspace.tool` |
| Actor | `#Workspace-<scope>/<kind>/<leaf>` — the **resolved three-segment path**, slashes included, so two principals' `notes` are two actors over two trees. **Created only when the card enables a capability that dispatches** — `workspace_exec`, or one of the three `workspace_rag_*` fields; a read-only or read/write card creates none at all. Where one does exist it is an ordinary **team child**: made by its card through `getChildrenOrCreate`, in exactly one team's roster, stopped by that team's teardown. It owns **dispatch and no shared state** — with `workspace_exec` on, the tree's sandbox backend and the single worker thread that runs commands on it, plus the retrieval indexing pipeline. Two teams over one tree get two actors, and the tree orders them — see *Lifetime* below |
| Channels used | `TOOL_CALL` (11 callables, 13 with `workspace_exec`), `COMMAND` (`expand_media_refs`) |
| Optional extras | `[docs]` for binary reads, `[vision]` for image resizing |
| Environment | `AKGENTIC_WORKSPACES_ROOT` (default `./workspaces`) · `AKGENTIC_WORKSPACE_SHARED_KINDS` (default unset, which permits **no** shared tree — see *Sharing a tree across principals*) · `AKGENTIC_LOCK_BACKEND` (default `file`) · `AKGENTIC_DOCUMENT_STORE` (default `yaml`) · `AKGENTIC_WORKSPACE_EXTENSIONS` and `AKGENTIC_WORKSPACE_VALIDATORS` (default unset — see *What a write must pass*). The `SHARED_KINDS`, `LOCK_BACKEND` and `DOCUMENT_STORE` variables are read on every bind, and a value they cannot use fails that bind |
| External tools | `git` (optional — the journal, see below) |

---

## Four features, degrading independently

Everything below hangs off one distinction, and reading the card as a single feature is the usual
way to get it wrong:

| Feature | When it is on | What it costs you if it is off |
|---|---|---|
| **The write gate** | always — pure Python, no dependency, not configurable | nothing: it cannot be turned off |
| **The journal** | when `git` is on `PATH` and `git_journal=True` | history, attribution, and out-of-band *detection* — **not** the gate |
| **Sandboxed exec** | only when the card asks for it (`workspace_exec=…`, default off) | the two exec callables; nothing else changes |
| **Retrieval** | only when the card asks for it (any `workspace_rag_*`, all default off) | the three retrieval callables and the upload handler's indexing; nothing else changes |

The workspace does **not** need `git`. It does not need a sandbox backend. It does not need a
vector store. With none of them, the gate still refuses every stale write, because the gate hashes
the file rather than consulting a record of who wrote it.

Retrieval degrades further **within** itself: with the capability on and no store reachable, every
retrieval callable answers one sentence rather than raising, and a search whose embedding call fails
falls back to its keyword leg, which the store answers with no embedding. ("No store reachable"
means the backend this card's `vector_store` names could not be built — on the `local` backend
that is the **team's** `#VectorStore`,
which files the index under the tree's sibling metadata directory, and on a cluster backend there is
no actor at all, only a client that failed to connect. The in-memory backend is not a workspace
backend: a card that names it explicitly is refused at bind, and a card that names no backend gets
whichever one the environment provisions, with `local` standing in wherever that would have been
the in-memory fallback.) That is deliberate rather than defensive — this actor owns the
write gate, and a misconfigured vector store must not be a way to take the gate down with it.

---

## The ToolCard

```python
class WorkspaceTool(ToolCard):
    # Where the files live — two mutually exclusive ways to name the <leaf> (each selects
    # its <kind>), plus one orthogonal flag that chooses the <scope>
    workspace_id: str | None = None             # [A-Za-z0-9._-]{1,128}, refused at construction
    workspace_metadata_keys: list[str] = []
    workspace_sharable: bool = False

    # Read-side capabilities
    workspace_read: WorkspaceRead | bool = True
    workspace_view: WorkspaceView | bool = True
    workspace_list: WorkspaceList | bool = True
    workspace_glob: WorkspaceGlob | bool = True
    workspace_grep: WorkspaceGrep | bool = True
    expand_media_refs: ExpandMediaRefs | bool = True

    # The read-only gate
    read_only: bool = False

    # Write-side capabilities
    workspace_write: WorkspaceWrite | bool = True
    workspace_delete: WorkspaceDelete | bool = True
    workspace_edit: WorkspaceEdit | bool = True
    workspace_multi_edit: WorkspaceMultiEdit | bool = True
    workspace_patch: WorkspacePatch | bool = True
    workspace_mkdir: WorkspaceMkdir | bool = True
    workspace_rmdir: WorkspaceRmdir | bool = True

    # The journal
    git_journal: bool = False

    workspace_exec: WorkspaceExec | bool = False        # off unless asked for

    # Files seeded at wiring time
    resources: list[Resource] = []

    # Retrieval — read-side, all off unless asked for; any one turns retrieval on
    workspace_rag_index: WorkspaceRagIndex | bool = False
    workspace_rag_list: WorkspaceRagList | bool = False
    workspace_rag_search: WorkspaceRagSearch | bool = False
    vector_store: VectorStoreParam = VectorStoreParam()  # read only when retrieval is on

    # Caps
    max_observations_per_agent: int = 256
    max_documents: int | None = None                    # None ⇒ derived, not zero
    max_document_chars: int | None = None
```

Runtime state — the bound `Filesystem`, the actor proxies, the journal, the caches — lives in
`PrivateAttr`s and is deliberately not listed: none of it is configuration, none of it serializes,
and all of it is bound in `observer()` (next paragraph).

**One card, two modes.** There is no separate read-only class. `read_only` is a gate applied in
`get_tools()`: read-side callables are always built (subject to their own field), write-side ones
are built only when `read_only is False`. A capability field left at `True` on a `read_only=True`
card is therefore not a contradiction — it simply never reaches the model. `workspace_exec` is on
the **write** side: a command mutates the tree whatever it happens to be, so
`WorkspaceTool(read_only=True, workspace_exec=True)` registers neither exec callable.

**The backend and the actor are both bound in `observer()`, not in `__init__`.** `observer()` makes
**one** call to `resolve_workspace_path(...)` — the single place a workspace directory is derived —
and passes the result through the **sharing gate** before anything with a side effect: a shared
path whose kind this process does not permit raises there, before `get_workspace` creates the tree
(see *Sharing a tree across principals*). It then hands the result down as an already-resolved
value: a `Filesystem` rooted at `<AKGENTIC_WORKSPACES_ROOT>/<scope>/<kind>/<leaf>`, the
`#Workspace-<scope>/<kind>/<leaf>` actor that dispatches for the tree — only if exec or retrieval is
enabled, because nothing else needs a mailbox — and, only if exec is enabled, the sandbox backend. Nothing below re-derives it, which is what
makes it impossible for a backend to open a different directory from the one the gate and the journal
are guarding. `resources` are seeded in between. Reading `card.workspace` before that raises
`RuntimeError`; calling a mutation before it raises `RuntimeError` too, because there is deliberately
no ungated path to fall back to. Because every runtime handle is a `PrivateAttr`, none appears in
`model_dump()` and the card stays catalog-serializable.

**A card declaring `workspace_metadata_keys` makes one bind-time `get_metadata()` ask; a bare card
makes none.** The team's metadata is fetched only when this card names keys, so the overwhelming
majority of `WorkspaceTool()` instances gain no round trip at wiring time.

**The actor's name carries the resolved path, and that is load-bearing.** Two cards with different
`workspace_id` values in one team get **two** actors, each owning its own tree — and so do two
*principals* whose cards both say `workspace_id="notes"`, because the name carries the scope and the
kind as well as the leaf. A fixed name would collapse them onto one actor owning one of the trees, silently. The
sandbox backend needs no name of its own: it is held by the workspace actor whose tree it serves.

**Two teams of the same principal sharing one `workspace_id` reach one tree and two actors**, one
per team — and their writes are still ordered, because the ordering is on the **tree**: an
`fcntl.flock` held on the path for the whole check-and-write, and an `O_EXCL` marker for the whole of
a run. That holds across two *processes* as well, which a mailbox never did. The first bind of a team
fixes that team's actor's configuration. Two teams of **different** principals do not share a tree
unless the card asks: `notes` resolves under each owner's own scope, `alice/_id/notes` and
`bob/_id/notes`. Sharing across principals is `workspace_sharable=True`, valid with any of the three
kinds and honoured only where the platform permits that kind — never `workspace_metadata_keys`,
which is per-principal like the other two. See *Sharing a tree across principals*.

### Lifetime

- **A team child, created by its card — when its card dispatches.** `observer()` calls
  `getChildrenOrCreate` on its own team's orchestrator only when `_enabled_exec()` or
  `_rag_enabled()` says something needs a mailbox; a read-only or read/write card binds, seeds,
  sweeps, opens its journal and gates every mutation with no actor at all. **`WorkspaceAttached` is
  emitted on that team's stream by every successful bind either way** — it names the agent that
  bound the tree, not the actor, so it left the actor branch when the creation became conditional.
  Where an actor exists it is in exactly
  one team's roster, and **that team's two-phase teardown is the only thing that stops it** — no
  timer, no liveness sweep, no reap grace, no self-stop. Epic 51 needed all four because a hosted
  actor sat outside every team's teardown; a team child has an owner.
- **`attach` records the agent's name, and nothing else.** It is the only source for the name the
  git journal authors a commit with and the name an exec busy refusal prints — an id is a UUID, and
  *"agent '3f2a…'"* is something a model can read and nothing it can act on. Losing a name degrades
  to printing the id; it never breaks either message.
- **Read back from the tree, never handed over.** The extraction cache and the retrieval index are
  **files under the tree's sibling metadata directory** — one YAML record per source document under
  `<meta>/rag/`, written on the turn that changes it (ADR-051 Decision 6). A later actor, or a second
  process over the same mount, simply reads the same files; nothing is registered anywhere, nothing
  is handed to it, and there is no state to restore.
- **Nothing is restored, so nothing can be lost by a cold deployment.** A row that a worker was
  carrying when its process died is queued again by `reap_abandoned_rows`, which covers a crash in
  this process and one in another with a single rule: an in-flight row older than the staleness
  bound. The bound is what does the whole job — a row at `embedding` may belong to a worker that is
  alive in another process, and only its age tells the two apart.

---

## The write gate

**A mutation is refused unless the file is still what the writing agent last read.** That is the
whole rule. It is a precondition, not a lock: nothing is held while the agent thinks, and the check
happens at the moment of the write. One mutation needs no read to begin with: `workspace_delete`
replaces nothing, so an agent that never read the file holds no view the gate could protect — a
binary upload, which no read can record, is deletable at all because of this. A delete of a file
the agent *did* read is held to the rule like every other mutation.

### What an agent sees

A refusal arrives as a `RetriableError`, which is the package's "recoverable, retry with corrected
input" signal — so the whole text lands in the model's **next turn** and the model can act on it
without anyone writing recovery logic. A refused write does not land, and nothing is left half
done.

```
Refused to modify spec.md: it changed since you read it.
It was last written by agent 'reviewer'.
Read the file again, reconsider your change against what is there now, then retry.
Your content would have replaced the live file:
--- live/spec.md
+++ proposed/spec.md
@@ ... @@
```

Three ingredients, in order of value to the agent: **what to do next**, **who else wrote**, and
**what would have been destroyed**.

- The other writer is **named only when it is known** — that is, while the live bytes still hash to
  what that agent wrote. Once anything else has touched the path, the last accepted writer is no
  longer the author of what is on disk, so the refusal says the change came from outside the
  workspace tools (an upload, a sandbox run, or another team) rather than guessing a name.
- The diff is **live against proposed** — what your write would have replaced — not a diff against
  what you read. Your own read is still in your context; the live state is what you have not seen.
  It is capped at 200 lines, with a one-line notice saying how many were elided, because an
  uncapped diff of a large file would make the *refusal* the thing that breaks the turn.
- `workspace_edit` and `workspace_delete` have no proposed whole-file content, so their refusals
  carry the live file's line count and digest instead of a diff.

### The rules, as a user reads them

| Situation | `write` / `delete` | `edit` / `multi_edit` / `patch` |
|---|---|---|
| You have not read the file, and it does not exist | `write` ✅ creates it · `delete` ⛔ `File not found` | ⛔ read it before editing |
| You have not read the file, and it exists | `write` ⛔ read it before overwriting · `delete` ✅ — no view to protect | ⛔ read it before editing |
| You read it whole, and it has not changed | ✅ | ✅ full 7-strategy match cascade |
| You read only a **page** of it, and it has not changed | ⛔ a page is not a licence to replace the file | ✅ — the anchor is the precondition |
| It **changed** since you read it | ⛔ refused, with the diff | ✅ admitted, but matching drops to **exact only** |
| It was **deleted** since you read it | ⛔ refused once, then your next write is judged as a create | ⛔ refused once, same |

`workspace_mkdir` is routed through the actor but **not gated**: a directory has no content to
clobber, and directory creation is idempotent by design.

`workspace_rmdir` **is** gated, as the delete column generalised to a tree: a recursive removal
behaves like a `workspace_delete` of every file under the directory. It is **all-or-nothing** — one
stale view anywhere under it refuses the whole call before a single file is removed — and it locks
only the paths this agent holds a view of, never one per file. It never reaches the sandbox, so it
works where exec does not and does not take the exec hold. Without `recursive=true` only an empty
directory goes; `force=true` (which requires `recursive=true`) skips the view check and nothing
else. The docstring tells the model to set either **only when the user has explicitly asked** —
the tool cannot see the user's words, so that is a docstring rule rather than something the code
checks. The workspace root, a file, a missing path, a path outside the root and a path that is
itself a symlink are refused; links *inside* the tree are unlinked, never followed.

`workspace_patch` sits on the anchored column because its hunks' context is verified before they
are spliced. A patch whose context still matches applies on a changed file; one whose context
cannot be found anywhere is refused as stale. A **pure-add** patch over an existing file replaces
that file wholesale, so it answers to the whole-file column instead — otherwise a patch would be a
way around the gate.

### Four things worth knowing before you configure anything

- **No digest appears in any tool signature.** `workspace_write(path, content)` takes exactly what
  it always took. The precondition is derived server-side from what the agent was observed to read.
  Do not look for an `expected`, a `digest` or a `force` parameter: there is deliberately no bypass,
  because an escape hatch a model can reach for destroys the mechanism the first time a rejection is
  not understood.
- **Prefer `workspace_edit` to `workspace_write` for changing part of a file.** An anchored edit
  survives a teammate's concurrent change to an unrelated region of the same file, where replacing
  the whole file cannot. On a file that changed under it, the fuzzy cascade drops to exact matching
  — approximate matching against text somebody just rewrote is how a plausible edit lands in the
  wrong place — and a missed exact match is then reported as a *refusal* rather than the usual
  `[ERROR] old_string not found`, so the agent learns the file moved instead of retrying blind.
- **A paginated read does not license a whole-file write.** `workspace_read(path, offset=…)` records
  that a *page* was seen. The way through is `workspace_edit` on a still-matching anchor, not a
  bigger `limit`.
- **Observations do not survive a process restart.** They are the card's own in-memory map, not
  persisted. After a restart the first write to any path is refused until it is re-read. That is the
  safe direction and it is deliberate.

### What the gate catches that a registry would not

The hash is read from disk on **every** check and never cached. That is what makes the gate correct
against writers that never pass through the card at all: a frontend upload, a sandboxed command,
ADR-026 resource seeding, and another team bound to the same tree — a team of the same principal on
a per-principal tree, or a team of **any** principal on a `_shared` tree. None of the four announces
itself; all four are caught, because the check consults the file. Who the fourth can be is a fact
about the *layout*, not about the gate: the gate never knew which team wrote, and does not need to.

---

## The journal

When `git` is available and `git_journal` is on, **every accepted mutation is one commit**,
authored by the agent that made it.

```
$ git --git-dir workspaces/$SCOPE/_id/proj-42.git --work-tree workspaces/$SCOPE/_id/proj-42 log --oneline
9c1f0aa exec: 3 files          (builder)
41b0d3e out-of-band: changes from outside the tools   (out-of-band)
a77e214 edit: src/main.py      (reviewer)
1d5b8c2 write: spec.md         (planner)
```

- **Linear on `master`. No branches, no merges, no conflict resolution, no LLM in the loop.** A
  three-way merge of two agents' concurrent edits resolves *textually* while leaving the file
  *semantically* contradictory — and it fires precisely when the system is contended, by which time
  the agent who could have resolved it correctly is gone. A refusal is strictly better.
- **The repository is a sibling of the tree, never inside it**: workspace `foo` journals to
  `foo.git`. So it is not listable by `workspace_list`, not matchable by `workspace_glob`, not
  readable, and — the point — not inside any sandbox mount, where `git reset --hard` would destroy
  it.
- **A dirty tree is committed first, as `out-of-band`**, before the next agent's mutation touches
  disk. An upload or a previously timed-out run is never misattributed to whoever writes next.
- **One read path still dirties the tree.** An **image view** writes a resized sidecar beside its
  source, and an atomic write stages a `.spec.md.<hex>.tmp` beside its target. A **document read
  writes nothing at all** since ADR-045: its extraction is cached in `#Workspace`'s own state, which
  is why the cache is bounded and why an eviction costs one re-extraction rather than a file. A
  `.gitignore` covering both live patterns is seeded once at init — plus `.*.md`, kept for the
  vestigial extraction sidecars in trees that predate the change — and it is **not** optional
  hygiene: without it every agent's commit would be preceded by an `out-of-band` commit of
  regenerable noise. An existing `.gitignore` is never overwritten.

### When the journal is off

It degrades off — with **one** warning naming the workspace and the reason, and no further output —
in these situations:

| Condition | Deliberate? |
|---|---|
| `git_journal=False` on the card — and, for a tree's shared exec runs, on the card that bound **last** | yes |
| `git` is not on `PATH` | yes — an environment fact |
| The workspace is itself named `<name>.git`, colliding with workspace `<name>`'s journal | no — an operator mistake |
| A sibling `<name>.git` exists and is **not** a repository (it is another workspace's tree) | no — refusing here costs one workspace's history; not refusing scatters git internals through another team's tree |
| `git init` or `git config core.bare false` fails, so there is no usable repository | no — an old or broken git |
| An earlier `git` invocation exceeded its 15 s budget, or could not be spawned at all, in this actor's life | no |

The first four are the ones a configuration can cause; the last two are a git that will not work on
this machine.

The warning goes to the `akgentic.tool.workspace.journal` logger at bind time, and there is nothing
else to read: no card field, no tool output, no state that says "this tree has no history". If you
care about the last three, check the logs when a workspace is created. **The gate is unaffected in
every one of the five cases** — no failure in the journal can fail a mutation, because the bytes are
already on disk by the time a commit is attempted.

Note also that among the cards of one team on one tree, the **last** one to bind decides what that
team's shared exec runs are recorded in. Each card keeps its own journal, so its own mutations follow
its own `git_journal`; what the last bind settles is only the actor's, which is what an `exec` run's
discovered commit goes into. A second card arriving with `git_journal=False` therefore *does* turn
the actor's journal off, and rebinding the card that wants one turns it back on.

That is deliberate, and it replaced the opposite rule. The flag used to travel on the actor's
configuration, which get-or-create ignores on a hit — so whichever card bound first decided for every
later card of the team, silently and with no way to correct it short of tearing the team down.

---

## Sandboxed execution — `workspace_exec`

Off by default, and that is a security decision rather than a style one: `True` would give every
`WorkspaceTool()` in existence sandboxed shell execution through a dependency bump, and a Docker
container on the first command, in teams that never asked for one.

```python
WorkspaceTool(workspace_exec=True)                          # Docker, 15 s commands
WorkspaceTool(workspace_exec=WorkspaceExec(timeout_s=8.0))  # tighter command budget
```

The sandbox is Docker and has no mode: there is nothing to choose on the card, and a host without
Docker fails the first `workspace_exec` run rather than the bind.

Enabling it registers **two** callables — `workspace_exec` and `workspace_exec_result` — from one
field. They go together deliberately: a result collector with nothing to collect is a foot-gun.

**A command's write set is unknowable before it runs, so exec is fenced rather than gated.** For
the duration of a run the tree is held **exclusively** by that run:

- every **mutation**, from every agent, is refused immediately with
  `workspace busy — exec run <id> is in progress (agent '<name>')`. Immediately, not after a stall:
  ten seconds of silence inside a tool call is indistinguishable from a hang and gives the model
  nothing to react to, whereas a refusal naming the holder lets it read a file or answer the user;
- every **read** keeps working, throughout. The price of that is honest: a read during a run may see
  a half-written build artefact;
- a second `workspace_exec` is **refused**, with a message naming nobody, and its caller retries.

**The hold is a file, not a queue in one actor's memory.** A run takes an `O_EXCL` marker at
`<meta>/exec.lock` — a *sibling* of the tree, so no read capability can name it and a sandboxed
`rm -rf` cannot delete the lock guarding its own run. That placement is what makes it work where an
actor cannot: pykka has no remote addressing and a workspace singleton is one instance per process,
so two teams on two workers attached to one tree get two unsynchronised actors — while every
multi-worker deployment mounts **one** volume into all of them. `O_EXCL` on that volume is exclusive
exactly where the actor is not.

| At `request_exec` | Answer | What exists for it |
|---|---|---|
| tree free | run id, `RUNNING` | the marker, the in-memory record, one command submitted to the worker |
| tree held | a refusal naming **nobody** | — |
| the lock could not be taken at all | a refusal naming **nobody**, and saying so | — |

Three properties hold this together and none of them is optional:

- **The run id comes from the grant**, so the id the agent holds and the id in the marker on disk are
  one value by construction rather than by agreement. A caller leaves `request_exec` holding a handle
  to its *own* work or holding nothing at all, so no message on this path can name another agent's
  run.
- **The refusal names no run and no agent.** A refusal that quoted the holder's id is precisely the
  defect ADR-047 removed: a model emits several `workspace_exec` calls in one response, pydantic-ai
  runs them **concurrently**, and a loser would read the winner's id out of its refusal and collect
  it — an answer to a question it never asked, byte-indistinguishable from its own. A refused exec
  caller has no id of its own to be given instead, so it is given nobody's. The backend rendering the
  message has no access to the actor's display-name map either, so it could not do otherwise.
- **One run at a time reaches the worker**, which is what bounds teardown on the actor side: never
  more than one run's worth of liveness, comfortably inside the orchestrator's 30 s stop backstop.
  `WorkspaceActor.on_stop` releases the marker for the run it was holding, so a team that stops
  mid-run does not leave the tree locked for the next process to wait out.

**There is no FIFO ordering any more, and that is a deliberate behaviour change.** Among several
refused callers the first to **retry** wins, not the first to ask. The queue this replaced lived in
one process's memory and could not have ordered waiters across workers without becoming a
distributed scheduler. The cost is real and was taken knowingly: a refused `workspace_exec` raises
`RetriableError`, which `akgentic-agent` turns into pydantic-ai's `ModelRetry`, so a parallel batch
costs one LLM round trip per collision. "Restore the queue" is not the answer to a refusal seen in
the wild — the retry is.

**Every ordinary exit reports, so releasing the tree is ordinarily not a decision at all.** The
worker reports in a `finally`: a command that ran, one the budget killed, a backend that raised, a
binary the allowlist refused — all four arrive as a report, and the report releases the marker.
**The release happens after the discovered commit, never before.** The next acquirer may be in
another process, so an early release hands an uncommitted tree to a discovery this process cannot
see coming, and the finished run's files would land in somebody else's commit.

Two cases have no report to wait for, and each releases the tree:

| No report because | Noticed by | What happens |
|---|---|---|
| the **sandbox stopped** mid-run — no send primitive can see this, the request was delivered to an actor that was alive at the time | `workspace_exec_result`'s liveness check, the one place `is_alive` is consulted | the run is recorded `FAILED` naming the sandbox, **nothing is committed as its agent**, and the next admission resolves a *new* sandbox — the orchestrator skips a child that is no longer alive |
| the **child ignored the kill** and is still running past `budget + LEASE_GRACE_S` | the next mutation, poll or exec request, against the run's own clock | the tree is given back — the in-memory record **and** the marker — with one WARNING; the late report that may follow commits nothing and clears nothing, though its owner can still collect the outcome |

**Two clocks describe that wedge, and they agree by construction.** The actor measures
`started_at + budget + LEASE_GRACE_S` on the monotonic clock; a marker is stale at
`mtime + budget + LEASE_GRACE_S` on the wall clock, and a stale marker is taken over by the next
acquirer. They agree because **nothing refreshes the marker mid-run** — it is written once, at
acquire, so its mtime *is* the run's start. Do not add a heartbeat: a refreshed mtime turns a
bounded takeover into an unbounded one, and a child that ignores the kill is exactly the case that
would never refresh. The wall clock is forced rather than chosen (an mtime is not comparable with
`time.monotonic()`), so an NTP step or skew between two workers makes a takeover early or late by
the skew — never a lost hold.

Because the actor is passive — nothing releases on a timer — the wedge check also runs on
`workspace_exec_result`'s read path and at the head of `request_exec`. Without it a run that will
never report keeps refusing mutations until some unrelated request happens along. It costs one clock
read and one flag read.

A run belonging to an agent that has since stopped completes on its own budget and gives the tree
back when it reports; its output is simply never collected. There is no sweep that notices the agent
went — the agent and the actor belong to one team, so a teardown takes both.

**A run belongs to the agent that started it.** `workspace_exec_result` answers only the asking
agent's runs: an id from somebody else comes back as the existing recoverable `UNKNOWN`, carrying
the *asker's* own recent ids. No new state was introduced for it — "exists but is not yours" is a
distinction a model cannot act on differently. This is defence in depth rather than the fix: no exec
refusal publishes a foreign id any more. Ownership is read from a map capped at
`MAX_TRACKED_RUNS = 32` **per agent**, so an agent past its 33rd run can no longer collect its
oldest; the answer is a recoverable `UNKNOWN`, and the alternative — a second map keyed by run —
would leak for the life of the team.

A collected result now **names its run and its command**:

```
Run 60e4db01 (`git rev-parse HEAD`):
exit_code: 0 (OK)
stdout: acf1942f5389dd…
```

The provenance line is added by `format_status`, not by `format_outcome`: the outcome body is one
shared rendering, and the caller that knows the run is the one that names it.

**Mutations still refuse while a run holds the tree, and that asymmetry is deliberate.** `workspace_write`,
`_edit`, `_patch`, `_delete`, `_mkdir` and `_rmdir` are *gated*, not fenced: they declare their write set, so
a refusal is a precondition failure that costs nothing to re-issue and that the agent can act on
immediately (read the file, answer the user, ask the holder). Exec is the only operation whose write
set is discovered after the fact, which is why it is the only one whose work would be *lost* by a
refusal — but both are refusals now, and the two messages differ in one respect: **the mutation
refusal names the holder's run id and agent, and the exec refusal names nobody.** Naming the id in a
mutation refusal is safe precisely because that id is uncollectable by anyone but its owner, and it
is what lets a human reading the transcript see who is holding the tree.

Afterwards the write set is **discovered** — `git status --porcelain -uall` — and committed as one
commit attributed to the requesting agent, with the command in the body. That is where multi-file
atomicity comes from: a build touching nine files lands as one attributable unit. With the journal
off, the run still works; nothing is recorded.

**The call waits for the command, and a run id to collect later is the exception.** The agent's own
thread polls until the run reports, so an ordinary command returns its own output and the model is
never left holding a handle it has to redeem. That is deliberate: an agent inside a tool call cannot
do anything else — the call is
synchronous from the model's point of view, and it cannot yield and be resumed — so a short poll
does not save that latency, it converts it into LLM round-trips against an answer that cannot
change, and ends by telling the model to come back on a next turn it does not have. The tree is
held for the run's duration either way, so the *team* waits identically; only the requesting
agent's turn count differs.

**Under the default the wait covers the run**, resolved once at wiring time into the attempt count
whose last look falls as late as it still can inside the effective run budget **plus** a report
margin (~1 s). There is no turn to wait out any more: an admitted run starts immediately, and a
command that was refused never got an id to wait on.

The thread parked by that wait is the **caller's own tool thread**, never the actor's, and the
mailbox goes on draining — so reads, mutations and other agents' polls are unaffected. On the
ordinary path a poll costs **one clock read and one flag read**: the run is inside
`budget + LEASE_GRACE_S`. It is not unconditionally O(1), and the difference is worth stating rather
than glossing — a poll *can* release a wedged run's hold, on the no-report path above. That is the
anomaly path, not the poll path, and the work is what the tree needs done by whoever arrives first:
nothing releases on a timer, so a caller's own poll is the message guaranteed to arrive. One cost
comes with it and is accepted: a parked thread can outlive the orchestrator's 30 s stop backstop
during teardown — the same exposure one long run already has, not a new one.

A run that outlives that deadline comes back saying it passed its budget and naming its id, and
`workspace_exec_result('<id>')` collects the output whenever it does land. That degraded path is not
the normal outcome but does not disappear — it is what answers a run that hangs past its budget. An
id nothing was issued under, or one belonging to another agent, does not raise — it comes back with
that agent's own recent run ids, so a mistyped one is correctable.

A **positive** `poll_attempts` is unchanged: it asked for an explicitly bounded look and still gets
a run id when the count runs out.

**`poll_attempts` has three settings, each bounded by a different thing:**

| Setting | Meaning | Bounded by |
|---|---|---|
| `-1` (default) | wait out your run | the effective run budget **plus** a report margin (~1 s), resolved once at wiring into an attempt count. So a command killed at its budget still arrives as a readable `exit_code: 124` rather than as a timeout message |
| a positive count | a bounded look, then a run id | the effective run budget alone — no margin |
| `0` | no polling; the run id comes back immediately | — |

Anything below `-1` is a validation error rather than a second spelling of the sentinel.

**One budget bounds the run, and two other numbers are routinely mistaken for it:**

| Number | What it is | Default |
|---|---|---|
| `timeout_s` | **the run budget** — the only one that stops anything. It reaches `subprocess.run(timeout=…)` in the backend | 15 s, capped at `MAX_EXEC_BUDGET_S` (20 s) |
| `poll_attempts` × `poll_delay_seconds` | **a caller-side wait**, not a budget of the run: how long the agent's own thread stays inside the tool call before it hands back a run id | wait out the turn and the run, at 0.5 s granularity |
| the backend's own default | **a fallback**, reached only by a caller that passes no budget at all — which `workspace_exec` never does | 30 s |

Raising the wait cannot raise the budget: the poll buys more looking, never more running. The cap
exists because a Python thread cannot be cancelled — the sandbox's thread holds the orchestrator's
blocking `stop_children` open until the subprocess returns, so a run allowed past 20 s is a team
that cannot shut down inside its own 30 s backstop.

**`git` is not in the command allowlist**, and `.git` is never inside a sandbox mount. The second is
the guarantee — only the first token of a command is checked and `bash` is on the list, so
`bash -c "…"` walks straight past the allowlist. The filesystem placement is what a sandboxed run
cannot argue with.

---

## ToolCard fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `workspace_id` | `str \| None` | `None` | The `<leaf>` of the `_id` kind — a directory name **under the caller's own principal** by default, not under the workspaces root, and the tail of the actor's name. `None` ⇒ the `_team` kind, whose leaf is the team id, so each team gets its own tree. A fixed string names a **second tree of your own**: two agents in one team can hold two separate trees, and two teams of the *same* principal reach one tree (checked by the gate, not ordered by an actor). It does **not** share across principals on its own — two users declaring `notes` get `alice/_id/notes` and `bob/_id/notes`. For sharing that actually shares, add `workspace_sharable=True`, which the platform must permit for `id`. **One grammar** (`validate_workspace_id`): 1 to 128 characters, each an ASCII letter, a digit, `.`, `_` or `-`, and not a kind name (`_team`, `_id`, `_meta`) or a name ending in `.git` or `.index`, in any letter case. **Refused at card construction (catalog save, team creation, resume), never at bind**, so a name the workspace routes cannot serve never gets a tree: `"Customer Notes"` is a `ValidationError` naming the value and the rule. |
| `workspace_metadata_keys` | `list[str]` | `[]` | The `<leaf>` derived from the team's own metadata, under the `_meta` kind: `["customer_id", "case_id"]` over `ACME` and `42` resolves to `alice/_meta/customer_id-ACME__case_id-42` for principal `alice`. **Per-principal by default, like the other two kinds**: every team of one principal carrying the same values reaches one tree, and another principal's teams reach another. It is shared across principals only with `workspace_sharable=True` (`_shared/_meta/…`), where the platform permits `meta` — the inverse of the old layout, which shared every metadata tree across principals implicitly. Keys are a **sequence**: joined in declaration order, so the list reads as a refinement path from the coarsest scope down and `ls <scope>/_meta/` groups a customer's trees together — the trade being that two cards naming the same keys in different orders address different workspaces, which is visible in the directory name rather than silent. Values are percent-encoded, which is what keeps the join unforgeable. Only the resolver reads this field: a client learns which tree an agent bound from the `WorkspaceAttached` event the bind emits, whose `workspace_path` is the full three-segment path, never from a key list. **Mutually exclusive with `workspace_id`** — declaring both is a `ValidationError` at card construction, not a precedence rule. Every failure is a hard error at bind time, never a fallback to a user path: no metadata on the team, a key that is not a field of the metadata model, a value that is `None` or empty, or a joined leaf over 255 bytes. |
| `workspace_sharable` | `bool` | `False` | Whether the tree lives under the reserved shared scope, `_shared/<kind>/<leaf>`, instead of under the owning principal. Orthogonal to both layout fields and valid with all three kinds; not part of the mutual-exclusivity check. **A request, not a grant**: the bind fails unless `AKGENTIC_WORKSPACE_SHARED_KINDS` on the binding process permits the kind, and a refused request is never downgraded to the per-principal tree. A plain `bool`, so the value survives every catalog round trip. See *Sharing a tree across principals*. |
| `read_only` | `bool` | `False` | `True` removes every write-side callable from the tool list, `workspace_exec` included. The read side is unaffected. |
| `git_journal` | `bool` | `False` | Whether accepted mutations are recorded in the git journal. **Off by default**, because nothing in the system consumes the record: the gate re-hashes live and never consults it, and an agent's exec result carries only `exit_code`/`stdout`/`stderr`, so the journal is a human-facing audit trail you opt into. A plain field, not a capability param: it exposes no tool and nothing about it is expressible by a model. Turning it off loses history, attribution and out-of-band detection — it does **not** loosen the gate by one row. Each card keeps its own journal; for the exec runs a team's cards share, the **last** card to bind decides. |
| `resources` | `list[Resource]` | `[]` | Files written into the workspace at `observer()` time, before the agent's first turn. Seeding is **idempotent**: a resource whose `file_name` already exists is skipped, so restoring a team never clobbers a file the agent has since edited. |
| `workspace_read` | `WorkspaceRead \| bool` | `True` | Read a file with line-number pagination. |
| `workspace_view` | `WorkspaceView \| bool` | `True` | Return an image as `BinaryContent` for the model's vision endpoint. |
| `workspace_list` | `WorkspaceList \| bool` | `True` | List a directory, flat or as an ASCII tree. |
| `workspace_glob` | `WorkspaceGlob \| bool` | `True` | Find files by glob pattern. |
| `workspace_grep` | `WorkspaceGrep \| bool` | `True` | Regex search across file contents. |
| `expand_media_refs` | `ExpandMediaRefs \| bool` | `True` | `COMMAND`-only: expand `!!pattern` tokens in a prompt into image content. |
| `workspace_write` | `WorkspaceWrite \| bool` | `True` | Create or overwrite a file. |
| `workspace_delete` | `WorkspaceDelete \| bool` | `True` | Delete a file. |
| `workspace_edit` | `WorkspaceEdit \| bool` | `True` | Single find-and-replace. |
| `workspace_multi_edit` | `WorkspaceMultiEdit \| bool` | `True` | Ordered sequence of find-and-replace edits. |
| `workspace_patch` | `WorkspacePatch \| bool` | `True` | Apply a unified diff. |
| `workspace_mkdir` | `WorkspaceMkdir \| bool` | `True` | Create a directory tree. |
| `workspace_rmdir` | `WorkspaceRmdir \| bool` | `True` | Remove a directory — empty, or with everything under it on request. `WorkspaceRmdir.allow_recursive=False` limits it to empty directories and drops `recursive` and `force` from the schema. |
| `workspace_exec` | `WorkspaceExec \| bool` | **`False`** | Run a sandboxed shell command. Off by default, and the one field that registers **two** callables. |
| `workspace_rag_index` | `WorkspaceRagIndex \| bool` | **`False`** | Queue workspace files for retrieval indexing. On the **read** side of `read_only`: indexing itself derives from the tree and writes nothing into it. The one exception is the bind, not the index: a retrieval card that is not `read_only` seeds [`.ragignore`](#ragignore--what-indexing-skips) when the tree has none. |
| `workspace_rag_list` | `WorkspaceRagList \| bool` | **`False`** | Where every file stands in the index. `COMMAND` + `LLM_CONTEXT`, never `TOOL_CALL` — it is pushed into the context tail as a per-turn delta, so a tool call for it would be a round trip for what the model already has. |
| `workspace_rag_search` | `WorkspaceRagSearch \| bool` | **`False`** | Hybrid search over the indexed chunks. `TOOL_CALL` only — a search is something the model *does*, not something it is *shown*. Read side, like its two siblings. |
| `vector_store` | `VectorStoreParam` | `VectorStoreParam()` | Backend, dimension, tenant, embedding model and provider of the one `workspace_chunks` collection. The house name, shared with `PlanningTool` and `KnowledgeGraphTool`. It was once `rag_collection`, because a bare `collection` reads as "the workspace's collection of files" on a card whose other twenty fields are file operations — `vector_store` answers that objection rather than working around it. The backend it names also decides whether a store actor is created at all, and it is what the backend-configuration check reads. All of that only when a retrieval capability is on. |
| `max_observations_per_agent` | `int` | `256` | Cap on the paths this agent's observation map remembers, LRU-evicted over the cap. A card field because the map is the card's: one card is one agent, so the path dimension is the only one. Eviction costs a *refused* write rather than a stale accepted one, which is what makes an LRU safe here. |
| `max_documents` | `int \| None` | `None` | Row cap on the extraction cache. `None` is **not** zero and not "use the default" — it means *derive it* from the vector backend and whether retrieval is on. An explicit value always wins. |
| `max_document_chars` | `int \| None` | `None` | Character cap on the bodies the cache holds. Same three-way meaning. |

**The three retrieval capabilities are off by default for the reason `workspace_exec` is, one notch
weaker.** Every file capability defaults to on because the card already implies file access; these
three do not, because they reach the vector store and can spend embedding credits — a whole tree for
the indexer, one query embed per call for the search. A capability that costs money on somebody
else's account is opt-in.

**Enabling any one of them turns retrieval on for the tree.** The three are read by one predicate,
which three sites consult and must never disagree about: the backend-derived document caps, the
Weaviate configuration check, and the bind-time announcement to the actor. A card enabling only
`workspace_rag_search` therefore still creates the collection and still shrinks the cache on an
in-memory backend.

Every capability field follows the package-wide `ParamModel | bool` convention: `True` enables it
with defaults, `False` removes it from every channel, and an instance enables it with custom
parameters. Every param model also inherits `instructions: str | None` (appended to the tool
docstring the model sees) and `expose: set[Channels]` from `BaseToolParam`.

---

## Capability parameters

### `WorkspaceRead` — `workspace_read(path, offset=1, limit=…, force_document_regeneration=…)`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `expose` | `set[Channels]` | `{TOOL_CALL, COMMAND}` | Channels the capability reaches. `COMMAND` serves `/workspace_read`. |
| `default_limit` | `int` | `2000` | Maximum lines returned per call. Becomes the **default value of the `limit` argument in the tool signature**, so the model can still ask for fewer or more; it is a budget, not a hard cap. |
| `force_document_regeneration` | `bool` | `False` | Default for the same-named argument: **ignore a valid cache entry** and re-extract. The meaning is new in ADR-045 — it used to mean "ignore a file that happens to sit beside the source", which no notion of validity governed at all. A cache entry knows whether it describes the current bytes, so forcing now means overriding a *correct* answer: coherent, and rarely needed. A forced read still fills the cache with what it extracted. |
| `document_reader` | `DocumentReader \| bool` | `True` | Binary extraction policy. `True` ⇒ a default `DocumentReader()`, configured by the `AKGENTIC_DOCUMENT_READER_*` environment (out of the box: Pass 1, then the `openai` fallback when Pass 1 comes up short). `False` ⇒ reading a binary extension raises `ValueError` with an install hint. An instance ⇒ custom extraction, including the LLM fallback. |

The callable returns file contents with 1-indexed line numbers prefixed and a trailing notice when
truncated. A missing path or a path escaping the root surfaces as `RetriableError`, so the model
can correct itself.

**Binary reads** (`.pdf`, `.docx`, `.xlsx`, `.xls`, `.pptx`, `.msg`, `.epub`, and image
extensions) go through the `DocumentReader`, and the extracted Markdown is cached in the tree's
**sibling metadata directory** — never in a file beside the source (ADR-045 §3, ADR-051 Decision 6).
The sidecar it replaced is gone, and so is the read-path rule that used to return a dotfile ending
in `.md` as plain text. No read capability can name a cache file, because `<meta>` is beside the
tree rather than inside it.

The cache is keyed by path and hits only when the entry was produced from *these* source bytes by
*this* extractor version, so it can never serve a stale body: a changed file misses and re-extracts.
Each fill writes one YAML record, temp-then-`replace()`, so a torn write leaves the previous record
intact. It is bounded on two dimensions, a row count and a character total, so the metadata
directory stays bounded however many documents are read. Over the character cap the entry whose body
was **least recently extracted** keeps its metadata and drops its body; over the row cap that entry
loses its extraction outright. Every byte is regenerable from the tree, so an eviction costs one
re-extraction and never a wrong answer.

**Recency is `extracted_at`, stamped at the fill.** A cache *hit* refreshes nothing and writes
nothing: a read must never write, which is the rule the whole design rests on, and the price is at
most one extra re-extraction of a file that was read but not re-extracted.

An eviction does **not** de-index its file. Both halves of a document live in one record, so the row
cap clears the extraction half and leaves the index row exactly where it was; the record is removed
outright only when there is no row left in it.

#### `DocumentReader`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `llm_client` | `Literal["openai", "azure"] \| None` | `"openai"`, or `AKGENTIC_DOCUMENT_READER_PROVIDER` | Enables the Pass-2 vision fallback and picks its client: `OpenAI()` or `AzureOpenAI()`. `None` disables the LLM; Pass 2 then runs only if `docintel_endpoint` is set. |
| `llm_model` | `str` | `"gpt-6-luna"`, or `AKGENTIC_DOCUMENT_READER_MODEL` | Model used for the Pass-2 fallback — on Azure, the deployment name. |
| `docintel_endpoint` | `str \| None` | `None`, or `AKGENTIC_DOCUMENT_READER_DOCINTEL_ENDPOINT` | Azure Document Intelligence endpoint for Pass 2. Set it to OCR scanned PDFs, which the LLM fallback cannot read. |
| `extensions` | `ClassVar[frozenset[str]]` | see above | The extension set treated as binary. A `ClassVar`, not a field — not configurable per instance. |

Two passes: MarkItDown alone first; if the result holds fewer than 50 non-whitespace characters
**and** `llm_client` or `docintel_endpoint` is set, MarkItDown is retried with an `OpenAI()` (or
`AzureOpenAI()`) client built lazily and/or Document Intelligence. If both passes come up short
the reader returns `<!-- markitdown: no text extracted -->`.
Pass 2 is only built when Pass 1 falls short, so a successful text extraction never requires
credentials. Requires `akgentic-tool[docs]`; without it `extract_text` raises `ImportError` with
the install command, and a reader with `docintel_endpoint` set but no Azure SDK raises the same
hint. A reader builds each pass's `MarkItDown` converter on first use and keeps it (each
construction loads an ONNX model into native memory). The Document Intelligence key is read when
Pass 2 is first built, so a rotated key reaches only a new reader.

**Scanned PDFs need Document Intelligence.** MarkItDown hands the LLM client only to its image
and PowerPoint converters, so a PDF without a text layer stays empty after an LLM-only Pass 2.
With `docintel_endpoint` set, Pass 2 also registers MarkItDown's Document Intelligence converter,
which takes precedence over the LLM for every type it supports (PDF, images, Office). It
authenticates with `AKGENTIC_DOCUMENT_READER_DOCINTEL_KEY`, read when Pass 2 is first built and
never serialised with the reader, or with `DefaultAzureCredential` (managed identity) when that is
unset. The credential is passed explicitly because MarkItDown would otherwise pick up
`AZURE_API_KEY`.

**Defaults a host can override.** The tool keeps its own defaults (`openai`, `gpt-6-luna`). A
deployment overrides them for every reader built without explicit values by exporting
`AKGENTIC_DOCUMENT_READER_PROVIDER` and `AKGENTIC_DOCUMENT_READER_MODEL`; the tool is the only
reader of these names. The provider takes an `akgentic.llm` provider id:
`openai` / `openai-chat` select `OpenAI()`, `azure` / `azure-chat` select `AzureOpenAI()` (which
reads `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `OPENAI_API_VERSION`). Any other id logs a
WARNING and keeps the default; an empty value counts as unset; an explicit field value always wins.

### `WorkspaceView` — `workspace_view(path) -> BinaryContent`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `expose` | `set[Channels]` | `{TOOL_CALL}` | |
| `max_dimension` | `int` | `1568` | Longest-side pixel cap. Larger images are resized with LANCZOS, aspect ratio preserved, and the resized bytes cached in a sidecar named `.{stem}{ext}.{max_dimension}{ext}` beside the source. **`0` disables resizing** and returns the raw bytes. |

Supported formats are PNG, JPEG, GIF, WebP and BMP; anything else raises `RetriableError`.
Resizing needs `akgentic-tool[vision]` (Pillow). Without Pillow the tool still works — it logs a
one-time warning and sends the image unresized, which costs vision tokens rather than failing.

Use `workspace_view` to *look at* an image and `workspace_read` to *extract text from* a document.

### `WorkspaceList` — `workspace_list(path="", depth=…)`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `expose` | `set[Channels]` | `{TOOL_CALL, COMMAND}` | `COMMAND` serves `/workspace_list`. |
| `max_depth` | `int` | `1` | Default for the `depth` argument. `1` ⇒ flat list of immediate children; `0` ⇒ unlimited recursive tree; `N > 1` ⇒ tree N levels deep. Despite the name it is a default, not a ceiling — the model may pass any depth. |

Directories render as `name/`, files as `name (N bytes)`. An empty directory returns
`"Empty directory."`. Pointing at a file rather than a directory is a `RetriableError`.

### `WorkspaceGlob` — `workspace_glob(pattern, path="")`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `expose` | `set[Channels]` | `{TOOL_CALL}` | |
| `max_results` | `int` | `100` | Hard cap on returned paths. Unlike the two fields above this is **not** exposed as an argument — exceeding it appends a truncation notice. |

Patterns are standard globs (`**/*.py`, `src/**/*.ts`) with brace expansion (`*.{py,ts}`), matched
**case-insensitively**. Results are ordered by modification time, newest first, which is what
makes "what changed recently" answerable in one call, and what makes the `max_results` cut keep
the most relevant files rather than an arbitrary alphabetical slice.

### `WorkspaceGrep` — `workspace_grep(pattern, path="", include="")`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `expose` | `set[Channels]` | `{TOOL_CALL}` | |
| `max_results` | `int` | `100` | Matching lines returned **in total**, across all files; truncation is announced. |
| `max_line_length` | `int` | `2000` | Every returned line is cut to this many characters, so one minified file cannot flood the context. |

One engine, Python `re`, in-process — no external binary, so the same call answers the same on
every image. The contract:

1. **Syntax.** `pattern` is Python `re` syntax (lookaround works). An invalid regex comes back as
   `RetriableError`.
2. **Files.** Every regular file under `path` matching the `include` glob, except any file under a
   `.git` directory at any depth (so `path=".git"` searches nothing) and binary files — a NUL byte
   in the first 8 KiB. Hidden files are searched; `.gitignore` is **not** honoured.
3. **Containment first.** A candidate resolving outside the tree (an escaping symlink) is dropped
   before it is read, so it never spends the budget. A symlinked directory is not descended into.
4. **Order.** Newest-modified file first, ties by workspace-relative path ascending; lines within a
   file in file order. Line numbers are the ones `workspace_read` shows.
5. **Caps.** At most `max_results` matching lines in total, each cut to `max_line_length`.
6. **Truncation.** When a further match exists, a final line
   `[... truncated: showing first N matches; narrow pattern, path or include ...]` says so. The
   search stops at that match, so no total is counted.

The output is one `path:lineno: line` per match, or `No matches found.`

### `ExpandMediaRefs` — `expand_media_refs(prompt) -> list[str | MediaContent]`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `expose` | `set[Channels]` | `{COMMAND}` | **COMMAND only.** It is never offered to the LLM: it is a pre-processing step applied to a prompt *before* the model sees it. |

Replaces `!!pattern` (or `!!"pattern with spaces"`) tokens with the matching images as
`MediaContent`. Image matches are sorted by path; a match whose extension is a readable document
but not an image becomes the hint `!!name[=> Use workspace_read tool]`; a pattern matching nothing
becomes `!!_pattern_[Error: no image found]`. A prompt with no `!!` token returns `[prompt]`
unchanged. The result may contain trailing empty strings when the prompt ends on a token — filter
with `[p for p in parts if p != ""]`.

Note this capability ignores `read_only` and the `TOOL_CALL` gate: `get_commands()` registers it
whenever the field resolves to anything other than `False`.

### Write-side params

`WorkspaceWrite`, `WorkspaceDelete`, `WorkspaceEdit`, `WorkspaceMultiEdit`, `WorkspacePatch` and
`WorkspaceMkdir` add **no fields of their own**: each carries only the inherited `expose` and
`instructions`. `expose` is `{TOOL_CALL, COMMAND}` for write, delete and mkdir, which also serve a
[slash command](#slash-commands), and `{TOOL_CALL}` for the three edits. `WorkspaceRmdir`
(`{TOOL_CALL, COMMAND}`) adds one field, `allow_recursive: bool = True` — a deployment setting:
`False` exposes `workspace_rmdir(path)` with neither `recursive` nor `force` in its schema, and
`/workspace_rmdir` then removes empty directories only. They exist so a deployment can disable one
operation, move it to another channel, or attach policy text to its description:

```python
WorkspaceTool(
    workspace_delete=False,                       # no deletions, ever
    workspace_patch=WorkspacePatch(
        instructions="Patches must apply cleanly; do not force overlapping hunks.",
    ),
)
```

### `WorkspaceExec` — `workspace_exec(cmd, cwd="")` and `workspace_exec_result(run_id)`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `expose` | `set[Channels]` | `{TOOL_CALL, COMMAND}` | `TOOL_CALL` serves the two callables, `COMMAND` the `/workspace_exec` pair. Taking exec off **both** channels skips the wiring entirely — no backend is built and no actor is created. |
| `timeout_s` | `float` | `15.0` | Budget for the **subprocess**, handed to the backend. Capped at `MAX_EXEC_BUDGET_S` (20 s), which sits below the orchestrator's 30 s stop backstop. |
| `poll_attempts` | `int` | `-1` | How many times the agent's own thread looks for a result. `-1` is the sentinel for "wait out my run" — resolved at wiring into the count whose last look falls as late as it still can inside the effective run budget plus a report margin, so an ordinary command returns its own output and the model never sees a run id; a positive count is a bounded look clamped to that budget without the margin; `0` opts out of polling and takes the run id immediately. Below `-1` is a validation error. |
| `poll_delay_seconds` | `float` | `0.5` | Seconds between those looks — the granularity of the wait, not its length. The length comes from `poll_attempts` resolved against the run budget, and can never outlast the run it waits for: past that point there is nothing left to wait for. |

None of these reaches an LLM-facing signature: nothing lets a model name a timeout or a git
argument. There is no `mode` field any more — a stored card that still carries one loads and ignores
it. See the [sandbox backend reference](../sandbox/README.md) for what the Docker backend isolates,
the bundled image, and how a deployment replaces the backend with one of its own.

---

### `WorkspaceRagIndex` — `workspace_rag_index(path="", force=False)`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `expose` | `set[Channels]` | `{TOOL_CALL, COMMAND}` | |
| `chunk_chars` | `int` | `1200` | **Target** chunk size in characters. Soft: packing stops at the first block that would take the chunk past it, so a chunk lands near this size from below. |
| `chunk_overlap_chars` | `int` | `150` | Overlap **budget**, honoured in whole blocks, so a chunk never starts mid-sentence. `0` disables overlap. |
| `max_chunk_chars` | `int` | `4000` | **Hard ceiling**, and the only point at which an atomic block — a table, a fenced code block, a list — is ever cut. It is what keeps a chunk inside the embedding model's input limit. |
| `min_chunk_chars` | `int` | `200` | Below this a chunk merges **forward**, and only under the same heading path. A chunk never crosses a heading boundary, which outranks this. |
| `prepend_heading_path` | `bool` | `True` | Embed `"Invoice > Payment terms > Late fees"` ahead of the chunk's slice. Read by the **embedder**, never by the splitter: the heading context is composed at embed time and never stored, which is what keeps a stored chunk a pair of offsets rather than a copy of the document. |
| `ragignore` | `list[str] \| None` | `None` | Gitignore patterns written to `.ragignore` when the tree has none. `None` means `DEFAULT_RAGIGNORE`. A seed, never an override: once the file exists it is the only list read. Not part of the tree's published policy, so two cards with different seeds bind one tree. |

Sizes are in characters rather than tokens so the splitter stays uncoupled from any one model, at
roughly four characters per token. A configuration the splitter could not honour — a target outside
its own bounds, or an overlap at or above the target — is a validation error at configuration time
rather than a surprise at index time.

The callable **returns immediately** with five counts:
`"{queued} file(s) queued, {current} already current, {unsupported} unsupported, {ignored} ignored, {removed} removed"`.
Everything behind it is bounded work on the actor's thread — a tree walk through the backend, one
read per candidate to hash it, and up to four worker spawns. No extraction, split or embedding
happens on the calling agent's thread or on the actor's. Watch `workspace_rag_list` for progress.

`force` re-indexes a file that is already current at its own bytes; without it, a file already
indexed at its live digest — or one whose run over those same bytes is still in flight — is a no-op.

#### `.ragignore` — what indexing skips

A `.ragignore` file at the **tree root** lists what `workspace_rag_index` skips, in **gitignore
syntax** (matched by `pathspec.GitIgnoreSpec`, on workspace-relative paths). It is the tree's own
list: any card that is not `read_only` can edit it with the ordinary write tools, and the next call
honours the edit, because the file is **re-read on every call** and cached nowhere.

- **Directories are pruned, not filtered.** A matched directory is never listed, so
  `node_modules/` costs one match and no descent. The cost is the same as in git: a `!` line can
  never re-include anything under a pruned directory, so `node_modules/` followed by
  `!node_modules/lib/` keeps `lib` out. To keep part of an ignored directory, ignore its
  **contents** instead of the directory — `node_modules/*` then `!node_modules/lib/`.
  `node_modules/*` does not match the directory itself, so the walk descends and the negation
  applies.
- **The dot-prefix skip stays**, hard-coded and applied before the list: no negation brings back a
  dot-prefixed name, which guards the package's own staging files. `.ragignore` is dot-prefixed, so
  it is never indexed itself.
- **The type filter stays.** The extension allowlist decides what is indexable and the list only
  subtracts from it. A `!` line re-includes a path, never a type: `!*.png` is a silent no-op, with
  no warning, and never makes an image indexable.
- **Seeding.** A card with retrieval on that is not `read_only` writes `.ragignore` at bind time
  **only when the tree has none** — its `ragignore` field, or `DEFAULT_RAGIGNORE`'s 13 patterns
  (dependency trees, build output, coverage reports, logs, `package-lock.json`, minified scripts).
  Types the allowlist never indexes — `*.lock`, `*.map`, `*.min.css` — are not listed. An existing
  file is **never overwritten**, a `read_only` card writes nothing, and a refused bind writes
  nothing. A seed write that fails logs a WARNING and does not fail the bind.
- **The seeded header.** The patterns follow a comment block that says what the file is and that it
  wins over the card's list, lists the indexable extensions — generated from the allowlist when the
  file is written, so it is a snapshot of that moment — and states the two rules above: a `!` line
  never adds a type, and the `dir/*` + `!dir/sub/` idiom for keeping part of an ignored directory.
- **Fallback.** With no file, the walk matches the list the actor was announced: the first
  retrieval card's `ragignore`, or `DEFAULT_RAGIGNORE`. A file that cannot be read or does not parse
  falls back to the same list with one WARNING naming it; the call never raises.
- **Naming an ignored path opts it in.** When the `path` argument itself matches the list —
  directly, or because an ancestor directory is ignored — the walk under it ignores the list
  entirely: `workspace_rag_index("node_modules/some-lib")` indexes that library. Otherwise the list
  applies under `path` exactly as under `""`. The opt-in lasts until a pass over a wider scope
  applies the list again, which reconciles the subtree back out. To keep such a subtree for good,
  change the list: replace `node_modules/` with `node_modules/*` and add `!node_modules/some-lib/`.

`ignored` counts indexable files the list excluded **among those the walk actually reached**. A file
inside a pruned directory is never listed, so it is not counted: the count under-reports by design,
and is `0` under the opt-in.

#### Reconciliation — what is gone leaves the index

Every pass removes from the index each recorded file **under its scope** that the walk did not
return: deleted files, newly ignored ones, and files whose type is no longer indexable. The scope is
`path` matched by whole segments — `""` is the whole tree, `docs` covers `docs/a.md` and never
`docs2/x.md`, and a single file that no longer exists removes its own record. For each record, its
chunk ids are removed from the vector store, scoped to the tree, and then the whole record — row
and cached extraction — is forgotten. `removed` counts those.

- **An in-flight row is skipped** (pending, extracting, splitting, embedding); the next pass gets it.
- **A failed removal is retried.** The record stays, at `STALE`, with its chunk ids owed in
  `superseded_chunk_ids`; the next pass tries again. A failed cleanup never fails the pass: a
  record whose eviction itself raises is logged, left in place and not counted, and the pass still
  reconciles the rest and still drains what it queued.
- **What could not be looked at is left alone.** A record under a sub-directory whose listing
  failed is kept, and a top-level listing that fails for any reason but absence reconciles nothing,
  so a transient permission error never wipes an index. A record that only caches an extraction is
  the extraction cache's business and is not reconciled.
- **Removal is visible to every team on the tree.** `workspace_chunks` rows belong to the tree, not
  to a team, exactly as a re-index already is.

Between a deletion and the next pass over its scope, the file is still searchable: the gate marks a
deleted file `STALE` and does not touch the vector store.

### `WorkspaceRagList` — `workspace_rag_list()`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `expose` | `set[Channels]` | `{COMMAND, LLM_CONTEXT}` | **Deliberately not `TOOL_CALL`.** |
| `max_pending_shown` | `int` | `20` | How many `pending` rows the render may carry. Everything that is **not** pending is always shown, because each of those rows says something different; pending rows all say the same thing, so past this count they collapse into one `…and N more pending` line. |

A file moves `pending` → `extraction` or `splitting` → `embedding` → `embedded`, and can reach
`failed` or `stale` from anywhere. `failed` keeps whatever chunks the file already had, so a
previously indexed file stays searchable at its previous content — a failure is a degradation, not a
loss. `stale` means the tree changed underneath an indexed file.

### `WorkspaceRagSearch` — `workspace_rag_search(query, top_k=…, path_prefix="") -> RagSearchResult`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `expose` | `set[Channels]` | `{TOOL_CALL}` | |
| `top_k` | `int` | `5` | How many passages to return. Applied **after** filtering — the scope and prefix predicates go to the backend, so the budget is never spent on another workspace's chunks. |
| `alpha` | `float` | `0.7` | Weight of the vector leg; the keyword leg gets `1 - alpha`. `1.0` is pure vector, `0.0` pure keyword. Mirrors the value `weaviate-client` sends for `hybrid(alpha=…)`. |
| `score_threshold` | `float` | `0.0` | Minimum **raw** cosine for a vector hit, applied before normalisation so the number keeps its absolute meaning. |

Two legs, combined by the fusion rule the whole package shares: a scoped similarity search against
`workspace_chunks`, and a case-insensitive term match over the extraction bodies the actor already
holds.

**`workspace_chunks` is shared across teams, and the `scope` is what bounds it.** The collection's
rows belong to a *filesystem tree*, not to a team, so on a cluster two teams pointed at one tree read
the same rows — which is the point, since it is the same file in the same tree. `planning` and
`knowledge_graph` keep their per-team predicate; this one does not have it, and instead the store
**requires** a `scope` on every search and every removal against it. This actor always passes its
resolved `workspace_path`, so the requirement is invisible here; it exists so that a caller written
later cannot omit the collection's only remaining boundary.

One consequence to weigh deliberately rather than meet as a surprise: two teams indexing one tree
produce identical chunk ids for identical content, so team A re-indexing a file removes the rows team
B also reads. That is correct — it is the same file in the same tree — but it means a re-index is
visible across teams.

The answer is a `RagSearchResult` — a `hits` list, best first, or an empty one and a `note` saying
why there is nothing. Each `RagSearchHit` carries its `path`, its `ordinal` out of the file's
`chunk_count`, the 1-indexed inclusive `start_line` / `end_line` it spans, its `heading_path`, its
raw cosine `score` (`None` on a keyword-only hit), a `match` of `semantic` / `hybrid` / `keyword`,
and the chunk's `text`. The line range is what makes a hit expandable:
`workspace_read(path, offset=start_line, limit=end_line - start_line + 1)` reads exactly the passage,
and widening from there reads its neighbourhood. `start_line` / `end_line` are `None` on a file
indexed before ranges were recorded; `workspace_rag_index(path, force=True)` fills them.

**`text` is what was matched, not the slice the range names.** `compose_chunk_text` prepends the
heading path and re-synthesises a cut table's header row, so a read of `[start_line, end_line]` will
not contain those lines. Both are true and they are not reconciled.

**A hit's text comes from the vector store, not from the cache**, which is what keeps a file whose
extraction body was evicted both searchable and readable. That file loses **nothing**: both legs ask
the store, the keyword leg through `keyword_search` over the text the store holds for every chunk,
so an exact term in an evicted document is still a keyword hit. The consequence is worth stating
plainly — `max_documents` bounds the cached document bodies, **not** the size of the searchable
corpus. The keyword leg matches a lowercased substring of any query term on the in-process backends
(`local`, in-memory) and whole word tokens on a cluster backend, so `forecast` finds `forecasting`
on the former only; and because the stored text begins with the chunk's heading path, a term that
appears only in a heading is a keyword hit too.

**`path_prefix` must not contain `*` or `?`, and a prefix carrying either is refused with a
sentence.** Both are legal in a POSIX filename; both are wildcards in Weaviate's `Like` operator,
which is what a prefix filter compiles to there, while the in-memory backend uses `startswith` and
treats them literally. The v4 filter API offers no escape, so the same query would otherwise mean
two different things depending on where the collection happens to live. A prefix is a filter rather
than a filename, so a shorter wildcard-free prefix still reaches the file.

**Every failure degrades and none raises.** An embedding call that fails or returns nothing, or a
`search` that fails: each yields one warning and the keyword leg alone. A `keyword_search` that
fails yields one warning and the vector leg alone. Both legs failing — no vector store, or a
collection that was never created — answers the unavailable sentence rather than claiming nothing
matched. With retrieval off entirely the callable answers the same sentence its two siblings do.

### `NewFileMessage` — the handler an upload addresses

Not a capability and not a callable: a message that whatever accepted an upload **tells**
`#Workspace-<workspace>`, carrying `paths`, a free-form `source` (`"upload"` today) and `force`.

```python
tell.receiveMsg_NewFileMessage(NewFileMessage(paths=["reports/q3.pdf"]))
```

Seven properties, each of them load-bearing:

- **Tell, never ask.** The handler returns `None` and the sender does not wait — a 500-page PDF must
  not hold an HTTP request open. Progress is observed through `workspace_rag_list`.
- **It never raises.** It is reachable from *outside* the framework, and an exception on this
  mailbox turn would kill the actor that owns the write gate for the whole team.
- **Every path is validated** through `Filesystem`, never joined onto the backend's root. An upload
  handler taking caller-supplied paths is the most escape-prone surface the card has.
- **A path that escapes, is missing, or is of an unsupported type is skipped with a log line**, not
  an error. Missing means "not yet": the message routinely races the upload's own write.
- **It is idempotent** at the live content digest, unless `force=True`.
- **It indexes, where a gate write only marks `stale`.** The asymmetry is the decision, not an
  omission: an upload is one deliberate human act, while an agent write is a stream of them, and
  auto-indexing each would spend embedding credits on content about to change again.
- **With no `workspace_rag_*` capability enabled it records the paths as `pending` and spawns
  nothing**, so enabling retrieval later picks them up and an upload never spends embedding credits
  in a team that never opted in.

## The callables

| Callable | Signature | Notes |
|---|---|---|
| `workspace_read` | `(path, offset=1, limit=2000, force_document_regeneration=False)` | 1-indexed line numbers; binary formats via MarkItDown |
| `workspace_list` | `(path="", depth=1)` | flat list or ASCII tree |
| `workspace_glob` | `(pattern, path="")` | brace expansion; mtime-ordered |
| `workspace_grep` | `(pattern, path="", include="")` | Python `re`; newest first; capped, with a truncation note |
| `workspace_view` | `(path) -> BinaryContent` | vision input |
| `workspace_write` | `(path, content)` | gated; preserves the file's existing CRLF/LF ending |
| `workspace_edit` | `(path, old_string, new_string, replace_all=False)` | gated; 7-strategy match cascade, exact-only on a changed file |
| `workspace_multi_edit` | `(edits: list[EditItem])` | gated; **all-or-nothing** across every file it names; a key an `EditItem` does not declare is refused with a retry |
| `workspace_patch` | `(patch_text)` | gated; GNU unified diff, add / update / delete; **all-or-nothing** |
| `workspace_delete` | `(path)` | gated |
| `workspace_mkdir` | `(path)` | routed but not gated; creates parents, idempotent |
| `workspace_rmdir` | `(path, recursive=False, force=False)` | gated; **all-or-nothing** over the subtree; `(path)` alone when `allow_recursive=False` |
| `workspace_exec` | `(cmd, cwd="")` | only when `workspace_exec` is on; takes the tree for the run |
| `workspace_exec_result` | `(run_id)` | only when `workspace_exec` is on; collects a run started earlier |
| `workspace_rag_index` | `(path="", force=False)` | returns immediately with five counts — queued, already current, unsupported, ignored, removed; skips what `.ragignore` lists; extraction, splitting and embedding happen in `#index-` workers |
| `workspace_rag_search` | `(query, top_k=…, path_prefix="")` | hybrid over the indexed chunks; answers a `RagSearchResult`; degrades to keyword-only, never raises |
| `workspace_rag_list` | `()` | `COMMAND` only — the full table. The per-turn delta is a `ContextState`, not a callable |

The read side runs on the calling agent's own thread against its own `Filesystem`, exactly as it
always has. The mutations run on the `#Workspace-<workspace>` actor, which checks and writes in one
mailbox turn — returning a verdict and letting the agent write would reopen the window the gate
exists to close.

**Editing is fuzzy on purpose.** `EditMatcher` runs a cascade from exact match through
line-trimmed and whitespace-normalised variants to a similarity match at threshold 0.85, because a
model reproducing a snippet rarely reproduces its indentation byte for byte. When `old_string`
matches nothing on an **unchanged** file the call returns `"[ERROR] old_string not found in
<path>"` rather than raising — the model reads the string and retries. On a **changed** file the
same miss is a refusal instead, because the agent has to be told the file moved under it.

**`workspace_multi_edit` and `workspace_patch` are both all-or-nothing.** Every path is gated and
every substitution or hunk computed in memory before anything is published, so a refusal or a
missing anchor anywhere leaves every file in the batch untouched on disk. Later edits on one path
still see the result of earlier ones. One consequence is visible in the return value: where a
partial patch used to return the summary lines it had managed plus the failing file's `[ERROR]`, it
now returns only the failure — nothing was applied, so there is nothing to report.

---

## Slash commands

The human runs the workspace from the chat. Each command is a `COMMAND`-channel callable named after
itself, dispatched by the agent's `CommandRegistry`; its result is shown to the human and appended
to the agent's context as a **user action**.

| Command | Signature | Side | Served when |
|---|---|---|---|
| `/workspace_mkdir` | `(path)` | write | `workspace_mkdir` on `COMMAND` |
| `/workspace_rmdir` | `(path)` | write | `workspace_rmdir` on `COMMAND` |
| `/workspace_delete` | `(filepath)` | write | `workspace_delete` on `COMMAND` |
| `/workspace_write` | `(filepath, content: RestOfLine)` | write | `workspace_write` on `COMMAND` |
| `/workspace_read` | `(filepath)` | read | `workspace_read` on `COMMAND` |
| `/workspace_list` | `(path="", depth=<WorkspaceList.max_depth>)` | read | `workspace_list` on `COMMAND` |
| `/workspace_glob` | `(pattern, path="")` | read | `workspace_glob` on `COMMAND` |
| `/workspace_grep` | `(pattern, path="", include="")` | read | `workspace_grep` on `COMMAND` |
| `/workspace_rag_search` | `(top_k=<WorkspaceRagSearch.top_k>, path_prefix="", *, query: RestOfLine)` | read | `workspace_rag_search` on `COMMAND` |
| `/workspace_exec` | `(cmd: RestOfLine)` | write | `workspace_exec` enabled and on `COMMAND` |
| `/workspace_exec_result` | `(run_id)` | write | as `/workspace_exec` — the pair is served together or not at all |

`COMMAND` is on by default for every one of them, and `read_only` covers commands exactly as it
covers tools: a read-only card serves the read side — `/workspace_read`, `/workspace_list`,
`/workspace_glob`, `/workspace_grep` and `/workspace_rag_search` — and none of the write side. A
field set to `False` serves neither its tool nor its command; exec stays opt-in, and so does
retrieval (`workspace_rag_search` is `False` on a default card).

**Glob, grep and search answer what their tools answer.** `/workspace_glob` and `/workspace_grep`
return the tool's exact text through one shared render, with the same `max_results` and line caps;
where the tool raises (an escaping path, pattern or `include`, an invalid regex) the command returns
the same sentence as text. `/workspace_rag_search` runs the tool's own search with the param's
`alpha` and `score_threshold` — and its `top_k` and no path prefix unless the `top_k=` /
`path_prefix=` options say otherwise (`/workspace_rag_search top_k=3 path_prefix=reports/ gate
refusal`) — and renders the hits as text for the human — one header per hit
(`1. docs/a.md:3-9 (hybrid, score 0.83)`) over its text cut to 300 characters. The **tool** still
answers the model a `RagSearchResult`; that text rendering is the command's alone. A search spends
one query embedding, which is the point of typing it.

**Quote a regex in single quotes.** The leading arguments are split like a shell line (POSIX
`shlex`), so outside quotes and inside double quotes a backslash is an escape and is dropped:
`/workspace_grep \d+` searches for `d+`. Single quotes keep it literal —
`/workspace_grep 'def \w+_factory' src`.

**`RestOfLine` takes the line verbatim.** `/workspace_write notes.md it's a "quoted" word` writes
exactly `it's a "quoted" word`; multi-line chat content after the path is written with its
newlines, and any extension is accepted. `/workspace_exec` runs the raw rest of the line as
`bash -c <line>`, so pipes, `&&` and redirects work — on the same sandbox, budget and allow-list as
the tool (`bash` must stay on it). A quote that does not close in the leading arguments is the
command's failure, returned as text, never a crash.

**Options, then text.** A `RestOfLine` command reads `/cmd [positional …] [name=value …] <text…>`.
A parameter before the text **without** a default is positional (and may still be named, as
`filepath=notes.md`); one **with** a default is an *option* — keyword-only, written `name=value`,
never bound positionally. Options are split like the leading arguments (`owner="Alice Smith"` is
one value). The text starts at the first token that is not a known option, once every positional
is bound, and runs verbatim to the end of the line: `/workspace_rag_search mailing top_k=3`
searches for `mailing top_k=3`. A quote that does not close after the positionals is the start of
the text, not a failure. `RestOfLine` may have a default, which an empty text leaves in place;
without one, an empty text is a missing argument. `/workspace_write` and `/workspace_exec` have
no options, so their text is never lexed at all.

**What a command shows the agent becomes its view.** The commands run on the agent's own card, and
`BaseAgent._dispatch_command` writes the command line and its result into the agent's LLM context as
a user action — so the agent has seen what the command did, and the observations move as if it had
made the call itself: `/workspace_write` records a full read of the bytes written (they are the
verbatim rest of the line), `/workspace_read` a full read, or a partial one when it was capped,
`/workspace_delete` and `/workspace_rmdir` drop the views of what they removed. `/workspace_mkdir`,
`/workspace_list` and the search commands record nothing — none of them shows a whole file's bytes;
`/workspace_exec` records nothing either, because its output is whatever the command printed, never
a verified copy of the files the run changed. `/workspace_read` never invokes the document reader: a
human command must not spend LLM credits.

> **Assumption — every command arrives through `_dispatch_command`.** A caller that reaches these
> commands any other way — `CommandRegistry.callable(name)` from code, or a channel adapter that does
> not write the result into the agent's context — leaves the agent holding an observation of bytes it
> never saw, and the gate then **admits** its next blind overwrite of that content. Such a caller
> needs a variant that records nothing. The contract is restated on the gate's human mode
> (`write/gate.py`) and on the `/workspace_read` factory.

The human holds no view, so no command is checked against one. What is **not** skipped is the
tree's guard: every write-side command goes through `_gated`, so it is refused while an exec run
holds the tree, takes the path lock of the
file it writes or deletes (none for mkdir and rmdir), commits as `human` — `Identity.human()`, name
and id alike, which is also who a `/workspace_exec` run's discovered changes are attributed to —
and marks the touched files stale. `/workspace_rmdir` needs no `force`: the human typing it is the
explicit request, so it removes the whole tree unless `allow_recursive=False`.

**Two `WorkspaceTool`s on one agent collide.** The registry keys commands by name and refuses a
duplicate at wiring time; `/expand_media_refs` already collided before these commands existed. Give
an agent one workspace card.

---

## Configuration

### Where the files live

**A workspace is a relative path of exactly three segments**, joined to the workspaces root:

```
<AKGENTIC_WORKSPACES_ROOT>/<scope>/<kind>/<leaf>
```

- `<scope>` answers *who may reach this*: the owning principal's user id, or the reserved `_shared`.
- `<kind>` answers *how the leaf was derived*: exactly one of `_team`, `_id` and `_meta`, chosen by
  which layout field the card set.
- `<leaf>` answers *which one*: the team id, the `workspace_id`, or the joined metadata key. It is
  always a discriminator unique to one workspace of that kind, never a category.

Two fields choose the kind and one flag chooses the scope, so there are six cells. For principal
`alice`:

| Card | `workspace_sharable=False` (default) | `workspace_sharable=True` |
|---|---|---|
| `WorkspaceTool()` | `alice/_team/<team_id>` | `_shared/_team/<team_id>` |
| `WorkspaceTool(workspace_id="notes")` | `alice/_id/notes` | `_shared/_id/notes` |
| `WorkspaceTool(workspace_metadata_keys=["customer_id"])` | `alice/_meta/customer_id-ACME` | `_shared/_meta/customer_id-ACME` |

Per-principal is the default for **every** kind, metadata included. A shared cell exists only where
the platform permits its kind (see *Sharing a tree across principals*, below), and the resolver never
consults the principal for one.

```
$AKGENTIC_WORKSPACES_ROOT/                      # default ./workspaces
├── alice/                                      # a principal's scope
│   ├── _team/
│   │   ├── <team_id>/                          # the root every path is anchored to
│   │   ├── <team_id>.git/                      # the journal — a SIBLING, never inside the root
│   │   └── <team_id>.index/                 # <meta> — a sibling too
│   ├── _id/
│   │   ├── notes/                              # a named workspace: a second tree of alice's OWN
│   │   ├── notes.git/
│   │   └── notes.index/
│   └── _meta/
│       ├── customer_id-ACME__case_id-42/       # metadata-keyed, and still alice's own
│       ├── customer_id-ACME__case_id-42.git/
│       └── customer_id-ACME__case_id-42.index/
└── _shared/                                    # reserved: trees no principal owns
    └── _meta/
        ├── customer_id-ACME/                   # workspace_sharable=True, permitted for `meta`
        ├── customer_id-ACME.git/
        └── customer_id-ACME.index/
```

**Depth is fixed at three, and what that buys is that no workspace path is a proper prefix of
another.** The invariant is load-bearing because violating it is **containment**, not a name
collision: `Filesystem.resolve_path` rejects only paths resolving *outside* the root, so a
workspace anchored at a parent would read and write everything under a child's tree as ordinary
in-tree activity, with the per-path write gate none the wiser. **Fixed depth is what buys the
property.** No path of exactly three segments can be a proper prefix of another, because a proper
prefix has strictly fewer segments. The previous layout's depth was never load-bearing, only fixed.
The kind segment adds one thing more: it separates a user id from a workspace name, so
`notes/_id/x` (a principal called `notes`) and `alice/_id/notes` (a workspace called `notes`) cannot
meet.

**The reserved names are refused on both sides, or two cells collapse into one tree.**
`user_segment` refuses a principal named `_shared` or any of the three kind names: a principal called
`_shared` would *be* the shared cell. `leaf_segment` refuses the three kind names, and any leaf ending
in `.git` or `.index`, which would root one tree at another workspace's journal or metadata
directory. Both match **exactly**, never as a `_` prefix (an Azure AD `sub` is base64url, whose
alphabet includes `_`), and **case-insensitively**, because macOS and Windows filesystems are —
case-folded, so `_ſhared` (with a long s) is refused as well as `_SHARED`.
`_shared` is a legal **leaf**: at the third position it collides with nothing.
The suffix rule has an author-facing consequence: a `workspace_id` such as `search.index` is
refused, because it is the index and metadata directory of workspace `search`, and the refusal says
so — *workspace leaf may not end in '.index': 'search.index' would collide with the index and
metadata directory that the workspace named 'search' keeps beside its tree.*

**Two sibling directories sit beside every tree, never inside it**, in the same `<scope>/<kind>/`
directory: `<leaf>.git`, the journal, and `<leaf>.index`, the tree's metadata directory
(`<meta>`), which holds the exec lock, the `rag/` document records, the local vector backend's
`index/` and the `locks/`. Being beside the tree is what keeps both out of every read capability and
out of every sandbox mount: **neither is ever mounted**.
**Whatever removes a tree must remove both siblings too.** `<leaf>.index/rag/*.yaml` holds the
**extracted text** of every document the tree indexed, and `akgentic-infra`'s team deletion does not
yet remove the siblings.

Layouts written by `akgentic-tool` 1.8.0 (two segments) or earlier (flat) are not read by this
resolver: **no migration is provided**, and such trees are removed by hand.

**Where there is no principal there is no isolation, by construction.** A team created through the
SDK carries `user_id="cli"` and an HTTP deployment with no authentication configured carries
`anonymous`, so every such team on one host shares that one scope. Team trees stay distinct anyway —
`cli/_team/<team_id>`, and a team id is unique — but a **named** workspace does not: `cli/_id/notes`
is one tree for every SDK-created team on that host. On a developer machine that is the desired
behaviour; on a shared host reached without authentication it is one namespace for everybody,
narrowed to one scope. Supplying a principal is the deployment's job.

**What the tool tells a client is the whole path.** Each bind emits
`WorkspaceAttached(agent_id, workspace_path)` on the team's stream, and `workspace_path` is the full
three-segment path, scope included: `alice/_meta/customer_id-ACME__case_id-42`. What a client does
with it is the client's business.

`Filesystem.resolve_path` resolves each path against that root and rejects anything landing
outside it with `PermissionError`, which the tools surface as `RetriableError`. The check is
component-level (`Path.is_relative_to`), so a sibling workspace whose name shares a prefix —
`team-1` vs `team-11` — cannot be reached. Symlinks are resolved before the check, so a symlink
pointing out of the tree does not escape either. The journal directory is outside the root by that
same rule, which is precisely why it is there.

#### What a write must pass

Every write — `workspace_write`, edits, patches, seeded resources and the server's upload route —
goes through `Filesystem._stage`, which shows the path and the bytes to a chain of **validators**
before anything is staged. A refusal is a `WriteRefusedError`, a `PermissionError` whose message
tells the writer what is accepted.

The chain always starts with `NameAndContentValidator`:

| Check | Rule | Example refused |
|---|---|---|
| Extension | Must be on the allowlist. Default: `.txt .md .rst .log .py .js .ts .sh .sql .css .html .xml .json .jsonl .yaml .yml .toml .cfg .ini .csv .tsv`, the document formats `.pdf .docx .xlsx .xls .pptx .msg .epub` and the images `.jpg .jpeg .png .gif .bmp .webp` | `tool.exe`, `archive.zip` |
| No extension | Refused, except the two files the workspace writes itself, `.gitignore` and `.ragignore` | `Makefile`, `LICENSE`, `payload`, `.exe` |
| Binary content | A document or image must start with its format's signature | an executable renamed `tool.pdf` |
| Text content | A text format must be UTF-8 | an executable renamed `tool.txt`, a Windows-1252 `.csv` |

`AKGENTIC_WORKSPACE_EXTENSIONS` (comma-separated, e.g. `.md,.csv,.parquet`) **replaces** the
allowlist. This is the deployment's decision about what may be stored: set it to narrow the default
(the default accepts scripts such as `.sh` and `.py`, which `workspace_exec` teams need) or to add a
format. An extension only this variable adds is checked by name alone.

**This is a naming and format check, not a malware scan.** A harmful script is valid UTF-8 text, a
zip renamed `.docx` passes (the office formats are zip files), and `workspace_exec` writes through
the mount rather than `Filesystem`. A deployment that must scan content appends its own validator:

```python
from akgentic.tool.workspace import WRITE_VALIDATOR_CLASSES, WriteRefusedError

class Antivirus:
    def check(self, path: str, data: bytes) -> None:
        if scanner.is_infected(data):
            raise WriteRefusedError(f"'{path}' was refused by the malware scan")

WRITE_VALIDATOR_CLASSES["antivirus"] = Antivirus   # in every process that opens a workspace
```

and names it in `AKGENTIC_WORKSPACE_VALIDATORS=antivirus` (comma-separated, run in order after the
default, which cannot be removed). A name with no registered class fails when the workspace is
opened — the bind on a worker, the request on the server — never by skipping the check. A validator
is built each time a workspace is opened, so its constructor must be cheap and connect lazily; it
runs synchronously on every write, edits included.

Writes are **atomic**: bytes are staged in a `.spec.md.<32 hex>.tmp` file in the target's own
directory and published with `os.replace`, so a concurrent reader resolves the path to either the
complete previous file or the complete new one, never to a prefix. Same-directory staging is
load-bearing — `os.replace` is atomic only within one filesystem. Permission bits are preserved;
ownership, extended attributes and hardlinks are not, because publishing by rename replaces the
inode. That matters where the workspace is bind-mounted into a container running as another uid.
Orphaned staging files left by a hard kill are swept once per card bind, in `observer()` — before
anything writes into the tree, and whether or not that card creates an actor. It was the actor's
`on_start` until the actor became dispatch-only, which would have left the commonest card shape
sweeping nothing; a staging file younger than the grace window is left alone, because it belongs to
a write that is still in flight.

### Sharing a tree across principals

**The card requests, the platform permits.** `workspace_sharable=True` on a card is a *request* to
put its tree under `_shared`. `AKGENTIC_WORKSPACE_SHARED_KINDS` is the platform's *permission*: it
names the kinds that may live there. Neither is enough alone. A card cannot make a tree shared on its
own authority, and a platform that permits a kind shares nothing until a card asks.

The variable takes comma-separated **bare** kind names: `team`, `id`, `meta`. Each token is stripped
of surrounding whitespace and compared case-insensitively, and empty tokens are skipped. **Unset or
empty means none**, so a deployment that has never heard of sharing cannot be given it by a card.

| Value | Permits |
|---|---|
| unset, `""`, `"  "`, `","` | nothing |
| `meta` | `_meta` |
| `id,meta`, `" id , META "` | `_id`, `_meta` |
| `team,id,meta` | all three |
| `metadata`, `_meta`, `all`, `*`, `id meta`, `meta,metadata` | **`ValueError`**: the whole value is refused |

One unknown token refuses the **whole** value, so `meta,metadata` permits nothing rather than
`meta`: a typo that silently permitted half a value would look like a working configuration. The
separator is `,` and nothing else, so `id meta` is one unknown token. The value is parsed on
**every** bind, so a malformed one fails **every** bind, per-principal ones included:

```
AKGENTIC_WORKSPACE_SHARED_KINDS names 'metadata', which is not a workspace kind; accepted, comma-separated: 'id', 'meta', 'team'
```

**It is read by the process that binds agents**: the worker in a department or enterprise
deployment, the single process in community. It is read at every bind and **never cached**. The API
server never reads it: the server calls the resolver on catalog writes, and a card must not be judged
there against an allow-list that does not decide. That is also why the resolver itself reads no
environment.

**A request the process does not permit fails the bind, and is never downgraded.**
`WorkspaceTool.observer()` checks the resolved path immediately after resolving it and before
`get_workspace`, which creates the tree eagerly. So a refused bind creates no directory, no
`#Workspace` actor and no `WorkspaceAttached` event, and the team fails to start in front of the admin
who configured it:

```
WorkspaceTool requests a shared 'id' workspace (_shared/_id/notes), but AKGENTIC_WORKSPACE_SHARED_KINDS permits only 'meta' on this process. Add 'id' to it on the process that binds agents, or declare workspace_sharable=False.
```

With nothing permitted, the middle of that message reads
`permits none (it is unset or empty) on this process`. There is no fallback to the per-principal
tree, because a card that asked for a shared tree and quietly got a private one would have had its
meaning changed without being told.

**The metadata default inverted.** A metadata tree used to be shared across principals implicitly,
as a side effect of choosing `workspace_metadata_keys`. It is now per-principal (`alice/_meta/…`),
like every other kind. A deployment that wants a metadata tree shared sets
`AKGENTIC_WORKSPACE_SHARED_KINDS=meta` **and** marks those cards `workspace_sharable=True`. Both are
needed, deliberately.

Two limits to know before permitting anything:

- **Forwarding.** The department and enterprise tiers do not forward
  `AKGENTIC_WORKSPACE_SHARED_KINDS` to their workers today. Leaving it unforwarded is **safe**,
  because unset means none. A deployment that adopts sharing must forward it to the processes that
  bind agents.
- **Entitlement.** Nothing yet decides whether a principal may claim a given metadata value. Any team
  carrying `{customer_id: ACME}` whose card declares a shared metadata tree reaches that tree. Until
  an entitlement policy exists (ADR-052 Decision 5, owned by `akgentic-infra-auth`), leaving the
  variable unset is the safe posture.

### Seeding files

```python
from akgentic.tool.workspace import Resource, ResourceType, WorkspaceTool

WorkspaceTool(
    resources=[
        Resource(file_name="brief.md", content="# Engagement brief\n..."),
        Resource(file_name="logo.png", file_type=ResourceType.IMAGE, content="<base64>"),
    ],
)
```

`ResourceType` is the **encoding discriminator, never a MIME type and never inferred from the
extension**: `TEXT` writes `content.encode("utf-8")`, `IMAGE` writes `base64.b64decode(content)`.
Both fields are primitives, so a seeded resource round-trips through a catalog entry unchanged.

### Recipes

```python
WorkspaceTool()                                   # alice/_team/<team_id>: this team's own tree
WorkspaceTool(read_only=True)                     # analyst: reads only
WorkspaceTool(workspace_id="scratch")             # alice/_id/scratch: a second tree of YOUR OWN,
                                                  # not a tree shared with other principals
WorkspaceTool(read_only=True, workspace_glob=False)  # drop one capability

# Keyed by the team's own metadata, and still per-principal: every one of alice's
# teams carrying the same values reaches alice/_meta/customer_id-ACME__case_id-42.
# Declaration order, so `ls alice/_meta/` groups a customer's trees. Mutually
# exclusive with workspace_id.
WorkspaceTool(workspace_metadata_keys=["customer_id", "case_id"])

# Shared across principals, because the card REQUESTS it and the platform PERMITS
# it: _shared/_meta/customer_id-ACME__case_id-42, reached by every principal whose
# team carries those values. Needs AKGENTIC_WORKSPACE_SHARED_KINDS=meta on the
# process that binds agents; without it the bind fails rather than handing the card
# a private tree.
WorkspaceTool(workspace_metadata_keys=["customer_id", "case_id"], workspace_sharable=True)

# A coding agent: file tools and a shell over ONE tree, ONE gate, ONE history.
# Exec used to be a second card sharing a workspace_id; it is a capability now,
# which is what puts the shell and the writes in the same serialization domain.
WorkspaceTool(workspace_id="proj-42", workspace_exec=True)

# Two agents, two trees, one team — two actors, each owning its own directory
WorkspaceTool(workspace_id="proj-42"), WorkspaceTool(workspace_id="scratch")

# No history (the default, written out): the gate still refuses every stale write
WorkspaceTool(git_journal=False)

# Documents without the LLM fallback (no OpenAI credentials needed)
WorkspaceTool(workspace_read=WorkspaceRead(document_reader=DocumentReader(llm_client=None)))

# Ship full-resolution images to the model
WorkspaceTool(workspace_view=WorkspaceView(max_dimension=0))

# Retrieval over a document corpus at alice/_id/corpus — reachable by this
# principal's other teams, and by nobody else's. The card's own vector_store
# decides where the chunks live and whether a store actor is created at all;
# if that store cannot be built, every retrieval callable answers a sentence
# and nothing raises.
WorkspaceTool(
    workspace_id="corpus",
    read_only=True,
    workspace_rag_index=True,
    workspace_rag_list=True,
    workspace_rag_search=True,
)

# Search only — the model queries an index another card of the SAME principal
# fills. Enabling any one of the three still turns retrieval on for the tree, so
# this creates the collection and shrinks the extraction cache exactly as the
# indexer would. To index a corpus several principals must share, add
# workspace_sharable=True, which AKGENTIC_WORKSPACE_SHARED_KINDS must permit: id.
WorkspaceTool(workspace_id="corpus", workspace_rag_search=True)

# A durable shared index. Fails at wiring time if AKGENTIC_WEAVIATE_URL is unset,
# rather than silently giving a card that asked for a cluster a local index.
WorkspaceTool(
    workspace_rag_index=True,
    vector_store=VectorStoreParam(backend="weaviate", tenant="acme"),
)
```

### Degradation without extras

| Missing extra | Effect |
|---|---|
| `[docs]` (markitdown) | `workspace_read` on a binary extension raises `ImportError` with the install command. Text files are unaffected. |
| `[vision]` (Pillow) | `workspace_view` logs one warning and returns unresized bytes. Nothing fails. |
| `git` off `PATH` | The journal degrades off with one warning. The gate is unaffected. |
| No Docker on the host | The first `workspace_exec` run fails with *docker CLI not found on PATH*; binding is unaffected. Nothing falls back to an unisolated subprocess. |
| The store cannot be resolved | Every retrieval callable answers *"Retrieval indexing is not available for this workspace."* — one warning at bind time, nothing raised. The card creates its own store when the backend needs one, so this is an unreachable cluster or a collection that could not be created, not a missing card. |
| `[vector_search]` (numpy) | The in-memory vector backend cannot be built. Retrieval degrades as above; nothing else on the card changes. |

### What it costs

Retrieval adds three things worth knowing before you turn it on. **Indexing spends embedding credits
per file**, which is why all three capabilities are opt-in. **The in-memory vector backend keeps
every vector in the workspace actor's own store child**, which is not persisted: its vectors are
lost with the actor, while the index rows describing them are on disk and are not. Re-index the tree
after a process restart on that backend — `workspace_rag_index(force=True)` — until the local vector
backend lands. Enabling retrieval on that backend shrinks the extraction cache from 32
documents / 2 MB to 8 / 200 KB. A cluster backend keeps the vectors in the cluster and keeps the
large caps. And **`workspace_rag_search` makes one embedding round trip and one store call per
query**, both on the calling agent's own thread — bounded, fully degrading, and off the mailbox of
the actor that owns the write gate, which is where they used to be.

Measured on ten concurrent agents against a 27 MB tree (Apple M3 Max, Python 3.12):

- **The read path** pays one digest of the bytes it already loaded, plus one fire-and-forget
  message. Reads of 2 KB and 200 KB are unchanged inside the run-to-run spread. A **5 MB** read
  costs about **+6 ms** at p95, and the decomposition matters: ~5.1 ms of that is the digest and
  ~0.9 ms the message. It is `filesize / sha256 throughput`, not contention — it does not grow with
  the team.
- **The mutation path** pays one full file read plus, with the journal on, three short `git` forks.
  That is roughly **50–66 ms per mutation**, and those forks are serialized on one actor thread: at
  ten agents `workspace_write` measures **632 ms** at p50 against 7 ms with the journal off. That
  cost, against a record nothing in the system reads, is why the journal is off by default;
  `git_journal=True` is the lever if you want the history and can pay for it.

### Failure modes worth knowing

- Reading `card.workspace` before `observer()` raises `RuntimeError` — a wiring bug, deliberately
  not retriable. So does calling a mutation on a card that was never wired to an orchestrator:
  there is no ungated fallback path to take.
- `document_reader=False` turns a binary read into `ValueError`, raised **outside** the retry
  wrapper: it is a configuration error, not something the model can fix by trying another path.
- **Resized-image sidecars** (`.diagram.png.1568.png`) live beside their sources and show up in
  `workspace_list` and `workspace_glob` results — and they dirty the tree, which is what the seeded
  `.gitignore` is for. **Extraction sidecars (`.report.pdf.md`) are no longer written by anything**
  since ADR-045; a tree that predates it still holds its own, still ignored, and the retrieval index
  skips every dot-prefixed name so neither family is ever indexed.
- **Two `PermissionError`s that mean opposite things** are told apart on the write path. *"Path
  escapes workspace root"* means the path is illegal. *"The change was not published: the operating
  system refused this process permission to replace the file … it did not escape it"* means the path
  was fine and the file is not replaceable — what a root-owned file created inside a container
  produces, since publication is by rename. Told the first when the second is true, an agent rewrites
  a correct path for ever. The five **read** callables do not yet make this distinction.
- A staged file that vanishes before it can be published — the sub-millisecond window in which two
  teams share one tree — is refused with *"retry exactly the same change"*, deliberately **not** with
  a staleness reason: nothing about the file changed, and telling the agent it did would send it
  redoing work that was already correct.
- A `workspace_list` during another agent's write can show a live `.<name>.<hex>.tmp` staging file.
  Harmless — it is unique-named and about to disappear — but it is visible.

---

See the [package README](../../../../README.md) for the `ToolCard` / `ToolFactory` machinery, the
channel system, and the shared error-handling contract.
