# TeamTool

Team self-management: who is on the team, what roles could be hired, hiring and firing members,
and — from the team's own telemetry — who is busy right now and on what.

```python
from akgentic.tool.team import TeamTool
```

| | |
|---|---|
| Module | `akgentic.tool.team.team` |
| Actor | `TeamActivityActor` (`#TeamActivity`) — **created only when a summarizer is configured** |
| Channels used | `LLM_CONTEXT`, `TOOL_CALL`, `COMMAND` |
| Observer required | `TeamManagementToolObserver` (provided by `BaseAgent` in `akgentic-agent`) |
| Optional extras | none |

---

## The ToolCard

```python
class TeamTool(ToolCard):
    hire_team_members: HireTeamMember | bool = True
    fire_team_members: FireTeamMember | bool = True
    get_role_profiles: GetRoleProfiles | bool = True
    get_team_roster: GetTeamRoster | bool = True
    get_team_activity: GetTeamActivity | bool = False

    _activity_proxy: TeamActivityActor | None = PrivateAttr(default=None)
```

**This card needs more than the base observer.** `observer()` keeps the base `ToolObserver`
parameter type — `ToolFactory` attaches one observer to every card uniformly, so narrowing the
signature would break substitutability — and applies the narrower `TeamManagementToolObserver`
type internally. That protocol adds `createActor`, `on_hire` and `on_fire` on top of the actor
observer, which is what lets a tool call bring a new agent into the team. Conformance is a
documented precondition, not a runtime check: a non-conforming observer fails at first use.

**Hiring goes through the observer, never through Pykka.** `createActor` handles context
propagation (user id, team id, orchestrator, parent, children tracking) and notifies the
orchestrator. Calling `agent_class.start()` directly would produce an actor the team does not
know about.

---

## ToolCard fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `hire_team_members` | `HireTeamMember \| bool` | `True` | `hire_members(members)` on `TOOL_CALL`, `hire_member(role, name=None, description="")` on `COMMAND`. |
| `fire_team_members` | `FireTeamMember \| bool` | `True` | `fire_members(names)` on `TOOL_CALL`, `fire_member(name)` on `COMMAND`. |
| `get_team_roster` | `GetTeamRoster \| bool` | `True` | The current roster as structured context state on `LLM_CONTEXT`, delivered as per-turn deltas. |
| `get_role_profiles` | `GetRoleProfiles \| bool` | `True` | The role catalog as structured context state on `LLM_CONTEXT`, delivered as per-turn deltas. |
| `get_team_activity` | `GetTeamActivity \| bool` | `False` | `team_activity()` — who is mid-handler. Opt-in; free once enabled. |

---

## Capability parameters

### `HireTeamMember` / `FireTeamMember`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `expose` | `set[Channels]` | `{TOOL_CALL, COMMAND}` | The two channels carry **different callables**, not the same one twice. |

| Channel | Hire | Fire |
|---|---|---|
| `TOOL_CALL` | `hire_members(members: list[MemberHire]) -> str` — batch, each member optionally named and described | `fire_members(names: list[str]) -> str` — batch |
| `COMMAND` | `hire_member(role: str, name: str \| None = None, description: str = "") -> ActorAddress` | `fire_member(name: str) -> str` |

The batch variants are what the LLM sees; the singular variants exist for programmatic
orchestration and for the human `/`-command surface, where naming the new member matters.

**The member list is typed.** Each entry is a `MemberHire` — `role: str`, an optional
`name: str | None` and an optional `description: str` — and it refuses an undeclared key
(`extra="forbid"`), so a misspelt `nmae` is a validation retry rather than a silently auto-named
member. **Breaking change:** the tool
argument used to be `roles: list[str]`; it is now `members: list[MemberHire]`. A prompt that
spells out `hire_members(roles=...)` must be rewritten.

```python
hire_members([MemberHire(role="Connector", name="BrakingConnector"), MemberHire(role="Tester")])
# -> "Members hired: ['@BrakingConnector', '@Tester417']"

hire_members(
    [
        MemberHire(
            role="Connector",
            name="BrakingConnector",
            description="Braking system x Urban commute",
        ),
        MemberHire(role="Tester"),
    ]
)
# -> "Members hired: ['@BrakingConnector (Braking system x Urban commute)', '@Tester417']"
```

A described member is listed as `@Name (description)`; an undescribed one exactly as before, so a
call that describes nobody returns the same bytes it always did. The partial-success prefix of a
failed batch lists the same entries.

**Naming.** With no explicit name, a hire is named `@<Role><random 100–999>`, retried upward until
the orchestrator accepts it. An explicit name goes through four rules, in order: it is stripped,
and an empty result (a bare `@` included) is refused; a name starting with `#` — the prefix of tool
actors, which the roster and recipient checks exclude — is refused; a name containing whitespace is
refused, since an `@name` is matched whole; and `@` is prefixed when missing, since a recipient
without it is read as a role to hire. `-` stays allowed. The rules live in `_hire_single_member`,
the single hire guard, so `hire_members` and the `hire_member` command apply them identically.
Each refusal is a `MemberNameRefusedError` — a `RetriableError` — whose message names the rule.

**Describing.** A description says what the member is for — the job that tells two members of one
role apart — and every member reads it in its roster. The guard applies three rules, in order,
after the name rules and before anything is reserved: a description that is not a string is
refused (the command path is not pydantic-validated); it is stripped and every line break
(`str.splitlines()` boundaries, so `\r\n` is one) becomes one space, since the roster is
line-based, while no other whitespace is collapsed; and a result longer than **120** characters is
refused, the message naming the limit and the actual length. Empty is allowed and means
undescribed. Each refusal is a `MemberDescriptionRefusedError` — a `RetriableError` — and costs
nothing: no reservation, no `createActor`. The validated text is written to the hired member's
`BaseConfig.description`, always, empty included, so a card's own `config.description` (which
belongs to the single member declared at team start) never reaches a hired instance. It rides on
the member's `StartMessage` and **cannot be changed after the hire**: a member whose job changes
is fired and hired again.

**The orchestrator's reservation is the only uniqueness check.** The guard reserves the final name
with `orchestrator_proxy.reserve_member_name(name)` before `createActor`, and releases it in a
`finally` once `createActor` has returned or raised. The orchestrator handles one message at a
time, so of two concurrent hires of one name — in one call, in two parallel calls, or from two
agents — exactly one wins. A taken name is a refused reserve: for an explicit name a
`MemberNameRefusedError` naming it, for a generated name the next suffix. A refused reserve is
never released, since release does not check ownership. The orchestrator's own name
(`@Orchestrator`) is always taken. A name freed by a fire may be refused once more on an immediate
rehire — the member's `StopMessage` reaches the orchestrator asynchronously — and a retry succeeds.

The role must exist in the orchestrator's agent catalog
**and** its card must carry `can_be_hired`; those are two different failures with two different
sentences and two different exception types, and both advertise the same list — the hireable roles.
A role that exists but is not hireable is therefore absent from the error, and present in the role
catalog the agent already carries, marked `[not hireable]`.

**Partial success is reported, not hidden.** Hiring a `Dev`, a `Nonexistent`, a `Boss` and a `Dev`
named `@Taken` hires the first `Dev`, then raises a `RetriableError` whose message begins
`Partial success - Members hired: [...]` and goes on to name the missing card
(`cannot find agent card(s) for role 'Nonexistent'`) and the refusal (`role 'Boss' cannot be
hired`) in their own terms, each followed by `Hireable roles: [...]`, and the refused name in a
third sentence keyed by member (`member name(s) refused: '@Taken' (role 'Dev'): member name
'@Taken' is already taken.`), with no role list — the role was fine. A refused description gets a
fourth sentence of its own, keyed by role plus the name when one was given and with no role list
either (`member description(s) refused: role 'Dev' (name '@Braking'): member description is 134
characters; the limit is 120.`).
`fire_members` behaves the same way. The model therefore learns both what happened and what to fix.

The aggregate keeps the typed `RoleNotHireableError` only when *every* failure was a role refusal;
a batch mixing a role refusal with a miss, a name refusal or a description refusal raises the plain
`RetriableError`, since flattening it would tell the caller a genuine miss was a policy decision.

Both tool docstrings carry an explicit note that these should only be used when the user asks —
hiring is the one capability in the package with an unbounded blast radius.

#### Hire and fire are not symmetric

They look like a pair, and they are not. Hire reserves a name and creates through the observer;
fire stops the member directly and lets the member tell the orchestrator.

```python
# hire — the orchestrator proxy answers "which class?" and holds the name across createActor
if not orchestrator_proxy.reserve_member_name(child_name):
    raise MemberNameRefusedError(...)  # a generated name tries the next suffix instead
try:
    child_address = observer.createActor(actor_class, config=agent_card_config)
finally:
    orchestrator_proxy.release_member_name(child_name)
observer.on_hire(child_address)

# fire — the orchestrator proxy only resolves the name
address = orchestrator_proxy.get_team_member(name)
observer.proxy_ask(address, Akgent).stop()
observer.on_fire(address)
```

**The orchestrator is a directory on the fire path, not the executor.** It is asked for
`get_team_member(name)` — and for `get_team()` when that lookup fails, to list the current members
in the error — and nothing else. Nobody asks it to remove the member. The stop is delivered to the
**member itself** through `proxy_ask(address, Akgent)`, and the orchestrator finds out afterwards
because `Akgent.on_stop()` sends it a `StopMessage`. That is also why a member stopped by any
other route leaves the roster correctly: the notification is the actor's, not the tool's.

**`proxy_ask` is the public route to another actor, and it blocks.** Reaching through
`ActorAddressImpl._actor_ref._actor` to call Pykka's `stop()` on the raw actor would bypass the
mailbox and the teardown chain; `proxy_ask(address, Akgent).stop()` delivers `stop` as a message
and waits for it. Firing is therefore synchronous from the caller's point of view.

**Firing one member fires its subtree.** `Akgent.stop()` publishes the agent's state, calls
`stop_children(blocking=True)`, and only then stops itself — so a fired coordinator takes every
agent it hired with it, depth-first, and the call returns once the whole subtree is down. State is
published *before* the child teardown on purpose: a child that hangs or raises means `on_stop()`
is never reached, and the state would otherwise die with the actor.

**The roster catches up asynchronously.** `on_stop` reaches the orchestrator through a *tell*, so
the fire call returns before the orchestrator has necessarily processed the `StopMessage` and
dropped the member. Between those two moments `get_team_member(name)` can still hand back the
address of an actor that is already down.

Two consequences for `fire_members(names)`: members are stopped **one at a time**, each waiting
for its own subtree, so firing a deep team is not instantaneous; and firing a coordinator and one
of the agents it hired in the same call is a genuine race — the descendant is already stopped by
the ancestor's teardown, but the lookup that guards the second stop may not know it yet. Nothing
on the fire path re-checks liveness before building the proxy, and the per-name handling in
`fire_members` catches only `RetriableError`. Fire ancestors last, or fire them alone.

### `GetTeamRoster` — `team_members()`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `expose` | `set[Channels]` | `{LLM_CONTEXT, COMMAND}` | Context state, not a tool call. |

On `LLM_CONTEXT` the capability yields a `TeamRosterState` (`team/state.py`) whose
`render_full()` renders `name (role: X)` per member, followed by `: description` for a described
member, and marks the calling agent with `- [you]` last:

```
@BrakingConnector (role: Connector): Braking system x Urban commute
@Lead (role: Coordinator): Urban commute x All - [you]
@Tester417 (role: Tester)
```

Its deltas report who joined and who left, through the same member line (`... joined the team.`,
`... left the team.`), keyed on `(name, role)` — the description is not part of the key, since it
never changes after a hire. An undescribed member gets no `:` and no trailing text, so a team that
describes nobody renders byte-identically to the historical prompt and keeps its prompt cache.

The descriptions come from `orchestrator_proxy.get_member_descriptions()` (`agent_id` →
description of each described current member), joined on `agent_id` with `get_team()`; the
`ActorAddress` carries none. `get_team()` is read **first**: a member is announced in a delta only
once, when it joins, so it must never appear in the team list before its description is readable.
**Tool actors are excluded** — any member whose name starts with `#`. The
provider returns `None` once the calling agent has stopped (state unavailable, never raises); an
empty team is a real state rendering `""`. The `/team_members` **command** still returns the same
rendered string, `""` when the agent has stopped, and `"Cannot get team roster..."` on a logged
failure.

A card persisted with an explicit `expose: ["system_prompt", ...]` from before the move is
revalidated onto `LLM_CONTEXT` by the attached `normalize_system_prompt_to_llm_context` validator.

### `GetRoleProfiles` — `team_roles()`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `expose` | `set[Channels]` | `{LLM_CONTEXT, COMMAND}` | |

On `LLM_CONTEXT` the capability yields a `RoleCatalogState` whose `render_full()` renders a
markdown list, one bullet `- role: description (Skills: a, b) [hireable]` — or `[not hireable]` —
per `AgentCard` in the orchestrator's catalog, and whose deltas report roles added, removed, or
re-described, keyed on the role name. Same soft-failure behaviour as the roster, and the same persisted-payload normalizer.

**The marker is stated in both directions, on every line.** A line with no marker would be
indistinguishable from a renderer that forgot one, so `render_full()` and both describing delta
verbs go through a single line renderer — a flag surfaced only in the full render would be present
on an agent's first turn and gone from every turn after it.

**A catalog in which nothing is hireable renders in full**, closing with `No role in this list can
be hired.` — that is a legitimate configuration, not a reason to truncate the section. The sentence
is omitted as soon as one role is hireable, where the per-line markers carry it instead.

`can_be_hired` comes straight off `AgentCard` and defaults to `False`, so what the catalog reports
is only as informative as what populated those cards: against a catalog that leaves the default
alone, every entry renders `[not hireable]` and the sentence appears.

### `GetTeamActivity` — `team_activity()`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `expose` | `set[Channels]` | `{TOOL_CALL, COMMAND}` | |
| `summarizer` | `ActivitySummarizer \| None` | `None` | Configuring one enables on-demand summaries **and** brings the `#TeamActivity` actor into existence. `None` ⇒ truncation only, no actor, no model call, ever. |
| `stale_after_seconds` | `float` | `300.0` | Handlers open longer than this are treated as replayed history and dropped. |
| `max_task_chars` | `int` | `200` | Character budget for reported task text — the truncation length, and the summary length when summarizing. |

#### `ActivitySummarizer`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `model` | `str` | `"openai:gpt-5.2-mini"` | A **pydantic-ai model spec string**, not a framework `ModelConfig` — `akgentic-tool` must not depend on `akgentic-llm`. |
| `poll_attempts` | `int` | `5` | Attempts spent waiting for an in-flight summary. |
| `poll_delay_seconds` | `float` | `0.4` | Sleep between attempts. |

Because the model spec bypasses `ReactAgent`, **those tokens are counted by neither its cost
accounting nor its usage limits**. Budget for them separately.

---

## What `team_activity` costs

Two independent gates, and conflating them is the mistake the design exists to prevent:

| Configuration | `team_activity` | `#TeamActivity` actor | model call | `summarize_over` in the schema |
|---|---|---|---|---|
| `get_team_activity=False` *(default)* | not exposed | not created | never | n/a |
| `get_team_activity=True`, `summarizer=None` | exposed, truncates | **not created** | never | **absent** |
| `summarizer=ActivitySummarizer(...)` | exposed, summarizes | created | on demand | present |

The report is off by default so the tool surface stays minimal. The truncate-only form is derived
from telemetry the orchestrator already keeps, so enabling it costs nothing beyond the extra tool
in the schema. A card persisted with an explicit `True` keeps it on.

**The signature follows the configuration.** Without a summarizer the callable is
`team_activity() -> TeamActivityReport` and `summarize_over` is *absent from the tool schema*, not
merely defaulted off — the model cannot request a summary nothing could produce. With one
configured it becomes `team_activity(summarize_over: int | None = None)`, and passing `None` still
performs zero model calls. Passing an integer is the opt-in: only tasks longer than that many
characters are summarized, and each summary is cached by `message_id`, so asking again is free.
The threshold *is* the consent; there is no eager warming.

A summary that has not arrived within `poll_attempts × poll_delay_seconds` comes back truncated
and is counted in `pending_summaries`.

### How "busy" is derived

An agent with a `ReceivedMessage` and no matching `ProcessedMessage` is mid-handler; the task text
comes from the corresponding `SentMessage`. Three consequences:

- **Busy means exactly one open message.** Actors are sequential, so the open count is
  structurally 0 or 1. A higher count is reported with `suspect=True` rather than as plain
  "working", and never silently dropped.
- **Stale entries are dropped.** A resumed team replays telemetry that can be permanently
  unbalanced — received before the stop, processed never. Anything open longer than
  `stale_after_seconds` is excluded rather than reported as a phantom worker.
- **The caller, tool actors and the user proxy never appear.** The caller is excluded by
  `agent_id`, so renaming cannot slip it through; a human proxy waiting on input is not working.

### The report is lean on purpose

It is read back by the calling model on every invocation, so every field is prompt cost. A member
row carries `name`, `role`, `task`, `summarized`, `started_at` and `suspect` — nothing else. The
derivation keys stay internal: grouping is by `agent_id`, the summary cache is keyed by
`message_id`, and neither reaches the wire. Busy duration is simply
`generated_at − started_at`.

---

## Configuration

### Recipes

```python
from akgentic.tool.team import ActivitySummarizer, GetTeamActivity, GetTeamRoster, TeamTool

TeamTool()                                     # hire/fire/roster/profiles; no team_activity

TeamTool(get_team_activity=True)               # + the free, truncate-only team_activity

TeamTool(                                      # summaries on demand; #TeamActivity is created
    get_team_activity=GetTeamActivity(
        summarizer=ActivitySummarizer(model="openai:gpt-5.2-mini"),
        max_task_chars=400,
    ),
)

TeamTool(                                      # awareness without authority
    hire_team_members=False,
    fire_team_members=False,
)

TeamTool(                                      # hiring only via the human /-command surface
    hire_team_members=HireTeamMember(expose={COMMAND}),
    fire_team_members=FireTeamMember(expose={COMMAND}),
)

TeamTool(get_team_roster=False)                # drop the roster from the context
```

### Failure modes worth knowing

- `observer()` raises `ValueError` when the observer has no orchestrator.
- Building the summarizing `team_activity` without a bound `#TeamActivity` proxy raises
  `ValueError` — it means `observer()` never ran.
- Every capability captures a **weak** reference to its owning agent. Once that agent stops, hire
  and fire raise `RetriableError("Team is shutting down; …")`, the roster context-state provider
  returns `None`, and the `/team_members` command returns `""` — so a stopped agent's tools can
  never pin it in memory.

### Import paths

```python
from akgentic.tool.team import (
    TeamTool, TeamManagementToolObserver,
    HireTeamMember, FireTeamMember, GetTeamRoster, GetRoleProfiles,
    GetTeamActivity, ActivitySummarizer, AgentActivity, TeamActivityReport,
)
```

---

See the [package README](../../../../README.md) for the observer hierarchy, the channel system,
and the deferred-result mechanism the summary cache is built on.
