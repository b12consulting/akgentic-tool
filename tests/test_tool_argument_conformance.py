"""Every LLM-facing tool refuses what it does not declare (Story 67.1, issue #461).

Two conformance tests over every concrete ``ToolCard`` defined in ``akgentic.tool``:

- **The invariant probe.** A tool call that carries a request list — alone, or next to
  a valid payload — never validates, so it can never return success, not even
  partially. A positive control proves the base payload is valid on its own.
- **The schema walk.** Every object schema a tool hands the provider that declares
  ``properties`` also declares ``additionalProperties: false``, at every depth. This
  is what catches a misspelt *nested* key, which the probe's top-level ``messages``
  key cannot.

Cards are **enumerated, never named**: a new card goes red until it is wired below.
Each card is built twice, once as configured by default and once with every
capability exposed on ``TOOL_CALL``, so a tool that only some configurations hand
the model is probed too. Tools are taken exactly as ``ToolFactory.get_tools()`` hands
them to the agent (wrapped for retries) and are validated, never called.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import types
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union, get_args, get_origin
from unittest.mock import Mock

import pytest
from akgentic.core import ActorAddressProxy
from akgentic.core.agent_state import BaseState
from akgentic.core.messages import Message
from akgentic.core.orchestrator import Orchestrator
from pydantic import BaseModel, ValidationError
from pydantic_ai import ModelRetry, Tool

import akgentic.tool
from akgentic.tool.core import (
    TOOL_CALL,
    BaseToolParam,
    ContextState,
    ToolCard,
    ToolFactory,
    ToolState,
)
from akgentic.tool.library import register_library_store, unregister_library_store
from akgentic.tool.library.backends.yaml import YamlLibraryStore
from akgentic.tool.mcp import MCPHTTPConnectionConfig
from akgentic.tool.metadata.tool import RenderMetadata
from tests.notification.conftest import FAKE_MESSAGE_PATH
from tests.test_kg_tool import MockActorToolObserver
from tests.workspace.conftest import WORKSPACE_NAME, FakeActorToolObserver, FakeOrchestratorProxy

_REQUEST = {"message_type": "response", "recipient": "@X", "message": "..."}
"""The shape an agent writes when it mistakes a tool call for its reply (issue #461)."""

# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _import_every_module() -> None:
    """Import every module under ``akgentic.tool`` so every card class is defined."""
    for module in pkgutil.walk_packages(akgentic.tool.__path__, "akgentic.tool."):
        importlib.import_module(module.name)


def _subclasses[T](cls: type[T]) -> Iterator[type[T]]:
    for sub in cls.__subclasses__():
        yield sub
        yield from _subclasses(sub)


def _discover_cards() -> list[type[ToolCard]]:
    """Every concrete ``ToolCard`` defined under ``akgentic.tool`` (test cards excluded)."""
    _import_every_module()
    found = {
        cls
        for cls in _subclasses(ToolCard)
        if cls.__module__.startswith("akgentic.tool.") and not inspect.isabstract(cls)
    }
    return sorted(found, key=lambda cls: cls.__name__)


DISCOVERED_CARDS = _discover_cards()

# ---------------------------------------------------------------------------
# Wiring: one entry per card class. Data, not a list of tools under test.
# ---------------------------------------------------------------------------


def _address(name: str, role: str = "Agent") -> ActorAddressProxy:
    return ActorAddressProxy(
        {
            "__actor_address__": True,
            "__actor_type__": "test.Agent",
            "agent_id": str(uuid.uuid4()),
            "name": name,
            "role": role,
            "team_id": str(uuid.uuid4()),
            "squad_id": str(uuid.uuid4()),
            "is_user_proxy": False,
        }
    )


def _permissive_observer(stack: ExitStack) -> object:
    """A weak-referenceable observer every domain protocol accepts structurally.

    The orchestrator proxy is detached (not a child of the observer) and answers
    ``get_metadata`` with ``None``: no tool is ever called, so all a card needs is
    to bind and hand back its callables.
    """
    observer = Mock()
    observer.orchestrator = _address("@Orchestrator", "Orchestrator")
    observer.myAddress = _address("@Manager", "Manager")
    observer.user_id = "test-principal"
    observer.team_id = uuid.uuid4()
    orchestrator = Mock(spec=Orchestrator)
    orchestrator.get_metadata.return_value = None
    orchestrator.get_team.return_value = []
    orchestrator.get_member_descriptions.return_value = {}  # explicit: the roster joins it
    observer.proxy_ask = Mock(return_value=orchestrator)
    observer.proxy_tell = Mock(return_value=orchestrator)
    return observer


def _kg_observer(stack: ExitStack) -> object:
    observer = MockActorToolObserver()
    observer.setup_kg_actor()
    return observer


def _library_observer(stack: ExitStack) -> object:
    """Without a store these cards offer no tool. This one is never read or written."""
    register_library_store(YamlLibraryStore(Path("unused")))
    stack.callback(unregister_library_store)
    return _permissive_observer(stack)


def _workspace_observer(stack: ExitStack) -> object:
    proxy = FakeOrchestratorProxy()
    stack.callback(proxy.stop_all)
    return FakeActorToolObserver(proxy)


@dataclass(frozen=True)
class _Wiring:
    """How to build one card class and the observer it binds to."""

    observer: Callable[[ExitStack], object] = _permissive_observer
    card_kwargs: Mapping[str, object] = field(default_factory=dict)
    """Construction arguments the card requires (its required fields)."""
    param_kwargs: Mapping[type[BaseToolParam], Mapping[str, object]] = field(default_factory=dict)
    """Required fields of a capability param, for the maximal-exposure build."""


WIRING: dict[str, _Wiring] = {
    "KnowledgeGraphTool": _Wiring(observer=_kg_observer),
    "MailboxTool": _Wiring(),
    "MCPTool": _Wiring(
        card_kwargs={"connection": MCPHTTPConnectionConfig(url="https://mcp.acme.example/mcp")}
    ),
    "MemoryTool": _Wiring(
        observer=_library_observer,
        card_kwargs={"scope_ids": ["support"], "tags": ["style"], "allow_new_tags": True},
    ),
    "MetadataTool": _Wiring(param_kwargs={RenderMetadata: {"template": "Customer {name}"}}),
    "ModelTool": _Wiring(),
    # The default message_class lives in akgentic-agent, which this package does not
    # depend on: CI installs akgentic-tool alone, so the default is not importable there.
    "NotificationTool": _Wiring(card_kwargs={"message_class": FAKE_MESSAGE_PATH}),
    "PlanningTool": _Wiring(),
    "SearchTool": _Wiring(),
    "SkillTool": _Wiring(observer=_library_observer, card_kwargs={"scope_ids": ["support"]}),
    "TeamTool": _Wiring(),
    "WorkspaceTool": _Wiring(
        observer=_workspace_observer, card_kwargs={"workspace_id": WORKSPACE_NAME}
    ),
}
"""Keyed by class name so a missing entry fails as a mismatch, never as a skip."""

CONFIGURATIONS = ("default", "maximal")

INSTRUCTIONS = "Be brief."
"""Given to every capability by the build named ``instructed``, otherwise the maximal one."""


def _capability_params(card_cls: type[ToolCard]) -> Iterator[tuple[str, type[BaseToolParam]]]:
    """Every ``<Param> | bool`` capability field of *card_cls*."""
    for name, info in card_cls.model_fields.items():
        if get_origin(info.annotation) not in (Union, types.UnionType):
            continue
        args = get_args(info.annotation)
        params = [a for a in args if isinstance(a, type) and issubclass(a, BaseToolParam)]
        if bool in args and len(params) == 1 and len(args) == 2:
            yield name, params[0]


def _maximal_fields(card_cls: type[ToolCard], wiring: _Wiring) -> dict[str, BaseToolParam]:
    """Each capability set to ``<Param>(expose=<Param>().expose | {TOOL_CALL})``."""
    fields: dict[str, BaseToolParam] = {}
    for name, param_cls in _capability_params(card_cls):
        required = dict(wiring.param_kwargs.get(param_cls, {}))
        default_expose = param_cls(**required).expose
        fields[name] = param_cls(**required, expose=default_expose | {TOOL_CALL})
    return fields


def _build_tools(
    card_cls: type[ToolCard], configuration: str, stack: ExitStack
) -> list[Callable[..., object]]:
    """The ``TOOL_CALL`` tools exactly as the agent receives them: wrapped for retries."""
    wiring = WIRING[card_cls.__name__]
    kwargs: dict[str, object] = dict(wiring.card_kwargs)
    if configuration != "default":
        fields = _maximal_fields(card_cls, wiring)
        if configuration == "instructed":
            for params in fields.values():
                params.instructions = INSTRUCTIONS
        kwargs.update(fields)
    card = card_cls(**kwargs)
    observer = wiring.observer(stack)
    # Cards hold their observer weakly: the stack keeps it alive until the test ends.
    stack.callback(lambda: observer)
    factory = ToolFactory(
        tool_cards=[card],
        observer=observer,  # type: ignore[arg-type]  # each fake satisfies its card's protocol
        retry_exception=ModelRetry,
    )
    return factory.get_tools()


@pytest.fixture(autouse=True)
def _workspaces_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tree a ``WorkspaceTool`` can bind to without touching the real root."""
    monkeypatch.setenv("AKGENTIC_WORKSPACES_ROOT", str(tmp_path / "workspaces"))


@pytest.fixture
def stack() -> Iterator[ExitStack]:
    with ExitStack() as exit_stack:
        yield exit_stack


# ---------------------------------------------------------------------------
# Valid payloads, generated from each tool's own schema
# ---------------------------------------------------------------------------

VALID_PAYLOAD_OVERRIDES: dict[str, dict[str, object]] = {
    # One real operation each, never ``{}``: an empty call validates (the closure
    # refuses it), so ``{}`` here would let payload (b) pass on its own.
    "update_graph": {
        "create_entities": [{"name": "Alice", "entity_type": "Person", "description": "d"}]
    },
    "update_planning": {
        "create_tasks": [{"id": 1, "status": "pending", "description": "d", "owner": ""}]
    },
}
"""Keyed by tool ``__name__``, for tools whose generated payload is not realistic."""

JsonSchema = Mapping[str, object]


def _deref(schema: JsonSchema, root: JsonSchema) -> JsonSchema:
    ref = schema.get("$ref")
    if not isinstance(ref, str):
        return schema
    defs = root.get("$defs")
    assert isinstance(defs, Mapping), f"unresolvable $ref {ref}"
    target = defs[ref.rsplit("/", 1)[-1]]
    assert isinstance(target, Mapping)
    return _deref(target, root)


def _placeholder_for_type(schema: JsonSchema, root: JsonSchema) -> object:
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = kind[0]
    if kind == "object" or "properties" in schema:
        return _placeholder_object(schema, root, include_first_optional=False)
    if kind == "array":
        items = schema.get("items")
        return [_placeholder(items, root)] if isinstance(items, Mapping) else []
    if kind == "string":
        if schema.get("format") == "uuid":
            return str(uuid.uuid4())
        min_length = schema.get("minLength")
        return "x" * max(1, min_length if isinstance(min_length, int) else 1)
    if kind == "integer":
        minimum = schema.get("minimum")
        return minimum if isinstance(minimum, int) else 1
    if kind == "number":
        return 1.0
    if kind == "boolean":
        return False
    return None


def _placeholder(schema: JsonSchema, root: JsonSchema) -> object:
    """A minimal value *schema* accepts: first enum/const, first union branch, by type."""
    schema = _deref(schema, root)
    if "const" in schema:
        return schema["const"]
    enum = schema.get("enum")
    if isinstance(enum, list):
        return enum[0]
    for union in ("anyOf", "oneOf", "allOf"):
        branches = schema.get(union)
        if isinstance(branches, list):
            first = branches[0]
            assert isinstance(first, Mapping)
            return _placeholder(first, root)
    return _placeholder_for_type(schema, root)


def _placeholder_object(
    schema: JsonSchema, root: JsonSchema, include_first_optional: bool
) -> dict[str, object]:
    """Required keys only; at the top level, the first key too when none is required.

    The top-level fallback keeps payload (b) a genuine mix of a declared key and
    ``messages`` for a tool whose arguments are all optional.
    """
    properties = schema.get("properties")
    if not isinstance(properties, Mapping):
        return {}
    required = schema.get("required")
    keys = [k for k in properties if isinstance(required, list) and k in required]
    if not keys and include_first_optional and properties:
        keys = [next(iter(properties))]
    payload: dict[str, object] = {}
    for key in keys:
        sub = properties[key]
        assert isinstance(sub, Mapping)
        payload[key] = _placeholder(sub, root)
    return payload


def _valid_payload(tool: Tool[None]) -> dict[str, object]:
    if tool.name in VALID_PAYLOAD_OVERRIDES:
        return VALID_PAYLOAD_OVERRIDES[tool.name]
    schema = tool.tool_def.parameters_json_schema
    return _placeholder_object(_deref(schema, schema), schema, include_first_optional=True)


def _validates(tool: Tool[None], payload: Mapping[str, object]) -> bool:
    try:
        tool.function_schema.validator.validate_python(payload)
    except ValidationError:
        return False
    return True


# ---------------------------------------------------------------------------
# The tests
# ---------------------------------------------------------------------------


def test_every_discovered_card_is_wired() -> None:
    """A new card goes red here until it has a wiring entry. Never skipped."""
    discovered = {cls.__name__ for cls in DISCOVERED_CARDS}
    assert len(discovered) == len(DISCOVERED_CARDS), "two cards share a class name"
    assert discovered == set(WIRING), (
        f"unwired cards: {sorted(discovered - set(WIRING))}; "
        f"stale wiring: {sorted(set(WIRING) - discovered)}"
    )


def _mentions_a_param(annotation: object) -> bool:
    if isinstance(annotation, type):
        return issubclass(annotation, BaseToolParam)
    return any(_mentions_a_param(arg) for arg in get_args(annotation))


@pytest.mark.parametrize("card_cls", DISCOVERED_CARDS, ids=lambda cls: cls.__name__)
def test_the_maximal_build_reaches_every_capability(card_cls: type[ToolCard]) -> None:
    """A capability typed other than ``<Param> | bool`` would be left out of the maximal
    build without a sound, so a tool only it exposes would never be probed."""
    reached = {name for name, _ in _capability_params(card_cls)}
    missed = [
        name
        for name, info in card_cls.model_fields.items()
        if _mentions_a_param(info.annotation) and name not in reached
    ]
    assert not missed, f"capability fields the maximal build cannot expose: {missed}"


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("card_cls", DISCOVERED_CARDS, ids=lambda cls: cls.__name__)
def test_a_request_list_never_validates(
    card_cls: type[ToolCard], configuration: str, stack: ExitStack
) -> None:
    """The invariant: payloads (a) and (b) are refused by every tool, so none returns success."""
    failures: list[str] = []
    for fn in _build_tools(card_cls, configuration, stack):
        tool: Tool[None] = Tool(fn)
        valid = _valid_payload(tool)
        properties = tool.tool_def.parameters_json_schema.get("properties")
        if not _validates(tool, valid):
            failures.append(f"{tool.name}: positive control — base payload {valid} is invalid")
        elif properties and not valid:
            failures.append(f"{tool.name}: positive control — base payload is empty")
        if _validates(tool, {"messages": [_REQUEST]}):
            failures.append(f"{tool.name}: payload (a) — a request list alone validated")
        if _validates(tool, {**valid, "messages": [_REQUEST]}):
            failures.append(f"{tool.name}: payload (b) — a request list beside {valid} validated")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("card_cls", DISCOVERED_CARDS, ids=lambda cls: cls.__name__)
def test_the_instructions_of_a_capability_reach_the_model(
    card_cls: type[ToolCard], stack: ExitStack
) -> None:
    """In the tool's description, not only in its docstring, and the arguments keep theirs."""
    for fn in _build_tools(card_cls, "instructed", stack):
        if INSTRUCTIONS in (fn.__doc__ or ""):
            tool: Tool[None] = Tool(fn)
            assert INSTRUCTIONS in (tool.tool_def.description or ""), tool.name
            if "Args:" in (fn.__doc__ or ""):
                arguments = tool.tool_def.parameters_json_schema["properties"].values()
                assert any("description" in argument for argument in arguments), tool.name


def _open_object(schema: JsonSchema) -> str | None:
    """Why *schema* accepts undeclared keys, or ``None`` when it does not (or is no object)."""
    extra = schema.get("additionalProperties")
    if "properties" in schema:
        if extra is not False:
            return f"declares properties but additionalProperties is {extra!r}"
    elif schema.get("type") == "object" and not isinstance(extra, Mapping):
        return "an object without properties needs an additionalProperties schema"
    return None


def _sub_schemas(schema: JsonSchema, path: Sequence[str]) -> Iterator[tuple[object, list[str]]]:
    """Every nested schema of *schema*, each with its JSON path."""
    for key in ("properties", "$defs"):
        children = schema.get(key)
        if isinstance(children, Mapping):
            for name, child in children.items():
                yield child, [*path, key, str(name)]
    for key in ("items", "additionalProperties", "anyOf", "oneOf", "allOf", "prefixItems"):
        value = schema.get(key)
        if isinstance(value, list):
            for index, item in enumerate(value):
                yield item, [*path, f"{key}[{index}]"]
        elif value is not None:
            yield value, [*path, key]


def _schema_violations(schema: object, path: Sequence[str]) -> Iterator[str]:
    """Every object schema that is open to undeclared keys, with its JSON path."""
    if not isinstance(schema, Mapping):
        return
    reason = _open_object(schema)
    if reason is not None:
        yield f"{'.'.join(path) or '(root)'}: {reason}"
    for child, child_path in _sub_schemas(schema, path):
        yield from _schema_violations(child, child_path)


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("card_cls", DISCOVERED_CARDS, ids=lambda cls: cls.__name__)
def test_every_object_schema_refuses_undeclared_keys(
    card_cls: type[ToolCard], configuration: str, stack: ExitStack
) -> None:
    """The raw schema handed to providers, not a provider-transformed one."""
    failures: list[str] = []
    for fn in _build_tools(card_cls, configuration, stack):
        tool: Tool[None] = Tool(fn)
        schema = tool.tool_def.parameters_json_schema
        failures.extend(f"{tool.name} at {v}" for v in _schema_violations(schema, []))
    assert not failures, "\n".join(failures)


_MUST_NOT_FORBID: tuple[type[BaseModel], ...] = (
    ToolCard,
    BaseToolParam,
    BaseState,
    ContextState,
    ToolState,
    Message,
)
"""Persisted, state, event and configuration families: ``ignore`` is what lets stored
data survive a removed field, so ``forbid`` must never reach them."""


def test_no_persisted_or_configuration_model_forbids() -> None:
    """The other half of the rule, enumerated: no card, param, state or event in
    ``akgentic.tool`` refuses an unknown key, inherited ``forbid`` included."""
    offenders = sorted(
        f"{cls.__module__}.{cls.__qualname__}"
        for base in _MUST_NOT_FORBID
        for cls in {base, *_subclasses(base)}
        if (cls is base or cls.__module__.startswith("akgentic.tool."))
        and cls.model_config.get("extra") == "forbid"
    )
    assert not offenders, f"forbid on a persisted or configuration model: {offenders}"
