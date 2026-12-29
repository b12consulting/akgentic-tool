"""Base capability parameter model and the ``ParamModel | bool`` resolver."""

import re
from inspect import cleandoc
from typing import TypeVar

from pydantic import field_serializer

from akgentic.core.utils import SerializableBaseModel

from .channels import TOOL_CALL, Channels

T = TypeVar("T", bound="BaseToolParam")

_FIRST_SECTION = re.compile(r"\n\n(?=(?:Args|Returns|Raises):\n)")


def _resolve(value: "T | bool", cls: "type[T]", channel: Channels | None = None) -> "T | None":
    """Resolve a ``ParamModel | bool`` field to a ``ParamModel`` or ``None``.

    Args:
        value: ``True`` (enable with defaults), ``False`` (disable), or a
            ``BaseToolParam`` instance (enable with custom parameters).
        cls: The param model class to instantiate when *value* is ``True``.
        channel: When given, the capability also counts as disabled unless the
            resolved param's ``expose`` contains it.

    Returns:
        A param model instance, or ``None`` if the capability is disabled or,
        with *channel*, not exposed on that channel.
    """
    if value is False:
        return None
    params = cls() if value is True else value  # else already a ParamModel instance
    if channel is not None and channel not in params.expose:
        return None
    return params


def normalize_system_prompt_to_llm_context(expose: set[Channels]) -> set[Channels]:
    """Normalize a persisted ``SYSTEM_PROMPT`` exposure to ``LLM_CONTEXT``.

    For capability params whose card moved its prompt content to the
    ``LLM_CONTEXT`` channel (ADR-037 §4): a card persisted with an explicit
    ``expose: ["system_prompt", ...]`` would otherwise resolve to a channel its
    card no longer serves — and be dropped silently. Opt-in **per param class**,
    on the moved params only; never a global rewrite, which would silently drag
    static content out of the cached prefix. Attach as a field validator:

    .. code-block:: python

        class GetTeamRoster(BaseToolParam):
            expose: set[Channels] = {LLM_CONTEXT, COMMAND}

            _normalize_expose = field_validator("expose", mode="after")(
                normalize_system_prompt_to_llm_context
            )
    """
    if Channels.SYSTEM_PROMPT not in expose:
        return expose
    return (expose - {Channels.SYSTEM_PROMPT}) | {Channels.LLM_CONTEXT}


class BaseToolParam(SerializableBaseModel):
    """Base for capability parameter models.

    Provides common fields that control how a capability is exposed
    and how its description can be customized.

    Each subclass can override the default ``expose`` set to declare the channels
    it participates in. Use the module-level channel constants:

    - ``TOOL_CALL``: callable tool invoked by the LLM (default).
    - ``SYSTEM_PROMPT``: prompt rendered once into the frozen system block.
    - ``LLM_CONTEXT``: structured context state pushed into the context tail.
    - ``COMMAND``: programmatic call for inter-agent orchestration.
    """

    instructions: str | None = None
    """Additional instructions for the default tool docstring.

    When set, the factory adds these instructions to the description of the built-in
    docstring under a structured header. When ``None``, only the default docstring is used.
    """

    expose: set[Channels] = {TOOL_CALL}
    """Set of channels this capability is exposed through.

    Defaults to ``{TOOL_CALL}``. Override in subclasses or at instantiation.
    Use ``Channels`` enum members or module-level aliases: ``TOOL_CALL``, ``SYSTEM_PROMPT``,
    ``LLM_CONTEXT``, ``COMMAND``.
    """

    @field_serializer("expose")
    def _serialize_expose(self, expose: set[Channels]) -> list[Channels]:
        """Dump ``expose`` sorted, so one set always dumps to one list.

        A set's iteration order depends on string hashing and on its insertion
        history, so a two-channel set dumped as-is can come back from a round
        trip as the same set in a different list order — and a stored record
        compared as data then differs from itself.
        """
        return sorted(expose)

    def format_docstring(self, original: str | None) -> str | None:
        """Format the tool docstring with optional additional instructions.

        They go before the first section, such as ``Args:``. The model reads a description that
        stops there.

        Args:
            original: The original docstring from the tool callable.

        Returns:
            The formatted docstring, or the original if no instructions are set.
        """
        if not self.instructions:
            return original

        description, *sections = _FIRST_SECTION.split(cleandoc(original or ""), maxsplit=1)
        instructions = f"Additional Instructions:\n{self.instructions}"
        return "\n\n".join([description, instructions, *sections])
