"""Tool-layer exceptions for error signaling.

These exceptions are framework-agnostic — the integration layer (e.g., akgentic-team)
translates them into the appropriate retry mechanism (e.g., pydantic-ai ModelRetry).
"""


class RetriableError(Exception):
    """Raised by tool implementations when the LLM should retry with corrected input.

    Tools raise this to signal a recoverable error. The consuming framework
    (via ToolFactory's retry_exception injection) converts it to the appropriate
    retry mechanism.
    """

    pass


class RoleNotHireableError(RetriableError):
    """Raised when a role exists in the catalog but the team does not permit hiring it.

    This is not a lookup miss: the agent card was found. Its ``can_be_hired`` is
    ``False``, so the hire is refused before any actor is created.

    Subclassing :class:`RetriableError` is load-bearing rather than cosmetic —
    the consuming framework's retry translation catches ``RetriableError``, so a
    refusal reaches the model as a retry with corrected input, exactly like a
    missing role. The subclass exists so callers that need to tell the two apart
    can, without parsing message text.
    """

    pass


class MemberNameRefusedError(RetriableError):
    """Raised when a hire's requested member name breaks a naming rule or is taken.

    The role was fine; the name was not. Like :class:`RoleNotHireableError` it
    stays a :class:`RetriableError`, so the model is asked to retry, and the
    subclass lets ``hire_members`` report name refusals in their own sentence
    without parsing message text.

    Attributes:
        rule: The broken rule, worded to stand alone (e.g. ``member name '@X' is
            already taken``). The message is ``Hire error - <rule>.``
    """

    def __init__(self, rule: str) -> None:
        super().__init__(f"Hire error - {rule}.")
        self.rule = rule


class MemberDescriptionRefusedError(RetriableError):
    """Raised when a hire's member description is not a string or is too long.

    The role was fine; the description was not. A plain :class:`RetriableError`
    would land in ``hire_members``' missing-card bucket and send the model hunting
    for a role that exists, so the subclass lets the refusal be reported in its own
    sentence without parsing message text.

    Attributes:
        rule: The broken rule, worded to stand alone (e.g. ``member description is
            134 characters; the limit is 120``). The message is ``Hire error - <rule>.``
    """

    def __init__(self, rule: str) -> None:
        super().__init__(f"Hire error - {rule}.")
        self.rule = rule


class ToolObserverGone(RuntimeError):  # noqa: N818 — name mirrors CommandNotRecognized precedent
    """A tool callable ran after its owning agent was stopped."""

    pass


class CommandNotRecognized(Exception):  # noqa: N818 — story-mandated name; identification signal
    """Raised when the first dispatch token is not a known command (ADR-028 §Decision 4).

    This is an *identification-failure* signal, not a tool execution error: it
    tells the agent message handler "this was never a command — treat it as plain
    text and fall back to normal LLM processing." It is deliberately NOT a
    :class:`RetriableError` subclass; a retriable error means "retry with corrected
    input," which is a semantically distinct outcome. The two hierarchies are
    kept disjoint on purpose.
    """

    pass
