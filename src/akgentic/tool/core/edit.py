"""Search and replace over a text: the matcher, one edit, and its substitution.

Pure functions of the strings they are given. This module reads no file and
imports no ``core`` sibling, so any domain package can use it.
"""

from __future__ import annotations

import codecs
import re
import textwrap
from dataclasses import dataclass
from difflib import SequenceMatcher

from pydantic import BaseModel, ConfigDict


@dataclass
class MatchResult:
    start: int  # byte offset in content where match begins
    end: int  # byte offset in content where match ends (exclusive)
    strategy: str  # name of winning strategy, e.g. "exact", "line_trimmed"


class EditMatcher:
    """7-strategy cascade for locating old_string in file content.

    Strategies are tried in order. The first match wins.
    All strategies return MatchResult(start, end, strategy) or None.
    """

    FUZZY_THRESHOLD: float = 0.85

    def find(self, content: str, old_string: str, exact_only: bool = False) -> MatchResult | None:
        """Locate *old_string* in *content*, first match wins.

        Args:
            content: The file's current text.
            old_string: The anchor to locate.
            exact_only: Run strategy 1 alone, skipping the six approximate ones.
                The write gate selects this when the file changed since the
                editing agent read it: approximate matching against text another
                agent has just rewritten is how a plausible edit lands in the
                wrong place (ADR-036 §3, FR6).

        Returns:
            The winning match, or ``None`` when no strategy matched.
        """
        cascade = (
            self._exact,
            self._line_trimmed,
            self._whitespace_normalised,
            self._dedented,
            self._trimmed_boundary,
            self._escape_normalised,
            self._fuzzy,
        )
        for strategy in cascade[:1] if exact_only else cascade:
            result = strategy(content, old_string)
            if result is not None:
                return result
        return None

    # --- Strategy 1: exact ---------------------------------------------------

    def _exact(self, content: str, old: str) -> MatchResult | None:
        idx = content.find(old)
        if idx == -1:
            return None
        return MatchResult(start=idx, end=idx + len(old), strategy="exact")

    # --- Strategy 2: line-trimmed --------------------------------------------

    def _line_trimmed(self, content: str, old: str) -> MatchResult | None:
        """Strip per-line leading/trailing whitespace from old, then exact-match."""
        stripped = "\n".join(line.strip() for line in old.splitlines())
        if stripped == old:
            return None  # no change — nothing new to try
        norm_content = "\n".join(line.strip() for line in content.splitlines())
        idx = norm_content.find(stripped)
        if idx == -1:
            return None
        # Remap idx back to original content
        return self._remap(content, old, idx, norm_content, strategy="line_trimmed")

    # --- Strategy 3: whitespace-normalised -----------------------------------

    def _whitespace_normalised(self, content: str, old: str) -> MatchResult | None:
        """Collapse internal whitespace runs to single space, then exact-match."""
        norm_old = re.sub(r"[ \t]+", " ", old)
        if norm_old == old:
            return None
        norm_content = re.sub(r"[ \t]+", " ", content)
        idx = norm_content.find(norm_old)
        if idx == -1:
            return None
        return self._remap(content, old, idx, norm_content, strategy="whitespace_normalised")

    # --- Strategy 4: dedented ------------------------------------------------

    def _dedented(self, content: str, old: str) -> MatchResult | None:
        """Dedent old_string, then exact-match against dedented content windows."""
        dedented_old = textwrap.dedent(old)
        if dedented_old == old:
            return None
        # Try matching dedented_old against lines in content with various indent levels
        idx = content.find(dedented_old)
        if idx != -1:
            return MatchResult(start=idx, end=idx + len(dedented_old), strategy="dedented")
        # Also try: dedent old, dedent content
        dedented_content = textwrap.dedent(content)
        idx = dedented_content.find(dedented_old)
        if idx == -1:
            return None
        return self._remap(content, old, idx, dedented_content, strategy="dedented")

    # --- Strategy 5: trimmed boundary ----------------------------------------

    def _trimmed_boundary(self, content: str, old: str) -> MatchResult | None:
        """Strip blank lines at edges of old_string, then exact-match."""
        stripped = old.strip("\n")
        if stripped == old:
            return None  # no blank edges
        result = self._exact(content, stripped)
        if result is None:
            return None
        return MatchResult(start=result.start, end=result.end, strategy="trimmed_boundary")

    # --- Strategy 6: escape-normalised ---------------------------------------

    def _escape_normalised(self, content: str, old: str) -> MatchResult | None:
        """Decode escape sequences in old_string, then exact-match."""
        try:
            decoded = codecs.decode(old.encode(), "unicode_escape")
            # In Python 3, codecs.decode with 'unicode_escape' returns str directly
            norm_old: str = (
                decoded if isinstance(decoded, str) else decoded.decode("utf-8", errors="replace")
            )
        except Exception:
            return None
        if norm_old == old:
            return None
        result = self._exact(content, norm_old)
        if result is not None:
            return MatchResult(start=result.start, end=result.end, strategy="escape_normalised")
        # Inverse: decode content, match original old
        try:
            decoded_content = codecs.decode(content.encode(), "unicode_escape")
            norm_content: str = (
                decoded_content
                if isinstance(decoded_content, str)
                else decoded_content.decode("utf-8", errors="replace")
            )
        except Exception:
            return None
        result = self._exact(norm_content, old)
        if result is None:
            return None
        return self._remap(content, old, result.start, norm_content, strategy="escape_normalised")

    # --- Strategy 7: fuzzy ---------------------------------------------------

    def _fuzzy(self, content: str, old: str) -> MatchResult | None:
        """SequenceMatcher fuzzy search; ratio must be >= FUZZY_THRESHOLD."""
        old_lines = old.splitlines()
        content_lines = content.splitlines()
        n = len(old_lines)
        if n == 0:
            return None
        best_ratio = 0.0
        best_start_line = -1
        for i in range(len(content_lines) - n + 1):
            window = content_lines[i : i + n]
            ratio = SequenceMatcher(None, old_lines, window).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_start_line = i
        if best_ratio < self.FUZZY_THRESHOLD or best_start_line == -1:
            return None
        # Map line index back to byte offset
        start = sum(len(line) + 1 for line in content_lines[:best_start_line])
        end = start + sum(
            len(line) + 1 for line in content_lines[best_start_line : best_start_line + n]
        )
        # Trim trailing newline overshoot
        end = min(end, len(content))
        return MatchResult(start=start, end=end, strategy="fuzzy")

    # --- Remap helper --------------------------------------------------------

    def _remap(
        self,
        original: str,
        old: str,
        start_in_norm: int,
        norm_content: str,
        strategy: str,
    ) -> MatchResult | None:
        """Map a match offset in norm_content back to the original string.

        Approximation: find the nearest position in original that aligns with
        the normalised match start. Falls back to original line-count heuristic.
        """
        # Count lines before start_in_norm in norm_content
        lines_before = norm_content[:start_in_norm].count("\n")
        # Find same line offset in original
        orig_lines = original.splitlines(keepends=True)
        if lines_before >= len(orig_lines):
            return None
        orig_start = sum(len(line) for line in orig_lines[:lines_before])
        # Count lines in old to determine end
        old_line_count = len(old.splitlines())
        orig_end = sum(
            len(line) for line in orig_lines[lines_before : lines_before + old_line_count]
        )
        orig_end = orig_start + orig_end
        orig_end = min(orig_end, len(original))
        return MatchResult(start=orig_start, end=orig_end, strategy=strategy)


class EditItem(BaseModel):
    """A single find-and-replace operation for workspace_multi_edit."""

    # Filled in by the LLM: a misspelt key is refused with a retry instead of being
    # silently dropped (issue #461).
    model_config = ConfigDict(extra="forbid")

    path: str
    old_string: str
    new_string: str
    replace_all: bool = False


def substitute_edit(
    matcher: EditMatcher, content: str, item: EditItem, exact_only: bool = False
) -> str | None:
    """Apply one edit's substitution to *content*.

    Args:
        matcher: The cascade used to locate ``old_string``.
        content: The text to edit.
        item: The edit to apply.
        exact_only: Restrict the cascade to exact matching — see
            :meth:`EditMatcher.find`.

    Returns:
        The edited content, or ``None`` when ``old_string`` was not found — for
        ``replace_all`` that means not found even once.
    """
    if not item.replace_all:
        match = matcher.find(content, item.old_string, exact_only=exact_only)
        if match is None:
            return None
        return content[: match.start] + item.new_string + content[match.end :]

    # Only the text after the last replacement is searched: the inserted text may match too.
    done, rest = "", content
    while match := matcher.find(rest, item.old_string, exact_only=exact_only):
        if match.start == match.end:  # An empty match would never move forward.
            break
        done += rest[: match.start] + item.new_string
        rest = rest[match.end :]
    return done + rest if rest != content else None
