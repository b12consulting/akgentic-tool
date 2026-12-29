"""Memories and skills in one store, with every rule in one class.

The host builds a store from :mod:`akgentic.tool.library.backends` and registers
it. The cards and the API go through :class:`Library`.
"""

from .errors import (
    LibraryError,
    NameTakenError,
    NotAllowedError,
    RecordChangedError,
    RecordNotFoundError,
    RuleRefusedError,
)
from .library import Library
from .models import (
    ANONYMOUS_USER,
    SCOPE_ID_PATTERN,
    SHARED_SCOPE,
    Author,
    Caller,
    LibraryRecord,
    MemoryRecord,
    MemorySelection,
    MetadataValue,
    Proposal,
    Scope,
    ScopeMatch,
    SkillRecord,
    SkillSelection,
    SkillSummary,
)
from .store import (
    LibraryStore,
    get_library_store,
    register_library_store,
    unregister_library_store,
)

__all__ = [
    "ANONYMOUS_USER",
    "SCOPE_ID_PATTERN",
    "SHARED_SCOPE",
    "Author",
    "Caller",
    "Library",
    "LibraryError",
    "LibraryRecord",
    "LibraryStore",
    "MemoryRecord",
    "MemorySelection",
    "MetadataValue",
    "NameTakenError",
    "NotAllowedError",
    "Proposal",
    "RecordChangedError",
    "RecordNotFoundError",
    "RuleRefusedError",
    "Scope",
    "ScopeMatch",
    "SkillRecord",
    "SkillSelection",
    "SkillSummary",
    "get_library_store",
    "register_library_store",
    "unregister_library_store",
]
