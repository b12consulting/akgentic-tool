# MemoryTool

Lets an agent save short notes and find them again in its user's later teams. The notes live in the
library store that the host registers (`akgentic.tool.library`).

```python
from akgentic.tool import MemoryTool

MemoryTool(
    scope_ids=["support"],
    scope_metadata_keys=["customer", "case"],
    tags=["style"],
    allow_new_tags=True,
)
```

| Field | Default | Meaning |
|---|---|---|
| `scope_ids` | `[]` | The scope ids this agent reads and writes |
| `scope_metadata_keys` | `[]` | The team's metadata fields that can be a condition |
| `tags` | `[]` | The tags that are loaded, with the untagged memories. Empty loads everything |
| `allow_new_tags` | `False` | Write under a tag that is not in `tags`. Without it and without `tags`, no tag can be written |
| `max_memories` | `30` | How many are loaded at most: the most precise first, then the most recent |
| `memories` | `True` | The list, on `LLM_CONTEXT` and as the command `/memories` |
| `remember` | `True` | Tool: save a memory, or replace one |
| `forget` | `True` | Tool: delete a memory. Its user can restore it |

A third tool, `recall(tag)`, reads the memories of a tag that is not loaded. It is offered when
`memories` is enabled, `allow_new_tags` is on and `tags` is not empty.

The list is sent once at the end of the conversation, then only its changes, so the prompt cache
stays valid.

## Where a memory applies

The agent chooses with `applies_to`: at most one scope id, and at most one metadata key. It gives
the key, and the value comes from the team. A card without a scope has no such argument.

- **A memory saved without a condition reaches all of the user's teams.**
- **Copying a configuration copies its scope ids,** so the teams of both share their records.
- **Metadata is read when the agent starts.** A later change applies after the team is resumed. A
  declared key without a value stops the agent from starting.

### Keeping clients apart

The card declares `scope_metadata_keys=["customer", "case"]`, from general to precise. The agent
then gives one key for each memory, and **a key includes those declared before it**. In a team whose
metadata is `customer = acme` and `case = 42`:

| `applies_to` | Saved for | Which of the user's teams read it |
|---|---|---|
| `["case"]` | customer `acme` and case `42` | Those of `acme` on case `42` |
| `["customer"]` | customer `acme` | All those of `acme` |
| `[]` | No condition | All of them, **for every client** |

So `["case"]` is the normal choice for a note about a client's case. A team of `contoso` on its own
case `42` does not read it.

- **Declare the client first.** With `["case", "customer"]`, or `["case"]` alone, `case` means case
  `42` of any client.
- **Do not change the order later.** A memory saved with both keys is not found under the other
  order.
- **The agent can still choose `[]`.** The tool tells it to take the most precise condition when in
  doubt, but nothing refuses a memory without one.

## When the store is missing or fails

- **Without a registered store, the card offers nothing** and logs one warning.
- When the store fails, the agent keeps what it already read, and a tool answers that a change may
  not have been saved. The log names the type of the error only.
