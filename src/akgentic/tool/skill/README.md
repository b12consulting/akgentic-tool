# SkillTool

Lets an agent know which skills it has, open one when it needs it, and improve them. The skills live
in the library store that the host registers (`akgentic.tool.library`), so a new or corrected skill
reaches running teams without changing their configuration.

```python
from akgentic.tool import SkillTool

SkillTool(scope_ids=["support"], scope_metadata_keys=["customer", "case"])
```

| Field | Default | Meaning |
|---|---|---|
| `scope_ids` | `[]` | The scope ids whose skills this agent sees |
| `scope_metadata_keys` | `[]` | The team's metadata fields that can be a condition, from general to precise |
| `max_skills` | `30` | How many are listed at most: the most precise first, then the most recent |
| `skills` | `True` | The list: its header on `SYSTEM_PROMPT`, the skills on `LLM_CONTEXT`, and the command `/skills` |
| `use_skill` | `True` | Tool: open a skill |
| `create_skill` | `False` | Tool: save a new skill for the user |
| `update_skill` | `False` | Tool: correct a skill |
| `param` | `True` | The card's own list, see [below](#a-list-in-the-card). `False` switches the card off |

The list holds names and descriptions only. It is sent once at the end of the conversation, then only
its changes, so the prompt cache stays valid.

`use_skill(name)` returns the current content, even of a skill that the limit left out of the list.
When a skill changes, the agent's next turn tells it to open the skill again.

## Which skills an agent sees

- **Its user's skills, and those shared with everyone.** A skill saved without a condition reaches
  all of that user's agents that have this card.
- **A skill with a condition reaches the cards that meet it:** a scope id of the card, a metadata
  value of the team, or both.
- **When several skills have the same name, the most precise one wins:** both conditions, then
  metadata, then a scope id, then none. At the same level, the user's own wins over the shared one.
- **Copying a configuration copies its scope ids,** so the teams of both see the same skills.
- **Metadata keys go from general to precise, with the client first.** With `["case"]` alone, a skill
  for case 42 reaches case 42 of every client.
- **Metadata is read when the agent starts.** A declared key without a value stops the agent from
  starting.

## Writing skills

`create_skill` and `update_skill` are off by default, because a skill saved without a condition
reaches all of the user's teams. They write the user's own skills only.

- **The agent chooses where a new skill applies** with `applies_to`: at most one scope id, and at
  most one metadata key, whose value comes from the team. A card without a scope has no such argument.
- **A name already used under the same conditions is refused.** Under other conditions it is accepted,
  and the answer says which of the two skills is opened.
- **A shared skill is never changed.** Updating one saves the user's own version, with the same name
  and conditions.
- **An edit quotes the text exactly.** It is refused when the text is absent, or is there several times
  without `replace_all`. All the edits are saved, or none.
- When someone else changes the skill at the same time, the edits are tried once on the new version.

## When the store is missing or fails

- **Without a registered store, the card offers nothing** and logs one warning.
- When the store fails, the agent keeps the list it already read. `use_skill` answers that nothing
  was read, and the other tools that the change may not have been saved. The log names the type of
  the error only.

## Why the header is an order

The system prompt holds this text only:

```
**Skills available to you.** Call use_skill(name) before producing work of a kind named below,
even when you already know how. Match on the act, not the topic.
```

Measured on a live team, one variable at a time:

| header | `use_skill` description | skill loaded? |
|---|---|---|
| informational | permissive | no |
| informational | imperative | no |
| **imperative** | permissive, unedited | **yes** |

The model decides how to work from the system prompt. It reads a tool's description after that. The
header therefore needs `use_skill`: do not switch off the tool and keep the list.

## A list in the card

```python
from akgentic.tool.skill import SkillEntry, Skills, SkillTool

SkillTool(param=Skills(skills=[
    SkillEntry(
        name="refund-policy",
        description="How refunds are approved.",
        content="Refunds under 100 EUR are approved by the agent handling the case.",
    ),
]))
```

A non-empty list takes priority: the card shows it whole in the system prompt, and uses neither the
store nor the other fields. It will be removed once the existing lists are in the store.
