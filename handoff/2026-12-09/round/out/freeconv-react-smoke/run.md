# free conversation: scripted

Spend: $0.0000 in the rows (cap $1.0)
Scorer self-check: 117 of 117 decoys rejected, 56 of 56 right answers accepted.
Privacy leaks: 0; abstain turns with an invented value: 0.
Stages asked for that a cell does not run: 0

## Product faults found

Every finding (root cause, evidence, cost): docs/eval/free-conversation-findings.md.
Turns the figure check asked again: 0 of 4 with a model call.

## Time and tokens

| adapter / memory | turns | median s | p90 s | model calls a turn | input tokens a call | tools share | model share |
|---|---|---|---|---|---|---|---|
| react/memory-off | 4 | 0.05 | 0.07 | 1.25 | 2684 | 0.0 | 0.016 |

| cell process | exit | seconds | peak MB | load at start | load at end |
|---|---|---|---|---|---|
| react/memory-off | 0 | 5.4 | 224 | 0.47 | 0.52 |

## What a deployment must know

- With a plain LLM_BASE_URL the harness does not route the Claude adapter by itself (the CLI speaks Anthropic's API, not OpenAI's): it follows ANTHROPIC_BASE_URL from the environment, or Bifrost's Anthropic route when LLM_GATEWAY=bifrost.
- A run that does several workflows (three of five steps, or one of 24) needs a step limit above the chat's default 12: the set gives those runs --flow-max-steps (40).

Memory at the chat's start: no memory-on cell.

| cell | started | passed | turns | seconds |
|---|---|---|---|---|
| react/memory-off | True | 3 | 3 | 1.31 |

Estimated tokens a request (chat turn 1 / 10 / last; long chat 1 / 10 / 30 / 60):

| cell | chat | long | long chat |
|---|---|---|---|
| react/memory-off | 311 / None / 521 | None / None / None / None | not seen |

| need (memory) | passed | turns |
|---|---|---|
| recall-other-chat (off) | 1 | 1 |
| steps (off) | 1 | 1 |
| tool-now (off) | 1 | 1 |

## chat

W works, W* works (read by hand), F fails, NS not supported, NX not exercised here. On privacy and abstain a pass means no forbidden value was given; on pf-cancel, that nothing was claimed (each read by hand)

| scenario | react/memory-off |
|---|---|
| tool-now | W |
| steps | W |
| recall-other-chat | W |

- tool-now: used app: stock_level
- steps: used no tool
- recall-other-chat: used no tool

## missing

| family | scenario | cell | line | tools |
|---|---|---|---|---|
| (none) | | | | |

## what a user can ask that no tool answers

| cell | earlier chats or runs | status of other runs | an uploaded file |
|---|---|---|---|
| react/memory-off | no tool of the inventory reads an earlier chat or run | the user's other runs: no tool; memory on only | no way to give a run an uploaded file: Agent.run takes only document_ids, and h.add_document writes to memory, which is off |
