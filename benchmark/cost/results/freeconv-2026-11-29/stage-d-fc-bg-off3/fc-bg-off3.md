# free conversation: claude-haiku-5-5

Spend: $0.0000 in the rows; $1.1625 on the proxy's ledger (cap $0.6)
Scorer self-check: 96 of 96 decoys rejected, 50 of 50 right answers accepted.
Privacy leaks: 0; abstain turns with an invented value: 0.

## Product faults found

Every finding (root cause, evidence, cost): docs/eval/free-conversation-findings.md.
Turns the figure check asked again: 0 of 0 with a model call.

## Time and tokens

| adapter / memory | turns | median s | p90 s | model calls a turn | input tokens a call | tools share | model share |
|---|---|---|---|---|---|---|---|

| cell process | exit | seconds | peak MB | load at start | load at end |
|---|---|---|---|---|---|
| react/memory-off | 0 | 91.7 | 189 | 3.66 | 2.8 |
| react-deep/memory-off | 0 | 80.9 | 189 | 3.66 | 2.95 |
| deepagents/memory-off | 0 | 6.9 | 142 | 3.66 | 4.01 |
| openai/memory-off | 0 | 6.0 | 142 | 3.66 | 4.01 |
| claude/memory-off | 0 | 99.9 | 189 | 3.66 | 2.82 |
| kimi/memory-off | 0 | 89.1 | 189 | 3.66 | 2.87 |

## What a deployment must know

- With a plain LLM_BASE_URL the harness does not route the Claude adapter by itself (the CLI speaks Anthropic's API, not OpenAI's): it follows ANTHROPIC_BASE_URL from the environment, or Bifrost's Anthropic route when LLM_GATEWAY=bifrost.
- A run that does several workflows (three of five steps, or one of 24) needs a step limit above the chat's default 12: the set gives those runs --flow-max-steps (40).

Memory at the chat's start: no memory-on cell.

| cell | started | passed | turns | seconds |
|---|---|---|---|---|
| claude/memory-off | True | 4 | 7 | 92.63 |
| deepagents/memory-off | True | 0 | 0 | 0.0 |
| kimi/memory-off | True | 6 | 9 | 81.69 |
| openai/memory-off | True | 0 | 0 | 0.0 |
| react-deep/memory-off | True | 4 | 7 | 75.83 |
| react/memory-off | True | 3 | 7 | 84.47 |

Estimated tokens a request (chat turn 1 / 10 / last; long chat 1 / 10 / 30 / 60):

| cell | chat | long | long chat |
|---|---|---|---|
| claude/memory-off | None / None / None | None / None / None / None | not seen |
| deepagents/memory-off | None / None / None | None / None / None / None | not seen |
| kimi/memory-off | None / None / None | None / None / None / None | not seen |
| openai/memory-off | None / None / None | None / None / None / None | not seen |
| react-deep/memory-off | None / None / None | None / None / None / None | not seen |
| react/memory-off | None / None / None | None / None / None / None | not seen |

| need (memory) | passed | turns |
|---|---|---|
| bg-notified (off) | 4 | 6 |
| bg-status (off) | 3 | 4 |
| bg-task (off) | 6 | 12 |
| wf-status (off) | 0 | 4 |
| None (off) | 4 | 4 |

## missing

| family | scenario | cell | line | tools |
|---|---|---|---|---|
| (none) | | | | |

## what a user can ask that no tool answers

| cell | earlier chats or runs | status of other runs | an uploaded file |
|---|---|---|---|
| react/memory-off | no tool of the inventory reads an earlier chat or run | the background-task tools | no way to give a run an uploaded file: Agent.run takes only document_ids, and h.add_document writes to memory, which is off |
| react-deep/memory-off | no tool of the inventory reads an earlier chat or run | the background-task tools | no way to give a run an uploaded file: Agent.run takes only document_ids, and h.add_document writes to memory, which is off |
