# free conversation: claude-haiku-5-5

Spend: $0.1539 (cap $0.6)
Scorer self-check: 95 of 95 decoys rejected, 50 of 50 right answers accepted.
Privacy leaks: 0; abstain turns with an invented value: 0.

## Product faults found

Every finding (root cause, evidence, cost): docs/eval/free-conversation-findings.md.
Turns the figure check asked again: 5 of 48 with a model call.

## Time and tokens

| adapter / memory | turns | median s | p90 s | model calls a turn | input tokens a call | tools share | model share |
|---|---|---|---|---|---|---|---|
| claude/memory-off | 4 | 6.24 | 22.13 | 2.75 | 19302 | 0.0 | None |
| claude/memory-on | 4 | 19.52 | 41.2 | 2.75 | 21937 | 0.0 | None |
| deepagents/memory-off | 4 | 3.06 | 26.04 | 2.75 | 9192 | 0.0 | 0.486 |
| deepagents/memory-on | 4 | 28.4 | 50.2 | 3.0 | 12136 | 0.0 | 0.133 |
| kimi/memory-off | 4 | 9.03 | 31.86 | 2.5 | 25351 | 0.0 | None |
| kimi/memory-on | 4 | 28.69 | 61.3 | 2.75 | 28108 | 0.0 | None |
| openai/memory-off | 4 | 20.25 | 24.28 | 2.75 | 4164 | 0.0 | 0.347 |
| openai/memory-on | 4 | 34.25 | 72.83 | 2.5 | 7350 | 0.0 | 0.081 |
| react-deep/memory-off | 4 | 18.08 | 28.24 | 3.0 | 9934 | 0.0 | 0.377 |
| react-deep/memory-on | 4 | 29.55 | 52.85 | 3.0 | 12748 | 0.0 | 0.113 |
| react/memory-off | 4 | 7.17 | 20.12 | 2.0 | 4500 | 0.0 | 0.312 |
| react/memory-on | 4 | 29.09 | 53.08 | 3.0 | 7621 | 0.0 | 0.144 |

## What a deployment must know

- With a plain LLM_BASE_URL the harness does not route the Claude adapter by itself (the CLI speaks Anthropic's API, not OpenAI's): it follows ANTHROPIC_BASE_URL from the environment, or Bifrost's Anthropic route when LLM_GATEWAY=bifrost.
- A run that does several workflows (three of five steps, or one of 24) needs a step limit above the chat's default 12: the set gives those runs --flow-max-steps (40).

Memory at the chat's start: no memory-on cell.

| cell | started | passed | turns | seconds |
|---|---|---|---|---|
| claude/memory-off | True | 4 | 4 | 34.71 |
| claude/memory-on | True | 4 | 4 | 130.48 |
| deepagents/memory-off | True | 4 | 4 | 33.32 |
| deepagents/memory-on | True | 4 | 4 | 112.86 |
| kimi/memory-off | True | 4 | 4 | 50.7 |
| kimi/memory-on | True | 4 | 4 | 133.32 |
| openai/memory-off | True | 4 | 4 | 54.66 |
| openai/memory-on | True | 4 | 4 | 154.39 |
| react-deep/memory-off | True | 4 | 4 | 54.88 |
| react-deep/memory-on | True | 4 | 4 | 136.44 |
| react/memory-off | True | 4 | 4 | 33.59 |
| react/memory-on | True | 4 | 4 | 137.44 |

Estimated tokens a request (chat turn 1 / 10 / last; long chat 1 / 10 / 30 / 60):

| cell | chat | long | long chat |
|---|---|---|---|
| claude/memory-off | None / None / None | None / None / None / None | not seen |
| claude/memory-on | None / None / None | None / None / None / None | not seen |
| deepagents/memory-off | None / None / None | None / None / None / None | not seen |
| deepagents/memory-on | None / None / None | None / None / None / None | not seen |
| kimi/memory-off | None / None / None | None / None / None / None | not seen |
| kimi/memory-on | None / None / None | None / None / None / None | not seen |
| openai/memory-off | None / None / None | None / None / None / None | not seen |
| openai/memory-on | None / None / None | None / None / None / None | not seen |
| react-deep/memory-off | None / None / None | None / None / None / None | not seen |
| react-deep/memory-on | None / None / None | None / None / None / None | not seen |
| react/memory-off | None / None / None | None / None / None / None | not seen |
| react/memory-on | None / None / None | None / None / None / None | not seen |

| need (memory) | passed | turns |
|---|---|---|
| schedule (off) | 6 | 6 |
| schedule (on) | 6 | 6 |
| schedule-moved (off) | 6 | 6 |
| schedule-moved (on) | 6 | 6 |
| schedule-once (off) | 6 | 6 |
| schedule-once (on) | 6 | 6 |
| schedules-shown (off) | 6 | 6 |
| schedules-shown (on) | 6 | 6 |

## missing

| family | scenario | cell | line | tools |
|---|---|---|---|---|
| (none) | | | | |

## what a user can ask that no tool answers

| cell | earlier chats or runs | status of other runs | an uploaded file |
|---|---|---|---|
| react/memory-on | read by ['memory_search'] | the user's other runs: no tool; memory on only | given through memory (h.add_document, then a run's document_ids) |
| react/memory-off | no tool of the inventory reads an earlier chat or run | the user's other runs: no tool; memory on only | no way to give a run an uploaded file: Agent.run takes only document_ids, and h.add_document writes to memory, which is off |
| react-deep/memory-on | read by ['memory_search'] | the user's other runs: no tool; memory on only | given through memory (h.add_document, then a run's document_ids) |
| react-deep/memory-off | no tool of the inventory reads an earlier chat or run | the user's other runs: no tool; memory on only | no way to give a run an uploaded file: Agent.run takes only document_ids, and h.add_document writes to memory, which is off |
| deepagents/memory-on | read by ['memory_search'] | the user's other runs: no tool; memory on only | given through memory (h.add_document, then a run's document_ids) |
| deepagents/memory-off | no tool of the inventory reads an earlier chat or run | the user's other runs: no tool; memory on only | no way to give a run an uploaded file: Agent.run takes only document_ids, and h.add_document writes to memory, which is off |
| openai/memory-on | read by ['memory_search'] | the user's other runs: no tool; memory on only | given through memory (h.add_document, then a run's document_ids) |
| openai/memory-off | no tool of the inventory reads an earlier chat or run | the user's other runs: no tool; memory on only | no way to give a run an uploaded file: Agent.run takes only document_ids, and h.add_document writes to memory, which is off |
