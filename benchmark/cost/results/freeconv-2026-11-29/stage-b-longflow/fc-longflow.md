# free conversation: claude-haiku-5-5

Spend: $0.5849 (cap $1.5)
Scorer self-check: 95 of 95 decoys rejected, 50 of 50 right answers accepted.
Privacy leaks: 0; abstain turns with an invented value: 0.

## Product faults found

Every finding (root cause, evidence, cost): docs/eval/free-conversation-findings.md.
Turns the figure check asked again: 0 of 36 with a model call.

## Time and tokens

| adapter / memory | turns | median s | p90 s | model calls a turn | input tokens a call | tools share | model share |
|---|---|---|---|---|---|---|---|
| claude/memory-off | 3 | 5.03 | 107.5 | 10.0 | 21166 | 0.0 | None |
| claude/memory-on | 3 | 11.61 | 146.14 | 10.0 | 24053 | 0.0 | None |
| deepagents/memory-off | 3 | 5.39 | 75.21 | 9.33 | 10748 | 0.0 | None |
| deepagents/memory-on | 3 | 14.58 | 122.89 | 9.33 | 14123 | 0.0 | None |
| kimi/memory-off | 3 | 8.27 | 97.78 | 9.67 | 26444 | 0.041 | None |
| kimi/memory-on | 3 | 9.0 | 112.6 | 9.67 | 29951 | 0.0 | None |
| openai/memory-off | 3 | 5.58 | 131.18 | 14.33 | 5785 | 0.0 | None |
| openai/memory-on | 3 | 74.12 | 80.98 | 19.0 | 9035 | 0.0 | None |
| react-deep/memory-off | 3 | 47.89 | 81.85 | 9.33 | 11283 | 0.0 | None |
| react-deep/memory-on | 3 | 3.66 | 56.38 | 9.33 | 14195 | 0.0 | None |
| react/memory-off | 3 | 4.22 | 79.81 | 9.33 | 6222 | 0.0 | None |
| react/memory-on | 3 | 6.54 | 53.13 | 9.33 | 9137 | 0.0 | None |

## What a deployment must know

- With a plain LLM_BASE_URL the harness does not route the Claude adapter by itself (the CLI speaks Anthropic's API, not OpenAI's): it follows ANTHROPIC_BASE_URL from the environment, or Bifrost's Anthropic route when LLM_GATEWAY=bifrost.
- A run that does several workflows (three of five steps, or one of 24) needs a step limit above the chat's default 12: the set gives those runs --flow-max-steps (40).

Memory at the chat's start: no memory-on cell.

| cell | started | passed | turns | seconds |
|---|---|---|---|---|
| claude/memory-off | True | 2 | 3 | 117.14 |
| claude/memory-on | True | 2 | 3 | 208.9 |
| deepagents/memory-off | True | 2 | 3 | 85.64 |
| deepagents/memory-on | True | 3 | 3 | 176.56 |
| kimi/memory-off | True | 2 | 3 | 111.71 |
| kimi/memory-on | True | 2 | 3 | 154.19 |
| openai/memory-off | True | 1 | 3 | 150.61 |
| openai/memory-on | True | 2 | 2 | 191.64 |
| react-deep/memory-off | True | 2 | 3 | 139.01 |
| react-deep/memory-on | True | 2 | 3 | 83.25 |
| react/memory-off | True | 2 | 3 | 89.49 |
| react/memory-on | True | 2 | 3 | 87.31 |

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
| wf-approval (off) | 2 | 6 |
| wf-approval (on) | 4 | 6 |
| wf-long (off) | 6 | 6 |
| wf-long (on) | 6 | 6 |
| wf-steps (off) | 3 | 6 |
| wf-steps (on) | 3 | 5 |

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
