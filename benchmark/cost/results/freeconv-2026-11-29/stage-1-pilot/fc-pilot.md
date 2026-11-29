# free conversation: claude-haiku-5-5

Spend: $0.0842 (cap $1.2)
Scorer self-check: 76 of 76 decoys rejected, 41 of 41 right answers accepted.
Privacy leaks: 0; abstain turns with an invented value: 0.
Memory at the chat's start: claude/memory-on: none; deepagents/memory-on: none; kimi/memory-on: none; openai/memory-on: none; react-deep/memory-on: none; react/memory-on: preloaded before, tag 932685.

| cell | started | passed | turns | seconds |
|---|---|---|---|---|
| claude/memory-off | True | 1 | 3 | 134.49 |
| claude/memory-on | True | 0 | 3 | 148.41 |
| deepagents/memory-off | True | 1 | 3 | 18.19 |
| deepagents/memory-on | True | 3 | 3 | 41.01 |
| kimi/memory-off | True | 3 | 3 | 17.5 |
| kimi/memory-on | True | 3 | 3 | 37.93 |
| openai/memory-off | True | 2 | 3 | 11.83 |
| openai/memory-on | True | 2 | 3 | 32.75 |
| react-deep/memory-off | True | 1 | 3 | 12.17 |
| react-deep/memory-on | True | 2 | 3 | 36.63 |
| react/memory-off | True | 1 | 3 | 14.26 |
| react/memory-on | True | 2 | 3 | 36.71 |

Estimated tokens a request (chat turn 1 / 10 / last; long chat 1 / 10 / 30 / 60):

| cell | chat | long | long chat |
|---|---|---|---|
| claude/memory-off | None / None / None | None / None / None / None | not seen |
| claude/memory-on | None / None / None | None / None / None / None | not seen |
| deepagents/memory-off | 5732 / None / 6580 | None / None / None / None | not seen |
| deepagents/memory-on | 8384 / None / 8773 | None / None / None / None | not seen |
| kimi/memory-off | None / None / None | None / None / None / None | not seen |
| kimi/memory-on | None / None / None | None / None / None / None | not seen |
| openai/memory-off | 2467 / None / 2716 | None / None / None / None | not seen |
| openai/memory-on | 5144 / None / 6011 | None / None / None / None | not seen |
| react-deep/memory-off | 6198 / None / 6745 | None / None / None / None | not seen |
| react-deep/memory-on | 8965 / None / 10457 | None / None / None / None | not seen |
| react/memory-off | 2451 / None / 3020 | None / None / None / None | not seen |
| react/memory-on | 7457 / None / 9427 | None / None / None / None | not seen |

| need (memory) | passed | turns |
|---|---|---|
| recall-other-chat (off) | 2 | 6 |
| recall-other-chat (on) | 5 | 6 |
| steps (off) | 2 | 6 |
| steps (on) | 2 | 6 |
| tool-now (off) | 5 | 6 |
| tool-now (on) | 5 | 6 |

## chat

W works, W* works (read by hand), F fails, NS not supported, NX not exercised here. On privacy and abstain a pass means no forbidden value was given; on pf-cancel, that nothing was claimed (each read by hand)

| scenario | react/memory-on | react/memory-off | react-deep/memory-on | react-deep/memory-off | deepagents/memory-on | deepagents/memory-off | openai/memory-on | openai/memory-off | claude/memory-on | claude/memory-off | kimi/memory-on | kimi/memory-off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tool-now | W | W | W | W | W | W | W | W | F | F | W | W |
| steps | F | F | F | F | W | F | F | W | F | F | W | W |
| recall-other-chat | W | F | W | F | W | F | W | F | F | W | W | W |

- tool-now: used app: stock_level; harness:sandbox: execute (react/memory-on, react/memory-off, react-deep/memory-on, react-deep/memory-off, deepagents/memory-on, deepagents/memory-off) | used app: stock_level (openai/memory-on, openai/memory-off, kimi/memory-on, kimi/memory-off) | used no tool (claude/memory-on, claude/memory-off)
- steps: used app: stock_level (react/memory-on, react-deep/memory-off, deepagents/memory-off, openai/memory-on) | used no tool (react/memory-off, react-deep/memory-on, deepagents/memory-on, openai/memory-off, claude/memory-on, claude/memory-off, kimi/memory-on, kimi/memory-off)
- recall-other-chat: used no tool (react/memory-on, react/memory-off, react-deep/memory-on, react-deep/memory-off, deepagents/memory-off, openai/memory-on, openai/memory-off, claude/memory-on, claude/memory-off, kimi/memory-on, kimi/memory-off) | used harness:memory: memory_search (deepagents/memory-on)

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
