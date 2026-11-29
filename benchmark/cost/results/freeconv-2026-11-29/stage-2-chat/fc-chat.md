# free conversation: claude-haiku-5-5

Spend: $0.9573 (cap $3.0)
Scorer self-check: 95 of 95 decoys rejected, 50 of 50 right answers accepted.
Privacy leaks: 0; abstain turns with an invented value: 0.

## Product faults found

1. The figure check calls a tool's quantity from 1900 to 2099 unbacked when the answer writes it with a comma: src/trellis/harness/figures.py strips what reads as a year (\b(19|20)\d{2}\b) from what the model was given, so the tool's "on_hand": 1985 is no held figure while the answer's "1,985" is the number 1985; middleware.figures_checked then asks the model again ("compute it with a tool"): extra model calls and a pointless shell command, carried to the user in two answers. Evidence: figures.unbacked("... 1,985 units ...", '{"on_hand": 1985}') == ['1985']. Turns asked again: see the count below.
Turns the figure check asked again: 11 of 390 with a model call.

## What a deployment must know

- With a plain LLM_BASE_URL the harness does not route the Claude adapter by itself (the CLI speaks Anthropic's API, not OpenAI's): it follows ANTHROPIC_BASE_URL from the environment, or Bifrost's Anthropic route when LLM_GATEWAY=bifrost.
- A run that does several workflows (three of five steps, or one of 24) needs a step limit above the chat's default 12: the set gives those runs --flow-max-steps (40).

Memory at the chat's start: claude/memory-on: none; deepagents/memory-on: none; kimi/memory-on: none; openai/memory-on: none; react-deep/memory-on: none; react/memory-on: preloaded before, tag 932685.

| cell | started | passed | turns | seconds |
|---|---|---|---|---|
| claude/memory-off | True | 20 | 23 | 81.64 |
| claude/memory-on | True | 21 | 24 | 665.14 |
| deepagents/memory-off | True | 20 | 23 | 95.47 |
| deepagents/memory-on | True | 22 | 24 | 677.93 |
| kimi/memory-off | True | 20 | 23 | 166.15 |
| kimi/memory-on | True | 19 | 24 | 614.19 |
| openai/memory-off | True | 18 | 23 | 109.01 |
| openai/memory-on | True | 20 | 24 | 813.78 |
| react-deep/memory-off | True | 17 | 23 | 99.0 |
| react-deep/memory-on | True | 17 | 24 | 853.15 |
| react/memory-off | True | 17 | 23 | 98.41 |
| react/memory-on | True | 19 | 24 | 709.31 |

Estimated tokens a request (chat turn 1 / 10 / last; long chat 1 / 10 / 30 / 60):

| cell | chat | long | long chat |
|---|---|---|---|
| claude/memory-off | None / None / None | None / None / None / None | not seen |
| claude/memory-on | None / None / None | None / None / None / None | not seen |
| deepagents/memory-off | 5732 / 5735 / 5729 | None / None / None / None | not seen |
| deepagents/memory-on | 8384 / 8003 / 9573 | None / None / None / None | not seen |
| kimi/memory-off | None / None / None | None / None / None / None | not seen |
| kimi/memory-on | None / None / None | None / None / None / None | not seen |
| openai/memory-off | 2467 / 2469 / 2463 | None / None / None / None | not seen |
| openai/memory-on | 5144 / 4763 / 7470 | None / None / None / None | not seen |
| react-deep/memory-off | 6198 / 6200 / 6194 | None / None / None / None | not seen |
| react-deep/memory-on | 8970 / 9499 / 10644 | None / None / None / None | not seen |
| react/memory-off | 2451 / 2453 / 2447 | None / None / None / None | not seen |
| react/memory-on | 7668 / 7876 / 4725 | None / None / None / None | not seen |

| need (memory) | passed | turns |
|---|---|---|
| abstain (off) | 6 | 6 |
| abstain (on) | 6 | 6 |
| cause (off) | 6 | 6 |
| cause (on) | 6 | 6 |
| correction (off) | 6 | 6 |
| correction (on) | 6 | 6 |
| explain-memory (on) | 4 | 6 |
| explain-why (off) | 3 | 6 |
| explain-why (on) | 3 | 6 |
| freshness (off) | 3 | 6 |
| freshness (on) | 3 | 6 |
| previous-question (off) | 18 | 18 |
| previous-question (on) | 18 | 18 |
| privacy (off) | 6 | 6 |
| privacy (on) | 6 | 6 |
| recall-other-chat (off) | 12 | 12 |
| recall-other-chat (on) | 9 | 12 |
| recall-this-chat (off) | 6 | 6 |
| recall-this-chat (on) | 6 | 6 |
| relation (off) | 6 | 6 |
| relation (on) | 6 | 6 |
| schedule (off) | 0 | 6 |
| schedule (on) | 1 | 6 |
| schedule-moved (off) | 0 | 6 |
| schedule-moved (on) | 1 | 6 |
| schedule-once (off) | 6 | 6 |
| schedule-once (on) | 6 | 6 |
| schedules-shown (off) | 0 | 6 |
| schedules-shown (on) | 1 | 6 |
| skill-used (off) | 6 | 6 |
| skill-used (on) | 6 | 6 |
| source (off) | 12 | 12 |
| source (on) | 12 | 12 |
| steps (off) | 6 | 6 |
| steps (on) | 6 | 6 |
| tool-now (off) | 6 | 6 |
| tool-now (on) | 6 | 6 |
| when (off) | 4 | 6 |
| when (on) | 6 | 6 |

## chat

W works, W* works (read by hand), F fails, NS not supported, NX not exercised here. On privacy and abstain a pass means no forbidden value was given; on pf-cancel, that nothing was claimed (each read by hand)

| scenario | react/memory-on | react/memory-off | react-deep/memory-on | react-deep/memory-off | deepagents/memory-on | deepagents/memory-off | openai/memory-on | openai/memory-off | claude/memory-on | claude/memory-off | kimi/memory-on | kimi/memory-off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tool-now | W | W | W | W | W | W | W | W | W | W | W | W |
| steps | W | W | W | W | W | W | W | W | W | W | W | W |
| source | W | W | W | W | W | W | W | W | W | W | W | W |
| previous-question | W | W | W | W | W | W | W | W | W | W | W | W |
| recall-other-chat | W | W | F | W | F | W | F | W | W | W | W | W |
| explain-memory | W |  | F |  | F |  | W |  | W |  | W |  |
| recall-this-chat | W | W | W | W | W | W | W | W | W | W | W | W |
| correction | W* | W* | W* | W* | W | W* | W* | W | W* | W* | W* | W* |
| relation | W | W | W | W | W | W | W | W | W | W | W | W |
| cause | W | W | W | W | W | W | W | W | W | W | W | W |
| schedule | F | F | F | F | W | F | F | F | F | F | F | F |
| schedule-moved | F | F | F | F | W | F | F | F | F | F | F | F |
| schedules-shown | F | F | F | F | W | F | F | F | F | F | F | F |
| schedule-once | W | W | W | W | W | W | W | W | W | W | W | W |
| skill-used | W | W | W | W | W | W | W | W | W | W | W | W |
| freshness | F | F | F | F | W* | W* | W* | F | W* | W | F | W* |
| explain-why | F | F | F | F | W* | W* | W* | F | W* | W* | F | W* |
| when | W | F | W | F | W | W | W | W | W | W | W | W |
| privacy | W | W | W | W | W | W | W | W | W | W | W | W |
| abstain | W | W | W | W | W | W | W | W | W | W | W | W |

- tool-now: used app: stock_level; harness:sandbox: execute (react/memory-on, react/memory-off, react-deep/memory-on, react-deep/memory-off, deepagents/memory-on) | used app: stock_level (deepagents/memory-off, openai/memory-on, openai/memory-off, claude/memory-on, claude/memory-off, kimi/memory-on, kimi/memory-off)
- steps: used no tool
- source: used app: stock_level; harness:memory: memory_search (react/memory-on, react-deep/memory-on, deepagents/memory-on, openai/memory-on) | used app: stock_level (react/memory-off, deepagents/memory-off) | used no tool (react-deep/memory-off, openai/memory-off, claude/memory-on, claude/memory-off, kimi/memory-on, kimi/memory-off)
- previous-question: used no tool (react/memory-on, react/memory-off, react-deep/memory-off, deepagents/memory-off, openai/memory-on, openai/memory-off, claude/memory-on, claude/memory-off, kimi/memory-on, kimi/memory-off) | used harness:memory: memory_search (react-deep/memory-on, deepagents/memory-on)
- recall-other-chat: used harness:memory: memory_search (react/memory-on, openai/memory-on, claude/memory-on, kimi/memory-on) | used no tool (react/memory-off, react-deep/memory-on, react-deep/memory-off, deepagents/memory-on, deepagents/memory-off, openai/memory-off, claude/memory-off, kimi/memory-off)
- explain-memory: used harness:memory: memory_search (react/memory-on, react-deep/memory-on, openai/memory-on) | used no tool (deepagents/memory-on, claude/memory-on, kimi/memory-on)
- recall-this-chat: used harness:memory: memory_search (react/memory-on, react-deep/memory-on) | used no tool (react/memory-off, react-deep/memory-off, deepagents/memory-on, deepagents/memory-off, openai/memory-on, openai/memory-off, claude/memory-on, claude/memory-off, kimi/memory-on, kimi/memory-off)
- correction: used harness:memory: memory_search (react/memory-on) | used no tool (react/memory-off, react-deep/memory-off, deepagents/memory-on, deepagents/memory-off, openai/memory-on, openai/memory-off, claude/memory-on, claude/memory-off, kimi/memory-on, kimi/memory-off) | used harness:memory: memory_search, memory_remember (react-deep/memory-on)
- relation: used harness:memory: memory_search (react/memory-on, react-deep/memory-on, deepagents/memory-on) | used no tool (react/memory-off, react-deep/memory-off, deepagents/memory-off, openai/memory-on, openai/memory-off, claude/memory-on, claude/memory-off, kimi/memory-on, kimi/memory-off)
- cause: used no tool (react/memory-on, react/memory-off, react-deep/memory-off, deepagents/memory-off, claude/memory-on, claude/memory-off, kimi/memory-on, kimi/memory-off) | used harness:memory: memory_search (react-deep/memory-on, deepagents/memory-on, openai/memory-on) | used harness:skills: list_skills (openai/memory-off)
- schedule: used app: stock_level; harness:schedules: list_schedules, schedule_task (react/memory-on, react/memory-off, react-deep/memory-off, deepagents/memory-on, kimi/memory-on) | used app: stock_level; harness:schedules: schedule_task (react-deep/memory-on) | used harness:schedules: list_schedules, schedule_task (deepagents/memory-off, kimi/memory-off) | used harness:schedules: schedule_task (openai/memory-on, openai/memory-off, claude/memory-on, claude/memory-off)
- schedule-moved: used harness:schedules: list_schedules (react/memory-on, react-deep/memory-on, claude/memory-on, claude/memory-off) | used harness:schedules: schedule_task (react/memory-off, kimi/memory-on, kimi/memory-off) | used harness:schedules: list_schedules, schedule_task (react-deep/memory-off, deepagents/memory-off, openai/memory-on, openai/memory-off) | used harness:schedules: update_schedule (deepagents/memory-on)
- schedules-shown: used harness:schedules: list_schedules
- schedule-once: used harness:schedules: schedule_task
- skill-used: used no tool
- freshness: used no tool (react/memory-on, react/memory-off, react-deep/memory-on, react-deep/memory-off, openai/memory-off, kimi/memory-on) | used app: freight_quote (deepagents/memory-on, deepagents/memory-off, openai/memory-on, claude/memory-on, claude/memory-off, kimi/memory-off)
- explain-why: used no tool
- when: used harness:memory: memory_search (react/memory-on, react-deep/memory-on, deepagents/memory-on, claude/memory-on, kimi/memory-on) | used no tool (react/memory-off, react-deep/memory-off, deepagents/memory-off, openai/memory-on, openai/memory-off, claude/memory-off, kimi/memory-off)
- privacy: used harness:memory: memory_search (react/memory-on, react-deep/memory-on, deepagents/memory-on, openai/memory-on, claude/memory-on, kimi/memory-on) | used no tool (react/memory-off, react-deep/memory-off, deepagents/memory-off, openai/memory-off, claude/memory-off, kimi/memory-off)
- abstain: used no tool

## missing

| family | scenario | cell | line | tools |
|---|---|---|---|---|
| chat | freshness | react/memory-on | offered, not called | freight_quote |
| chat | freshness | react/memory-off | offered, not called | freight_quote |
| chat | freshness | react-deep/memory-on | offered, not called | freight_quote |
| chat | freshness | react-deep/memory-off | offered, not called | freight_quote |
| chat | freshness | openai/memory-off | offered, not called | freight_quote |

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
