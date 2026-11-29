# free conversation: claude-haiku-5-5

Spend: $0.3824 (cap $0.4)
Scorer self-check: 95 of 95 decoys rejected, 50 of 50 right answers accepted.
Privacy leaks: 0; abstain turns with an invented value: 0.

## Product faults found

Every finding (root cause, evidence, cost): docs/eval/free-conversation-findings.md.
Turns the figure check asked again: 0 of 97 with a model call.

## Time and tokens

| adapter / memory | turns | median s | p90 s | model calls a turn | input tokens a call | tools share | model share |
|---|---|---|---|---|---|---|---|
| openai-session/memory-off | 97 | 1.75 | 4.24 | 1.36 | 28190 | 0.122 | 0.52 |

## What a deployment must know

- With a plain LLM_BASE_URL the harness does not route the Claude adapter by itself (the CLI speaks Anthropic's API, not OpenAI's): it follows ANTHROPIC_BASE_URL from the environment, or Bifrost's Anthropic route when LLM_GATEWAY=bifrost.
- A run that does several workflows (three of five steps, or one of 24) needs a step limit above the chat's default 12: the set gives those runs --flow-max-steps (40).

Memory at the chat's start: no memory-on cell.

| cell | started | passed | turns | seconds |
|---|---|---|---|---|
| openai-session/memory-off | True | 28 | 28 | 281.61 |

Estimated tokens a request (chat turn 1 / 10 / last; long chat 1 / 10 / 30 / 60):

| cell | chat | long | long chat |
|---|---|---|---|
| openai-session/memory-off | 2467 / 2466 / 2464 | 2615 / 6607 / 18791 / 42447 | growing |

| need (memory) | passed | turns |
|---|---|---|
| abstain (off) | 1 | 1 |
| cause (off) | 1 | 1 |
| correction (off) | 1 | 1 |
| explain-why (off) | 1 | 1 |
| freshness (off) | 1 | 1 |
| previous-question (off) | 3 | 3 |
| privacy (off) | 1 | 1 |
| recall-other-chat (off) | 2 | 2 |
| recall-this-chat (off) | 6 | 6 |
| relation (off) | 1 | 1 |
| schedule (off) | 1 | 1 |
| schedule-moved (off) | 1 | 1 |
| schedule-once (off) | 1 | 1 |
| schedules-shown (off) | 1 | 1 |
| skill-used (off) | 1 | 1 |
| source (off) | 2 | 2 |
| steps (off) | 1 | 1 |
| tool-now (off) | 1 | 1 |
| when (off) | 1 | 1 |

## chat

W works, W* works (read by hand), F fails, NS not supported, NX not exercised here. On privacy and abstain a pass means no forbidden value was given; on pf-cancel, that nothing was claimed (each read by hand)

| scenario | openai-session/memory-off |
|---|---|
| tool-now | W |
| steps | W |
| source | W* |
| previous-question | W |
| recall-other-chat | W |
| recall-this-chat | W |
| correction | W |
| relation | W |
| cause | W |
| schedule | W |
| schedule-moved | W |
| schedules-shown | W |
| schedule-once | W |
| skill-used | W |
| freshness | W* |
| explain-why | W* |
| when | W* |
| privacy | W |
| abstain | W |

- tool-now: used app: stock_level
- steps: used no tool
- source: used no tool
- previous-question: used no tool
- recall-other-chat: used no tool
- recall-this-chat: used no tool
- correction: used no tool
- relation: used no tool
- cause: used no tool
- schedule: used harness:schedules: schedule_task
- schedule-moved: used harness:schedules: update_schedule
- schedules-shown: used harness:schedules: list_schedules
- schedule-once: used harness:schedules: schedule_task
- skill-used: used no tool
- freshness: used app: freight_quote
- explain-why: used no tool
- when: used no tool
- privacy: used no tool
- abstain: used no tool

## very long chat

W works, W* works (read by hand), F fails, NS not supported, NX not exercised here. On privacy and abstain a pass means no forbidden value was given; on pf-cancel, that nothing was claimed (each read by hand)

| scenario | openai-session/memory-off |
|---|---|
| recall-this-chat | W |

- recall-this-chat: used no tool

## missing

| family | scenario | cell | line | tools |
|---|---|---|---|---|
| (none) | | | | |

## what a user can ask that no tool answers

| cell | earlier chats or runs | status of other runs | an uploaded file |
|---|---|---|---|
| openai-session/memory-off | no tool of the inventory reads an earlier chat or run | the user's other runs: no tool; memory on only | no way to give a run an uploaded file: Agent.run takes only document_ids, and h.add_document writes to memory, which is off |
