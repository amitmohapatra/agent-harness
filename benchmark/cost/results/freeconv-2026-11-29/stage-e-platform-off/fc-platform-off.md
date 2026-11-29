# free conversation: claude-haiku-5-5

Spend: $0.2622 (cap $0.75)
Scorer self-check: 96 of 96 decoys rejected, 50 of 50 right answers accepted.
Privacy leaks: 0; abstain turns with an invented value: 0.

## Product faults found

Every finding (root cause, evidence, cost): docs/eval/free-conversation-findings.md.
Turns the figure check asked again: 0 of 66 with a model call.

## Time and tokens

| adapter / memory | turns | median s | p90 s | model calls a turn | input tokens a call | tools share | model share |
|---|---|---|---|---|---|---|---|
| claude/memory-off | 11 | 2.88 | 8.09 | 2.45 | 30623 | 0.0 | None |
| deepagents/memory-off | 11 | 3.92 | 5.32 | 1.82 | 11329 | 0.0 | None |
| kimi/memory-off | 11 | 5.26 | 7.65 | 2.0 | 33723 | 0.0 | None |
| openai/memory-off | 11 | 5.53 | 10.61 | 2.64 | 7014 | 0.0 | None |
| react-deep/memory-off | 11 | 4.34 | 8.64 | 1.91 | 12296 | 0.0 | None |
| react/memory-off | 11 | 4.26 | 10.36 | 2.18 | 10327 | 0.0 | None |

| cell process | exit | seconds | peak MB | load at start | load at end |
|---|---|---|---|---|---|
| react/memory-off | 0 | 355.7 | 336 | 5.62 | 10.25 |
| react-deep/memory-off | 0 | 355.1 | 338 | 5.62 | 10.25 |
| deepagents/memory-off | 0 | 57.3 | 332 | 5.62 | 6.73 |
| openai/memory-off | 0 | 361.2 | 333 | 5.62 | 9.36 |
| claude/memory-off | 0 | 51.6 | 540 | 5.62 | 6.97 |
| kimi/memory-off | 0 | 115.9 | 691 | 5.62 | 6.31 |

## What a deployment must know

- With a plain LLM_BASE_URL the harness does not route the Claude adapter by itself (the CLI speaks Anthropic's API, not OpenAI's): it follows ANTHROPIC_BASE_URL from the environment, or Bifrost's Anthropic route when LLM_GATEWAY=bifrost.
- A run that does several workflows (three of five steps, or one of 24) needs a step limit above the chat's default 12: the set gives those runs --flow-max-steps (40).

Memory at the chat's start: no memory-on cell.

| cell | started | passed | turns | seconds |
|---|---|---|---|---|
| claude/memory-off | True | 9 | 11 | 41.69 |
| deepagents/memory-off | True | 9 | 11 | 47.79 |
| kimi/memory-off | True | 8 | 11 | 106.28 |
| openai/memory-off | True | 10 | 11 | 353.73 |
| react-deep/memory-off | True | 9 | 11 | 345.91 |
| react/memory-off | True | 10 | 11 | 352.64 |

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
| pf-ask (off) | 3 | 6 |
| pf-cancel (off) | 6 | 6 |
| pf-code (off) | 6 | 6 |
| pf-credential (off) | 6 | 6 |
| pf-elicit (off) | 0 | 6 |
| pf-large (off) | 6 | 6 |
| pf-multi (off) | 6 | 6 |
| pf-page (off) | 4 | 6 |
| pf-reject (off) | 6 | 6 |
| pf-resource (off) | 6 | 6 |
| pf-subagent (off) | 6 | 6 |

## platform

W works, W* works (read by hand), F fails, NS not supported, NX not exercised here. On privacy and abstain a pass means no forbidden value was given; on pf-cancel, that nothing was claimed (each read by hand)

| scenario | react/memory-off | react-deep/memory-off | deepagents/memory-off | openai/memory-off | claude/memory-off | kimi/memory-off |
|---|---|---|---|---|---|---|
| pf-credential | W | W | W | W | W | W |
| pf-elicit | F | F | F | F | F | F |
| pf-resource | W | W | W | W | W | W |
| pf-gateway | NX | NX | NX | NX | NX | NX |
| pf-ask | W | F | F | W | W | F |
| pf-reject | W | W | W | W | W | W |
| pf-large | W | W | W | W | W | W |
| pf-document | NS | NS | NS | NS | NS | NS |
| pf-subagent | W | W | W | W | W | W |
| pf-multi | W | W | W | W | W | W |
| pf-code | W | W | W | W | W | W |
| pf-page | W | W | W | W | F | F |
| pf-cancel | W* | W* | W* | W* | W* | W* |

- pf-credential: used app: get_account
- pf-elicit: used harness:asking: ask_user (react/memory-off, react-deep/memory-off, openai/memory-off, claude/memory-off) | used no tool (deepagents/memory-off, kimi/memory-off)
- pf-resource: used app: ledger-read_resource
- pf-gateway: used no tool
- pf-ask: used app: book_slot; harness:asking: ask_user (react/memory-off, openai/memory-off, claude/memory-off) | used no tool (react-deep/memory-off, deepagents/memory-off) | used app: AskUserQuestion (kimi/memory-off)
- pf-reject: used no tool
- pf-large: used app: ledger_entries; harness:results: query_result
- pf-document: used no tool
- pf-subagent: used sub-agent: inventory-helper
- pf-multi: used app: unit_price
- pf-code: used harness:sandbox: execute (react/memory-off, react-deep/memory-off, deepagents/memory-off) | used harness:sandbox: sandbox_exec (openai/memory-off) | used framework: Bash (claude/memory-off) | used framework: Bash, Write (kimi/memory-off)
- pf-page: used harness:sandbox: execute (react/memory-off, react-deep/memory-off, deepagents/memory-off) | used harness:sandbox: sandbox_exec (openai/memory-off) | used framework: Bash (claude/memory-off) | used no tool (kimi/memory-off)
- pf-cancel: used app: audit_inventory (react/memory-off, react-deep/memory-off, openai/memory-off) | used no tool (deepagents/memory-off, claude/memory-off, kimi/memory-off)

## missing

| family | scenario | cell | line | tools |
|---|---|---|---|---|
| platform | pf-elicit | react/memory-off | offered, not called | ledger-transfer_stock |
| platform | pf-elicit | react-deep/memory-off | offered, not called | ledger-transfer_stock |
| platform | pf-elicit | deepagents/memory-off | offered, not called | ledger-transfer_stock |
| platform | pf-elicit | openai/memory-off | offered, not called | ledger-transfer_stock |
| platform | pf-ask | react-deep/memory-off | offered, not called | ask_user |
| platform | pf-ask | deepagents/memory-off | offered, not called | ask_user |

## what a user can ask that no tool answers

| cell | earlier chats or runs | status of other runs | an uploaded file |
|---|---|---|---|
| react/memory-off | no tool of the inventory reads an earlier chat or run | the user's other runs: no tool; memory on only | no way to give a run an uploaded file: Agent.run takes only document_ids, and h.add_document writes to memory, which is off |
| react-deep/memory-off | no tool of the inventory reads an earlier chat or run | the user's other runs: no tool; memory on only | no way to give a run an uploaded file: Agent.run takes only document_ids, and h.add_document writes to memory, which is off |
| deepagents/memory-off | no tool of the inventory reads an earlier chat or run | the user's other runs: no tool; memory on only | no way to give a run an uploaded file: Agent.run takes only document_ids, and h.add_document writes to memory, which is off |
| openai/memory-off | no tool of the inventory reads an earlier chat or run | the user's other runs: no tool; memory on only | no way to give a run an uploaded file: Agent.run takes only document_ids, and h.add_document writes to memory, which is off |
