# free conversation: claude-haiku-5-5

Spend: $0.0000 (cap $0.6)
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
| react/memory-off | 0 | 83.0 | 187 | 5.52 | 5.16 |
| react-deep/memory-off | 0 | 82.3 | 187 | 5.52 | 5.16 |
| deepagents/memory-off | 0 | 10.0 | 142 | 5.52 | 6.22 |
| openai/memory-off | 0 | 12.0 | 142 | 5.52 | 6.22 |
| claude/memory-off | 0 | 78.0 | 187 | 5.52 | 5.17 |
| kimi/memory-off | 0 | 80.4 | 187 | 5.52 | 5.16 |

## What a deployment must know

- With a plain LLM_BASE_URL the harness does not route the Claude adapter by itself (the CLI speaks Anthropic's API, not OpenAI's): it follows ANTHROPIC_BASE_URL from the environment, or Bifrost's Anthropic route when LLM_GATEWAY=bifrost.
- A run that does several workflows (three of five steps, or one of 24) needs a step limit above the chat's default 12: the set gives those runs --flow-max-steps (40).

Memory at the chat's start: no memory-on cell.

| cell | started | passed | turns | seconds |
|---|---|---|---|---|
| claude/memory-off | False | 0 | 0 | 78.0 |
| deepagents/memory-off | True | 0 | 0 | 0.0 |
| kimi/memory-off | False | 0 | 0 | 80.4 |
| openai/memory-off | True | 0 | 0 | 0.0 |
| react-deep/memory-off | False | 0 | 0 | 82.3 |
| react/memory-off | False | 0 | 0 | 83.0 |

Estimated tokens a request (chat turn 1 / 10 / last; long chat 1 / 10 / 30 / 60):

| cell | chat | long | long chat |
|---|---|---|---|
| deepagents/memory-off | None / None / None | None / None / None / None | not seen |
| openai/memory-off | None / None / None | None / None / None / None | not seen |

| need (memory) | passed | turns |
|---|---|---|

## missing

| family | scenario | cell | line | tools |
|---|---|---|---|---|
| (none) | | | | |

## what a user can ask that no tool answers

| cell | earlier chats or runs | status of other runs | an uploaded file |
|---|---|---|---|
