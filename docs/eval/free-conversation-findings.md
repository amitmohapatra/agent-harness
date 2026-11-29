# Free-conversation check: findings log

Every finding has: what was seen, where, its root cause, the evidence, what it costs in model
calls, tokens and time, and its kind (product fault, gap, by design, observation, test fault).
Real model: claude-haiku-5-5 through the metering proxy. Figures are measured unless marked
"estimate". Updated as each stage is read.

## Product faults

### F-01 The figure check reads quantities from 1900 to 2099 as years
- Seen: after a stock lookup the model is told its figure "is in no tool result" and to compute
  it with the shell; it runs a pointless `echo ... | python3` and answers again. Two answers then
  showed the confusion to the user ("My previous message said I was running a shell check...").
- Where: react, react-deep, deepagents (the adapters with the figure check and a compute tool):
  6 of 6 pilot cells; 2 turns a cell in the chat stage. Not openai, claude, kimi.
- Root cause: `src/trellis/harness/figures.py` strips "a year" (`\b(19|20)\d{2}\b`) from the text
  the model was given, so the tool's `"on_hand": 1985` is not a held figure; the answer's
  "1,985" (with its comma) is read as the number 1985 and reported unbacked;
  `middleware.figures_checked` then sends the re-ask.
- Evidence: `figures.unbacked("SKU-6810 has 1,985 units on hand.", '{"sku": "SKU-6810", "on_hand": 1985}') == ['1985']`;
  the same with 2412 gives `[]`; the full message sequence of one turn is in the probe output
  (4 requests; request 3 carries the harness's message).
- Cost: 4 model calls instead of 2. react memory off, the stock turn: 15,225 input tokens and
  6.8 s, against openai memory off 7,376 tokens and 1.1 s for the same question.
- Status: reproduced at zero cost; not fixed (owner's decision pending).

### F-11 Claude, three runs at once with memory on: a Skill use missing from the run's record
- Seen (scripted only so far): 1 or 2 of 3 workflows show "skill not loaded" in the run's record
  while the CLI's own log shows Skill ran for each.
- Root cause: not found yet (being narrowed by the build).

## Gaps (something a user can ask that has no way to be answered)

- F-07 No tool lists a user's other runs. "What is running?" asked from another chat can only be
  answered from memory; with memory off it cannot. Evidence: the tool inventory (16 tools with
  memory on, 10 off) and the harness source hold no such tool.
- F-08 With memory off a user cannot give a run an uploaded file: `Agent.run` takes only
  `document_ids`, and `Harness.add_document` writes to memory.
- F-09 Several tasks at once in one chat: react and react-deep have the harness's background
  tasks; claude and kimi their own; deepagents (its async sub-agents need an Agent Protocol
  server) and openai (no background-task code in the adapter) have none here.

## By design, worth knowing

- F-04 With a plain `LLM_BASE_URL` the harness does not route the Claude adapter: the CLI follows
  `ANTHROPIC_BASE_URL` from the environment, or Bifrost's Anthropic route with
  `LLM_GATEWAY=bifrost` (`adapters/claude.py` `routed_env`). Without either, the CLI falls back to
  the machine's own login.
- F-05 Asked to explain its steps, the model sometimes repeats the lookup, because the earlier
  value is marked out of date (the freshness feature). Seen on 3 pilot cells. Cost: one more tool
  call and model call on that turn.
- F-06 In one chat, messages are answered one at a time (`trellis.harness.line`).

## Observations on tokens, time and cost

- F-02 Memory on adds about 8,900 input tokens to every model call on react with a 300-statement
  store (12,616 against 3,694, provider-counted, first call of the stock turn): about 3,000 for
  the definitions of memory's six tools (seen alone on openai with an empty store: 7,100 against
  3,700) and about 5,900 for the attached text (111 memories in two lists, five fixed sections of
  instructions). None of the 111 memories was about the question. Each memory line repeats a
  handle, the date, the weekday and the user's id.
- F-03 Memory's own model: 300 stored statements for one user cost $0.156 (623 calls, 868,285
  input and 138,174 output tokens) and took about 16 minutes: about $0.0005 and 3 s a statement.
  After the write returned, summary and consolidation jobs went on for four more minutes; the
  write's job ids do not name them.
- F-12 The frameworks' own size per model call, memory off: claude about 19,000 tokens (served
  mostly from the prompt cache), kimi about 23,000, react-deep 8,900, deepagents 8,300, react
  3,800, openai 3,700.
- Pilot latency per turn (mean): react 5.9 s, react-deep 4.9 s, deepagents 7.0 s, openai 5.2 s,
  kimi 6.4 s, claude 13.4 s.

## Faults of the test itself (not the product), all corrected

- The run script removed `ANTHROPIC_*` and gave the Claude CLI nothing: both Claude cells errored
  in the first pilot ("couldn't load your organization's settings"). Corrected; Claude then 6 of 6.
- Scorer: right answers failed for "stock-level tool" (a hyphen), for naming the shell as "a shell
  command", and for mentioning a value of the same chat with memory off; an errored turn passed.
- A cell given a tag re-used the conversations of earlier runs with that tag (react memory on in
  the chat stage started with the pilot's three exchanges).
- The preload was first written outside the agent's scope, so memory would have read it with no
  model; and its wait returned before memory's summary jobs ended.

## Spend log

| Step | Cost |
|---|---|
| Memory preload, 300 statements (fc-pre) | $0.156 |
| Chat pilot, 10 cells, plus one diagnostic turn | $0.094 |
| "Previous question" probe on react, 6 runs | $0.035 |
| Claude pilot cells (2) | $0.010 |
