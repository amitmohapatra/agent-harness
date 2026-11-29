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

### F-11 The run's record of framework tools spans only the last attempt (scripted)
- Seen by the build: with three Claude runs at once, a Skill use was missing from 1 or 2 runs'
  records. The crash was a fault of the scripted stand-in (fixed in the set); what it showed about
  the product: `run.used` keeps only the last attempt's framework tools when a CLI process
  crashes and the run is retried, though the resumed session holds the earlier ones.
- Kind: observation on how the run record spans attempts.

### F-14 Memory off: a chat keeps only its last 10 turns, whatever its size
- Seen (chat stage, real model): 14 to 20 turns after a freight quote and a stock lookup, the
  model said "I haven't sent a freight quote in this conversation" and "I don't see any earlier
  request for SKU-6810's stock level in this conversation".
- Where: react, react-deep and openai with memory off (and with memory on whenever memory's
  context did not arrive, F-15). Not deepagents, claude, kimi: they keep their own history.
- Root cause: where no framework thread keeps the chat, the harness replays it from the run
  store, at most `EARLIER_RUNS = 10` earlier turns (`src/trellis/harness/conversation.py:61`,
  used by `Agent.recalled`). The limit is a count of turns, not a size: the request was about
  6,600 tokens when the turns were dropped.
- Evidence: the request log of react memory off: the user messages in a request rise to 11 by
  turn 15 and stay 11; the freight question of turn 8 is gone from turn 19 on.
- Cost: wrong answers about the chat's own past (freshness, "why did you check again", "on what
  date did I ask"): 3 of 6 memory-off cells, each of those turns.
- Kind: product limit (by ADR 0005's design, with a count nobody chose for long chats).

### F-15 Memory under six chats at once: its reads miss their deadline, and turns run without it
- Seen (chat stage): with memory on a turn took a median 12.3 to 13.8 s on every adapter, against
  1.9 to 4.6 s with memory off; memory attached under 300 tokens on 10 to 23 of 33 turns a cell;
  a code said in an earlier chat was not recalled on 3 of 6 memory-on cells (react-deep,
  deepagents, openai).
- Root cause: the memory service's own log for the 16 minutes of the stage holds 339
  `request.deadline_exceeded` (on `/v1/context` at its 5 s budget, `/v1/messages` and
  `/v1/verify` at 15 s), 15 `ratelimit.cache_unavailable` and 4 `db.lock_queue_wait_exceeded`;
  the harness's circuit to memory opened ("memory service circuit open after 6 failed calls":
  58 to 102 log lines on react-deep and openai, 9 on kimi). A turn whose context call fails runs
  with no memory context (`agent.py` about line 1545: `memory_unavailable`), on the last 10 turns
  of the run store (F-14).
- Caveat: one memory service process with four worker slots, its model on, on a 4-CPU machine
  that also ran six agent processes. Which part saturates (the model calls of its write path, the
  encoder, the database locks) is not established.
- Kind: capacity finding in this stack; the two product parts are F-14 and F-16.

### F-16 When memory's context fails outright, the model is not told
- Seen: on the failed recall turns the model's memory block held only the skill list: no
  memories, no instructions, no line saying memory could not be read. Three cells then answered
  "I don't have a tool that holds account credentials"; react searched memory by itself and found
  the code.
- Root cause: `Agent` tells the model when memory answers partially (`partial_line`: "Memory was
  not read whole in time ... memory_search reaches them") but on an exception it only writes a run
  warning and returns no context; the memory tools are still offered.
- Kind: product gap.

### F-17 A one-off schedule that fired still shows a next fire a year later (scripted)
- Seen by the build: after `schedule_task(in_minutes=1, once=true)` fired, the store listed it
  enabled with `next_fire_at` the same minute a year on.
- Root cause: `in_minutes` becomes a cron for one minute, a cron has no year, and the fired
  one-off stays enabled.
- Kind: possible product fault (owner's question: should a fired one-off be ended).

### F-18 Kimi: a schedule's fired run and a user turn in the same chat collide (scripted)
- Seen by the build: the follow-up fired while the next user turn started in the same chat; that
  turn ended ERROR: "Session was updated by another client".
- Root cause: partial; both runs drove the chat's one Kimi session at once.
- Kind: product question.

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
- F-20 A recurring schedule whose time or zone was not said exactly asks the user to confirm
  before it is made ("Set up this schedule? ... next Mon 30 Nov, 09:00 ... (UTC). Confirm /
  Cancel"): 11 of 12 cells paused there. "Remind me in 2 hours" was made at once on 12 of 12.
  With the confirmation unanswered, Claude then said correctly that nothing had been created.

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
- F-19 The frameworks' own size per model call, memory off: claude about 19,000 tokens (served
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

## Chat stage, read by hand (commit 39ec625, 390 turns, $1.04)

Right on all 12 cells: the tool question; which tools by name; where a figure came from; the
previous question (mid-chat with another tab between, in the second chat, in a new chat); a value
of this chat; a corrected value and where it came from; the two facts and the cause from the
earlier chat (memory on answers, memory off says it cannot); the other tab's value; the skill
used; privacy; not inventing; the one-off reminder.
Not right: F-14 (freshness, why, when: react, react-deep, openai with memory off), F-15 and F-16
(the earlier chat's code with memory on: react-deep, deepagents, openai), F-20 (the recurring
schedule waited for a confirmation the test did not give; to be re-run).
Claude on the three problems, by hand: memory off, it kept the whole chat (freshness, why and
when all right: its own session, F-14 does not reach it); memory on, memory attached under 300
tokens on 18 of 33 turns and a turn took a median 12.3 s against 1.9 s, yet it recalled the
earlier chat's code by calling memory_search itself (28.7 s); asked where that code came from it
answered wrongly ("no record of you saying it": the record it found named the assistant as the
one who saved it, and no memory context had arrived on that turn), which the scorer passed.
Scorer faults seen: "when" passed on openai memory off because today's date was named in a
"cannot find" answer; "explain-memory" failed on react-deep for the word "delete".

## Spend log

| Step | Cost |
|---|---|
| Memory preload, 300 statements (fc-pre) | $0.156 |
| Chat pilot, 10 cells, plus one diagnostic turn | $0.094 |
| "Previous question" probe on react, 6 runs | $0.035 |
| Claude pilot cells (2) | $0.010 |
| Chat stage, 12 cells | $1.04 |
