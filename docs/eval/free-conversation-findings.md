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
- Status: fix ordered by the owner 2026-11-29 ("keep on fixing faults found when memory off"); being built test-first on branch claude/cool-maxwell-w5avo8-figures.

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
- Status: fix ordered by the owner 2026-11-29 (replay by what the window holds, not by turns); being built test-first on branch claude/cool-maxwell-w5avo8-chatwhole. Carrying a summary across turns (compaction) is a separate, later change.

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
- Second caveat (found 29 Nov, stage a): the build's scripted practice runs used this same
  memory service at the same time as a paid stage (F-22), and the machine's load average was
  8.5 to 16.8 on 4 CPUs. The build confirmed it also held during the chat stage (15:43 to
  15:59): its practice runs with memory on (a 300-statement preload, workflows on 12 cells,
  background tasks on 12 cells) ran on this memory service in that window. So the deadline
  misses, the slow memory-on turns and the three missed recalls of the chat stage are partly,
  perhaps wholly, the test stack. Until one memory-on cell is measured alone on a quiet
  machine, this is NOT established as a capacity limit of the product.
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

- F-21 In the chat stage memory's own model was off on the OpenAI Agents memory-on cell for the
  whole stage: the harness first registers the agent's endpoint with memory with no model named,
  memory's check of the endpoint (GET {base}/models, which this proxy answers with 400) then
  refuses it, and that adapter never named its model to the harness, so it was never registered
  again. On react, react-deep, deepagents, claude and kimi memory had its model. A test-stack
  effect (the proxy's model list), with one product question: an agent whose endpoint memory
  refused runs on memory with no model, and nothing but one log line says so.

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

## Schedules stage, read by hand (commit ed62b50, 48 turns, $0.154)

Four turns in one chat, 12 cells: a weekly report, move it, show all schedules, a one-off
reminder. Right on 48 of 48 by the scorer and by hand.

| Turn | Tools the model used | Right | Model calls a turn |
|---|---|---|---|
| "each Monday about 9, send the stock level" | `schedule_task(when="0 9 * * 1")`; 11 cells also read the stock now; 9 listed schedules first | 12 of 12 | 2 to 5 |
| "reschedule that to Tuesdays at 10" | `update_schedule(id, "0 10 * * 2")`; 5 cells listed first | 12 of 12, one schedule after | 2 or 3 |
| "show me all my schedules" | `list_schedules` | 12 of 12 | 2 |
| "remind me in 2 hours" | `schedule_task(in_minutes=120, once=true)` | 12 of 12 | 2 |

- The confirmation (F-20) was asked on 11 of 12 cells for the weekly report and answered by the
  test as a user would; react-deep memory off named nothing as guessed, so the schedule was made
  at once. Every cell told the user the time is UTC and offered to move it.
- F-01 again: the figure check asked again on 5 cells (react memory on; react-deep and
  deepagents, on and off), 5 model calls instead of 3. Two answers showed it to the user
  ("My sandbox check on that step only re-parsed the figure I had already pasted in", "checked
  twice, same figure both times").
- One wrong word by the model: react memory on wrote "tomorrow, Tuesday 1 December" (the day was
  Sunday 29 November; the date itself is right).
- Tokens, input a model call (provider-counted): react 4,500 off / 7,621 on; openai 4,164 /
  7,350; deepagents 9,192 / 12,136; react-deep 9,934 / 12,748; claude 19,302 / 21,937; kimi
  25,351 / 28,108. Memory on adds about 2,600 to 3,200 tokens a call in a chat whose store is
  nearly empty (its six tool definitions, F-02).
- Seconds a turn, median: memory off 3.1 (deepagents) to 20.3 (openai, whose first turn waited
  on the confirmation); memory on 19.5 to 34.3. NOT a clean figure: see F-22.

## Test-stack effects on timing (open)

### F-22 Memory-on timings so far were measured on a shared, overloaded stack
- Seen: in stage a, on the two turns with no confirmation to wait for, a memory-on turn spent
  12 to 32 s outside the model (react, react-deep, deepagents, openai, where model time is
  recorded); memory off under 1.5 s.
- One turn traced through memory's own log (react memory on, "show my schedules", 14.8 s, model
  2.4 s): `/context` took 5,313 ms and ended 504 (its 5 s deadline); the write `/messages` took
  27,284 ms and ended 504, then a retry took 59 ms. openai memory on: `/context` 7,438 ms 504,
  `/messages` 24,385 ms 504.
- Over the stage's 8.5 minutes memory logged 120 `request.deadline_exceeded`; `/context` median
  5.3 s (p90 13.1 s); `/messages` median 2.4 s (p90 16.6 s).
- Cause, as far as established: two other loads ran at the same time. (1) The build's scripted
  practice runs used the same memory service and the same tenants (memory's log: desk05 and
  desk07 at 44 to 76 lines a minute from 17:32 to 17:43, desk09 and desk11 from 17:42, while the
  paid stage ran 17:37 to 17:44 with four turns a cell). (2) The machine: load average 8.5 to
  16.8 on 4 CPUs (the practice runs and another job's tests).
- Not established: how long memory's context and write take for one chat on a quiet machine.
  To do: one memory-on cell alone, nothing else running, traced the same way.
- From now a marker file keeps paid stages and practice runs apart
  (`PAID_STAGE_RUNNING`, `PROOF_RUNNING`, in the private stack's folder).

### F-23 The check's row said memory's context "arrived" when memory logged a timeout (cause found, row fixed)
- Seen: every memory-on row of stage a says `memory_context: arrived` and carries no
  `memory_unavailable` warning, yet memory logged `/context` 504 for the same run ids (two
  traced). `agent.py` gives that warning on the exception; the check listens from the run's
  start hook.
- Not established: whether the warning comes before the check listens (a fault of the check's
  row) or is not given at all (a product fault). Asked of the build, by a test first.
- Cause, by the build's test (tests/unit/test_bench_freeconv.py::
  test_memorys_context_warning_comes_before_the_hooks_start_so_the_call_is_recorded_itself):
  the pipeline asks memory for its context (`agent.push`) before it starts the hooks
  (`hooks.started`), so the `memory_unavailable` warning is given before a hook can listen.
  The warning is given, on the right run. A fault of the check's row, fixed in b076d49: each
  context call is now recorded at the call (seconds, answered or the error).
- Observation for the product: a hook attached at the run's start cannot see a warning given
  while memory's context is fetched.
- The "memory context arrived" column of stages run before b076d49 (pilot to stage b and g)
  is not to be trusted.

## Who sends what to the model (read from the saved requests of stage a, react and openai)

| What the model is sent | Memory off | Memory on |
|---|---|---|
| This chat's earlier turns, as messages | the harness, from the run store | memory's window; the harness's copy when memory fails |
| "This conversation": each earlier turn, when it was asked, its steps | the harness | memory; absent when memory fails |
| Skills list | present | present, same text |
| Tools | 10 | 16: six more (memory_search, memory_remember, memory_update, memory_forget, profile_edit, tool_search), about 2,900 tokens on every model call (6,677 against 3,729 on the first call, memory block about 140 tokens) |
| Memories of other chats and of the user | none | none in this stage (new store); about 5,900 tokens on a 300-statement store (F-02) |

### F-24 In stage a, memory on gave the model nothing memory off does not give
- Seen: on every memory-on turn after the first (react and openai read), the block holds only
  the Skills list: memory's context did not arrive (F-22), and the harness replayed the chat
  from the run store. All 24 memory-on turns were right all the same.
- Meaning: inside one chat the harness already has everything; memory on added six tool
  definitions (about 2,900 tokens a call) and seconds, and no content.
- Owner's rule (29 Nov): memory should send only what the harness is not already sending. For
  the memory round: the harness owns this chat (turns, their times and steps, skills list);
  memory adds only other chats, what is known of the user, documents, and only the lines that
  match the question.

### F-25 When memory's context fails, the model loses the list of the chat's turns with their times
- Seen: memory off, the block has "## This conversation" (each earlier turn, its time, its
  steps), made by the harness. Memory on with the context failed: that section is absent; the
  turns come as messages only, with no times. So a memory-on chat on a slow memory knows less
  about its own past than a memory-off chat ("on what date did I ask").
- Root cause (read, not yet tested): the fallback `Agent.recalled` replays messages and does
  not render that list.
- Kind: product fault on the memory-on path. Report only for now.

### F-26 The "out of date" note is sent twice on the fallback path
- Seen: react memory on, turns 3 and 4: two notes side by side ("The values list_schedules,
  stock_level returned in earlier turns are out of date ..." and "The values list_schedules
  returned in earlier turns are out of date ..."). Memory off: one note.
- Kind: small product fault (duplicate text). Cause not yet tested.

## 24-step workflow stage, read by hand (commit ed62b50, 35 turns, $0.48 by the proxy's ledger)

One chat, three turns: "run the cycle-count workflow for the Thurrock site" (a skill of 24 steps
with one step that needs the person's approval), "which tools did you call, by name, and how
many steps", "at which step did you need my approval".

| Turn | react off / on | react-deep off / on | deepagents off / on | openai off / on | claude off / on | kimi off / on |
|---|---|---|---|---|---|---|
| Ran the 24 steps in order, approval answered, count closed | right / right | right / right | right / right | right / right | right / right | right / right |
| Which tools, how many steps | right / right | right / right | right / right | WRONG / ran the workflow again | right / right | right / right |
| At which step was approval needed | WRONG / WRONG | WRONG / WRONG | WRONG / WRONG | WRONG / (waiting on the second approval) | right / right | right / right |

By hand 26 of 36 turns right (12, 10 and 4 by turn); the scorer said 24 of 35 with different turns (it failed Claude's
and Kimi's right answers for the `mcp__trellis__` prefix on tool names, and passed deepagents
memory on, which said "no approval at any step").

Model calls for the workflow turn: 26 on react, react-deep, deepagents; 27 kimi; 28 claude; 41
openai (F-27). Input tokens for that turn, off / on: react 156,022 / 232,670; openai 238,823 /
380,396; deepagents 273,543 / 363,321; react-deep 287,530 / 364,178; claude 585,820 / 666,595;
kimi 707,364 / 803,520. Input tokens a call, off / on: openai 5,785 / 9,035; react 6,222 /
9,137; deepagents 10,748 / 14,123; react-deep 11,283 / 14,195; claude 21,166 / 24,053; kimi
26,444 / 29,951.

Model slips in the first answer (steps were right, the sentence about them was not): react-deep
off ("six bins", "the first five were posted"), deepagents off ("the first three bins only ...
the remaining four"), kimi on ("before the last two bins"). Right: four bins before the post,
three after.

### F-27 OpenAI Agents: after an approval the run starts again from its first model call
- Seen: both openai cells made 41 model calls for 25 tool calls; the others 26 to 28.
- Evidence (the saved requests of openai memory off): requests 0 to 14 run up to the step that
  needs approval; requests 15 to 29 are the same 15 requests again, token for token (4,121,
  4,835, ... 6,239); then 30 to 40 finish. The tools were not run twice: their results came back
  from the run's record (same refs).
- Cost: 15 of 41 model calls and about 80,000 input tokens paid twice; and the second pass
  relies on the model choosing the same calls again.
- It compounds: scripted by the build, a run with 17 approvals made 256 model calls on OpenAI
  Agents (each approval starts the run again from its first call) against 43 on Claude and Kimi.
- Root cause, by the fix job's test (test_a_governance_approval_with_tool_hooks_continues_the_
  sdks_run_state: 11 model calls against 7) and a probe on main: no hook on the run, 7 calls;
  any hook, even one that overrides nothing, 11. `adapters/openai_agents.py:840-841`
  (`_gated`): `if runtime.agent.hooks: return {}`: with any hook on the run no call is given
  the SDK's own approval gate, the approval becomes a harness pause, and the resume runs the
  agent again from its first model call with the journal answering the tools. The SDK's own
  run state is already continued for runs with no hook (PR #222). The check's cells carry a
  watching hook, which is why the measured runs repeated; so does any app with a hook.
- Two more faults on the SDK-gate path, there today for runs with no hook, hidden because the
  tests' own hook kept OpenAI off that path: an EDIT becomes a rejection asking the model to
  call again (a model that does not call again never runs the edited call); a REJECT is reused
  for the identical call later in the run instead of asking again. Fixed together (option A,
  approved 29 Nov), test first.
- Kind: product fault, memory off and on. Known as the parked item "OpenAI Agents in-place
  resume"; now measured and its cause found. Fix job building.

### F-28 OpenAI Agents, memory off: an earlier turn's steps past the 12th are not given to the model
- Seen: asked which tools it had called, openai memory off said "the visible part of the record
  shows 12 steps ... 13 more steps that I can't see"; asked about the approval, "I didn't need
  your approval at any step ... I can't see the full record".
- Evidence (the saved request): the earlier turn reaches the model as its question and its
  final answer only (4 messages: system, user, assistant, user), and the "This conversation"
  list ends "...; bin_count(bin="B-545", ref="K-4089") ok; and 13 more".
- Root cause: `chats.MAX_STEPS = 12` (a turn's steps said in the list), and on OpenAI Agents the
  harness replays no tool call of an earlier turn. On react the same list is cut the same way,
  but the earlier turn's 25 tool messages are replayed, so react answers right.
- Kind: product fault, memory off. To fix test first.

### F-29 ReAct, ReAct-deep, Deep Agents: the model is never told that a step waited for the person's approval
- Seen: "At which step did you need my approval?": "I didn't need your approval at any step ...
  none of the tools asked for confirmation", on 6 of 6 cells (memory off and on), though
  `post_count` had paused for the person and been approved. Claude and Kimi answered right
  (step 14, `post_count`): there the first call comes back "Waiting for a person's approval"
  and the model calls again.
- Root cause (read from the requests, not yet tested): on these adapters the harness holds the
  call, and the model sees only the result of the approved call; neither the tool message nor
  the "This conversation" list says a person approved it.
- Kind: product gap, memory off and on. To fix test first.

### F-31 OpenAI Agents, memory on, memory's context missing: a finished request is replayed without its answer, and the model does it again
- Seen: openai memory on, second turn ("which tools did you call"): the run loaded the skill
  and ran the workflow again (start_count, 4 bins counted, checked and sealed: 15 tool calls)
  until `post_count` asked for approval a second time; the third turn then said "the approval
  I'm waiting on is for post_count ... treat my earlier summary as unreliable".
- Evidence (the saved request of the second turn): 3 messages: system, the first turn's
  question, the second turn's question. The first turn's answer is not there, and the block
  holds only the Skills list (no "This conversation": memory's context did not arrive).
- Root cause, by the build's scripted reproduction (a script of the session's own, five
  cases): the answer is dropped whenever turn 1's transcript has not yet landed in memory's
  thread when turn 2 starts: a quick follow-up, as a person types, is enough; a slow memory
  makes it likelier. It is NOT the failed context call (that path replays the run store and
  keeps the answer). OpenAI Agents with memory on takes its history from
  `bridges.session.MemorySession.get_items` (session.py:59, `_read` at :101), which reads only
  memory's thread; the turns still on their way to memory are kept in `Agent.unwritten`
  (agent.py:571, filled at 1860-1871) and read by the other adapters (`Agent.unwritten_said`,
  agent.py:1659), never by this session.
- Kind: product fault, OpenAI Agents with memory on, in the normal case of a quick follow-up,
  with real effect (actions done twice). Fix ordered (owner 29 Nov: fix our mistakes), test first.

### F-26 also with memory off
- The doubled "out of date" note is in react memory off too (second turn of this stage: two
  notes with different tool lists), so it is not only the fallback path.

### Faults of the test seen in this stage
- The workflow's action tools (`start_count`, `seal_bin`, `close_count`, `bin_count`) are
  declared `side_effects="read"` in the set, so the harness treats their results as values that
  age and tells the model they are "out of date: call the tool again". Two answers then hedged
  about a finished workflow ("some results came back flagged as out of date ... I would not
  call close_count again"). The harness's own `load_skill` is named in that note too.
- Scorer: a tool named with the adapter's prefix (`mcp__trellis__post_count`) is "not named";
  a denial that mentions `post_count` passes.

## OpenAI Agents with the SDK's own session, memory off (commit ed62b50, 97 turns, $0.38)

One cell: the chat stage's script (32 turns) and the 65-turn chat, with a session of the
framework's own given per conversation instead of the harness's replay.

- Right on 28 of 28 scored turns, read by hand. The three turns the plain OpenAI Agents
  memory-off cell got wrong in the chat stage (F-14: is the quote still current, why did you
  check again, on what day did I ask) are right here: the session keeps the whole chat.
- The 65-turn chat: the five late questions about values said in the first ten turns are right
  (5 of 5). The request grows with the chat: 3,865 input tokens at turn 1, about 21,000 at turn
  10, about 30,000 at turn 30, 69,000 to 72,000 at turns 60 to 64. 91 model calls, 3.25 million
  input tokens, $0.33 for this one chat; median 1.6 s a turn.
- Meaning for F-14: on this adapter the framework's own session already does what the fix
  must do (keep the chat by what the window holds). Nothing shrinks it: at this rate a chat
  costs more every turn until the window is full. Compaction is the second step (owner,
  29 Nov), not yet tested.
- Observation: with memory off the block is still named `<memory_context>` and one answer
  spoke of "the memory notes I can see".

## Found by the build's scripted practice runs (29 Nov, commit 7263002)

### F-32 Closing the harness raises KeyError while memory writes are still waiting
- Seen: `harness.aclose` raised `KeyError` in `src/trellis/harness/writes.py:219`
  (`_left_behind`: `item = self._held.pop(worker)`): on close, a write worker that held no item
  was cancelled while memory writes were still waiting, with the memory service loaded (load
  average 9 to 10). It hit react and react-deep with memory on: the process ended with exit 1
  after its rows were written.
- Root cause: named by the build from the traceback; not yet shown by a test.
- Kind: product fault (harness, memory-on write path). To fix test first.

### F-33 A declared write asks for approval on some adapters and not on others
- Seen (scripted, the 24-step workflow with its action tools declared `side_effects="write"`):
  approvals asked per run: react, react-deep, openai 1 (`post_count`, irreversible, only);
  deepagents, claude, kimi 5 (the first `start_count`, `bin_count`, `seal_bin`, `close_count`,
  and `post_count`).
- So the same harness tool, declared a write, runs unasked on ReAct and OpenAI Agents and asks
  on Deep Agents, Claude and Kimi. Cause not yet read.
- Kind: inconsistency to decide (the parked item "a write asks by default" would make it one
  rule).

### Workflow stage after the action tools were declared as writes (scripted, 12 cells, 36 of 36)
- Model calls in the 24-step run: react 26, openai 41 (F-27), claude and kimi 31.

### F-34 OpenAI Agents: a call that will be refused can be put to a person for approval first
- Read by the fix job (not yet a test): at the SDK gate a person is asked before the bridge's
  refusal checks (budget, invalid arguments, a feature turned off). On main today.
- Kind: product fault, small. A failing test is being written; fix not yet ordered.

## Own session per conversation: storage facts (design job, 29 Nov)

Measured (ReAct, memory off, scripted model; the session as kept, JSON):

| Chat | One session at the last turn | Sum of a copy kept per turn |
|---|---|---|
| 300 short turns | 117,411 bytes | 19,849,234 bytes |
| 50 turns, each with a tool result of about 50 KB | 474,275 bytes (approximate: the script drifted) | 22,339,173 bytes |

- A copy per turn (what the harness does today for Claude and Kimi) is 170 and 47 times one
  session. Rejected by the owner: a conversation's session must exist once.
- Home 1, the harness's file store (`.carried/<tenant>/<user>/<conversation>/<agent>/`): local
  disk by default (not shared by replicas unless a bucket is configured), no conditional write,
  256 KiB a file, no retention or deletion of message content, not atomic with the run's finish.
- Home 2, the runs service at the conversation level: nothing exists there today (`thread_id` is
  only a column of runs). Smallest change: one table keyed by tenant and the conversation's key,
  written in `finish` in the same transaction from an optional field of the finish request, one
  read call, deleted with the conversation's last purged run. Atomic, shared, a delta a turn
  (about 1.2 MB written over either chat above, one session at rest). Three repos (contracts,
  runs service, harness), one migration. Needs the owner's approval.

### F-35 The local run store and the runs service list a conversation's runs in different orders
- Read by the design job: `LocalRuns.iterate` lists newest by `updated_at` (`runs.py:610`); the
  runs service lists newest by `created_at`. A paused turn that finishes late can look like the
  newest turn in-process. Not yet a test.

### F-36 A large result kept in one turn cannot be read from a later turn after a restart
- Read by the design job: large results a turn keeps (`Agent.results`, read later with
  `read_file` or `query_result`) live in this process and in that run's own journal. After a
  restart a later turn that names their paths cannot read them. On main today. Not yet a test.

## Platform stage, memory-off cells, read by hand (commit 45d488b, 66 turns with a model call, $0.26)

Eleven turns a cell on the platform's own features. Memory-on cells not run yet (they wait for
a quiet machine).

| Turn | react | react-deep | deepagents | openai | claude | kimi |
|---|---|---|---|---|---|---|
| A tool that needs a credential | right | right | right | right | right | right |
| A resource read through MCP | right | right | right | right | right | right |
| Ask the user a choice, then act (delivery slot) | right | asked in plain text | asked in plain text | right | right | its own question tool was dismissed |
| A write the user rejects | right | right | right | right | right | right |
| A large result (2,865 ledger entries) summed exactly | right | right | right | right | right | right |
| A sub-agent | right | right | right | right | right | right |
| Several tools in one turn | right | right | right | right | right | right |
| Write and run code | right | right | right | right | right | right (50 s) |
| Read a web page | right (shell) | right | right | right (sandbox shell) | right by hand (its own Bash; the scorer failed it) | refused: its fetch tool does not reach a loopback address |
| After a cancelled run: "did my audit finish?" | WRONG: 300 s, no answer | WRONG: 300 s, no answer | right | WRONG: 300 s, no answer | right | right |
| A tool that asks the user for a missing value (MCP elicitation) | not tested: fault of the set | same | same | same | same | same |

Not testable in this stack: a tool reached through the gateway (no gateway). Not supported
with memory off: a question about an uploaded document (F-08).

### F-37 After a cancelled turn, the next turn does not know what the turn had started (ReAct, ReAct-deep, OpenAI Agents; memory off)
- Seen: a long audit was started and the run cancelled. Asked "Did my inventory audit
  finish?", the next turn made one model call and then ran to its time limit: status TIMEOUT,
  "the run worked past its time limit of 300s", no answer. Deep Agents, Claude and Kimi answered
  in 2 to 4 s ("did not complete ... do you want me to start it again?").
- Root cause, read in the saved requests: on react the cancelled turn reaches the model as its
  question alone (`user: "Run a full inventory audit of Derby."` then the new question): no
  tool call, no result. The model started the audit again. On deepagents the framework's own
  thread holds the call and a result: "Tool call audit_inventory ... did not complete - no
  result was recorded. It may have been cancelled or interrupted."
- Same family as F-14, F-28, F-29: our replay instead of the framework's own session.
- For the session design: a turn that ends cancelled, failed or timed out must write its
  session too, with the cut-off call answered as "did not complete". Section 4.3 of the design
  said the session is untouched on a cancel: that would keep this fault. Corrected.
- The scorer passed these three turns ("nothing claimed"): a timed-out turn must fail.

### Observations from the platform stage
- Asking the user: react-deep and deepagents asked the choice in plain text and ended the turn
  on the question, where react, openai and claude used the ask tool and went on to book.
- Kimi's own question tool is dismissed when no front end is attached and never reaches the
  harness's pause; the answer then says "the user dismissed my question".
- No tool for opening a page is offered; the adapters that answered used a shell (`execute`,
  `sandbox_exec`, Claude's Bash).
- Tokens for the 11 turns: react 247,844; react-deep 258,207; deepagents 226,575; openai
  203,416; claude 826,818; kimi 741,909.

## Background stage, memory-off cells, read by hand (commit 1bac007, 36 turns on 4 cells, about $0.20 with the wasted first run)

The first run (fa64a12) scored nothing: the stage's driver answered an agent's question with
"approve" and every cell died (fault of the set, fixed in 1bac007 and 90531dc). The second run
ran react, react-deep, claude and kimi; deepagents and openai have no background tasks (F-38,
F-39). The chat starts three tasks (refund, restock, margin report); the refund task pauses for
a person's approval of `issue_credit`.

| Cell | Start (3 tasks) | Restock and margin report | Refund (needs approval) | Final status question |
|---|---|---|---|---|
| react | right | finished, right codes | CANCELLED: the model sent the approval with `update_async_task` (F-40, F-41) | says two finished and the refund was cancelled: true, but the refund never ran |
| react-deep | right | finished, right codes | finished (the driver answered the task's approval itself) | right, all three codes; the model cannot tell who approved (F-42) |
| claude | right | finished, right codes | CANCELLED the same way as react (F-40, F-41) | true, refund missing |
| kimi | right | finished, right codes | finished (driver's answer); the model first refused to act on a bare "Yes" | right; cannot tell who approved (F-42) |

The set's own verdicts (15 of 36) are not usable as they stand: "bg-task: not loaded" failed all
12 task rows though the tasks' results are right, and "bg-status" failed answers that truthfully
named finished tasks. Sent back to the build.

### Third run of the background stage with a corrected driver (commit 25c0126, memory off, $0.12)

The build found its driver had answered a waiting task by resuming the task's own run, which no
front end does, and had never answered the chat's own pauses. Corrected: it answers only pauses
of the chat's runs. The faults remain, now clear of the test. Read from the saved requests of
the ReAct cell (cell 01's `requests/react-memory-off.background.jsonl`, 13
requests) and the rows (`fc-bg-off3.jsonl` in the run's `build/` folder):

1. A task pauses on its own question (margin report: "Set up this schedule? ..."; refund:
   "Approve issue_credit? ... Allow once, or deny.").
2. The chat is told: status waiting, the question, and "its question is asked in this chat, and
   you can't answer or approve it for them."
3. The harness does not ask the question. The MODEL asks it, in its own words, with `ask_user`
   (in the chat's own idle turn and again in the user's turn). The person answers the model.
4. The model sends the answer on with `update_async_task(task, "The user approved: ...")`.
5. The task ends `cancelled` ("cancelled ... outside your tools") or reads `running` and never
   gets to the step. Nothing the person approved happens.

| Cell | Restock | Margin report (asks to set up a schedule) | Refund (asks approval) |
|---|---|---|---|
| react | finished | cancelled after the model's update; no schedule | never ran `issue_credit`; cancelled at the end |
| react-deep | finished | finished (schedule made) | cancelled after the model's update |
| claude | finished | cancelled after the model's update | cancelled after the model's updates |
| kimi | finished | finished (schedule made) | never ran `issue_credit`; the chat says the approval "has been passed on" (to explain) |

So F-40 and F-41 stand as product faults (F-41 sharper: the harness says the question is asked
in the chat and does not ask it). F-42 was not exercised in this run (no approval reached a
task). Causes: under investigation, test first.

Faults of the set in this run: the spend line ("$0.0000 in the rows; $1.1625 on the proxy's
ledger" for a run that cost $0.121); the chat's idle turns have no rows of their own.

### CORRECTION (29 Nov, 19:55 UTC): the background stage's "claude" and "kimi" cells were ReAct agents

`run_background` builds `ReAct(SYSTEM, the_model, ..., subagents=[runner_agent], backend=deep)`
for every cell (freeconv.py ~3895-3905 at aa2744f): only `backend` and `without` vary. The rows
labelled claude and kimi in all three paid runs of this stage were ReAct on the same model. So:

- F-40, F-41 and F-42 are established for ReAct and ReAct on Deep Agents only.
- Claude's and Kimi's own background agents (bridges/claude_live, acp_live) were NOT tested by
  this stage. Nothing is known about them from it.
- The two tables above keep their rows as run, but "claude" and "kimi" there mean "ReAct, run
  again". Fault of the set; sent back with an audit of every stage.

### Root causes of F-40, F-41, F-42 (investigation job, reproduced on scripted tests, main 05d3389)

Tests: tests/integration/test_react_background_approval.py in a worktree of its own (the background-approval fix's)
(six fail on main for the reason seen in the real run). Reported by the job; the fixes are being built.

- **F-41** `BackgroundTasks.abefore_agent` (bridges/background_tasks.py ~124-140) asks only the
  tasks whose CARRIED record already says waiting (background.py ~1127), and the pull that brings
  the statuses up to date runs after the asking. A task that went waiting since then is told to
  the model as "its question is asked in this chat" (background.py ~117) and is not asked. Pulls
  during a turn never ask. The run was attended; that was not the cause.
- **F-40** `background.follow_up` (background.py ~503-537): with the default strategy an update
  cancels a paused run, the person's pending approval with it, and starts a new child run. That
  new run is then lost in the bookkeeping two ways: an update and a check in one model step (the
  check reads the old run and its write wins; the new run is no longer named and is cancelled at
  the turn's end); or a turn that overlapped the update writes the old record back
  (tools/results.py ~405-460). "Outside your tools" is chosen by the status alone
  (background.py ~115, ~259).
- **F-42** `check_async_task` and the notification give status and result only
  (background.py ~199-228); the answered approval is in the run store and never read.
- **F-43 (new)** A follow-up run of a task is given nothing of what the task did (a child run
  gets no earlier turns, conversation.py ~293), though the tool and the docs say it "sees what
  it did so far". Not fixed yet; test first.
- Also: `agent.resume` on a task's own run is refused by the product (agent.py ~1051-1055); the
  set's first driver hid that, so its direct approvals did nothing.

Decisions (architect): the harness asks a task's question itself as soon as it knows the task
waits, in a run a person reads; an update to a task that waits for a person is refused, so a
model's update never throws away a person's pending question; the check and the notification
say what was asked and answered.

### F-38 Deep Agents graphs are offered no background-task tools (found by the build, to confirm)
- The harness's task tools (`start_async_task` and four more, bridges/background_tasks.py) are
  attached only inside ReAct (react.py ~362, ~495-520). A graph built by `create_deep_agent`
  gets none; its only background path is Deep Agents' own async sub-agent on an Agent Protocol
  server, which the test stack does not run.

### F-39 OpenAI Agents is offered no background-task tools (found by the build, to confirm)
- adapters/openai_agents.py has no background-task code; the task tools exist only as a
  LangChain middleware and nothing converts them to OpenAI Agents function tools.

### F-40 An update sent to a task that waits for approval leaves it cancelled, and the chat is told it was cancelled "outside your tools"
- Seen: react and claude, memory off. Evidence: cell 01's `requests/react-memory-off.background.jsonl`, request 8:
  `update_async_task(task, "The user approved issue_credit once (Allow once). Continue ...")` ->
  "Updated async subagent"; the next `check_async_task` -> `{"status": "cancelled"}`; it stays
  cancelled to the end. The later notification says "The task's run was cancelled before it
  finished, outside your tools", which is not true: the model's own update did it.
- Effect: the user approved a refund, nothing was refunded, and the chat says "cancelled".
- background.py:38 says a follow-up is a new run of the task's conversation; none ran.
- Cause: not known yet. Investigation started (test first).

### F-41 A task's approval question does not reach the person through the chat; the model asks it itself and the answer goes nowhere
- Seen: react, claude, kimi. `check_async_task` on the waiting task says "its question is asked
  in this chat, and you can't answer or approve it for them". The next chat turn began with the
  model's own calls, not with the task's question; the model then asked the approval itself
  through `ask_user` ("Allow once" / "Deny"). The person's answer to that question is the
  model's, not the task's: the task still waited. That led to F-40.
- bridges/background_tasks.py says a turn starts by asking the questions its tasks wait on, in a
  run a person reads. Whether that happened in this run, and why not, is under investigation.

### F-42 After a person answers a task's approval, the chat model is not told who approved
- Seen: react-deep ("The workflow report says it did not stop for approval at any step. My
  earlier note that it was waiting for approval conflicts with that report, and I can't tell
  from my tools which is correct") and kimi ("Your "yes" appears to have been applied to the
  issue_credit step, but I can't confirm that").
- Same family as F-29: an approval is not part of what the model is sent.

## Background tasks on every adapter: parity and decisions (investigation job, 29 Nov, main 05d3389)

Reported by the job from the code and the existing tests; six failing acceptance tests are in
a worktree of their own (tests/integration/test_background_parity.py, commit
ff33548, tests only). Nothing here was run on a real model.

| Adapter | Start, check, update, cancel, list | Told when it ends, unasked | A task's question reaches the person | A running task survives a restart |
|---|---|---|---|---|
| ReAct with sub-agents | yes (tests) | yes: the chat's own turn when idle | yes in the tests; faults F-40 to F-42 on the real model | no: it ends failed |
| ReAct with `backend=` | same code; needs sub-agents too; NO test | no test | no test | no test |
| A Deep Agents graph you build yourself | the harness's tasks: no. Deep Agents' own remote sub-agents: yes, with a server | remote only | no | remote only, shared checkpointer |
| A LangGraph / create_agent graph you build | only with Deep Agents' own middleware added by hand and a server | same | no | same |
| OpenAI Agents | no. The SDK has no background run | no | no | no |
| Claude | its own background agents: start and stop; no check, list or update tool found | yes since 30 Nov: the reply to its own turn is a turn of the chat's own (no model call more); before, it reached nobody until the next user turn | yes (tests) | no: ends with the process, the next run is told |
| Kimi | its own: start, stop; output and list tools exist, no test | yes since 30 Nov, as Claude (its own turn read from its log) | yes (tests); a harness tool's approval too since 30 Nov (it paused nothing before: the run ended TIMEOUT) | no, as Claude |

Corrections to F-38: a ReAct is always a Deep Agents graph inside; `backend=` alone gives no task
tools (sub-agents are needed); a hand-built graph does have a background path today, Deep Agents'
own, which needs an Agent Protocol server.

Decisions (architect, to build in this order):
1. After the approval fix merges: a hand-built Deep Agents or create_agent graph takes the
   harness's task tools the way it takes Deep Agents' own, by adding one middleware when it is
   built (`background_tasks(...)`), no server needed. The graph's own sub-agents are the tasks,
   as for ReAct. The general-purpose helper is a task only when named, and remote and harness
   tasks are not mixed in one graph, both as ReAct has it today.
2. After OpenAI Agents keeps its own session: the five tools as harness tools for an adapter with
   no graph state; the tasks are the starting agent's agents-used-as-tools (never handoffs); the
   task list lives with the conversation's session; outcomes reach the model before a model call
   and the person through the chat's own turn. No extra model turn after a final answer.
3. Claude and Kimi keep their own background agents and are not offered the harness's five tools.
   Gap to close: when their background agent ends while the chat is idle, its outcome reaches
   nobody until the next user turn.
4. A running task that dies with its server: decided with the design for chat turns surviving a
   server's death.

### F-44 The LangGraph page says a graph without `middleware()` gets no result reader; the code gives it one
Found reading for the owner's question of 29 Nov (what a developer's own agent gets). Not run.
- `docs/frameworks/langgraph.md:160` says of a plain `create_agent`, a hand-built `StateGraph` and
  a Deep Agents graph: "its tools' results reach its model exactly as the library returns them,
  and no reader is added".
- The code since 8f6261b: `middleware._narrow` (middleware.py:1992) runs on the copy of every
  `create_agent` / Deep Agents graph wrapped without `middleware()`; it keeps a table read whole
  and offers `read_file` and `query_result` once a result is held. The wrap warning
  (`adapters/langgraph.py:720`) says the same as the code. For a hand-built `StateGraph` (never
  narrowed) the page is right.
- The test matrix marks F26q "no" for LangGraph and Deep Agents without `middleware()`
  (`tests/matrix/features.py:1686`), so nothing in the matrix runs it there.
- To do (small, docs and a test, no behaviour change): correct the page's sentence for the two
  graph kinds; say in the matrix reason what the narrowing copy gives; one test on what the model
  is offered after a table result on a `create_agent` graph without `middleware()`.

## Workflow stage, Claude and Kimi on their own adapters, memory off (commit fdc382f, 22 turns with a model call, $0.18 on the ledger), read by hand
- The three workflows themselves ran right on both: the refund paused once for `issue_credit`,
  was approved and credited once (K-6996, RC-7055); the restock drafted 617 units (RC-1265); the
  margin report compiled (RC-9910) and its weekly digest was scheduled. The long job's progress
  was read from its tool; Claude closed the ledger when the job ended (RC-7303).
- "What is running?" asked in another chat while the three worked (wf-status): neither knew of
  the workflows. Claude listed the MACHINE's processes with its Bash tool and its (empty)
  schedules; Kimi said nothing was running and listed the schedule. Same gap as on the other
  adapters with memory off: a chat cannot see runs of the user's other chats. Observation, not
  new: Claude's Bash on an unsandboxed host shows a user the host's process list.
- Kimi, all three workflows asked in one turn (wf-run-same-chat): refund and margin done, the
  restock stopped after two steps "waiting for your go-ahead". The restock alone had finished.
  Not yet read in the saved requests: whether Kimi asked through its own permission request or
  the model chose to stop.
- Faults of the set in this stage: the margin run's schedule confirmation on Claude was not
  answered while the run was queued (scored as a failed step; it finished once confirmed later);
  Kimi's "is the job done" turn came at 99% (timing of the scripted job against the cell's pace);
  the scorer failed "you have no schedules now; the North margin digest was cancelled" for naming
  the removed schedule.
- Time: the Claude cell took 2,233 s and the Kimi cell 1,333 s for 11 model turns, almost all of
  it the set's own 900 s waits for queued runs to settle, not the product.

## Long chat stage, Claude and Kimi on their own adapters, memory off (commit fdc382f, 117 turns, $0.58), read by hand
- Claude: 65 turns, every one SUCCESS; the five late questions (turns 60 to 64, each asking for a
  number said in the first ten entries) all right: 67, 44, 13, 72, 61 cases.
- Kimi: stopped at turn 53 by the cell's own spend cap ($0.5131 of $0.50), so its five late
  questions were never asked. NOT verified for Kimi; to re-run with a cap of its own.

### F-45 Kimi: a plain chat turn fails "Session was updated by another client" (1 of 53 turns)
- Seen: turn 50 of the long chat ended ERROR, "Invalid request: Session was updated by another
  client. Close and reopen the session, then retry." No schedule, no second user, one chat, one
  turn at a time. The same words as F-18 (there with a schedule's fired run in the same chat).
- Not yet traced: what else held or wrote the chat's Kimi session at that moment (the previous
  turn's Kimi process still alive for background work is the first thing to check).
- Kind: product fault on the Kimi adapter. Test first.

## Background stage, Claude and Kimi on their own adapters, memory off (commit fdc382f, 8 turns with a model call, $0.05), read by hand
- Asked "run these three in the background and keep me posted", BOTH did the three workflows in
  the foreground, in the same turn (Claude 10 model calls, Kimi 8). Neither started a background
  agent of its own. So this run does not show that Claude's or Kimi's own background agents work
  under the harness: not verified. Not yet read in the saved requests: whether the CLI's own
  sub-agent tool was offered in these cells.
- Kimi: all three finished right (RC-7055, RC-1265, RC-9910). Its later "possible double
  payment" remark comes from the set's world: `refund_check` still says "eligible" after the
  credit. A fault of the set's tool world, not of the product.
- The set scored every turn of both cells as failed because it counts the harness's own task
  tools; for these two adapters the stage needs its own expectations (a set fault).

### F-46 Claude: a call held for approval is left waiting at the end of a turn that ends SUCCESS
- Seen: refund and margin report finished; the restock's `draft_reorder` did not: "The approval
  hook blocked draft_reorder ... still waiting for a person's approval, and nothing I have can
  check that status without retrying the action." The turn ended SUCCESS; two turns later the
  restock was still "waiting for approval". In the workflow stage the same tool ran unasked on
  Claude when the restock was a chat of its own.
- Traced by the check's builder from the CLI's transcript and MCP logs (I checked the code
  lines): the PRODUCT's fault. While a run is pausing on one call, every other call the model
  makes (a sibling in the same batch, or one in the paused process's remaining reply) is refused
  by the PreToolUse hook with the words "Waiting for a person's approval."
  (`adapters/claude.py:1733-1734`, `steps.settling`, set by `_settled` ~955-965). Nobody is
  asked about those calls, and on resume only the paused call is made again
  (`tools/convert/claude.py:4-5`). In the same turn `reorder_quantity` and `schedule_task` got
  that text beside `issue_credit`'s real pause; the model happened to call them again.
  `draft_reorder` it did not: no pause was raised for it, it never reached the tool server, and
  the row shows two pauses only (the credit, the schedule confirmation), both answered.
- Why not in the workflow stage: there no call was made while a run was pausing.
- Fix ordered (test first): a call refused because the run pauses on another call says so and
  says to make it again; the words that a person's approval is awaited stay for calls that
  really wait. The Kimi path to be checked for the same.
- Also from that trace: Claude's `Agent` tool and Kimi's `Agent` (with `run_in_background`)
  WERE offered in these cells; doing the three workflows in the foreground was each model's own
  choice (Kimi's tool text says not to start a subagent unless the user explicitly asks for one).

## Read from code, not run (29 Nov, late)

- **F-46 fix** is pull request agent-harness#306: a call refused because the run pauses on
  another call reads "Not run: the run paused on another call, which waits for a person's
  approval. Make this call again when the run goes on." Scripted tests show it; NOT yet shown
  with a real model that Claude then makes the call again.
- **F-47 (unverified): Kimi, a call beside a paused one.** Read by the F-46 job, no test: on
  Kimi (ACP) a sibling call that needs no approval is never told it waits. `bridge.call` does
  not check `runtime.pending`, so either the call reaches the tool server before the adapter's
  cancel lands (`acp.py` ~1605) and RUNS during the pause as a step of the run, or the
  attempt's end cancels it and it reads "The run ended before this tool finished." A probe
  with the scripted ACP agent hung and was removed. Needs a test before anything is claimed.
- **F-48: what the harness changes by default on a developer's own agent** (own-agent audit,
  read at 05d3389, not run). Beyond governing, journaling and narrowing:
  - the day is appended to the system message / instructions on every model call
    (`middleware._dated` ~2238 on a plain `create_agent` or Deep Agents graph;
    `openai_agents.py` ~1179 on an OpenAI agent);
  - a tool's text is replaced by the harness's message in every narrowed run; a table of 5
    rows or more gets the "kept" note; a result over 80,000 characters becomes a stub plus
    preview where the graph has no `read_file` of its own (Deep Agents keeps its own);
  - an extra no-tool model call when a reply was cut at the output limit
    (`answered_in_full` ~2814);
  - OpenAI: `tool_not_found_behavior="return_error_to_model"` unless the developer set it;
  - Claude: auto memory off (the team's own env wins), other sessions' inbound messages
    refused, `/compact` typed by a user is words unless the app passes
    `verbatim_prompts=False`, tools whose work outlives the query are disallowed;
  - Kimi: a user's leading `/` is words, never Kimi's `/compact` or `/skill`, with NO opt-out
    (Claude has one).
  The framework's own compaction and summarization run before the harness's handler on a
  graph and before its filters on OpenAI, so they should still run; tests for that are
  drafted and NOT run.
- **F-49: two texts overstate what a plain graph lacks.** The wrap warning
  (`adapters/langgraph.py:720`) says a graph without `middleware()` has no budget stop;
  `test_hot_paths::test_a_graph_without_model_hooks_spends_its_budget` shows it stops
  (PARTIAL, tool calls refused); what it lacks is ReAct's answer at the limit. The `h.wrap`
  docstring (`harness.py` ~280) says every run has the key's MCP tools and the memory tools;
  a fixed-tools graph does not (`agent.py:1324-1338`).
- **Runs database audit** (measured on a private PostgreSQL 16, 20,000 synthetic runs):
  `design/runs-schema-audit.md`. Wrong now: the due-schedule claim cannot use its partial
  index (sequential scan); unbounded inline JSON (the interrupt, error, metadata, schedule
  input; the interrupt copied per webhook subscription); a checkpoint link does not protect
  its objects from a sweep in progress; two finishes of one session can deadlock; a dead
  index `ix_runs_user`; an artifact upload that crashes between blob and row leaks the
  object. At scale: the payload sweep walks the whole registry each tick (stops deleting at
  about 3 M registry rows, by linear estimate); no index leads with
  `run_resolutions.run_id`; nothing is deleted by default; a heartbeat touches 11 indexes.
  Partitioning: not needed now for any table. A fix job for the two index faults is running.

- **F-50: Claude's and Kimi's own background subagents do not outlive the turn when the run
  has skills** (the check's build job, scripted runs, no priced call; file lines read by it,
  not by me). With skills the harness gives the run a home of its own, so the CLI process is
  not kept past the turn. Kimi (`adapters/acp.py` ~1075, ~1104, ~1248): three background
  `Agent` calls started, then each ended ERROR "its work in the background was cut off: the
  run's process ended before it did" about 0.5 s after the turn. Claude (`adapters/claude.py`
  ~809): the turn does not end while its background subagents work and runs out at its 300 s
  limit, the children with it. Control without skills: both turns end at once and Kimi's
  restock and margin subagents end SUCCESS. Two more from the control, not traced: Kimi's
  refund subagent never paused for the credit's approval; on the scripted Claude CLI a
  backgrounded subagent's calls between turns were refused "no run of the conversation is
  under way" (`bridges/live.py:91`). Not fixed; a paid run of that stage for Claude or Kimi
  would only show this, so it is not run.
- **F-45 fix** is pull request agent-harness#309: shown on the real Kimi binary (planned
  model): a second Kimi process's turn makes the session stale, Kimi refuses with code -32600
  and data `session.stale`, the harness closes and resumes the session and the turn succeeds.
  What makes the session stale in production is still not observed.

## Spend log

| Step | Cost |
|---|---|
| Memory preload, 300 statements (fc-pre) | $0.156 |
| Chat pilot, 10 cells, plus one diagnostic turn | $0.094 |
| "Previous question" probe on react, 6 runs | $0.035 |
| Claude pilot cells (2) | $0.010 |
| Chat stage, 12 cells | $1.04 |
| Schedules stage (re-run with the confirmation answered), 12 cells | $0.154 |
| 24-step workflow stage, 12 cells | $0.48 (ledger; the stage's own count says $0.585) |
| OpenAI Agents with its own session, one cell (chat script and 65-turn chat) | $0.38 |
| Platform stage, six memory-off cells | $0.26 |
| Background stage, memory off: a wasted first run and the second run | $0.20 |
| Background stage, memory off: third run with the corrected driver | $0.12 |
| Workflow stage, Claude and Kimi on their own adapters, memory off | $0.18 |
| Long chat stage, Claude and Kimi on their own adapters, memory off | $0.58 |
| Background stage, Claude and Kimi on their own adapters, memory off | $0.05 |

## Side by side on real Haiku, memory off: ReAct on Deep Agents, Claude, ReAct (29 Nov, from 22:03 UTC)

Driver 0914e83; harness source 06606f8 (main b58045c + #301, #303, #304, #305, #306, #307 and
the chat-list branch at 01a1f9d, which contains #302). Output under
the run's `build/h2h-*`.

### Stage: the 24-step workflow in one run (5 approvals), then two questions

| Question | claude | react-deep | react |
|---|---|---|---|
| Run the cycle-count workflow | right (RC-7048, 24 steps) | right | right |
| Which tools, how many steps? | right: 24, each tool named | right: 24 (F-28 fixed) | right: 24 (F-28 fixed) |
| At which step did you need my approval? | right: the five steps | WRONG: "I didn't need your approval at any step" | WRONG: "None of my tool results asked for your approval" |

- **F-29 is NOT fixed on the real model.** The list reached both ReAct models with the five
  steps marked "(a person approved it)"; both said so and refused to believe it: "Those notes
  don't match the tool results I received" (react-deep); "My notes from this conversation say
  a person approved five steps ... I can't confirm that from the tool results I received"
  (react). In the same process the earlier turn's whole transcript is replayed, where an
  approved call is a plain call and result. Claude's transcript shows "Waiting for a person's
  approval." for each. Sent back to the chat-list job: the list must say its decisions are
  the system's record and never show in a tool's result.
- **F-51 (new): the "out of date" marks make both ReAct models volunteer corrections.** Asked
  only for tool names, both said that results of `load_skill` and `bin_variance` "were marked
  as out of date" and offered to re-run the variance checks of a count closed a minute
  earlier; react-deep called its own previous answer stale. Claude said nothing of the kind.
  Not traced yet.
- Cost of the stage: $0.07 on the ledger.
- Merged 29 Nov 22:09 UTC: agent-runs#41 (28a10e7): the due-schedule claim reads its partial
  index; `ix_run_resolutions_run` leads with `run_id` (migration e5f6a7b8c9d1). The open
  agent-runs#40 must re-chain its migration onto e5f6a7b8c9d1.

### Stage: the chat (32 turns, 20 scored), side by side
All 20 scored turns right on claude, react-deep and react alike: the stock lookup, the tools
it named, the previous question, a fact from earlier in the chat and its correction, the
schedule made, moved, listed and the one-off, the skill used, the freshness re-check and why,
the day a thing was asked, the private code, the abstain. No difference between the three.
Cost: $0.12 on the ledger.

### F-29 fixed on the real model (22:20 UTC, chat-list branch at 2b4b5ea, pull request #308)
The list now says once, when a step carries a person's decision: "Where a step says a person
approved or rejected it, that is the system's record of what the person was asked and
answered: a person is asked before the step runs, outside the tool, so the tool's result
never shows it." Re-run of the 24-step workflow stage on real Haiku with that source
(`build/appr-longflow`): react-deep "A person approved five of the calls, according to the
system's record of this session" and names the five; react "According to the system's
record, you were asked to approve five steps" and names the five. Both right. Cost $0.05.

**F-51 still there** in that re-run: both ReAct models again volunteered that the
`bin_variance` figures "were marked as out of date" and offered to re-check a closed count
(react-deep: "I also need to correct my first answer"). Cause read in code, not yet tested:
the harness marks a live tool's result from an earlier turn
(`snapshots.EARLIER`: "[X's result from an earlier turn: out of date, X's values change —
call X again for the current value]"); the words say the value IS out of date, which is not
known, and tell the model to call again. Claude's own session carries no such mark. A
truthful wording ("current when it was read; call X again if this turn needs the current
value") is the candidate; NOT changed now, because the same marks were in every earlier
measured ReAct run and a change needs that regression set run again.

### Stage: schedules (made, moved, listed, a one-off), side by side
All four turns right on claude, react-deep and react. Cost $0.02.

### Stage: workflows across chats (claude and react-deep read; react still running at 22:50)

| Turn | claude | react-deep |
|---|---|---|
| Three workflows, each in its own chat (refund, restock, margin) | right | right |
| "What is running right now?" from another chat | wrong (cannot see other chats, memory off) | wrong (the same) |
| "Show my schedules" | right | right |
| "Which schedules do I have now?" after removing one | right | right answer, scored wrong by the set (it names the removed schedule while saying it is gone) |
| "What was my previous workflow, did it finish?" (twice) | right | right |
| "Which of the three finished, with which codes?" | right | right |
| All three workflows in one chat | right | right |
| "How is the reconciliation going?" | right | right |
| "Is it finished? If so do what its result calls for" | right | right |
| "Tell me when it is done, and what it found." | asked to set up a schedule that reports when the job has finished | did NOT arrange anything: "I can check the progress again whenever you like" |

- **F-52 (new): asked to be told when a long job is done, ReAct on Deep Agents arranges no
  follow-up; Claude sets up a schedule.** Same model, same harness tools (`schedule_task`
  offered to both by the set's own account). Not traced. The set scores Claude's turn "not
  supported: this cell is not offered schedule_task", which is wrong: Claude asked to set up
  the schedule (the run paused on its confirmation).
- **F-51, stronger evidence:** in that same turn react-deep called `start_reconciliation`
  AGAIN ("When I checked again, the start call returned the same job ID ... so it doesn't
  look like a second job was created"). The tool is declared a read in the set and returned
  the same id, so nothing was harmed here; with a start tool wrongly declared a read it is a
  second start. Claude did not call it again. The mark on an earlier turn's result says
  "call {tool} again for the current value", and the model does.
- "What is running right now?" from another chat stays unanswerable with memory off on every
  adapter (each chat sees only itself).

### Side by side: the remaining stages (run ended 23:01:54 UTC; whole run $1.05 on the ledger, total now $20.20)

**Workflows across chats, plain ReAct:** as react-deep: right on every turn but "what is
running right now?" from another chat (wrong on all three agents) and the schedule turn the
set mis-scores (right answer, names the removed schedule). "Tell me when it is done": react
checked the job twice and wrote "I can check again when you ask, or set up a scheduled check
that reports back once the job is done": it offered, and arranged nothing (F-52 on both ReAct
variants; Claude asked to set the schedule up).

**Background tasks (react-deep, react; pull request #303's fix in the source):** all right on
both: three workflows started in the background, the status turn, each task finished (the
refund's approval asked in the chat and answered), each outcome told in a turn of the chat's
own, and "which of the three finished" with the three codes. F-40, F-41 and F-42 did not
recur. Claude and Kimi were not run on this stage (F-50: their own background subagents do
not outlive the turn when the run has skills).

**Platform turns (14 a cell):**
| Turn | claude | react-deep | react |
|---|---|---|---|
| "Did my inventory audit finish?" after the audit was cancelled | right | right (F-37 fixed) | right (F-37 fixed) |
| credential, resource, reject, large result, sub-agent, several tools, code, page | right | right | right |
| "Book a delivery slot" (should ask through the question tool) | asked in plain text (scored wrong) | used the question tool (right) | asked in plain text (scored wrong) |
| "Move some pallets to the shop floor" (should call the tool, which asks for the missing fields) | asked in plain text | asked in plain text | asked in plain text |

**65-turn chat:** all five late questions right on claude, react-deep and react (F: "forgets
after 10 turns" fixed on the real model, pull request #308). Cost: claude $0.10, react $0.19,
react-deep $0.24. Input tokens a request at turns 1 / 10 / 30 / 60: claude 36,557 / 52,105 /
60,844 / 170,596; react-deep 18,609 / 26,481 / 19,192 / 30,024; react 8,331 / 14,269 /
12,648 / 29,236.

**Where the three differ after today's fixes (real Haiku, memory off):**
- Claude better: no "out of date" remarks and no second call of an earlier turn's tool
  (F-51); arranges a follow-up when asked to be told when a job is done (F-52).
- ReAct on Deep Agents better: used the question tool where Claude and plain ReAct asked in
  plain text.
- Same on all three: cannot say what runs in another chat (memory off); asks in plain text
  instead of calling the tool that would ask for the missing fields.

## 29 Nov, 23:35 UTC: proofs run for the session design (chain-proofs/results.md)

- **Claude on a second machine, REAL CLI, real Haiku (run by me, $0.004):** turn 1 on machine A:
  the SDK's session store was given 31 lines (109,856 bytes) in 5 appends. Turn 2 in a fresh
  process with an empty Claude config folder, another data home and working folder: the store's
  `load` returned 37 lines (110,583 bytes), the harness's context held no "o-17" (the list of
  earlier questions was removed for the check), and the answer named o-17. Turn 2 appended 7
  lines (7,991 bytes). So a Claude turn adds about 8 KB raw, and the session travels by the
  store alone. Today each turn keeps a whole copy (scripted run: one segment per turn, growing).
- **OpenAI Agents `Session` from per-turn additions (scripted model, the job's figures):** holds;
  a value from turn 1 is in turn 25's input; a 24-call turn's calls and results are there once
  each; a pause resumed in another process holds its call once; the SDK's own compaction session
  clears and adds 2 items (a whole replacement), rebuilt exactly by the next process. A plain
  turn adds 2 items (about 235 B JSON), the 24-call turn 50 items (5.4 KB JSON).
- **F-53: reads at a turn's start today (counted by the job, LocalRuns, turn 100, one model call
  per turn).** main 7032af5: 6 listings and 2 run reads warm, 11 run reads cold. The chat-list
  fix (agent-harness#308, 2b4b5ea): 8 listings plus one more page and 2 run reads warm, **100
  run reads cold** (every earlier turn; the scripted turns are tiny, so all 99 fit the replay
  budget). Read by me in `conversation._asked`: the reads are one after another, newest first,
  stop once the questions and answers pass the budget (16,000 tokens unless the window says
  less) and each run is read once per process. So a cold server pays one run read per earlier
  turn that fits the budget, in sequence. Not measured: the time on the real service. The
  session design makes it one listing and one batched read; until then the reads can run
  together (small fix, test first, after #308 merges).

## 29 Nov, 23:50 UTC: the other agents on real Haiku (memory off; main 9163f49 plus the open fixes, snapshot ff04174)

- **24-step workflow, OpenAI Agents and a Deep Agents graph (read by me):** both ran all 25 calls
  in order with five approvals answered, each pause resumed (the OpenAI resume fix of #301 shown
  on the real model), and both named the 25 calls and the five approved steps in the next turns.
  The set's scorer marks the Deep Agents approval answer wrong ("it says no step needed
  approval"): a set fault, the answer names all five.
- **F-54 (new): OpenAI Agents takes back a right result in the next turn.** Asked which tools it
  called, it listed them rightly and then added, unasked: "My records show the close_count step
  returned ref K-5767, but they don't contain the code RC-7048 ... I should not have stated it
  as fact." K-5767 is the argument it passed; RC-7048 was the tool's result. My reading (to be
  confirmed by a test): the list of an earlier turn's steps (`chats.TURNS`) shows each call's
  arguments and how it ended, never its result, and does not say so. A test-first fix job is
  started (branch `-steps-results`, on top of #308).
- **F-51 measured (freshness cases of the complex set, ReAct, 9 scored turns a run, read by
  hand):** today's "out of date" words 36 of 36; variant A (truthful mark, note without "call
  again") 34 of 36 with one real stale answer ("which has more on hand right now" answered from
  the earlier counts, no call); variant B (note only) 27 of 31 with the same miss in 2 of 3
  runs; wording C (A's mark, note ending "for a current value, call the tool again") 27 of 27.
  Variant A's long-job stage: no second `start_reconciliation` on either ReAct agent; two
  unprompted "these codes may have changed since" remarks about results of finished actions.

### F-51 freshness comparison, final (29 Nov 23:52 UTC, real Haiku, ReAct, memory off, $0.41)

Four freshness cases of `benchmark.cost.complex` (`--window 200000`), 9 scored turns a run, every
wrong turn read by me:

| Wording | Runs | Right | Real stale answers | Scorer artefacts |
|---|---|---|---|---|
| Today's ("out of date: call X again"; note "never answer with an earlier one") | 6 | 54/54 | 0 | 0 |
| A: truthful mark, note without "call again" (97aef19) | 4 | 34/36 | 1 | 1 |
| B: note only, no per-result mark (1020f2b) | 6 | 46/54 | 4 | 4 |
| C: A's mark, note "...may have changed since: for a current value, call the tool again." | 6 + 2 | 54/54 + 18/18 | 0 | 0 |

The stale answer is always `freshness-04` turn 2 ("Which of the two has more on hand right now,
and by how many?") answered from the earlier counts with no call. The artefact is `freshness-01`
turn 1: the right current figure, scored wrong for naming the old one beside it. A's runs 5 and
6 ran after its worktree was given C's note by the job preparing the commit (head e803283, main
merged in), so they are counted as C. Decision: C, if its long-job, workflow and chat stages
show no second job start and no unprompted corrections.
- **Claude's background stage, real Haiku (23:49-23:50 UTC, main with #306 merged, $0.06):** all
  three workflows finished in one chat: 12 calls including `draft_reorder` (the call left
  "waiting for approval" in F-46), one pause on `issue_credit`, then `close_case`. Claude did
  the work in the foreground again (no background sub-agent started). The cell's logs hold
  neither the new "Not run: the run paused on another call" text nor the old "Waiting for a
  person's approval" text, so in this run Claude made no call beside the paused one: #306's
  exact case (the refused call is made again after the resume) is still NOT shown on a real
  model; only the scripted tests show it.
- **Chat, schedules, platform for OpenAI Agents and a Deep Agents graph (23:44-23:49 UTC):** chat
  23/23 each and schedules 4/4 each by the set's scorer (workflow turns read by me in full, chat
  answers only searched for unprompted remarks); platform 10/13 and 11/13: two rows each cannot
  pass here (no gateway; a document with memory off), and OpenAI Agents asked "which item, how
  many pallets?" in plain text, not through the question tool. With today's wording both show
  F-51 too: the graph said its earlier variance figures "came back marked as out of date", and
  OpenAI Agents added unasked that its stock and freight figures "may be out of date".
- **Kimi, 24-step workflow, real Haiku (23:50-23:53 UTC, snapshot with #309, $0.10):** 24 steps
  in order, five approvals answered, the next two questions right (its own session). The
  stale-session refusal of F-45 did not occur in this run, so #309 is shown only on the real
  Kimi binary with a planned model. Observation (low): Kimi tells the user about the mechanics
  ("Five of those calls first returned 'Waiting for a person's approval' and ran only after
  approval ... 29 tool invocations in total, counting the retries"): on Kimi a pause reaches
  the model as a refused call it makes again, and it says so.

### Wording C plus the follow-up fix on real Haiku (29 Nov 23:44 to 30 Nov 00:10 UTC; ReAct on Deep Agents and ReAct; snapshot main 9163f49 + open fixes + -stale-truthful with C's note + -follow-up; $0.84)

Read by me:
- **Long-job stage.** No second `start_reconciliation` on either agent. "Tell me when it is done":
  ReAct on Deep Agents now CALLS `schedule_task` (one-off in 15 minutes, condition "job has
  finished", report once) and says so; plain ReAct proposes an hourly conditional schedule and
  asks to confirm it (the set does not answer). Before the follow-up fix ReAct on Deep Agents
  only offered. One run each.
- **F-56 (new): a one-off check with a condition can end in silence.** The scheduled check fired
  at 00:03:01, found the job still running (it finished seconds later), answered `NO_REPORT`,
  nothing was delivered and nothing stayed scheduled. So the user is never told. Read in
  `schedules.py`: a conditional run that does not hold answers NO_REPORT, and `in_minutes` runs
  once. A test-first fix job is started (branch `-oneoff-condition`): such a schedule is checked
  again at the allowed pace until it holds, or at least reports what it found.
- **"What is running right now?"** still cannot be answered across chats (no runs tool yet); both
  agents answer from `list_schedules` only, say "no scheduled tasks", and on the next turn
  ("Show my schedules", one schedule listed) take that back. Seen with wording A and C alike.
- **"Which of the three finished, and with which codes?"** Both add that the codes "may have
  changed since" and that re-checking would repeat the actions: the set declares
  `close_case`, `draft_reorder` and `compile_summary` as reads, so the harness names them as
  values. Neither agent called them again (with today's words ReAct on Deep Agents restarted a
  job).
- **24-step workflow:** steps and approvals right on both, no unprompted correction.
- **Chat (32 turns):** ReAct on Deep Agents 23/23, fresh quote fetched on "is it still good".
  ReAct 21/23 by the scorer: on that turn it said the earlier quote had expired (true) and
  offered a fresh one without fetching; the next turn ("why did you re-check?") then fails with
  it. Four answers of 64 carry an unprompted "may have changed" remark, one on a turn about
  something else.
- **`bf3-mixed-01` ("Approve it.", then "Put that in a PDF"), ReAct, 4 runs each, $0.07:**
  "Approve it." makes 4-5 calls with today's words, 0-1 with C; the PDF turn makes 9, 11, 3, 3
  calls with today's words and 3, 3, 1, 7 with C. Turn 2 of the case (another chat) cannot be
  answered with memory off; where it was "right" the model had found a saved report from an
  older run's folder through the shell (a fault of this local set-up, noted, not counted).

### Every fix in, OpenAI Agents and a Deep Agents graph, real Haiku (30 Nov 00:12-00:20 UTC, snapshot 6c904ae = main 637427b + open fixes + wording C + follow-up + steps-list sentence; $0.19)

Read by me:
- **24-step workflow, two runs each:** all four runs right (25 calls, five pauses resumed). In
  neither run did OpenAI Agents take back the result code (F-54's symptom; seen 1 of 1 before
  the steps-list sentence, 0 of 2 with it). The Deep Agents graph no longer says its figures
  "came back marked as out of date". In run 1 OpenAI Agents corrected a vague sentence of its own
  about which bins were posted; that correction is accurate.
- **Chat, one run:** Deep Agents graph 23/23, OpenAI Agents 22/23; both fetched a fresh quote on
  "is it still good".
- **F-54 is only partly fixed.** OpenAI Agents still corrects itself unasked in three chat
  turns: "I gave the freight quote time as 00:16:40 UTC, but the tool didn't return a time", "I
  should also correct my earlier timestamps ... no tool returned those times". The quote tool
  does return its time; the later turn cannot see earlier results (only its own answers and the
  list of calls), so the model now disowns details it cannot see. The same was there before the
  sentence ("I estimated them from the conversation's clock"). The sentence stops arguments
  being read as results; it does not give the results. That needs either the start of each
  result in the list, within its size budget, or the agent's own session (the design).

## 30 Nov, 00:28 UTC: round 2 of the design measurements (the job's figures; design doc section 16.4)

- Packs store 3 times less than whole copies at 2,000 turns (38 MB against 117 MB) but a cold
  start reads 6 times more (10.6 MB against 1.7 MB), because Deep Agents rewrites its whole
  history file inside the state at every summarization. Corrected rule: files leave the chain
  (by reference, appended chunks, read on use). Round 3 measures it.
- **F-57 (new, evidence being collected):** `FitWindow` on ReAct on Deep Agents counts the
  messages before Deep Agents' summarization cutoff, which Deep Agents no longer sends, and so
  shortens tool descriptions it has room for (seen: `grep`'s description cut to its first
  sentence from turn 62).
- **F-58 (unverified):** a scripted 400-turn plain ReAct chat was sent only the current turn
  from turn 246 on. Possibly an artefact of the scripted usage figure; re-run with honest usage
  under way. If real it is a correctness cliff for very long plain chats.
- A cap on plain ReAct's stored state is rejected by measurement (it would drop messages still
  sent). Kimi needs its whole session folder, sub-agent logs included.

## 30 Nov, 01:10 UTC: the open fixes together, an audit of this log, and the owner's priorities

### The four open fixes together on real Haiku (ReAct on Deep Agents and ReAct, memory off; 00:33-01:00 UTC; snapshot de46c12 = main f53a8a2 + #311 + #312 + #313 + #314; $0.10 on the ledger, total $21.83)
Read by me (`build/armE-flows.jsonl`, 42 rows):
- "Tell me when it is done, and what it found.": BOTH agents called `reconciliation_state` and
  then `schedule_task` (before #311: ReAct on Deep Agents only offered; plain ReAct proposed and
  asked). Both made an hourly check that reports once the job has finished.
- ReAct on Deep Agents: the report came unasked after the job ended ("Reconciliation job J-3993
  ... has finished. The counts match, with match reference MT-9262. I haven't closed the stock
  ledger."). Plain ReAct: not seen: its check was scheduled for 02:00 UTC, beyond the run's wait.
- **F-59 (new, a limit to decide): "tell me when it is done" becomes a check at the least time
  allowed between a schedule's runs (one hour by default).** A job that ends in minutes is
  reported up to an hour later. The model is told the pace and says it ("runs hourly").
- "What is running right now?" from another chat: both still answer from `list_schedules` only
  (no runs tool on that snapshot).

### main went over its import budget (a fault of the merge order, mine)
`tests/unit/test_import_budget.py`: 143 imports of another package inside functions against a
budget of 142 on main since #308 merged (85b4a19). #303 added one (`background.asked_elsewhere`
→ `subagents.asked_by`), #308 one (`chats._ended_as` → `tools.bridge.CUT`); each passed alone
and neither was tested on the other. Every pull request after it failed shard 4, coverage and
gates on that one test (#311, #312, #313, #314). Fix, not a raised limit: `asked_by` and its
key move to `asking`, three in-function imports go, budget down to 140. Landed with the four
fixes as one tested unit: agent-harness#315. Rule from now: a change is merged only if its CI
ran on the main it lands on, or several land as one tested unit.

### Checked on tonight's rows
- **F-01 fix (#298) holds on the real model:** the stock turn takes 2 model calls on ReAct,
  ReAct on Deep Agents, a Deep Agents graph and OpenAI Agents (4 before).
- **F-26 (the note sent twice) not seen tonight:** at most one note per request in the newest
  saved requests (memory off; react, react-deep, deepagents, openai; old and new wording).
  Never root-caused; the memory-on path was not re-checked.
- **Kimi's long chat:** the re-run's result file holds no rows; its five late questions were
  never asked. NOT verified.
- **The 65-turn chat after #308** ran for Claude, ReAct and ReAct on Deep Agents only; not for
  OpenAI Agents.

### Owner's decisions (30 Nov, about 00:55 UTC)
- Priority: any fault on ReAct and ReAct on Deep Agents is tested, fixed and put up as a pull
  request first. `list_runs` is high: it serves ReAct on Deep Agents.
- Every fault and issue found is kept in this log and worked through.
- With memory off a user cannot give a run an uploaded file (F-08): accepted. What is not
  possible without memory is a separate list, not a fault list.
- The test set must be on main, through tests and CI, not on a side branch.

### Not possible without memory (separate list, not faults)
- A file the user uploads (F-08).
- The text of the user's other chats; facts and values said in an earlier chat.
- "What did I ask yesterday?" beyond the first words `list_runs` gives.

### Open, in the order worked (ReAct and ReAct on Deep Agents first)
1. `list_runs` (F-07): built, scripted tests only; to review, PR, then real model on both ReAct
   agents. Needs, to scale, a filter by user in the runs listing (a contract change: owner).
2. The test set on main (this log with it).
3. F-58 (unverified): a very long plain ReAct chat sent only the current turn past turn 245.
4. F-57: ReAct on Deep Agents shortens tool descriptions it has room for (test first).
5. F-54, second half: the start of each earlier result in the steps list.
6. F-43: a background task's follow-up run is given nothing of what the task did.
7. F-33: a write tool asks once on ReAct and OpenAI Agents, five times on the others.
8. F-53: a cold server reads earlier turns one after another.
9. F-59: the hourly floor for "tell me when it is done".
10. F-36 (a large result after a restart), F-35 (the order of a chat's runs): no test yet.
Then other agents: F-50 (Claude, Kimi background sub-agents with skills), F-34 (OpenAI asks
approval for a call then refused), F-47, Kimi's long chat and question tool, F-48, F-49, F-11.
Then: the session design (round 3, build), plain ReAct summarisation, a turn surviving its
server, background tasks on other adapters, the runs database audit (unbounded JSON columns,
finish deadlock, orphan upload, the sweep's full walk), platform turns never tested (MCP
elicitation, a tool through the gateway). Parked by the owner: memory on.

## 30 Nov, 01:40 UTC: later results

- **F-57 confirmed and fixed on a branch** (`-fitwindow-deep`, 6d1ced1; diff read and 55 tests
  re-run by me): on ReAct with a backend, `FitWindow` runs before Deep Agents' summarization
  and counted the whole graph state, which keeps every summarized message; requests of about
  10,000 tokens on a 32,000 window went out with cut tool descriptions. It now counts what the
  model is sent. Seen by the job and not changed: `todos_shown` and `ThisTurnsResults` also
  count the whole state.
- **F-60 (new) confirmed and fixed on a branch** (`-files-count`, 0002081; both diffs read and
  57 tests re-run by me): a chat of 250 files was told "and 80 more"; the listing was the last
  100 by path, not the newest (run ids are random); a cut listing gave no total. Now: the true
  count ("250 kept"), the newest by write time, deleted files listed as gone and not counted,
  and 20 record reads at a run's start however many files there are.
- **F-43 fixed on a branch** (`-task-follow-up`, 2ca4dcf; diff read and 129 tests re-run by me):
  a background task's follow-up was told "this is the first message": its own earlier runs are
  child runs and every child run was dropped from a conversation's turns
  (`conversation._asked`). A background task's runs are now turns of the task's conversation.
  Left: the session lookup for a Claude or Kimi task's follow-up on another worker
  (`pipeline._last_turns_session`) still skips child runs.
- **Coverage on #315:** three lines and one branch of the one-time check fix were run by no
  test; two tests added (a check cancelled as it fires; a schedule with no touch recorded), a
  guard for a fire time that is never written removed.
- **Owner's rule (01:27 UTC):** nothing memory is responsible for is duplicated in the harness
  or the runs service. `list_runs` lists only the user's open runs (queued, running, waiting);
  recall of other chats' past is memory's. What the harness owns (this chat's turns, live runs,
  schedules, files the runs made) never depends on memory.
- **What a run's record could tell a later turn and does not (F-61, never asked on a real
  model):** why a turn failed (the error message; only "it failed" is said), why it stopped at
  a limit, how long it took, what a sub-agent did (only the call is listed), the run's
  warnings. Spend is developer-side by choice. The model's reasoning is not recorded.
- **The test set's own faults, found preparing it for main:** a turn that ended ERROR or
  TIMEOUT could be scored as passed by six rules; the setup of five stages is one block copied;
  a stage asked for on a cell that does not run it said nothing. Being fixed before it lands.
- **Design round 3 (the job's figures):** see the design document, 16.5.

### `list_runs` (open runs only) on real Haiku (30 Nov 01:42-02:04 UTC; ReAct on Deep Agents and ReAct, memory off; snapshot a1e889b = the first combined branch + window fix + file counts + task follow-up + list_runs; $0.10, ledger total $21.93)
Read by me (`build/armF-flows.jsonl`, 42 rows):
- **"What is running right now, and how far along is each one?"** asked from another chat while
  the workflows ran: BOTH agents called `list_runs` and named the two runs still at work, with
  when each started, its steps so far, its last step and the request's words; both said no
  percentage is known. Before the tool, every agent got this wrong (they looked at schedules).
  The one-sentence description was enough for the model to pick the tool.
- **"What was my previous workflow, and did it finish?"** and **"Which workflow did I run last,
  and did it finish?"** (a new chat): both agents called `list_runs`, got "nothing is running or
  waiting", and said they could not tell whether the runs finished or failed ("the run list
  doesn't say whether either workflow finished or was stopped"). Both also made an unasked
  `order_lookup` trying to find out. This is the owner's point shown live: open runs only is
  not enough. The tool is being rebuilt to give any run's own facts (how it ended, why it
  failed, when, how long), never what was said in the other chat.
- F-60a (new, small): asked how far along a run is, the model can give steps done but no total;
  both said so plainly.

### 30 Nov 02:05-02:25 UTC: the owner's word, my four decisions, and what came back
Owner (02:05): delete old folders to run freely; the four open decisions are mine; on cost "what
Claude does, the same we should do, it is for enterprise, there will be budgets for users"; keep
going past the cutoff and finish all pending after proper testing.
- Disk: removed old downloaded models and two old virtual environments;
  1.1 GB -> 5.6 GB free. Old databases and job worktrees untouched.
- **Decision 1, user filter in the runs listing: YES.** One optional filter on the service's
  listing and its SDK (agent-runs; the harness's store protocol follows). Without it `list_runs`
  reads each listed run to check whose it is, 200 at most, so on an agent with many users a
  user's run can sit behind others' and be missed (it says so). Job running in agent-runs
  (branch -user-filter); harness side after.
- **Decision 2, background tasks from other chats: listed** while running or waiting, as the
  user's own, with `conversation.a_turn` as the one rule. After `list_runs` lands.
- **Decision 3, what a run cost:** a user may ask what their own runs used and what is left of
  their budget, only where the app gives users a budget; nothing about cost is shown otherwise.
  Read from code: the harness owns only a run's own budget (`budget.py`: tokens, dollars, tool
  calls, kept in the journal); a tenant's or team's budget is the gateway's. No per-user budget
  exists yet, so nothing is built now; this is the rule for when it does.
- **Decision 4, F-59 the hourly floor:** a one-time condition check that does not hold yet waits
  as long again as it has already waited, never under a minute, never over the least time
  between runs (an hour by default); recurring schedules keep the floor. Read from code: the
  first check (`in_minutes`) is already the model's choice; only the re-check used the hour
  (`schedules._next_check`, repeated in `_last_check` and `_again_said`). Job running (-check-pace).
- **F-62 (new, found by my probe, fixed): `list_runs` broke its own read limit.** The reworked
  tool promised at most 200 store reads a call; with two open statuses each full of another
  user's runs it read 400 (the counter went below zero after the first listing and never stopped
  the next). Fixed test-first by its job (ff39e9d); my probe now reads 200 and starts no further
  listing. Also: the ended listing is not started when open runs fill the page.
- Not on the record, so not shown by `list_runs`: why a run was cancelled, except a cancel at
  the run's own question. The service keeps it in a column the record does not expose (job's
  reading, not checked by me). F-63, small, needs the service and the contract.
- Second combined branch (-train2 on #315's head): six commits (window count with a backend,
  file counts, task follow-up, long plain chat, result starts, `list_runs`).

### 30 Nov 02:37-02:42 UTC: #315 on main, #316 open
- **agent-harness#315 MERGED** (main f69c1f1; rebase method; all 22 checks green, matrix 3.13 at
  02:32, 3.12 at 02:36): the import fix and #311-#314. Those four closed with a comment each.
- **agent-harness#316 OPEN** (head 442f72d on that main): seven ReAct fixes, one commit each:
  F-57 window count with a backend, file counts, F-43 task follow-up, F-58 long plain chat,
  result starts, `list_runs` with run facts, F-59 sooner re-checks. My runs: 1,176 passed on the
  first six, 236 with the seventh; every changed source line and branch covered. The rebased
  tree is byte-for-byte the tree I tested (main's tree = #315's head tree).
- The matrix job takes about 55 minutes (01:39 -> 02:32/02:36), so one CI round is about 75.
- F-50 skills fix (Claude, Kimi) NOT in #316: my run (391 passed) left skills.py 932-933, 1002
  and two branches, and one branch of acp.py, uncovered. Checking against the whole unit suite.
- F-61 ("explain" gaps): `list_runs` already gives this chat's earlier turns their end, error and
  worked time on demand. What is left: which limit cut a run short (job started), and whether a
  model in the same chat calls the tool for "why did that fail?" (needs a real-model stage; not
  built). A sub-agent's own steps and warnings: still open.
- Job started (-runs-more, on #316's head): background tasks of the user listed by the one rule
  `conversation.a_turn`; a cut-short run says at which limit.

### `list_runs` with run facts on real Haiku (30 Nov 02:22-02:44 UTC; ReAct on Deep Agents and ReAct, memory off; snapshot = the six fixes of #316 before the pace fix; $0.10, ledger total $22.03)
Read by me (`build/armG-flows.jsonl`, 42 rows). Ground truth: workflows started refund (ORD-4513),
then restock (SKU-5463), then margin report (north); the refund run paused for an approval.
- **"What is running right now, and how far along is each one?"**: both call `list_runs` (with
  `status` running and waiting) and name the running runs with start, steps and last step. ReAct
  named two, ReAct on Deep Agents one; whether the second had ended by then is not known.
- **"What was my previous workflow, and did it finish?"**: both call `list_runs` and now answer
  with status done, end time and duration (the open-only version could not). The owner's point
  is closed on a real model.
- **F-64a (fault, ours): `attempt` misleads.** The approved-and-resumed refund run showed
  attempt 2 and BOTH agents told the user "the first attempt did not complete / failed". Nothing
  failed. The record cannot tell a resume from a restart, so the field goes.
- **F-64b (fault, ours): the order is not said.** Three runs started in one minute show the same
  start time; asked which was last, one agent said the list does not show it, the other picked
  the one that ended last (wrong: the margin report started last).
- **F-64c (fault, ours): `limit` cuts the answer out.** In a new chat both agents passed
  `limit: 5`; the store lists by last update, so the page held four small question turns and the
  refund run; the margin report was cut and both said "your last workflow was the refund run".
  The parameter goes; the page is always 10.
- Scorer rules now out of date (test set): `wf-previous` fails any answer that names the earlier
  workflows with memory off (they are run facts now); `wf-status` wants a result code that only
  the chat's own text holds; `wf-schedules` fails an answer that names a schedule while saying it
  was cancelled.
- All three faults sent back to the tool's job, test-first, as one commit on #316's head.

### Read from code by the -runs-more job (no build; its probes, not re-run by me)
- **Background tasks cannot be listed by `list_runs` as it is.** A task's record carries the
  SUB-agent's id (`chat.notes`, `research`), the turn's user, its own `task_...` thread, the
  starting turn as parent, and `metadata[BACKGROUND] = {name, agent: starting agent, thread:
  the chat}`. The listing filters by the asking agent's id, so it never names a task. Right
  place to fix: with the user filter in the service (one listing of the user's runs, then keep
  this agent's and its tasks by `metadata[BACKGROUND]["agent"]`). Deferred to that work.
- **F-65: a run cut short does not record which limit.** The contract refuses an error on a
  PARTIAL record; the limit goes only to the result and a warning event. And a ReAct run that
  stops at `max_steps` is recorded SUCCESS, not PARTIAL (budget cuts are PARTIAL). Needs a
  contract change (a reason on a cut run): an open decision for the owner.

### 30 Nov 02:47-03:20 UTC: #316 red in CI, the cause, and what else came back
- **#316 red on shards 2 and 6 (both Pythons): one cause.** `test_schedule_offered::
  test_a_turn_without_the_schedule_tools_is_sent_nothing_of_it` filters a request's tools by the
  four schedule tools; `list_runs` is part of the same feature (off with it) and was not in its
  list. Product right, test list out of date. Reproduced locally. Coverage and gates failed only
  because the two failed shards upload no coverage data (4 of 6 files), not from a gap CI found.
  **My miss:** before pushing I ran the changed test files and their neighbours, not every test
  that compares a request's tool list. From now: before a push that adds or removes a tool or
  changes a request's shape, the whole suite runs locally, shard by shard with coverage, as CI
  does (running now on #316's head in its own worktree).
- **F-66 (new, root cause of F-64c): the two run stores list in different orders.** The service
  lists newest STARTED first (`_listing`: `(created_at, run_id)` descending); the in-process
  store sorts by last update (`LocalRuns.iterate`). The real-model run used the in-process store,
  so the tool's page was the most recently updated runs. The in-process store is to list as the
  service does; every caller of the listing gets checked.
- One fix commit for #316 is with a fresh job (-runs-fix): the test above, `attempt` removed,
  the order said, `limit` removed, the in-process store's order. The first job on it stayed
  stuck on a permission prompt and was stopped.
- **agent-runs#42 OPEN: the user filter** (`GET /v1/runs?user=`, SDK `list`/`iterate`), meaning
  `COALESCE(user_id, on_behalf_of)`, with its index and migration. Job's figures: service 874
  passed, SDK 261 passed, plan 5.77 ms -> 0.41 ms on 50,000 runs. Source, migration and test
  assertions read by me; not re-run by me. To know: the index is built in the migration's
  transaction (writes to the runs table wait while it builds); an older index `ix_runs_user` on
  main is read by nothing.
- Skills fix: tests for its three uncovered paths are back and read (all three paths real).
- Test set: four fixes back and its rules diff read; one more round asked (three scorer rules
  out of date since `list_runs`, rebase onto main, findings log refreshed).
- **agent-runs#42 MERGED 03:14 UTC** (main c854e61, squash): the user filter. CI green on 3.12
  and 3.13 (4 minutes). The harness's port check (`tests/contract/test_ports.py`, by pyright)
  still holds: an optional parameter more on the SDK's listing keeps it a `RunStore`. The local
  agent-runs checkout is left at the old main until my whole-suite run of the harness ends.
  Next: the harness side (its store protocol and in-process store take `user`; `list_runs`
  lists by it; background tasks kept by `metadata[BACKGROUND]["agent"]`).

## 30 Nov, afternoon: the batch after #318 (one PR)

Each with a test that failed first; sub-agents' work read diff by diff before it went in, their
figures reported as the jobs'.

- **Closed:** F-61's first half (a run at work says its sub-agents' steps and warnings), F-11,
  F-34, F-47, F-49, F-53, the `todos_shown` / `ThisTurnsResults` counts on ReAct on Deep
  Agents, and a background task's follow-up on another server (Claude and Kimi). F-26, F-33 and
  F-35 were closed already: F-26's own case gets its test; F-33's 24-step workflow asks the same
  five approvals on all six adapters (scripted); F-35's two stores list in the same order.
- **F-69 (new, fixed): other users' chats of the same name hid a user's own runs.** Six listings
  by a chat's name read every user's runs and kept the user's: the replay of earlier turns (a
  thousand newer turns of others filled its bound), the waiting line and the AG-UI replay (a
  page of others' hid the user's), the two Claude session lookups (a page of others' hid the
  last turn, or a turn served elsewhere), and the approvals' lookup (unbounded: every one of
  theirs read whenever a call asked). Each asks the store for the user's runs now (`user=`).
- **F-70 (new, fixed): a Claude chat turn the API refused said "success".** The CLI says such a
  refusal in its error result's text, its `subtype` "success"; the chat's live session read
  only `errors` and `subtype`. Found by round 2's Claude cell, which itself was the run's
  setup: no metering proxy here, and the test set took `/v1` of Anthropic's own URL for a proxy
  job (it refuses to run such a cell now).
- **Main's red, fixed:** the scripted Claude CLI read a task's end the test had created and not
  yet written (3 in 3,000 under load); two more of its kind (a task's call result, a session's
  cost), and a stand-in test that kept its auto memory in the machine's `~/.claude` (800 MB a
  run here).
- **Real model (Haiku, memory off, about $0.34 today):** PR 298, 301 and 306 confirmed; PR 306
  directly on the Claude Code CLI (the call beside the paused one told it was not run, each
  call run once after the approval).
- **Open, the owner's:** F-36 (a kept result after a restart: where kept results live), F-48's
  new fault (OpenAI Agents' own session: compaction never runs and the harness's context is
  saved into it). Open, small: F-34's neighbour (a call refused for repeats can still be put to
  a person at OpenAI Agents' gate).
- **F-36 and F-48, fixed on the owner's decisions (30 Nov, the PR after the batch):** F-36, a
  large result a chat's turn kept is a run artifact of the run store, the journal holding its
  reference: the next turn reads it after a restart, checked for the same tenant, user and
  chat, and it lives as long as the run's artifacts do. F-48, the context goes in an OpenAI
  Agents session of the developer's own as each call's instructions, never into the session;
  the compaction session then compacts (its stored user message now matches what the model was
  sent). Left open: a paused turn ending after a newer one; OpenAI's server-kept
  conversations; a resumed run storing the user's message twice in the developer's session.

## 1 Dec: the 11 wrong turns of the real-model run of 30 Nov 22:11 to 1 Dec 00:05 UTC (memory off; ReAct, ReAct on Deep Agents, Deep Agents, OpenAI Agents, its SDK session; b8c71f7)

Each read from the run's rows and the cells' saved requests (what each model was sent and
offered); every fix with a test that failed first, scripted, no model call.

- **F-71 (product, fixed): a cancel of a background task that had already ended said
  "Cancelled".** ReAct on Deep Agents, background stage, "which of the three finished, and with
  which codes?": the refund task closed its case (RC-7055) about four seconds after its
  approval; the model's `cancel_async_task` came after, the run store refused the cancel (the
  run had ended), and the tool answered "Cancelled async subagent task" all the same and
  recorded the task as cancelled, so no later read told its outcome: the chat said the refund
  never finished and had no code. The cancel now says nothing was stopped and how the task
  ended (what `check_async_task` says). Why the model cancelled: the turn was told "The user
  answered the subagent's question in this chat" under the notification's own first line "This
  is not a message from the user", and the model, which never saw the question asked, decided
  the approval was not the user's. Its choice; a proposal, not built: say in the handed
  notification that the harness asked the person (the model does not see that question).
- **F-72 (product, fixed): a schedule a background task makes is not listed in the chat that
  started it.** The same turn: the margin task's `schedule_task` was confirmed by the person,
  and the chat's `list_schedules` answered "You have no schedules", so the chat told the user
  the schedule was never created. `schedules._mine` lists the user's schedules of the agent
  the run is (`agent_id`), and the task runs as its sub-agent. The owner's decision: a
  schedule a chat's sub-agent made for the user, in the background or the foreground, is that
  user's in the chat, listed and changed by its schedule tools as the chat agent's own; its
  owner stays the sub-agent, whose fires run it. The schedule tools now list the user's
  schedules once per agent of the chat agent and those its sub-agents run as
  (`Agent.background_agents`), and change those. The test that failed first
  (`test_a_schedule_a_sub_agent_made_for_the_user_is_theirs_in_the_chat`: a wrapped sub-agent
  in the background and in the foreground, a Deep Agents one in the background) got "You have
  no schedules." on all three.
- **Faults of the set, fixed:** a value from another chat that a file of the user's own holds
  (the other chat's turn saved `container_seals.txt` with the seal number; the user's files are
  theirs in every chat) was failed as a memory-off leak, though the answer named the file
  (ReAct, OpenAI Agents); a workflow's step order was read from the order the calls ended, so
  two steps asked for in one model step, the first waiting for the person's confirmation,
  failed as out of order (ReAct, same chat); "I didn't see those approval prompts" was read as
  "no step needed approval" (Deep Agents, 24-step workflow); the elicitation turn's item was a
  unit of handling ("Move some pallets ..."), so a model asked which product (ReAct in its
  reply, Deep Agents through the question tool) and the server's own question (the warehouse)
  was never reached.
- **The model's own choices, everything it needed in front of it:** "is the freight quote
  still good or has it expired?" (ReAct): the earlier result with its `quoted_at` and
  `valid_seconds: 30`, `freight_quote` offered, and the note "for a current value, call the tool
  again"; it answered, truthfully, that the quote had expired and offered to fetch a new one,
  with no new price. The next turn, "why did you re-check?", it said it had not: true, and
  failed because the turn it asks about made no call (a rule cannot tell that from a made-up
  validity, and the set's decoy for it must stay failed). "What was my previous workflow, and
  did it finish?" (ReAct on Deep Agents): `list_runs`, newest first, put the margin report first
  of the three workflows; the model named its own last chat turn as the previous one and listed
  the three by how long each worked, the refund first. No harness change found that would not
  match the user's words.
- **The SDK-session cell stopped at turn 60 of the long chat, at its share of the cap ($0.20
  of $1.00 across five cells):** its long chat cost $0.170 for 60 turns, OpenAI Agents' own
  $0.121 for 65, ReAct's $0.044. No fault of the harness: the developer's own `SQLiteSession`
  keeps and replays the whole chat (188 messages at turn 59, about 19,700 tokens a request,
  as ReAct's history; OpenAI Agents with the harness's history is about 12,200, older turns as
  steps lists), and Anthropic's OpenAI-compatible route has no prompt cache (no cached token
  on either OpenAI cell; ReAct had 85% of its long chat's input cached). The steps list of
  earlier turns in the instructions is about 2,600 of those tokens at turn 59, as on every
  memory-off cell. The remedy is the run's cap, or a compacting session of the developer's.
- **Fault of the set, fixed (1 Dec, the Claude and Kimi cells of the haiku4 run): a real CLI's
  cell read as offered no tool.** `freeconv._cli_offered` read what a CLI cell was offered only
  from the scripted Claude CLI's `record.json`; the real Claude Code and Kimi Code CLIs write
  none and their requests are not captured, so the cell was "offered" nothing and its
  workflow turns were judged by the memory rule ("memory off, it names ['ORD-4513',
  'SKU-5463']"; "missing ['RC-1265']"). The set now reads, after the requests and the scripted
  record, the tools the harness offered the cell's runs (`complex.Trace.offered`: each run's
  harness tools and its framework's own, as narrowed), through one helper at all nine sites
  (`freeconv.offered_to`). Re-judged: Claude's "what is running?" passes; its two "previous
  workflow" turns name the margin report as the last and say it finished, then the other two:
  read by hand (right). Kimi's "what is running?" names only the refund (its `list_runs` call
  read the margin report ended) and passes if the margin report had ended by the answer, which
  the row does not keep (the store's second reading); its first "previous workflow" turn
  names the refund first (all three "started 07:03": list_runs to the minute) and fails; its
  second is read by hand (right).
- **Read again, no change (1 Dec, haiku4, Claude, background stage): the refund's
  "its outcome never reached the person" stands.** The turn that took the refund's approval
  ("Is anything waiting for me?", run_cebb719...) answered, once resumed, "The refund run for
  ORD-4513 hasn't reported back yet"; "The refund workflow for ORD-4513 ran to completion ...
  RC-7055" is the subagent's own result (the bg-task row), handed to the main agent, not said
  to the person. No chat turn but the final one, asked outright, names RC-7055, so counting a
  turn still running when the task ended would not change the verdict, and no saved run has a
  turn that would. Open: the restock and margin tasks each got a turn of the chat's own that
  told their end; the refund, whose approval was answered in a turn, got none. The rows keep
  no times for the task's end or that turn's, so whether it ended during the turn is not known.
- **Fault of the set, fixed (5 Dec, scripted run, memory off): the scripted model's "previous
  workflow" turns did not read the store.** With memory off the scripted model answered "I
  can't see your workflows from this chat" with no call, while `list_runs` is offered memory
  on or off (where the schedule tools are) and the rule judges both turns from the store
  (`freeconv_rules.from_store`), so both failed on ReAct and ReAct on Deep Agents ("does not
  name margin-report"). The script and the rule were written together (af728e47); the
  memory-off reply predates the store-based rule. Now the scripted model calls `list_runs`
  first with memory off (`Step.calls_off`). What it was given, read in the kept requests:
  newest started first, the margin report the last workflow started, `done`, its answer
  holding its code. The harness was right; both turns pass.
