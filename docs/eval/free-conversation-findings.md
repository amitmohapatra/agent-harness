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
  (`/var/tmp/cons/freeconv-stack/PAID_STAGE_RUNNING`, `PROOF_RUNNING`).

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
- Root cause, by the build's scripted reproduction (scratchpad/freeconv/tools/f31.py, five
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
the ReAct cell (/var/tmp/cons/freeconv-paid/01/requests/react-memory-off.background.jsonl, 13
requests) and the rows (/var/tmp/cons/fc-run/build/fc-bg-off3.jsonl):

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

Tests: tests/integration/test_react_background_approval.py in /var/tmp/cons/taskapproval-agent-harness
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
- Seen: react and claude, memory off. Evidence: /var/tmp/cons/freeconv-paid/01/requests/react-memory-off.background.jsonl, request 8:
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
/var/tmp/cons/tasktools-agent-harness (tests/integration/test_background_parity.py, commit
ff33548, tests only). Nothing here was run on a real model.

| Adapter | Start, check, update, cancel, list | Told when it ends, unasked | A task's question reaches the person | A running task survives a restart |
|---|---|---|---|---|
| ReAct with sub-agents | yes (tests) | yes: the chat's own turn when idle | yes in the tests; faults F-40 to F-42 on the real model | no: it ends failed |
| ReAct with `backend=` | same code; needs sub-agents too; NO test | no test | no test | no test |
| A Deep Agents graph you build yourself | the harness's tasks: no. Deep Agents' own remote sub-agents: yes, with a server | remote only | no | remote only, shared checkpointer |
| A LangGraph / create_agent graph you build | only with Deep Agents' own middleware added by hand and a server | same | no | same |
| OpenAI Agents | no. The SDK has no background run | no | no | no |
| Claude | its own background agents: start and stop; no check, list or update tool found | partly: the reply to its own turn reaches nobody; the next user turn has it | yes (tests) | no: ends with the process, the next run is told |
| Kimi | its own: start, stop; output and list tools exist, no test | partly, as Claude | yes (tests) | no, as Claude |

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
