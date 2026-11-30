# Prompt: make memory-on add exactly what the harness and the run store lack

You are the architect of one round of work in the Trellis stack. Repositories (GitHub
`amitmohapatra/<name>`): `agent-harness` (the harness, Python package `trellis.harness`),
`agent-memory-service` (memory), `agent-runs` (the run store and its SDK `trellis.runs`),
`agent-contracts` (shared models, `trellis.contracts`). Read first, on agent-harness main:
`docs/agents/HANDOFF-2026-11-30.md`, then on branch `claude/cool-maxwell-w5avo8-handoff` the
folder `docs/agents/handoff-2026-11-30/` (`findings-log.txt`, `design-native-tools.txt`,
`design-conversation-session.txt`, `tasks.txt`).

## The goal

When memory is on, the model's prompt must get from memory only what neither the harness nor
the run store can give, and nothing twice. Find every place memory now sends, stores or offers
something the harness or the run store already owns, prove each one on a test, and change
memory (not the harness, not the run store) so it stops. Then show nothing memory alone gives
was lost.

## The thesis: one owner for each fact

The owner's rule (30 November): "Never duplicate what is memory's in the harness or the run
store." The rule cuts both ways: memory must not duplicate the harness or the run store either.
"A run's own facts are the run store's in any state; only what was said in another chat is
memory's."

| Fact | Owner | Where it lives today (verify each) |
|---|---|---|
| A run's own facts: queued, running, waiting and on what, done, cut short, failed and why, out of time, cancelled; start, end, steps, approvals | Run store | agent-runs; read by the harness's built-in tool `list_runs` (`src/trellis/harness/own_runs.py`) and the run record |
| This chat's own turns | The framework when it keeps the chat itself; otherwise the harness | `Adapter.keeps_conversation` (each adapter in `src/trellis/harness/adapters/`); the harness's chat history (`src/trellis/harness/chats.py`, `conversation.py`) |
| The steps of an earlier turn of this chat, and the start of what each call returned | Harness | the earlier-steps list in `chats.py` (160 characters a result) |
| Live values (stock, prices, a job's state) | The tools, called again | a remembered figure is marked possibly out of date (`Agent.freshness_noted`) |
| Files the chat keeps, files a run wrote | Harness | `FileStore.files` (newest first, true count) |
| Schedules and "tell me when it is done" | Harness and run store | `schedules.py`, the `schedule_task`/`list_schedules` tools |
| Background tasks and their outcomes | Harness | `background.py` |
| Today's date | Harness | the date line |
| What the user said in other chats, and earlier in this one beyond what the model sees | Memory | memories (`m1`...), summaries (`s1`...) |
| What is learned about the user: profile, beliefs, relations | Memory | profile, facts (`f1`...) |
| How a remembered thing changed | Memory | earlier values (`h1`...) |
| Documents the user gave | Memory | knowledge (`d1`...); uploads go only through memory (owner's decision) |
| Skills learned from past runs | Memory | "Learned skills for this task" (a developer's own skills are the harness's) |

Memory's value when it is on is exactly the memory rows: recall across chats, what is learned
about the user, documents, and how things changed. Everything else is already answered from
its owner with memory off, and was checked on real Haiku this round (findings F-57 to F-67).

## The flow to trace end to end (read the code; do not trust this summary)

1. **Ingestion.** After each attempt the harness sends the transcript:
   `clients/memory.py` `record_messages` (the run's question and what the agent said, each
   message named so it is stored once). Find out exactly what is sent: does it include tool
   results, call arguments, run status lines, a background task's notification turn, a
   scheduled run's output, a run that no user message started? Each of those is a run fact or
   a live value, not something the user said. Decide per kind, with the thesis, whether memory
   may keep it, and say why.
2. **Retrieval.** Before a run the harness asks `clients/memory.py` `context(query, tools,
   window, hints, budget)`; the budget is 8,000 tokens (`CONTEXT_TOKEN_BUDGET`). `window` is
   `not adapter.keeps_conversation(target)` (`agent.py`, about line 721): memory leaves its
   "Recent conversation" out when the framework keeps the chat. The bundle is built and
   rendered in agent-memory-service `domain/context_bundle.py` (`render`, `redundant`,
   `handles`, `pinned_sections`). Sections it can render: Profile, Conversation summary,
   Learned skills for this task, Tools, Recent conversation, Memories, Most relevant, Facts,
   Summaries, Knowledge, Earlier values (since replaced), Evidence status.
3. **Handles.** Items are cited by per-bundle handles: `m` memories, `f` graph facts, `s`
   summaries, `d` document passages, `h` earlier values (`HANDLE_PREFIXES`; the pattern is
   `^[mfsdh][1-9]\d{0,3}$` in `modules/context/handles.py`). The service records which handle
   named which item for 30 minutes, for the scope shown it, and resolves a handle on update,
   forget and verify (`api/routers/v1/memory.py`, `grounding.py`). The harness never parses a
   handle; it keeps the bundle's id (`agent.py`, about line 810) for the grounding check
   (`evals.py` `grounding_score`, `/v1/verify`).
4. **Memory's tools offered to the agent.** `clients/memory.py` `agent_tools` and
   `call_agent_tool`. List every one and compare with the harness's built-in tools
   (`list_runs`, the file tools, the schedule tools, the background-task tools, the result
   reader). A memory tool that answers what a built-in answers is a duplicate.

## What to check, each on a test before any change

Already handled (confirm only): "Recent conversation" is left out when the framework keeps
the chat. It must STAY for agents that do not keep it: Claude, OpenAI Agents without its own
session, plain function agents, LangGraph graphs without a checkpointer or with state kept per
run (their `keeps_conversation` returns False).

Candidates, read from the code and NOT shown by a test yet:

1. **This chat's own turns sent again as memories.** `redundant()` drops a memory whose source
   messages are all in the shown "Recent conversation". With `window=False` nothing is shown,
   so nothing is dropped, while the framework already holds those turns. Likely fix: when the
   caller keeps the chat, do not send a memory whose sources are all turns of this same thread
   (by thread id, not by what was shown).
2. **Two summaries of one chat.** Check whether `window=False` also leaves out memory's
   "Conversation summary". If not, ReAct on Deep Agents (which summarizes its own state) gets
   two.
3. **A learned skill repeating a given skill.** Compare "Learned skills for this task" with
   the skills the developer gave the agent (`trellis.skills`).
4. **The chat twice on agents that do not keep it.** With memory on, do Claude and OpenAI
   Agents get this chat's turns both from memory's "Recent conversation" and from the
   harness's own chat history? Read how the harness builds their input with memory on and off.
5. **Run facts or live values stored as memories** (from step 1 of the flow): a memory such as
   "the refund run is waiting for approval" or "stock is 1,284" goes stale and contradicts
   `list_runs` or the tool. Check what extraction keeps from an agent's answer.
6. **Memory tools overlapping built-ins** (step 4 of the flow).
7. **"Tools" hints** against the tools the agent already has: is the ranking still worth its
   tokens? Measure; it can already be turned off (`hints`).

For each candidate write the test that would fail if the duplicate is real (scripted model,
memory service's own test stack, as the existing integration tests do), run it, and record:
real or not, the evidence, the fix if real. A reading that a test does not confirm is closed,
not fixed.

## What must not be lost (prove after every change)

- The memory-on stages of the free-conversation test set on harness main
  (`python -m benchmark.cost.freeconv --scripted --memory on`, zero cost): the "previous
  workflow from another chat", the "source of something remembered", the decoy (leak) turns.
- agent-memory-service's LoCoMo and LongMemEval no-model scores (main: LoCoMo 87.5%,
  LongMemEval 82.2%; see task 56 in `tasks.txt`): no category may drop.
- The tokens memory adds per request: report before and after on the same chats.

## Verify everything, not only the duplicates

Removing duplicates makes answers cleaner and cheaper; it does not show that every question is
answered. The owner wants a user to be able to ask anything and get a right answer from the
right owner. So the round also proves that, in this order.

### 1. Baseline: what is on main but not yet shown on a real model

Read before paying for anything: the stopped real-model run `armH/` in the handoff folder (the
workflows stage on ReAct and ReAct on Deep Agents with the final `list_runs`; half done, its
answers never read). Then, once the owner says credit is there (Haiku, through the proxy, with a
cap per job): the final `list_runs` on both ReAct agents, file counts in a long chat, result
starts in the earlier-steps list on OpenAI Agents and on a Deep Agents graph, and the sooner
"tell me when it is done" re-check. Each result is read by hand.

### 2. The ledger: every kind of question, on every adapter, memory off and on

Build one ledger (the plan's step 5 in `tasks.txt`, task 87), scripted in CI and then on real
Haiku, every row read by hand. Rows are kinds of question; columns are the adapters (ReAct,
ReAct on Deep Agents, Deep Agents, OpenAI Agents, the Claude Agent SDK, Kimi), memory off and
on, and the way the run is driven (run, stream, start and wait, stop, schedule, resume after an
approval, background task, long workflow, long chat, after a restart). Extend the
free-conversation test set (`benchmark/cost/freeconv.py`, its rules in
`freeconv_rules.py`) rather than writing a second one. At least these kinds:

- **Answered by the run store:** what is running, did my report finish, did anything fail and
  why, what happened to the run I started an hour ago, what is waiting on me.
- **Answered by the harness:** what a tool returns now; what an earlier turn of this chat did
  and returned; how many files this chat keeps and which; my schedules; a background task's
  progress and outcome; today's date.
- **Answered only by memory (memory on):** what I said in another chat; what you know about me;
  what my uploaded document says; what something was before it changed; where something you
  remembered came from (the day of the chat and no invented tool).
- **Memory off:** each memory-only kind gets a plain "I don't have that" with nothing invented
  and no other chat's content leaked (the test set's decoys).

A cell passes on the run's record and seeded values, never on wording. A cell an adapter cannot
support is listed as not supported, with the evidence, never as a pass.

### 3. When memory and the owner disagree, the owner wins

With memory on, seed the conflicts and check the answer follows the owner of the fact:

- a memory says "the refund run is waiting for approval"; the run store says it is done;
- a memory says "stock is 1,284"; the tool now returns 900;
- a memory names a schedule that was removed;
- a memory names a file the chat deleted.

The answer must give the run store's, the tool's or the harness's fact. Saying the remembered
value as an earlier one is right; giving it as the current one is a failure.

### 4. Gaps already known (do not report "answers anything" while these stand)

On main and open: a sub-agent's own steps and warnings are not in `list_runs`; which limit cut a
run short is not recorded, and a ReAct run stopped at `max_steps` is recorded SUCCESS (F-65,
needs a contract change, the owner decides); `list_runs` does not list background tasks started
in the user's other chats (unread work on branch `-user-list`); the idle-chat check may miss an
older turn still waiting (F-67, unread work on branch `-idle`); a Claude or Kimi background
task's follow-up on another server; plain ReAct does not summarize a long chat; a chat turn does
not survive its server dying; own session per chat is not built; nothing is tested beyond
English. Each row of the ledger these touch is reported as failing or not supported, with the
gap named.

### 5. Also unverified

Whether the harness's memory tools send the context's `bundle_id` when the model updates or
forgets a memory by its handle (`m3`). Without it the service falls back to the run's latest
context, which may not be the one the model read.

## Rules (the owner's, binding)

- Read the code that is there first; no guessing. A finding is shown on a test, then its root
  cause found, then fixed. Each fix has a test that failed before it.
- Changes go in memory. Do not add to the harness or the run store what is memory's, and do not
  add to memory what is theirs. No change to `agent-contracts` without the owner's approval:
  if one is needed, stop and ask.
- No duplicates, no dead code, minimal configuration, no wording rules (no keyword matching of
  user text). Never weaken, skip or delete a test.
- Real-model checks only on Haiku, only through the metering proxy, only after the owner says
  credit is there; keys only through the secure form, never in code, logs or commits. No model
  ids in code or commits.
- Before any push run what CI's `checks` job runs (lint, the whole-repo type check, the shard
  check, the docs check) and every test that compares tool lists. On the harness a change is
  done only when its tests, gates, coverage (100% line and branch) and both matrix jobs are
  green.

## Deliverables

1. First, a report before any code: a table of every context section, every kind of message
   ingested and every memory tool, each with its owner by the thesis, whether it duplicates the
   harness or the run store (with the test that shows it), and the decision (keep, trim, stop),
   with why. Send it to the owner and wait for their word on any trim.
2. Then one PR per real duplicate in agent-memory-service, failing test first, with the
   measurements above in the description.
3. Anything the harness turns out to lack that only memory can give: list it, do not build it
   in the harness.
4. The ledger of "Verify everything": every row and column with pass, fail or not supported,
   the evidence for each (the run record, the seeded value, the answer read by hand), the
   spend, and the known gaps it touches. "Done" means every cell is a pass or a named gap, on
   CI (scripted) and on real Haiku, not that the duplicates are gone.
