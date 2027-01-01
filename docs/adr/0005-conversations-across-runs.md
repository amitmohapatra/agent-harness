# 0005. A conversation across runs: history where nothing keeps it, busy-conversation modes, one id per message, the framework's session continued

**Status:** Accepted (2026-10-30). Amends [ADR 0003](0003-automatic-features.md) point 6. The
ownership it sets stays as it is; this ADR fills the case where no owner exists. Amended
2026-11-29: point 1's replay is bounded by the model's window, not by a count of turns
([below](#amendment-2026-11-29-the-replay-is-bounded-by-size-not-turns)). Amended 2026-12-30:
a kept session continues on its own engine only
([below](#amendment-2026-12-30-a-kept-session-continues-on-its-own-engine-only)).

## Context

ADR 0003 point 6 says who keeps a conversation's history across runs. When the target keeps a
thread of its own (a graph with its own checkpointer, an OpenAI Agents `session`), the
framework keeps it. Otherwise the memory service's window keeps it. `ReAct` checkpoints per run
(`thread_id` is the run id) on purpose. Each conversation is scoped by its tenant, its user and
its thread (`identity.conversation_key`). Reading the code at `main` showed four gaps:

* **Memory off.** In that case nobody owns the history. `Agent.window` is never asked, and
  `runtime.history` stays `None`. A follow-up to `ReAct`, to a graph without a checkpointer, to
  an OpenAI agent without a `session`, to a function, to Claude or to an ACP agent reached the
  model without the earlier turns. The run store already holds every turn's question and answer
  (`RunRecord.input`, `.output`), so the data exists.
* **A busy conversation can only queue.** `Turns` (the in-process lock per conversation) and
  `start()`'s `concurrency_key` make a second message wait. Nothing lets that message cancel
  the working run (the run can be cancelled, through `agent.cancel`). Nothing lets the message
  join the working run either, even though LangChain middleware (`before_model`), OpenAI
  Agents (`RunConfig.call_model_input_filter`) and Claude (`PostToolUse` hooks) all have a
  hook between steps.
* **Message ids differ by place.** The AG-UI text id is `{run}.{attempt}.m`, so it changes on
  every attempt. A tool result's id is `result_<call>`. The memory service stores messages
  under `source_message_id` values that depend on position and attempt, and holds no id the
  stream also uses.
* **Claude and ACP sessions end with the run.** The session lives in the run's journal
  (`Journal.session`, `.transcripts`: `bridges.claude.JournalSessions`, `acp.py`'s
  `session/resume` and `session/load`). It is resumed only within the run, after a pause. The
  conversation's next run starts a new session.

## Decision

1. **The owner stays the same, and the gap gets a reader, not a store.** With memory on,
   nothing changes. With memory off, and only where the framework keeps no thread of its own
   (`thread_store` is `None`, or is the memory thread the run no longer has) and no session
   continues (point 4), the run's history is the conversation's earlier turns from the run
   store (`conversation.earlier`). Those turns are each run's question and answer, from the
   same agent, tenant, user and thread: at most 10 turns, oldest first (*amended 2026-11-29:*
   as many as the model's window holds, [below](#amendment-2026-11-29-the-replay-is-bounded-by-size-not-turns)). A cancelled turn
   contributes its question alone. A target that takes messages gets them as its own: LangGraph
   messages, OpenAI Agents input items, and `agent.history` for a function. Claude and an ACP
   agent get them in the context's text. No new store is added, and none of these is a
   fallback chain: each target has exactly one source.
2. **`mode=` on `run` and `stream`** decides what a message to a conversation that is busy in
   this process does:
   * `queue` (the default) waits, exactly as before.
   * `interrupt` cancels the working run with `agent.cancel` (reason `INTERRUPTED`). The new
     run then takes the conversation's turn and continues from it.
   * `steer` gives the message to the working run at its framework's next step, and that run's
     answer becomes the new run's answer. The new run's record ends `SUCCESS` with that answer.
     Its stream carries the answer under that answer's id. The steer hooks are LangChain
     `before_model` on the harness's `HarnessTools` (so `ReAct` and graphs built with
     `middleware()`), OpenAI Agents `call_model_input_filter`, and the Claude Agent SDK's
     `PostToolUse` `additionalContext`. A function, an ACP agent, and a graph without the
     harness's middleware declare `Adapter.steers(target) == False`. On those, `steer` waits as
     `queue` does, and a warning says so once per agent. A message the working run never took
     (it ended first, or ended without an answer) runs as its own turn.

   `start()` queues as before, through its `concurrency_key`. A worker's run is not held in
   process, so `mode` has nothing to act on there.

   *Amended (chat order across processes):* the turn is the run store's, not only the
   process's, and there is one ordering mechanism: the conversation's line
   (`trellis.harness.line`), of which `conversation.Turns` is the part in this process (the
   separate in-process lock is gone). A direct turn of a conversation takes the
   conversation's `concurrency_key` too; agent-runs creates each run of a key in its place —
   under the key's transaction lock, in the one statement that follows it, after the key's
   running and queued runs — and a claim takes a queued run only while no run placed before it
   runs. The harness reads the place agent-runs gives the run (`RunRecord.placed_at`: its
   start, or its latest answer's `recorded_at`; `runs.place`), never recomputing it, lists the
   line by its own key (`concurrency_key`), and waits for the run just ahead: a local one until it leaves the line, one
   elsewhere by following its event stream (shared, capped: `line.Followers`). A conversation's
   starts leave one process in the order they were sent (`Turns.accepting`). `interrupt`
   across processes needs no new call: the message's run names the run it interrupts in its
   metadata, the process holding that run sees it as it renews the hold and stops the run
   itself, and the message waits behind it in the line — no overlap, at the price of up to one
   hold renewal (20 s). `steer` cannot reach a run in another process, so it waits as `queue`
   does, said once per agent. Set aside: a run started `QUEUED` and claimed by its own process
   (a claim of one named run is a contract change); a cancel the store asks of the holder
   (changes the cancel endpoint's documented behaviour; parked on the `-chat-order-cancel`
   branches, not needed). *Amended again (2026-11-14, approved):* the place is returned by
   the store as a field of the run (`placed_at`, optional and read-only) and the run listing
   takes `concurrency_key`: the harness no longer reads answers to compute the place, nor
   another user's runs on a thread named alike.

## Amendment 2026-11-29: the replay is bounded by size, not turns

**Before.** Point 1 kept at most 10 earlier turns (`conversation.EARLIER_RUNS`), read from one
listing page (50 runs) of each ending, and then, for `ReAct` with a known window, fitted them
to the conversation's token budget (`Agent.conversation_budget`, `conversation._fitted`).

**Why it changed.** With memory off, a chat on `ReAct`, on `ReAct` with a Deep Agents
capability and on an OpenAI agent without a `session` forgot its own turns after 10: 14 to 20
turns after a freight quote the model answered that it had sent none, on a request of about
6,600 tokens. Nothing about size forced it; the count dropped turns the window had room for.
Memory off means the conversation is the framework's to hold, and where the framework keeps
no thread the harness replays it: it should give what the framework's window holds.

**Now.** Where the harness replays a conversation from the run store, what it replays is
bounded by size, never by a count of turns:

* The bound is the conversation's budget (`conversation.replay_budget`):
  `Agent.conversation_budget` where the model's window is known; where it is not,
  `conversation.EARLIER_TOKENS` (16,000 tokens: half of the smallest window the harness offers
  its long-task tools in, `automatic.MIN_WINDOW`). It is spent as before (`_fitted`): the
  newest turn always, no gap, the oldest off first.
* What the request holds beside the replay is counted, so the replay alone never sets off a
  target's own summarization (`ReAct` with a Deep Agents capability summarizes from 85% of the
  window, and its summary lives in the run, which ends with it): one owner of the window. Two
  parts were not counted, and with the replay sized by the window each made a long chat spend
  a summary call on every turn (scripted, 32,000-token window): the graph's own tools (Deep
  Agents' file, planning and helper tools, in no toolbox of the run: from the 68th turn of a
  chat of 250-token turns), and, with memory off, `## This conversation`, which lists the
  turns the replay holds (from the 110th turn of a chat of 100-token turns). The budget now
  counts a graph's own tools wherever the harness holds none of them back: a graph without
  its middleware (a Deep Agents graph of the developer's own summarized every turn from the
  79th the same way), or `ReAct` that summarizes. With memory off it keeps out the whole
  pushed context's budget: the front end's part, and memory's part, in which
  `## This conversation` says the newest turns that fit (`chats.facts_budget`; its *latest*
  turns past it). The turns are chosen before the facts are said, so the turns' choice keeps
  the whole context budget out; what the front end's context and the facts leave of it
  unused goes to the newest turns whole (`Agent.unused_context`): on a 6,000-token window the
  newest turn's figures are still replayed whole.
* The listing pages on, a page of 50 runs at a time per ending, until the turns read are past
  the budget or the conversation's start is reached, at most 20 pages per ending
  (`EARLIER_PAGES`: 1,000 runs, a bound on one turn's reading where many users share a thread
  name). Each run is read once per agent (`Agent.earlier_turns`), so a turn of a 100-turn chat
  in the process that ran it lists 4 pages and reads 1 run.
* The turns a replay holds (`conversation.ended`) are also what `held` checks the framework's
  RAM store against, and what `## This conversation` lists with memory off (its *latest* turns
  where older ones are past the budget).
* A framework that keeps its own thread (a checkpointer, an SDK session, a CLI session) is
  untouched: the harness still replays nothing over it. No setting was added.

## Amendment 2026-12-30: a kept session continues on its own engine only

**Before.** Point 4's kept session was handed to whichever engine ran the conversation's next
turn. After an agent moved from Claude to an ACP agent, that agent was given Claude's session id,
could not resume it, and, a session being there, was given no earlier turns either.

**Now.** The run's journal records the engine it began on (`Journal.engine`, its adapter's
`Adapter.name`). A session another engine kept is not continued: the turn starts a session of its
own and is given the turns by point 1, as where none was kept. One kept by a release that recorded
no engine is continued as before. A run under way on another engine is refused
(`pipeline.engine_changed`; [runs.md](../runs.md#continuing-where-a-run-stopped)), and so is an
answer that would go on to a sub-agent's or a background task's run on another engine. Those runs'
journals say what they began on, and they are read only when an engine did change. To know that
with no read, a run that goes on with others keeps the engines its harness's agents have been on
meanwhile (`Journal.engines`), and a background task's record those as it began (beside the chat
it came from: `trellis_background`). Nothing of it is in a question: a client, a webhook and the
model read those. Where no engine changed, no run is read that was not read before.

A parent that is run again after a crash may find a sub-agent's run paused that its own journal
does not know. Nothing is read or recorded of it then: that run goes on as it did before this
amendment, on another engine too, unless its engine changes after its question was asked again
([runs.md](../runs.md#continuing-where-a-run-stopped)). Reading its journal as the parent pauses
was tried and taken out: it is a wait between choosing a question and storing it, while other
sub-agents are at work, and faults in it cost answers of runs whose engine had not changed.

An answer is looked at once, before it is taken. The runs it is then handed on to do not look
again: what could not be known before is not refused after, when the answer would be lost, but
goes on as it did before this amendment. So does a run that has no engine recorded: its
sub-agents' runs are not looked at for it. One of those that began since has its own engine
recorded: if a crash cuts it at work and its engine has changed when its parent is run again
with no answer to go on with, it ends `ENGINE_CHANGED`, and its parent is given that as its
failure.

## Consequences

* With memory off, a follow-up now has its conversation on every adapter. With memory on,
  a continued session's turn no longer gets memory's window of the same turns beside it
  (`test_a_continued_session_with_memory_on_gets_no_memory_window_beside_it`); every other
  run receives what it did.
* The kept session is in-process, as `Turns` is. A turn that a different worker or process
  runs resumes a Claude session from the run store, where the conversation's last turn kept
  it past its end (2026-11-25: the session and its transcripts, the run's checkpoint); with
  none kept there, or an ACP agent's, it starts a new session with the run store's turns
  (memory off) or memory's window (memory on). The durable owner remains the framework's own
  durable store.
* `steer` adds one graph node, `HarnessTools.before_model`, which counts as one LangGraph step
  per model call. It does nothing when nothing was steered.
* Tests: `tests/integration/test_conversation.py` covers every adapter × mode, follow-up
  continuity with memory on and off, the session continued, id stability, and steering; the
  scoping tests are in `test_conversation_scope.py`; the line across servers in
  `test_conversation_line.py` (two harnesses on one store, bursts of 5 and 20 on every adapter)
  and `tests/live/test_live_chat_order.py` (separate processes on agent-runs and PostgreSQL).
