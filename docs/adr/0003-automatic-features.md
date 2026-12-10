# 0003. ReAct turns native features on from signals, never from new settings

**Status:** Accepted (2026-10-21)

## Context

LangChain, LangGraph and Deep Agents ship the pieces a long or large agent run needs —
planning (`TodoListMiddleware`), scratch files (Deep Agents' `FilesystemMiddleware`), tool selection, fallbacks, retries, call limits, prompt caching —
each off unless a team adds it. A team that adds them all pays for them on every call: the
planning tool alone is about 1,500 tokens of instructions and definition, sent with a
one-question task as with a twenty-step one. The cost benchmark
([evaluation.md](../evaluation.md#cost-benchmark)) measured what `ReAct` sends on short and
long tasks; a short task must keep sending exactly that.

## Decision

1. **Reuse, wrap thinly.** Each feature is the framework's own middleware, used as it is; the
   harness adds only the trigger and the glue that keeps it governed, journaled and resumable
   (`trellis.harness.automatic`). Delegation stays the team's explicit code
   (an agent in `tools=[...]`): no automatic helper.
2. **On from signals.** A feature is offered when the run shows it needs it: a long task (a
   conversation past half the model's window, where old tool results start being cleared — the
   request is edited there anyway, so a prompt cache is rewritten once; first it was the
   model's third call or a request asking for steps, which rewrote the cache mid-run for tools
   no model call used on 57 long and complex cases) on a known window with
   room for it (32,000 tokens or more); an unknown window: off. Until then the model is sent neither its tools nor its
   instructions — the request is unchanged, so a prompt cache holds and a short task costs what
   it did (a golden snapshot of the requests proves it, `tests/integration/test_react_golden.py`).
3. **No switch of their own.** `without=` names none of them (`trellis.harness.features`): a
   short task never sees them, and a measurement turns one off with `react.defaults_off`. No
   new setting: the thresholds are constants, tuned on the benchmark.
4. **A user's own middleware is added, never in place of the harness's.** `ReAct(middleware=)`
   adds the team's middleware to the harness's; one named as the harness's is refused, naming
   the parameter that sets it (each automatic piece is named as the framework's class:
   planning is `TodoListMiddleware`, so a team's own `TodoListMiddleware` is refused too;
   changed 2026-12-10: `middleware()`'s planning on a graph of your own is named `Planning`
   and steps aside for a team's `TodoListMiddleware`, `ReAct`'s is unchanged), and
   `middleware()` itself is refused saying `ReAct` already has it. A Deep Agents middleware
   given replaces Deep Agents' own of that name, as Deep Agents does.
5. **The journal holds what a feature keeps.** Files live in a plain state channel the run's
   checkpoint keeps whole (Deep Agents' `DeltaChannel` needs every earlier checkpoint, and the
   run keeps only the latest), so they survive a pause, a crash and another worker.

6. **One owner per concern, no fallback chains.** When the owner is not there, the feature is
   off (or the user's explicit setting applies), said once in the log:
   * tool narrowing — the memory service's tool hints and `tool_search` (changed 2026-12-04: the
     hints no longer narrow, every tool is offered; see
     [tool hints](../tools.md#tool-hints-what-the-model-is-offered)); without memory, every
     tool is offered (the toolbox's check warns from 20 tools). `LLMToolSelectorMiddleware` is
     the team's own opt-in, not a fallback;
   * a model's context window — `context_window=`, else the chat model's public LangChain
     profile; unknown, the window-scaled features are off;
   * reasoning effort — a fixed `ReAct(effort=)` passed through to the gateway, no per-step
     policy;
   * dollars — the gateway's per-call cost (Bifrost's `usage.cost`); the price table is the
     benchmark's own (`benchmark/cost/prices.py`);
   * model retries, fallbacks and prompt caching — the gateway (Bifrost's provider retries, the
     virtual key's fallbacks, `prompt_cache.auto_inject`); the client makes one attempt. On the
     provider's own SDK, Anthropic's prompt cache is LangChain's
     `AnthropicPromptCachingMiddleware` (`middleware.PromptCache`, for a model name too);
   * structured output — LangChain's `response_format`;
   * a run's cost cap — the harness's journal counter, only when `budget=` is given; a tenant's
     or a team's budget is Bifrost's;
   * in-run history — the journal (Deep Agents' offload); long-term facts — memory's records;
   * a conversation's history across runs — the framework's own thread when the target keeps
     one (a graph with its own checkpointer, an OpenAI Agents `session`): the harness sends no
     memory window; otherwise (`ReAct`, whose checkpoint is the run's own; a graph without a
     checkpointer) the memory service's window. Measured (`python -m benchmark.thread`, Granite
     3.3 2B through Bifrost, the memory service at its `main` on a private stack, 3
     conversations × 5 turns × 2 repeats, the two variants differing only in who keeps the
     history): recall of facts from earlier turns 1.00 (12/12) with the framework's thread,
     0.92 (11/12) with the memory window; input tokens per turn 202 and 214 (+6%; by turn
     93/129/185/295/307 and 93/132/184/316/342). Neither owner wins by the decision rule (the
     memory window would need non-inferior recall and at least 20% fewer tokens), so the owner
     stays the one that already has the history, with no duplicate: a team whose framework keeps
     the thread gets it there — durably only with a durable checkpointer (an in-memory one is
     lost with its process, and workers are stateless); everything else uses the memory window,
     which outlives any worker. ([ADR 0005](0005-conversations-across-runs.md) adds the case
     with no owner — memory off, no thread of the framework's — as the run store's turns, and
     continues a Claude or ACP session across turns.) Seconds per turn were dominated by how long the model wrote
     (6.7 and 27.7 on average, one memory-variant turn taking 397 s) and are not a comparison.
7. **Deleted after the architecture review (2026-10-21):** the vendor-native client, the
   per-step effort policy, the in-graph prompt cache, fallbacks from code, the structured-output
   repair, the `task` helper, compaction saved to memory, `compact_conversation`, rewind and
   fork, and the default budget. Each had an owner elsewhere or no evidenced need; reopen one
   only with a measurement that shows a non-inferior gain. (The prompt cache was reopened as
   LangChain's own middleware for the provider's own SDK: on the small hosted model, cached
   share 0 → 0.87, uncached input −87%, accuracy within noise.)

## Consequences

* A long task on a small window (an 8k local model) — or one whose window nobody gave — is not
  offered these tools: their cost would crowd out the task.
* Nothing here is on by default on main until the benchmark shows it non-inferior on a model
  with a window of 32k or more (none of it has been measured yet).
* Each feature is measured on the benchmark as one variant on and one off before its default
  changes; a feature that measures worse stays off and is documented as such.
* Measured (2026-11-09, Haiku, memory on, `python -m benchmark.cost.complex --variant main|deep`):
  on the long set (24 tasks of many steps, `--cases long`), the break-and-fix gate and the
  history set, `ReAct` as built and `ReAct` on Deep Agents scored the same within noise, and no
  run called `write_todos`, a scratch file tool or `task` — not even with them offered from the
  first call (`LONG_AFTER = 0`: 25 of 25 turns offered, 0 used; +10% input tokens). Every case
  one arm failed and the other passed ran out of steps the same way: `query_result` could not
  name the run's other results (fixed in `tools/query.py`), not a missing switch. The triggers
  stay as they are: an earlier or wider trigger only costs tokens.
* A team that wants a feature always on adds the framework's middleware to a graph of its own;
  `ReAct` refuses one named as a piece of its own (point 4).
