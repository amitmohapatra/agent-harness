# Memory

Memory is on when `MEMORY_URL` is set (or `Harness(memory=MemoryClient(...))`), for every
agent; `without={"memory"}` turns it off for an agent (`h.wrap`) or a run (`agent.run`)
([what is on, and how to turn it off](configuration.md#what-is-on-and-how-to-turn-it-off)). Every
call the harness makes to the memory service is in `trellis/harness/clients/memory.py`, in the
run's scope (tenant, user, agent, run, thread). With memory on, every run reads (push, pull)
and records (transcript, tool calls, outcome); with it off there is no context, no memory
tools, no records and no catalog, and `trellis.current().memory`, `tools.hints(...)` and
`h.add_document(...)` raise `ConfigurationError`.

This page is what a wrapped agent gets (Way 1). Code on its own framework makes the same calls
itself with the memory SDK: [blocks/memory.md](blocks/memory.md) (Way 2).

## Push

Before the agent runs, `/v1/context` for the run's question — its token budget 8000, what
the service's accuracy is measured at (it packs what bears on the question, so most contexts
are far smaller), less only for a model whose window is known to be too small to hold it (a
`context_window` or `max_input_tokens` attribute on the target or its `model`, or a LangChain
model's `profile`: under 32,000 tokens, a quarter of the window, never under 2000) — answered in
the prompt format — `{bundle_id, rendered, token_estimate, evidence_status, memory_ids?, tools?}`, items cited
by short per-bundle handles (`[m1]`, `[d2]`). The rendered text reaches the framework as a system
message (see the README's matrix, and each [framework page](README.md#which-target)) and is `trellis.current().context`; the `bundle_id` is what
the grounding check verifies the answer against. Where the input has no place for it — a
function target given text, a graph whose input has no `messages` — and the run's code never
reads `trellis.current().context`, the agent answers without it: a warning says so once per
agent (`memory_context`), naming the fix (read `agent.context`, or give the input its
messages); the harness puts the context nowhere else.

```python
import trellis


# a function target given text: the runtime it is given, or trellis.current() in code it calls
async def answer(question: str, agent: trellis.Runtime) -> str:
    return await my_llm(system=agent.context or "", user=question)


# a graph whose state has no messages: a node reads the run's context
def triage(state: Ticket) -> dict[str, str]:
    context = trellis.current().context  # None when nothing was pushed
    return {"answer": classify(state["question"], context)}
```

* `document_ids` when the run names documents (`agent.run(..., document_ids=[...])`, the ids
  `h.add_document` returned): the context draws its passages from those alone. Kept with the
  run, so its resume, a worker's attempt and its sub-agents' runs use them too.
* `window=false` when the framework keeps the thread's messages itself in a durable store (a
  LangGraph graph with a durable checkpointer, an OpenAI Agents session on a file;
  `trellis.harness.history.owner`): the service leaves the recent conversation out. Such a
  graph stores no context: a `create_agent` or Deep Agents graph is sent it with each model
  call, and a graph built by hand gets one message of a fixed id (`trellis-memory-context`),
  which each turn replaces in its thread. A store kept in RAM only (`InMemorySaver`, `SQLiteSession(":memory:")`)
  replays the thread while the process lives and loses it on a restart: memory's window stays
  on there, in the context's text (`## Recent conversation`), never as messages next to the
  store's own.
  A durable checkpointer of the graph's own (a Postgres saver, say) is a second copy of what
  Trellis memory and runs already keep (the conversation, and the run's state in its journal):
  the harness says so once per process (`trellis.harness` warning), and
  `trellis doctor --graph module:graph` checks a graph. Compile it without one (or with
  `InMemorySaver`) to keep one copy.
* Otherwise memory keeps the conversation, and a framework that replays one as messages gets
  it as its own. LangGraph (`ReAct`, `create_agent`, Deep Agents): `window_format="messages"`,
  and the recent turns follow the context message as `HumanMessage`, `AIMessage` with its
  `tool_calls`, `ToolMessage` — exactly what a checkpointer would replay — while the context
  stays one system message without them. The OpenAI Agents SDK: its session is the memory
  service's thread (`bridges.session.MemorySession`), read as the SDK's input items
  (`function_call`, `function_call_output` included), so the window is not pushed again.
  A target that takes one prompt (the Claude Agent SDK, a function) gets them in the context's
  text as before (`## Recent conversation`).
* The request carries the run's own tool names — the harness's and the ones the framework gives
  the model itself, where they can be read: an OpenAI Agents agent's `tools`, Claude's built-in
  tools (its `tools`, less `disallowed_tools`) and its MCP tools named in `allowed_tools`, the
  tools a compiled graph's tool nodes run: the context then includes the skills the agent
  learned for the task ([skills.md](skills.md#learned-skills)) and, with 5 or more tools, the
  tools section (next step, argument values found in memory, what is missing) and its `tools`
  (`[{name, confidence}]`, confidence 0–1), which name the tools that fit beside the context; every
  tool stays offered ([tools.md](tools.md#tool-hints-what-the-model-is-offered)). One call: the harness asks for no hints of its own;
  `without={"tool_search"}` keeps the learned skills and turns off the hints (every tool is offered either way).

A failed context call is a `warning` event (`memory_unavailable`); the run continues without
it. Where memory replays the conversation (its window), the conversation's earlier turns then
come from the run store, each one's question and answer, as with memory off: an outage mid-chat
does not lose the chat. A `CONTEXT_LOADED` event reports its size; the call is a `retrieve memory` span.

The service answers a context at its read deadline with the parts that are ready and names the
rest (`missing_sections`). The run is then told so in one line beside the context, with
`memory_search` as where the rest is when the run has that tool, and a `warning` event
(`memory_partial`) names every missing part. Missing tool hints are in the warning only: the
run has its whole toolbox, so the model is told nothing of them. A context call that times
out anyway is asked for once, not retried: the run goes on without it, as above.

## Pull

The service's agent tools (listed again every 10 minutes; while the service cannot be reached
the last listing stands, and a run when they were never listed goes without them, with a
`warning` event) are added to the run's tools:

| Tool | |
|---|---|
| `memory_search(query, kinds?, time_from?, time_to?, k?)` | memories, documents and — `kinds: ["message"]` — what was said: this conversation's messages first, then the same user's earlier conversations' (never another user's), each with its `thread_id` ([past conversations](https://github.com/amitmohapatra/agent-memory-service/blob/main/docs/guide/04-retrieval.md#past-conversations)); `kinds: ["episode"]` finds which earlier conversation, one summary each |
| `memory_remember(...)` | store a memory verbatim |
| `memory_update(id, content)` | replace a memory (an `[m1]` handle from the context works) |
| `memory_forget(id)` | forget one: a memory the agent wrote at once; what the user said ("forget my address"), which the service refuses an agent, after a person approves it (the run pauses on an approval, as any call that asks does), then as the user |
| `profile_edit(block, old?, new)` | edit a pinned profile block |
| `tool_search(task)` | the next step, plan, prefill and missing arguments among the run's own tools — the harness passes the run's toolbox with the call, and offers the tools it returns (`{tools: [{name, confidence, next?, args?, missing?}], plan?}`) to the model |

`memory_search` and `tool_search` only read (they run unannounced); the others write. A graph of
your own gets them with `HarnessTools` (or `await h.memory_tools()`). Inside a tool or a node, `trellis.current().memory` is the memory SDK's
context bound to the run, with all its verbs.

## An agent that searches on demand

By default the push carries everything memory ranks for the request. That is right for an
agent that answers from uploaded documents, and it is how the accuracy sets were measured. It
is also where a long-lived user's prompt fills with things that are near the request and not
about it.

`without=["recall"]` makes the other choice, per agent or per run:

```python
agent = h.wrap(graph, id="inventory", without=["recall"])
```

| | default | `without=["recall"]` |
|---|---|---|
| the user's profile, the rules and preferences that apply | pushed | pushed |
| the conversation (or its replay), the thread's summary | pushed | pushed |
| learned skills, tool hints | pushed | pushed |
| memories, document passages, graph facts, earlier conversations' answers | pushed | searched for by the model: `memory_search` |
| what the model is told beside the context | nothing, or that memory holds nothing / only part | that memory holds more to search for, or that it holds nothing |

The memory service still says whether it holds something for the request
(`evidence_status`), so the note is only there when a search is worth making, and it is left
out when a confidently hinted tool answers the question. A run whose memory service offers no `memory_search` gets the default push whatever it
left out: recall is left to the model only where the model can search. Sub-agents' and
helpers' own contexts are pushed as before. The cost of this choice is that an old memory
reaches the answer only if the model decides to search; what must hold on every request
belongs in the profile.

## What is recorded

After each attempt — whether it succeeded, paused or failed — in the background except where
said:

* the transcript, in one batch (`history.add`) — the question (a child run's, which the agent
  above it wrote, as an `AGENT` message: never the person's words, and no window replays it),
  then what the agent said: its
  tool calls (on the assistant message, `tool_calls`) and their results (`TOOL` messages naming
  their call) with its answers, where the framework reports them (LangGraph, the OpenAI Agents
  SDK) — each message named by the harness (`source_system: trellis-harness`,
  `source_message_id`: its harness id, the same on every attempt, so a resumed attempt that
  sends the first one's messages again has each stored once; a message with no harness id, a
  helper's, is named by its run and position), so the service stores a message it has already
  seen once;
  each message's `custom_metadata` carries its harness id (`message_id`: the conversation's
  digest of `<run>:input`, `<run>:answer`, `result:<call>` or `call:<call>` — the same id the
  AG-UI stream says, across a resume), its `run_id` and the `tool_call_id` it answers or makes
  ([ADR 0005](adr/0005-conversations-across-runs.md)); a chat message's (not a tool result's)
  `run_record` carries its `message_id` too, the one part of a message the window gives back.
  A run started with no thread — a scheduled run — is its own thread (`thread = run_id`); a run
  with one writes to its conversation's thread — keyed by the tenant, the user and the thread
  (`h.conversation(user=, thread=)`), so two users' threads named alike are two threads. Where
  memory keeps the conversation the transcript is written before the run returns (at most 5 s,
  then queued like the rest), so the next turn's window holds it wherever that turn runs; a turn
  whose write is still on its way when the next turn starts (memory slow, or down) is taken from
  the run store's record of it — its question and answer — after the window (a framework that
  replays messages: LangGraph's graphs, `ReAct`), matched by message id so that a turn memory
  holds is never given twice — with nothing in the window, the run store's newest turns (at
  most 10), within the conversation's budget. A framework that takes the window as text (a
  function, OpenAI Agents, Claude with no session of its own, an ACP agent) gets no message
  ids to match by: the turns its process wrote whose writes are still on their way are said
  after the window ("The latest turns of this conversation"), once each, until memory has them;
* every harness tool call (not the memory tools, which the service logs itself), and Code
  Mode's nested calls from Bifrost's log — their arguments and outputs as they are
  ([observability.md](observability.md#redaction)), in the order the log has them, each at
  the step of the script that made it, so a learned procedure keeps the script's order;
* approve/reject/edit decisions as `TOOL_CALL` feedback.

## Background writes: what is guaranteed

Every write above is queued and the run moves on (`writes.py`); four writers drain the queue.

* A write that fails is tried again — 6 attempts in all, full-jitter backoff from 0.5 s — when
  the failure may pass (the service unavailable, a timeout, a dropped connection); a refusal the
  same request would get again (a `4xx` the SDK marks not retryable) is not repeated.
* While the memory client's circuit is open (the service down: after five calls in a row
  failed for want of it, the client refuses calls at once, sending nothing, until its
  cool-down has passed and one call probes), a write spends no attempt: it waits the
  cool-down, queued, and is tried again with its attempts whole — however long the outage
  lasts, bounded by the queue: past 10 000 waiting writes a write is given up as a full
  queue's always is (below).
* A full queue (10 000 writes) holds the run that writes, for up to 5 s, rather than dropping
  the write after the run was told it would happen.
* A write still undelivered — its attempts spent, a queue that stayed full, the process
  stopping with it queued (shutdown drains for at most 10 s) or in a call that never returns
  (waited for at most 20 s more) — is logged and counted
  (`trellis.writes.undelivered`). With `TRELLIS_SPOOL_DIR` set, a write that is data (a
  transcript, a tool record, the run's outcome, a decision, catalog entries) is appended to
  `<dir>/<deployment>/trellis-writes.jsonl` and replayed the next time a harness of the same
  deployment starts writing (a worker at its start, any other process at its first write). That
  process claims the file by renaming it, under its lock (no write is added to it meanwhile);
  each write leaves the disk once it is delivered (or refused, or kept again), so a process
  killed during a replay loses none: the next start replays what is left. `<deployment>` names the memory service
  and the key the writes are made with (`MEMORY_URL`, `TRELLIS_API_KEY`; a digest, never the
  key), so processes of other deployments sharing the directory leave each other's writes,
  which their own key could not make. The service stores a replayed write that had in fact
  landed once (every write carries its idempotency key or message id). Without the directory,
  or for a write that is not data (the sampled grounding check, the model key, Code Mode
  calls read back from the gateway), it is lost.
* Either way a write given up is never only a warning: it is counted (`trellis.writes.failed`,
  and `trellis.writes.undelivered` with `outcome` `spooled` or `lost`), a `write_failed <label>`
  span with an error status in the run's trace, a `write_failed` warning event while the run's
  stream is open, and an error in the log — the first time each kind of write fails in the
  process, a warning after that. `trellis doctor`'s "records failing" check fails while any
  write waits in the spool, counting them by kind.

So: delivered at least once while the process lives or, with a spool directory on a volume that
outlives the process, after its next start; never silently dropped. What is still lost: the
writes waiting in the queue when the process dies without stopping (killed, out of memory) —
the queue is in its memory, and only a replayed write is on disk too; with no spool (a container, where none is found by
default), also those a clean stop could not deliver in its 10 s — during an outage, every write
held since it began. A write whose six attempts fail while the circuit stays closed — the
service failing this call while it answers others; a service down for every call opens the
circuit at the fifth failure, before a write runs out — is given up as before: spooled, or
lost.

## Documents

`h.add_document(file, user=..., thread=None, title=None, visibility=None, wait=60)` uploads a
file to the memory service (`POST /v1/documents`) in that user's scope (or one thread's) and
waits until it is parsed and indexed (`GET /v1/documents/{id}`). Nothing else is needed: the
push context of the user's next run retrieves and cites its passages like any other
document; to have a run's context draw on given documents alone, pass their ids
(`agent.run(question, user=..., document_ids=[doc.document_id])`). `visibility` widens who may retrieve it (`WORKSPACE`, `TENANT`); inside a run the
SDK's `agent.memory.advanced.documents` does the same in the run's scope.

## Outcome and grounding

The run's outcome is a projection in the memory service of the feedback on the run, by
precedence **human > judge > system**:

* **system** — the harness, when the run ends: `SUCCESS` → `confirm`, `ERROR` → `reject` (a
  cancelled run says nothing about the agent). Never "no exception = success" on its own: the
  judge and people outrank it, and the service keeps an unverified `confirm` as the run's
  outcome only — it moves no memory's confidence, learned skill or tool statistic. What the
  service learns from comes from the judge's verdict on a sampled run and from people's
  reviewed verdicts. The record keeps what the run's context showed, in its metadata under
  `pushed`: the context's `bundle_id` and the ids of the memories in it (`memory_ids`, at
  most 50).
* **judge** — on a sampled share of successful runs with an answer (a structured one as its JSON)
  (a fixed 10 %, chosen by the run id), `/v1/verify {bundle_id, answer, run_id}` checks the answer against the
  context the run was given; the service records the verdict itself (`source=judge`), and the
  harness puts the same score — the share of the answer's claims the evidence supports — on
  the run's trace (`grounding`). An answer with no checkable claim, or a context that held no
  evidence (every claim would be "unsupported" against nothing), is no verdict and no score.
* **human** — `h.feedback(run_id, verdict, correction=None)`, a person's `confirm`, `reject` or
  `correct` (`approve` and `edit` are refused: they record a decision on a paused action, which
  `agent.resume` makes), citing the memories the answer
  rests on (`evidence_refs`), whose confidence it moves: the ones the judge's verdict found on a
  run the sample verified, and on any other run the memories its context showed (the `system`
  record's `pushed`); none when no context was pushed. The memory service stores a
  person's verdict as a vote that waits for the tenant administrator's review (`review.state ==
  "pending"`, its ADR 0028): it changes the run's outcome, and the confidence of what the run
  cited, only once the administrator accepts it in review (`GET /v1/feedback/pending`, then
  `POST /v1/feedback/{id}/approve` to accept or `.../dismiss` to dismiss, with the tenant's admin
  key — the service's route names). In these docs "approve" is an end user allowing a paused
  action ([interrupts.md](interrupts.md)); the administrator's step is "review". The stored record is returned so a surface can show that.
  The `system` outcome and the judge's verdict are applied as they arrive.

## The memory model endpoint

With `LLM_BASE_URL` set, each agent (tenant, agent) tells the memory service its model
endpoint once per process, in the background, idempotently (`PUT /v1/agents/model-key`): the
route's `trellis.contracts.Endpoint` — the base URL, the route (`openai-compatible`, `bifrost`)
and auth (`bearer`, `google`, `aws`) by name, the agent's model as the route names it (a
`ReAct` model name; none for a target whose model the harness cannot read: the service picks),
the model's LangChain profile (whether it reasons, takes a temperature, its output tokens,
whether it calls tools) and `LLM_API_KEY` when it is a bearer key — a Google or AWS login
sends no secret. The memory service's own LLM work for the agent (extraction, summaries, the
grounding judge) then goes where the agent's does, on its key and budget: configure the
harness only, and memory follows ([ADR 0004](adr/0004-provider-neutral-models.md)). Without
`LLM_BASE_URL` (each provider's own SDK) nothing is told, and the service uses its own `LLM_*`
settings — as it does for every agent when its operator turns agents' endpoints off
(`models.llm.accept_agent_endpoints: false`). The service checks the endpoint answers before it
keeps it, so one only the harness's machine reaches (`localhost`) is refused. A memory service
that takes no endpoints (`PUT /v1/agents/model-key` answers that its credential encryption is
not configured) is logged once per process, at `INFO`, and not asked again — no failed-write
warning for it; the service then uses its own settings.
