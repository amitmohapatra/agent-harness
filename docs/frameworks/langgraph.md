# LangGraph and LangChain

A compiled LangGraph graph is a target: LangChain v1's `create_agent` (it returns one), a
`StateGraph` you built by hand, with or without a checkpointer. Deep Agents is a LangGraph graph
too, with a page of its own ([deepagents.md](deepagents.md)).

**Install:** `pip install 'trellis-harness[langgraph]'` (LangGraph, `langchain-core` and
`langchain`, which has `create_agent` and its middleware). Your model is your own LangChain chat
model (with Bifrost set, a model of yours that does not go through it is said once); a stored
prompt of the gateway is `system_prompt=(await h.prompt("triage")).text`, or pinned per run
with `create_agent(..., middleware=[ModelHooks(prompt=stored("triage"))])`
([prompts.md](../prompts.md)).

This page is Way 1: the harness runs the graph. To keep calling the graph yourself and plug in
the blocks (memory, governed tools asking through `interrupt`, the pause in agent-runs, a
judge), see the Way 2 recipe: [blocks/langgraph.md](../blocks/langgraph.md).

## Using an existing LangGraph project

Your graph stays as it is, its tools too. Two changes, and one addition if you want the
harness's tools:

```python
from langchain_core.tools import tool
from trellis import Harness
from trellis.harness.middleware import HarnessTools, RunCheckpointer

h = Harness()  # the deployment is the environment


@tool
def reorder(sku: str, qty: int) -> str:
    """Order more units of a SKU."""
    ...


# what it does, said on the tool (or its risk in the catalog); said nowhere, each call asks
reorder.metadata = {"side_effects": "irreversible"}


# 1. your graph, with HarnessTools for the gateway's MCP tools and the memory tools
#    (or middleware=trellis.middleware(): all of ReAct's harness part, below)
#    its checkpoint in the run (a pause resumes in place on any worker); memory keeps the
#    conversation (a checkpointer of your own would keep it on its thread instead)
graph = create_agent(
    model, tools=[stock, reorder], middleware=[HarnessTools()], checkpointer=RunCheckpointer()
)
#    ...or your own StateGraph: ToolNode([stock, reorder]), model.bind_tools(...)

# 2. wrap it
agent = h.wrap(graph, id="stock-keeper")

# 3. call the agent where you called the graph
result = await agent.run("Is SKU-1 low?", user="ada", thread="ticket-7")  # was graph.ainvoke
async for event in agent.stream("Is SKU-1 low?", user="ada"):
    ...  # was graph.astream
result = await agent.resume(result.interrupt.interrupt_id, "approve", reviewer="lead")
```

The graph's own tools are governed as its tool node runs them — the catalog's risk and rules,
approvals, the journal, the records — their risk the tool catalog's (an administrator's, in the
memory service), else the tool's own word (`tool.metadata = {"side_effects": "read"}`, or a
`langchain.mcp` / langchain-mcp-adapters tool's server annotations); a tool that says nothing —
an MCP tool whose server gave no annotations among them — asks a person at each call, who may
allow it for the conversation or always, as on every adapter
([governance.md](../governance.md#a-tool-that-does-not-say-what-it-does)). `HarnessTools` offers the harness's tools at each model
call: every MCP tool the Bifrost virtual key allows and — memory on — the memory tools
(`memory_search`, `memory_remember`, `memory_update`, `memory_forget`, `profile_edit`,
`tool_search`) — and the harness's own tools by themselves: the schedule tools and `ask_user`. A
graph built with its tools bound takes them when it is built: [the harness's tools on a graph
you build](#the-harnesss-tools-on-a-graph-you-build).

**`graph.invoke` itself is not intercepted.** The harness runs the graph through
`agent.run` / `agent.stream` / `agent.resume` / `agent.start`; called directly, the graph runs
without memory, run records or traces, and a harness tool refuses to run (`ToolError`: "runs
inside a Harness run"). Config the graph needs at run time goes in the
input, the graph's defaults or `graph.with_config(...)` before wrapping (still a graph); the
harness sets `configurable.thread_id` itself (the run's conversation, else the run id). The
conversation is the tenant's, the user's and the thread's, so two users giving the same
`thread=` never share a checkpointer thread; to read your graph's state yourself, ask for its
key: `graph.aget_state({"configurable": {"thread_id": await h.conversation(user="ada",
thread="t-7")}})`.

## The harness's tools on a graph you build

Every other target is offered, run by run, the tools the harness gives an agent by itself: the
MCP tools the virtual key allows, the memory tools, the schedule tools (`schedule_task`,
`list_schedules`, `update_schedule`, `cancel_schedule`: [runs.md](../runs.md#schedules-users-set-in-chat)),
`list_runs` ([runs.md](../runs.md#the-users-runs-across-their-chats)) and `ask_user` ([interrupts.md](../interrupts.md#asking)). A `create_agent` or Deep Agents graph
is offered them with each model call, after its own, with `middleware()` or without it — without
it, where it has a tool node to run their calls (one with no tool of its own is offered none),
the harness answering their calls in its tool node as `middleware()` does. A graph whose model
binds its tools when it is built (a hand-built `StateGraph`) takes them then, with
`await h.harness_tools()`: LangChain tools for its `ToolNode` and `model.bind_tools`.

```python
tools = [stock, *await h.harness_tools()]
model = chat.bind_tools(tools)


async def think(state: MessagesState) -> dict:
    return {"messages": [await model.ainvoke(state["messages"])]}


graph = StateGraph(MessagesState)
graph.add_node("model", think)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "model")
graph.add_conditional_edges("model", tools_condition)
graph.add_edge("tools", "model")
agent = h.wrap(graph.compile(checkpointer=RunCheckpointer()), id="desk")
```

Such a graph holds each tool as it was listed when it was built; each call is still decided and
checked by the tool as the run's toolbox lists it then (`bridge.as_listed`): a tool its MCP
server or OpenAPI app made destructive asks first, arguments that no longer fit its schema are
refused before the source, and one the server no longer lists (the server still the run's) is
an error the model reads (`ToolNotFoundError`). Its description and name are what the model
was given at build time: build the graph again to offer the new ones.

A tool a front end calls by the calls route (an event on what a UI tool's call put on the
screen: [surfaces.md](../surfaces.md)) is run by the harness, outside the graph. In a graph
built by hand that is a tool the harness made: one of `await h.harness_tools()`, or a tool of
yours defined with `trellis.tool` and bound converted, `convert("langchain", [tool(fn)])`
(`from trellis.harness.adapters import convert`) — its click is governed as any call. A plain
LangChain tool of the graph's own runs only inside the graph: a click on it is refused at once,
`422`, naming it.

Each is the harness's own tool, called as the run that makes the call: governed, journaled and
recorded as its `ToolNode`'s calls are; `schedule_task` makes the run's user a schedule in their
zone; `ask_user` pauses the run (LangGraph's `interrupt` with a checkpointer, a re-run from the
journal without one) and the answer is the call's result. A part the run is without
(`without=["mcp"]`, `["memory"]`, `["runs"]`, `["ask"]`) answers that it is off in this
run, and a schedule tool answers so in a run a schedule fired (it does its task, no more).
Called outside a run, each is refused (`ToolError`). `ask_user` pauses only a run that may
ask (`Runtime.may_ask`: a chat front end's), as every other target is offered it: in any other
run a call is refused, the model told to act on a stated assumption or say what it left
undecided, and a `create_agent` graph's model is not offered it.
What the tools say is said when they are bound, so a hand-built graph's model reads neither the
hour in the user's zone (`schedule_task`'s) nor the app's own controls (`ask_user`'s); a
`create_agent` graph is offered them in the run's words at each model call (the harness runs a
copy of it: [Tool hints](#what-is-automatic)). The MCP tools are those the key allows when the
graph is built, each a tool of its own (no Code Mode). `h.memory_tools()` and
`h.schedule_tools()` are those parts alone.

## middleware(): ReAct's harness part on your graph

`create_agent(model, tools, middleware=trellis.middleware(...))` gives a `create_agent` graph
everything `ReAct` adds on top of
Deep Agents: the run's tools per model call offered per turn as the run offers them (the memory and gateway MCP tools
among them), the graph's own tools governed, `max_steps` (LangChain's model call limit), the stall guard,
the hooks and spans, `call_timeout`, the budget's stop, planning on a long task, older results
cleared and read back with a `context_window`, the request fitted to the window, Anthropic's
prompt cache (`PromptCache`: LangChain's `AnthropicPromptCachingMiddleware` for an Anthropic
model, a model name the harness routes too; on a Deep Agents graph, in its own caching
middleware's place), and its checkpoint in the run: compiled without a checkpointer, it is run with `RunCheckpointer()`, so a
resume after a pause or a crash continues where it stopped
([react.md](react.md#middleware-on-your-own-graph), [runs.md](../runs.md#continuing-where-a-run-stopped)). A `create_agent` graph wrapped without it
is still governed and offered the run's tools, said once at `h.wrap`.

A checkpoint kept in the run is read back in LangGraph's strict mode: stored data becomes
only LangGraph's and LangChain's own types (messages, `Command`, `Send`...) and the types
your graph's state declares (its schemas' fields: a Pydantic model, a dataclass, an enum);
any other type named in it stays plain data and is never imported or called. A value of a
type your state does not declare (kept under an `Any` key, say) therefore comes back as its
data after a resume: declare the type in the state, or use a checkpointer of your own.

## What is automatic

| | |
|---|---|
| Memory push | a `create_agent` or Deep Agents graph (`ReAct`'s too) is sent the context for the question with each model call, as the first part of the question, and never stores it: the graph's checkpointer keeps the conversation as it does alone (a context message an older checkpoint kept is left out, never sent; a rewound run is sent none, as LangGraph's time travel sends nothing new). A graph built by hand gets it in its input as a leading `SystemMessage` with the fixed id `trellis-memory-context`: one per checkpointed thread, replaced each turn. With a durable checkpointer the context is asked for *without* the recent conversation (the checkpointer holds it). Without one (`ReAct`, a `create_agent` graph without a checkpointer) memory keeps the conversation: its recent turns follow the context as LangChain's own messages — `HumanMessage`, `AIMessage` with its `tool_calls`, `ToolMessage` — as a checkpointer would replay them, and each run's question, tool calls, results and answer are written back before it returns. An `InMemorySaver` (`MemorySaver`) loses the thread on a restart, so memory's window stays on with it, in the context's text (the saver replays the thread while the process lives), said once (`trellis.harness.history`). The input: a string (one user message), a message list, or a dict with `messages`; any other state dict passes through untouched (read `trellis.current().context` in a node) |
| Memory pull | the memory tools come with `HarnessTools`; for a hand-built graph, with `await h.harness_tools()` (above), or `await h.memory_tools()`, the memory block alone: LangChain tools for its `ToolNode` and `model.bind_tools`, each call made in the scope of the run calling it (refused outside a run) |
| Long-term store | a graph compiled without a `store` gets the memory service as its `BaseStore` per run (`runtime.store`, `get_store()`): each item one memory of the user's. A graph compiled with its own store keeps it (said once); `without={"memory"}` leaves the graph as built |
| Records | the transcript (the question and the final AI message), every tool call, the run's `system` outcome; approvals as `TOOL_CALL` feedback |
| Governance and approvals | every tool call — the graph's own and the harness's — is governed by the catalog as it is at the call (a rule set after the graph was compiled applies) |
| A shell on this machine | LangChain's `ShellToolMiddleware` with its default `HostExecutionPolicy` (or a policy of your own) runs its commands on the host, unisolated, as the library runs them; `TRELLIS_HOST_EXECUTION=deny` refuses the graph at `h.wrap`; `DockerExecutionPolicy` and `CodexSandboxExecutionPolicy` confine it and are never refused ([governance.md](../governance.md#commands-on-the-host)) |
| Tool hints | the context is asked for with the toolbox's names (5 or more); a `create_agent` graph is offered, at each model call, the tools the run offers — every tool but one held back at its stall, the memory tools among them (`narrows="turn"`); the hinted tools (best confidence 0.5 or more) are named beside the context: the harness runs a copy of it whose model calls go through one more `awrap_model_call` handler, innermost, so your graph object is unchanged. A hand-built `StateGraph` binds its model's tools itself: not set per call (`narrows="none"`), but its `ToolNode`'s calls are governed, journaled and recorded as the run's |
| Large results and compute | where the harness runs the loop — a `create_agent` or Deep Agents graph with `middleware()` (`HarnessTools`), and `ReAct`: a result of a tool over 80,000 characters is kept in the run and previewed, a table of 5 rows or more read whole is kept too, and once the run keeps one the model is offered `read_file` (its pages) and `query_result` (read-only SQL over its rows: a count, a sum or a ranking exact, not done by hand). A `create_agent` graph without `middleware()` gets the same: the harness runs its model calls through its narrowing copy, so a large result or a table read whole is kept and `read_file` and `query_result` are offered once one is; a run that keeps nothing is sent what it was. Built with `h.harness_tools()` bound, its `read_file` and `query_result` are offered as the run offers them at each call, not as they were bound: `query_result` with `save_as` (a file for the user) in a run with no tool that runs code, as on every other LangChain stack. A Deep Agents graph without it keeps its own `read_file`: its `FilesystemMiddleware` saves a large result under the call's id (`/large_tool_results/<call id>`), its `read_file` pages it, and `query_result` is offered beside it, querying that file or a table read whole. Only a hand-built `StateGraph` binds its model's tools itself, in a model call the harness cannot reach: its tools' results reach its model as the library returns them and no reader is added, unless it binds `await h.harness_tools()` — then a result through its `ToolNode` over 80,000 characters is kept and previewed, and a table read whole kept, as with `middleware()`. The harness reaches a tool's result only in a `ToolNode` (LangGraph's prebuilt one, or `create_agent`'s): a node of your own that calls a tool itself is neither governed nor kept, so call tools from a `ToolNode` |
| Grounding, judges | sampled successful runs with an answer ([evaluation.md](../evaluation.md)) |
| Hooks | the tool and run hooks as for every target; a model call is LangChain's own middleware, given when the graph is built: `create_agent(model, tools=..., middleware=[yours, ModelHooks()])` (`from trellis.harness.middleware import ModelHooks`: the span, `call_timeout`, a failed call's `on_error`; the other harness middleware — the run's tools per model call, a step limit, stall detection, the checkpoint in the run — is in [react.md](react.md#the-middleware)) — a hand-built `StateGraph` calls its model itself: none ([hooks.md](../hooks.md)) |
| Tracing | one `invoke_agent` span per attempt, `execute_tool` per tool call, `retrieve memory`; LangChain's own instrumentation nests under it |

The answer is the state's `structured_response` (a `response_format`), else the last AI
message's text — or, where the graph ended on a tool's result (`return_direct=True`), that
result. A graph whose state is not a conversation (no `messages`) answers with the state it
ended with, a Pydantic or dataclass state as LangGraph gives it, and a `@entrypoint` with what
it returned. A string input is given as it is to a graph whose input schema takes a string
(a `@entrypoint` typed `str`, or not typed); a state graph gets it as the user's message.

With a `PIIMiddleware` that checks input, the memory context the harness sends with the
question passes the same rule, and the turn recorded in memory holds the question as the
graph kept it (redacted). The run's own record of its input, which a retry runs the graph
from, is the input as given.

## Approvals and pauses

| Pause | With a checkpointer | Without one |
|---|---|---|
| a tool that asks (`irreversible`, a catalog `approve_when`) | LangGraph's `interrupt` inside the tool node; `resume` is `Command(resume=...)` — the graph continues in place, the model is not asked again | the run re-runs from its input as the next attempt; the journal returns the tool calls already made and the answer given (the model *is* asked again) |
| `trellis.current().ask(...)` in a node or tool | the same | the same |
| the graph's own `interrupt(value)` | a question (`value["question"]` or the value); a dict `value` also carries `options` (strings or `{"value", "label", "description"}`), `multiple`, `expects`, `ui_schema`, `component`, `props` and `assignee` onto the `Interrupt` exactly as `ask(...)` does (the same code: `Question.described`), refused as `ask` refuses them (the run fails saying why); the answer is checked as any answer is (`answer_problem`: an option's value, a list of them with `multiple`, a fit to `expects`) and resumed raw, `Command(resume=answer)` | refused: the run fails saying the graph needs a checkpointer |
| `HumanInTheLoopMiddleware(interrupt_on=...)` | an approval of the calls it holds (the first in `tool_call`, the whole request in `payload`), asked in the library's own words (each call's `description`, the plan `TodoListMiddleware` keeps, the decisions it takes: [interrupts.md](../interrupts.md#framework-approvals-langchains-middleware-and-openai-agents-needs_approval)), answered with the middleware's own decisions. `interrupt_mode="per_call"` is one approval a call, its decision checked against the request's `response_schema` before the run resumes. An `edit` gives one call's arguments: a batch of several calls takes `{"decisions": [...]}`, one for each. The gate's decision is governance's too: a call both would ask about is one question, wherever the gate stands among the middleware (the harness decides a call in the tool node, after every wrapper) | needs a checkpointer |
| `interrupt(value, response_schema=...)` | the question's `expects` is the schema LangGraph surfaces: an answer that does not fit is refused with the run still paused, and one the schema's own validator refuses on the resume is asked again | needs a checkpointer |

```mermaid
flowchart LR
    ask["a harness tool asks,<br/>or ask(...) in a node"] --> cp{"checkpointer?"}
    cp -- yes --> native["LangGraph interrupt()<br/>in the tool node or node"]
    native --> inplace["resume: Command(resume=...)<br/>the graph continues in place"]
    cp -- no --> journal["the attempt ends;<br/>the journal is the run's checkpoint"]
    journal --> rerun["resume: the graph runs again from its input;<br/>the journal replays calls and answers"]
```

```python
from langgraph.types import interrupt


def pick(state: State) -> dict:
    plans = interrupt(
        {
            "question": "Which plans?",
            "options": [{"value": "a", "label": "Plan A"}, "b"],
            "multiple": True,
            "component": "plan-picker",  # your own screen, where a surface has it
            "props": {"customer": state["customer"]},
            "assignee": "role:sales",
        }
    )
    return {"plans": plans}  # ["a", "b"]: the answer as given, checked against the options
```

Every pause is a contracts `Interrupt` in the run store (agent-runs with `RUNS_URL`), in the
inbox, answered the same way: `approve`, `reject` (with `answer="why"`, the reason the model
reads), `edit` (the edited arguments), `answer`, `cancel`. The middleware's mapping is in
[interrupts.md](../interrupts.md#framework-approvals-langchains-middleware-and-openai-agents-needs_approval).
Gate a tool in one place: a tool the middleware covers is `side_effects="write"` or `"read"` in
the harness, or each call is approved twice. A reviewer's `edit` is the call that runs, and the one
governance decides and the run's hooks see, whether a batched gate (the default, and Deep
Agents' `interrupt_on`) is before `middleware()` or after it, as Deep Agents puts it: it is not
asked about again, and a hook's `Deny` of the edited call still wins.

**Which checkpointer.** A pause resumes in place only where the checkpointer still holds it:
`InMemorySaver` holds it in the process that paused, and nowhere else. Resumed elsewhere — by a
worker, another replica behind AG-UI, after a restart — a pause of the harness's own (an
approval, an `ask`) is answered from the run's journal instead: the graph runs again from its
input, as without a checkpointer (the model is asked again; the calls already made replay, the
approved one runs once). A graph's own `interrupt()` and the middleware's pause can only be
answered by the checkpointer: resumed where it does not hold them, the run fails with
`PauseNotHeld` (`trellis.harness.adapters.langgraph`, error code `PAUSE_NOT_HELD`), saying the
framework's pending approval or question was held in memory by its checkpointer and how to make
it durable — the harness keeps the decision in the run, but not the graph's state the pause
needs (with Deep Agents, its delta-kept messages and files need the saver's whole history). When
those may be resumed in another process, give every process a shared, durable checkpointer
(`langgraph-checkpoint-postgres`'s `AsyncPostgresSaver`). A worker that dies leaves such a
checkpointer the run's latest checkpoint (marked `trellis_run_id`), and the next worker
continues from it ([runs.md](../runs.md#continuing-where-a-run-stopped)). A graph built with
`middleware()` and no checkpointer keeps its checkpoint in the run: every process holds it.

A run stopped mid-call (a newer message with `mode="interrupt"`, its time limit) or left paused
on a call while the user writes again leaves the graph's own thread holding that call with no
result, which a provider refuses (Anthropic's and OpenAI's APIs answer 400): every later turn of
the thread would fail. The next turn answers it first, as a failed result that says the call has
none (`STOPPED_CALL`), unless the graph answers such calls itself: a Deep Agent's
`PatchToolCallsMiddleware` does, so the harness leaves it to it.

## A tool of the graph's own: what it returns, what it raises

The harness governs and journals each call of a tool node (above) and leaves the tool's result
and its error to the graph, as LangGraph has them:

| | |
|---|---|
| A tool that returns a `Command` (a state update, a `goto`), or a list of `Command`s and messages | the graph is given what the tool made. The journal keeps it with the call's record, serialized as LangGraph serializes a step's writes: when a later attempt replays the call (a resume without a checkpointer runs the graph again from its input; a resume in place runs a `ToolNode`'s step again), the state update is the graph's again and the tool does not run twice. An update the serializer does not take is said in the log, and that call's replay is its message |
| A tool's message with an artifact (`response_format="content_and_artifact"`) or content blocks (an image, a file) | the graph is given the message as the tool made it — the artifact kept (also when the call is replayed after a pause), the blocks as blocks; the run records the result's text |
| The same call made twice in one model step | runs twice, as the library runs it (a write is still made once: its idempotency key); only the harness's own tools answer a repeat with the first call's result |
| `InjectedState`, `InjectedStore`, `ToolRuntime` | handed to the tool by its tool node as ever; the arguments the harness governs, journals and records are the model's, nothing injected |
| A tool that raises | the call is recorded as failed, and the error is raised again as the tool raised it: LangChain's `ToolRetryMiddleware` tries the call again (each try a call on the run's events; the tries of one call do not count as a model repeating it, and a person's approval of the call covers them: one call, one question), `ToolErrorMiddleware` words what the model reads, a `wrap_tool_call` wrapper of yours gets the exception, a `ToolNode`'s `handle_tool_errors` gives its text — the model reads the graph's text exactly as the graph made it. The graph's retry policy is the only one: a read whose error may pass is not also tried again by the harness inside each of the graph's tries (its `ToolRetryMiddleware(max_retries=2)` calls the tool 3 times, not 9); where the graph does not try it again itself (no wrapper, or one that only handles the error, such as `ToolErrorMiddleware` or Deep Agents' file middleware, and no node `RetryPolicy` that retries it), the harness does, around the graph's handling: 3 tries, one call of the run (one start and result on the stream, one record, one count against the budget, one question). The run's `after_tool` hooks have the last word: a failure a hook makes a result is that result (nothing is raised), and a failure a hook rewords is still raised for the graph to handle, the failed message the graph makes of it saying the hook's words |
| An error nothing of the graph handles | the graph fails with it, as without the harness, and so does the run: it ends `ERROR` with that error (`ToolNode(handle_tool_errors=False)`, `create_agent`'s default, `ToolRetryMiddleware(on_failure="error")`, a wrapper that raises it again); the call is recorded as failed. A graph that runs the harness's middleware (`ReAct`, `middleware()`: `GovernTools`) has the harness's rule instead: the model reads the failed result (`<tool> failed: <error>`) and the run goes on |
| Calls of one model step, one of which asks a person | the call that asks leaves its tool node once the step's other calls have ended, so a write beside it is journaled before the run pauses, and the resume runs only what was approved — whether a `ToolNode` runs the step's calls together or `create_agent` (and Deep Agents) runs each as a task of its own, which LangGraph would otherwise cancel when the call that asks raises |

## The graph's own run options

`framework_options=` (on `h.wrap`, or a run's own on `run`/`stream`/`start`) goes into the config
the harness calls `ainvoke`/`astream` with: `recursion_limit`, `configurable` keys your nodes
read, `tags`, `metadata`, `callbacks`; a run's `configurable` goes over the agent's key by key.
The run's thread is the harness's: a `configurable.thread_id` given is refused (pass
`run(thread=)`). The graph's own run arguments `context` (for a
`context_schema`) and `durability` go to the call beside the config. Another key is refused when you wrap or run
([configuration.md](../configuration.md#the-frameworks-own-run-options)).

```python
agent = h.wrap(graph, id="triage", framework_options={"recursion_limit": 40})
await agent.run(question, user="ada", framework_options={"configurable": {"region": "eu"}})
```

A run's input is the graph's: a `Command(update=..., goto=...)` is given to it as it is, and
`None` continues the thread where the graph stopped — after a static breakpoint
(`interrupt_before`, `interrupt_after`: the run that reached it ends as a success with nothing
asked), or from a checkpoint of the thread's history named in the run's own
`framework_options={"configurable": {"checkpoint_id": ...}}` (LangGraph's time travel: read the
history with `graph.aget_state_history` on the conversation's key, fork with
`graph.aupdate_state`).

## Streaming

`agent.stream(...)` yields contracts `RunEvent`s: `RUN_STARTED`, `CONTEXT_LOADED`, text deltas
(`TEXT_MESSAGE_*`, from the graph's `messages` stream: AI message chunks with text), the
harness tool calls (`TOOL_CALL_START/ARGS/END/RESULT`), `tool_notice` for writes, what the
graph's nodes write to LangGraph's `custom` stream mode (`get_stream_writer()`, a
middleware's `runtime.stream_writer`) as `CUSTOM` events named `custom` with the write as
their `value` (AG-UI's `CUSTOM` event; `agent.run`'s events and log have them too), and
`RUN_FINISHED` (its `data.result`, or the interrupt). Closing the stream early cancels the run.

## Durable runs, workers, schedules

`agent.start(input, user=...)` queues the run (its input JSON); `h.worker([agent]).run()` or
`python -m trellis.harness.worker module:h` executes it; `agent.schedule(cron, user=..., input=...)`
queues one on a cadence ([runs.md](../runs.md)). A worker saves the journal as progress after
every side-effecting harness call, so a worker that dies repeats none of them. The worker that
continues a paused run is any worker: see *Which checkpointer* above. The graph object
must be built the same way in every worker process (build it at import, in the module the
worker loads). Every framework's runs are queued, scheduled and cancelled the same way:
[examples/06_scenarios/runs_every_framework.py](../../examples/06_scenarios/runs_every_framework.py).

## Sub-agents and child runs

A wrapped agent called from the graph's own code — a tool, a node — is a child run of the
graph's run: `await research.run(question, user=trellis.current().user)` makes a run record
that names the graph's run, takes its tenant, thread and deadline and what is left of its time,
pauses the graph's run when it asks a person (the graph's resume answers it), keeps its journal
in the run's (a crash continues it) and is cancelled with it
([subagents.md](../subagents.md#automatic)). Deep Agents' `SubAgentMiddleware` gives a
`create_agent` graph the `task` tool, each call a child run as in a Deep Agent
([deepagents.md](deepagents.md#sub-agents-and-child-runs)). The other way round, the wrapped
graph is a `ReAct`'s sub-agent like any agent (`subagents=[agent]`): its own tools make that
tool a write. Runnable:
[examples/06_scenarios/child_runs_every_framework.py](../../examples/06_scenarios/child_runs_every_framework.py).

## AG-UI and A2A

`agent.serve_chat(app, identity=...)` and `agent.serve_a2a(app, url)` serve the graph like any
agent ([surfaces.md](../surfaces.md)); a remote A2A agent is an async callable, `await
a2a(url)(message)`, as the run inside one.

## Evaluation

`await h.evaluate(agent, dataset, [grounding(), exact_match(), llm_judge("...")])` and
`h.wrap(graph, judges=[...])` work on the graph unchanged (the evaluators come from
`trellis.harness.evals`); `llm_judge` asks the gateway's judge alias, or its own
`llm_judge(model=)`, never the graph's model.

## Where sandbox, skills and hooks go

| | Where |
|---|---|
| Sandbox | by default: `sandbox_exec`, offered per call to a `create_agent` graph (with `middleware()` or without it) and among `h.harness_tools()` for one built by hand ([sandbox.md](../sandbox.md#a-shell-by-default); `without=["code"]` turns it off); a sandbox of yours: `sandbox().tools()`, from a node through the run: `await trellis.current().tools.use(box.tools())`, then `tools.call("sandbox_exec", command=...)` ([sandbox.md](../sandbox.md)); a graph that binds `h.harness_tools()` and whose run is given a sandbox of yours runs the bound `sandbox_exec` in yours (the harness's is the fallback); a `ReAct` or Deep Agent of yours takes it as its backend |
| Skills | none of its own: a `create_agent` or Deep Agents graph built with `middleware(skills=src)` gets `list_skills` and `load_skill` per model call; one that binds its tools (built by hand, or without the harness's middleware) binds them, `tools=[*yours, *await h.harness_tools(), *skills.tools(src)]`; a graph that binds neither is told no skills ([skills.md](../skills.md#what-each-framework-does-with-them)) |
| Hooks | `h.wrap(hooks=[...])`: the run and tool hooks ([hooks.md](../hooks.md)); a model call is LangChain middleware: `create_agent(..., middleware=[...])` |
| Limits | `budget=Budget(...)` (`h.wrap` or `run`) is the one cross-engine cap: tokens, dollars and harness tool calls over the whole run, sub-agents included ([api.md](../api.md#budget)); its native turn limit is `framework_options={"recursion_limit": n}`: a run that reaches it ends `PARTIAL` with a `step_limit` warning, its answer the last text the model wrote in the turn (none: no answer), with no further model call |

## Native or ours: skills, prompts, sandbox

A `StateGraph` of your own has no prompt store or sandbox: `await h.prompt(...)` reads the
gateway's stored prompts; a `ReAct` takes the run's sandbox as its `backend=sandbox()`,
and a graph of yours its tools, `sandbox().tools()`, which govern and journal every command
([sandbox.md](../sandbox.md#native-sandboxes-theirs-or-ours)). Skills are given where the graph
takes them: `middleware(skills=src)`, or `skills.tools(src)` among its tools ([skills.md](../skills.md#what-each-framework-does-with-them)).

## Conversations

A graph with its own checkpointer keeps the conversation on its thread (the conversation's key,
`h.conversation`). Without one — and `ReAct`, whose checkpoint is the run's — memory's window
keeps it. That is the recommended setup, and what the benchmark builds: memory is the one
durable record of the conversation, any worker serves the next turn, and no thread grows in a
worker's memory; give the graph `RunCheckpointer()` (or build it with `middleware()`, which
brings it) so a pause still resumes in place. With memory off, the run store's earlier turns
are given instead, as messages before the question
([runs.md](../runs.md#earlier-turns-with-memory-off)). `mode="steer"` reaches a graph with the harness's middleware (`ReAct`,
`middleware()`: `HarnessTools.before_model` adds the message before the next model call, kept in
the graph's messages and in the run's transcript); any other graph waits as `"queue"`, said once
([runs.md](../runs.md#a-message-to-a-busy-conversation-mode)).

## Limits

* **Not supported through the public API.** The harness's tool sources (`openapi(...)`,
  `mcp(...)`, `a2a(...)`, `sandbox().tools()`) are not LangChain tools: given to
  `create_agent(tools=)` or `create_deep_agent(tools=)`, LangChain refuses them when the graph
  is built (its own `ValueError`, "The first argument must be a string or a callable with a
  `__name__` for tool decorator"), and a hand-built graph cannot bind one. They reach a run
  through `ReAct(tools=)`, a function target, or `trellis.current().tools.use(...)` in a
  hook's `on_run_start` (offered after the graph's own tools where the harness offers the
  run's tools per call: a `create_agent` or Deep Agents graph with a tool node). A graph
  without `middleware()` — a `create_agent` or Deep Agents graph wrapped without it, and every
  hand-built `StateGraph`, which takes no middleware — gets no prompt cache, no fitting of its
  history to the window, no figures check of its answer and no answer at its step limit
  (LangGraph's `recursion_limit` ends the run `PARTIAL`, with the last text the model wrote): `h.wrap` says so once, in a log
  warning, for the first two.
* `middleware()`'s planning is named as itself (`Planning`), and steps aside for a
  `TodoListMiddleware` of yours, before or after it in `create_agent` (found when the graph is
  wrapped) as in `create_deep_agent` ([deepagents.md](deepagents.md#planning)): yours works as
  it does alone — its `write_todos`, its description and guidance, offered from the first
  call — and the model is offered one `write_todos`. Without yours, the harness's own offers
  `write_todos` on a long task only ([react.md](react.md)).
* `middleware()` brings middleware named as LangChain's own — `ContextEditingMiddleware` (with a `context_window`), `ModelCallLimitMiddleware`
  (`max_steps`) and `AnthropicPromptCachingMiddleware` (the prompt cache). `create_agent`
  takes one middleware per name: given one of those of your own beside `middleware()`, it
  raises `AssertionError: Please remove duplicate middleware instances` when the graph is
  built, before the harness sees it. Leave yours out and set the harness's (`max_steps=`,
  `context_window=`), or build the graph without `middleware()` and keep yours. `ReAct`
  refuses the same with a `ConfigurationError` naming the middleware and the parameter that
  sets it.
* The harness runs a graph asynchronously (`astream`), so a middleware is what it is under
  LangChain's own `ainvoke`: a sync `before_model` or `after_model` runs, and a middleware
  with only the sync `wrap_tool_call` or `wrap_model_call` fails with LangChain's own
  `NotImplementedError` ("... is not available"): give it the async hook
  (`awrap_tool_call`, `awrap_model_call`). The harness does not patch the library to run it.
* MCP elicitation through LangChain's own MCP adapter is not mapped to the run's question:
  `langchain.mcp` (langchain 1.5) raises a LangGraph interrupt of type `mcp_elicitation` for
  a server's question, and it needs `fastmcp`, which trellis-harness does not depend on
  (`import langchain.mcp.elicitation` fails with `No module named 'fastmcp'` in a tested
  install; `langchain-mcp-adapters` is not a dependency either). Such an interrupt reaches
  the run as a graph's own `interrupt(...)`: asked as it is, answered with the raw value. An
  MCP server given the harness's way (`mcp(...)`) asks through the run's `ask`, one question
  with the server's schema ([tools.md](../tools.md#a-server-that-asks-mcp-elicitation)).
* With a `PIIMiddleware`: the run store keeps the run's input as it was given — a retry and
  a resume run the graph from it — so the stored input is not redacted; and a run that fails
  before its graph returns a state records the question as it was asked, not as the
  middleware would have left it. What the model is sent, the stream, the memory context and
  the recorded turn of a run that ends are covered (above).
* A graph's tools are fixed when it is compiled: a tool of a part turned off
  (`h.wrap(without=)`, a run's `without=`) stays bound, and so do the tools a stall holds back: a `create_agent` graph's model calls are offered what the run offers (the
  harness runs it with one more `awrap_model_call` handler; `ModelHooks` does the same); a
  hand-built `StateGraph` binds its model's tools in its own node code, which the harness
  cannot reach, so it is offered every tool it bound — the hints name the tools that fit in its context only, and
  a call of a part turned off is an error the model reads ("off in this run"). The harness's
  own tools (`h.harness_tools()`) say what they said when they were bound
  ([above](#the-harnesss-tools-on-a-graph-you-build)).
* A tool call whose arguments the chat model could not parse (`AIMessage.invalid_tool_calls`,
  as langchain-openai reports broken JSON) is not a call to `create_agent` (or Deep Agents):
  the run ends on that message, and the model is told nothing — unless the graph has the
  harness's `ModelHooks()` middleware (as `ReAct` does): it answers each such call ("`<tool>`
  was not run: its arguments are not valid JSON (...). Call it again with arguments that fit
  its schema."), asks the model again, and sends the broken arguments back as `{}` (a strict
  server refuses a history that holds them). Streamed, LangChain reads broken JSON leniently
  (`{}`, or what it could parse), and the tool's schema check answers the call instead.
* A custom state without `messages` gets no context message: read `trellis.current().context`.
* An `InMemorySaver` pause resumes in place only in the process that paused; elsewhere a
  harness pause is a re-run from the journal and a graph's own pause fails with
  `PauseNotHeld` (above).
* The run's stream is the harness's events, read from the graph's `messages`, `values` and
  `custom` stream modes as `graph.astream` gives them (a sub-graph's model text included; a
  sub-graph's `custom` writes, as LangGraph has them without `subgraphs=True`, are not): the
  `updates`, `debug`, `tasks` and `checkpoints` modes are not on it.
* A harness call made `MAX_REPEATS` (3) times in a row with the same arguments is refused as a
  stall — a model repeating one decision, step after step. The same decision made again by
  the graph (a task its `RetryPolicy` runs again, a call a `ToolRetryMiddleware` tries again)
  is not counted.
* Code outside tool calls — your own nodes, the model calls — runs again on a re-run (no
  checkpointer): keep side effects in tools.

## Run it

* [`examples/02_way1_langgraph/agent.py`](../../examples/02_way1_langgraph/agent.py) — `create_agent`, no
  checkpointer, an approval re-run from the journal.
* [`examples/02_way1_langgraph/stategraph.py`](../../examples/02_way1_langgraph/stategraph.py) — a hand-built
  `StateGraph` with a checkpointer: a harness approval in the tool node, then the graph's own
  `interrupt()`.
* [`examples/05_features/langgraph_interrupt_fields.py`](../../examples/05_features/langgraph_interrupt_fields.py) —
  the graph's own `interrupt({...})` with options, several picks, a component and an assignee.
* [`examples/02_way1_langgraph/hitl_middleware.py`](../../examples/02_way1_langgraph/hitl_middleware.py) —
  `HumanInTheLoopMiddleware`: an edit, then a reject with a reason.
* Tests: `tests/integration/test_langgraph.py`, `tests/integration/test_hitl_middleware.py`,
  LangGraph's and `create_agent`'s own features one by one in
  `tests/integration/test_langgraph_library.py`, `test_create_agent_library.py`,
  `test_tool_updates.py` and `test_tool_errors_library.py`, and against the real services
  `tests/live/test_live_matrix.py` (`langgraph`, `stategraph`).
