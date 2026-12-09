# Deep Agents

`create_deep_agent(...)` returns a compiled LangGraph graph, so a Deep Agent is wrapped like any
graph — everything on the [LangGraph page](langgraph.md) applies: its own tools governed as it
runs them, the harness's added with `middleware=trellis.middleware()` (or `HarnessTools` alone),
`agent.run`/`stream`/`resume` instead of `graph.ainvoke`, pauses in place with a checkpointer.
This page is what is particular to Deep Agents. `ReAct` is a Deep Agent built this way
([react.md](react.md)): every Deep Agents feature, plus the harness's middleware.

**Install:** `pip install 'trellis-harness[deepagents]'` (brings `[langgraph]`).

This page is Way 1: the harness runs the Deep Agent. Called yourself, a Deep Agent is a
LangGraph graph, and the Way 2 recipe applies as it is: [blocks/langgraph.md](../blocks/langgraph.md).

## Using an existing Deep Agents project

```python
from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware
from trellis import middleware
from trellis.harness.middleware import RunCheckpointer

tools = [refund, lookup_order]  # LangChain tools: the graph's own, governed as it runs them
graph = create_deep_agent(
    model=model,
    tools=tools,
    system_prompt="You process refund requests.",
    # Deep Agents' planning (write_todos), as Deep Agents takes it; then the harness's part of
    # ReAct: the MCP and memory tools per call, offered per turn as the run offers them; the step limit and stall
    # guard; the hooks, spans and call_timeout
    middleware=[TodoListMiddleware(), *middleware(max_steps=20, call_timeout=60)],
    subagents=[
        {
            "name": "order-checker",
            "description": "Looks up an order.",
            "system_prompt": "Look the order up.",
            "tools": tools,  # the same tools
            "model": model,
        }
    ],
    interrupt_on={"send_email": True},  # Deep Agents' own approvals (optional)
    checkpointer=RunCheckpointer(),  # the checkpoint in the run: a resume continues in place
)
agent = h.wrap(graph, id="refunds")
result = await agent.run("Refund order o-7.", user="ada", thread="ticket-7")
```

Without `middleware()` the graph still runs governed, its model calls offered the run's harness
tools after its own — the gateway's MCP tools, the memory tools, scheduling, `list_runs`,
`ask_user`, the skill tools — and their calls answered as `middleware()` answers them (said once
at `h.wrap`); a sub-agent's graph is its own and is offered none. The step limit, the stall
guard, the model-call hooks and `call_timeout` are what `middleware()` adds
([react.md](react.md#middleware-on-your-own-graph)). Any
checkpointer of yours works too (`InMemorySaver`, Postgres); `RunCheckpointer()` keeps the
run's checkpoints in the run's journal — Deep Agents' delta-kept `messages` and `files`
included — so a resume on another worker continues it. A graph built with `middleware()` and
no checkpointer is run with it. Runnable:
[examples/02_way1_deepagents/middleware.py](../../examples/02_way1_deepagents/middleware.py).

## What the harness sees in a Deep Agent

| Part | |
|---|---|
| Your tools | the graph's own, governed at each call as the graph runs them: the catalog's risk and rules, approvals, journal, records, spans — in the main agent and in a sub-agent alike (a sub-agent's calls happen inside the run, so they are the run's) |
| Sub-agents (`subagents=[...]`, the `task` tool) | each `task` call is a child run of the run ([below](#sub-agents-and-child-runs)): its own record, its turns in memory, its spans in the run's trace. Give a sub-agent the tools it needs (`"tools": tools`); the default `general-purpose` sub-agent gets the graph's own tools (`create_deep_agent(tools=)`), not those `middleware()` offers per call, nor its step limit: name it to give it them ([below](#the-general-purpose-helper)) |
| Planning (`TodoListMiddleware`, `write_todos`) | Deep Agents' own, opt-in there: `create_deep_agent` has no `write_todos` until you add LangChain's `TodoListMiddleware` ([below](#planning)). The plan lives in the graph's state (`state["todos"]`, read with `graph.aget_state(...)` on the thread); `write_todos` is the library's tool, not a harness tool |
| Built-in tools | Deep Agents' own. Those that only change the graph's state — `write_todos`, `ls`, `read_file`, `write_file`, `edit_file`, `glob`, `grep` on its default backend — run as they are, never governed or journaled (the run's checkpoint keeps them), and each call is recorded once as the run's call — on its stream, a step, in memory's record — with its real status (an `Error` it answers is a failed call); `execute` is governed as a write (the catalog's risk over it), and a tool of yours as any of the graph's own is — one that shares a built-in's name too; `task` is a child run. On the run's own sandbox backend (`sandbox().deep_agent()`) the file writes are the run's scratch work, governed and announced, never asked. On another backend outside the graph's state (a disk, a store), the file tools change real files and are governed too, `ls`, `read_file`, `glob` and `grep` as reads, `write_file`, `edit_file` and `delete` as writes — a write asks the person (allow once, for this conversation, always with memory, deny), as a tool of yours that writes does, never only announced — in the main agent and its sub-agents alike. A `CompositeBackend` is decided call by call, by where Deep Agents routes the path: a file on a state route is the graph's own, a file on a disk, store or sandbox route is governed — and so is a read of the run's skills under `/skills/` (a `SKILL.md` or a file of its skill: a read, recorded, never asked), and so is a listing or a search from a folder that holds such a route. Gate more with `interrupt_on` — the harness turns that pause into an approval in the run store like any other |
| `interrupt_on={tool: True \| InterruptOnConfig}` | LangChain's `HumanInTheLoopMiddleware`: an approval of the calls it holds, answered with `approve`, `edit`, `reject` (with a reason the model reads), `answer` ([interrupts.md](../interrupts.md#framework-approvals-langchains-middleware-and-openai-agents-needs_approval)); needs a checkpointer |
| Hooks | the tool and run hooks as for every target; a model call is LangChain middleware, as for `create_agent`: `create_deep_agent(..., middleware=[yours, ModelHooks()])` ([hooks.md](../hooks.md)) |
| A stored prompt of the gateway (`middleware=[ModelHooks(prompt=stored("triage"))]`) | pinned at each run's start, journaled and said (a `prompt` event, the span's `trellis.prompt.*`); each model call gets the version the run pinned ([prompts.md](../prompts.md)) |
| Tool hints | as for a `create_agent` graph ([langgraph.md](langgraph.md#what-is-automatic)): the hints name the tools that fit beside the context and take none away: each model call of the main agent is offered every harness tool the run offers; Deep Agents' state tools (`ls`, `read_file`...) and `task` are always offered, its other own tools as the run offers them; a sub-agent's model is offered the tools it was built with, and their calls are governed and recorded as the run's |
| Memory | the context as a leading system message of the main agent, sent to the model with the turn's question, after the history a prompt cache keeps; a sub-agent, a child run, gets the context for its task before the task description (`## Your task`); the memory tools come with `HarnessTools` (or `await h.memory_tools()` for a sub-agent you give them to) |

Deep Agents' own `memory=[...]` (AGENTS.md files) and `skills=[...]` are prompts it loads from
its backend; they are independent of the memory service and can be used beside it.

## Planning

Deep Agents plans with LangChain's `TodoListMiddleware` (`write_todos`), which it leaves to you:
`create_deep_agent(..., middleware=[TodoListMiddleware(), *middleware()])`. With `middleware()`
on, it works as it does alone — offered from the first call, its own guidance in the
instructions — at every window: known small or large, or unknown (`context_window=None`).
The harness's planning (`Planning`, which in `create_agent` and `ReAct` offers `write_todos` on
a long task) stays out of a Deep Agents graph: `create_deep_agent` binds its backend to the
middleware it is given, and there `Planning` steps aside — no tool, no name of LangChain's, so
your `TodoListMiddleware` beside it is no duplicate. Without one, a Deep Agent has no
`write_todos`, as Deep Agents alone.

The list is the graph's state, and the model reads it in the `write_todos` call that wrote it.
When no such call is in a request — the older turns' calls left out to fit a small window
(`FitWindow`), a summary in their place, or the earlier turns replayed as text (a graph with no
thread of its own) — the list as last written opens the turn's question ("Your todo list
(write_todos), as you last wrote it: ..."); the instructions stay as they are. A graph with no
thread of its own carries its todos to the next turn though LangChain leaves `todos` out of a
graph's input (the turn starts with them written to its state).

Measured on Haiku (`claude-haiku-5-5`, 2026-11-15, the complex suite's `carry` todo cases and
long multi-step cases, `--adapter deepagents --variant todos`, with and without a checkpointer
of its own) at windows of 8,000, 16,000, 32,000 and 128,000 tokens and unknown: `write_todos`
offered on every call of the main agent and used to plan in every todo case, the list seen by every
later turn's request, every todo turn right at every window, 79 of 80 strict turns (one
rounding slip of the model's)
([docs/research/deepagents-planning-2026-11-15](../research/deepagents-planning-2026-11-15/README.md)).
At a small window `write_todos` is kept by its first sentence when whole it would crowd out the
task's tools.

## Sub-agents and child runs

A `task` call is a child run of the run (`bridges.helpers`): its record names the run
(`h.runs.iterate(parent_run_id=...)` lists it), the memory context for its task comes before
the task description, its tool calls are governed under the catalog's rules and recorded under
its own run, its task and answer go to memory under it, its model calls count toward the run's
budget, and a sub-agent cut by a crash is ended by the worker that continues the run
([subagents.md](../subagents.md#automatic)). The wrapped Deep Agent is, the other way round, a
`ReAct`'s sub-agent like any agent (`subagents=[agent]`). Runnable:
[examples/06_scenarios/child_runs_every_framework.py](../../examples/06_scenarios/child_runs_every_framework.py).

A sub-agent's files and the rest of what `task` returns to the main agent are a `Command`
updating the graph's state: the journal keeps it with the call, so a run that replays the
`task` call (a resume without a checkpointer) has the sub-agent's files without the sub-agent
working twice ([langgraph.md](langgraph.md#a-tool-of-the-graphs-own-what-it-returns-what-it-raises)).
A sub-agent that forks the main agent's conversation (`mode="fork"`) is a child run like any.

### The general-purpose helper

Deep Agents builds its default `general-purpose` helper with the graph's own tools — those given
to `create_deep_agent(tools=)` — and, of the graph's middleware, only what takes one of its
default slots. So the tools `middleware()` offers each model call (the MCP, memory and runs
tools) and its step limit stay the main agent's: the helper is not offered them, and it is
bounded only by LangGraph's `recursion_limit`, the run's timeout and its `budget`. Deep Agents'
own way to change the helper is a sub-agent of its name, and given `middleware()` it has the
run's tools and a step limit of its own:

```python
from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT

graph = create_deep_agent(
    model=model,
    tools=tools,
    middleware=middleware(max_steps=20),
    subagents=[
        {**GENERAL_PURPOSE_SUBAGENT, "model": model, "middleware": middleware(max_steps=20)}
    ],
)
```

Built with `**given` (`given = deep_agent(skills=src)`), give it the skills too (`"skills": given["skills"]`), as
Deep Agents gives its default one the main agent's. `ReAct` gives its helper so
([react.md](react.md)).

## The store

A Deep Agent compiled without a `store` gets the memory service as its store, so a `StoreBackend` writes the user's memories
([langgraph.md](langgraph.md#what-is-automatic)).

## Where sandbox, skills and hooks go

| | Where |
|---|---|
| Sandbox | by default, with a backend that runs no command (its own default): Deep Agents' own `execute`, in the run's working folder on this machine — the harness gives the graph's files backend Deep Agents' own `CompositeBackend`, its files where they were ([sandbox.md](../sandbox.md#a-shell-by-default); none beside permissions over its files); `create_deep_agent(model, **sandbox().deep_agent())`: its `backend=`, the run's own sandbox (its file writes there the run's scratch, unasked); or a backend of Deep Agents' own (below) |
| Skills | through Deep Agents' own `SkillsMiddleware`: `create_deep_agent(model, **deep_agent(skills=src))` (or `deep_agent(sandbox(), skills=src)`) gives a `/skills/` route of its backend serving the calling run's skills (every one listed, however many, as Deep Agents lists the skills it finds, each read with its own `read_file`: no cut, no ranking, no `list_skills`/`load_skill` beside it); built without it, the graph takes `list_skills`/`load_skill`: `middleware(skills=src)`, or `tools=[..., *skills.tools(src)]` ([skills.md](../skills.md#what-each-framework-does-with-them)) |
| Hooks | `h.wrap(hooks=[...])`: the run and tool hooks ([hooks.md](../hooks.md)); a model call is LangChain middleware: `create_deep_agent(..., middleware=[...])` |
| Limits | `budget=Budget(...)` (`h.wrap` or `run`) is the one cross-engine cap: tokens, dollars and harness tool calls over the whole run, sub-agents included ([api.md](../api.md#budget)); its native turn limit is LangGraph's: `framework_options={"recursion_limit": n}` |

## Native or ours: skills, prompts, sandbox

* **Skills:** Deep Agents' own `create_deep_agent(skills=[...])` over your own backend is yours;
  skills kept in a store go through the same middleware with `deep_agent(skills=src)`
  ([skills.md](../skills.md#what-each-framework-does-with-them)).
* **Prompts:** Deep Agents takes text: `system_prompt=(await h.prompt("triage")).text` for a
  stored prompt of the gateway ([prompts.md](../prompts.md#native-or-ours)).
* **Sandbox:** prefer its own backend for `execute` (`BaseSandbox`, `LangSmithSandbox`),
  gated with `interrupt_on`; `**sandbox().deep_agent()` when every command must be governed by
  the catalog and journaled ([sandbox.md](../sandbox.md#native-sandboxes-theirs-or-ours)).
  `LocalShellBackend` is the host's shell, unisolated: a graph whose `execute` reaches one
  (its own backend, a `CompositeBackend`'s default, a sub-agent's) runs it as the library does,
  each command the run's own call (announced and recorded) — as Claude Code's and Kimi Code's
  shells run; `TRELLIS_HOST_EXECUTION=deny` refuses it at `h.wrap`, and `sandbox()` is the
  isolated backend ([governance.md](../governance.md#commands-on-the-host)).

## Approvals, streaming, durable runs, surfaces, evaluation

As for any graph ([langgraph.md](langgraph.md)): a harness tool that asks pauses inside the
tool node (in place with a checkpointer, by re-run without), `stream` yields the run's events,
`start`/workers/`schedule` run it durably (an `interrupt_on` pause resumed by another worker
needs a checkpointer every worker can reach; a harness approval resumed there is answered from
the journal — [which checkpointer](langgraph.md#approvals-and-pauses)), `serve_chat`/`serve_a2a`
serve it, and `h.evaluate`/judges score it (`llm_judge` asks the gateway's judge alias (or its own `model=`)).

A tool of the agent's own that asks with LangGraph's `interrupt(value)` (a checkpointer
needed) is the graph's own question: a dict `value` carries `options` (several picks with
`multiple`), `expects` with `ui_schema`, `component` with `props`, and `assignee` onto the
`Interrupt` as `ask(...)` does, the answer is checked the same way, and the tool gets it as
given ([the table](langgraph.md#approvals-and-pauses)).

A Deep Agent is a graph: `framework_options=` goes into its run's config as for any graph
(`recursion_limit`, `configurable` keys, merged key by key; a `thread_id` among them is
refused: the thread is `run(thread=)` —
[langgraph.md](langgraph.md#the-graphs-own-run-options)).

## Conversations

As for [LangGraph](langgraph.md#conversations): a Deep Agent built with `HarnessTools` in its
middleware (`ReAct`'s, or `middleware()`) takes a `mode="steer"` message before its next model
call; one without waits as `"queue"`, said once ([runs.md](../runs.md#a-message-to-a-busy-conversation-mode)).

## Its files and the harness's shell

On the harness's shell (`ReAct` on Deep Agents, a `create_deep_agent` graph on the shell the
harness gives it, and their `task` helpers given `middleware()`), Deep Agents' file tools work
on the graph's state and `execute` on the run's working folder: two sets of files. What
crosses, and what the model is told:

* A result Deep Agents saves in the state (over 80,000 characters, at
  `/large_tool_results/<call id>`) is written into the shell before `execute` runs, at that
  path; its stub says so, with the command to use, as the harness's own saved results' stubs do.
* A file the model writes directly in `/outputs/` with `write_file` or `edit_file` is written
  into the shell's `outputs/` before `execute` runs (once for each content: a command's later
  change is not undone), and is given to the user when the run succeeds, read from the state
  the run ended with — a file written before a pause, or by a `task` helper, too. Its write
  says so. A file past 50 MiB is not written there nor given (a warning says so).
* Everything else stays on its side: a file `write_file` makes elsewhere is not a command's,
  and a file a command makes is not `read_file`'s, `ls`'s, `glob`'s or `grep`'s. `execute`'s
  description says this once, with the route for each (a command writes the file a command
  reads, and reads the file a command wrote): 87 tokens a call (`cl100k`). Deep Agents' own
  lines sending a command's reading and search to the file tools are taken out of it (72
  tokens fewer on a graph of your own), and its list of the routes the shell cannot reach (`/`)
  is followed by the two folders it can (33 tokens). A scratch file's note names the route to
  the user: `/outputs/`, with `write_file` or a command.

Not done, and why: a file at any other path is not made a command's at the same path, since
the shell maps only `/outputs`, `/large_tool_results` and `/skills` (any other absolute path
is the machine's own); and a command's file is not made visible to the file tools (it would
route `/outputs/` to the shell's folder, a change to where the graph's files live). A file
`delete`d from `/outputs/` after a command ran is still in the shell's `outputs/`, and given.
After a pause, the attempt that resumes does not know what an earlier one wrote into the
shell: a file a command changed after that write is written over at the next command, and
the state's copy is the one given.

## Limits

* Tools are bound when the graph is built, as for `create_agent`: give it the harness's
  middleware (`create_deep_agent(..., middleware=[ModelHooks()])`) to hide from the model the
  tools of a part turned off later; without it they are offered, and a call is refused
  ([langgraph.md](langgraph.md#limits)).

* Deep Agents' state tools (`write_todos`, the files on its default backend or on a state
  route of a `CompositeBackend`) are not governed or journaled (above): the graph's
  checkpoint keeps what they did; gate them with `interrupt_on`. Each call is still recorded
  once as the run's call (on its stream, a step, in memory's record) with its real status,
  and a resumed run records it once.
* A graph with no thread of its own — `ReAct`, a graph compiled without a checkpointer or
  with `RunCheckpointer()` — keeps its state files and todos from one turn of a conversation
  to the next (with its background tasks), as a checkpointer of its own would, kept in the
  file store (`TRELLIS_FILES_URL`: a bucket for several servers) so a turn on any server has
  them: up to 256 KiB in one file per turn, and past that its largest files each kept whole
  as an object of its own beside it, named by its content (a file no turn changed is not sent
  again; one a turn deleted or replaced is removed). The conversation's messages are never
  carried this way. Measured
  on Haiku (the complex suite's `carry` set, three runs each): `ReAct` with a backend and
  `create_deep_agent` with and without a checkpointer of its own answered every later turn
  that needs an earlier file or todo list, and no later turn's file tool lost a file.
* A sub-agent's harness call that asks pauses the whole run (the interrupt names the call), and
  the approval resumes the sub-agent where it stopped with a checkpointer, or re-runs the run
  from its journal without one — either way the call runs once.
* `middleware()` beside a middleware of your own with one of its names fails when the graph
  is built (`AssertionError: Please remove duplicate middleware instances`, LangChain's):
  see [langgraph.md](langgraph.md#limits). `TodoListMiddleware` is not one of them in a Deep
  Agents graph: there the harness's planning steps aside for yours ([Planning](#planning)).
* A sub-agent is given the context for its task, not the main agent's tools: give it the
  memory tools (`memory_search`) when it should read memory itself.
* The harness knows Deep Agents' state tools by name (`write_todos`, the file tools). A tool
  another of its middleware brings that says nothing of what it does asks a person at each
  call, as any undeclared tool: `compact_conversation` (`SummarizationToolMiddleware`) does —
  give it its risk in the tool catalog to have it run unasked.
* Deep Agents' built-in tools are sent with every model call: `ls`, `read_file`, `write_file`,
  `edit_file`, `delete`, `glob`, `grep` and `task` are 3,854 input tokens a call on Claude
  (`count_tokens`; `grep` 1,107, `glob` 903, `task` 874, `read_file` 858 alone). None of them
  duplicates a harness tool on a graph built with `middleware()`: `read_file` is Deep Agents'
  only, planning is the `TodoListMiddleware` you add (the harness's steps aside), `task` is the
  only helper tool. They are the agent's own and stay offered; with
  `middleware()`'s prompt cache they are in the cached prefix. To drop ones an agent never needs,
  use Deep Agents' own `HarnessProfile(excluded_tools=...)` (`register_harness_profile`).

## Run it

* [`examples/02_way1_deepagents/agent.py`](../../examples/02_way1_deepagents/agent.py) — planning with
  `TodoListMiddleware`, an approval resumed in place.
* Tests: `tests/integration/test_deepagents.py`, `tests/integration/test_hitl_middleware.py`
  (`interrupt_on`), Deep Agents' own features one by one in
  `tests/integration/test_deepagents_library.py` (sub-agents, backends, permissions, memory
  files and skills, summarization, a rubric, a profile), and against the real services
  `tests/live/test_live_matrix.py`
  (`deepagents`: a sub-agent calling a harness tool and pausing for its approval, `write_todos`,
  `interrupt_on`, a catalog rule set after the graph was built).
