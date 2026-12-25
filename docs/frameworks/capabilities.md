# What each framework does itself, and where the harness adds its own

The reference every adapter change is checked against. It answers two questions per framework:
what the framework already does on its own, and where the harness adds something of its own.

**The rule** ([DESIGN_RULES.md](../research/DESIGN_RULES.md), rules 1 and 2):

* **The framework's own way first.** Where the framework has a capability, in the agent as you
  configured it (with or without a sandbox, one agent or several), the harness uses it and adds
  nothing beside it.
* **Ours only as a fallback:** where that agent has no such capability, or where the
  framework's own dies with the process (a server ends the process after each run, so a
  framework's in-process timer would never fire).
* **What the harness adds must not change the framework's own behaviour.** Each addition is
  listed below ([what the harness adds](#what-the-harness-adds-to-each-request)) with its
  reason; the contract tests (`tests/contract/test_native_*.py`) run each framework alone and
  wrapped and fail on any other difference.
* **`ReAct` is ours.** It is a Deep Agents graph the harness builds, so the harness's own
  tools go on top of what Deep Agents gives it. The rule above holds for the frameworks we do
  not own: Claude Agent SDK, Kimi Code, OpenAI Agents SDK, LangChain `create_agent`, a Deep
  Agents graph you build (`create_deep_agent`) and a LangGraph graph you build by hand.

**Grades.** Every cell carries how it is known: **R** recorded (the framework run alone and
wrapped against a scripted model, its requests compared), **C** read in the installed source,
**T** an existing test, **N** not checked. A change rests on R or T; a C cell is recorded
before code relies on it.

**Versions read:** langchain 1.5.0, langgraph 1.2.22, deepagents 0.7.38, openai-agents 0.24.0,
claude-agent-sdk 0.2.182 with its bundled Claude Code CLI 2.1.325, Kimi Code 2.6.2. The
harness now runs Kimi Code 2.8.1 (`compat.BINARIES`, `>=2.8.1,<2.9`): the Kimi cells graded C
were read in 2.6.2 and are not read again in 2.8.1; a T cell rests on the tests, which run
2.8.1. What is known to differ in 2.8.1 is said where it is described (the project reminder,
below; the rest in the CHANGELOG's "Kimi Code 2.8.1 (was 2.6.2)").

## The harness's own pieces

What "ours" means in the tables:

| Piece | What it is |
|---|---|
| Gateway MCP tools | The tools your Bifrost virtual key allows. Your tools, not a copy of any framework's. |
| Schedule tools | `schedule_task`, `list_schedules`, `update_schedule`, `cancel_schedule`: durable, in the run store. |
| `list_runs` | The user's runs in any chat: status, why one failed, approvals, steps, spend. |
| `ask_user` | A question to the person; the run pauses until it is answered. |
| `read_file` | Pages a result too large to read, kept whole in the run's journal. |
| `query_result` | Read-only SQL over a result's rows: exact counts, sums and rankings. |
| `sandbox_exec` | A shell in a working folder of the run's own. |
| Memory tools | The memory service's tools, with memory on (memory work is parked; not changed here). |
| The per-turn note | The run's context: the date, "This conversation", the asking rule, the `outputs/` note, the `query_result` line, and memory's context with memory on. Where it goes before the user's words it is marked off (`history.marked`): `<memory_context>` with memory on, `<context>` with memory off, which never calls it memory's. |

## Capabilities

Columns: **Claude** (Agent SDK with Claude Code), **Kimi** (Kimi Code over ACP), **OA Agent**
(OpenAI `Agent`), **OA Sandbox** (OpenAI `SandboxAgent`), **create_agent**, **Deep Agents**
(a graph you build), **Graph** (a LangGraph graph you build by hand), **ReAct** (ours).
"own" is the framework's own and used; "ours" is the harness's fallback.

| Capability | Claude | Kimi | OA Agent | OA Sandbox | create_agent | Deep Agents | Graph | ReAct |
|---|---|---|---|---|---|---|---|---|
| Ask the person | own `AskUserQuestion` (C, R) | own `AskUserQuestion` (C) | ours (C) | ours (C) | ours (C) | ours (C) | ours, bound by you (C) | ours |
| Approve a call | own gate, governance decides (T) | own gate, governance decides (T) | own gate, governance decides (T) | own gate (T) | own gate (T) | own gate (T) | own gate (T) | ours |
| Shell | own `Bash` (C) | own `Bash` (C) | ours, or own with a shell tool (C) | own `exec_command` (C) | ours, or own with its shell middleware (C) | own `execute` (C) | ours (C) | own `execute`, our folder |
| Files | own (C) | own (C) | none | own (C) | none | own (C) | none | own when asked |
| Store and page an oversize result | own: saved to a file (C) — **ours runs first today** | own: saved to a file (C) — **ours runs first today** | ours (C) | ours (C) | ours (C) | own (C) | ours (C) | ours on top of own |
| Exact compute over rows | ours (C) | ours (C) | ours (C) | ours (C) | ours (C) | ours (C) | ours (C) | ours |
| Skills | own plugin, your source (T) | own skills folder, your source (T) | ours (C) | own `Skills`, your source (T) | ours (C) | own skills middleware, your source (C) | yours to call (C) | Deep Agents' skills middleware, your source — **planned** |
| Tool search | own `ToolSearch`, on (C, R) | own, experimental, off: left off (C) | own hosted, opt-in: left as is (C) | same (C) | own selector middleware, opt-in: left as is (C) | none | none | ours, where the window holds tools back |
| Scheduling | own dies with the process: off, ours (C, T) | own dies with the process: off, ours (C, T) | ours (C) | ours (C) | ours (C) | ours (C) | ours (C) | ours |
| Runs: list, background, stop | ours (own background work dies with the process) (C) | ours (same) (C) | ours (C) | ours (C) | ours (C) | ours (C) | ours (C) | ours |
| Today's date | own, stored — **ours too today: twice** (C, R) | own, stored (C) — ours too: N | ours (C) | ours (C) | ours (C) | ours (C) | ours (C) | ours |
| Summarizing a long chat | own auto-compact, on (C) | own, on (C) | opt-in, off (C) | own, on (C) | opt-in, off (C) | own, on (C) | none | ours, Deep Agents' when asked |
| Conversation history | own transcript (C) | own session (C) | your session (C) | your session (C) | your checkpointer (C) | your checkpointer (C) | your checkpointer (C) | ours |
| Planning list | own (C) | own (C) | none | none | opt-in (C) | not by default (C) | none | LangChain's todo list |
| Sub-agents | own `Agent` (C) | own `Agent` (C) | own handoffs, agent tools (C) | same (C) | none | own `task` (C) | your subgraphs | own `task` |
| Gateway MCP tools | ours (T) | ours (T) | ours on the first agent — **not after a handoff today** (C, R) | same | ours with `middleware()` — **none without it today** (C) | same as create_agent | ours, bound by you (C) | ours |

### Notes on the cells

* **Ask the person.** Claude offers `AskUserQuestion` only when `can_use_tool` is set; the
  harness sets it, and answers it as the run's question. Kimi asks with forms
  (`elicitation/create`) when its client says it can show them; the harness says so. No other
  framework has a question tool: LangChain's approval middleware can answer a tool you write,
  and LangGraph's `interrupt` is a node's code, so `ask_user` is added
  (`Agent.tools_for`: only where `Adapter.asks` is false, in a run a person reads).
* **Shell.** Decided per agent (`Adapter.code`: `own`, `default`, `none`). A Deep Agents graph
  on its default file backend lists no `execute`; the harness gives Deep Agents' own `execute`
  its working folder (`Adapter.give_shell`), so the tool stays Deep Agents'. With file
  permissions set, Deep Agents refuses a shell, and none is added.
* **Store and page an oversize result.** Claude saves a shell output over 30,000 characters,
  any tool's result past its size limit, and an MCP result over its token limit (25,000 by
  default) to a file, and the model reads it back. Kimi saves any result over 50,000
  characters to a file in its home and tells the model to page it with `Read`. Deep Agents
  saves a result over 20,000 tokens under `/large_tool_results/` and reads it with
  `read_file`. OpenAI Agents and LangChain cut nothing (OpenAI's `ToolOutputTrimmer` is opt-in
  and shortens older results only). Today the harness raises Claude's MCP limit to 60,000
  tokens and cuts its own tools' results at 80,000 characters, and at Kimi's 50,000 on Kimi
  (its `Profile.results`: Kimi's cut is not a setting), so on Claude and Kimi ours runs
  before theirs: to change, after the file's place and lifetime are recorded. A run
  `without={"results"}` has none of ours, on every framework: the result reaches the framework
  whole, Claude's MCP limit is left at its default, and each framework's own handling above
  applies — neither `read_file` nor `query_result` is offered
  ([configuration.md](../configuration.md#what-is-on-and-how-to-turn-it-off)).
* **Exact compute over rows.** A table of `results.TABLE_ROWS` rows or more is also kept, and
  the model is told to compute over it with `query_result`: a model counting or adding a few
  dozen rows by hand gets it wrong (the measured cases are in `results.TABLE_ROWS`). No
  framework has this; Claude, Kimi and Deep Agents can compute with their shell, but none
  offers a query. Ours stays everywhere.
* **Skills.** Your source (a folder, Bifrost's repository, Langfuse) is given where each
  framework takes it ([skills.md](../skills.md#give-them-to-the-agent)) and fills its own
  place: Claude's plugin (`skills.claude(src)`), Kimi's skills folder (`kimi(skills=src)`), a
  `SandboxAgent`'s `Skills` capability (`skills.openai(src)`), Deep Agents' skills middleware
  (`create_deep_agent(**deep_agent(..., skills=src))`). `Harness(skills=)` and
  `h.wrap(skills=)` are removed. `ReAct(skills=)`, a plain OpenAI `Agent`
  (`skills.function_tools(src)`) and `create_agent` (`middleware(skills=src)`) have no skills
  mechanism of their own. Today they get
  `list_skills` and `load_skill` and the skills listed in the per-turn note beside every
  question, seen to pull ordinary questions toward skills (not yet measured). **Planned:** the skills listed once
  in the agent's instructions (never stored) and one tool that reads a skill; `ReAct` on Deep
  Agents' skills middleware. A graph you
  build calls `await src.instructions()` in its model node. Deep Agents' own listing ends
  "When in doubt, check if a skill exists for the task!": on `ReAct` (ours) its text can be
  replaced through Deep Agents' own `SkillsMiddleware(system_prompt=...)` if ordinary questions
  still go to skills; a graph you build keeps its default.
* **Tool search.** The harness turns on no framework's experimental one. Claude Code defers MCP
  tools behind its `ToolSearch` unless a server or a tool's `_meta` says `alwaysLoad`; the
  harness's server sets none in its config, and lists the harness's own tools and the app's
  with `_meta` `anthropic/alwaysLoad` (up front, as every adapter offers the harness's tools);
  the team's tools on it (those the agent's builder declared, the gateway's MCP tools), a
  team's servers and Claude Code's own tools keep Claude Code's own loading. With memory on, memory's `tool_search` is offered on top (memory work, parked).
  With memory off, `ReAct` and a graph with `middleware()` are offered `FitWindow`'s own
  `tool_search` only on a call whose window holds a tool back (none of the framework's own:
  Deep Agents and `create_agent` have no tool search); a call that fits is sent as the
  framework's. Checked by [test_react_many_tools.py](../../tests/integration/test_react_many_tools.py)
  and [test_fit_finder.py](../../tests/unit/test_fit_finder.py).
* **Scheduling.** Claude's `CronCreate` jobs live in memory and are "gone when Claude exits";
  Kimi's "fire only while this session is alive and idle". The harness ends the process after
  each run, so both are turned off (Claude: `disallowed_tools`; Kimi: `KIMI_DISABLE_CRON` and
  `[tools] disabled`) and the schedule tools are offered instead. LangGraph's `CronClient`
  drives a remote LangGraph server only.
* **Today's date.** Claude adds "Today's date is ..." to its transcript and restates it when it
  changes; Kimi adds it as a reminder in the server's time zone. OpenAI Agents, LangChain,
  LangGraph and Deep Agents add no date anywhere.
* **Summarizing.** LangChain's `SummarizationMiddleware` never fires unless a trigger is set,
  and deletes the messages it summarizes; Deep Agents' keeps them and stores its summary
  beside them. A `SandboxAgent`'s `Compaction` capability is on by default.
* **Sub-agents.** On a handoff, the OpenAI SDK resolves the next agent's instructions and tools
  afresh, so the harness's tools must be on each agent's copy. Today only the first agent gets
  them; every other gets the memory tools alone (`governed_agents`).

## Per-turn channels: stored or not

Where something added to one turn can go, and whether the framework keeps it for later turns.
Something stored is sent again with every later request, so a note added each turn piles up.

| Framework | Channel | Stored? |
|---|---|---|
| Claude | `UserPromptSubmit` hook `additionalContext` | yes, in the transcript (C, R) |
| Claude | system prompt (`append`, custom) | recorded at the session's first request and reused, after a resume too, unless `snapshot=False` (C) |
| Claude | its own date line | yes (C) |
| Kimi | text blocks of an ACP prompt | yes, as the user's words; kept when Kimi summarizes (C, R) |
| Kimi | `UserPromptSubmit` hook output | yes, as a hook result; dropped when Kimi summarizes (C) |
| Kimi | `AGENTS.md` in its home | in the system prompt, rendered when the session is made (C) |
| OpenAI | `RunConfig.call_model_input_filter` | not in a local session; with a server conversation the filtered input becomes server state (C, R) |
| OpenAI | callable `instructions` | never stored (C) |
| OpenAI | `session_input_callback` | what it adds is stored (C) |
| LangChain, Deep Agents | `wrap_model_call` `request.override(...)` | not stored (C) |
| LangChain, Deep Agents | what `before_model` and `after_model` return | stored (C) |
| LangGraph by hand | what a node passes to `model.invoke` | not stored; what a node returns is (C) |

## What the harness adds to each request

The allow-list the contract tests check. Anything else that differs from the framework alone
is a failure. **Fix** marks an addition that changes the framework's own behaviour today.

**Claude** (`adapters/claude.py`, `_options`):

* `env`: the gateway route when routed; `CLAUDE_CONFIG_DIR`, a folder of the run's tenant and
  user; `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1` (Claude's own memory folder is one worker's: on
  only by your word); `MAX_MCP_OUTPUT_TOKENS=60000` — **fix**: Claude's own limit and file.
  Each only where your `env` says nothing of it.
* `hooks`: `PreToolUse` and `PostToolUse` (governance, steering); `UserPromptSubmit` with what
  of the per-turn note the session does not hold (`bridges.note`): Claude Code stores each
  hook's context in its session, so each line goes once a session.
* `system_prompt`: the `outputs/` note after yours (with the per-turn note where you gave none).
* `can_use_tool`: the harness answers Claude's questions and approvals, yours asked first.
* `settings`: other Claude sessions' messages refused; transcripts kept a bounded number of
  days unless yours say. `sandbox`: Claude told to refuse to start rather than run unsandboxed
  where every command must be sandboxed.
* `verbatim_prompts=True`: the user's text reads no `@file` and runs no `/command`.
* `mcp_servers`: the harness's server beside yours; `disallowed_tools`: the scheduling tools
  and those the run does not offer.
* `session_store`: each step mirrored to the run's journal; `resume`: the run's own session.
  `max_buffer_size`: a result as large as a run keeps fits one message from the CLI.
  (`permission_prompt_tool_name` is the SDK's own, set wherever `can_use_tool` is.)
* The date line in the per-turn note — **fix**: Claude has its own.

Claude Code answers two of these itself, changing the tools it offers — **decide**: given
`can_use_tool` (the harness's, to answer Claude's own questions and approvals) it offers its
plan tools (`EnterPlanMode`, `ExitPlanMode`), which a team that gave none does not see alone.
The harness's own tools
are added to its tools, listed loaded (its MCP server, above; the team's tools on it deferred).

Checked by [test_native_claude.py](../../tests/contract/test_native_claude.py): the same
options alone and wrapped against Claude Code itself (the CLI the SDK bundles), for a team
with nothing of its own and one with its own of every option above; the options of every
turn and every request of a turn of tool calls and two more compared, with the listed
changes made to the alone run too. The team's own are kept, but `crossSessionInbound`, which
the harness sets whatever yours say. Step 1's tests pass: a line of the note is stored once,
across three turns and across a turn paused on a write, a message while it waits, the answer
that resumes it and two turns after; a turn of Claude's own calls is not said to have none.
The stand-in's tests add a list that moves on (each turn once, numbered as the session holds
it) and Claude Code's compaction (the note whole after it, its numbers kept).

**Kimi** (`adapters/acp.py`):

* `env`, whatever yours says: `KIMI_DISABLE_CRON=1`, `KIMI_CODE_EXPERIMENTAL_TOWER=0` (its
  tower workers ask about nothing, so nothing could be governed), `KIMI_CODE_NO_AUTO_UPDATE=1`,
  `KIMI_DISABLE_TELEMETRY=1`. Where yours says nothing: `KIMI_CODE_AGENT_SWARM_MAX_CONCURRENCY`,
  the harness's limit of child runs (Kimi's own default otherwise; not checked).
  `KIMI_CODE_HOME`: the run's own home over your team's, linking your team's credentials,
  skills, agents, plugins, `AGENTS.md` and `mcp.json`; `HOME` too with a sandbox.
* `config.toml`: yours as it is, then `[tools] disabled` with its scheduling tools,
  `[mcp] toolTimeoutMs` (a call waiting for a person is held) — each only where yours says
  nothing of it — and `ask` rules for the calls governance decides.
* A process a turn, the session resumed (Kimi's own `session/resume`): Kimi resumed so — alone
  too — names `ReadMediaFile` among its sub-agents' tools in its `Agent` tool.
* ACP: the harness's MCP server after yours (Kimi's `Agent` tool then names its tools among
  its sub-agents'); the client says it shows forms.
* Prompt blocks: the `outputs/` note (no sandbox of yours) with the session's first prompt, and
  again on a prompt with no note; what of the per-turn note the session does not hold, marked
  off (`bridges.note`: Kimi stores each block as the user's words, and keeps them through its
  compaction up to 20,000 tokens of them); then the user's words as they are, never first (a
  `/` there is a command of Kimi's).
* Skills: the run's skills in its skills folder.

Checked by [test_native_kimi.py](../../tests/contract/test_native_kimi.py): Kimi Code itself,
alone (an ACP client that allows what Kimi asks) and wrapped, for a team home with its own
`AGENTS.md`, skill and `config.toml`, without and with its own environment and MCP server;
what each turn's process, `initialize`, session and prompt are given, and every request of a
turn of Kimi's `Bash` and two more compared, the alone run with the listed changes (its
schedule tools off, resumed a turn at a time). Kimi's own reminders are compared as a set, and
its project's reminder apart: in 2.6.2, once the session's folder is bound, Kimi reads the
folder's `AGENTS.md` files in the background (not awaited) and adds the reminder when that
ends, at once if its agent loop is idle, else at the loop's next quiet point (after the first
tool result); 2.8.1 opens the session bound to its folder and adds none. So the test checks it
is said at most once, kept from then on, and the same alone and wrapped. Step
1's tests pass: a line of the note is stored once (the lines that mark a note off, once with
each prompt that gives one), and a turn of Kimi's own calls is not said to have none. Kimi's
own `/compact` is tested on the real binary: the user's messages kept whole (each line once
still) and elided (the note whole next turn).

**OpenAI Agents** (`adapters/openai_agents.py`):

* A copy of each agent reachable through handoffs and agent tools, its own tools, MCP servers
  and capabilities governed (a `handoff()` kept with its name and input filter); the harness's
  tools after the first agent's own: `shell` (the SDK's own `ShellTool`, where no agent the run
  reaches has a shell), the scheduling tools and `list_runs` (the SDK has none). The same
  harness tools after the own tools of every agent a handoff leads to (it answers in the first
  one's place), not the tools given the first agent; an agent tool's agent is given the memory
  tools only. An agent's own tool of the same name wins.
* `hooks`: the harness's `RunHooks` (governance, the journal), around yours.
* `run_config`: yours, with `RunConfig.call_model_input_filter` after yours (the date after the
  instructions, a steered message, and with your own session the per-turn note after them) and
  `tool_not_found_behavior` set to `return_error_to_model` where yours says nothing of it —
  **decide**: the SDK's own default ends the run on a made-up tool (your model, or the ones your
  `model_provider` gives, are then called through a copy of their own class that hands the SDK a
  call it would raise for all the same as a plain unknown tool's) —, `tool_error_formatter`
  around yours, which puts such a call on the run's record in the words the model reads, and
  `RunConfig.model_settings` asking a streamed reply for its usage (`include_usage`) where
  neither it nor an agent says: the SDK asks only OpenAI's own endpoint, and a reply without
  usage counts no tokens against the run's budget.
* `session`: yours as each conversation's own (its class and storage, a `session_id` of the
  conversation's).
* `error_handlers`: yours, with a `max_turns` handler where yours has none — **decide**: the
  SDK stops a run at `max_turns` after a reply that called tools, so the run would have no
  answer; the handler asks the model once more, offered no tool and told the limit is reached,
  and the run ends `PARTIAL` with that answer (a run whose budget is spent is not asked).
* Without a session of yours, the input: the per-turn note marked off before the user's words in
  their message, and its freshness note after them, a part of its own — **decide** (told before
  the question, a model answered follow-ups from earlier values five times as often). The user's
  words stay the part they are alone. The earlier turns as the harness keeps
  them: the user's words and the agents' answers, not the SDK's own items of a turn (its calls,
  their outputs, a handoff) — **decide**: alone the SDK keeps no conversation without a session,
  and `to_input_list()` or a session keeps all of them.
* Tracing: the SDK's default left on, with a warning naming the switch.

Checked by [test_native_openai.py](../../tests/contract/test_native_openai.py): the SDK's own
`Runner`, alone and wrapped, two agents (a handoff between them, a tool each) on scripted models
that keep every argument of each call, for a team with nothing of its own and one with its own
session, `run_config` (its input filter, its `tool_not_found_behavior`, its model provider),
run hooks, turn limit, an error handler, `handoff()` and model settings; what `Runner.run` is given each turn and
every model call of a turn of a tool call, one of words, one of a handoff and one more compared.
The team's session keeps what it keeps alone. Not covered: an agent's MCP servers, agent tools,
a sandbox agent.

**LangChain, Deep Agents, LangGraph** (`adapters/langgraph.py`, `middleware.py`):

* The input: the per-turn note, sent with each model call as a part of its own before the
  question (`middleware.noted`, `middleware.with_question`) and never stored: the graph's
  checkpointer keeps the conversation as it does alone. A note an older checkpoint kept (a
  system message of id `trellis-memory-context`) is left out, never sent. A rewound run sends
  none: it continues its checkpoint as LangGraph's time travel does. A graph built by hand
  (no `middleware()`, not a `create_agent` graph) still gets the note in its input; where it
  binds the harness's shell (`sandbox_exec`, from `await h.harness_tools()`), the note says
  which files the user is given (`sandbox.worked_in`: the `outputs/` line), and where it
  binds a schedule tool (`schedule_task` and the rest, from the same list), the schedules'
  rules and the day and hour in the user's zone (`schedules.dated`), as the other graphs are
  told after their instructions. It has the readers (`read_file`, `query_result`)
  only where its author binds `await h.harness_tools()`, which holds them: the harness adds
  no tool to a graph built by hand.
* The system prompt: yours, then the day, a part of its own after a blank line.
* A tool result of an earlier turn is marked as current when fetched, and a later question is
  followed by the note that such values may have changed — **decide**: the freshness the
  harness keeps for every framework.
* With `middleware()` (and in `ReAct`): the harness's tools after yours, per model call (the
  scheduling tools, `list_runs`, and `sandbox_exec` where commands may run); before the day,
  the line on large results (`middleware.KEPT_SAID`); the readers, steering, and the window
  fitted only when a request does not fit.
* A Deep Agents graph on its default backend, where commands may run: Deep Agents' own
  `execute` on the harness's working folder, and what Deep Agents itself says with it (its
  section on shell paths before the day, its `grep`'s line on regex).
* Without `middleware()`: the same harness tools after yours, per model call, where the graph
  has a tool node to run their calls (a graph with no tool of its own is offered none: it could
  run no call), their calls answered as `middleware()` answers them; the readers once a result
  is kept; not the line on large results. Your own middleware sees each request as it would
  alone (a tool selector chooses among your tools only).

Checked by [test_native_langgraph.py](../../tests/contract/test_native_langgraph.py): LangChain's
`create_agent`, the same with `middleware()`, and `create_deep_agent` on its default backend,
each alone (its own `ainvoke` and checkpointer) and wrapped, with commands on this machine
allowed and denied, on a scripted endpoint behind a real `ChatOpenAI` that keeps every request
body; every model call of a turn of a tool call and words and of one more compared, and what
the graph's checkpointer keeps; a graph without `middleware()` by
[test_graph_without_middleware.py](../../tests/integration/test_graph_without_middleware.py).

## Recorded for the per-turn note

* Claude with no system prompt of yours sends its own one-line prompt; a fixed note given as the
  system prompt arrives as one more block beside it, nothing of Claude's own changed (R).
* Claude, a resumed session: a changed `append` does not reach the next turn; the session's
  first prompt is sent again (`snapshot` on by default; with `snapshot=False` the new one is
  sent) (R). A note that changes per turn has no place in Claude's system prompt.
* Kimi: an `AGENTS.md` in its home is in the system prompt of a new session, and the same text
  stays in it on a resume in another process (after the file changed) and on a fork; it is
  never added to the user's messages (R). Kimi's own fixed channel.
* "No tool calls" on Claude and Kimi (fixed): the earlier-turns list is made from the run's
  journal (`chats.ran`, `Journal.trajectory`), which holds only the calls the harness runs;
  Claude's and Kimi's own tools run inside them and are never on it, so a turn that ran Kimi's
  `Bash` read "no tool calls" (R). A turn their continued session holds is now listed by its
  time alone (and the steps a person decided): the session has its calls.
* The note called memory's with memory off (fixed): it was marked off as "What memory holds"
  (`<memory_context>`) on every adapter that marks it, though memory held none of it. With
  memory off it is now `<context>` ("What is known for this message"); with memory on it is as
  it was, word for word. Claude's hook and a function's `agent.context` were never marked.
* The note told again each turn on Claude and Kimi (fixed): each keeps what a turn is given in
  its session (Claude Code a hook's context, Kimi a prompt's blocks), so a note said whole
  every turn was in every later request as many times as it was said. With memory off a
  session is now given what the last note it took did not hold (`bridges.note`): the note's
  paragraphs, and the conversation's list a line at a time — each line matched to what the
  session holds by its turn (`chats.listed`) and numbered as the session was given it, so a
  list that holds a long conversation's latest turns, numbered from its oldest, gives each
  turn once as it moves on. What the session took (`journal.SessionNote`) is recorded once it
  takes it (Claude's hook ran, the ACP prompt was sent) and follows the session: the run's
  journal, the session kept for the next turn (here, or for Claude in the run store), the
  agent's latest copy; of two copies, the one that counts more notes taken stands. A new,
  forked or re-run session and one the framework no longer holds are given the note whole; so
  is one that dropped what it held of its user's messages, numbered as it holds them: Claude
  Code's compaction (one read before the turn's hook took its note too), Kimi's by its log
  (below). An ACP agent with no log the harness reads is given it whole every turn. A Claude
  Code turn resumed after a pause is given the note whole, numbered as its session holds it,
  and the conversation's earlier turns replayed, as before (the session may be the one the
  pause saved, which holds none of what turns served since were given); an ACP agent's
  resumed session is told only of the answer, as before. A wait
  the session was told of that ended is said to have (`conversation.WAIT_ENDED`), once.
  With memory on the note is memory's, new each question, and goes as it always did. Known
  limits: a Kimi compaction that elides in the middle of a turn leaves the rest of that turn
  without the elided lines (the next turn is given them whole); a turn that ends after later
  ones (a paused one) takes the next number the session has, its time saying where it stands;
  a resumed attempt in a new session lists turns as a new session does; a Claude Code turn
  resumed in a session that holds the note gives its lines and the replayed turns again, once.
* What Kimi's compaction keeps of a note told once (checked, Kimi Code's own code and a probe
  on the real binary): its `context.apply_compaction` line in the main agent's `wire.jsonl`
  says. It keeps the user's messages word for word (the note's blocks among them) while they
  take up to 20,000 tokens (`keptUserMessageCount`); past that, the first 2,000 tokens' worth
  and the last 18,000, the middle replaced by a reminder that it was left out
  (`keptHeadUserMessageCount`: the probe's five turns of about 10,000 tokens kept three, the
  list lines of the first three gone). Its `droppedCount` is what its summary was not made of,
  not what it kept. A clear and an undo drop the messages too. `UsageLog.dropped` counts the
  lines that dropped them, read whole when a turn's first prompt is built: a count that is not
  the one the session took its last note at gives the note whole.

## Open checks

Each is recorded before the code that rests on it changes:

* Where Claude's and Kimi's saved result files live, and whether a conversation's later turn on
  another worker can read them.
* Kimi's date and ours: which one the model reads.
* Kimi's goal mode: turns Kimi starts itself report nothing over ACP.
