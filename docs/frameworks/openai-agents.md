# OpenAI Agents SDK

An `agents.Agent` is a target. The harness runs it with the SDK's own `Runner`, on a copy of
your agent that also carries the harness's tools (the gateway's MCP tools, memory's); your agent
object is never changed.

**Install:** `pip install 'trellis-harness[openai-agents]'`. An `Agent` subclass of your own
is wrapped like an `Agent`.

**Models.** A model name the run leaves to the SDK's default provider (a bare name, `openai/...`,
the SDK's default) goes through Bifrost when it is the route (`LLM_GATEWAY=bifrost`), on the
SDK's default API — the Responses API, which Bifrost serves at `/v1/responses` — else to its
provider with its own key ([configuration.md](../configuration.md#models)). Your own routing is
kept: a `RunConfig.model_provider` of your own, a `MultiProvider(provider_map=...)` entry, the
`litellm/` and `any-llm/` prefixes and a model object (an agent's or `RunConfig.model`, said
once as not routed) call the provider you chose. `set_default_openai_api("chat_completions")`
is yours to set, with the SDK's own limits.

The route is learned from the gateway itself, per model. A gateway (a version, a provider)
that does not serve `/v1/responses` for a model answers so on the model's first call (`404`,
`405` or `501`): that call is asked on `/v1/chat/completions` instead, as before the Responses
route, and so is every later call of the model on that gateway (kept for 256 models, said once
in the log). There is one fallback per call at most, and never after the model has answered on
Responses: a refusal there is then the run's error, so no call is made twice.

A chat completions request keeps function tools only. On a model that fell back, an agent that
uses a hosted tool, a shell, patch, computer or custom tool, a stored prompt (`Agent.prompt`),
`truncation`, `response_include`, `context_management`, a sandbox capability that needs them
(the default `Filesystem`'s `apply_patch`, `Compaction`) or a server-side thread is refused,
each feature named: at the fallback itself, before anything is asked on chat completions, and
from then on at `h.wrap` or before the run's first model call. Use a model the gateway serves
on the Responses API, a model object of your own, or leave the feature out. Function tools,
handoffs, agent tools and MCP servers work on both routes. What a gateway does with a Responses
request it accepts (Bifrost converts some providers' requests itself) is the gateway's.

**Tracing.** The SDK's own tracing is on by default and exports every run's spans to OpenAI,
tool inputs and outputs included, outside the harness's redaction. The harness leaves the
SDK's default as it is and warns once, at `h.wrap`, with the switch:
`agents.set_tracing_disabled(True)` or `OPENAI_AGENTS_DISABLE_TRACING=1` (per run:
`RunConfig(tracing_disabled=True)`; `RunConfig(trace_include_sensitive_data=False)` keeps the
spans without the data). The harness traces through OpenTelemetry either way.

This page is Way 1: the harness runs the agent. To keep calling `Runner.run` yourself and plug
in the blocks (memory, `needs_approval` from governance, the `RunState` as the run's
checkpoint in agent-runs, a judge), see the Way 2 recipe:
[blocks/openai-agents.md](../blocks/openai-agents.md).

## Using an existing OpenAI Agents project

```python
from agents import Agent, function_tool
from trellis import Harness

h = Harness()


@function_tool
def create_po(supplier: str, amount: float) -> str:
    """Create a purchase order."""  # the catalog says it is irreversible: a person approves
    ...


buyer = Agent(
    name="buyer", instructions="You create purchase orders.", model=model, tools=[create_po]
)
agent = h.wrap(buyer, id="buyer")  # was: Runner.run(buyer, ...)

result = await agent.run("Order 12000 EUR of steel from ACME.", user="ada")
if result.interrupt:  # create_po asks a person
    result = await agent.resume(result.interrupt.interrupt_id, "approve", reviewer="cfo")
```

Your own `function_tool`s are governed as the SDK calls them — the catalog's risk and rules
(an administrator's, in the memory service; without it, a write), approvals, the journal, the
records — and each run's copy also carries the MCP tools the virtual key allows and, memory on,
the memory tools, after your own tools, which keep the order you gave them. What your tool
returns is what the SDK gets, unchanged: an image or a file the model sees
(`ToolOutputImage`, `ToolOutputFileContent`), a typed result your `tool_use_behavior`, output
guardrails and hooks are handed as the object; the call's record keeps its readable form.

**Handoffs.** Every agent reachable through its `handoffs` (recursively, cycles included) runs
as a copy whose own tools are governed like the wrapped agent's — hooks, the catalog's rules,
the journal — and that answers in the wrapped agent's place, so after its own tools it has the
harness's: the memory tools, the scheduling tools, `list_runs`, `ask_user` and the shell, as the
wrapped agent has them (not the tools you gave the wrapped agent through the harness); your
agents are not changed. What each agent is told of the run's working folder (where commands
start, which files the user is given) is said only to an agent offered the tool that runs the
run's commands: one handed off to with none (a sandbox you gave the wrapped agent through the
harness, `sandbox().tools()`) is told nothing of it. An agent your agent calls as a tool has the memory tools. A `Handoff` object
(`handoff(agent, ...)`, with its name, `input_filter`, `on_handoff` and input type kept) hands
off to the governed copy of its agent the same way; its agent is read from the SDK's
`Handoff` where the agent is wrapped, and an SDK release whose `Handoff` no longer says it is
refused at `h.wrap`. A `Handoff` built by hand names no agent before it runs: its agent is
governed from the moment it hands off, but its tools are not of the run's tool set before then
(said once).

Each handoff is itself a call at the decision point, whatever its shape (an `Agent`, a
`handoff(...)`, one built by hand; a `SandboxAgent`'s too): under its tool name
(`transfer_to_billing`) and with the arguments the model wrote (none when what it wrote is not a
JSON object: an untyped handoff ignores it and hands off, a typed one's own input check reads it
and fails the run as it fails the SDK's alone), it meets the run's
`before_tool` and `after_tool` hooks, the catalog's rules (a person asked when they ask), the
run's budget, and is a step of the run's trajectory naming its shape (`spec_digest`); a run
resumed past it makes it again as decided. The SDK has no way for a handoff to tell its model
it was not made — whatever the handoff raises ends the SDK's run, and returning the agent that
handed off would be a handoff to itself, its `input_filter`, nested history and `on_handoff`
hooks run as for one — so a handoff that is not to be made (a hook's `Deny`, an approver's
reject, the budget spent, arguments its schema refuses) ends the run `ERROR` with
`POLICY_DENIED`, its message saying why. A handoff a person is asked about pauses the run as a
harness tool does; the resume runs the agents again from the input against the journal.

```python
refunds = Agent(name="refunds", instructions="You refund orders.", model=model, tools=[refund])
triage = Agent(name="triage", instructions="Route requests.", model=model, handoffs=[refunds])
agent = h.wrap(triage, id="support")
```

**Arguments that are not JSON.** The SDK hands a tool the arguments as the model wrote them. A
harness tool called with text that is not a JSON object does not run: the model reads "`<tool>`
was not run: its arguments are not valid JSON (...). Call it again with arguments that fit its
schema." as the tool's output and the run goes on, as in `ReAct`. The SDK's own
`function_tool`s go on too, the model reading their failure text (from openai-agents 0.23 the
fixed sentence, which does not say the arguments were not JSON). An SDK `needs_approval` tool
pauses before its arguments are read: the person sees them as written
(`{"arguments": "<the text>"}`).

**`Runner.run` itself is not intercepted**: call `agent.run`/`stream`/`resume`/`start` instead.
Outside a harness run, a harness tool refuses to run (`ToolError`: "runs inside a Harness run"),
which the SDK hands the model as the tool's error. `Runner.run`'s own arguments are
`framework_options=`: on `h.wrap` for every run, on `run`/`stream`/`start` for one (over the
agent's) — `max_turns`, `run_config`, `context`, `session`, `hooks` (the SDK's `RunHooks`)... The
harness gives `Runner.run` the agent and its input itself: `starting_agent` and `input` are
refused, and so is a name `Runner.run` does not take ([configuration.md](../configuration.md#the-frameworks-own-run-options)).
A call to a tool the model made up is an error the model reads (`Tool '<name>' not found.`) and
the run goes on, as on every other adapter: the harness sets the SDK's own
`RunConfig.tool_not_found_behavior="return_error_to_model"` when your `run_config` does not say.
The call is on the run's record as a refused one, in the words the model read: your
`RunConfig.tool_error_formatter`'s, where it words that kind of failure.
The SDK raises for two such calls whatever that field says: a custom tool's, and one named
`apply_patch` (a `SandboxAgent`'s own prompt tells its model to use it, though only the
`Filesystem` capability gives it). The harness hands the SDK each as the plain call of an unknown
tool, so it is answered too (the second is told as `_apply_patch`); it adds no tool.
Yours is respected: `{"tool_not_found_behavior": "raise_error"}` in a dict ends the run with the
SDK's `ModelBehaviorError`. A `RunConfig` object cannot tell `"raise_error"` (the field's
default) from unset, so say it in a dict.

```python
agent = h.wrap(
    triage, id="support", framework_options={"run_config": RunConfig(tracing_disabled=True)}
)
await agent.run(question, user="ada", framework_options={"max_turns": 25})
```

A `run_config` is a `RunConfig` or a dict of its fields, as `Runner.run` takes it. A queued
run's own (`start`, `schedule`) are JSON (`max_turns`, a `run_config` given as a dict); a
`RunConfig` object goes on `h.wrap`, which every process builds again from code. Your fields
are passed as they are. The harness sets four of its own, each after yours:
`tool_not_found_behavior` when you do not say (above), `tool_error_formatter` (yours words every
failure it is called for; a call to a tool the model made up is recorded besides),
`call_model_input_filter` (yours runs first; then the day, the memory context and steered messages are added) and, on Bifrost,
`model_provider` for the names you leave to the default provider (above). Its hooks are
`Runner.run`'s `hooks=`, which call yours.

By default the agent is given a shell: a command in a working folder of the run's own on this
machine (with no isolation, as Claude Code's shell runs), made at its first call
([sandbox.md](../sandbox.md#a-shell-by-default)) — not when it brings code of its own (a
`SandboxAgent`, a run config's sandbox, a code interpreter or shell tool), nor
`without=["code"]`. Where the run's model takes the SDK's hosted tools (an OpenAI model on the
Responses API) the shell is the SDK's own `ShellTool`; on every other model it is the harness's
`sandbox_exec`, since the SDK refuses its hosted tools for a chat completions model. A model
that refuses the shell tool refuses the run's first request: the harness then asks again with
`sandbox_exec` (an `openai_shell` warning) and remembers it for that model.

A `SandboxAgent` is wrapped the same way: the SDK runs it only with `RunConfig(sandbox=...)`
(else `UserError: SandboxAgent execution requires RunConfig(sandbox=...)`), so give its sandbox
client there. Its capabilities' tools (`exec_command`, `write_stdin`, `view_image`,
`apply_patch`, `load_skill`) are the SDK's, made inside its run, and governed like your own
function tools: the catalog's risk, approvals, the journal, the record and the stream. Its
shell (`exec_command`, `write_stdin`) is the run's sandbox shell, as Claude Code's and Kimi
Code's `Bash`, Deep Agents' `execute` and `sandbox_exec` are: a command runs unasked and is
announced, whatever it does ([governance.md](../governance.md)); `load_skill` and `view_image`
read; `apply_patch` writes files and asks, as their `Write` does. A risk the catalog declares
overrides each (`write`: the shell asks once a conversation; `irreversible`: at every
command), and so does an `approve_when`. Only the SDK's own `Shell` capability's tools are the
sandbox shell: a capability of your own whose tool has the same name says what it does itself.
The files its commands write directly in `outputs/` are given to the user when the run succeeds,
as every sandbox's are, and its `Shell` instructions say so
([sandbox.md](../sandbox.md#files-for-the-user-outputs)).

A sandbox is one conversation's. `SandboxRunConfig(client=...)` on `h.wrap` makes a sandbox per
run. A live `SandboxRunConfig(session=...)` or a `session_state` on `h.wrap` would be one
sandbox, its files and processes, for every user: it is refused there. Give the session you keep
for a conversation per run (`agent.run(..., framework_options={"run_config": ...})`)
([sandbox.md](../sandbox.md#native-sandboxes-theirs-or-ours)).

A sandbox `Memory` capability that generates memories runs the SDK's own extraction and
consolidation agents when the sandbox closes. Their model calls (`phase_one_model`,
`phase_two_model`, given as names) go through the run's model route and count toward its
budget. The consolidation agent writes the memory files in the sandbox with tools the SDK
makes outside any seam, so those writes are not governed or recorded, which is said once at
`h.wrap`; `Memory(generate=None)` reads memories only, and the memory service is the governed
long-term memory.

A sandbox on this machine — the SDK's `UnixLocalSandboxClient` (no OS isolation on Linux), as
below — and a `LocalShellTool` or a `ShellTool` in the SDK's local environment (on the agent,
an agent it hands off to or runs as a tool) run commands on the host, without the harness's
isolation (a local shell tool runs its executor — code of yours — governed as your tool);
`TRELLIS_HOST_EXECUTION=deny` refuses them at `h.wrap`, and a run given such a `run_config`
([governance.md](../governance.md#commands-on-the-host)). A
`DockerSandboxClient`, a hosted client (`agents.extensions.sandbox`) and a hosted `ShellTool`
are never refused.

```python
box = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
agent = h.wrap(
    SandboxAgent(name="analyst", instructions="..."),
    id="analyst",
    framework_options={"run_config": box},
)
```

## What is automatic

| | |
|---|---|
| Memory push | the turn's context (memory's, and the harness's notes: where the turn stands in the conversation, what still waits on a person) is sent in the user's turn, marked off before the question (`history.marked`: `<memory_context>` with memory on, `<context>` with it off; the note that earlier values may be out of date after it) — with a `session` of yours, after the agent's instructions and the day on each model call instead (the SDK's own per-call instructions), never in the input your session keeps; without a `session`, memory keeps the conversation: the run's session is the memory service's thread (`bridges.session.MemorySession`), which gives the SDK the earlier turns as its own input items — messages, `function_call`, `function_call_output`, a call never parted from its result — and each run's items are written back before it returns |
| Memory pull | the memory tools are added to the copy per run |
| The day | said after each agent's `instructions`, to the day, the same line all run ([tools.md](../tools.md#what-day-it-is)) |
| Session | a run given no `session` (nor a conversation OpenAI's servers keep) reads its earlier turns from the memory service's thread through the SDK's own `Session` (`MemorySession`), so memory's window is not sent beside it; every turn is recorded there by the harness, and removing items through the session is refused (`ThreadReadOnly`). With the memory service unreachable the run goes on: the session gives the run store's earlier turns, with an `earlier_turns` warning. An earlier live result past its tool's age is replayed marked as read in an earlier turn and possibly changed since (`snapshots.STALE`), and one line after the question names those tools once (`snapshots.note`, from the same read of the thread: `bridges.session.thread`, one read a run's attempt; after the question, not in the context before it, as every adapter whose thread the harness assembles is told it). A `session` of yours given per run is kept as it is; one given on `h.wrap` is every run's, so each conversation (tenant, user, thread) is kept under its own `session_id` in it ([below](#limits)) |
| Pauses | the SDK's saved `RunState` (a `needs_approval` tool) is kept with the run in agent-runs, so any worker resumes it |
| Agent tools | an `Agent.as_tool` call is governed by the catalog by its tool name and is a child run (its record names the run, its turns go to memory); what its run spends counts toward the run's budget. The tool runs a governed copy of its agent: that agent's own tools and MCP servers are governed as the run's (an agent tool of a shape this SDK release does not build runs its agent as it is, said once) |
| Repeated calls | a harness tool's call a model reply repeats (the same tool, the same arguments) runs once: each repeat reads that its result is the first one's ([reliability.md](../reliability.md#calls-made-at-once)). Your own `FunctionTool`s and MCP servers' tools run every call the reply makes, as the SDK runs them |
| MCP servers | the agent's own `mcp_servers` (and its handed-off agents'): their tools are of the run's tool set as each server lists them (its own `tool_filter` applied), and each call goes through governance (the tool's annotations for its risk — none at all: it says nothing, so it asks with every choice — the catalog's word over them), the journal and the record, on a copy of the server; a call that pauses the run stops the SDK's run. A server that retries itself (`max_retry_attempts`) owns its tries: the harness's read retries apply only where it does not |
| Hosted tools | file search, web search, the code interpreter, image generation, a hosted MCP server's tools: recorded as the run's tool calls with what they were asked, what they found and the step's duration; of the tool set and the catalog; run by the provider inside the model's step, so not approvable. What the code interpreter or image generation makes stays with the provider: recorded as the call's output, never kept as a file for the user (`outputs/` files of a shell or sandbox are) |
| Tools the SDK runs here | a `ShellTool` with a local executor, a `LocalShellTool`, an `ApplyPatchTool`'s editor, a `ComputerTool`'s computer, a `CustomTool`: each call goes through governance where the SDK hands it to the tool's code — the catalog's risk (one that declares nothing asks), a person shown the call as the model made it (`{"action": {"commands": [...]}}`), reject and edit, the journal, the record and the run's count; a call the tool's own `needs_approval` held is asked about once |
| Records | the transcript (the question and every assistant message), every harness tool call, the `system` outcome; approvals as `TOOL_CALL` feedback |
| Tool hints | every tool is offered every turn; `FunctionTool.is_enabled` only holds back a tool withheld at its stall (`Runtime.withheld`), your own function tools as the harness's (their own `is_enabled` asked first); handoffs and agent tools are offered as ever; the hints name the tools that fit beside the context |
| Large results | a harness tool's result over 80,000 characters is kept in the run, the model reads a head-and-tail preview naming `/large_tool_results/<id>` and pages it with `read_file`, enabled once there is something to read ([tools.md](../tools.md#large-results)). On an agent offered `read_file` (it comes with the harness's tools), the same goes for a result of its own MCP servers — what the SDK hands the model of it (its structured content with `use_structured_content`, else its text) over 80,000 characters is kept, as its structured content when it has some, and the model reads the preview — and for a `SandboxAgent` capability's output (`exec_command`...): kept the same way, and every result the run keeps is written into the SDK's sandbox at `.results/<name>` before a capability's call runs there (its shell is told so once one is kept), so code reads it whole. A result under the limit is handed on exactly as the SDK has it; an agent offered no `read_file` reads every result whole. Your own function tools' results are not rewritten, whatever their size; the SDK's `ToolOutputTrimmer` (your `call_model_input_filter`) trims older turns' outputs as it does without the harness. The SDK's `Skills` capability is yours to add: the harness gives one only where it is given skills ([skills.md](../skills.md#what-each-framework-does-with-them)) |
| Grounding, judges, tracing | as for every target ([evaluation.md](../evaluation.md), [observability.md](../observability.md)) |
| Hooks | the tool and run hooks as for every target; a model call is the SDK's own: the agent's `AgentHooks` (`Agent(hooks=...)`: `on_llm_start`, `on_llm_end`) and the run's `RunHooks` (`framework_options={"hooks": ...}`), which run under `h.wrap` as they do without it ([hooks.md](../hooks.md)) |

The answer is the run's `final_output` (a pydantic `output_type` is kept as JSON in the run
record).

## Where sandbox, skills and hooks go

| | Where |
|---|---|
| Sandbox | its own: a `SandboxAgent`, its sandbox given as `framework_options={"run_config": RunConfig(sandbox=...)}` ([above](#using-an-existing-openai-agents-project)) |
| Skills | a `SandboxAgent` takes the SDK's `Skills` capability, `capabilities=[*Capabilities.default(), skills.openai(src)]`, each run reading its pinned skills (a skill copied into the sandbox by its `load_skill`; give it `Shell()` to read the files); a plain `Agent` takes `tools=[*yours, *skills.function_tools(src)]`: `list_skills` and `load_skill` and the listing after its instructions and before the day on every model call, as the SDK's `Skills` capability lists them — not in the user's turn with the question ([skills.md](../skills.md#what-each-framework-does-with-them)) |
| Hooks | `h.wrap(hooks=[...])`: the run and tool hooks ([hooks.md](../hooks.md)); a model call is the SDK's: the agent's `AgentHooks` (`Agent(hooks=...)`), or the run's `RunHooks` (`framework_options={"hooks": ...}`: every event the SDK reports, beside the harness's own) |
| Limits | `budget=Budget(...)` (`h.wrap` or `run`) is the one cross-engine cap: tokens, dollars and harness tool calls over the whole run, sub-agents included ([api.md](../api.md#budget)) (its tokens; its dollars where the run's model settings keep the provider's usage, `ModelSettings(preserve_raw_usage=True)`, and the gateway put a cost in it); its native turn limit is `framework_options={"max_turns": n}`; a run that reaches it ends `PARTIAL`: the SDK stops it after a reply that called tools, so the harness's `error_handlers["max_turns"]` asks the model once more, offered no tool and told the limit is reached (as `ReAct`'s step limit tells it), and its reply is the answer (a reply that still calls a tool is not run, and a run whose budget is spent is not asked: the answer is the last message the model wrote, none: `None`), a `step_limit` warning (as Claude's and Kimi's limits say theirs) and its error `BUDGET_EXCEEDED` naming `max_turns`, so an app can offer "continue"; your own `error_handlers={"max_turns": ...}` answers it instead, as in the SDK; a model looping on one call is told to answer (`bridge.STALLED`) and offered no tool on the turn after, so its reply ends the run before that limit |

## Native or ours: skills, prompts, sandbox

* **Sandbox and skills:** the SDK's `SandboxAgent` (`agents.sandbox`: `Shell`, `Filesystem`,
  `Compaction`, and the `Skills` and `Memory` capabilities; Docker, Unix-local and hosted
  clients) is the native choice for an agent that works on files and folders of skills. It runs
  only with `RunConfig(sandbox=SandboxRunConfig(client=...))`: give it to `h.wrap` as
  `framework_options={"run_config": RunConfig(sandbox=...)}`
  (`tests/integration/test_skills.py::test_an_openai_sandbox_agent_loads_a_skill_into_its_sandbox`),
  or run it with `Runner.run` yourself and plug the blocks in
  ([blocks/openai-agents.md](../blocks/openai-agents.md),
  [sandbox.md](../sandbox.md#native-sandboxes-theirs-or-ours),
  [skills.md](../skills.md#what-each-framework-does-with-them)).
* **Prompts:** `Agent(prompt=Prompt(id=..., version=...))` is a prompt stored at OpenAI, for
  OpenAI's models through the Responses API; the harness passes it through untouched, and
  refuses it on a model the gateway serves on chat completions only ([above](#openai-agents-sdk), Models). For a
  stored prompt of the gateway: `instructions=(await h.prompt("triage")).text`
  ([prompts.md](../prompts.md#native-or-ours)).

## Approvals and pauses

| Pause | How it continues |
|---|---|
| governance asks about a call (a `write`, an `irreversible` tool, one that declares nothing, a catalog `approve_when`) — a harness tool's or the agent's own `FunctionTool`'s | held at the SDK's own gate: each such tool gets a `needs_approval` policy that asks governance (only the tools the catalog may ask about at the run's start, `Governance.may_ask`; your own `needs_approval` is kept; the run's tool hooks decide first, at the gate; a call the harness refuses whatever is decided — arguments that do not fit the tool's schema, the run's budget spent — asks nobody: it is made and refused, as on every adapter), so the SDK pauses before the call with governance's question and keeps its `RunState`; `approve` continues that state (the call runs, the model is not asked again; `remember="run"` covers the tool's later calls, the other calls of the same reply included, which the SDK then runs together), `reject` approves the call on that state and the bridge refuses it from the journaled answer — nothing runs, the model reads the harness's rejection (not the SDK's `rejection_message`), and the refused call is a step of the run's trajectory as on every adapter; `answer` is the SDK's rejection the model reads — a rejection is the call's it answered, so the same call made again later in the run asks again —, `edit` approves the call on that state and it runs once with the edited arguments (the model is not asked to make it again) |
| `trellis.current().ask` in a tool, a hook's `Ask` (or its `Rewrite` of a call governance asks about), or a call governance starts asking about after the run began | the run re-runs from its input as the next attempt; the journal returns the calls already made and the answer given (the model is asked again) |
| the SDK's own `function_tool(needs_approval=...)` (an MCP server's `require_approval`, a hosted MCP tool's approval request and a `ShellTool`'s `needs_approval` too; inside an agent called as a tool, the agent tool's child run waits with the run and is continued) | the SDK's `RunState` is kept as the run's checkpoint and continued: `approve` runs the call, and with `remember="run"` the tool's later calls run unasked — in this run (the SDK's `always_approve`) and in the conversation's later runs; `reject` with `remember="run"` is the SDK's `always_reject` for the rest of the run; `reject` (with `answer="why"`) and `answer` are the SDK's rejection with that message, which the model reads; `edit` rejects with a message telling the model to call again with the edited arguments — that call, with exactly those arguments, then runs approved in the same attempt ([interrupts.md](../interrupts.md#framework-approvals-langchains-middleware-and-openai-agents-needs_approval)) |

The SDK's `RunState` is JSON in the run's checkpoint, so a `needs_approval` pause can be answered
from any process or worker. Several approvals in one turn are asked one at a time: the SDK keeps
the other calls of the reply waiting when the run resumes, without asking their gate again, so
governance decides each one then, after the answer to the one before (with its question and
choices; a call the person allowed for the conversation runs). Gate a tool
in one place: a `needs_approval` tool is your own (not a harness tool), so the harness does not
also ask for it.

## Streaming

`agent.stream(...)` runs `Runner.run_streamed`: text deltas (`response.output_text.delta`) as
`TEXT_MESSAGE_*` events, the governed tool calls as `TOOL_CALL_*`, then `RUN_FINISHED`.

The SDK's `RunResult` object stays inside the run: the harness's `Result` carries the answer,
the status, the interrupt and the error. What else it holds reaches your code through the
SDK's own hooks, which run under `h.wrap` as without it: `RunHooks.on_llm_end` is handed each
raw response (its `response_id`, its usage), `on_agent_end` the last agent and its output,
`on_handoff` each handoff, and a guardrail's result is your guardrail function's own. The
SDK's other stream items (`RunItemStreamEvent`) are not on the harness stream. To hold the
`RunResult` itself (`to_input_list()`, `last_response_id`), call `Runner.run` yourself and
plug the blocks in ([blocks/openai-agents.md](../blocks/openai-agents.md)).

## Sub-agents and child runs

* **Agent tools** (`Agent.as_tool`): each call is a child run of the run — its record names the
  run (`h.runs.iterate(parent_run_id=...)`), the agent is given the memory context for its task
  before the task, its tools are governed and recorded under its own run, its turns go to memory,
  what it spends counts toward the run's budget; a pause inside it pauses the run, and the
  resume continues the same child ([subagents.md](../subagents.md#automatic)). An agent tool
  with a `run_config` of its own runs its child with it, and still gets what the harness gives
  every model call: the model route, the day, a made-up tool's error and the stall watch. The
  messages steered into the conversation are the calling run's only.
* **Handoffs** are not child runs: the agent handed off to goes on with the same run and the
  same conversation, its own tools and MCP servers governed as the run's and given the memory
  tools ([above](#using-an-existing-openai-agents-project)).
* **A wrapped agent** called from a tool's code (`await other.run(...)`) is a child run too, and
  the wrapped OpenAI agent is a `ReAct`'s sub-agent like any agent (`subagents=[agent]`).

Runnable: [examples/06_scenarios/child_runs_every_framework.py](../../examples/06_scenarios/child_runs_every_framework.py).

## Durable runs, workers, schedules, AG-UI, A2A, evaluation

The same as every target: `start` + `h.worker`/`python -m trellis.harness.worker` (progress saved after
each side-effecting harness call), `schedule`, `serve_chat`, `serve_a2a`, `a2a(url)` as a tool,
`h.evaluate` and online judges (`llm_judge` asks the gateway's judge alias (or its own `model=`)). See
[runs.md](../runs.md), [surfaces.md](../surfaces.md), [evaluation.md](../evaluation.md), and
[examples/06_scenarios/runs_every_framework.py](../../examples/06_scenarios/runs_every_framework.py)
(an agent of every framework queued, one worker for all).

## Conversations

With memory off and no `session` of yours, a run of a conversation is given its earlier turns
from the run store as input items before the question ([runs.md](../runs.md#earlier-turns-with-memory-off)):
as many as the model's window leaves room for. The window is looked up by the model's name (the
agent's, `RunConfig.model`'s, a model object's `model`, else the SDK's default) as `ReAct` looks
its own up; a `context_window` attribute on the agent or its model object wins. The SDK does not
fit a request to the window: one over it ends the run `CONTEXT_TOO_LARGE`. `mode="steer"` adds the
message as a user item to each later model call's input (`RunConfig.call_model_input_filter`,
after yours) ([runs.md](../runs.md#a-message-to-a-busy-conversation-mode)).

## Limits

* **Not supported through the public API.** The harness's tool sources (`openapi(...)`,
  `mcp(...)`, `a2a(...)`, `sandbox().tools()`) are not the SDK's tools: an `Agent(tools=[...])`
  given one is built, and its run ends in error (an untyped `AttributeError`: the source has
  no tool's `name`).
  Add them as the run starts with `trellis.current().tools.use(...)` in a hook's
  `on_run_start`: the agent (a `SandboxAgent` too) is offered them with the rest of the run's
  tools ([tools.md](../tools.md)).
* A resume after a harness approval re-runs the conversation: the model is asked again for the
  steps before the pause (their tool calls replay from the journal).
* No background agents: openai-agents 0.24 has no background run, no background agent tool or
  handoff, and no polling of a Responses `background` request (one given as `extra_args` comes
  back `queued` and the run takes it for the model's whole reply). `Runner.run` returns once
  every tool call, agent tool and handoff of the run has ended, so the child run an agent tool
  starts ends within its turn. What goes on after a turn is a `SandboxAgent` shell's process,
  in a sandbox session you keep for the conversation and give per run
  (`SandboxRunConfig(session=)`).
* Realtime and voice agents (`RealtimeAgent`, `VoicePipeline`) run over a live session of the
  SDK's own, not `Runner.run`: `h.wrap` refuses them and says so. Keep running them yourself
  and plug the blocks in ([blocks/openai-agents.md](../blocks/openai-agents.md)), or wrap the
  `Agent` a voice workflow runs.
* The SDK's sessions (`session=`) are yours to pass (`framework_options={"session": ...}`), as are `conversation_id`, `previous_response_id` and `auto_previous_response_id` (OpenAI's servers keep the thread): with a durable one, the SDK keeps the thread, so the memory context is pushed without the recent conversation (memory's window), as for a checkpointed LangGraph graph. Your session holds the conversation alone, as without the harness: each turn's context is said in its model calls' instructions, never written into the turn your session keeps, so no later turn replays it (a prompt cache then keeps the tools, the instructions and the day from one turn to the next, not the earlier turns after them), and a session that compacts what matches the model's last exchange (the SDK's `OpenAIResponsesCompactionSession`) compacts as it does on its own. A `SQLiteSession(":memory:")` is kept in RAM only and lost on a restart: memory's window stays on, and a warning says so once (`trellis.harness.history`). Long-term memory stays the memory service's.
* A session given on `h.wrap` is never shared between conversations: each run uses a copy of it — the same class, the same storage — whose `session_id` is yours followed by the conversation's key (tenant, user, thread), so two users or two threads never read each other's turns. A session whose id cannot be changed on a copy (its id is a property, or its storage key was made from the id when it was built, as a Redis or Dapr session's) is refused at `h.wrap`: give such a session per run, one per conversation.
* A server-side thread is a thread only where the run's model keeps it. The SDK's chat completions model ignores `conversation_id` and `previous_response_id`: memory then keeps the history, as with no thread. On Bifrost, a model the gateway serves on chat completions only is refused a server-side thread before its first model call.
* Token budgets (`Budget(max_tokens=...)`) are enforced on every run: the harness always passes its `RunHooks`, which count each reply's usage, whether or not the agent or the run has hooks of its own.
* A tool's failure policy is the SDK's: a `function_tool` that raises is told to the model as the SDK formats it (its default text — from openai-agents 0.23 a fixed sentence naming nothing of the error —, the run's own `RunConfig.tool_error_formatter` for its `tool_exception` kind, or the tool's `failure_error_function`) and recorded as a failed call, the error itself on the stream and in the tool records; with `failure_error_function=None` (a function tool's or an MCP server's) the run ends with the error, as without the harness. An agent called as a tool follows its own policy the same way: its failure ends its child run as failed, the calling model reads the SDK's default text, and with `failure_error_function=None` the run ends. A tool's own `timeout=` is the SDK's (its text to the model, or `ToolTimeoutError` with `timeout_behavior="raise_exception"`), and the call is recorded as that tool's call that timed out — counted from when the SDK made the call, as the SDK counts it, however late its task began. The run's `after_tool` hooks have the last word on what the model reads: a failure a hook rewords is told in its words (the SDK's policy still decides whether the run goes on), and a failure a hook makes a result is that result — for a function tool, an MCP server's tool and a tool the SDK runs here alike.
* A computer call is governed one action at a time (the click, then the screenshot the SDK takes after it), its actions one decision of the model: a batch pressing the same key three times presses it three times, and the same computer call made step after step is stopped as a stall. An action that may not run is skipped — the model sees the screen as it is (the SDK tells it of a computer call by its screenshot only) — and is told why in its next model call. Give the computer its risk in the catalog, or approve it for the conversation, so each screenshot is not asked about. An edited action (`edit`, or a hook's rewrite) may only be an action of the SDK's computer interface (`click`, `type`, `scroll`...) with that action's arguments: anything else — another method of your computer object, an argument the action does not take — is refused, nothing of the computer is called, and the model is told.
* An object given to one in-process run (`run`/`stream`: a `RunConfig`, `RunHooks`, a
  `context`) is not kept with its record, only in the process the run started in: a resume
  there (after a pause governance inserted for a tool that declares nothing, an SDK
  `needs_approval`, any other) runs with the run's hooks and context; a resume in another
  process runs with the agent's — an object is neither stored nor pickled. Put what every
  attempt needs on `h.wrap`, or give it as a dict ([configuration.md](../configuration.md#the-frameworks-own-run-options)).

## Run it

* [`examples/02_way1_openai_agents/agent.py`](../../examples/02_way1_openai_agents/agent.py) — the agent's
  own tool governed, an irreversible call approved.
* [`examples/02_way1_openai_agents/handoff.py`](../../examples/02_way1_openai_agents/handoff.py) — a handoff to a
  specialist with its own tool, its call approved.
* Tests: `tests/integration/test_openai_agents.py` (`needs_approval`: approve, reject with a
  reason, answer, edit), and against the real services `tests/live/test_live_matrix.py`
  (`openai-agents`).
