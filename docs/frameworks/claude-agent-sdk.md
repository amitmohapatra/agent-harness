# Claude Agent SDK

The target is the `ClaudeAgentOptions` your team already configured. The harness runs the SDK's
`query(prompt, options)` on a copy of the options that also carries the harness's tools (the
gateway's MCP tools, memory's); your options object is never changed.

**Install:** `pip install 'trellis-harness[claude-agent-sdk]'`, and the Claude Code CLI the SDK
drives. Through Bifrost: `env={"ANTHROPIC_BASE_URL": "<gateway>/anthropic",
"ANTHROPIC_API_KEY": "<virtual key>"}` is set on the run's copy of the options by the harness
when Bifrost is the route (`LLM_GATEWAY=bifrost`, its `Capability.ANTHROPIC_ROUTE`; unless your `env` names a base URL), with Bifrost's headers — the
deny-all MCP scope, whose run it is — as `ANTHROPIC_CUSTOM_HEADERS` lines. Claude Code reads
them once, as it starts: a conversation's kept process (below) serves many runs, so it names
the tenant, the agent and the user's hash, and no run or trace; the run's own records say
what each turn spent.

This page is Way 1: the harness runs `query()`. To keep calling `query()` yourself and plug in
the blocks (memory, `can_use_tool` from governance, the session as the run's checkpoint in
agent-runs, a judge), see the Way 2 recipe:
[blocks/claude-agent-sdk.md](../blocks/claude-agent-sdk.md).

## Using an existing Claude Agent SDK project

```python
from claude_agent_sdk import ClaudeAgentOptions, create_sdk_mcp_server, tool
from mcp.types import ToolAnnotations
from trellis import Harness

h = Harness()


@tool(
    "close_ticket",
    "Close a support ticket.",
    {"ticket": str},
    annotations=ToolAnnotations(destructiveHint=True),
)  # irreversible: a person approves it
async def close_ticket(args: dict) -> dict: ...


options = ClaudeAgentOptions(
    system_prompt="You triage support tickets.",
    allowed_tools=["Read"],
    mcp_servers={"desk": create_sdk_mcp_server("desk", tools=[close_ticket])},
)
agent = h.wrap(options, id="triage")  # was: query(prompt, options)

result = await agent.run("Ticket T-9 is resolved; close it.", user="ada")
if result.interrupt:
    result = await agent.resume(result.interrupt.interrupt_id, "approve", reviewer="ada")
```

Your tools stay yours: your in-process servers (`create_sdk_mcp_server`), Claude Code's
built-ins, your MCP servers — each call governed as the CLI makes it (below), its risk the
server's annotations (`destructiveHint`: irreversible, `readOnlyHint`: read, none at all: it
says nothing, so it asks) unless the tool catalog says otherwise — one rule, as for every
adapter ([governance.md](../governance.md#one-rule-every-adapter-and-every-way-a-tool-arrives)). The harness's tools — the MCP tools the Bifrost virtual key allows and,
memory on, the memory tools — reach Claude as one more in-process MCP server named `trellis`
(tool names `mcp__trellis__<tool>`), added beside your own `mcp_servers` (a dict, a config file
path or its JSON text); the harness's permission callback lets them through: the bridge is
their check. Claude Code defers every MCP server's tools behind its own tool search
(`ToolSearch`: the model is told each tool's name and loads the ones it needs) unless the
server's config, or the tool's own `_meta`, says `anthropic/alwaysLoad`. The tools on the
harness's server in a run that are the harness's own (`list_runs`, the schedule tools,
`read_file`, `query_result`, memory's) and the app's (its front end's own controls, such as a
date picker) are listed with `_meta` `anthropic/alwaysLoad` (seen with the bundled CLI,
2.1.325): the model is told them whole, up front, as every other adapter offers them. Your
team's tools on it — those its toolbox lists: the ones your agent's builder declared and the
gateway's MCP tools for the virtual key — are not: Claude Code's search takes them as it takes
your own servers'. In an A/B on real runs (60 per variant), the right skill was opened with
`Skill` before the first data tool, and the answer passed, in 46 runs with the declared tools
left to the search against 30 with them loaded; ordinary skill cases held. A part the run is
`without` is not served, so not listed. The server's config says nothing of it, and your
own servers in `mcp_servers` and Claude Code's own tools are not touched: their loading is
Claude Code's. Memory's tool
hints disallow none: the query's `disallowed_tools` are the options' own, then only the
built-ins no run can serve (those whose work outlives the query, `OUTLIVES_THE_QUERY`:
`CronCreate`, `CronDelete`, `CronList`, `ScheduleWakeup`, ...; `AskUserQuestion`
where it is not the run's one ask: nobody reads the run and its agent does not declare `ask_user`; and
`WebFetch`, `WebSearch` while the tool catalog has no word on them, below). `Skill` is
never disallowed by the hints: it is how the run's skills
(a skill source's plugin, your own skill folders) reach Claude.

**`query(...)` itself is not intercepted**: call `agent.run`/`stream`/`resume`/`start` instead.

## Claude Code's built-in tools

`Read`, `Write`, `Edit`, `Bash`, `WebFetch` and the rest are the CLI's own: it runs them, and
asks before them as it always does. The harness adds your governance on top and stands in for
the user Claude Code would ask:

* **Your rules first.** The SDK's own `PreToolUse` hook, which the CLI runs before every tool
  call in every permission mode (the options it runs carry the harness's hook after any of
  yours), decides each built-in call as a harness tool call is: the run's `before_tool` hooks
  ([hooks.md](../hooks.md)), then governance by the tool's risk and the tool catalog's rules.
  A call they refuse, or ask a person about, stops there. Once it ran, the run's `after_tool`
  hooks see it: what they return is what is recorded (Claude has read the CLI's result), and
  one that raises records the call as failed, tells `on_error`, and the run goes on.
* **Your hooks answer first.** Claude Code asks every `PreToolUse` hook at once and runs the
  call with the arguments of the one that answers last (seen with the bundled CLI, 2.1.325).
  The harness's hook waits for yours about the same call, then decides the call as your hook
  left it (its `updatedInput`); a call your hook refuses is not put to a person. The same
  after the call: what your `PostToolUse` hook put in the place of the result
  (`updatedToolOutput`) is what the run records, as the model read it.
* **A call that cannot be decided does not run.** If the harness's hook fails (the tool
  catalog or the run store out of reach), the call is refused, saying why. The hook's matcher
  is also registered `on_failure="block"`, so Claude Code itself blocks a call whose hook
  failed instead of passing it on to its permission mode (under `bypassPermissions` it would
  run); the SDK starts no query on a Claude Code too old to do that. Your own hooks keep
  the `on_failure` you set.
* **Then Claude Code's own.** A call they let through goes to Claude Code's own permission
  check: its `permission_mode`, its rules (`allowed_tools`, `disallowed_tools`, its settings
  files: your allowlist, passed through as it is) and its own read-only checks. What it lets
  run, runs; nothing more is asked.
* **When Claude Code would ask** its user, it asks the harness (its `can_use_tool`): a call
  that only reads runs. Its shell (`Bash`, `PowerShell`, `REPL`, `Monitor`) runs too,
  announced and recorded — in Claude Code's sandbox when the team gave one, else on this
  machine as the service's user, without the harness's isolation — the deployment's, never the
  user's ([below](#who-decides-what)); `TRELLIS_HOST_EXECUTION=deny` switches it off. `WebFetch` and `WebSearch` are the tool catalog's
  (below; not offered while it has no word on them), and so is a command in its sandbox connecting to a host the sandbox does not allow
  (`SandboxNetworkAccess`). Any other asks a person, who picks as for a harness tool: allow once, for this
  conversation, always (with a memory service), deny — allow once or deny for an irreversible
  tool. What Claude Code would keep for its session ("don't ask again"), the run keeps: a tool
  allowed for the conversation or always is not asked about again there, in a query or a live
  session. Approved once (or edited), it runs once; rejected or denied, Claude reads why.
* **Plan mode** (`permission_mode="plan"`, on the options or a run's `framework_options`) is
  held by the harness's hook, not left to Claude Code: the hook's word on a harness tool is
  final for the CLI, so the CLI's own plan mode would let a write of the harness's run. Until
  a person approves the plan Claude presents (`ExitPlanMode`: the hook asks, always — the CLI
  presents it unasked when an SDK drives it, and the catalog's word on a tool that only reads
  approves no plan) a call runs only if it reads (governance rates it a read, as
  [plan mode for `ReAct`](react.md#plan-mode) does; a shell command that only reads) or writes Claude's
  plan in the plans folder of the run's Claude Code config folder. Any other — a harness
  tool that writes, `Write`, `Edit`, a command that changes something, a hand-over to
  another harness agent — is refused, Claude reading "plan mode is on: present your plan
  with ExitPlanMode…", and recorded as the run's rejected call. A plan the person rejects
  leaves the run in plan mode. Approved, the plan is in the run's journal: every later
  attempt (a resume, another worker) governs the run's calls as ever — resumed, the CLI
  presents its plan again, worded again, and the approval of any plan the run presented lets
  it through. The CLI asks about every harness tool in plan mode; those the hook allowed run
  unasked (a read), the others as the bridge governs them.
* **Claude's questions** (`AskUserQuestion`) are the run's questions, asked as `ask_user` asks
  them, all the questions of a call in one pause: one question a choice, several one form (its
  options with their descriptions, several picks with `multiSelect`, the option labelled
  "(Recommended)" recommended with its description as why, another answer in words); Claude
  reads the answers by question, and the resumed call asks nothing again. The payload's
  `source` names the run's agent and `AskUserQuestion`. A run nobody is known to read (not a
  chat front end's, or fired by a schedule) whose agent does not declare `ask_user` is
  started with `AskUserQuestion` in the SDK's own `disallowed_tools`, and gets no note on when
  to ask: it never waits on nobody. A conversation's kept process an attended turn started is
  started anew for such a one. Where the options (a run's own over the agent's) leave Claude no
  `AskUserQuestion` (`tools` that do not name it, `disallowed_tools` that do), a run a person
  reads is offered `ask_user` instead; a `permissions.deny` rule of Claude Code's settings that
  names it is not read. An agent that declares `ask_user` (`tools=[ask_user()]`) may ask
  in any run, with `AskUserQuestion` too: `ask_user` is not offered beside it (said once in an
  info log), only where the options leave Claude none. Its question pauses durably, resumed by
  any `Harness` on the same run store, and a run its schedule fired waits until its deadline.
* **Claude Code's permission prompt** is what the person reads when Claude Code asks about a
  call: its own `title` and `description` (`"Approve Edit? Claude wants to edit build.txt.
  Bumps the build number. Allow once, …"`); a CLI that sends neither is said as "Claude Code
  asks before it runs this call."
* **Risk.** Every tool the bundled CLI has is declared by what it does. Reads run: `Read`,
  `Glob`, `Grep`, `LSP`, the listing and look-up tools, loading a deferred MCP tool
  (`ToolSearch`), waiting for MCP servers (`WaitForMcpServers`), the tools Claude keeps its
  own work with (its task list `TaskCreate`, `TaskGet`, `TaskList`, `TaskUpdate`, and
  `TodoWrite`; `EnterPlanMode`; `StructuredOutput`, which its answer in an `output_format` is
  handed to; a subagent's `SubagentHandback`), and a subagent's or a workflow's call. Writes
  are announced and run, Claude Code asking first where it would: `Write`, `Edit`,
  `MultiEdit`, `NotebookEdit`, `Bash`, `PowerShell`, `REPL`, `Monitor`, `EnterWorktree`,
  `ExitWorktree`, `TaskStop`, and what reaches outside the session (`Artifact`,
  `PushNotification`, `SendUserFile`, `SendFeedback`, `ShareOnboardingGuide`,
  `EndConversation`). Claude Code asks its user before `ExitPlanMode` (the plan's approval)
  and `Skill`: a person answers there too, as Claude Code would have asked, unless the tool
  catalog has a rule for the tool that lets it run. A run with skills turns them on
  (`skills="all"`, or the options' own `skills=[...]`), and the SDK then allows `Skill` in
  Claude Code's own rules: Claude Code does not ask, and the call is decided as any read, by
  the run's hooks and governance (it runs; a catalog risk such as `irreversible` has a person
  approve it). A person answers Claude Code's own question about `Skill` only where the
  options do not turn skills on. `WebFetch` and `WebSearch` reach the
  network outside the deployment: the tool catalog alone decides them. While it has no risk
  and no `approve_when` for one (with memory off there is no catalog), it refuses every call,
  so the tool is not offered: it is added to the query's `disallowed_tools`, after your own.
  Given a risk (`read`: it runs unasked) or an `approve_when` by an administrator, it is
  offered again and each call decided as the catalog says. A call made anyway (a process
  started before the catalog changed) is refused, Claude reading why. The harness
  publishes them with no risk of its own, so the catalog's is the administrator's. So is
  `SandboxNetworkAccess`, what Claude Code asks when a command in its sandbox connects to a host
  outside the sandbox's `network.allowedDomains` (`{"host": ...}`, once for each connection):
  refused until the catalog allows it, the command's connection failing.
  Your in-process server's tool is what its annotations say; any other tool (an MCP server's
  of yours the CLI reaches itself, a tool of a newer CLI's the harness has no word on) says
  nothing of what it does: a person approves its calls (and may allow it for the
  conversation or always), until its risk is in the tool catalog.
  The tool catalog's `risk` and `approve_when` override these, as for any tool
  ([governance.md](../governance.md)): a team that wants every shell command approved gives
  `Bash` the risk `irreversible` (or an `approve_when` such as `true`) there — the
  administrator's rule, whose question a `before_tool` hook may route to a role.
* **Not offered: schedules.** A scheduled prompt (`CronCreate`), a wake-up
  (`ScheduleWakeup`) or a claude.ai scheduled task (`RemoteTrigger`) fires with no run to
  check its calls: the first two only in a CLI that is running then. A query's own process ends
  with it; a conversation's process (below) outlives the turn, but only until it is idle,
  and the turn a schedule fires has no run: its tool calls are refused and its answer reaches
  nobody. So these, with `CronList` and `CronDelete`, are added to the query's
  `disallowed_tools`, after your own. Offered, Claude promised a weekly report that nothing
  would send. `RemoteTrigger`'s task runs in Anthropic's cloud, outside the run's governance,
  memory and thread. A disallowed tool is hidden from the model by Claude Code itself, the
  ones it defers behind `ToolSearch` included (seen with the bundled CLI, 2.1.325). The
  harness's own `schedule_task` is the schedule: stored in the run store, each firing a run.
* **A dynamic workflow is one child run.** A `Workflow` call (a script that runs agents in
  the background; the bundled CLI offers it with no flag) only hands work on, as `Agent`
  does: it runs, and each workflow is a child run of the turn, kept open as a background
  subagent's (below) until its own task ends — `SUCCESS` with what its notification says,
  `ERROR` when it failed or was cut off, `CANCELLED` when it was stopped or its turn was
  cancelled. Its agents have no task of their own and name only their kind in their calls
  (`agent_type` `workflow-subagent`, an `agent_id` of each agent's own), and an agent's
  first call can reach the harness before anything names that agent. So:
  * while **one workflow** works in the session, its agents' calls are its run's: decided by
    its run's hooks and governance and recorded under it;
  * while **several** work at once, an agent first seen then cannot be told apart. In a
    conversation's session its calls are those of a run the workflows share, `workflows`: a
    child run of the turn that made them concurrent, kept as a background subagent's run is
    (below). It decides and records them, in a turn and between turns; a call that needs a
    person waits in Claude Code, its question asked once, in the conversation's next turn
    (as a background subagent's is): approved it runs once, edited it runs once as edited,
    rejected it never runs. It ends `SUCCESS` once one workflow at most is left, saying how
    many calls it decided and of which tools, or as a background run ends when its turn is
    cancelled (`CANCELLED`) or its session is lost (`ERROR`); then the remaining workflow's
    agents' calls are its run's, an agent first seen together included. In a run with no
    conversation (its query's own process) such a call is the run's own. Either way the
    result's event says which agent made it (`made_by`: `agent_id`, `agent_type`; a harness
    tool's call names no agent). An agent seen while its workflow was the one at work stays
    that workflow's. Nothing is refused at launch: Claude Code starts as many workflows as
    it does.
  What the workflows' agents spend is in no reply the stream carries: the process's cost
  grows by it, and it is charged to the turn (below), not to a workflow's run. The tool
  catalog's risk for `Workflow` still decides its launch.
* **Messages to other agents are Claude Code's own.** `SendMessage`, `ListAgents` and the
  agent-teams tools older CLIs have behind `CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS`
  (`TeamCreate`, `TeamDelete`) are offered as the CLI has them; your `disallowed_tools`
  turns any of them off. Each call is governed and recorded as any built-in's:
  `ListAgents` reads and runs; `SendMessage` is a write, run announced, a person answering
  where Claude Code's own permission check asks (a catalog risk or `approve_when` asks
  always); `TeamCreate` and `TeamDelete` (removed names in the bundled CLI) say nothing of
  what they do, so a person approves each call. Two
  caveats: every Claude Code a worker starts is one OS user's, so `ListAgents` lists, and
  `SendMessage` can reach, that user's other Claude sessions, another tenant's runs among
  them on a shared worker (isolate tenants by worker); and a finished background subagent
  `SendMessage` resumes is a new task carrying the call that first started it, whose work
  is not known to reach the right child run. Messages
  other Claude sessions send in are refused (Claude Code's `crossSessionInbound`
  setting is sent as `refuse`, over your `settings`' own word: every Claude Code a worker
  starts is one OS user's, another tenant's among them); the rest of your `settings` reach
  the CLI as given.
* **A user's text is text.** The run's input reaches Claude Code as written (the SDK's
  `verbatim_prompts`): an `@/path` in a user's message reads no file of the worker and a
  `/command` runs nothing — neither would go through governance or be recorded. An app that
  means a slash command (or a file mention) sends it on purpose, with the run's
  `framework_options={"verbatim_prompts": False}`.
* **Each user's own Claude folder, no auto memory.** Claude Code keeps settings, sessions and
  its auto memory in its config folder (`~/.claude` by default), which every run on a worker
  would share. Each tenant's user gets a folder of their own instead (`CLAUDE_CONFIG_DIR`,
  under `$XDG_DATA_HOME/trellis/claude`), and auto memory is off
  (`CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`): two users share no settings and no memory, and the
  worker's own `~/.claude` is not read or written. What you configure on the agent — its
  `settings`, `skills`, `plugins`, `agents` — still reaches the CLI; a `CLAUDE_CONFIG_DIR`
  (or the switch) in your `env` stands. The folder holds no login: the CLI authenticates with
  the gateway's key (or your own `ANTHROPIC_API_KEY`), not a `claude login` of the worker.
  The transcripts Claude Code writes there are copies — the run store keeps each session —
  so they are kept a week after their last write (Claude Code's `cleanupPeriodDays`, sent as
  7: the CLI deletes older ones as it starts; its own default is 30), unless your
  `settings` name a period of their own.
* **One call, one question.** A call whose approval a person answered before it ran
  (governance's question, whatever made it ask: a catalog rule, a hook's `Ask`) is not asked
  about again when Claude Code asks too: it runs. Another question answered while the call
  was decided (a hook's own `trellis.current().ask(...)`, `ask_user`, a form) approves
  nothing: Claude Code's own question about the call is still asked.
* **Your own `can_use_tool`** answers what Claude Code asks, as without the harness: it is
  asked when Claude Code would ask its user, after your hooks and governance, with the
  arguments as they were decided (a call a hook rewrote is asked about as rewritten) and
  what Claude Code gives with them (the call's id, the subagent's, its suggestions). The
  one given on `h.wrap` (the deployment's) is answered as it says, its `updated_input`,
  `updated_permissions` and `interrupt` included; one a run gives in its own
  `framework_options` may refuse a call, never let one through: a call it allows is
  answered as with none (`adapters/claude.py` `_asked`).
* **Your own hooks**, for every event the SDK has (`PreToolUse`, `PostToolUse`,
  `PostToolUseFailure`, `UserPromptSubmit`, `Stop`, `SubagentStart`, `SubagentStop`,
  `PreCompact`, `Notification`, `PermissionRequest`), are registered and called as without
  the harness, before the harness's own, inside the run (`trellis.current()`). A `permission_prompt_tool_name` of your own is refused: give your check as
  `can_use_tool`.
* **Recorded, and journaled when it ends well.** A built-in call that ran is on the run's
  stream and in its records, with its result or its error. One that ended well is in the
  journal too, so made again it is not run twice: whole while a subagent works in the
  foreground, else as the stream previews it (`tools/bridge.py` `observed`; the CLI keeps
  its whole result in its session, below). A failed one is not journaled.

## Who decides what

The run's user decides only the actions taken in their name; the rest is the deployment's
([governance.md](../governance.md#who-decides-what)):

| Claude Code's | Decided by | What happens |
|---|---|---|
| `Read`, `Grep`, `Glob` in the workspace | nobody | they run, recorded |
| `Write`, `Edit`, `MultiEdit` of a file in the folder Claude Code works in (`cwd`, else the service's own) | the deployment | runs unasked, announced (`tool_notice`) and recorded, as a command of its shell there does; the catalog can have it asked (`irreversible`, an `approve_when`) |
| `Write`, `Edit` of any other file (a path that leaves the folder, its `..` and links followed) | the user, under the one rule | asked: allow once, for this conversation, always (with memory), deny |
| its shell in its sandbox | the deployment | runs unasked, announced (`tool_notice`) and recorded |
| its shell on the host (no sandbox, or one that lets a command out) | the deployment | runs as the service's user, **without the harness's isolation**, unasked and announced; `TRELLIS_HOST_EXECUTION=deny` refuses it at `h.wrap`. To isolate it, give Claude Code its own sandbox (below) |
| `WebFetch`, `WebSearch` | the administrator, in the tool catalog | not offered (`disallowed_tools`) until the catalog gives the tool a risk or an `approve_when`; a call made anyway is refused |
| a command in its sandbox connecting to a host outside the sandbox's `network.allowedDomains` (Claude Code asks with `SandboxNetworkAccess`, for each connection) | the administrator, in the tool catalog | refused (the command's connection fails; Claude reads why) until the catalog gives `SandboxNetworkAccess` a risk or an `approve_when` (its argument is `host`); a `before_tool` hook may refuse it still. Each answer is a `decision` event naming the host. Hosts in `allowedDomains` connect unasked: list there the hosts a team opens. A person's "allow for this conversation" covers the tool's later connections to any host, as an approval covers a tool's later calls |
| MCP servers, `allowed_tools`, a `permission_mode` that lets calls through (`acceptEdits`, `bypassPermissions`, `dontAsk`, `auto`), the CLI's own flags (`extra_args`), its `settings` | the deployment | on the options you wrap or `h.wrap(framework_options=)`; a run's own `framework_options` that change them are refused (`default` and `plan` it may choose) |

## Where sandbox, skills and hooks go

| | Where |
|---|---|
| Sandbox | its own: `ClaudeAgentOptions(sandbox=SandboxSettings(enabled=True, allowUnsandboxedCommands=False))`, honoured as given ([sandbox.md](../sandbox.md#native-sandboxes-theirs-or-ours)): on Linux it needs bubblewrap and socat — without them the CLI refuses to start and the run ends in error naming what is missing: options that keep every command in the sandbox are sent with Claude Code's `failIfUnavailable` unless they say it themselves (the CLI's default runs every command unsandboxed, warning only on its stderr; `failIfUnavailable: False` is honoured, and `TRELLIS_HOST_EXECUTION=deny` refuses it). Without one — or with a command let out of it (`allowUnsandboxedCommands`, which Claude Code takes as true unless set false; `excludedCommands`) — Claude Code's shell (`Bash`, `PowerShell`, `REPL`, `Monitor`) runs on this machine as the service's user, not through the harness's isolation layer; `TRELLIS_HOST_EXECUTION=deny` refuses such options at `h.wrap`, and a run whose `framework_options` turn the sandbox off ([governance.md](../governance.md#commands-on-the-host)) |
| Skills | its own, given as `ClaudeAgentOptions(plugins=[skills.claude(src)])` and filled by the harness: a local plugin written with the run's skills before each query (removed after it), loaded with Claude Code's `Skill` tool, each listed with its description: Claude Code's listing budget (`SLASH_COMMAND_TOOL_CHAR_BUDGET`, 1% of the context window by default) is raised to claude.ai's 100,000 characters unless your options' `env`, the environment or your options' `settings` (`skillListingBudgetFraction`) size it. Options that name no skills get `skills="all"`, the settings Claude Code reads kept as without skills (`setting_sources` left unset becomes `["user", "project", "local"]`: the SDK would narrow it to user and project); options that name some (`skills=[...]`, `[]` for none of Claude Code's own) get the run's named too (`trellis:<name>`). Options without `Skill` (`tools` leaving it out, `disallowed_tools` naming it) that carry `skills.claude(src)` are refused at `h.wrap` ([skills.md](../skills.md#what-each-framework-does-with-them)) |
| Hooks | `h.wrap(hooks=[...])`: the run and tool hooks, a built-in tool's in the permission callback ([hooks.md](../hooks.md)); a model call is the CLI's |
| Limits | `budget=Budget(...)` (`h.wrap` or `run`) is the one cross-engine cap: tokens, dollars and harness tool calls over the whole run, sub-agents included ([api.md](../api.md#budget)) (each query's tokens and `total_cost_usd`); its native turn limit is `framework_options={"max_turns": n}`: at it Claude Code ends the query (`error_max_turns`) and the run ends `PARTIAL` with what Claude said so far and no query more; having said nothing, its session is asked once to answer without tools (a `step_limit` warning) |

## Native or ours: skills, prompts, sandbox

* **Skills:** for `SKILL.md` folders the CLI discovers, use Claude's own:
  `ClaudeAgentOptions(skills=["name", ...] | "all")` (the SDK then allows the `Skill` tool and,
  `setting_sources` unset, loads the user's and the project's settings)
  ([skills.md](../skills.md#what-each-framework-does-with-them)).
* **Sandbox:** prefer Claude's own `Bash` and file tools, confined with
  `ClaudeAgentOptions(sandbox=SandboxSettings(enabled=True, allowUnsandboxedCommands=False))`
  — unconfined, they run as the service's user (`TRELLIS_HOST_EXECUTION=deny` refuses them); the harness answers each
  call the CLI asks about (above); a `Bash` call in the sandbox runs unasked, announced,
  whatever `autoAllowBashIfSandboxed` says ([sandbox.md](../sandbox.md#native-sandboxes-theirs-or-ours)).
* **Prompts:** the options take text: `system_prompt=(await h.prompt("triage")).text` for a
  stored prompt of the gateway ([prompts.md](../prompts.md#native-or-ours)).

## What is automatic

| | |
|---|---|
| Memory push | the context goes with every prompt through Claude Code's own `UserPromptSubmit` hook (`additionalContext`), after the options' own hooks. With memory off the run's own note (the conversation's turns, what still waits, the date) goes the same way, each line once a session: Claude Code keeps every hook's context in its session, so a turn is given only what the session does not hold — the conversation's list a line at a time, numbered as the session was given each turn — (a new, forked or compacted session is given it whole, a turn resumed after a pause none — `bridges.note`). The options' `system_prompt` keeps what you wrote, with one line after it: that files written in `outputs/` of the working directory are given to the user (every run's are: [sandbox.md](../sandbox.md)); a file its `Write` or `Edit` leaves by a bare name in that directory — one the user named without a place — is kept for the user too, as a copy ([sandbox.md](../sandbox.md#files-for-the-user-outputs)). Options with no `system_prompt`, or one read from a file, are left as they are (none stays the SDK's default) and that line goes with the context |
| What Claude Code says beside its replies | its rate limit near or reached (`rate_limit`), a model call tried again (`model_retry`), the session's context compacted (`compaction`), another model answering (`model_fallback`), a step its session store did not take (`session_store`) and a reply that failed (`model_error`) are warnings on the run's stream |
| Reasoning, and tools the API ran | Claude's reasoning (a `thinking` block) is a `reasoning` event on the run's stream: its text only — the block's signature goes nowhere, and none of it to memory or a log; a subagent's names the subagent's child run (`native_helper`: its `run_id` and `name`). A tool the API ran itself (`server_tool_use`: web search, code execution, the advisor) is recorded as a call of the run — of the subagent's child run when a subagent's step made it — a read nobody is asked about, with its result where the SDK's stream carries one (the advisor's) and without at the turn's result |
| MCP elicitation | not reachable: when a team's own MCP server asks the user something (`elicitation/create`), the SDK (0.2.182) cannot hand it on — its control channel takes only `can_use_tool`, `hook_callback` and `mcp_message` (any other request is answered "Unsupported control request subtype"), and an in-process server's own requests to the client are refused ("not supported for SDK servers"). Claude Code declines the question; nobody is asked |
| Long-term memory, session | the session is kept in the run's journal as the SDK's `SessionStore`, flushed at every step, so a resume on any worker continues it; options with their own `session_store` or `enable_file_checkpointing` keep the session on their machine (said once) |
| Spending | each result's usage (the main agent's tokens), its subagents' replies' usage, and what its `total_cost_usd` grew by count toward the run's budget: a result's cost is its session's running total (the subagents' included, and what the session cost before the process that resumed it), so a turn and a resumed attempt are each charged once. Each reply's tokens are noted on the budget as it comes (`budget.noted`, settled by the result), so past a token cap the query's next call — a harness tool's or a built-in's — is refused (`BUDGET_EXCEEDED`); its cost is known only at the result, so a run of one query is not stopped by a `max_cost` |
| Subagents | each `agents=` subagent Claude runs is a child run (its record names the run, its turns go to memory); its tool calls go through the same `PreToolUse` governance |
| Memory pull | the memory tools are on the `trellis` server |
| Records | the transcript (the question and the assistant's text blocks), every harness tool call, the `system` outcome; approvals as `TOOL_CALL` feedback |
| Tool hints | the `trellis` server lists every tool of the run, and the hints name the tools that fit beside the context; they disallow no built-in (the CLI lists an MCP server's tools once per query) |
| Large results | a harness tool's result over 80,000 characters is kept in the run, the model reads a head-and-tail preview naming its file under `.results/` of the CLI's `cwd`, in its conversation's own folder (one `Bash` and `Read` open; its own name `/large_tool_results/<id>` if it cannot be written there) and opens it there with its own `Read`; the `trellis` server's `read_file` (listed from the start: the CLI lists a server's tools once) pages one with a line over 5,000 characters, and every one for an agent whose options leave `Read` out ([tools.md](../tools.md#large-results)); the CLI's own MCP output limit (`MAX_MCP_OUTPUT_TOKENS`, 25,000 tokens by default, about 50,000 characters of a CSV) is raised to 60,000 so the harness keeps such a result first: a result the CLI saves to its session's own file is one `read_file` and `query_result` cannot read (your own value, in the options' `env` or the environment, is kept) |
| Grounding, judges, tracing | as for every target |

The answer is the `ResultMessage`'s `structured_output` (an `output_format`) or its `result`; a
`ResultMessage` with `is_error` fails the run (`ClaudeRunError`).

## Approvals and pauses

A harness tool that asks (`irreversible`, a catalog `approve_when`, a hook's `Ask`),
`trellis.current().ask` inside one, or a built-in tool that asks, pauses the run: the call is
answered "Waiting for a person's approval.", the harness stops consuming the query and the CLI
process ends (a conversation's process stays, its turn ended, and the resumed attempt is
sent into it: below). The session the CLI kept (`ResultMessage.session_id`) is in the run's journal.
`agent.resume(...)` runs the next attempt in that session (`ClaudeAgentOptions(resume=...)`),
told to call the tool it was calling again: Claude goes on from where it was — the built-in
tools it ran are not run again, the steps before are not asked again — and the journal answers
the call (the approved call runs once). Every decision works: `approve`, `reject` with a reason
(the tool result Claude reads: "… was not run: the approver rejected it (why)"), `edit`,
`answer`, `cancel`.

**A call the run did not get to.** Claude may make several calls in one reply. When one of
them pauses the run, each other call of that reply — and any call Claude makes answering the
pause's placeholder before the CLI ends its turn — is refused without running and without
asking anyone, and Claude reads: "Not run: the run paused on another call, which waits for a
person's approval. Make this call again when the run goes on." (also the hook's `stopReason`:
the turn still stops there). Such a call is no step of the run. Resumed, Claude is told to make
the paused call again; a sibling it makes again runs then, once, as any call.

**On failure.** The CLI keeps its sessions on its machine (or in your `session_store`). A run
resumed where the CLI does not hold the session (another worker's machine) gets a `warning`
event (`claude_session`) and runs the query again from its prompt, against the journal — the
harness calls already made are not made again, and a built-in that already ran is answered
with what it returned: a write runs once. A read is answered so only until a write of the
run: one made before a later write runs again, since what it read may be what the write
changed.

## The run's own options

`framework_options=` sets `ClaudeAgentOptions` fields on the run's copy of the options (on
`h.wrap` for every run, on `run`/`stream`/`start` for one, over the agent's): `max_turns`,
`model`, `permission_mode`, `cwd`... before the harness's own changes, which merge with them —
`hooks` get the governance and context hooks after theirs, a `can_use_tool` is asked after governance
as the target's would be, and `mcp_servers` get the harness's `trellis` server beside them (one
of that name is refused). The session is the harness's (`resume`, `continue_conversation`) and so
is the permission prompt (`permission_prompt_tool_name`): both refused, as is a name that is not
a field ([configuration.md](../configuration.md#the-frameworks-own-run-options)).

```python
await agent.run(
    "Tidy the repo", user="ada", framework_options={"max_turns": 30, "cwd": "/srv/repo"}
)
```

## Streaming

`agent.stream(...)` yields each assistant text block as a text delta, the harness tool calls as
`TOOL_CALL_*` events, then `RUN_FINISHED`. With `include_partial_messages=True` on the options
the CLI sends the model's text as it writes it (the SDK's `StreamEvent`s), and the run's
stream carries each of those deltas as it comes instead of the whole block once, as the SDK's
own stream does.

## Sub-agents and child runs

Each `agents=` subagent Claude runs (its `Agent` tool) is a child run of the run: its record
names the run (`h.runs.iterate(parent_run_id=...)`), its prompt carries the memory context for
its task (the `PreToolUse` hook's update), its built-in and MCP tool calls are governed and
recorded under its own run (by the subagent the CLI names; the harness's own tools it calls are
recorded under the run), its turns go to memory, its spending is in the query's
`ResultMessage`, and a subagent cut by a crash is ended by the worker that continues the run
([subagents.md](../subagents.md#automatic)). Two subagents of one type at work at once each
have their own calls (Claude Code names the subagent by its task's id, `agent_id`). A
subagent's text, which Claude Code forwards naming its `Agent` call (`forward_subagent_text`;
a background subagent's always), is its own run's: not on the run's text stream.

**In the background.** Claude Code runs a subagent in the background unless its call says
`run_in_background: false` (the bundled CLI): the `Agent` call returns at once, and the
subagent's end comes as its task's (`task_notification`). Its child run stays open until
then — `SUCCESS` with what it said, `ERROR` when its task failed or was stopped. In a run
with no conversation the SDK keeps the query's process while such a task works, so the run
ends when the task has (and the session ran its turn for it): the run's answer is its own
turn's result, and a subagent the process ended before (it died, or exited) is an `ERROR`
saying it was cut off, never a success. So when Claude answers before the subagent ends ("I
started it; I'll report when it finishes"), that answer lacks the subagent's result (measured
on Haiku: [sdk-full-stack-2026-11-15](../research/sdk-full-stack-2026-11-15/README.md), O3).
The result is always the child run's output (`h.runs.iterate(parent_run_id=run_id)`). To have
an answer carry it: ask in a conversation (`thread=`) — the task's end reaches the session, and
the conversation's next turn answers with it ([below](#conversations)) — or have Claude wait
for it: an `Agent` call with `run_in_background: false` (ask for it in the prompt or the
subagent's instructions) runs the subagent in the foreground, and its result is that turn's. A subagent that works in the background of a
conversation's process keeps its child run open across the turns
([below](#conversations)). A wrapped agent called from a tool of yours
(`await other.run(...)`) is a child run too, and the wrapped options are a `ReAct`'s sub-agent
like any agent (`subagents=[agent]`). Runnable:
[examples/06_scenarios/child_runs_every_framework.py](../../examples/06_scenarios/child_runs_every_framework.py).

## Durable runs, workers, schedules, AG-UI, A2A, evaluation

The same as every target ([runs.md](../runs.md), [surfaces.md](../surfaces.md),
[evaluation.md](../evaluation.md),
[examples/06_scenarios/runs_every_framework.py](../../examples/06_scenarios/runs_every_framework.py)):
the worker's machine needs the CLI; `llm_judge` asks the gateway's judge alias (or its own `model=`).

## Conversations

A conversation's turn leaves its CLI process running, and the conversation's next turn in
this process is sent into it (the SDK's `ClaudeSDKClient`), with the turn's own prompt. With
no such process (it closed, or the server restarted) the turn starts one that resumes the
session the last turn ran in (`resume=`, through the journal's session store:
[runs.md](../runs.md#a-claude-or-acp-session-across-turns)); in another process (a restart, another
worker) the same, read from the run store, where the last turn left its session; the first
turn, a turn after one that kept no session, or one whose session the CLI cannot continue, a new
session — with memory off given the run store's earlier turns in its context. Memory on or off, a turn whose earlier turns in this process hold
a live tool's result past its age is told which tools in its context, once (`snapshots.note`).

**Background work.** What Claude starts in the background — a subagent with `background`, a
`Bash` command with `run_in_background` — therefore goes on between the turns: the turn that
started it ends at its own answer, the next ones are answered while it runs, and Claude's
session holds its notification when it ends. A turn ends at the result of its own prompt: a
turn the session runs by itself (a finished task's notification) is never a user's answer.

* **A subagent's end reaches the person, the chat idle or not.** Claude Code runs a turn of
  the session's own once a background subagent's task ended, and what Claude says there
  reaches the person: once the subagent's run ended, a turn of the chat's own tells it, as a
  ReAct task's outcome comes ([subagents.md](../subagents.md#in-the-background)) — a run of the
  chat no user message started (its metadata `trellis_notified` names the subagent's run),
  delivered by the chat's thread stream — whose answer is that turn's text. Nothing more is
  asked of the model: Claude Code ran that turn itself, and its cost is the subagent's run's
  (below). A turn of the user's under way when the task ends is answered first; the chat's
  own turn follows it: the subagent's run ends with the result of Claude Code's own turn for
  that end, not with the user's turn's result (waiting `live.SETTLE_SECONDS` at most), so what
  Claude said there is told — a task whose approval that turn took, ending while it was
  answered, included.

* **A background subagent keeps its child run.** The child run its `Agent` call started
  ([below](#sub-agents-and-child-runs)) stays `RUNNING` from there until the SDK says its
  task ended (the CLI says which subagents it runs in the background: `task_started` with
  `is_backgrounded`; the bundled CLI, 2.1.283, driven against a scripted model, did so
  unless the call said `run_in_background: false`). It ends `SUCCESS` with what the subagent said last, `ERROR` when the task
  failed, `CANCELLED` when it was stopped in Claude Code (Claude's own `TaskStop`); and
  `ERROR`, saying so, when the session ends first (it closed, its process died). While it
  goes on the session holds it in the run store, as every run the harness executes is held
  (`holding`: a heartbeat every 20 s holding it for 60, naming the harness): a server killed
  with the session (nothing closed: a crash, a restart) holds it no more, and agent-runs ends
  it `ERROR` (`holder_lost`, saying its holder stopped) within a tick of the hold lapsing —
  about a minute — instead of leaving it `RUNNING`. A run that waits for a person is not held
  (a pause lets go of the hold) and is taken again once it runs. Its question, if a killed
  server left it waiting and the conversation's next turn on another server takes the answer,
  continues nothing (the task went with that server's session): the run records the answer
  and ends `ERROR`, and the turn says so (`claude_session`). Claude Code's own process, when
  the server is killed, goes on with the background work to its end (a call it makes then has
  nobody to decide it and does not run), then ends — as the bundled CLI (2.1.283) does.
* **Its calls are its run's**, whether or not a turn is being answered: the CLI names the
  subagent in each hook and permission request (`agent_id`: the task's id), and the
  harness decides, runs and records the call for that run — your hooks, governance by
  risk and the tool catalog, then Claude Code's own check and `can_use_tool`; the
  `TOOL_CALL_*` events on its stream (`agent.events(child_run_id)`); a harness tool run
  for it.
* **A call that asks a person** pauses that run as any run pauses (its `awaiting`, its
  journal), and the call waits in Claude Code: the process and the task stay. Nothing
  answers a child run's own question today (`agent.resume` refuses a run that has a
  parent, and the chat's thread stream lists a thread's turns only), so it is asked in
  the conversation's **next turn**, before that turn's prompt is sent: the turn pauses
  with the question (`payload["subagent"]` names the run, with `background: true`), and
  its answer goes on to the subagent's run — approved or edited the call runs once,
  rejected the subagent reads why — then the turn's prompt is sent. A question nobody
  answers in 12 hours ends the run `CANCELLED` and stops the task (the CLI is told to
  wait 24 hours for the harness's own hooks, so it never gives the call up first: a hook
  it gives up on fails the call, it does not run it). Your own hooks keep the timeout you
  gave them — none, Claude Code's own default — as in a process of their own.
* **Its limits** are the agent's own `run_timeout` and `budget`, as for a run nothing
  else bounds (the turn that started it has ended): its replies' tokens count as they
  come. Past either, and when the run is cancelled (`agent.cancel(child_run_id)`, the
  chat's cancel route), the task is stopped with the SDK's `stop_task` — that subagent
  only. Cancelling the turn that started it, while that turn still runs, cancels it too;
  cancelling a later turn leaves it.
* **Spending.** A result's cost is the process's running total (its usage is the turn's
  own). What it grew by since the last result is shared by the tokens each used: the turn
  its own, a background run what its subagent's replies used since — so a subagent's
  work between two turns is charged to its run, and the next turn its own. The turn the
  session runs for a finished task is charged to that task's run — its tokens and a model
  call as well as its cost —, which waits for it (30 seconds at most) before it ends. The
  shares are exact when every reply costs the same per token, an estimate otherwise (another model, cached tokens). A turn left before its
  result — paused, or cancelled — is charged what it spent until it stopped: interrupted
  (nothing in the background) its result comes at once and is its own; with background
  work under way the CLI's turn goes on to its next tool call, so the replies' tokens are
  its own and the cost that result says is its resumed attempt's after a pause, and no
  run's after a cancel (the run has ended) — never the conversation's next turn's. The
  session's cost charged so far is in the run's journal from the turn's start, so an
  attempt resumed on another worker is charged its own cost only.
* **Claude Code goes on by itself, in a run of the chat's own.** Asked for "an analyst, then a
  writer", Claude may start the analyst in the background, end its turn, and go on in a turn
  Claude Code runs by itself once the analyst is done. At that turn's first call the harness
  begins a run of the chat's own (same user, thread and agent, its own budget and time), which
  answers for the rest of the turn: its calls are decided, run and recorded as any turn's, a
  call may pause it for a person, the files it leaves in `outputs/` are the user's, and what
  Claude says is its answer, delivered by the chat's thread stream. Nothing more is asked of
  the model, and Claude Code's turn is not changed. The finished subagent's run ends first, so
  what its session spent and no result had told yet is on the chat's run. After a background
  shell command too, which has no run of its own: there also when Claude only says something.
* **When no run can answer**, the call is refused, never run unchecked, and the conversation's
  next run says how many were (`claude_session` warning). It is so while the chat waits for a
  person's answer; when a message of the user's holds the chat already (it goes first, and
  Claude, told the call did not run, can make it again there); past 4 outcomes in a row that
  each led to the next with no message of the user's; and with no room in the server
  (`background.AT_WORK`). A run whose session closed before it served it resumes the
  conversation in a new process and is told the task's end as its prompt. A call of a
  subagent that has no run is refused too. A background shell command needs no call to
  go on (its `Bash` call was decided when it was made) and has no run; what it and
  injected turns cost with no background run to charge — their tokens as well as their
  cost — is on the next turn.
* Not done: a background subagent's own subagents have no run of their own kept open; a
  child run's end is on the stream of the turn that started it only while that turn is still
  being answered (`helper_finished`), and reaches an open chat after it as the chat's own
  turn above. A subagent's child run has the deadline of the run that started it, so
  agent-runs ends one still unended by then, and is held while it works (in the foreground
  too: a pause of the run lets go of it, as it waits with the run).
* A turn that is left — its run paused, or cancelled — is stopped with the SDK's `interrupt`
  only when nothing runs in the background: Claude Code's interrupt stops the background work
  too. With work under way the run ends at once and the CLI's turn at its next tool call
  (refused with the hook's `continue: false`, which leaves the work). The next message waits
  for that turn's result, 30 seconds at most; past that the process is replaced.
* A turn that started a background subagent, paused, and is resumed on another worker goes
  on there in a process of its own that forks the session (`fork_session`): the first
  worker's process still holds the session, and the subagent works on in it, its run open —
  the second worker does not end it as one the earlier attempt left open (the run's journal
  says it was handed on).
* The conversation's next turns may land on another worker while the subagent works on the
  first one's process. Each knows of the background runs the session's earlier turns handed
  on, as the session is carried from turn to turn, in this process or in the run store
  (`Journal.in_background`). While one works there, a turn forks the session, as a resumed
  attempt does. Once one ended, the next turn whose process never ran it — another worker's,
  or a process started after the one that ran it closed — is told what it came to, once, at
  the head of its prompt: the session it continues never had Claude Code's own notification.
  It reads as a Deep Agents notification does (that it is not the user's message, the
  subagent, its status, its result or its error, what to do next). A turn the process that
  ran it serves is not told: Claude Code told that session itself.
* A process kept for a conversation another worker has since served a turn of (the run
  store has a later turn than the last one this server served) never answers its next turn:
  it holds the conversation as it was. It is ended, and the turn resumes the session the
  other worker's turn ended in, from the run store, as on a server that kept none.
* A later turn is served by the process when it brings the same options, hooks and tools
  with the same schemas — not the same wording: a tool's description may change between
  turns (`ask_user` names the app's own controls), and the process keeps the wording it listed
  as it started. The day and the hour it is are never in a tool's description: each turn
  offered `schedule_task` is told them in its note (the context hook's text, after memory's;
  with memory off, a session that holds the line is not told it again), whatever time has
  passed since the process's first.
* Your own hooks go on running between the turns, as Claude Code runs them (seen with the
  bundled CLI, 2.1.325): a background subagent's `SubagentStop`, then, for the turn the
  session runs by itself once a task ended, `UserPromptSubmit` (the task's notification as
  the prompt), the hooks of its calls and `Stop`. With no run under way they run in no run's
  context (`trellis.current()` is `None`), once each; from such a turn's first call, in that
  of the chat's own run.
* A message is sent into the process once no turn is under way in it: sent during one, Claude
  Code may hand it to that turn at its next tool call, and it gets no answer of its own.
* The process is one per conversation, in one server process, at most 8 in that server
  process over all its agents (each is a CLI process of about 200 MB, so about 1.6 GB in all;
  the place is taken before the process starts, so turns that start together start no more). With every place taken, an idle
  session gives its own — of the user who holds the most, the one used longest ago — and
  with none idle the turn runs in a process of its own, as a run with no `thread` does. It closes
  5 minutes after its last activity when nothing works in it (no background task, and no turn
  of its own for a finished one due or under way), 6 hours after its last turn
  whatever does, when a turn's options are not the ones it was started with
  (`framework_options`, another set of harness tools), and with the harness
  (`Harness.aclose`). Background work that ends with it is said in the conversation's next
  run (`claude_session`), and a background subagent's run ends saying so; a restart loses
  it. Harness tools that alone differ do not end work in its background. They differ when a
  source of the agent's gained or lost a tool (an MCP server, an OpenAPI document, the
  gateway's listing, read again every 5 minutes), or by the turn's own `without=`. The
  process serves the turn, listing what it listed as it started, and the conversation's
  first turn once that work is done (a long background shell's too) starts a process with
  the turn's tools. A call of a tool the turn does not have runs nothing and answers
  `no tool named ...`.
* A turn that reaches its turn limit (`max_turns`) ends with Claude Code's own
  `error_max_turns` result, and the harness leaves it there, as Claude Code does: the run
  ends `PARTIAL` with what Claude said before the limit (its error `BUDGET_EXCEEDED` names
  the limit, a `step_limit` warning says so) and no query more is made; having said nothing,
  the session is asked once, as it was started, to answer without tools. The session and its
  background work go on — the conversation's next turn has its tools.
* Skills given to the agent (`skills.claude(src)` among its `plugins`) are kept too: a conversation's turn is
  given a plugin of the skills it pinned in a folder named by those skills, which the process
  started with it keeps while it lives (two chats with the same skills share it; it is removed
  when the last process that reads it closes, or with `Harness.aclose`). A turn whose skills
  are the same is served by the conversation's process, its background work going on after
  the turn; a turn after the skills were edited reads its own versions in a new process, which
  ends the old one as other changed options do (its background work said in that run,
  `claude_session`).
* Not kept: a run with no `thread`, a sub-agent's run, and options with an in-process MCP server of your own
  (`create_sdk_mcp_server`: its tools would run in the context of the process's first turn)
  or a budget of their own (`max_budget_usd`: Claude Code counts it for a process — in one
  that serves several turns the turn that passes it ends `error_max_budget_usd` and so does
  every turn after, and the SDK cannot give a running process its cap back — so each turn
  gets a process, and the cap you set for a query stays a query's).
  These run in a process of their own, as before.
* The model calls of a kept process carry the gateway headers (the run's dimensions, its
  `traceparent`) of the turn that started it: the CLI reads them once, as it starts.
 `mode="steer"` gives the message to Claude after
its next tool call (a `PostToolUse` hook's `additionalContext`); a query that calls no tool
takes none, and the message then runs as its own turn ([runs.md](../runs.md#a-message-to-a-busy-conversation-mode)).

## The session your options choose

`resume`, `fork_session` and `continue_conversation` on your options choose the session a
run's first query starts from, as without the harness; `session_id` names the one it starts
(the attempt that resumes it after a pause names it once, as the one to resume: Claude Code
takes both only to fork). The session `continue_conversation` continues is the CLI's latest in
its folder, on its machine: such options keep their session there, not in the run's journal
(said once), as options with `enable_file_checkpointing` do.

## Limits

* **Not supported through the public API.** The harness's tool sources (`openapi(...)`,
  `mcp(...)`, `a2a(...)`, `sandbox().tools()`) cannot be put in `ClaudeAgentOptions`: its
  tools are Claude Code's names and its `mcp_servers`. Add them as the run starts with
  `trellis.current().tools.use(...)` in a hook's `on_run_start`: they are served on the
  harness's server with the rest of the run's tools.
* A built-in that failed is not journaled; one that ended well is, as the stream previews
  it (above).
* `ClaudeSDKClient`'s own controls (`set_permission_mode`, `set_model`, `rewind_files`,
  `get_mcp_status`, `reconnect_mcp_server`, `toggle_mcp_server`, `get_context_usage`,
  `get_server_info`) are not reachable: the harness holds a conversation's client and uses
  its `query`, `interrupt` and `stop_task`. Set the model and the permission mode on the
  options, or per run with `framework_options`.
* A prompt that is a slash command runs as Claude Code runs it. One the CLI answers itself,
  with no reply of the model's in its turn (`/compact`), ends `SUCCESS` with an empty answer,
  as a run of any framework in which no model replied does; a turn whose model did reply,
  its last reply blank, ends `ERROR` (`NO_ANSWER`), as on every framework.
* In a run with no conversation, what Claude says in the turn its session runs after a
  background task ended is on the stream and in the transcript, not the run's answer (its
  own turn's result is).
* A harness tool's arguments are checked by the SDK's in-process MCP server, against the
  tool's schema, before its handler: a call that does not fit is refused there, and the model
  reads the SDK's `Input validation error`. Its `PostToolUseFailure` brings the call to the
  decision point (`bridge.call`), which refuses it as on every arm: on the run's stream with
  `InvalidArguments`, nothing run, not journaled (a call that did not run is not).
* A model call is the CLI's: its own hooks (`ClaudeAgentOptions(hooks=...)`) have no model-call
  event ([hooks.md](../hooks.md)).
* A session resumes on the machine whose CLI holds it (or a shared `session_store`);
  elsewhere the query runs again from its prompt (above).
* Large results: a tool's result comes back from the CLI in one message (as the model reads it),
  which the SDK reads into a buffer of `max_buffer_size` bytes (1 MiB by default: a message
  over it fails the run with `CLIJSONDecodeError`). A harness tool's large result is cut before
  (above); a team's own MCP server's, or a built-in's, is not — what the model reads of it is
  Claude Code's to decide — so the harness runs the options with 100 MiB unless they name their
  own (an agent-runs artifact holds at most 50 MiB), escaped as JSON.

## Run it

* [`examples/02_way1_claude/agent.py`](../../examples/02_way1_claude/agent.py) — offline it
  drives a scripted stand-in for the CLI (`tests/support/fake_claude_cli.py`); with
  `LLM_GATEWAY=bifrost` the real `claude` CLI through Bifrost.
* Tests: `tests/integration/test_claude.py`, and against the real services
  `tests/live/test_live_matrix.py` (`claude`).
