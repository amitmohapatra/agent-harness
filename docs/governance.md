# Governance

Governance decides, for each tool call, one of three actions: the call **runs**, it runs and is
**announced**, or it **asks** a person first. `trellis.harness.governance` is the only place
this decision is made. Tools do not carry policy. A tool says what it does (its side effects),
and governance decides what that means for a call.

This page is how the decision is made, and what a wrapped agent (`h.wrap`, Way 1) does with
it: every harness tool call goes through governance with nothing to write. A team that keeps
its own framework checks its own tools with the same decisions, from the same catalog:
[blocks/governance.md](blocks/governance.md) (Way 2).

## Who decides what

The person a run is for decides only the actions taken in their name. What the deployment's
own machine, network and services do is infrastructure: the administrator's policy, set in
configuration and in the tool catalog, never left to an end user's approval — and audited
either way, every call journaled, recorded on the run's stream and in the memory service's
tool records, and traced.

| Decision | Whose | Where it is set |
|---|---|---|
| an action in the user's name: a refund, an email, a write to their records | the run's user — or the reviewer a rule names | governance asks them at the call ([below](#what-the-person-picks)): allow once, for this conversation, always, deny |
| whether agents may run shell commands on the machine the harness runs on, outside a sandbox | the deployment's administrator | `TRELLIS_HOST_EXECUTION` (`Settings.host_execution`): `allow` by default, `deny` switches them off ([below](#commands-on-the-host)) |
| a tool's risk, and when its calls need a person | an administrator (or an accepted approval suggestion) | the tool catalog: `risk`, `approve_when` ([below](#one-place-for-approval-rules)) |
| who answers an infrastructure tool's approval | an administrator, in code | a `before_tool` hook's `Ask(assignee="role:…")`: the call waits in that role's inbox, not the user's ([interrupts.md](interrupts.md#who-reviews-on-which-screen-a-before_tool-hook)) |
| which MCP servers an agent reaches, what it runs without asking (Claude's `allowed_tools`, a permission mode such as `acceptEdits` or `bypassPermissions`) | the deployment | the agent's options or `h.wrap(framework_options=)`; a run's own `framework_options` that change them are refused |

**Claude Code and Kimi Code, tool by tool.** They run their own tools, in the user's workspace:

| Tool | Decided by | What happens |
|---|---|---|
| `Read`, `Grep`, `Glob` (Kimi's reads) in the workspace | nobody | run unasked, recorded |
| `Write`, `Edit` of a file in the folder the run works in (its sandbox, or the agent's `cwd`) | the deployment | runs unasked, announced and recorded, as a command of its shell there does: the framework's own permission question is not the user's. The catalog can have it asked (`irreversible`, an `approve_when`) |
| `Write`, `Edit` of any other file | the user | the one rule: allow once, for this conversation, always (with memory), deny |
| the shell (`Bash`) in the sandbox | the deployment | runs unasked, announced and recorded: the framework's own permission question is not the user's |
| the shell on the host | the administrator | runs as Claude Code or Kimi runs it — as the service's user, without the harness's isolation — unasked and announced; `TRELLIS_HOST_EXECUTION=deny` switches it off ([below](#commands-on-the-host)) |
| the network out: Claude's `WebFetch`, `WebSearch`, and a command in Claude Code's sandbox connecting to a host outside the sandbox's `network.allowedDomains` (`SandboxNetworkAccess`, asked for each connection); Kimi's `FetchURL`, `WebSearch` | the administrator, in the catalog | **refused by default**: until the catalog gives the tool a risk (`read`: runs unasked) or an `approve_when` (asks when it holds); with memory off there is no catalog, and they are refused. Claude's `WebFetch`, `WebSearch` and Kimi's `FetchURL`, `WebSearch` the catalog refuses every call of are not offered to the model (Claude's `disallowed_tools`, Kimi's `[tools] disabled`); a call made anyway is refused. An approval for the conversation covers the tool's later calls, whatever host or URL they name: hosts a team opens for Claude Code's sandbox go in its `network.allowedDomains` |
| an MCP server's tool | the administrator chooses the servers; the user the actions in their name | the one rule, by what the tool says ([below](#one-rule-every-adapter-and-every-way-a-tool-arrives)) |

The network is closed by default because a fetch can carry what the run read to any host, and a
search reveals what it looks for: no end user can approve that for the deployment.

**An infrastructure approval routed to a role.** A tool that acts on the platform — a deploy, a
restart, a change to shared configuration — still asks when the catalog says so, but its
question need not be the run's user's. The catalog says *when* (`risk: irreversible`, or an
`approve_when` on its arguments); a `before_tool` hook says *whose* it is: it waits in that
role's inbox (`h.inbox("role:ops")`), agent-runs' webhooks tell whoever waits, and a person of
that role answers (`agent.resume(..., reviewer=...)`). Nothing the run's user allowed — for
this conversation, always, or by a schedule — covers it: a hook's `Ask` is asked at every call
([below](#what-the-person-picks)).

```python
await scope.advanced.tools.put_catalog([{"name": "restart_service", "risk": "irreversible"}])


class OpsReviews(Hooks):
    """The platform's tools are the operators' to approve, never the chat user's."""

    async def before_tool(self, call: ToolCall) -> Ask | None:
        if call.tool == "restart_service":
            return Ask(f"Restart {call.args.get('name')}?", assignee="role:ops")
        return None  # the rest: governance decides, by the catalog
```

### Commands on the host

Shell commands are allowed by default (`TRELLIS_HOST_EXECUTION=allow`). What runs where:

* **A framework's own shell runs as the framework runs it:** Claude Code's and Kimi Code's,
  Deep Agents' `execute` on a `LocalShellBackend` (alone, a `CompositeBackend`'s default, a
  sub-agent's; `ReAct(backend=)` too), LangChain's `ShellToolMiddleware` on the host — on this
  machine, as the service's own user, **without the harness's isolation**, each call the run's
  own: governed, announced and recorded, never asked of the run's user.
* **An agent with no shell of its own is given the harness's**
  ([sandbox.md](sandbox.md#a-shell-by-default)): the same way — a working folder of the run's
  own on this machine, as the service's user, with no isolation.
* **`sandbox()` is the isolated one when it can be.** With no provider it is the tenant's
  shared Docker container when the daemon answers. Else it is the isolation layer the
  deployment installed (`HostSandbox`: a per-tenant base, a per-run uid and 0700 workspace,
  limits, an environment with no secret, the network off, clean-up, a reaper, audit —
  [sandbox.md](sandbox.md#commands-on-the-host-the-same-boundaries)), while it can isolate. A
  deployment installs it at start with `trellis.harness.host.install(HostSandbox(...))`,
  refused at once when it cannot isolate. Else it is the run's own folder on this machine, as
  the service's user, with no isolation, as the harness's own shell: the log says so once.
  Nothing fails for want of a sandbox.
* **To isolate a framework's own shell, run it in a sandbox.** A team's own Claude
  `SandboxSettings` is honoured as given. To isolate them, run them in a sandbox: Claude Code's own
  (`ClaudeAgentOptions(sandbox={"enabled": True, "allowUnsandboxedCommands": False})`, which
  needs bubblewrap and socat on Linux: without them, those options have the CLI refuse to
  start, the run's error naming what is missing — the harness says Claude Code's
  `failIfUnavailable` for them, where the CLI's default would run every command unsandboxed,
  warning only on its stderr), `kimi(sandbox=sandbox())`. An OpenAI agent's `LocalShellTool` or
  local `ShellTool` runs its executor — code of yours — announced and recorded as every
  framework's shell is, never asked; the
  SDK's `UnixLocalSandboxClient` and LangChain's `ShellToolMiddleware` on the host run as they
  do, unisolated (a Docker client or policy isolates them).
* **`TRELLIS_HOST_EXECUTION=deny`**, the administrator's switch, turns every shell outside a
  sandbox off: Claude Code's (`Bash`, `PowerShell`, `REPL`, `Monitor`) and Kimi's `Bash` on the
  host, Deep Agents' `LocalShellBackend`, an OpenAI local shell tool or Unix-local sandbox,
  LangChain's host shell — refused at `h.wrap`, and a run whose own `framework_options` would
  make one, naming the setting —, the harness's own shell, not given, and the commands of the
  isolation layer and of a `sandbox()` that works in the run's own folder, refused at the call.
  Commands in a sandbox are not affected.

`trellis.harness.host` is the one place this is decided.

| The way to a shell | Default (`allow`) | `deny` |
|---|---|---|
| `sandbox()` (ReAct, Deep Agents, `sandbox().tools()`), sandboxed Kimi | runs in Docker, else the isolation layer the deployment installed, else the run's own folder on this machine, unisolated (said once) | Docker or another provider runs; the isolation layer and the run's own folder on this machine are refused |
| the shell an agent with none gets by default (ReAct's `execute`, else `sandbox_exec`) | runs in a working folder of the run's own on this machine, as the service's user, unisolated, announced | none given |
| Deep Agents `LocalShellBackend` | runs as the library runs it, unisolated, announced | refused |
| LangChain host `ShellToolMiddleware`, OpenAI `UnixLocalSandboxClient` | runs as the framework runs it, unisolated (an OpenAI `SandboxAgent`'s shell: unasked, announced) | refused |
| Claude Code's shell (no sandbox, or one that lets a command out) | runs as the service's user, unisolated, announced | refused |
| Claude Code's shell in its own sandbox (`allowUnsandboxedCommands: False`, no `excludedCommands`) | runs in it | runs in it |
| Kimi's `Bash` with no `sandbox=` | runs as the service's user, unisolated, announced | refused |
| OpenAI `LocalShellTool`, local `ShellTool` (your executor) | runs as the SDK runs it, unisolated, announced (never asked) | refused |

A tool of your own that starts a process is code you wrote and wrapped, not an agent's shell:
it is governed by what it declares. Way 2 ([blocks/governance.md](blocks/governance.md)) wraps
nothing: there the agent's process is yours, and so is the policy.

## How a call is decided

```mermaid
flowchart TB
  call["a call of tool T with args"] --> rule{"has the catalog an<br/>approve_when for T?"}
  rule -- "no" --> risk{"T's risk: the catalog's,<br/>else T's own side effects"}
  risk -- "read" --> run["run"]
  risk -- "write, irreversible, or none declared" --> ask["ask a person"]
  rule -- "yes" --> holds{"does it hold on args?<br/>(or cannot be evaluated)"}
  holds -- "yes" --> ask
  holds -- "no, T only reads" --> run
  holds -- "no, T does more" --> announce
```

The decision starts from the tool's **risk**:

* For a local tool, it is the declared `side_effects`: `"read"`, `"write"` or `"irreversible"`.
  A tool that declares none has no risk of its own (below).
* For an MCP tool, the risk comes from its server's annotations, read with the protocol's
  defaults: `readOnlyHint` gives `read`; otherwise the tool is `irreversible` unless it says
  `destructiveHint: false`, which gives `write`. A tool with no annotations at all says
  nothing: it has no risk of its own, like a function without `side_effects` (below).
* For an OpenAPI operation, the method decides it.
* A tool that says nothing of what it does has no risk of its own: its calls ask.

When the memory service's tool catalog has a `risk` for the tool, that risk wins. An entry
whose risk nobody declared (no `side_effects`, no `readOnlyHint` or `destructiveHint`) has none
(`null`), and the tool's own decides. The service
derives it from the annotations the harness published and from what an administrator set.

| Risk | Action |
|---|---|
| `read` | `run` |
| `write` | `ask`: waits for approval, once a conversation (below) |
| `irreversible` | `ask`: waits for approval, at every call |
| none declared | `ask`: waits for approval (`"<tool> has not declared its side effects."`) |

### A tool that does not say what it does

A risky call never runs on a guess. No tool is refused for saying nothing — as in Claude,
ChatGPT or MCP, it needs the person's permission: every call of it asks, whichever way the
tool came in. Saying what it does is what lets it run, so say it where you can.

| The tool | Where its side effects are said | When they are not |
|---|---|---|
| a function (`@tool`, `tool(fn)`, a bare function in `tools=[...]`, `governed(fn, gov)`), a source of your own | `side_effects=` (a source: on its `ToolSpec`) | each call asks |
| an MCP server's tool (`mcp(...)`, the gateway's, a framework's own MCP server) | the server's annotations | each call asks |
| a LangChain tool of your graph | `tool.metadata = {"side_effects": "read"}` (or MCP-style `annotations`) | each call asks |
| an OpenAI Agents `FunctionTool`, a hosted tool, a CLI built-in the harness has no word on | nowhere in code (or build it with the harness: `@tool(side_effects=...)`) | each call asks |
| the harness's own tools, Deep Agents' and Claude Code's built-ins it knows | declared by the harness | — |

For a tool you cannot annotate — an MCP server you do not own, a framework's tool object — the
one place to say what it does is its `risk` in the catalog, where an administrator's word
overrides everything else and no publish changes it:

```python
await scope.advanced.tools.put_catalog([{"name": "docs-search", "side_effects": "read"}])
```

Until someone declares it there, the catalog keeps no risk for such a tool (the harness
publishes nothing of its risk: an MCP tool with no annotations is published without any), and
the harness's own rule decides: it asks at each call, and the person may allow it for the
conversation or always. With memory off there is no catalog, and the same holds.

### One rule, every adapter and every way a tool arrives

What a tool says is what a person is asked, wherever it came from — `trellis.mcp(...)`, the
gateway's MCP listing, a function, a framework's own tool or MCP server (`langchain.mcp` or
langchain-mcp-adapters tools, an OpenAI agent's `MCPServer*` or `FunctionTool`, Claude's
`mcp__<server>__<tool>` and built-ins, Kimi's MCP servers and built-ins) — on ReAct,
`create_agent`, a graph, Deep Agents, a langgraph-swarm, OpenAI Agents, the Claude Agent SDK
(a query and a live session) and Kimi alike:

| What the tool says | Risk | What happens |
|---|---|---|
| `readOnlyHint: true`, `side_effects="read"` | `read` | runs, nobody asked |
| `destructiveHint: false` (not read-only), `side_effects="write"` | `write` | asks: allow once, for this conversation, always (with memory), deny |
| no annotations at all, no `side_effects` | none declared | asks: allow once, for this conversation, always (with memory), deny |
| annotations that leave it destructive by the MCP defaults (`destructiveHint: true`, or `readOnlyHint: false` with no `destructiveHint`), `side_effects="irreversible"` | `irreversible` | asks every call: allow once or deny |

The catalog's `risk` (an administrator's) wins over all of it, `approve_when` and a
`before_tool` hook's `Ask` decide as below, and a catalog that cannot be read fails closed. A
framework that asks its own user about a call it runs (Claude Code's permission check, Kimi's
permission request) asks the person with the same choices — its own reason, the rule's choices:
what Claude Code or Kimi would keep for its session ("don't ask again", "approve for this
session"), the run keeps for the conversation, or always. Two kinds of calls the rule cannot
pause stay as they are: a provider's hosted tool (run inside the model's step: one that would
ask is not offered) and a write a framework's own permission mode lets through without asking
(Claude Code's `acceptEdits`, Kimi's own approval inside a git working tree). The matrix in
`tests/matrix/test_approval_rule.py` walks every adapter and way with each risk and answer.

### What the person picks

A call of a tool the harness runs that asks offers the person three choices, as Claude Code
does: **allow once** (this call), **allow for this conversation** (the tool's later calls in
every later run of the same thread for the same user — a resumed run, another worker and a
child run included; never another thread, user or tool) and **deny** (the call never runs; the
model reads why). An `irreversible` tool offers allow once and deny only: it asks at every
call. The approval's interrupt carries them as `options` (`governance.decision.CHOICES`; their
values: `once`, `run` — the contracts' `remember="run"` —, `reject`), and plain chat reads them
after the question ("Allow once, allow for this conversation, or deny.").

With a memory service there is a fourth choice, **always allow** (value `always`, the
contracts' `remember="always"`; `governance.decision.KEPT`; plain chat reads "Allow once, allow
for this conversation, always allow, or deny."): the tool's later calls asked of the same
person or role, in every conversation of that user, until the permission is revoked. The
harness keeps it in the memory service's tool permissions (`PUT /v1/tool-permissions`, with its
service key: an agent's or a user's own key is refused, so no agent allows itself a tool),
once, in the background (spooled like its other writes when the write fails), and reads the
user's permissions once per attempt, when a call first asks — so a revoke
(`DELETE /v1/tool-permissions/{id}`, `ctx.advanced.tool_permissions.revoke`) counts from the
user's next run. A call it covers runs announced ("pay is always allowed for you."). It is never
offered, and a kept permission never honoured, for an `irreversible` tool, where the tool's
`approve_when` decides the call (an administrator's rule, or an accepted suggestion) or where a
`before_tool` hook's `Ask` asks (your rule in code). It is offered only where a pick would be
kept: when the run's attempt could not read the user's permissions (the service away, a
refusal) or the key cannot grant (an issuer's token, a key restricted to some principals), the
person gets the three choices; while they cannot be read, the call asks (failing closed) and a
warning is logged once. Without a memory service the three choices stay. A call a framework
runs that its framework asks about offers the same choices (above).

A `before_tool` hook's `Ask` is asked whatever was allowed beyond one call — for this
conversation, always, or by the schedule that fired the run — as a PreToolUse "ask" is in
Claude Code: it is your rule in code.

What a person allowed beyond one call holds for the tool as it was when they allowed it: an
allow for the conversation (the run store's answered interrupts, the call's `spec_digest`) and
a schedule's allowed tools (`schedules.ALLOWED_SHAPES` beside `ALLOWED`) keep the shape of the
tool they were given for — its input schema and side effects (`tools.bridge.spec_digest`; its
name and description are not its shape, so a reworded description keeps the allow). Once the
tool's source changed its shape, the allow no longer covers it: its next call asks again, and
the new answer replaces the old one (the newest allow of a tool is the one read). A
schedule's allow is the one its user confirmed: a fired run's answer does not replace it, so a
schedule whose unapproved writes are skipped skips a reshaped tool at every run until its user
confirms the schedule again. The conversation's shape is the `spec_digest` field of the
question's call as the run store keeps it (tested with `LocalRuns`; agent-runs keeps a call's
extra fields as given, not tested here). An allow
that names no shape — "always allow" (the memory service's tool permissions keep a tool's name
only, and this release changes neither the service nor the contracts), or one kept before this
release — covers the tool as before, except a tool now `irreversible` (an MCP tool's
`destructiveHint`), which it never covers. The catalog's risk and `approve_when` stay keyed by
the tool's name: they still decide a tool whose source changed its shape, and the harness logs
a warning once per tool when that happens ("changed its shape ... the catalog's rule for it,
kept by name, still decides it").

What the person allowed is read from the run store's history of every answered interrupt
(agent-runs' `resolutions`, append-only; `LocalRuns` keeps the same): the runs of the tenant,
user and thread, whichever agent or worker ran them, once per attempt and only when a call
asks. Nothing new is configured, and no code can allow a tool in advance: the catalog's risk
and `approve_when` stay the administrator's.

A write the run keeps to itself is announced as before, not asked: the harness's own schedule
tools (a schedule is confirmed when it is made, below), its memory tools (`memory_forget` of
the user's own words asks), its sandbox (`sandbox_exec`, `sandbox_write`), a sub-agent's call
(the sub-agent's own calls are governed), Deep Agents' `execute` in the run's sandbox, Deep
Agents' `write_file`, `edit_file` and `delete` on the run's own sandbox (`ReAct(backend=sandbox())`,
`create_deep_agent(**sandbox().deep_agent())`), the shell the harness gives an agent by
default ([sandbox.md](sandbox.md#a-shell-by-default)) and an OpenAI `SandboxAgent`'s shell
(`exec_command`, `write_stdin`). What runs in the run's own isolated sandbox changes only what
the run owns: it is the run's scratch work — governed, journaled and recorded, never a person's
approval — while what leaves the sandbox keeps its own governance: its network (none by
default), the files it hands the user (`outputs/`, kept when the run succeeds), and every tool
that writes outside it. The catalog's word on any of them wins: a risk an administrator declared
there other than the tool's own (`irreversible`: every call; the tool's own `write`, which the
harness publishes there itself, announces it) or an `approve_when` asks as it says. Deep
Agents' file tools on the graph's own state are its scratch, not a call of the run; on a disk or
a store (a backend, or a route of a `CompositeBackend`, a sandbox's beside another route too)
they change real files, so `write_file`, `edit_file` and `delete` ask as any write — allow once,
for this conversation, always — and `ls`, `read_file`, `glob`, `grep` run as reads. A
framework's own tools under its own permission flow — Claude Code's and Kimi's built-ins, an
OpenAI agent's hosted tools — keep their own way: a `write` there is announced, and Claude
Code or Kimi asks its own way, the person picking from the rule's choices — their shell and
the network aside, which are the deployment's ([who decides what](#who-decides-what)). An MCP tool, an
OpenAPI `POST`/`PUT`/`PATCH`, an `a2a(url)` agent and your own functions ask.

**A schedule set in chat.** `schedule_task` names the tools its runs will call that change
something (`tools`); those that would ask (a write, or one that says nothing; never an
`irreversible` one) are named in its confirmation: schedule it allowing them in its runs,
schedule it asking at each run, or do not schedule it. What the person allows is kept in the
schedule's metadata (`schedules.ALLOWED`) and honoured by every run it fires; a write it does
not cover pauses in the chat's thread, as any approval does. A schedule made from code
(`agent.schedule()`) allows nothing: its runs' writes ask.

The harness says which tools these are: when an agent's tools are listed, one warning
(`trellis.tools`) names those that declare no side effects, with what to add.

**`approve_when`.** The catalog may also hold an approval rule for the tool. The rule is set by
an administrator, or by someone who accepted an approval suggestion
(`POST /v1/tools/approval-suggestions/{id}/accept` in the memory service). A rule replaces the
risk's action: the call asks exactly when the expression holds on the call's arguments. When it
does not hold, the call runs, and it is announced unless the tool only reads.

```text
amount > 10000 and currency in ["EUR", "USD"]
shape == "amount:num:1e4"
```

The expression language belongs to the memory service. `trellis.memory.approval` writes and
validates the rules, and governance evaluates them with that same module, so there is one
implementation, not two. The language has comparisons, `and`/`or`/`not`, `in`, literals,
lists, dotted argument paths, and `shape`. `shape` is the call's argument shape, which approval
decisions are pooled by.

**Governance fails closed.** A rule that does not parse, or cannot be evaluated on a call,
asks. With memory off there is no catalog, and the tools' own risks decide.

Each call becomes a `Decision`:

| Field | Meaning |
|---|---|
| `tool`, `args` | the call |
| `action` | `Action.RUN`, `Action.ANNOUNCE` or `Action.ASK` (also `.runs`, `.announces`, `.asks`) |
| `reason` | why, in words: `"refund is irreversible."`, or the rule that held (`"amount > 100."`) |
| `risk`, `rule` | the risk governance used, and the approval rule, if any |
| `question` | what an approver reads: `"Approve <tool>? <reason>"` |

## One place for approval rules

When a call needs a person is a rule, and rules live in one place: **the tool catalog** in the
memory service — a tool's `risk` and its `approve_when`. Every framework, every process and
every worker reads the same rules, an administrator changes them without a deploy, and the
approvals people give are learned into suggested rules there.

| You want | Where it goes |
|---|---|
| a tool always asked about, or never | its `risk` in the catalog (`irreversible`, `read`); with memory off, its declared `side_effects` |
| asked by the call's arguments (an amount, a list of values, an id) | `approve_when` in the catalog: `amount > 100` |
| refused outright, rewritten, decided on data outside the call, routed to a reviewer or a screen of your own | a `before_tool` hook ([hooks.md](hooks.md)): custom logic, not a rule |

Set a rule from code (a deploy script) with the memory SDK — the same entry an administrator
edits:

```python
scope = h.memory.client.bind(tenant_id="acme", agent_id="refunds")  # your tenant's id
await scope.advanced.tools.put_catalog([{"name": "refund", "approve_when": "amount > 100"}])
```

There is no other rule mechanism: no rule in `h.wrap`, in `ReAct` or in a tool's code. A hook
whose only job is "ask when the amount is over 100" is a catalog rule written in the wrong
place — [hooks.md](hooks.md) and
[`examples/02_way1_react/hooks_guardrails.py`](../examples/02_way1_react/hooks_guardrails.py)
show the catalog way. A framework's own approval gate (LangChain's `HumanInTheLoopMiddleware`,
an OpenAI Agents `needs_approval` tool) still works, asked once with governance
([interrupts.md](interrupts.md)), and the harness says at `h.wrap` that its rule belongs in the
catalog.

## The catalog, kept fresh

Governance reads the catalog (`GET /v1/tools?names=`) for the tools it has been asked about, in
`trellis/harness/governance/catalog.py`:

* **Refresh.** The rules are read again after `GOVERNANCE_TTL_SECONDS` (30). The request is
  conditional: it sends `If-None-Match` with the last answer's `ETag`, and a `304` keeps what
  was read. A service that sends no `ETag` is read in full each time. So an administrator's new
  rule reaches running agents within half a minute.
* **New tools.** A tool asked about for the first time is read at once, together with the
  others.
* **One read at a time.** Concurrent calls that find the rules stale share one read.

Governance also publishes every tool to the catalog, so an administrator can see it and set
`approve_when` on it:

* MCP tools are published with their annotations, and never with side effects of the harness's
  making, so an administrator's stays.
* Local, OpenAPI and A2A tools are published with their declared side effects.

A tool is published once per content. A publish that failed is sent again the next time.

**A catalog that cannot be read** (the memory service is down, slow or refusing) does not fail
the call:

1. Rules read in the last `GOVERNANCE_STALE_SECONDS` (300) still stand.
2. Past that, or with none read, every tool that does more than read asks for approval, because
   whether an administrator wants its calls approved is unknown. The approver reads "… the tool
   catalog that says when it needs approval could not be read". A tool that only reads runs.
3. A warning is logged once (logger `trellis.governance`). The catalog is asked again every
   30 s, and its answer ends the fallback.

## Way 1: inside `h.wrap`

With `h.wrap`, governance is automatic. `Harness.governance(tenant)` keeps one `Governance` per
tenant. Its catalog is the memory service's, in that tenant (memory on), and its publishes go
through the harness's background writes, so they are kept on disk across an outage
([memory.md](memory.md)).

* **The toolbox** lists the tools and publishes them. It also asks governance which Code Mode
  servers only read ([tools.md](tools.md#code-mode)).
* **The bridge** (`tools/bridge.py`) checks every harness tool call, from any framework, then
  acts on the decision:
  * `run`: it emits `decision` (`APPROVE`, with the decision's risk in `side_effects`), then runs
    the call;
  * `announce`: it emits `tool_notice` with the decision's risk, then runs the call;
  * `ask`: it pauses the run for approval (`InterruptReason.APPROVAL`, the call attached, the
    decision's `question`).

  Your code comes first, for what a rule cannot say: a `before_tool` hook may deny a call, or
  ask about one of an `assignee`, on your own screen
  ([interrupts.md](interrupts.md#who-reviews-on-which-screen-a-before_tool-hook)); it never
  approves one governance asks about. A tool the person allowed for the conversation
  (`remember="run"`) is not asked about again in it.

A call is looked up by its tool's name when it is made. So a rule set after a graph was compiled
still decides its calls, within the 30 s the rules are kept. This also holds
for a tool an OpenAI Agents handoff or a Claude server carries, and for the memory service's
own agent tools (their own risk decides unless the catalog names them). The span of each call carries
`trellis.governance.action` ([observability.md](observability.md)).

An approver answers with `agent.resume(interrupt_id, decision, ...)`
([interrupts.md](interrupts.md)):

| Decision | What happens |
|---|---|
| approve | the call runs |
| reject | the model is told the call was not run, and why when the reject carries a reason (`resume(id, "reject", answer="why", ...)`) |
| edit | the call runs with the edited arguments |
| cancel | the run ends `CANCELLED` |

Each decision is also `TOOL_CALL` feedback, from which the memory service learns approval
suggestions. It learns them per agent, from that agent's decisions, and lists and accepts them
in the agent's scope only. Governance reads them for each agent it governs calls of, at every
refresh of the catalog (at once for an agent it had not seen), and accepts each one
automatically, except for an `irreversible` tool, where a person accepts it. An accepted
suggestion is the tool's `approve_when` in the tenant's catalog. `trellis doctor --agent <id>`
lists the rules accepted for an agent; without `--agent` it lists those of the agents the key
may act as.

**Gate a tool in one place.** A framework's own approval gate pauses the run as the same
approval and takes the same decisions
([interrupts.md](interrupts.md#framework-approvals-langchains-middleware-and-openai-agents-needs_approval)).
Such gates are LangChain's `HumanInTheLoopMiddleware`, Deep Agents' `interrupt_on` and OpenAI
Agents' `needs_approval`. A tool both gate is asked once: governance counts the framework's
approval ([interrupts.md](interrupts.md#framework-approvals-langchains-middleware-and-openai-agents-needs_approval)).

**A framework's own tools** — those the framework runs itself, not the harness — are governed too, with nothing
added to the agent:
* every LangGraph tool node's calls inside a run — a `create_agent` or Deep Agents graph's, a
  Deep Agent's `task` sub-agents' (their own graphs), a hand-built graph's `ToolNode` — through
  the tool node's execution of a call, after the graph's own wrappers (installed once per
  process; outside a harness run nothing changes; `middleware()`'s `GovernTools` and `ReAct`'s
  own govern the same call once);
* an OpenAI Agents agent's `FunctionTool`s and its MCP servers' calls, on a copy of the agent and
  of every agent it hands off to or runs as a tool (`Agent.as_tool`: the tool runs the governed
  copy of its agent) — yours are not changed. Its hosted tools (file search, web search, code
  interpreter, a hosted MCP server's tools) run at the provider inside the model's step: they
  are recorded and in the catalog, but no approval can stand before them;
* Claude Code's built-ins and its MCP servers' tools, by its `PreToolUse` hook (below), and
  recorded by its `PostToolUse` hooks.

Each is of the run's tool set ([tools.md](tools.md#the-runs-tool-set)) and published to the
tenant's catalog, where an administrator's risk and `approve_when` govern it.

Each call is then decided as a harness tool's is — the catalog's risk, else the tool's declared
one (`tool.metadata["side_effects"]`, or MCP-style `annotations`), else none (it asks) —
asked when governance asks, journaled (a resume does not run it again), timed and traced. The
graph's state tools (`write_todos`, Deep Agents' file tools on its default
`StateBackend`) change only the run's own state: the catalog's risk lets them through, the
run's `before_tool` hooks decide them as every call (a `Deny` is not run, a `Rewrite` runs as
rewritten, an `Ask` asks a person), and they are not journaled. Deep Agents' file tools
on a backend outside the state (a disk, a store, a sandbox) are governed as any tool: a write
asks, a read runs.
Claude Code's built-ins go through the CLI's `PreToolUse` hook, where the harness decides them
by risk (`Read` runs; `Write` and `Bash` are announced), then Claude Code's own permission check;
what it would ask its user, a person is asked — with the rule's choices — unless the call only
reads, or is its shell (in its sandbox, or on the host unless the deployment says `deny`:
announced, never the user's), or writes a file inside the folder it works in (its `Write`,
`Edit`, `MultiEdit` there: the run's own work, as its shell's — a path that leaves the folder,
its `..` and links followed, is a person's), or reaches the network as the catalog allows
(`WebFetch`, `WebSearch`: not offered, and refused if called, until the catalog gives them a
risk or an `approve_when`).
In its default permission mode Claude Code asks before `Write` and `Edit`, so outside that
folder they ask as any write; a team that sets
`acceptEdits` or `bypassPermissions` has chosen to let them through, as Kimi lets its own
writes inside a git working tree through (ACP gives the harness no hook before them): those
are the frameworks' own permission settings, and the catalog's risk (`irreversible`, an
`approve_when`) is the way to have them asked
([frameworks/claude-agent-sdk.md](frameworks/claude-agent-sdk.md#claude-codes-built-in-tools)).

## Who decides what: where a run's commands run

The person a run is for decides each tool call (above). Where its commands run, and within
what, is the deployment's: one shared sandbox per tenant, a workspace and a uid of its own per
run, limits, no network and no secret, clean-up at the run's end and the reaper, every command
audited — and on the host, when no Docker answers, through the same isolation
layer ([sandbox.md](sandbox.md#the-shared-sandbox-one-per-tenant-isolated-per-run)). A run's
user cannot widen any of it.
