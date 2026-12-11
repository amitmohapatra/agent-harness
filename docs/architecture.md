# Architecture

First the platform — the five repositories and the services they reach — then the harness
inside: its modules, the pipeline every run goes through, the bridge every tool call goes
through, the journal, the runtime, the adapters and the LangChain middleware. How each flow
runs step by step, as sequence diagrams written from the code, is [flows.md](flows.md).

The harness is an attach layer. It owns no control flow: a framework runs the agent, and the
harness sits around one run of it — identity, the run record, memory in and out, the tools the
agent may call and who must approve them, the pause, the recording, the trace.

## The five repositories

```mermaid
flowchart TB
  subgraph process["Your service (one process, or many replicas and workers)"]
    target["Your agent<br/>LangGraph · Deep Agents · OpenAI Agents<br/>Claude Agent SDK · ReAct · a function"]
    harness["agent-harness<br/>trellis.harness"]
    target <--> harness
    subgraph sdks["the SDKs (separate distributions)"]
      memsdk["trellis.memory"]
      runsdk["trellis.runs"]
      bfsdk["bifrost_sdk"]
      contracts["trellis.contracts<br/>(records, no I/O)"]
    end
    harness --> memsdk
    harness --> runsdk
    harness --> bfsdk
    harness --> contracts
  end
  memsdk -- "HTTP /v1" --> memory[("agent-memory-service<br/>Postgres · search · models")]
  runsdk -- "HTTP /v1" --> runs[("agent-runs<br/>Postgres · ticker · webhooks")]
  bfsdk -- "OpenAI-compatible · MCP" --> gateway[("Bifrost gateway")]
  gateway --> mcp["MCP servers"]
  gateway --> providers["Model providers"]
  runs -- "keys checked against" --> memory
  memory -. "its own LLM work, billed to the agent's key" .-> gateway
  harness -- "OTLP" --> lf[("Langfuse or an OTel collector")]
  runs -- "signed webhooks" --> receiver["Your webhook receiver"]
```

| Repository | Owns | The harness uses it for |
|---|---|---|
| [agent-contracts](https://github.com/amitmohapatra/agent-contracts) | the records (`RunStart`, `RunRecord`, `Interrupt`, `InterruptResolution`, `RunEvent`, `Feedback`, `ToolCall`, `AgentError`...) and the ports; no runtime | everything it returns and every record it writes |
| [agent-memory-service](https://github.com/amitmohapatra/agent-memory-service) | memory: the context for a question, the memory tools, transcripts and tool records, documents, the tool catalog (risks, `approve_when`), feedback, grounding (`/v1/verify`), the keys (`/v1/keys/self`: who a key is) | memory push and pull, records, governance's catalog, the tenant, feedback, grounding |
| [agent-runs](https://github.com/amitmohapatra/agent-runs) | durable runs: records, the queue, leases and heartbeats, pauses with their checkpoint, the inbox, schedules and their ticker, deadlines and escalation, artifacts, the event log, signed webhooks | the run store with `RUNS_URL` (else the in-process `LocalRuns`), workers, schedules |
| [bifrost-sdk](https://github.com/amitmohapatra/bifrost-sdk) | the Bifrost gateway's client: completions, MCP listing and execution, the MCP log, prompts, the deny-all scope | MCP tools and Code Mode, `ReAct`'s and the judge's models, stored prompts and skills |
| agent-harness (this one) | Way 1 (the pipeline, the bridge, the journal, the adapters, the surfaces) and the governance, evaluation and A2A blocks | — |

The run lifecycle is agent-runs': its
[architecture](https://github.com/amitmohapatra/agent-runs/blob/main/docs/ARCHITECTURE.md) owns
every transition; [run states](#run-states) below says which ones the harness writes.

## Two ways

Trellis is used in two ways ([README](../README.md#two-ways-to-use-trellis)), and both reach the
same services through the same clients. **Way 1, wrapped:** `h.wrap(agent)`, and the harness's
pipeline calls every block around each run of the framework. **Way 2, pluggable blocks:** the
team's own code runs the framework and calls the blocks it wants itself. The blocks are the
same objects in both: the harness builds its run store on `trellis.runs.RunsClient`, its memory
calls on `trellis.memory`, and checks every tool call with the same `Governance` a team imports.

```mermaid
flowchart LR
  subgraph way1["Way 1: wrapped"]
    wrap["h.wrap(agent) · agent.run"] --> pipeline["harness pipeline<br/>(memory push · bridge · pause · records)"]
    pipeline --> fw1["your framework<br/>(called by the adapter)"]
  end
  subgraph way2["Way 2: pluggable blocks"]
    team["your code"] --> fw2["your framework<br/>(called by you)"]
  end
  subgraph blocks["the blocks"]
    memsdk["trellis.memory<br/>MemoryClient"]
    runsdk["trellis.runs<br/>RunsClient · Worker · webhooks"]
    gov["trellis.harness.governance<br/>Governance · governed"]
    evals["trellis.harness.evals<br/>evaluate · judge"]
    remote["trellis.harness.a2a<br/>remote"]
    contracts["trellis.contracts<br/>the records"]
  end
  pipeline --> memsdk
  pipeline --> runsdk
  pipeline --> gov
  pipeline --> evals
  pipeline --> remote
  team --> memsdk
  team --> runsdk
  team --> gov
  team --> evals
  team --> remote
  memsdk --> memory["Memory service"]
  gov --> memory
  evals --> memory
  runsdk --> runs["agent-runs"]
  evals --> lf["Langfuse"]
  remote --> peer["A2A agents"]
```

Every block takes and returns `trellis.contracts` records, which is why a run paused either way
is one `RunRecord` in one inbox. What only Way 1 has is the pipeline itself: the journal that
lets a resumed run repeat no side effect, the background writes with their spool, the toolbox
(MCP tools, Code Mode, tool hints), and the AG-UI and A2A servers, which serve a run through
it. The blocks' pages are [docs/blocks/](README.md#way-2-pluggable-blocks-your-framework-our-pieces).

## System context

What a process that imports `trellis` talks to. Every arrow out of the harness is one client
module (`clients/bifrost.py`, `clients/memory.py`, and `runs.py`, whose store is the agent-runs
SDK's `trellis.runs.RunsClient`) or one protocol package (`agui`, `a2a`); the OTLP exporter and
the Langfuse scores API are `telemetry.py`.

```mermaid
flowchart LR
  subgraph app["Your service (one process)"]
    target["Agent you built<br/>LangGraph · OpenAI Agents<br/>Claude Agent SDK · ReAct · function"]
    harness["trellis-harness<br/>Harness · Agent · pipeline"]
    target <--> harness
  end
  ui["Chat UI<br/>(AG-UI client)"] -- "AG-UI over SSE" --> harness
  harness <-- "A2A: serve_a2a · a2a(url)" --> peer["Remote A2A agents"]
  harness -- "MCP tools · ReAct chat" --> bifrost["Bifrost gateway"]
  target -. "the team's model client" .-> bifrost
  bifrost --> mcp["MCP servers"]
  bifrost --> models["Model providers"]
  harness -- "context · records · feedback" --> memory["Memory service"]
  harness -- "runs · queue · inbox" --> runs["agent-runs"]
  worker["Workers<br/>python -m trellis.harness.worker"] -- "claim · heartbeat" --> runs
  harness -- "traces · scores" --> otel["Langfuse or an<br/>OTel collector"]
```

| Neighbour | What the harness uses it for | Endpoints (module) |
|---|---|---|
| the model endpoint (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_AUTH`): any OpenAI-compatible one, or Bifrost (`LLM_GATEWAY=bifrost`) | every model call of a model name; with Bifrost also the MCP tools the virtual key allows, their execution, Code Mode, `ReAct`'s and the judge's model calls, the MCP log of Code Mode scripts, stored prompts, skills, the MCP clients' Agent Mode lists | `POST /mcp[/<slug>]` (`tools/list`, `tools/call`), `POST /v1/mcp/tool/execute`, `POST /v1/chat/completions`, `GET /api/mcp-logs`, `GET /api/prompt-repo/prompts`, `GET /api/skills[/...]`, `GET /api/mcp/clients` (`clients/bifrost.py`, through `bifrost-sdk`) |
| Memory service (`MEMORY_URL`, `TRELLIS_API_KEY`) | who the key is, the pushed context, the pull tools, transcripts and tool records, the tool catalog, outcomes and feedback, the grounding check, documents, the agent's model endpoint | `/v1/keys/self`, `/v1/context`, `/v1/agent-tools`, `/v1/messages`, `/v1/tools/invocations`, `/v1/tools`, `/v1/tools/catalog`, `/v1/feedback`, `/v1/verify`, `/v1/documents`, `/v1/agents/model-key` (`clients/memory.py`, the catalog in `governance/catalog.py`, `/v1/verify` in `evals.grounding_score`, through `trellis-memory`) |
| agent-runs (`RUNS_URL`, `TRELLIS_API_KEY`) | run records, the worker queue and leases, pauses with their checkpoint, the inbox, schedules, `ask` artifacts, the event log | `/v1/runs`, `/v1/runs/claim`, `/v1/runs/{id}/heartbeat`, `/pause`, `/resume`, `/finish`, `/release`, `/artifacts`, `/events`, `/v1/artifacts/{id}`, `/v1/schedules` (`runs.py`, `runlog.py`, through `trellis.runs.RunsClient`) |
| Chat UI | runs and their events, resumes, reconnects, cancels, large interrupt payloads | `serve_chat`: `POST {path}/run`, `GET {path}/runs/{id}/events`, `POST {path}/runs/{id}/cancel`, `GET {path}/runs/{id}/artifacts/{artifact_id}`, `GET {path}/runs/{id}/files/{name}` (`agui`) |
| Remote A2A agents | callers of this agent, and agents this agent calls | `serve_a2a`: the card and JSON-RPC at `url`; `a2a(url)` (`RemoteAgent`): `SendStreamingMessage`, `CancelTask` (`a2a`) |
| Langfuse (`LANGFUSE_*`) / an OTel collector (`OTEL_EXPORTER_OTLP_*`) | traces; grounding, feedback and evaluation scores; evaluation datasets and dataset runs | OTLP/HTTP `<endpoint>/v1/traces`, `POST /api/public/scores`, `GET /api/public/v2/datasets/{name}`, `GET /api/public/dataset-items`, `POST /api/public/dataset-run-items` (`telemetry.Langfuse`) |

Unset variables remove a box: no `LLM_BASE_URL` sends model names to each provider's own SDK,
a route other than `bifrost` means no gateway MCP tools, stored prompts or skills,
no `MEMORY_URL` means no memory, no `RUNS_URL` keeps runs, the queue and schedules in this
process (`runs.LocalRuns`), no `OTEL_EXPORTER_OTLP_ENDPOINT` (nor Langfuse keys) means no
export ([configuration.md](configuration.md)).

## Modules

```
src/trellis/
  __init__.py          the public API (lazy; extends __path__ for trellis.contracts / .memory / .runs)
  testing/             Reviewer, Decide, ANY: scripted answers to a run's questions (tests)
  harness/
    harness.py         Harness: the blocks given (runs, memory, gateway, governance), the rest built
                       from the settings; writes, evaluation services; the key (tenant, kept fresh);
                       governance per tenant; wrap / tools / worker / inbox / feedback /
                       add_document / evaluate / prompt
    agent.py           Agent: run, stream, start, execute (a claimed run), resume, cancel, events,
                       schedule, serve_*; RunHandle; memory push and records
    pipeline.py        one attempt of one run, from its record: the fixed pipeline below
    stopping.py        the one owner of stopping an attempt, and of "the run store ended it
                       while this process worked on it"
    children.py        the one cascade that ends a run's children when the run ends
    holding.py         the runs this process executes, held in the run store (a heartbeat), so
                       a process that dies leaves runs the store ends
    line.py            a conversation's line: its runs answered one at a time, in arrival order,
                       on whichever process each arrives (ADR 0005)
    conversation.py    a conversation across runs: its earlier turns, a message sent while it
                       is busy, the id each message keeps
    history.py         who owns a conversation's history across runs: one policy for every adapter
    background.py      background tasks with no server to host: a sub-agent's run that goes on
                       after its turn replied, its outcome brought back to the chat
    task_tools.py      the five background-task tools in one table, governed one way
    admission.py       how many child runs a run has working at once; its live task tree
    budget.py          a run's budget (tokens, dollars, tool calls), kept in its journal
    accounting.py      every LangChain chat model call of a run: budget, stall watch, cut replies
    schedules.py       schedules a user sets in chat: four built-in tools on agent-runs' schedules
    frontend.py        what a run's front end gives it (AG-UI tools, context, state), kept with the run
    files.py           the files a run makes for its user, in one store on fsspec
    snapshots.py       tool results as snapshots: what a value was when it was fetched
    credentials.py     credentials for the tools the harness calls out to, per run
    outbound.py        the check every URL the harness is given to reach out to passes
    host.py            shell commands on this machine: allowed, denied, isolated
    gateways.py        where a model name is served: one route strategy, one adapter per route
    provider_tools.py  a provider's own tools in ReAct (web search, web fetch, code execution)
    plan_mode.py       plan mode for ReAct: read-only exploration, an approved plan, then the work
    skills_openai.py   skills into the OpenAI Agents SDK's own Skills capability
    bounded.py         bounded containers for the harness's own client-side state
    removed.py         arguments the public API no longer takes, refused by name
    doctor.py          trellis doctor: the effective settings and where each came from
    bridges/           native slots, the platform's services behind them: helpers (the runs a
                       framework's own sub-agents get; helping()), live, claude_live, acp_live
                       (kept sessions), async_tasks and background_tasks (Deep Agents' and the
                       harness's background work), resumed (what a resumed call is answered),
                       session, store, rewind, claude
    runtime.py         Runtime (trellis.current()): ask, approve, the pause, interrupt ids,
                       progress checkpoints, tools.call
    asking.py          Question: what ask, an approval and a graph's interrupt() build (Way 2 too)
    journal.py         what a re-run needs: answers and tool outputs keyed by content; the
                       checkpoint, saved as segments (what changed); sub-agents' journals
    features.py        without=: the features a run or an agent turns off (Feature)
    compat.py          the framework versions this release was tested with; the wrap-time warning
    hooks/             Hooks and how they chain; openai_agents: the RunHooks that watch model calls
    middleware.py      LangChain v1 middleware: HarnessTools, GovernTools, ModelHooks, step_limit,
                       StallGuard, ReadTools, FitWindow;
                       RunCheckpointer (every checkpoint of the run, delta channels' history beside the latest)
    react.py           ReAct(...): create_agent (create_deep_agent on demand) with middleware()
    automatic.py       what a long task is offered (planning, scratch tools), the budget's stop
    subagents.py       a wrapped agent in tools=[...]: a tool, each call a child run
    sandbox/           sandbox(): the run's own sandbox as three tools (base: the provider
                       interface; docker: DockerSandbox)
    prompts.py         prompt sources (code, PROMPTS_DIR, Langfuse, the gateway), pinned per run
    skills.py          skill sources (code, SKILLS_DIR, the gateway), progressive disclosure
    repository.py      what prompt and skill sources share: lookup order, pins, the last good copy
    events.py          a run's RunEvent stream (built only when someone listens)
    runlog.py          a run's events into agent-runs' event log (RUNS_URL), read back from any replica
    writes.py          background writes: retries, backpressure, the spool, auto-drain
    fresh.py           a value read from a service, kept for a TTL, the last one through outages
    identity.py        tenant / user / thread / agent / run → memory scope, contracts context
    result.py          Result
    evals.py           evaluation, usable without Harness: EvalServices, evaluate, judge, the
                       evaluators (grounding, exact_match, contains, called, tool_sequence, llm_judge)
    settings.py        the environment
    telemetry.py       OTel GenAI spans, trace ids per run, counters; OTLP export; Langfuse client
    redaction.py       credentials masked in traces
    logs.py            JSON log lines (the worker CLI's, or the application's own)
    testing.py         Reviewer and Decide (trellis.testing)
    runs.py            RunStore (the part of trellis.runs.RunsClient the harness calls) and
                       LocalRuns (the same store in process, when RUNS_URL is unset)
    worker/            Worker: trellis.runs.Worker running wrapped agents; __main__: the CLI
    adapters/          detect(target) and one adapter per framework (base: the Adapter
                       protocol and its defaults, Keeps; langgraph, openai_agents with its
                       SDK subclasses in openai_sdk, claude, acp, function)
    governance/        the run / announce / ask decision, usable without Harness: decision,
                       catalog (the rules, kept fresh, failing closed, publishing), Governance, governed
    tools/             base (Tool, execute), sources (tool, a2a, openapi), toolbox (MCP tools,
                       Code Mode, publishing), bridge (every call), convert/ (one module per format)
    clients/           bifrost, memory: the only modules that call those services
    agui/              serve_chat: mount, the Hub (buffered events), translate, sse
    a2a/               A2A both ways: client (remote, RemoteAgent), server (serve_a2a), executor,
                       tasks, identity, push, translate
```

Each service has exactly one client module; nothing else in the harness calls it (agent-runs'
is the SDK's `RunsClient`, which `runs.py` types as the `RunStore`) — except the tool catalog,
which `governance/catalog.py` reads and writes through the memory SDK itself, and the grounding
check, which `evals.grounding_score` asks through the memory SDK, so governance and evaluation
work without a `Harness`. The core imports no framework: an adapter imports its framework the
first time a target of its type is wrapped, and `tests/contract` checks that `import trellis`
and `Harness()` load none — and that what the clients send, and what the test doubles of the
memory service and agent-runs answer, match those services' committed OpenAPI documents.

### Components

How the modules depend on each other (an arrow reads "uses"). The adapters and the tool
converters are the only modules that import a framework; `agui` and `a2a` are the only ones
that import FastAPI or the A2A SDK.

```mermaid
flowchart TB
  api["trellis (public API, lazy)"] --> harness["harness.Harness"]
  cli["trellis.harness.worker (CLI)"] --> harness
  harness --> agent["agent.Agent · RunHandle"]
  harness --> workerm["worker.Worker"]
  harness --> writes["writes.Writes"]
  harness --> telemetry["telemetry<br/>(spans, counters, Langfuse)"]
  harness --> evals["evals<br/>(EvalServices · evaluate · judge)"]
  agent --> evals
  evals --> pipeline
  workerm --> agent
  workerm --> sdk
  agent --> pipeline["pipeline.attempt"]
  agent --> agui["agui<br/>(mount · Hub · translate · sse)"]
  agent --> a2aserver["a2a.server<br/>(mount · RunExecutor · tasks · push)"]
  agui --> pipeline
  a2aserver --> pipeline
  pipeline --> runtime["runtime.Runtime · ask"]
  pipeline --> journal["journal.Journal · Replay"]
  pipeline --> events["events.RunEvents · runlog"]
  pipeline --> adapters
  subgraph adapters["adapters (detect)"]
    langgraph["LangGraphAdapter"]
    openai["OpenAIAgentsAdapter"]
    claude["ClaudeAdapter"]
    function["FunctionAdapter"]
  end
  adapters --> convert["tools.convert<br/>(langchain · openai_agents · claude)"]
  adapters -. "a ReAct, a create_agent graph" .-> middleware["middleware<br/>(HarnessTools · ModelHooks · ...)"]
  middleware --> bridge
  convert --> bridge["tools.bridge.call"]
  runtime --> bridge
  bridge --> governance["governance.Governance<br/>(check · the catalog)"]
  bridge --> journal
  bridge --> hooks["hooks.Chain"]
  agent --> toolbox["tools.toolbox.Toolbox"]
  toolbox --> governance
  toolbox --> sources["tools.sources<br/>(tool · mcp · a2a · openapi · sandbox · skills · agents)"]
  sources --> a2aclient["a2a.client<br/>(remote · RemoteAgent)"]
  subgraph clients["clients (one per service)"]
    bifrost["bifrost.Gateway"]
    memory["memory.Memory · RunMemory"]
  end
  runs["runs.RunStore<br/>(RunsClient · LocalRuns)"]
  sdk["trellis.runs (SDK)<br/>RunsClient · Worker · webhooks"]
  toolbox --> bifrost
  agent --> memory
  pipeline --> runs
  harness --> clients
  runs --> sdk
  telemetry --> redaction["redaction.Redactor"]
  pipeline --> telemetry
  bridge --> telemetry
```

## The pipeline

Every attempt of every run goes through `pipeline.attempt`, from the run's record — however it
started: `agent.run`/`stream`, a resume, `agent.execute(job)` (any worker), a sub-agent's call,
`serve_chat`, `serve_a2a`, `h.evaluate` — so its time limit, version, `without=` and
`framework_options=` apply everywhere; the run hooks (`on_run_start`, `on_run_end`,
`on_error`) fire around it.

```mermaid
flowchart LR
  A[identity<br/>tenant from the key] --> B[run record<br/>agent-runs or in process]
  B --> C[toolbox<br/>local + MCP + memory pull<br/>minus without=]
  C --> D[memory push<br/>/v1/context + tool hints]
  D --> E[adapter<br/>prepare · invoke/stream · extract]
  E -->|paused| F[record PAUSED<br/>interrupt + journal as checkpoint]
  E -->|ended| G[record SUCCESS / ERROR / TIMEOUT]
  G --> H[background writes: transcript,<br/>system outcome, the grounding check,<br/>sampled judges]
```

A memory service that is down degrades a run, it never fails it: a failed context read is a
`warning` event; the memory tools that cannot be listed are left out (a `warning` event); a
catalog that cannot be read makes every tool that does more than read ask; who
`TRELLIS_API_KEY` is stays what it was last read (`fresh.Fresh`). Only a key the service refuses,
or one it could never be asked about, is a `ConfigurationError`. Writes to agent-runs are
awaited (a pause that was not recorded cannot be resumed) and retried; writes to the memory
service are queued. The whole run, step by step: [flows.md](flows.md#a-run).

## The bridge

Every tool call, whoever makes it — a framework through its converted tool, `HarnessTools` in a
LangChain graph, `agent.tools.call` in a function — goes through `tools/bridge.call`:

```mermaid
flowchart TB
  call["a tool call<br/>(tool, args, call id)"] --> off{"a feature the run<br/>is without=?"}
  off -- yes --> refused["refused: an error the model reads"]
  off -- no --> replay{"in the journal?<br/>(same tool + args, n-th time)"}
  replay -- yes --> recorded["its recorded output<br/>(nothing runs)"]
  replay -- no --> hooks["before_tool hooks<br/>Deny · Rewrite · Ask (journaled)"]
  hooks -- Deny --> denied["denied: the reason the model reads"]
  hooks --> gov["Governance.check(tool, args)<br/>risk, catalog rule, approve_when"]
  gov -- ask --> pause["Runtime.approve → the run pauses<br/>(an approved resume comes back here)"]
  gov -- announce --> notice["tool_notice event"] --> exec
  gov -- run --> exec["tools.base.execute<br/>timeout · read retries · idempotency key<br/>execute_tool span · TOOL_CALL_* events"]
  pause -. "resume: approve / edit" .-> exec
  exec --> after["after_tool hooks"]
  after --> journal["journaled · counted<br/>progress checkpoint after a write (workers)"]
  journal --> record["memory: /v1/tools/invocations<br/>(background, records on)"]
```

1. **replay** — the journal already has this call (same tool, same arguments, n-th time): its
   recorded output is returned and nothing runs; a tool of a feature the run is `without=` is
   refused;
2. **hooks** — the run's `before_tool` hooks may deny the call, rewrite its arguments or ask a
   person; their decision is journaled with the call's occurrence ([hooks.md](hooks.md));
3. **governance** — `Harness.governance(tenant).check(tool, args, side_effects=...)`, by the
   tool's name, as the catalog says at the time of the call: `read` runs, `write` runs and is
   announced (`tool_notice` event), `irreversible` asks for approval; the catalog's
   `approve_when` replaces that ([governance.md](governance.md));
4. **execution** — `tools.base.execute`, the one executor `governed` uses too (the tool's
   timeout within the run's, retries of reads, an unknown outcome for a write out of time), in
   an `execute_tool` span; a failure is an error result the model reads, a pause propagates;
   the `after_tool` hooks may change the outcome;
5. **record** — journaled (the tool is then offered for the rest of the run), counted, and with
   memory writes on sent to the memory service's tool records in the background.

A tool called outside a harness run is refused. What the model is *offered* (every tool but one held
back at its stall) is `Runtime.offers`; each adapter offers it as far as its framework allows
(`Adapter.narrows`: per turn, per run, or none).

### Tools and governance

The toolbox (`tools/toolbox.py`, one `Toolbox` per agent and tenant) keeps the definitions — the
local sources and every MCP tool the virtual key allows — fresh: listed again after
`Settings.tools_ttl` (300), and at the next run where a source says its tools changed (MCP's
`tools/list_changed`) or a call's unknown-tool or bad-arguments error suggests it, one listing
at a time,
so a tool a source gained is offered from the agent's next run, on every adapter that is given
the harness's tools at each run; a graph built with its tools keeps those it was built with.
A conversation's kept Claude Code or Kimi Code process lists what it listed as it started, so
the turn after a change is served by a new one, resuming the session, unless work goes on in
its background (then the first turn after that work). A new listing is published to the catalog
through governance, in the background. Code Mode is chosen for the Code Mode servers whose
tools all only read as governance says now, when there are enough of them
(`CODE_MODE_MIN_SERVERS` 3 or `CODE_MODE_MIN_TOOLS` 20); its meta-tools are offered under the
harness's names, so the gateway returns every call to the bridge. Each new set of names is
checked for what makes tools hard to choose among (`tools/lint.py`: descriptions, parameters,
names, look-alikes, how many), each finding a logged warning. A tool its client lists in
`tools_to_auto_execute` is left out ([gateway.md](gateway.md)).

Governance (`governance/`, one `Governance` per tenant) is the only place a call's action is
decided. It reads the catalog's word on each tool (`risk`, `approve_when`) again after
`GOVERNANCE_TTL_SECONDS` (30) with the last answer's `ETag`, so an administrator's new rule
reaches running agents within half a minute. A catalog that cannot be read leaves each tool
its own risk, except that every tool that does more than read asks (`catalog.CATALOG_UNREAD`)
until it can (rules read in the last 300 s still stand). Governance never sees the run: the
same `Governance` checks the tools of code that does not use `h.wrap`.

## The journal and the runtime

`Runtime` (`runtime.py`) is the run as code inside it sees it (`trellis.current()`): its
identity, its time left, its tools, its memory scope, and the one way to pause, `ask` (built as
a `Question`, `asking.py`, which an approval, a result from outside the run and a graph's own
`interrupt(value)` use too). Its interrupt's id is `<run_id>.<attempt>.<n>`: it names its run,
so `resume` needs nothing else.

```mermaid
flowchart LR
  subgraph attempt1["attempt 1"]
    a1["tool calls run<br/>(outputs journaled)"] --> q1["ask / approval<br/>→ Paused"]
  end
  q1 --> pause["runs.pause(interrupt,<br/>checkpoint = journal)"]
  pause --> waits[("agent-runs:<br/>PAUSED, the checkpoint")]
  waits --> resume["runs.resume(resolution)<br/>→ RUNNING or QUEUED"]
  resume --> read["attempt 2 reads the checkpoint<br/>+ last_resolution"]
  subgraph attempt2["attempt 2"]
    read --> r1["the same calls → their recorded outputs"]
    r1 --> r2["the same question → its answer"]
    r2 --> r3["new calls run"]
  end
```

The journal (`journal.py`) is the run's checkpoint: the answers given and the tool calls made,
keyed by content (the question; the tool and its arguments) and consumed in order, plus a
`ReAct`'s graph checkpoint (`RunCheckpointer`), a Claude session id and the sub-agents' journals.
A worker saves it as progress on a heartbeat after every call with side effects (a worker that
dies repeats none of them), `runs.pause` stores it with the pause, and the attempt that resumes
the run — in this process or in a worker elsewhere — files `last_resolution` under the pending
question and replays the rest. The journal is saved in segments (each save what changed), and
the checkpoint is `{"trellis_segments": [PayloadRef, ...]}`.

How a run continues: a LangGraph graph with a checkpointer resumes in place (`ask` *is*
`interrupt`, the resume `Command(resume=...)`); a Claude session is resumed and the journal
answers the paused call; everything else re-runs from its input against the journal
([flows.md](flows.md#a-pause-an-approval-and-a-resume)). A run started in process (`run`/`stream`)
continues in the process that resumes it; a run that came from the queue (`start`, a schedule)
goes back to it and a worker continues it.

## The adapters

Four functions per framework, and one check (`adapters/base.py`); `detect(target)` picks the
adapter from the target's type, before anything is imported.

```mermaid
flowchart LR
  target["target"] --> detect{"detect(target)<br/>by its type's module"}
  detect -->|"langgraph.* Pregel<br/>(create_agent, Deep Agents, ReAct)"| lg["LangGraphAdapter<br/>tools: the graph's own, governed<br/>tools offered: per call (create_agent, Deep Agents)"]
  detect -->|"agents.Agent"| oa["OpenAIAgentsAdapter<br/>tools: added to a copy per run<br/>tools offered: per turn"]
  detect -->|"ClaudeAgentOptions"| cl["ClaudeAdapter<br/>tools: the trellis MCP server<br/>tools offered: per run"]
  detect -->|"async (input, agent)"| fn["FunctionAdapter<br/>tools: agent.tools.call"]
  lg & oa & cl & fn --> contract["prepare_input · invoke / stream ·<br/>extract · resume_input · check_options"]
```

* `prepare_input(target, input, context)` — the framework's input, the memory context as a
  system message (or a `UserPromptSubmit` hook for Claude);
* `invoke(target, native_input, run)` / `stream(...)` — run it; the stream yields text deltas
  and finally `Output(value)`;
* `extract(target, output)` — the answer, the assistant transcript, and a pause the framework
  reported itself (LangGraph's `interrupt`, an OpenAI Agents `needs_approval`);
* `resume_input(target, native_input, pending, resolution)` — what continues a pause:
  `Command(resume=...)` for a checkpointed graph, the SDK's `RunState` for its approvals,
  otherwise the original input (a re-run);
* `check_options(options)` — refuses `framework_options=` its run call cannot take, at wrap and
  call time ([configuration.md](configuration.md#the-frameworks-own-run-options)).

| Target | Stream | Pause / resume | Harness tools | Tools offered as the run offers | Memory push |
|---|---|---|---|---|---|
| LangGraph graph, Deep Agents | text deltas and tool events | native `interrupt` / `Command(resume=)` with a checkpointer; re-run against the journal without; `HumanInTheLoopMiddleware` / `interrupt_on` pauses are approvals answered with the harness's decisions | the graph's own, governed as it runs them; the harness's per model call for a `create_agent` / Deep Agents graph with a tool node (`HarnessTools()`, or one more handler in the copy the harness runs), answered in its tool node; a hand-built graph binds them (`h.harness_tools()`) | per model call for a `create_agent` / Deep Agents graph (one more `awrap_model_call` handler in the copy the harness runs, or `HarnessTools`); a hand-built `StateGraph`: no (its code binds the tools) | a `create_agent` / Deep Agents graph: with the question on each model call, after the history, never stored in its checkpoint; a hand-built graph: a leading system message, one per checkpointed thread |
| `ReAct` (a `create_agent` graph — `create_deep_agent` on demand — with `middleware()`) | text deltas and tool events | the graph's checkpoint kept in the run: the resume continues it (no repeated model call) | per model call (`HarnessTools`) | per model call | with the turn's question, after the history a prompt cache keeps |
| OpenAI Agents `Agent` | text deltas and tool events | `ask` → re-run against the journal; the SDK's own `needs_approval` → its `RunState` approved or rejected and continued | added to a copy per run | per turn (`FunctionTool.is_enabled`) | with the turn's question; with a `session` of yours, after the instructions on each model call |
| Claude Agent SDK `ClaudeAgentOptions` | assistant text blocks and tool events | `ask` → the CLI is stopped; the resume continues its session (built-ins not run again), the journal answering | in-process MCP server `trellis` (`mcp__trellis__*`); built-ins governed through a `PreToolUse` hook | per run | a `UserPromptSubmit` hook |
| async function `(input, agent)` | tool events | re-run against the journal | `agent.tools.call(...)` | n/a | `agent.context` (and a leading system message for a message list) |

A framework installed outside the range this release was tested with is said once when its
first target is wrapped (`compat.check`, [versioning.md](versioning.md)). The framework's own
entry point (`graph.ainvoke`, `Runner.run`, `query`) is not intercepted: call
`agent.run`/`stream`/`resume`. One page per framework: [frameworks/](README.md#which-target).

## The middleware

`ReAct(...)` is a Deep Agents `create_deep_agent` graph with the harness's `middleware()` — its
Deep Agents machinery held until the run shows a long task, or offered from the first step when
a Deep Agents capability is asked for (`backend=`, a sub-agent of
its own, `memory_files=`, `permissions=`) — (`react.py`); any `create_agent` or Deep
Agents graph may take `middleware()` too. The stack `ReAct` builds on Deep Agents, in order — each `wrap_model_call` wraps the ones after it, so the first is
outermost; Deep Agents' own first, then the harness's (Deep Agents' summarization placed after
what sets the tools, so it counts what is sent), then Deep Agents' tail:

```mermaid
flowchart TB
  subgraph stack["ReAct's middleware, outermost first"]
    fs["FilesystemMiddleware · Deep Agents<br/>file tools on the backend, large results saved as files"]
    sa["SubAgentMiddleware · Deep Agents<br/>the task tool: sub-agents, the general-purpose helper"]
    pt["PatchToolCallsMiddleware · Deep Agents<br/>(before the agent) unanswered calls answered"]
    pl["TodoListMiddleware, LongTaskTools · harness<br/>planning and the scratch tools on a long task"]
    ht["HarnessTools, GovernTools · harness<br/>the run's tools per call; every call governed"]
    sg["StallGuard, Budgeted · harness; ModelCallLimitMiddleware · LangChain<br/>max_repeats, max_steps, the budget's stop"]
    ce["ContextEditingMiddleware · LangChain<br/>older results cleared past half the window"]
    su["summarization · Deep Agents<br/>older turns summarized near the window's end"]
    rt["ReadTools · harness<br/>read_file offered once needed"]
    yours["yours: middleware=[...]<br/>(HumanInTheLoopMiddleware, PII, a tool selector...)"]
    mh["ModelHooks · harness<br/>chat span, call_timeout, on_error,<br/>pinned prompt, unparsable calls answered"]
    tail["Deep Agents' tail<br/>prompt caching, memory files, unsupported content"]
  end
  fs --> sa --> pt --> pl --> ht --> sg --> ce --> su --> rt --> yours --> mh --> tail --> model(["the model"])
```

One model step through it, and the tool calls it makes, is in
[flows.md](flows.md#react-one-model-step-through-the-middleware); what each piece does and how
to add or replace one is [frameworks/react.md](frameworks/react.md#the-middleware). The loop
has no tool-choice rule of its own
([frameworks/react.md](frameworks/react.md#tool-choice), [ADR 0002](adr/0002-tool-choice.md)).

## Run states

The run record's status (contracts `RunStatus`); agent-runs owns the transitions (its
[lifecycle](https://github.com/amitmohapatra/agent-runs/blob/main/docs/ARCHITECTURE.md)). The
harness writes `QUEUED`, `RUNNING`, `PAUSED`, `SUCCESS`, `ERROR`, `TIMEOUT` and `CANCELLED`.
agent-runs moves the rest: a lapsed lease back to `QUEUED` after a backoff (or to `ERROR` at the
fifth lapse), a queued run that ended `ERROR` with a retryable error back to `QUEUED` (at most 3
times), a released run back to `QUEUED` at once, a cancel of a queued or paused run to
`CANCELLED`, a run past its working-time limit or its deadline to `TIMEOUT`, and a paused run
past its interrupt's deadline to `escalate_to` (once) or to `TIMEOUT`. `PARTIAL` and `REJECTED`
are valid endings of the contract that the harness never writes.

```mermaid
stateDiagram-v2
  [*] --> QUEUED: agent.start, a schedule fires
  [*] --> RUNNING: agent.run, stream, serve_chat, serve_a2a
  QUEUED --> RUNNING: a worker claims it (lease)
  QUEUED --> CANCELLED: agent.cancel before a claim
  RUNNING --> PAUSED: ask or an approval (interrupt + journal)
  RUNNING --> QUEUED: lease lapsed or released, a retryable error (next attempt)
  RUNNING --> SUCCESS: answered
  RUNNING --> ERROR: the agent failed, or the lease lapsed on every attempt
  RUNNING --> TIMEOUT: out of its working time, past its deadline
  RUNNING --> CANCELLED: agent.cancel, stream closed, lease lost
  PAUSED --> RUNNING: resume (started in process)
  PAUSED --> QUEUED: resume (came from the queue)
  PAUSED --> CANCELLED: resume with cancel, agent.cancel, A2A cancel
  PAUSED --> PAUSED: deadline passed, escalated to escalate_to
  PAUSED --> TIMEOUT: deadline passed, nobody to escalate to
  SUCCESS --> [*]
  ERROR --> [*]
  CANCELLED --> [*]
  TIMEOUT --> [*]
```

Every attempt (each `RUNNING` stretch) is one `invoke_agent` span in the run's one trace.

## Background writes

`writes.Writes`: a bounded queue (`MAX_PENDING` 10 000) drained by `WRITERS` (4) tasks. A
write whose failure may pass is tried again (`WRITE_ATTEMPTS` 6: one more than the failed calls that open the memory client's circuit;
full-jitter backoff), and one
the memory client's open circuit refused waits its cool-down, spending no attempt; a full
queue makes the writer wait (`SUBMIT_WAIT_SECONDS` 5) instead of dropping the write. A write
given up is logged, counted and emitted as a `warning` event to the run's listeners — or, with
`TRELLIS_SPOOL_DIR`, appended to a JSONL spool that the next process replays. When the event
loop shuts down it cancels the workers, and a cancelled worker finishes the queue first, within
`DRAIN_SECONDS` (10); what is left is spooled or counted lost (`trellis.writes.undelivered`).
`await h.aclose()` drains explicitly. The guarantee is in
[memory.md](memory.md#background-writes-what-is-guaranteed).

## Evaluation

`evals.py` is a block usable with or without `Harness`: an evaluator is any
`async (EvalCase) -> EvalScore | None`; the built-ins are `grounding()`, `exact_match()`,
`contains()`, `called()`, `tool_sequence()`, `tool_coverage()` (each item's `needed_tools`,
a run paused for approval scored too) and `llm_judge(criteria)`. What they reach is an
`EvalServices`: Langfuse, and the judge's gateway and model — the deployment's (the
gateway's judge alias, through `TRELLIS_JUDGE_VIRTUAL_KEY`), unless a judge names its own model
(`llm_judge(model=)`); the virtual key is always the deployment's. `evaluate(target,
dataset, judges, ...)` runs a wrapped `Agent` through the pipeline (`h.evaluate` delegates to it) or calls any
`async (input) -> answer`; `judge(case, judges, services=)` scores one case on-line, and is what
a wrapped agent's online judges run ([evaluation.md](evaluation.md),
[flows.md](flows.md#evaluation-offline-and-online)).

## Telemetry

The OTel API only: an `invoke_agent` span per attempt in a trace whose id derives from the run
id (every attempt, score and piece of feedback of a run in one trace), `execute_tool`, `chat`
(the model calls of a graph built with `ModelHooks`, a `ReAct`'s included) and `retrieve
memory` spans with GenAI attributes and Langfuse's trace attributes, `score` spans; counters
`trellis.runs`, `trellis.tool_calls`, `trellis.writes.failed`. Attributes pass the redactor
(credentials masked) and are built only for a recording span; the event stream and the memory
service's records carry values as they are, and what a user is shown passes `on_output`.
`OTEL_EXPORTER_OTLP_ENDPOINT` installs an SDK provider with one OTLP exporter unless the
application installed one ([observability.md](observability.md)).
