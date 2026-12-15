# Tools

## The toolbox

An agent's tools, per agent and tenant, in `tools/toolbox.py` — their definitions listed again
after `TRELLIS_TOOLS_TTL` (`Settings.tools_ttl`, 300 s by default); while a listing fails (the
gateway is down), the last good one stands and is listed again after `TRELLIS_TOOLS_RETRY` (30 s).
Sooner, at the next run, where a source says its tools changed or a call suggests they did:

* an MCP server reached with `mcp(...)` that sends `notifications/tools/list_changed` — on a
  handshake-era connection through the SDK's message handler, on a 2026-07-28 one on a
  `subscriptions/listen` stream held beside the connection (a stream, not polling; a server
  that serves none is not listened to);
* a call that server answers with an unknown tool or arguments that no longer fit (the
  protocol's invalid-params error, or the MCP SDK's "Unknown tool" / "Input validation error"):
  the model reads the error, the call is not made again, and the source is listed again at the
  next run — at most once every `fresh.SUSPECT_SECONDS` (30), however many such calls;
* an OpenAPI app's call answered `400`, `404`, `405` or `422`, the same way.

A source that does neither is seen to change within the TTL, not at once: within it, a tool it
removed is still offered (its call is the server's error), a tool it made destructive is
governed by its old side effects, and arguments are checked against its old schema. A
deployment that needs a change seen at once sets a short `TRELLIS_TOOLS_TTL`. Two sources
listing one tool name (an OpenAPI tool is named by its unprefixed `operationId`) stop the agent
at its first listing (a `ConfigurationError`); found by a later listing, the last listing stands
and one warning names the tool and both sources, until one is renamed. An OpenAPI document
that names another server is followed at its next listing: the app's calls, and its
`headers=`, go there, said in a warning. Whether a call runs, is announced or asks is not the tools':
[governance](governance.md) decides it at each call, from the side effects below and the tool
catalog.

| Where from | Tools | Side effects |
|---|---|---|
| **MCP** — automatic, with a gateway | every tool the agent's Bifrost virtual key allows (the gateway's own MCP listing, asked with the key), named `<server>-<tool>`, executed through the gateway, each request waiting what is left of the run's time and saying who the run is for; a tool the gateway would run itself (`tools_to_auto_execute`) is left out ([gateway.md](gateway.md)); `without={"mcp"}` is no MCP tool at all | the server's annotations, with the protocol's defaults: `readOnlyHint` → read; else irreversible (a person approves each call) unless it says `destructiveHint: false` → write; a tool with no annotations at all says nothing, so it has no risk of its own and asks — allow once, for this conversation, always (with memory), deny — as a function without `side_effects` does ([governance.md](governance.md#one-rule-every-adapter-and-every-way-a-tool-arrives)); `idempotentHint` makes it idempotent (retried like a read). A server you do not own that says nothing: give its tools their risk in the catalog ([governance.md](governance.md#a-tool-that-does-not-say-what-it-does)) |
| `mcp(target, *, name=None, call_timeout=120, headers=None)` | an MCP server's tools, named `<server>-<tool>` (`name=`, else the name the server gives itself): `mcp("https://host/mcp")` a server over HTTP (`headers=` for its auth), `mcp(stdio("npx", "@mcp/files"))` a local server the harness starts (`stdio(command, *args, env=None, cwd=None)`). A server of your own is reached with the official MCP SDK (the `mcp` extra): one connection per server, kept, opened again after it breaks; a server reached both directly and through the gateway is an error (one path per server). Every call goes through the bridge like any other tool: governance, the journal, retries of reads, paging, the run's records. A server that asks the person in the middle of a call ([MCP elicitation](#a-server-that-asks-mcp-elicitation)) pauses the run as `ask` does; a server's resources are read with one tool, `<server>-read_resource` ([MCP resources](#a-servers-resources-mcp-resources)). Code Mode is for the gateway's servers | the server's annotations, as above |
| `tool(fn, side_effects=...)`, `@tool(side_effects=...)`, or a bare function in `tools=[...]` | one; schema from the signature (pydantic validates the model's arguments), each parameter described by the docstring's `Args:` (or `:param x:`) unless `Annotated[..., Field(description=...)]` says; description from the docstring without its sections (`Args:`, `Returns:`, `Raises:`...), every other paragraph kept — a "use it when / not when" paragraph reaches the model; `call_timeout=` seconds per call (600 by default, `FUNCTION_TIMEOUT_SECONDS`; `None` for no limit; a sync function runs in a worker thread); `idempotent=True` when a call repeated with its idempotency key has its effect once (retried like a read, run again after a crash); a result that comes from outside the run is an `ask` in the function ([interrupts.md](interrupts.md#results-from-outside-ask-in-the-tool)) | `side_effects=`: `"read"`, `"write"` or `"irreversible"` — say it: a tool that does not (`@tool` alone, `tool(fn)`, a bare function) is not refused, but a person approves each of its calls, and the toolbox names it once in a warning |
| `a2a(url, *, name=None, call_timeout=120)` | one: the remote agent, `{"message": string}` in, its answer out; at most `call_timeout` seconds per exchange | `"write"` |
| a wrapped agent, in a `ReAct`'s `subagents=[...]` | one, named after the agent's id: `{"message": string}` in, its answer out — each call a child run of it ([subagents.md](subagents.md)) | `"read"` when every tool it declares only reads (and none escapes the harness), else `"write"` |
| `openapi(spec, *, only=None, base_url=None, headers=None, call_timeout=120)` | one per `operationId`; path and query parameters and a JSON `body` flattened into one argument object; at most `call_timeout` seconds per operation | by method: GET/HEAD/OPTIONS read, POST/PUT/PATCH write, DELETE irreversible |
| `sandbox(provider=None, *, image=None, spec=None, call_timeout=120)` | `sandbox_exec`, `sandbox_read` and `sandbox_write`, in a sandbox of the run's own (Docker, or the provider given), made at its first call and deleted at its end ([sandbox.md](sandbox.md)) | `sandbox_exec` and `sandbox_write` (idempotent) `"write"`, `sandbox_read` `"read"` |
| your framework's own tools (a graph's, an OpenAI Agents agent's, Claude's built-ins and in-process servers) | the framework runs them; every call is governed as it makes it, published to the catalog, journaled and recorded | the catalog's risk, else what the tool says (a LangChain tool's `metadata["side_effects"]`, an MCP server's annotations, the harness's word on a built-in); one that says nothing asks a person at each call ([governance.md](governance.md#a-tool-that-does-not-say-what-it-does)) |
| the memory service (memory on) | its agent tools (see [memory.md](memory.md)) | read or write |
| built in, every agent (off with `without=["runs"]`) | the schedule tools (`schedule_task`, `list_schedules`, `update_schedule`, `cancel_schedule`) and `list_runs(status=None, schedule=None, since=None, until=None, this_chat=False, skill=None, page=1, oldest_first=False)`, what the user asked in each of their runs in any chat, how each stands and what the run store keeps of what each did (the start of its answer, its steps, spend and approvals), and where each ended run's answer, steps, results and files are read (`/runs/<run>`, [runs.md](runs.md#what-earlier-runs-produced)) ([runs.md](runs.md#the-users-runs-across-their-chats)) | `list_schedules` and `list_runs` `"read"`, the others `"write"` |

What an agent can call is said where it is built: a `ReAct`'s `tools=[...]` (functions,
`tool(...)`, LangChain tools, `mcp(...)`, `openapi`, `sandbox()`) and `subagents=[...]`
(wrapped agents, `a2a`); your framework's agent with its own tools; a function target's code
with `agent.tools.call(tool, ...)`. Which of the gateway's MCP tools an agent has is decided
where its virtual key is configured, in the gateway. Tool names must be unique across the
toolbox.

A shell is a framework's own (Claude Code's, Kimi Code's, Deep Agents' `execute` on a
`LocalShellBackend`, LangChain's `ShellToolMiddleware`), run as the framework runs it; an agent
with none is given the harness's ([sandbox.md](sandbox.md#a-shell-by-default)); `sandbox()`
is the isolated one (Docker, else this machine's isolation layer).
`TRELLIS_HOST_EXECUTION=deny` switches every shell outside a sandbox off
([governance.md](governance.md#commands-on-the-host)).

With memory on, every tool is published to the memory service's tool catalog, through
governance, in the background and once per content: MCP tools (the gateway's and your own
servers') with their annotations, local, OpenAPI and A2A tools with their declared side
effects. An administrator sets `approve_when` on
them there ([governance.md](governance.md)). Concurrent runs that find the toolbox stale share
one listing.

### A server that asks: MCP elicitation

An `mcp(...)` server may ask the person in the middle of a call (MCP elicitation): the harness
tells the server it can be asked (the SDK's client capability, so a server asks only then), and
a question pauses the run as `trellis.current().ask` does ([interrupts.md](interrupts.md)):
the run's user's to answer, in their inbox, on AG-UI's interrupt, over A2A. What they are shown
follows from the server's form (`tools/elicit.py`):

| The server asks | The person is shown | The server gets |
|---|---|---|
| one field that picks from values (`enum`, or `oneOf` of `const` with a `title`; an `array` of them picks several) | a choice (`options`, `multiple`): a dropdown | `{field: value}` |
| any other form (strings, numbers, booleans, a `format: date` field) | a form with the server's schema as `expects` (a date picker where the surface renders JSON Schema) | the form's content |
| a link to open (`mode: url`) | a choice: opened it, or declined | `accept` or `decline` |

A rejection is the server's `decline`; a cancel ends the run (the server is told). The answer
is journaled as any `ask`'s: the call is made again when the run resumes (on any worker), and
the server is answered at once. On the MCP protocol of 2026-07-28 the question comes back in
the call's result and the call is made again with the answer; before it, the server's question
is a request of its own that names no call, so a question that comes while several calls to
the same server are under way is refused, the server told why.

### A server's resources: MCP resources

An `mcp(...)` server that says it has resources (its `resources` capability) and lists at least
one gets one more tool, `<server>-read_resource` (`tools/resources.py`), a read:

- its description is the map of what there is: one line per resource (URI, name, description,
  type, when the server says it last changed: `lastModified`) and template (its
  `{placeholders}` to fill in), at most 20, then a line saying there is more;
- `read_resource(uri=...)` reads one resource: its text, a binary one described (its type and
  size), a template's URI with its placeholders filled in; an unknown URI is an error the model
  reads;
- `read_resource()` with no URI lists every resource and template (every page), as rows.

What it reads is a tool result like any other, with no store of its own: governed, journaled,
and a large one kept in the run, previewed, paged with `read_file` and queried with
`query_result` ([below](#large-results)) — a CSV resource of 20,000 rows is counted and summed
in SQL, on every adapter that keeps results. Its data is live ([freshness](#values-that-change-freshness)):
replayed on a later turn it is a dated snapshot. The listing is read again with the tools
(every `TRELLIS_TOOLS_TTL`). A server with a tool of its own named `read_resource` keeps it, and gets
none.

### Credentials for tools (chat and scheduled runs)

A tool that calls a service as the user needs the user's token on each call, also in a run a
schedule fires at 3 a.m. with nobody there. `Harness(credentials=hook)` gives it: `async (run,
target) -> headers | None`, asked before each call of an `mcp(...)` server over HTTP, an
`openapi(...)` operation and an `a2a(...)` agent (`target.name`, `target.url`, `target.kind`:
`"mcp"`, `"openapi"`, `"a2a"`). These are the only places a harness tool leaves the process,
and every adapter calls them through the bridge (Claude and Kimi through the harness's loopback
MCP server), so it is one hook for all. No hook: every call is as it was.

- Its headers go over the entry's fixed `headers=`; `None` keeps those. The answer is kept for
  the rest of the run, per target, never longer: each run asks again, so a scheduled run gets a
  fresh token (your store refreshes it with the refresh token it kept, `offline_access`, or
  exchanges one, [RFC 8693](https://www.rfc-editor.org/rfc/rfc8693)). The token is on the HTTP
  request only: not in a tool's arguments, the journal, the run's events, memory or traces.
- `raise NeedsAuth(url)` when the user has not connected: the run pauses with "Connect your
  <name>: <url>" (a `Runtime.ask`); once they answer, the hook is asked again and the call goes
  on, once. Any other exception fails that call (the model reads that it failed, not your
  hook's words), with no other token tried.
- An MCP server's session may be bound to whoever opened it ([MCP authorization](https://modelcontextprotocol.io/specification/draft/basic/authorization):
  a token is issued for one user and one server), so with a hook the harness keeps one MCP
  connection per server, tenant, user and headers, closed after 5 minutes unused; without one,
  one per server.
- An MCP server configured inside a framework (an OpenAI Agents `MCPServerStreamableHttp`, a
  Claude Agent SDK `mcp_servers` entry, LangChain's `MultiServerMCPClient`) is the framework's:
  its headers are fixed when it is built, and the harness never sees its calls. For per-user
  auth, give the server as `mcp(...)`.

```python
from trellis import Deny, Harness, Hooks, ReAct, Runtime, current, mcp
from trellis.contracts import ToolCall
from trellis.harness.credentials import NeedsAuth, Target


async def credentials(run: Runtime, target: Target) -> dict[str, str] | None:
    if target.name == "github":  # OAuth, per user: your token store refreshes it
        token = await access_token(run.tenant, run.user, "github")
        if token is None:
            raise NeedsAuth(f"https://app.example/connect/github?user={run.user}")
        return {"Authorization": f"Bearer {token}"}
    if target.name == "erp.example.com":  # an API key per tenant
        return {"X-Api-Key": await tenant_secret(run.tenant, "erp")}
    if target.kind == "a2a":  # a service account
        return {"Authorization": f"Bearer {await service_account_token()}"}
    return None  # the entry's own headers=


class Accounts(Hooks):
    async def before_tool(self, call: ToolCall) -> Deny | None:  # connected before scheduling
        run = current()
        if call.tool == "schedule_task" and run and not await connected(run.user, "github"):
            return Deny("connect GitHub first, then I can watch it for you")
        return None

    async def on_run_start(self, run: Runtime) -> None:  # the user may still use it
        if not await still_allowed(run.tenant, run.user):
            raise PermissionError(f"{run.user} may no longer run this agent")

    async def on_error(self, stage: str, error: Exception) -> None:  # tell someone
        await alert(f"{stage} failed: {type(error).__name__}")


h = Harness(credentials=credentials)
github = mcp("https://api.githubcopilot.com/mcp/", name="github")
agent = h.wrap(ReAct("Help.", tools=[github]), id="desk", hooks=[Accounts()])
```

## Tool choice: what helps the model pick the right tool

What a model chooses from is each tool's name, description and parameter schema — kept as
the source gave them (an MCP server's, through the gateway, as the server lists them; a
function's from its signature and docstring; an OpenAPI operation's), in every framework's own
format. What helps it choose, whatever the source:

| | Where |
|---|---|
| **Descriptions worth choosing by** — what the tool is for, when to use it rather than a broader or narrower one, each parameter described | the tool's author: the docstring (functions), the MCP server, the OpenAPI document. The harness checks, below |
| **A check of the tool set** — `trellis.harness.tools.lint.lint(specs)`: a missing or short description (under 5 words), an undescribed parameter, a name the OpenAI API refuses (letters, digits, `_`, `-`, at most 64), names differing only in case or separators, two tools described the same or nearly (75% of their words shared), 20 tools or more at once (OpenAI's guide suggests fewer), over 128 (the most the OpenAI API takes) | automatic: the toolbox logs the findings as warnings (`trellis.tools`, `tool choice: ...`) when the tools it lists change: the set's and the first 20 others (`toolbox.LINT_SAID`), then one line counting the rest by kind; each tool is found alike at most 8 earlier ones, the first in order (`toolbox.LINT_PARTNERS`, `lint(specs, most=)`): 2,000 operations described alike take under half a second, not half a minute. In CI, assert `lint([t.spec for t in tools]) == []`: without `most`, every finding is listed |
| **Fewer tools per call** — the memory service's tool hints name the tools that fit the request, but every tool stays offered ([below](#tool-hints-what-the-model-is-offered)); its `tool_search` tool answers which tools fit a task. The check below warns from 20 tools. A team that wants fewer tools per call adds its own: LangChain's `LLMToolSelectorMiddleware` in a `ReAct` or `create_agent` graph (its own model call per step picks the tools) — the team's code, not a harness fallback | your opt-in: `ReAct(middleware=[LLMToolSelectorMiddleware(max_tools=8, on_parsing_failure="all")])` |
| **Tool chains** — which tool's output is another's argument (`find_sku → sku_id → get_stock`), read from the schemas the tools publish ([below](#tool-chains)) | automatic: a function's return annotation, an MCP tool's `outputSchema` |
| **What it can do** — capabilities beyond the tools, said plainly | the instructions: `ReAct("... You cannot accept an image upload.", ...)` |
| **Measured** — `tool_coverage()` scores each evaluation item by the share of its `needed_tools` the run called | [evaluation.md](evaluation.md#trajectories) |

[`examples/06_scenarios/tool_choice.py`](../examples/06_scenarios/tool_choice.py) and
`tests/live/test_live_tool_choice.py` measure tool choice per item; every framework gets the
descriptions, the lint and the hints ([frameworks/react.md](frameworks/react.md#tool-choice)).

### Tool chains

When one tool's answer is another's argument — `find_sku(name)` gives a `sku_id`,
`get_stock(sku_id)` takes it — the harness reads it from the schemas the tools publish
(`trellis.harness.tools.links`): a field of one tool's output schema that a declared argument
of another takes, by name and compatible type (records in a list included), or an `id` by the
tool's noun (`find_sku`'s `id` is a `sku_id`). Generic names (`name`, `status`, `items`...)
link nothing. Each linked tool's description then ends with its chains, in every framework:

```text
Chains: find_sku → sku_id → get_stock; get_stock → supplier_id → supplier_lead_time.
```

so a model with nothing learned yet calls them in order. The output schema is a
function's return annotation (`-> Stock`, a pydantic model or a `TypedDict`: pydantic's
`TypeAdapter`), an MCP server's `outputSchema`; a tool that declares none (an untyped
function, an OpenAPI operation, a gateway's MCP tool, whose listing carries no output schema)
links nothing — nothing is guessed. Once runs succeed, the memory service learns the chain as
a procedure with its argument bindings (`step 1.sku_id` from step 0's output) and hands the
next step and its arguments over with the hints. `benchmark/cost` measures chains
(`--suite classes --classes chain`: two to four dependent calls, cold and reworded), and
`benchmark/tool_chains` measures their shapes: depth, fan-out, fan-in, a failing step, an id in a
large result, a follow-up
([evaluation.md](evaluation.md#tool-chain-benchmark)).

## Every call

The bridge (`tools/bridge.py`) handles every harness tool call whichever framework makes it:
journal replay, governance (run, announce, or pause for approval:
[governance.md](governance.md#way-1-inside-hwrap)), execution in an `execute_tool` span between
`TOOL_CALL_START/ARGS/END/RESULT` events (arguments and results redacted —
[observability.md](observability.md#redaction) — and results previewed up to 2000 characters), then the
record. A tool that raises becomes an error result the model reads (`"<tool> failed: ..."`); a
pause is never swallowed. A harness tool called outside a run is refused. Calls may come at
once (a step's reads in `ReAct`, a framework running tools concurrently): identical ones take their
turn, each with its own journal entry and idempotency key, and the progress saves go one at a
time ([reliability.md](reliability.md#calls-made-at-once)).

Execution is bounded and counted ([reliability.md](reliability.md)): a call takes at most its
tool's `timeout` (a function's 600 s, an MCP tool's 120 s, the gateway's too, unless it gives
its own) and what is left of the run's time; one that only reads (or is idempotent) is
tried again, up to twice, after an error that may pass (an OpenAPI `429` or `503`, a timeout, a
dropped connection) — a write runs once; the tool reads its idempotency key from
`trellis.current().idempotency_key` (OpenAPI writes send it as `Idempotency-Key`, A2A uses it
as the message id); and a write is marked started, and saved, before it runs. A read out of
time reads `"<tool> timed out after 20s"`; a write out of time, or one running when its worker
died, has an *unknown* effect: the model reads that it may or may not have taken effect and
should check, the journal keeps that, and the call is never run again blind.

## Large results

A result longer than 80,000 characters (20,000 tokens) is not what the model reads: it is
saved as a file, and the model reads where (`/large_tool_results/<id>`; on Claude and Kimi a
file on the CLI's disk, below) with a head-and-tail
preview, then pages the rest with `read_file` (`file_path`, `offset` the line to start from,
`limit` the most lines). The note with it says the path is the run's own working copy, for
`read_file` and `query_result`: the user cannot open or download it, so the model does not
offer it as an export (`results.PRIVATE`). One convention everywhere, automatic, nothing to
configure:

| Target | Who cuts | Where the whole result is kept |
|---|---|---|
| `ReAct` given a backend, Deep Agents | Deep Agents' `FilesystemMiddleware` (on by default: [react.md](frameworks/react.md#the-middleware)) | the graph's backend (its state, a disk, the run's sandbox) |
| `ReAct` (no backend), a `create_agent` graph with `middleware()` | the harness (`HarnessTools`, as Deep Agents does: `tools/results.py`), its `read_file` offered once a result is kept | the run's journal: it stays readable for the rest of the run, across a pause and on another worker; for the conversation's later turns, a run artifact (below) |
| OpenAI Agents, Claude, Kimi (MCP) | the harness, the same way (Deep Agents is not needed); on Kimi from 50,000 characters, where Kimi Code would keep the result itself (in its home, a 4,096 + 1,024-character preview, out of `query_result`'s reach), so the harness keeps it first | the run's journal, then a run artifact |
| a `create_agent` graph of your own (no `middleware()`) | add `FilesystemMiddleware(tools=["read_file"])` (or build it with `create_deep_agent`) | the graph's state |
| a function target, Way 2 | nobody: your code gets the whole result and decides what its model reads | — |

On OpenAI Agents `read_file` is offered once the run keeps a result (`FunctionTool.is_enabled`);
on Claude it is on the `trellis` server from the start (the CLI lists a server's tools once).
A page holds at most 20,000 characters and says where the next one starts; a line longer than
5,000 characters reads as several, so a one-line JSON result pages too.

Claude and Kimi have file tools of their own (their `Bash`, `Read`, Kimi's `Grep`), which open
files on the CLI's disk, not the harness's names: for them a kept result is also a file in
`.results/` of the folder the CLI works in (its `cwd`; a sandboxed Kimi's working folder, in its
sandbox too), and that file's path is the one the model is told
(`tests/integration/test_cli_told_paths.py`). A result that cannot be written there is told by
its own name. `read_file` and `query_result` take the file's path (an earlier turn's too) as the
result's own name: the journal is still where the result is kept, and an earlier turn's file is
written again before the CLI's own tools run on another worker. The file is a copy of what the
run store keeps, so the run removes those it made there as it ends, however it ends (a folder
you gave too; another run's file there, your own files and the folder itself are left), and a
later turn's read by the same path writes it again from the store. Where that file is there
(their stub, a kept table's note: `results.OWN_STUB`, `query.read_by`) they are told to open it
with their own file tools, a part at a time, never `read_file` (rule B): Kimi's `Read` takes a
line and a limit, and with none returns 100,000 characters at once — a whole 96,899-character
result, about 25,000 tokens
(`test_kimi.py::test_a_kept_result_is_a_file_in_the_workspace_and_pages_smaller_than_kimis_read`),
where a `read_file` page is 100 lines and `query_result` computes without reading rows. Their
`read_file` stays offered for what their own tools cannot open
(`results.READ_FILE_OWN_DESCRIPTION`): an earlier run's addresses (`/runs/...`), the `/files`
listing and other chats' files, a result or file not placed in their folder (its message names
`read_file`), a kept workbook as rows; it still answers a kept path given to it
(`tests/integration/test_cli_own_read.py`). A sandboxed Kimi's `read_file` is described as on
every other framework.

A result under 80,000 characters that still does not fit a small window is cut to its head
and tail by `FitWindow`; the cut is kept the same way and says where the rest is
(`…[N characters cut to fit the window; the rest: read_file(file_path="…", offset=L)]…`, the
line the cut starts on), so no row is silently out of reach.

A kept result stays readable in the conversation's later turns (a run with `thread=`): its
history names the path, and a follow-up's `read_file` or `query_result` on it finds it, as Deep
Agents keeps its files in the thread's state — on any server, after a restart too. As a turn
ends, each result it kept is stored as an artifact of its run in the run store (where a pause's
large payload goes: agent-runs' blob store, on GCS or disk), and the turn keeps past its end a
checkpoint that holds only the references (`Journal.result_refs`), with those it was handed:
the next turn reads the newest such list as it starts, and a result's text only when
`read_file` or `query_result` reads it (the session design's rule that files sit outside the
conversation). A result is read only from a run of the same tenant, user and thread, and lasts
as long as the run store keeps that run's artifacts (`LocalRuns`: its kept finished runs;
agent-runs: a run's artifacts for their retention, 7 days by default); a chat hands on its
newest results as far as 64 million characters, what one query loads. The process that saved
them also keeps them per conversation, up to 64 million characters for the agent, the least
recently used conversation forgotten first, so a later turn there reads them without the run
store. A path the conversation held whose run the store let go of reads `Error: File '…' not
found: it is not a result this conversation keeps any more …`, naming the tool that returned it
and that, called again, it runs again; any other path (a guess, a file another tool made,
another conversation's result) reads that it is not a result this conversation keeps, what is
kept here, and that another tool's file is read with that tool's own tools — never to call a
tool again. Code that reads a kept result itself, not the model,
calls `trellis.harness.tools.query.kept_result(runtime, path)`: the text, or `ResultGone`
(code `RESULT_GONE`) naming the tool that returned it.

### Counting, summing, ranking over a large result

A model that pages 10,000 rows into its context to add them up gets the sum wrong, so it never
has to. In order of preference:

1. **the tool's own arguments** — a tool that filters, sorts, limits or aggregates on its side
   (`max_stock`, `category`, `top`, `group_by`) answers exactly and small: say so in its
   parameters' descriptions (the model reads every tool's schema; the lint warns about a
   parameter with no description);
2. **`query_result`**: offered with `read_file` whenever a result is kept, on every adapter
   (ReAct with or without a backend, `middleware()`, Deep Agents, OpenAI Agents, Claude, Kimi).
   Where the harness runs the loop (ReAct, `middleware()`), every call that offers a tool is
   told up front, in one fixed line after the instructions, that a large result is kept whole
   and computed over exactly: told nothing until one was, Haiku declined "which of the 50,000
   sales lines had the highest revenue?" without calling the tool that returns them. It is
   a read-only SQL `SELECT` over every row, in process, no sandbox (`tools/query.py`). It runs
   on DuckDB, a required dependency ([ADR 0007](adr/0007-query-engine.md); `trellis doctor`
   fails when it cannot be imported); the description names the engine, so the model writes
   its SQL. A past result an earlier conversation's steps name (`result msg_...`, in the
   memory context's "Earlier conversations") loads with `results=["msg_..."]` as `t1`, `t2`…,
   read through the memory service's message read under that thread's own rules (another
   user's is refused; a deleted one is said), within the same limits; without `file_path`,
   `t1` is also `result`, and the run is offered `query_result` once its context names one.
   A table of 5 rows or more that is read whole is kept as well (it was 30), and its note says
   to compute with the query: with `sql` alone the query computes with the figures it names
   (`SELECT 1250.50 / 37`), so a ratio or a percentage of two figures is not done by
   hand either.
   Every result the run saved is a table named by the tool that returned it
   (`result` is the file asked about) — a result Deep Agents saved in the graph's state too —
   so one query joins results of several tools; one of them named in `results` (by its table,
   its path or the id the path ends with) is that table, and a name that is neither this run's
   nor a past result's is answered with the run's own tables, never "call the tool again"; a JSON
   array of objects (or the first one a JSON object holds), CSV with a header (`,` tab `;`
   `|`), else one row per line, with whole-number, decimal, number and text columns typed
   (a code such as `007`, or an id past 64 bits, stays text). A decimal
   column (digits and a point as written, at most 15 digits: money) adds up exactly (DuckDB's
   `DECIMAL`), and every number an answer holds is written with 15 significant digits: `32266.15`, never `32266.149999999998`. Besides arithmetic,
   `CASE`, math, date and window functions (a moving average, `lag` for growth), it has
   `stddev`, `variance`, `median`, `percentile_cont(x, p)`, `julianday(d)`, `corr`,
   `covar_samp`, `regr_slope`, `regr_intercept`, `regr_r2`. Only reading runs (one
   `SELECT`; never a write, another file, the network, an extension or a setting: DuckDB is
   locked after loading), on a database made for the query and closed
   after it whatever happens, in a worker thread (4 at once in a process): a query runs at
   most 5 s (a cancelled run interrupts it), loads at most 64 MB of its own run's results
   (never another run's), holds at most 512 MB (DuckDB's `memory_limit`; SQLite's pages, and
   8 MB of sort memory, more spilling to its temporary files), and answers at most 200 rows
   and 20,000 characters — the model reads the small answer, never the rows. A tool declared
   `paged=True` (a cursor argument; `next_cursor` in its result) is fetched to its last page in
   one call (`tools/pages.py`, at most 200 pages; past them the result says `more_pages` and
   keeps the `next_cursor` the model may call with for the rest), so its rows are queried
   whole too;
3. **code, when configured** — `ReAct(..., backend=sandbox())` (Deep Agents saves the large
   result in the sandbox, and `execute` runs code over it), or `agent.tools.use(sandbox().tools())`
   on any adapter (`sandbox_exec`): every result the run keeps is written into the run's sandbox
   at the path the model was given, before a command runs there, and the preview says so — a
   result a Deep Agents graph saved in its state (`/large_tool_results/<id>`) too, for whatever
   runs code or reads a file in that sandbox (`execute`, `sandbox_exec`, `sandbox_read`). The
   preview says the file is in a sandbox only where the harness gives it (the default shell's
   working folder, `ReAct`'s backend, a `sandbox()` backend or tools): a graph whose `execute` runs on a sandbox of your own is not
   told so, as the harness writes nothing there; or
   **Code Mode** for a gateway's read-only MCP tools ([Code Mode](#code-mode)): the Starlark
   script calls the tool and computes over what it returns inside the gateway.

`benchmark/cost` measures it (`--suite classes --classes aggregate`: a count, a sum, a filter,
a top-N and a group over 10,000 SKUs).

### A nested result's tables, outline and pages

A kept JSON result is every table it holds, found from its structure (`tools.query.json_parts`),
each typed as before:

| Shape | Its table |
|---|---|
| an array of objects, at any depth | a row an object, a column a key any of them has |
| an object keyed by id (`{"878285": {...}}`: every key a number, one entry too; or values objects alike; or 20 objects or more, whatever their keys: `query.MAP_ENTRIES`) | a row a value, its key the column `key` |
| an array of objects inside rows | a child table: its parent's row number (from 1) or `key` in the column `parent` |
| an array of arrays | its first row the columns when it is all text and a later one is not, else `c1`…`cn` |
| an object of equally long arrays (column-wise) | a row an index |
| an object of values only | one row |

The result's own table (`result`) is the first array of objects at the shallowest depth, and
the other arrays at that depth keep the names they always had (`result_<key>`); every other
table is `result_<key>` by its last key, or by its dotted path where that key is taken
(`result_data_x_refunds`); a dotted path that is another table's too (a key `a.b`) takes the
next free `_2`. An array of values, an array of empty arrays, `[]`, `{}`, `null` and an empty
text hold no table, as before. `query.table_names(text)` names every table, those an outline
left out for its budget too.

`query.outline_of(ref, text)` is what a stored result holds for the model: each table's name,
path, rows, typed columns (`integer`, `decimal`, `number`, `text`) and 3 sample rows, in at
most 4,000 tokens (samples left out first, then columns, then tables; `truncated` says so).
`query.page_of(text, table, ...)` is a page of one table for a screen: columns, `where`
(`eq`, `ne`, `gt`, `ge`, `lt`, `le`, `contains`), a text `search`, `sort`, `group` with `sums`
(a drill-down: group by a level, then filter on the parent's value), at most 200 rows
(`query.ROWS`) from a stable cursor; a cursor pages only the page it came from (another
page's, or one past any table, is a `views.BadPage`). Neither takes SQL: names are checked against the table
first, and anything unknown is a `views.BadPage` naming it. A kept result is read back by its
content name (`results.ref_of(path)`, `results.stored(runtime, ref)`).

A cell longer than 100,000 characters (`query.CELL_CHARS`: a base64 file, a long document; a
nested value counted as its JSON) is served on a page, in a view's binding and in a data
reference's rows alike as a reference to it, `{"trellis/cell": {"id", "chars", "prefix",
"json"}}` (its first 200 characters, and whether it is JSON rather than text): the expand route
(`GET .../results/{id}`, `offset` and `limit`) serves that cell whole, a part at a time, so a
page or a view of a few such cells stays within what is sent at once. Shorter cells are served
as they are. Every value is served as the result holds it (the same JSON type and characters:
URLs, ids past 2^53, `"007"`, `-0.0`, control characters; `tests/integration/
test_result_content_kinds.py`), but for a result past 64 MiB, which is streamed: its pages
serve values as typed (a strict xfail there names it).

A kept result of 80,000 characters or more is stored by reference as the run saves
(`Journal.save`): its text zstd-compressed, in parts of at most 50 MiB (agent-runs'
`MAX_ARTIFACT_BYTES`), each an artifact of the run store (GCS or disk, as agent-runs is set up);
the journal keeps its `ResultRef` (`ref`, `size`, `parts`), never its text, and any worker reads
it back from its parts. A part missing or not as stored is a `ResultPartError` naming the result
and the part. If the store does not take it, it stays in the journal whole, as before, and the
log says so. `results.stored(harness, tenant, run_id, ref)` reads a run's result for a reader
with no run of its own. While the run works in this process, it is read as the run keeps it
now; otherwise from the run's saved journal.

How a result is read. One of at most 64 MiB (`query.STREAM_CHARS`, what a query loads:
`LOAD_CHARS`) is read whole (`json.loads`); a longer one is streamed by ijson's C parser
(`tools.jsonread`): its structure first, a summary that grows with its shape, never its rows,
then each table's rows read back one at a time (ijson's Python parser, ten times slower and
said in the log, where a whole number passes 64 bits). Each table's rows are written to a file
once (each field a column of JSON, which DuckDB's reader takes out of the row), and a table is
typed when a query, an outline or a page first reads it, into zstd Parquet; a process keeps the
rows and the typed tables by the result's content (`query.Typed`), so a result is read once. An outline's or a page's load may take `LOAD_SECONDS` for each
64 MiB of the result, and spills to its own folder past DuckDB's memory (at most 8 GiB:
`query.SPILL_BYTES`); a query's never does. A query
loads only the results whose tables its SQL names (DuckDB's parse of it), and the file asked
about; one that reads the catalog, names a table no result is, or does not parse loads them
all, as before. A result that cannot be read fails only the queries that name it, with an
error naming it. Not yet: the Parquet tables are not stored beside the result in the run store.

### A query's result as a file

In a run with no tool that runs code, `query_result` also takes `save_as` (`"csv"`, or `"xlsx"`
with the `xlsx` extra: openpyxl) and `file_name`: the query's **every** row, not the 200 its
answer shows, is written as the rows come (`tools/export.py`) and kept for the user with
`Runtime.save_file` (the [file store](configuration.md)); the answer says the file's name, rows
and size, with its first 5 rows. A run that has a tool running code (`sandbox_exec`, Deep
Agents' `execute` on a sandbox, Claude Code's or Kimi's `Bash`, OpenAI's `code_interpreter`)
writes its files with its code instead, so its `query_result` has no `save_as`: one purpose
never has two ways. Each adapter offers the run's own variant (`results.readers()`): `ReAct`
and `middleware()` per model call, OpenAI Agents, Claude and MCP per attempt. The parameters
add about 50 tokens to `query_result`'s definition, and nothing to a run that is not offered it.

A small result is saved the same way: a table of 5 rows or more read whole is kept beside it
([large results](#large-results)), so "export the top 20 SKUs as Excel" saves the 20 rows
it just read. In a run that saves, a kept result's note says so in the place of "never offer
it as a file" (`results.PRIVATE_SAVING`, no longer: no token added): "the user cannot open or
download it; its save_as saves one they can" (its: `query_result`'s, named just before). A file the model wrote in Deep
Agents' scratch space says what the run has instead (`middleware.SCRATCH_TO_USER`): `save_as`,
its code, or that no tool of the run makes a file — which the model is to tell the user. Deep
Agents' `execute` on a backend that runs no command (its default `StateBackend`, which takes
the tool off each model call) is no tool that runs code. A `create_agent` or Deep Agents graph
built without `middleware()` keeps its results the same way (the harness sets its model calls'
tools already) and is offered the readers once one is held: a run that keeps nothing is sent
exactly what it was. Only a graph built by hand, whose model call the harness cannot reach, gets none.

### Files kept for the user, read back

A file a run kept for its user (`query_result(save_as=)`, a sandbox's `outputs/`, a file Claude
Code or Kimi Code wrote by a bare name: [sandbox.md](sandbox.md#files-for-the-user-outputs)) is read back
by later runs, always within the run's tenant and user (`tools/stored.py`). Beside each file the
store keeps its record (`.<name>.json`): the run, when, what made it, `query_result`'s query
and the results it read with their fetch times, the run's last 20 tool calls. A finished run
keeps no journal, so the record is the file's own.

- **Told as a run starts.** A run of a chat that has files is told of them after its memory
  context: one line each (`/files/<run>/<name>`, size, saved when by what, from which results
  fetched when), the 20 newest, then how many more and how many the chat keeps (`- and 8 more
  (in this chat: 25 kept, 3 deleted)`: a deleted file whose record is left is listed, as
  gone, not counted as kept). A run of a user whose files are only in other chats is told
  where to list them. A user with no files is told nothing, and `read_file` and
  `query_result` are offered from the first model call only when there is something to read.
  Listing a chat's files costs one store listing per run, run beside the memory context, and
  the records of the files named alone: newest is when the store says each was written, so
  a chat of thousands of files is counted from the listing, not read.
- **Where its commands run.** A file the run is told of is also there, as a copy, at the path
  it is told (`/files/<run>/<name>` in a sandbox; `<cwd>/.files/<run>/<name>` for Claude Code or
  Kimi Code in a folder of this machine), so a later turn's code opens an earlier turn's chart,
  workbook or PDF as it is and writes a changed one in `outputs/` (a new file; the kept one never
  changes). The note says so, and names a file too large to be there (each at most 64 MiB,
  together a quarter of the workspace's disk budget). Fetched only when a command or a file
  read runs; gone with the sandbox, or the CLI's copy as the run ends
  ([sandbox.md](sandbox.md#files-for-the-user-outputs)).
- **`read_file`** reads `/files/<run>/<name>` (another chat's: `/files/<chat>/<run>/<name>`);
  Claude Code and Kimi Code in a folder of this machine are told to open their copies there
  instead, and `read_file` only for what is not (a file too large, another chat's).
  CSV is read as it is and Excel as CSV rows (the `xlsx` extra), paged as any kept result.
  The first page starts with how the file was made, from its record. `/files` lists the files
  of every chat, newest first: the 100 newest, saying how many are kept and deleted when
  there are more.
- **`query_result`** takes a kept file's path: the file is loaded from the store as the table
  `result` (Excel through openpyxl; CSV and JSON as any result), beside this run's results by
  their tools' names, with no copy kept in the run. One query compares an earlier file with
  today's data (`... FROM result f JOIN inventory i ON i.sku = f.sku WHERE f.stock <> i.stock`).
  Its answer first says where each table's rows come from: the file (saved when, by what, from
  which results fetched when) and this run's results it names (fetched when). A comparison
  saved with `save_as` records both sources.
- A path never names a tenant or a user: another user's file is not found. A deleted file
  whose record is left is listed as deleted, and reading it says so and how it was made.
- The note gives the run's start time, so an answer dates this run's results against the
  file's. A function target (its code is offered no reader) is told nothing.

### A result that is no text: images, audio, files

What a tool returns that is no text is kept as what it is, never flattened into a table and
never read by the model as its bytes. An MCP result's image, audio or embedded resource (text
or blob) is kept as a file for the run's user (`Runtime.save_file`: the `file` event and the
files route serve it, byte for byte), a resource link stays its URI, and the result the model
reads says each first, a line under `trellis/content` (`image image/png, 70 bytes: kept for the
user as the file <name>`, `resource_link <uri>`), then its data: the structured content, or the
text read as the JSON it holds, whose tables are as they would be without the block
(`tests/integration/test_result_content_kinds_mcp.py`). A result of text or structured content
alone is as it was. An OpenAPI operation's body is its JSON for a JSON media type, its text for
a text one (CSV, XML, NDJSON, plain text: the reader finds its rows), and a file kept for the
user, named the same way, for any other (a PDF, an image, octets).

## Values that change: freshness

A tool's data is live by default: any value from an earlier turn, a replayed window or memory is
a dated snapshot. A tool says otherwise beside its other metadata: `tool(fn, max_age=300)`
(seconds a value stays current) or `tool(fn, freshness="static")` (reference data: an earlier
value is as good as a new one); `freshness="live"` also says the default in the tool's
description (`tools.base.CHANGES`). The same keys go in a LangChain tool's `metadata` (beside
`side_effects`) and an MCP tool's `_meta` (`{"freshness": "static"}`, `{"maxAge": 300}`). A tool
that writes (`side_effects="write"` or `"irreversible"`) and declares no age returns the record
of what it did, not a value that changes: its earlier result is never called out of date, so the
model is never told to call it again (which would do it again). The harness's own tools whose
results do not change declare `freshness="static"`: `list_skills` and `load_skill` (a run reads
the skills it pinned; an edit applies from the next run), `ask_user` (what the user answered
then) and `read_file` and `query_result` reading a kept result.

Where memory owns the conversation, when each tool result was fetched is kept in one place:
the run record of its call (`custom_metadata["run_record"]["fetched"]`, UTC, with its tool's
`max_age`), which the memory service's steps list shows on the call's line — the model can say
where a number came from and when, and the result's own text is never stamped. A replayed result past its
tool's age (0 unless declared) is marked in the replay as what it is, "[bin_count's result from
an earlier turn: current when fetched; it may have changed since]", and one line after the
question names its tool in what the harness knows, and how a current value is got — not that
the value is out of date: "The values bin_count returned in earlier turns were current when
fetched and may have changed since: for a current value, call the tool again." (as a thread the
framework keeps is told it, its earlier results marked the same way: in the context before the
question, a model answered follow-ups from earlier values five times as often; told the values
were out of date, a model asked only which tools it had called said its right answer of the turn
before was wrong, and told on each result to call the tool again, one called again a tool whose
result was a job it had started), and the tool stays offered: the model
fetches the value again instead of answering from the old one, and the fresh result, with the
older one dated beside it, is what the answer uses (`trellis.harness.snapshots`). Only a call
that returned a value is marked: one that failed, or was stopped before it came back, has no
value to be out of date, in memory's replay and in a thread the framework keeps alike. With
memory off, the note goes with every earlier live result that reaches the model past its age,
wherever it is shown: the replayed messages, the framework's own replay, or the start of a
result the steps list under `## This conversation` says (when it was fetched: its record, else
the turn's time) — once a request, naming each tool once (`Agent.freshness_noted`). A repeated
call is answered from an earlier one only within its own model step and run, never across
turns; `memory_search` items carry `observed_on`. The
memory service never turns a tool's result into a long-term fact (it forms memories from what
it was told, not from tool output), so the user's facts and preferences stay and live values do
not.

### What day it is

Fetch times, memories and earlier conversations carry dates, which mean something only against
the day it is. The harness says it in the model's instructions, one line after them:

```text
It is now Wed 2026-11-11 (Asia/Kolkata, the user's zone).
It is now Wed 2026-11-11, 14:00-14:59 (UTC; the user's zone is not known).
```

It is to the day, in the zone the user's app sends (AG-UI `forwardedProps.timezone`:
[surfaces.md](surfaces.md)), else in UTC, said as not theirs. It is the day the run started, so
every model call of a run reads the same line, and the instructions before it are the same from
day to day, as a prompt cache keeps them; instructions given as content blocks keep their
blocks, the day one more after them, set apart by a blank line as Deep Agents sets apart a
block it adds (a provider joins the blocks as they are). It states the date and nothing else,
but where the run is offered `schedule_task`: then the hour too, so "tomorrow at 9" has a date
([runs.md](runs.md)). The instructions then change once an hour; the tools never do: a tool's
definition says no time, and stays the same for a conversation (a framework that keeps a
session lists a tool once — Kimi Code keeps the first definition and only says it "has an
update" —, and a prompt cache starts over from a changed tool).

| Target | The day |
|---|---|
| `ReAct` (on `create_agent` and on Deep Agents), a `create_agent` or `create_deep_agent` graph of yours (with the harness's `middleware()` or without) | after the system prompt |
| OpenAI Agents | after each agent's `instructions` (the run's `call_model_input_filter`, after your own) |
| Claude Agent SDK | Claude Code says it itself ("Today's date is ...", with the first prompt, with a preset and with a prompt of your own): the harness adds none, but the day and the hour in the turn's context where the run is offered `schedule_task` |
| Kimi Code | Kimi says it itself (a reminder at the start of the conversation and when the date changes): the harness adds none, but the day and the hour in the turn's note where the run is offered `schedule_task` |
| A hand-built `StateGraph`, a function | none: its model is called in your own code, which the harness does not reach |

Claude Code and Kimi Code say the day of the machine they run on, not of the user's zone.

## Showing a view: `show`

In a run a chat front end started (`serve_chat`), with the user's UI service configured
(`TRELLIS_UI_URL`) or a skill that carries a view template (a JSON file under its `views/`),
the model is offered `show`: `{"results": [ref, ...], "intent"?: str, "template"?:
"<skill>/views/<name>.json"}`. It does not pause the run. The view is the template, or what
the UI service composes (`POST {ui}/compose` with `{"intent", "outlines"}`: each named
result's tables, columns and a sample); the harness knows no component of its own: each name
is checked against the service's catalog (`GET {ui}/catalog`: `[{name, description,
props_schema, accepts}]`), its props against that `props_schema`, and every binding's result,
table and columns against the stored results. One view may bind tables of several results; a binding names a prop, or a place in the
service's own payload by JSON Pointer ([surfaces.md](surfaces.md)), and may ask for rows as
objects (`rows: "objects"`).
Each binding's first page goes in the view, which the front end gets as an AG-UI activity keyed
by the view's id ([surfaces.md](surfaces.md)); the model reads which component was shown and how many rows
each binding has, never the rows. A view that does not check, or a UI service that does not
answer, is a tool error the model reads and can act on. Anywhere else `show` is not offered
and the model's request is as it was.

A view's nodes may declare actions (`{tool, args, target?}` by event name): an event the front
end sends ([surfaces.md](surfaces.md)) becomes one call of that tool, its arguments filled from
the event, made through the same decision point as every call (policy, hooks, approval,
budgets) by a turn of the run's conversation with no model step; its result is a tool result as
any (a table or a large one kept, with its call), and once it succeeds the target view is
shown again under its id. A view made from a skill's template is made again: its sources are
found again (of the same call made again, the newest result: the action's own, when its tool is
the call a source names) and its SQL runs again, so it shows what the action changed. A view
bound to fixed refs reads the same stored results again: a stored result is named by its
content and never changes, so such a view shows other data only through a new `show`. Data
references in an action's arguments are decided on as declared and filled before the tool
runs, the filled arguments checked against its schema. A later turn's model
reads the turn as the conversation keeps it: `Action <name> on view <id>: <tool> <args>`, and the
call's output.

A template's sources name tools (`{"tool": t}`, with `args` or `all`): a result of a tool any
template of the agent's skills names is kept for them whatever its size, a small one only as a
source — the model reads it whole as before and no query names it as a table — and handed on
with the run, past a pause or its end, as a large result is. A source marked `"optional": true`
whose tool was not called yet (a level the user has not picked) has no rows: a binding to it
gets an empty page, a `{{ sql: ... }}` over it is `null` (nothing inside a longer text), and a
node whose `when` reads it is not shown (`"when": "SELECT 1 FROM stores LIMIT 1"`: shown once
`stores` has a row). A result that holds none (`[]`, `{}`, `null`) is read so too. An optional
source naming no tool of the run is an error naming it; one not marked optional still fails
until its tool was called.

A service whose views are in a format of its own (A2UI, or any other) answers `/compose` with
an **opaque view**, `{"view": <its payload>, "bind": {"/json/pointer": Binding}, "actions"?:
{...}}` (no `component`): no catalog is read for it, and its bindings name places in the payload
by JSON Pointer. Its `actions` are declared as a node's are, and reached the same way under the
view's id (a tool's own view, below, too). A payload the harness reads as no view — a UI tool's
own arguments holding data references — declares none: its events reach the agent's tools by
the call that put its rows on the screen ([surfaces.md](surfaces.md)). A service may serve no catalog (`GET {ui}/catalog` answering `404`): nothing is checked
against one. A view, a binding or a catalog that is malformed is a `BadView` naming the bad
part; a view nests at most 64 levels and holds at most 10,000 objects and lists, and once
filled is at most 1,000,000 characters of JSON (`bound.MAX_VIEW_CHARS`; so is a call's arguments
with the rows its data references stand for): past it, a `BadView` naming the size. Checking and
filling bindings is one implementation (`tools/bound.py`) for `show` and for the two ways below.

### A UI service given to the agent as a tool

The company's UI service may instead be given to the agent as tools of its own (an MCP server,
an OpenAPI app, functions: their names and arguments are the service's). Two marks, each a key
with a `/` in it (no field of ordinary data), let such a tool show stored results the model
never holds:

* **A view in a tool's result**: `{"trellis/view": {"view": <payload>, "bind": {...}}}` at the top
  of its JSON result (an MCP tool's `structuredContent`, an OpenAPI operation's JSON body, a
  function's dict, or that object as JSON text), or as an MCP result's `_meta["trellis/view"]`.
  In a run a front end started it is an opaque view: checked, filled and sent as `render`
  (`{"view_id", "tool_call_id", "view", "bind", "data"}`, the call's id); the model reads
  `Shown <view_id>; <key>: <table> of <ref>, <n> rows` in its place (the result's other keys as
  they were); a bad one is the call's error, naming it. With no front end the result is the
  tool's, as it returned it.
* **A data reference in a call's arguments**: wherever rows belong, the model writes
  `{"trellis/rows": {"ref": "<ref>", "table": "<table>", "columns"?, "where"?, "sort"?,
  "limit"?, "rows"?}}` (an object of that key alone; inside a `trellis/view` payload too). The
  call is decided (hooks, governance, the journal) on what the model wrote, told what it
  places: the call's `rows_placed` names, for each reference, its place, `ref`, the `tool` that
  returned the result, its `table`, the `rows` placed and their `total` (what a `before_tool`
  hook and an approval's `tool_call` read; a call with no reference has no such field); then the reference
  is replaced by the table's first page, each row an object unless it says `rows: "arrays"`,
  and the tool runs with that. `TOOL_CALL_ARGS` carry the rows; the `CUSTOM` event `bound_rows`
  (`{"tool_call_id", "bind": {pointer: Binding}, "data": {pointer: {columns, total, next}}}`)
  says where each reference stood and how to page the rest. The model's own request keeps its
  reference. A bad one refuses the call, naming it; the tool is not run. A tool's description
  (or a skill) tells the model it may write one. A reference is accepted wherever the tool's
  schema allows an object at that place — a UI tool that takes its payload as an object (an A2UI
  message list, any nested payload) holds it inside — and the arguments are checked against the
  schema as the tool gets them, the rows in place. Where a tool types the rows parameter itself
  as `array` and its engine checks the model's arguments before the harness sees the call —
  Claude Code's in-process SDK server (a harness tool on Claude), and an OpenAI agent's own
  `function_tool` (its SDK parses the arguments; in strict mode the provider constrains them) —
  the engine refuses the call (on Claude the run warns `DATA_REFERENCE_REFUSED`; the call is not
  run): the tool's author declares that parameter to accept the reference object too.

A ref is the name a large result is kept under: the last part of the path its stub names
(`/large_tool_results/<ref>`). The service can read a result's tables itself:
`GET {path}/runs/{run_id}/results/{ref}/tables` ([surfaces.md](surfaces.md)).

| Engine | A view in a result | A data reference in arguments |
|---|---|---|
| Every call the harness runs (`ReAct`, LangGraph, Deep Agents, OpenAI Agents' function tools, MCP, OpenAPI, front-end tools; a harness tool on Kimi Code too) | yes | yes |
| Claude Code's own MCP servers | yes: the text it gives `PostToolUse`, replaced (`updatedToolOutput`); not `_meta`, which it does not pass on | yes: `PreToolUse` `updatedInput` (its own permission check then sees the rows) |
| Kimi Code's own tools (ACP) and other calls the harness only observes | shown, but the model has read the result already (a bad view is a `warning` event) | no: ACP's permission answer carries no arguments |

## The run's tool set

A run's tools are one set: the harness's (the toolbox above) and the framework's own — a graph's
tool nodes' tools (a hand-built `StateGraph`'s `ToolNode` included), a Deep Agent's `task`
sub-agents' tools, an OpenAI agent's function and hosted tools, its MCP servers' tools (as the
servers list them), its handoffs (`transfer_to_...`) and the tools of the agents it hands off to
or runs as tools, Claude Code's built-ins and its MCP servers' tools (an in-process server's as
it lists them, the ones `allowed_tools` names, the ones it was seen calling). The set is sorted
by name, each name once, so the memory context's cache key holds. It is what the tool hints and
`tool_search` choose among and what the tenant's catalog is told about (once per set of names).
A tool that hands the work to another agent (Deep Agents' `task`, a handoff, an agent tool,
Claude's `Agent`) is of the set, and its call is a `read`: each of the other agent's own calls
is governed on its own.

## Tool hints: what the model is offered

Every tool of the run is offered to the model, whatever the hints say and at any number of
tools; memory adds on top only: its context, its hints and its tools (`memory_search`,
`tool_search`, ...). Nothing of a framework's own is taken away. (Narrowing the set to the
hinted tools hid a tool the question needed in about a quarter of the turns at 20 tools, and
those turns went wrong two to three times as often: the holistic small-model run. It was
removed.)

The memory context is asked for with the run's tool set (not the memory tools): it comes back
with the skills the agent learned for the task ("Learned skills for this task", any number of
tools) and, from five tools (the memory service's threshold), the tools section (the next step,
argument values found in memory, what is missing) and the `tools` that fit the task
(`[{name, confidence}]`, confidence 0–1) — one call, no separate hints request. When the best
hint's confidence is `HINT_FLOOR` (0.5, `agent.py`) or more, the hinted tools are kept in
`Runtime.fitting` (best first), and the ones the context does not already name are named in
one line beside the context (`agent.fitting_line`):

```
Of your tools, these fit this request, best first: find_sku, get_stock.
```

Below the floor — the service names no tools, nothing matched the task (as before the index has
the tools), or the context call failed — there is no line and nothing is kept. A confident hint
also means a tool answers the question: the "Memory holds nothing … do not guess" note is then
left out of the context. The tools behind Code Mode are asked about too.

The hints change what the model is offered in one case: `middleware.FitWindow`, which fits a
request into a small model window, ranks the `fitting` tools first when the window cannot hold
every tool's schema, before it trims and compacts ([frameworks/react.md](frameworks/react.md#when-a-request-does-not-fit)).
When the window holds every schema, nothing changes.

How far what the run offers reaches the model is the adapter's `narrows` (`"turn"`, `"run"`,
`"none"`):

| Framework | Offered |
|---|---|
| `ReAct`, a graph with `HarnessTools` | per model call (each request carries the tools offered at that moment, in the order first offered — the first call's the graph's own first, in its order (Deep Agents' among them), the harness's after them by name; those offered later after them — so the set only grows at its end within a run and a provider's prompt cache keeps its prefix) |
| OpenAI Agents | per turn (`FunctionTool.is_enabled`): every tool, but one withheld at its stall (`Runtime.withheld`); the harness's tools and the agent's own function tools (theirs is kept, and asked first); its hosted tools, handoffs and agent tools are the provider's |
| Claude Agent SDK | per run (the CLI lists an MCP server's tools once per query): the harness's tools, and every built-in and MCP tool of Claude's own but those in the query's `disallowed_tools`: yours, and the few no run can serve ([Claude page](frameworks/claude-agent-sdk.md)); the hints disallow none |
| `create_agent` / Deep Agents graph | per model call: the harness runs a copy of the graph whose model calls go through one more `awrap_model_call` handler, offering the tools the run offers — its own tools of the set too, in its order, and the harness's after them by name (your graph object is unchanged) |
| hand-written LangGraph `StateGraph` | none: its own code binds the model's tools (`model.bind_tools(...)`) when it is built, out of the harness's reach |
| function | n/a: it calls tools by name |

What the run offers is every tool but one held back at its stall, less the parts turned off
with `without=`. A tool the model calls always runs.

Memory's `tool_search` tool answers which tools fit a task; the tools it names join
`Runtime.fitting`, so a tool `FitWindow` held back to fit the window is offered from the next
call on once `tool_search` finds it (what the line naming the held tools says).
With memory off, a run whose window `FitWindow` fits (`ReAct`, a graph with `middleware()`) is
offered `FitWindow`'s own `tool_search` on a call that holds a tool back: it finds the call's
tools by their names, descriptions and arguments, and the ones it names join `Runtime.fitting`
the same way ([frameworks/react.md](frameworks/react.md)).
`without={"tool_search"}` turns off the hints and both tool searches
([configuration.md](configuration.md)); every tool is offered either way.

A tenant's tools are published to the catalog when a worker starts (the key's tenant), and a
tenant's first hints wait — at most 5 s (`INDEX_WAIT_SECONDS`) — until the catalog says tool
search finds them (`GET /v1/tools`, `indexed`): asked before, every hint is a zero.

## Code Mode

The Code Mode servers of the gateway (`is_code_mode_client`: a script sees only those) whose
every allowed tool only reads — as governance says now: the catalog's risk over the tool's own,
and no `approve_when` — go to Code Mode when there are at
least 3 of them or 20 tools between them: the agent gets Bifrost's meta-tools, under the
harness's names — `list_tool_files`, `read_tool_file`, `get_tool_docs`, `execute_tool_code`,
each run as the gateway's (`listToolFiles`, ...) — scoped to those servers, and writes one
Starlark script (`server.tool(param=value)`, `print(...)`) instead of many
calls. Every other tool stays a normal tool, so no script reaches a tool that writes. Scripts
run under the run id (`x-bf-parent-request-id`); with memory writes on, their nested calls are
read back from Bifrost's MCP log after the run — it is written a few seconds behind, so it is
read until two reads agree (at most 20 s) — and recorded as tool calls. Agent Mode (the
gateway running tools itself) is never used: under its own names the gateway would run a
declared meta-tool itself, inside the completion, so the harness's names keep every call in
the bridge ([gateway.md](gateway.md#what-the-gateway-never-does-for-a-run)).

## A framework's own tools

A framework's agent keeps its tools: a LangGraph graph's (bound when it is built), an OpenAI
Agents agent's `function_tool`s and handoffs, Claude Code's built-ins and your in-process MCP
servers. The harness finds them in the target, adds them to the run's tool set (the tool hints
see them), publishes them to the catalog, and governs every call as the
framework makes it — the catalog's risk and `approve_when`, approvals, the journal, the records:

```python
graph = create_agent(model, tools=[stock], middleware=[HarnessTools()])
agent = h.wrap(graph, id="stock")
```

`HarnessTools()` (`trellis.harness.middleware`) adds the harness's tools — the MCP tools the
virtual key allows and (memory on) the memory tools — to every model call of a `create_agent`
or Deep Agents graph; an OpenAI Agents or Claude run gets them on its copy of the agent. A
`create_agent` or `create_deep_agent` graph's model calls are offered only the tools the run
offers ([tool hints](#tool-hints-what-the-model-is-offered)).

The tools are built once, but governed at each call: governance looks the call up by its tool's
name in the catalog as it is *then*, so an administrator's rule reaches a graph compiled before
it was set, within the 30 s the rules are kept ([governance.md](governance.md#way-1-inside-hwrap)).

## Inside a run

`trellis.current().tools.call(tool, **args)` calls one of the run's tools through the bridge —
by name, or a tool itself (`tool(fn)`, `mcp(...)`, `a2a(url)`...: it joins the run first);
`tools.use(*sources)` adds a function target's own tools to the run — called in a hook's
`on_run_start`, it adds them to any target's run, offered to its model with the rest of the
run's tools (an OpenAI agent or `SandboxAgent`, Claude Code, Kimi, a LangChain graph offered
the run's tools per call): the one way to give a tool source to a wrapped framework agent;
`tools.hints(task)` asks the memory service which of them fit (every tool stays offered).
Inside a tool call, `trellis.current().idempotency_key` is that call's key and
`trellis.current().remaining()` the seconds it may still take (`None`: no limit).
