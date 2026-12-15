# Surfaces

Two ways in, one way out. `serve_chat` puts an agent in front of a person's chat UI (AG-UI over
server-sent events); `serve_a2a` publishes it to other agents (A2A JSON-RPC); `a2a(url)` makes
another agent one of this agent's tools. Each surface runs the agent through the same pipeline
as `agent.run`, started the same way: the run record, memory, tools, approvals, traces, the
agent's time limit (`h.wrap(run_timeout=)`), its version and what it is `without=` are the same
whichever way a run came in — and whichever framework the agent is built with ([framework pages](README.md#which-target)). Both need an extra: `[agui]`
(FastAPI) or `[a2a]` (the A2A SDK and FastAPI).
The code is `trellis.harness.agui` (the AG-UI server) and `trellis.harness.a2a` (`server`, and
`client`, the A2A client the `a2a(url)` tool is built on).

**The servers are Way 1.** `serve_chat` and `serve_a2a` serve a *wrapped* agent: `h.wrap(x)`
first, then `agent.serve_chat(app)` / `agent.serve_a2a(app, url)`. A server has to record the
run's start, pause and finish, stream its events in the contracts grammar, replay its journal
on resume and read a person's answer as a decision — that is the harness's pipeline, and an
interface that let unwrapped code do it would be a second runtime. So a team that keeps its
own framework and wants these servers wraps the part it serves: any async function is a target
([frameworks/functions.md](frameworks/functions.md)), so the function that calls your graph,
your OpenAI Agents runner or your own loop is enough. Otherwise use the protocols' own SDKs
(AG-UI's, the A2A SDK) with the Trellis blocks inside. *Calling* another agent needs none of
this: `a2a(url)(message, tenant=, user=)` works from any code ([blocks/a2a.md](blocks/a2a.md), Way 2).

## AG-UI: `agent.serve_chat(app, *, path="/agui", identity=None)`

| Route | |
|---|---|
| `POST {path}/run` | An AG-UI `RunAgentInput`. A new run (the client's `runId`, or one the harness names) executes in the background and its events stream as SSE, each with an `id:` numbered per run. The stream closes when the attempt returned — after its `RUN_FINISHED`, once its turn is written to memory and its end hooks ran — so the client's next message, or its resume, finds the turn done. A `resume` entry answers the interrupt a paused run on the thread waits on (a scheduled run's too: whose it is, is whom it acts for); a run that came from the queue goes back to it once answered, and the stream follows the attempt a worker runs, here or on another replica, until it ends or asks again: `payload` is the answer (`true`/`false`/edited arguments for an approval), `status: "cancelled"` cancels, `decision` names a contracts decision outright, `comment` is the reviewer's remark and `remember: "run"` approves the tool's later calls in this conversation (`"always"`, with a memory service: in every conversation of the user); the picked option's value as `payload` (`"once"`, `"run"`, `"always"`, `"reject"`) answers too ([interrupts.md](interrupts.md#comments-and-allowing-for-this-conversation)). |
| `GET {path}/runs/{run_id}/events` | Reconnect: the run's events after `Last-Event-ID` (or `?after=`), then live until it finishes. Only the run's own user, whom it acts for, sees it. A run another replica served is read from agent-runs' event log (with `RUNS_URL`); an event's id is the same on every replica (its attempt and sequence in the run's log). |
| `GET {path}/threads/{thread_id}/events` | The caller's chat thread on one stream: every run of it, the runs its schedules fire included ([runs.md](runs.md#schedules-users-set-in-chat)), so a scheduled reply shows while the chat is open. On connect it replays the thread's latest 20 runs after `Last-Event-ID` (or `?after=`; ids are `<runId>:<number>`), then follows each run that starts in the thread until the client goes. A scheduled run with nothing to report (`NO_REPORT`) is left out; its pause (a question, an approval) is delivered at once. One poller per process serves every open stream: one listing of the agent's newest runs per tenant per second, nothing while no stream is open. With agent-runs (`RUNS_URL`) a run's events come from its event log, so any replica resumes a stream; in process, a run's reply is said in full from its record when it ends. |
| `POST {path}/runs/{run_id}/cancel` | Stop the run, whatever it is doing (`agent.cancel`): `200 {"runId", "status": "CANCELLED"}`, and its stream ends with `RUN_FINISHED` and a `cancelled` outcome. Only the run's own user, whom it acts for (a scheduled run's is the schedule's user, its `on_behalf_of`; `404` for anyone else's); `409` once the run ended. |
| `GET {path}/runs/{run_id}/artifacts/{artifact_id}` | Data the interrupt the run waits on carries by reference (`payload_ref`: a large `ask` table or diff), read from agent-runs. Only the run's own user, whom it acts for. |
| `GET {path}/runs/{run_id}/files/{name}` | A file the run kept for its user (`Runtime.save_file`; its `file` event gives this path as its `url`), from the file store (`TRELLIS_FILES_URL`): a `307` to a link signed for 5 minutes where the store signs (GCS, S3, Azure) and its credentials can (a token with no private key cannot), else the bytes streamed — a PNG, JPEG, GIF or WebP picture `inline` (a page shows it with `<img src=url>`), any other file (an SVG or HTML file runs scripts) an `attachment`, both `nosniff`. Only the run's own user: whom it acts for (a scheduled run's is the schedule's user, its `on_behalf_of`). |
| `GET {path}/runs/{run_id}/results/{id}` | The whole result a cut `TOOL_CALL_RESULT` stands for — `id` the call its preview names (`result`), or a `ref` the run stored a result under — a part at a time: `offset` and `limit` in characters (at most 1,000,000 a response). `{id, offset, total, text, next}`: `text` the result's text (JSON for a structured one), `next` the offset of the part after (`null` at the end). A result kept by reference (past the 80,000-character keep limit) is read from its stored parts, on any worker, while the run works, is paused or has ended — the run's journal saves which stored result each cut preview stands for. A shorter one is read as the run holds it while it works in this process, else as its record keeps it once it ended (`trail.py`, credentials masked); one past the record's budget (`TRELLIS_HISTORY_CHARS`), or of a run paused on another worker, is kept nowhere: `404`. Only the run's own user; `404` for anyone else, or a result the run does not keep; `400` for an `offset` or `limit` that is not a count. |
| `POST {path}/runs/{run_id}/views/{view_id}/actions/{name}` | An event on a view the run showed: body `{"event": {...}}` (what the event carries: the row clicked, the box ticked). The action the view declares under `name` (below) has its argument template filled from `event` and is made as one governed call of the agent's tool by a turn of the run's conversation — no model step; it waits for a turn at work in that conversation, as a message does — whose AG-UI events stream back as `/run`'s do: the call's `TOOL_CALL_*`, the target view shown again, `RUN_FINISHED` with the call's output. A call that needs approval pauses that turn (`RUN_FINISHED` with an `approval` interrupt), answered with a `resume` on `/run`; a rejected one runs nothing. Only the run's own user; `404` for anyone else, a view the run kept no action of, or an action it does not declare; `422` naming a value the event does not carry or an argument that does not fit the tool's schema. |
| `POST {path}/runs/{run_id}/calls/{call_id}/actions/{tool}` | An event on a payload the harness reads as no view: what call `call_id` of the run put on the screen with stored rows in it (a UI tool's own arguments, data references in them). Body `{"args": {...}}`: one call of the agent's `tool` with those arguments, made by a turn of the run's conversation as a view's action is (the same decision point: policy, hooks, approval, budgets; a write asks first), streamed back as `/run`'s events; no view is shown again. Only the run's own user, and only a call that put stored rows on its screen: `404` for anything else; a tool the agent does not have ends the turn with an error naming it. |
| `GET {path}/runs/{run_id}/results/{ref}/tables` | The tables of a result the run stored by reference (`ref`: a view's binding, or the call a cut `TOOL_CALL_RESULT` names, `metadata.trellis.result`, whichever engine kept it at whatever limit — resolved as the whole-result route resolves it): `{"tables": [...]}`, each its `name`, `path`, `rows`, `columns`, `sample`, `parent` and `key`, and `sql`: the name the model was told the table by (its stub's, which SQL and a binding take too), where the run told one. Only the run's own user; `404` for anyone else, or a `ref` the run did not store (a call whose result the model read whole: nothing was kept). |
| `GET {path}/runs/{run_id}/results/{ref}/tables/{table}` | A page of one: `{columns, rows, total, next}`. Query: `columns=a,b`, `where=col:op:value` (repeated; `op` one of `eq ne gt ge lt le contains`), `search`, `sort=col,-col2`, `group`, `sum`, `limit` (50 by default, at most `query_result`'s 200), `cursor` (the page before's `next`), `rows` (`arrays`, the default: each row a list; `objects`: each keyed by its columns). No SQL from the client: column names are checked against the table. Each cell is the value the tool returned (a numeric-looking text stays text, a nested object or array is JSON), while `where`, `search` and `sort` compare in the column's type (numbers as numbers); a grouped page's keys and sums, and a page of a result past 64 MiB (streamed), are as typed. `404` for an unknown table, `422` naming a bad column, operator or condition (a `sum` with no `group`, a value that is no number compared with a number column), `400` for a value the reader cannot take, `503` naming a reader failure. A page or outline is read in a worker thread, at most `query_result`'s 4 at once in a process: past that, `429` with `Retry-After`. |

What the agent is asked: the latest `user` message's text (its text parts, when its content is
a list of AG-UI content parts), or the input's `state` when there is none. Its file parts are
attachments: a media part (`document`, `image`, `audio`, `video`) whose `source` is
`{"type": "file", "value": "<document id>"}` names a document already uploaded to the memory
service (`POST /v1/documents`, or `h.add_document`), and the run draws its context from those
documents (`agent.run(document_ids=)`). Each must be one the memory service lets the caller read
— it decides, as for any read of the document; one it refuses or does not know is a `404` and
nothing runs. A part whose bytes are inline (`data`) or at a URL (`url`) is a `422`: the
surface uploads and fetches nothing. A2A file parts are not attachments yet. The run keeps going when the client disconnects. Each run's events are buffered (its last 2048; past 256
runs the least recently used finished run is dropped, never a live one), and a resumed run keeps
counting where its first attempt stopped, so warnings from background writes after the finish
are still there on replay. A pause arrives as `RUN_FINISHED` with an `interrupt` outcome
(`interrupts[0]`: `id`, `reason` lower-cased, `message` the question, `toolCallId`,
`responseSchema` = `expects`, and under `metadata` what a client renders as it is: `ui`, `options` (strings or `{value, label, description}`), `multiple`, `ui_schema`, `component`, `props`, `payload`/`payload_ref`, `tool_call`, `assignee`, `deadline`); a
failure as `RUN_ERROR`; a cancellation as `RUN_FINISHED` with a `cancelled` outcome; an answer
given once the run's budget was spent (the run `PARTIAL`) as `RUN_FINISHED` with a `success`
outcome, `metadata.trellis.outcome` saying `"partial"` (the `budget` warning before it says which limit). A tool
call's arguments (`TOOL_CALL_ARGS`) and output (`TOOL_CALL_RESULT`), `CUSTOM` events, the answer
and the interrupt arrive as they are, through the agent's `on_output` hooks
([hooks.md](hooks.md#mask-what-the-ui-sees)). The answer's text messages carry one
`messageId` per run (`<run>:answer` of the conversation, digested: the same on every attempt)
and a `TOOL_CALL_RESULT` its result's (`result:<call>`): the ids the memory service keeps the
messages under ([ADR 0005](adr/0005-conversations-across-runs.md)).

**What the front end gives the run** (a CopilotKit-style client: `frontend.py`). The request's
`tools`, `context` and `state` are kept with the run, so a resume on any replica has them. A
run this surface starts has a person reading it, who answers its pauses: the model is given
`ask_user` by itself ([interrupts.md](interrupts.md#asking); off: `without=["ask"]`), and
uses a tool of the app's when one fits the question.

- `tools` (each `{name, description, parameters}`, `name` letters, digits, `_` and `-`, at most
  64): offered to the model beside the agent's own; one of the agent's tools by the same name
  wins (a `warning` event, code `frontend_tools`). A graph built with its own tools offers only
  those (build it with `trellis.middleware()`, or use `ReAct`). The front end runs a call: its
  `TOOL_CALL_START`/`ARGS`/`END` stream, and the run pauses — `RUN_FINISHED` with an interrupt
  whose `reason` is `frontend_tool` and whose `toolCallId` is the call's (`metadata.tool_call`
  holds its name and arguments). The client answers with the next request: the thread's
  messages ending with a `tool` message whose `toolCallId` is that call (its `content`, else
  its `error`, is the result), or a `resume` entry whose `payload` is the result. The model
  reads it as the call's output. A `tool` message no paused call of the thread waits on is a
  `409`. The call is governed as a read unless the tenant's catalog says otherwise (it runs in
  the person's own app).
- `context` (each `{description, value}`) and `state`: the model reads them after the memory
  context, as `From the app you work in:` lines, together at most half of the pushed context's
  token budget (entries whole, in order, the rest said left out; the state last, cut to fit;
  an empty state is not shown). The memory context gets the rest of the budget.
- `state` is the run's shared state too: the run's code reads it as `agent.state`
  (`trellis.current().state` in a tool) and sets it by assigning a new value. Each change
  streams as `STATE_DELTA` (a JSON Patch, RFC 6902, from the state before), or as
  `STATE_SNAPSHOT` where there was no JSON object or array to patch. A resume reads the state
  the request sends (the client holds it, with the changes applied), else the one the run kept.
- `forwardedProps.mode`: what the message does while another run of the thread works here, as
  `agent.run(mode=)`: `queue` (the default), `interrupt`, `steer`. Any other value is a `422`.
- `forwardedProps.timezone`: the person's IANA zone (the browser's
  `Intl.DateTimeFormat().resolvedOptions().timeZone`), kept with the run: the schedules they set
  in chat are in it, and the model reads the day and hour in it
  ([runs.md](runs.md#schedules-users-set-in-chat)). A name that is not an IANA zone is left out.

A call that paused the run (a front-end tool, or a tool that asked a person) has no result yet:
its `TOOL_CALL_RESULT` is not sent until the run resumes and the call ends.

How a resume entry becomes a decision: `decision` wins when present; `status: "cancelled"` is
`CANCEL`; a question is `ANSWER` with `payload`; an approval is `APPROVE` for `true`, `REJECT`
for `false`, `EDIT` for an object (the edited arguments), and anything else is refused. With
`decision: "reject"`, a text `payload` is the reviewer's reason, which the model reads.

The reviewer is the authenticated user (`identity`), and agent-runs records it as given when
the harness holds the application's key (it may act for anyone, the default). A harness whose
key is restricted to listed people answers only as one of them, a run assigned to that person
or to nobody: any other resume is refused by agent-runs, the stream ends with a `RUN_ERROR`
carrying the refusal, and the run stays paused ([interrupts.md](interrupts.md#answering)).
Under `serve_a2a` the same refusal fails the task (the run stays paused). Serve with the
application's key unless every person's runs are assigned to that person.

| Response | When |
|---|---|
| `401` `AUTHENTICATION` | no `x-trellis-identity` header, or one that is refused (above); with `identity=`, it named nobody |
| `404` `NOT_FOUND` | an attached document the memory service does not let the caller read, or does not know; a resume names no interrupt of this thread; a reconnect to a run this caller does not own or this process never served; an artifact the awaited interrupt does not reference, or agent-runs no longer has |
| `409` `CONFLICT` (`detail` `BAD_RESUME: …`) | a `tool` message (the thread's last) that no paused front-end tool call of the thread waits on; a resume that cannot be read as a decision (an approval answered with neither `true`, `false` nor arguments), or that the run refuses (it waits on another interrupt, it is not paused), or an answer that does not fit the question or the tool ([interrupts.md](interrupts.md#answering)) |
| `429` `RATE_LIMIT` (`Retry-After`, `retryable: true`) | agent-runs refused the run's start for the tenant's rate limit, after its SDK's retries ([runs.md](runs.md#admission-agent-runs-rate-limit)) |
| `422` `VALIDATION` | a `forwardedProps.mode` other than `queue`, `interrupt`, `steer`; a `runId` that is not a fresh identifier (letters, digits, `-_.:`; one already used here); a file part not attached by its document id; an attachment with no memory service (`MEMORY_URL`) |
| `422` (FastAPI's validation error) | a body that is not a `RunAgentInput`: a `decision` outside `answer`/`approve`/`reject`/`edit`/`cancel` (any case), a message `role` outside AG-UI's (`developer`, `system`, `assistant`, `user`, `tool`, `activity`, `reasoning`) |
| `RUN_ERROR` `RUN_ABORTED` | the run ended without telling its client (the harness itself failed, e.g. agent-runs refused a write) |

Every refusal of the surface's own is an RFC 9457 problem document (`application/problem+json`:
`type`, `title`, `status`, `detail`, `instance`, `code`, `retryable`), the platform's shape.

**OpenAPI.** The routes are in the app's OpenAPI document under the tag `agui`: both streams as
`text/event-stream` (each `data:` an AG-UI event, each `id:` its number), the artifact as the
media type it was stored with, every refusal with the problem schema, and `RunAgentInput`,
`Resume` (its `decision` the contracts `InterruptDecision`) and `Role` as schemas. An app that
has not named itself (FastAPI's default title) is titled `"<agent id> agent"`, with a
description and the harness's version.

**Several replicas.** A run's events are buffered in the process that serves it
(`agui/hub.py`) and, with `RUNS_URL`, kept in the run's event log in agent-runs: a reconnect
(`GET …/events`) that lands on another replica reads them from there, past the event its
`Last-Event-ID` names (an event's id is where it is in the run's log — its attempt and its
sequence in it — the same on every replica, so a failover neither repeats nor skips an event),
live until the run ends. A resume may land anywhere (it reads the run from agent-runs), and so may an
artifact read. Without agent-runs a reconnect must reach the replica that served the run (route
a thread's requests to one replica: sticky sessions), else it is a `404`.

**Activity.** Each tool call that ends (its `TOOL_CALL_RESULT`) is followed by an
`ACTIVITY_SNAPSHOT` that groups the run's calls into one line a chat UI shows collapsed:
`messageId` `<run>:activity` (one per run, `replace: true`), `activityType` `tools`, `content`
`{"summary": "used 2 tools · ran 1 command", "tools": 2, "commands": 1}` — commands are the
calls of `sandbox_exec`, Deep Agents' `execute` and Claude's `Bash`, tools the others, each call
once by its id, in every attempt of the run this replica served. It is derived from the
stream's tool events and recorded nowhere: a reconnect derives it again (from agent-runs' event
log on another replica), and its `id:` is the one of the result it follows, so the ids stay
those of the run's events. A resume answered on a replica that did not serve the run's earlier
attempts counts the calls from the resume on.

Harness events map one to one onto AG-UI events (the contracts already use AG-UI's names):
text and tool-call events carry their message and call ids, `CONTEXT_LOADED` becomes a
`CUSTOM` event named `context_loaded`, `CUSTOM` events (`tool_notice`, `log`, `warning`) keep
their name and carry the rest as `value`, `INTERRUPT` and `RUN_ERROR` are folded into the
finishing event, and an `ERROR`/`REJECTED`/`TIMEOUT` ending is `RUN_ERROR` with the error's
code and message.

A file the run made for its user (a chart its code drew in `outputs/`, a workbook a query
saved: [sandbox.md](sandbox.md#files-for-the-user-outputs)) arrives as the `CUSTOM` event
`file`, whether its commands ran in a sandbox or in the shell the harness gives by itself:
`value` is `{file, size, content_type, source, url}`, `url` the path below the app the surface
serves it at (`{path}/runs/{run_id}/files/{name}`, escaped). A client shows a picture where it
is and offers any other file to save:

```json
{"type": "CUSTOM", "name": "file", "value": {"file": "forecast.png", "size": 20431,
 "content_type": "image/png", "source": "execute",
 "url": "/agui/runs/run_8d62.../files/forecast.png"}}
```

A tool result's `TOOL_CALL_RESULT` carries its preview as `content`: a result over 2,000
characters of JSON is cut at its entries, still valid JSON (a long text is cut with "…"), and
marked `truncated: true`; a shorter one is sent as it is, unmarked. Beside it are the
outcome's `artifacts` (where the whole result is kept, when it is) and `meta` (an MCP result's
`_meta`: data for the screen, never shown to the model; bounded as a preview is, marked
`meta_truncated: true` when cut, credentials masked). On AG-UI these ride in the event's
`metadata` under `trellis` (`{"metadata": {"trellis": {"truncated": true, "result": "<call id>", ...}}}`; `result` names the call whose whole result the results route above serves): AG-UI 1.0
allows no other member on `TOOL_CALL_RESULT`. A2A carries the same in the event's data part.

A view the model shows with `show` ([tools.md](tools.md#showing-a-view-show)) arrives as
AG-UI's own addressable activity: an `ACTIVITY_SNAPSHOT` with `messageId` the view's `view_id`,
`activityType` `trellis.view` (a name of the harness's own, prefixed as the protocol asks),
`replace: true` and `content` the view `{view_id, tool_call_id, component, props, children,
bind, data}` — nothing else on it (the 1.0 schema allows no thread or run on an activity). A
later view of that id (a later step, a later turn of the conversation such as a background
task's outcome, an action's) replaces it on screen; an update is the whole view again, with no
patch format of the harness's (AG-UI's `ACTIVITY_DELTA` is not sent). The components the user's UI service's own, each `bind` entry a prop
bound to a stored result's table (`{ref, table, columns?, where?, sort?, limit?, rows?}`) and
`data` that prop's first page; the client pages the rest with the tables route above. Every
other key the UI service put on a node comes back as it put it. A `bind` key that starts with
`/` is a JSON Pointer into the node's own payload instead of a prop: its parent must be there
(else the view is refused, naming it) and the page's rows are written at it, so a format of the
service's own (a declarative UI's data model) is filled without the harness reading it; `data`
keeps the whole page under the pointer, for its `total` and `next`. The same view has the same
`view_id`: a later view that names it replaces it.

A node of a view may declare actions: `"actions": {<event name>: {"tool": <one of the run's
tools>, "args": {...}, "target"?: <view id>}}` — the event names are the UI service's own;
`args` is a template whose `{{a.b}}` values the event fills (a value that is the whole string
keeps its type, one inside a longer string its text); `target` is the view the call's result
shows again (none: the view the event is on). `show` checks each (a tool the run has, nothing
else in it) and keeps a view that declares any in the file store, beside the run's files but in
no listing of them, so the action route finds it on any replica. A view without actions keeps
nothing.

An opaque view (a UI service's format of its own, from `/compose` or in a tool's result under
`trellis/view`: [tools.md](tools.md#a-ui-service-given-to-the-agent-as-a-tool)) arrives as
`render` too: `{"view": {view_id, tool_call_id, view, bind, data}}`, `view` the service's payload
with each pointer's rows written in, `tool_call_id` the call that returned it (its
`TOOL_CALL_RESULT`'s). A call whose arguments held data references (`trellis/rows`) shows the
rows in its `TOOL_CALL_ARGS`, and the `CUSTOM` event `bound_rows` names, by JSON Pointer into
the arguments, each reference's binding and page (`columns`, `total`, `next`): the client pages
the rest with the tables route above.

Identity is read as A2A reads it: by default the trusted `x-trellis-identity` header — JSON
`{"tenant_id": ..., "user_id": ...}`, set by the deployment's authenticating edge, at most 4096
characters, its tenant (when it names one) the key's. A request without it is `401`, never
anonymous, and one whose header is too long, not a JSON object, names another tenant or no user
is `401` too. `identity(request)` (sync or async) returns the user instead, for a deployment
that authenticates another way. The tenant is always the one `TRELLIS_API_KEY` speaks for.
Nothing the client sends in the body (`forwardedProps`, the thread...) decides who is calling.

## A2A: `agent.serve_a2a(app, url, *, identity=None)`

JSON-RPC at `url`'s path, the agent card at `{url}/.well-known/agent-card.json` (or the
origin's well-known path when `url` has none). The card names the agent by its id and
describes it with `h.wrap(description=)`, else the target's own `description` (or
`handoff_description`, or a function's docstring), one JSON-RPC interface, streaming, push notifications and the trusted-identity
extension (`https://trellis.dev/a2a/extensions/trusted-identity/v1`); no credential is ever
part of it.

The task id is the run id, the context id the thread. Task states follow the run: `QUEUED` is
`submitted`, `RUNNING` `working` (text deltas and progress — tool calls, context, custom events
— arrive as working updates), `PAUSED` `input-required` with the question, `SUCCESS`
`completed` with the answer as the artifact `result`, `ERROR`/`TIMEOUT` `failed`,
`CANCELLED` `canceled`. A file the run keeps for its user (its `file` event) arrives as a working
update that names it (`file`, `size`, `content_type`, `source`), never as its bytes or a link:
A2A has no route that serves it. A tool call's arguments and output arrive as they are, in the updates and
in push notifications: A2A is the deployment's own agents talking
([observability.md](observability.md#redaction)). A task this process does not hold (a restart, another replica) is
rebuilt from the run record when its own user asks for it.

A new message's `metadata.mode` says what it does while another run of its context works here,
as `agent.run(mode=)`: `queue` (the default), `interrupt` (that run's task ends `canceled`),
`steer`. Any other value is refused (`InvalidRequestError`).

The next message on an `input-required` task resumes it, as the person it belongs to (another
user is told "this task is not yours to answer" and the task keeps waiting). The decision comes
from a data part `{"decision": "approve"}` when present; else the words `cancel`, `abort`,
`stop` cancel; an approval reads `approve`/`approved`/`yes`/`ok`/`allow` and
`reject`/`rejected`/`no`/`deny`/`denied`, or a data object as the edited arguments (its
`payload` field when it has one); anything else answers the question (a data part's `answer`,
or the text). A data part's `comment` is the reviewer's remark and `"remember": "run"` approves
the tool's later calls in this conversation, `"always"` in every conversation of the user, with
a memory service (neither is an edited argument; another `remember` is refused and asked again). The `input-required` status
carries the interrupt's `interrupt_id`, `reason`, `ui`, `options`, `multiple`, `expects`,
`ui_schema`, `component`, `props`, `payload` and `tool_call` as a data part. An answer that
cannot be read, or that does not fit the question or the tool
([interrupts.md](interrupts.md#answering)), keeps the task waiting and says why. A message to
a task that has ended, or is still working, is refused (`InvalidRequestError`), and a new task
never takes the id of an existing run. A new task is saved before its run starts, so a
`CancelTask` (or `GetTask`) naming it finds it at once. `CancelTask` cancels the run as
`agent.cancel` does: a working run stops (its tool call cut short) and ends `CANCELLED` with the
reason `cancelled by <user> (A2A)`; a paused one ends `CANCELLED` at once; the terminal state is
sent once, whichever of the stream and the cancel gets there first.

Push notifications go only to public https addresses — no credentials or fragment in the URL,
never `localhost` or a `.local`/`.internal`/`.localhost` name, every address the host resolves
to public (checked at registration and again at each delivery). The body is the protocol's
`StreamResponse`, signed `X-Trellis-Signature: t=<unix>,v1=<hmac-sha256 of "t.body">` with the
token the caller registered (agent-runs' webhook scheme), with `X-Trellis-Event:
a2a.task_update`, `X-Trellis-Delivery` and the token itself in `X-A2A-Notification-Token`. A
config without a token is not delivered to; a failing receiver is tried up to 3 times (0.2 s, then
0.4 s apart), logged, and never raised into the task. The signature is agent-runs' webhook
scheme, signed with `trellis.runs.webhooks.sign`; a receiver checks a delivery with
`trellis.runs.webhooks.verify_signature(secret, header, body, *, now=None, tolerance=300) -> bool`
(pip `trellis-runs`; a signature more than 300 s old or ahead is refused, a malformed header is
`False`).

**OpenAPI.** The A2A SDK serves its routes as plain Starlette routes, which FastAPI leaves out of
the app's OpenAPI document; on a FastAPI app the surface describes both under the tag `a2a` —
`GET {path}/.well-known/agent-card.json` (the `AgentCard`) and `POST {path}` (a JSON-RPC 2.0
request whose `method` is one of the protocol's: `SendMessage`, `SendStreamingMessage`,
`GetTask`, `ListTasks`, `CancelTask`, `SubscribeToTask`, the push-notification config methods,
`GetExtendedAgentCard`; answered with a JSON-RPC response, or server-sent events for the
streaming ones). The SDK's routes still answer every request; the descriptions never do.

Identity, the rule `serve_chat` keeps: by default the trusted `x-trellis-identity` header —
JSON `{"tenant_id": ..., "user_id": ...}`, set by the deployment's authenticating edge, at most
4096 characters, its tenant (when it names one) the key's. A JSON-RPC call without it, or with
one that is too long, not a JSON object, names another tenant or no user, is `401` with a
problem document, before the SDK reads it; nobody runs as anonymous. The card stays public.
`identity(context)` returns the user instead, for a deployment that authenticates another way
(then no header is required). The harness's own `a2a(url)` calls send the header for the run
they are made in.

## Calling A2A agents

`a2a(url, *, name=None, call_timeout=120)` is a remote agent: a `ReAct`'s sub-agent
(`subagents=[a2a(url)]`), a function target's tool (`agent.tools.call(a2a(url), message=...)`),
or an async callable anywhere (`await a2a(url)(message, user=..., tenant=...)` outside a run —
a remote question answered by `on_input=`, else `InputRequired`).

As a tool, a remote agent is one tool (`write`), named after its card (or `name`; unsafe characters become
`_`, at most 64), described by the card, taking `{"message": string}`. The card is read once;
each call is a `RemoteAgent` ([blocks/a2a.md](blocks/a2a.md)) as the calling run.
The message goes with the calling run's identity on the trusted-identity header (and the extension header) and its
thread as the context id, so a conversation between two agents is one thread on both sides.
The answer is the remote task's `result` artifact (several artifacts as a list), or its text.
A remote task that ends `failed`, `rejected` or `canceled` is a tool error the calling model
reads (`"<tool> failed: …"`), as is a remote agent that cannot be reached.

When the remote agent asks something (`input-required`), the calling run asks the same question
itself (`ask` is the `RemoteAgent`'s `on_input`), and the answer goes back on the same remote
task. If that pauses the calling run, the remote task is cancelled; the resumed run calls again and the journal answers the
question, so the remote agent gets the answer on its new task.
