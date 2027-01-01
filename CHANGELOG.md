# Changelog

What changed in each release of `trellis-harness`. The framework versions each release was
tested with are in [docs/versioning.md](docs/versioning.md).

## 0.7.0 — any provider: one route strategy, an auth strategy, a model's profile (unreleased)

### Fixed: an agent's engine can be changed between deployments

An agent may be wrapped over another engine (a `ReAct` that becomes a Claude agent, a function
that becomes an OpenAI Agents `Agent`) while its conversations go on: the next turn is given the
earlier ones, unless you gave the framework a store of its own (an OpenAI Agents `session` or
`conversation_id`, a graph's checkpointer): it then has the turns that store holds, and a list of
the user's earlier questions. From Claude to Kimi Code it was given that list alone: Kimi was
handed Claude's session. A Claude conversation whose last turn ran on an earlier release still
meets this once: no engine is recorded of that turn, so the first Kimi turn after the upgrade is
given the list alone, and the turns after it are given everything. Let one turn run on the new
release before you move such a conversation, if that matters.

A run *under way* on the old engine is now refused with `ENGINE_CHANGED`
(`trellis.harness.journal.EngineChanged`, a `ConfigurationError`) before its answer is taken and
before any tool runs. It used to be taken up by the new engine: some pairs failed with an
`AttributeError` once the answer was recorded, some asked again, and some made a write a second
time after a crash. So is an answer that would go on to another run on a changed engine: a
sub-agent's, waiting or still at work, or a background task's whose question the chat asks,
wherever that change is recorded before the answer is taken; where it is not, the answer is
honoured, as it was. That is so for a sub-agent's run found paused after a crash that its parent
has no record of: it is continued as before this release. A paused run still waits: cancel it, or put the engine back and
answer it; a run a crash cut ends `ERROR`, not retried. Finish or cancel an agent's runs under way before you
change its engine ([docs/runs.md](docs/runs.md#continuing-where-a-run-stopped)). The run's journal
records the engine it began on, and a run with sub-agents or background tasks the engines of its
harness's agents. A run begun on an earlier release has no engine recorded: it is not refused
itself, and its answers are taken up by the new engine as they were. A sub-agent's run that this
release started for it has its engine recorded: cut at work by a crash, and its engine changed by
the time its parent is run again with no answer to go on with, it ends `ERROR` with
`ENGINE_CHANGED`, which the parent is given as the sub-agent's failure.

### Changed: a declared `ask_user` no longer replaces Claude Code's or Kimi Code's own question tool

If you declare `ask_user` on a Claude or Kimi agent, its model now asks with its own
`AskUserQuestion`, and `ask_user` is not offered to it (said once per agent, an info log): a
framework's own feature is used as it is. The declaration still means what it meant for asking:
the run may ask though nobody is known to read it, its question waits as before. What changes for
such an agent: the interrupt's `source` and your hooks name `AskUserQuestion`; a question is a
choice with words as another answer, so no `kind` (`date`, `number`) or filled-in `fields`; the
model is not told how to use `ask_user`, and a prompt of yours that names it names a tool it has
not. To keep `ask_user` there, take the framework's own away (Claude's
`disallowed_tools=["AskUserQuestion"]`, Kimi's `[tools] disabled`). Answer the questions such an
agent waits on before you deploy this: resumed, its model is told to repeat a call of `ask_user`.
A tool you wrote yourself and named `ask_user` stays the run's ask, as before. This replaces "a
declared `ask_user` is it on every adapter" below, for these two.

### Fixed: Claude Code or Kimi Code without its own question tool can ask

A Claude agent whose options leave out `AskUserQuestion` (`tools` that do not name it,
`disallowed_tools` that do), or a Kimi agent whose configuration does (`[tools]`), was offered no
question tool at all: the harness held `ask_user` back for one that was not there. A run a person
reads is now offered `ask_user` there, as on every framework with no question tool of its own (off:
`without=["ask"]`). `Adapter.asks` takes the run's framework options beside the target.

### Fixed: a Kimi Code run nobody reads is not offered a question it may not ask

In a run nobody is known to read (started from code, queued, fired by a schedule) whose agent does
not declare `ask_user`, Kimi Code's `AskUserQuestion` was listed to its model and every call of it
declined. It is now off the model's list, as Claude Code's is. It stays listed, and declined, where
your Kimi configuration has a `[tools]` of its own, and while another run of the same user's on the
same server asks with it: they share one configuration.
This replaces "Kimi Code's own question stays listed" below.
### Changed: a kept result is told one reader, the framework's own where it has one

Which tool a model is told to read a large kept result with now follows from the tool it has
(`Adapter.opens_files`), not from the folder its framework works in. Claude Code with its `Read`
and Kimi Code open the file themselves, as before; a sandboxed Kimi's `read_file` is no longer
described as the reader too. A Claude agent whose options leave `Read` out, and an ACP agent the
harness has no profile of, were told to use file tools they lack: they are told `read_file`. A
result with a line over 5,000 characters (JSON on one line) is told `read_file` everywhere,
since a file tool that pages by lines cannot page within one. `read_file` still answers any kept
result's path.

### Fixed: two users of one working folder shared the copies of their large results

Claude Code and Kimi Code read a large kept result as a file under `.results/` of the folder they
work in. It was named by its content alone and open to every account: two users of one folder with
the same result had one file, and the run that ended first took it from the other. Each
conversation now has a folder of its own there (`.results/<conversation>/.results/<id>`), it and
its files open to their owner alone and each file written whole, removed as its runs end. The
copies of a chat's kept files in `.files/` are open to their owner alone too. A chat begun before
this release that names the old path reads it with `read_file` or `query_result`; its own `Read`
does not find it there.

### Fixed: a long command typed by a Kimi Code model took the machine's memory

While its model writes a call's arguments, Kimi Code sends each piece with all those before it. A
run kept every one of them to its turn's end, so its memory grew with the square of the
arguments' length: a command of 200,000 characters, a table typed out, took 6.5 GB. They are let go
now as they are read, for every ACP agent; the same run holds a few megabytes.

### Fixed: a call of a tool the run does not offer left no trace

A model that called a tool its run does not offer (one it made up, or one an earlier turn had) was
told so by its framework, and the run kept nothing of it: no entry on the stream, no step. On every
adapter it is now a refused call like any other: its four entries on the stream, and one step of the
run's record saying `ToolNotFoundError` with the words the model read. As for every call refused
before it is decided, no hook sees it and it is not counted against the budget, and a run whose
model went on still ends as a success. On LangGraph and the OpenAI Agents SDK the same such call
made three times in a row is stopped as a loop, as a harness tool's is. The harness wraps your
`RunConfig.tool_error_formatter` for it; what yours says is what the model reads.

### Breaking: `results` is no name of `without=` any more

Every run keeps a tool result too large to read and offers its model `read_file` and
`query_result` over it: the harness's readers cannot be turned off. `without={"results"}`, which
this version had for a while, is refused like any word that names no part (`ConfigurationError`,
naming the ten there are).

A run stored without a part the version that takes it up does not have ends with a
`ConfigurationError` naming it, once a person answers it or a worker claims it, before its agent
does anything more; it can still be cancelled. The name was left out and the run went on with the
part on, nothing said.

### Fixed: a tool behind Code Mode that the memory context names is said to be reached by a script

The memory context may name a tool behind Code Mode, as the next step or a learned skill's step.
The model is not offered that name, and a small one called it all the same, which is refused. A
line beside the context now says that those it names are called inside an `execute_tool_code`
script, `server-tool` as `server.tool(param=value)`.

### Fixed: a run agent-runs ended first ends with agent-runs' reason

A run whose hold lapsed while agent-runs could not be reached is ended there (`holder_lost`). An
attempt that then came to its own end before a refused heartbeat stopped it had that end refused,
and raised the refusal: a chat read "cannot move from ERROR to SUCCESS", and what the agent said
was missing from its conversation. One a refused heartbeat or event stopped first told its chat
`cancelled`, with no error (its result too, but for a `TIMEOUT`). Either way the run now ends with
the status and the error agent-runs recorded, in its `RUN_FINISHED` and its result, and what was
said is kept in its conversation.

### Fixed: the host isolation layer makes no folder on the host

A command in a `HostSandbox` workspace finds the run's own folders at `/outputs`, `/skills`,
`/files`, `/large_tool_results` and, for Kimi Code, the folder it works in. The layer made each path
the host had no folder at on the host's own filesystem, and it stayed there, empty. Such a path is
now made in the command's mount namespace alone, after every filesystem of the host's is read-only
to it. A service that isolates commands inside a container of its own needs `SYS_CHROOT` for it,
which Docker gives by default, else each command fails, saying so; Docker's default seccomp profile
is enough. The empty folders earlier versions left are yours to delete.

### Fixed: a closed harness leaves no typed tables in the temporary folder

`query_result` keeps each text's typed tables in a `trellis-typed-*` folder of the process's, which
stayed until the process exited, its harnesses closed long before: a service that opens and closes
one went on holding its users' rows on disk. The folder now goes with the last harness of the
process to close. Two threads that each kept the process's first table at once made two folders,
one of them forgotten: they now make one.

### Fixed: a person's answer reaches the model a function or a graph asks again

A function, and a graph with no checkpointer, run again from their input when a run resumes. A
model asked again could decide otherwise: it asked its question in words instead of calling
`ask_user` again, and the run ended `SUCCESS` with the person's answer read by nobody. The
run's context (`agent.context` for a function) now says which call the person answered about,
as a resumed Claude or Kimi session and an OpenAI agent are told.

### Fixed: a chat's turns replayed from the spool are stored in order

A stopping process writes the turns it could not deliver to the spool as its workers give them up,
and the next one replayed them with several workers at once: one chat's turns could reach memory out
of order, and stay so (seen with 100 chats on a busy memory service: 1, 3, 4, 5, 2). Each spooled
turn now carries when it was queued, and is replayed after its chat's earlier ones.

### Fixed: a close with every write stuck keeps the writes queued behind them

With every writer in a call that did not stop when cancelled (a memory service that hangs), a
closing harness kept the writes in the writers' hands and dropped those still queued: not delivered,
not in the spool, not counted. Those are now given up as any other write a stopping process could
not deliver: kept in the spool, or counted lost and logged where they cannot be.

### Fixed: a process killed while it replays the spool loses none of it

The spool file was removed before its writes were delivered, so a process killed during a replay
took them with it. A replayed write now leaves the disk once it is delivered (or refused, or kept in
the spool again), and the next start replays what a killed process left, files left by earlier
versions included. One killed between a delivery and its note on disk sends that write again, which
the memory service stores once. `trellis doctor` counts the writes still to deliver.

### Fixed: a write spooled as another process claims the spool is kept

A process could add a write to the spool file just after the next one (a rolling deploy) had claimed
and read it: the write went with the removed file, and nothing said so. A process now adds a line, or
claims the file, under the file's lock (`flock`, where the system and the file system have it).

### Fixed: a new agent's first message is read by its own model

Where the framework calls its model itself (LangGraph, Deep Agents, Claude Code, a function), the
harness learns the model from the run's first reply and tells the memory service, which reads the
turn's message with it. It told it in the background, beside writing the turn: memory could read the
message first, with no model, and put it off a minute. It is now told before the turn is written,
for at most 5 seconds; past that in the background, as before.

### Fixed: a query of a text typed before, after the process's temporary folder was removed

`query_result` keeps each text's typed tables as Parquet in one temporary folder for the
process's lifetime. Removed meanwhile (a temp cleaner, a test rig clearing its temp folder),
every later query of a text typed before failed (`No such file or directory:
'/tmp/trellis-typed-…/1.parquet'`). Such a text is now typed again, and the folder made again.

### Fixed: a `SandboxAgent`'s `load_skill` names only the folder the skill is in

In the SDK's own sandbox its note named the harness's `/skills/<name>/` first, a folder that is not
there, and a model ran a script by it. It now says the skill's true folder, and names
`/skills/<name>/` only where the skill's own text does, as what it means there.

### Fixed: a killed process left the rows its queries typed in the temporary folder

Every process made a `trellis-typed-…` folder as it imported the harness, removed only by an
orderly exit: a killed one left it, with the rows of its users' results. The folder is now made at
the first table kept, and its process holds a lock on a marker in it while it lives. A worker as it
starts, the next process to type a table, and any harness as it closes remove the folders whose
lock is free. One with no marker is never removed, however old: a process of an earlier version may
still use it. Those that earlier versions left behind are yours to delete once no such process runs.

### Fixed: a chat's turn keeps its folder when the reaper is still deleting the old one

A chat idle past its days (`IDLE_DAYS`) whose next turn began while the reaper was removing its working folder
made the folder again at the same path, and the removal then took the new one too: the turn
failed (`FileNotFoundError`), or lost what it had written. `LocalFolders.delete` now moves the
folder aside and removes its label in one step, then deletes the files; and it leaves a folder
whose label a newer turn has written since the reaper listed it (several workers on one root).

### Fixed: an OpenAI agent's `apply_patch` call with no such tool no longer ends the run

A `SandboxAgent` built without `Filesystem` is still told by the SDK's prompt to use
`apply_patch`, and its call ended the run (`ModelBehaviorError`): the SDK raises for a call of
that name, and for any unknown custom tool's, before it reads `tool_not_found_behavior`. The
model a run calls now hands such a call to the SDK as the plain call of an unknown tool
(`openai_sdk.answering`), so the model reads that it was not found and goes on, as for any other
made-up tool. No tool is added; `raise_error` still ends the run; your model object is unchanged.

### Fixed: a long chat's replay stays under where `ReAct` on Deep Agents summarizes

With memory off, `ReAct` with a Deep Agents capability summarizes from 85% of the window, and the
replay of the chat was sized to 95% of it. At 32,000 tokens the rest of the request took the
difference; from about 200,000 the replay alone was past it, so each turn of a long chat paid for
a summary that ended with its run. The replay is now sized under the target's own share
(`summarized_at`). The `context_fit` warning no longer names `turns` where only the tools were
narrowed (that summarizer's turns are its own).

### Fixed: an OpenAI agent's chat is kept to its model's window, and turns left out are said

With memory off, an OpenAI Agents SDK chat was replayed within 16,000 tokens (the bound for a
model whose window is not known) on a model of 1,000,000: its first turns were gone, unsaid. The
harness never asked for the window of a model the SDK calls. It now looks it up by name through
the lookup the LangChain agents use (`gateways.known_window`: LangChain's profile, else the
harness's own model route), so the replay, the memory context's budget and the replayed
transcripts are sized by it as on `ReAct`. A long chat's requests are larger for it. On every
adapter, whenever the chat's oldest turns are left out of the replay, the run gives an
`earlier_turns` warning, once, naming how many are kept and why.

### Fixed: Kimi Code's own compaction is said on the run's stream

Kimi says nothing over ACP when it summarizes its session's history; only its log does
(`context.apply_compaction`). The run now gives the same `compaction` warning it gives for Claude
Code's, with the log line's counts and none of the summary's words.

### Fixed: a request over the model's context window has one error code on every framework

Only `FitWindow`'s own finding was `CONTEXT_TOO_LARGE`: a provider's refusal carried the name of
its client's exception (`AnthropicContextOverflowError`, or `BadRequestError`, that of any other
400). The pipeline now reports such a refusal as `CONTEXT_TOO_LARGE`, not retryable, with the
provider's words as its message, whichever framework made the call (`budget.refused_size`, the
one reading `FitWindow` has too).

### Fixed: a run stopped at `max_steps` ends `PARTIAL`, not `SUCCESS`

`ReAct` and `middleware()` at their step limit answer with one more call, and the run was
recorded as a success: a schedule, a calling agent and the UI read unfinished work as done. The
limit is now the run's spent budget of steps (`Runtime.budget_spent`, set by
`middleware.AnswerAtLimit`), so the run ends `PARTIAL` with `BUDGET_EXCEEDED` naming the limit,
as at the OpenAI Agents SDK's, Claude Code's, Kimi Code's and LangGraph's own limits. The answer
and the `step_limit` warning are as before. A sub-agent's limit does not end its caller's run:
the caller's model reads the answer it gave there, and why it stopped, where the run of any
agent stopped at a limit was an error in its answer's place.
### Fixed: the turn Claude Code or Kimi Code runs by itself after background work can act

Asked for "an analyst, then a writer", Claude started the analyst in the background, promised
the file and ended its turn. Once the analyst was done, Claude Code went on in a turn of its
own, and the harness refused every call of it: no run was under way to decide them. The file
never came. That turn's first call now begins a run of the chat's own, in the chat's line,
that answers for the rest of it: its calls are governed and recorded once, may pause for a
person, its `outputs/` files are kept for the user, and its answer reaches the chat. Kimi
Code's own turns go through the same mechanism (`bridges.live.Own`). What Claude or Kimi says
after a background shell command, which reached nobody, is told by such a run too. Where no
run can answer (the chat waits for a person, a message came first, more than 4 outcomes in a
row, no room) the call is refused and the next run says so, as before. How the frameworks run
their background work is unchanged. A turn of a live Claude session whose reply and result
came together while the run was busy no longer ends without its answer.

When a second background sub-agent ends while Kimi's own turn for a first one is under way,
Kimi ends that turn after its step and goes on in another that answers for both. The two are
one run of the chat's own: before, the first was a run that failed with "the run ended with no
answer". And with runs kept in process, a turn that began and ended between two looks of the
chat's thread stream showed its answer and not the file it kept: its files are announced at its
end, from the file store, once each.

### Fixed: skills given to an agent are never lost unsaid

Where a framework has no skills slot of its own, the harness gives an agent's skills as two
tools, `list_skills` and `load_skill`, among its sources. An agent whose `sources` were replaced
after `h.wrap` lost them: its runs succeeded with no skill offered or listed, and nothing said
so. `h.wrap` now records that the skills go through the tools, and a run that has neither fails
with `ConfigurationError`, saying they were removed, before the model is asked. One check for every adapter (`skills.told`); an agent with no skills, or whose
framework has its own slot, is as before.

The harness did this itself to a `ReAct`'s Deep Agents sub-agent working in the background: it
was given its parent's sources in place of its own, so a compiled sub-agent with skills
(`ReAct(skills=)`) lost them, and one with none was offered its parent's `load_skill` but told
"this run has no skills". It now keeps its own skills, else has its parent's (`skills.share`).
### Changed: no file a run writes for its user is lost without a word, on every adapter

A file in a folder inside `outputs/` (`outputs/reports/summary.html`) is the user's too: kept,
announced and served under its path's parts joined by `-` (`reports-summary.html`), each part a
safe file name (a `..`, hidden or unsafe part is left behind with a warning, as an unsafe name
was; the 50 MiB limit stands; two paths that would share a name keep the first). It was left
behind silently.

A file the run wrote beside `outputs/`, in the place it works in, now reaches the user by itself
when the answer names it: one mechanism for every adapter (`sandbox.delivered`), in the run's
sandbox or folder (Docker, the shared container, a provider of yours), Claude Code's and Kimi
Code's folder, the OpenAI `SandboxAgent`'s own sandbox and a Deep Agents graph's own state,
whichever tool of the framework's wrote it, before a pause or after. "Names" is the file's own
name as a whole word, in any case, or the name of the folder it is directly in; at most 20 files
a place, those named by their own name first. The same names, limit and refusals as a file of
`outputs/`. Never given: a link, a hidden folder's file, one outside that place (`/tmp/x`,
`~/Desktop/x`), one the run did not write — in a `cwd` of yours, one no call of the run names.
Each of those the answer names is said in a `sandbox` warning on the stream and in the run's
log ("Written outside outputs/, so not given to the user: /tmp/report.html."); a scratch file
the answer does not name is neither given nor said. A failed run gives nothing.

The model is told after the call where its framework has a channel for a note: the harness's
shells, Claude Code's own tools (its `PostToolUse` context) and the `SandboxAgent`'s shell read
"Not in …/outputs/, so given to the user only if your answer names it: chart.png."; Kimi Code's
calls have no such channel. "No file is in …/outputs/ yet" goes on "write the user's files
there."; Deep Agents' scratch note says the user is given a copy only if the answer names it (it
said they could not open it). Claude's and Kimi's tools, prompts and permissions are unchanged.

### Fixed: runs that end together in one working folder

Two runs sharing a `cwd` (a parent and its sub-agent, two sub-agents at once) both swept its
`outputs/` as they ended: a file reached both users, and the second run raised
`FileNotFoundError` and never finished. Each file now reaches the user of exactly one run: the
one whose calls name it, else the first to end; a run moves a file out before it keeps it, and
one not kept goes back. Any error in keeping a run's files now ends the run `ERROR`
(an unreachable sandbox service's own error left it unfinished too).

### Changed: Claude Code's messages to other agents and agent teams are offered

`SendMessage`, `ListAgents`, `TeamCreate` and `TeamDelete` were added to every query's
`disallowed_tools` (`UNHELD_AGENTS`), whatever the team's own `env` said. They are now
offered as Claude Code has them (the owner's call); a team's own `disallowed_tools` naming one
still turns it off. Each call goes through the governance hook and is recorded as any
built-in's: `ListAgents` reads and runs unasked, `SendMessage` is a write (run announced, a
person answering where Claude Code's own permission check asks), and `TeamCreate`/`TeamDelete` — removed names in the bundled CLI, an older
CLI's agent-teams tools — say nothing of what they do, so a person approves each call. Every
Claude Code a worker starts is one OS user's: `ListAgents` lists, and `SendMessage` can reach,
that user's other Claude sessions, another tenant's runs among them on a shared worker;
isolate tenants by worker. Messages other sessions send in stay refused
(`crossSessionInbound: refuse`).

### Changed: on Claude the team's tools are left to Claude Code's tool search

Every tool the harness's server listed but the gateway's MCP tools was listed loaded
(`anthropic/alwaysLoad`), the tools the agent's builder declared among them. In an A/B on real
runs (60 per variant), the right skill was opened with `Skill` before the first data tool, and
the answer passed, in 30 runs with them loaded and in 46 with them left to Claude Code's
`ToolSearch`; the control of ordinary skill cases held. The team's tools on the server — those
the agent's toolbox lists: its builder's and the gateway's for the virtual key, but the shell
the harness gives by itself (`Agent.teams`, one rule: no list of names) — are now left to the
search, as a team's own MCP servers' tools are. The harness's own (`list_runs`, the schedule
tools, `read_file`, `query_result`, memory's) and the app's front-end tools stay listed loaded,
up front. A builder-declared `ask_user` is the team's too. No wording changes.

### Fixed: a hand-built graph that binds the schedule tools is told the user's day

A graph built by hand binding `h.harness_tools()` was told only the folder its commands work
in; never the day and hour in the user's zone nor the schedules' rules (`schedules.dated`),
which every other arm is told after its instructions. A real run asked in Kolkata after
midnight ran `date` in a UTC shell and set "tomorrow" a day early. Where the graph binds a
schedule tool, the run's note now carries them; a graph that binds none is told as before.

### Fixed: a schedule in the zone the user's app gives is not confirmed again

A model that passed the zone the user's app gives (`Asia/Kolkata`) and marked it `inferred`
had the user asked to confirm a zone their own app supplied; only a call that passed no zone
was spared. A zone equal to the app's is now the user's own; any other is still confirmed.

### Fixed: a hand-built graph given a sandbox of its own runs its bound shell there

A graph that binds `h.harness_tools()` (the harness's `sandbox_exec`) and whose run is given a
sandbox of its own (`sandbox(provider).tools()`) had two tools of the name; its `ToolNode` ran
the harness's, which answered "sandbox_exec is not this agent's", so the given sandbox was never
used unless host commands were denied. The harness's shell is the fallback: it now runs the
command in the run's own sandbox (decided once, as the call it is).

### Fixed: a file is streamed where a recent `gcsfs` cannot sign its link

A GCS store whose credentials cannot sign a URL answered the file route with a `500`: a recent
`gcsfs` raises `ValueError` ("Cannot sign URL without signing credentials") where an older one
raised the `AttributeError` the harness caught. Either now streams the file, said once.

### Fixed: `~` in the harness's own host shell is the run's folder, not the service's home

A command of the harness's own shell on this machine (`sandbox.code_for`'s folder) kept the
service's `HOME` and `TMPDIR`, so a model's `cd ~` or `~/review.json` left files in the
worker's home (seen: `~/review.json`, `~/Desktop/report.html`). A command's `HOME` is now the
run's folder and `TMPDIR` its `.tmp`; Python's user packages, the caches and git's identity
still point at the service's own unless its environment names them. Claude Code's and Kimi
Code's own shells, and the isolation layer (which already did), are unchanged.

### Fixed: a child table of a nested JSON result joins its parent on a column it shows

A child table's `parent` held its parent's row number, which the parent table did not show,
and the note did not say what `parent` was: real runs spent their turns on joins of
`parent` to `id` ("Could not convert string 'ORD-00001' to INT64") until their turn limit. A
table of rows with child tables now shows its own `row` first (from 1; a child table's is its
parent's, a dot and its place in its array, `3.2`, so a grandchild names one row of its table
where it named a place shared by every parent's), and the note says "its parent column is the
row column of <table>" (or the key column of a map). `query_result` and the UI's tables and
pages routes show the new column; nothing else of their tables or rows changes.

### Fixed: a reply reserve past the model's window is said as that

Where the reply a call reserves (`max_tokens`) was as much as the model's window holds, the
request's room came out at zero or below and the run failed with `CONTEXT_TOO_LARGE` "the
instructions and the user's message alone are about 245 tokens, more than the -196 this
model's window holds". It now says the reply reserved and the window's figure, and what to
change; no room is ever printed below zero.

### Fixed: the tables route says a result read whole has no tables, not that it is gone

`GET .../results/{ref}/tables` of a result the model read whole answered `404` "no result X of
run Y" while the whole-result route served it, so a screen read the result as gone. It stays a
`404` (nothing was kept to page), now saying the result has no tables and that the
whole-result route serves it.

### Fixed: skills on an OpenAI agent reached by a handoff or an agent tool are found

The harness looked for an OpenAI run's skills on its first agent only, so an agent it handed
off to (or one an agent tool ran) that carried `skills.function_tools(src)` was answered "this
run has no skills" by its own `load_skill`, and told no listing. Each agent of a team now has
the skills it carries itself: its tools read them, its instructions are followed by their
listing, and its commands find their folders; an agent that carries none is offered no skill
tool and told none, the first agent's included (whose listing every agent was told). Agents
of a team may carry different sets; two different sources of one label are refused at
`h.wrap`, as is a second set on any one agent of the team.

### Fixed: Kimi Code's model reads why a sandbox call failed

A read, write or command that the run's sandbox failed reached Kimi Code's model as "Resource
not found" (every failed read) or "Internal error" (a write, or a command whose sandbox could
not be made ready), so it could not tell what went wrong. Only a file that is not there is now
"Resource not found" (the providers raise `NoSuchFile`, a `ToolError`); any other failure is
answered in the sandbox's own words, and a command whose sandbox failed ends with them as its
output.

### Fixed: the shared Docker sandbox says once why it cannot launch a command

On a stock Docker host (Ubuntu's, GitHub's runners) Docker's default AppArmor profile denies
the mounts the isolation layer makes for each command, so every command, read and write of
`sandbox()`'s default provider failed with `unshare: cannot change root filesystem
propagation: Permission denied` (27 of 27 real runs). A tenant's container is now probed once
when a process first uses it, with the same `unshare`, mounts and `setpriv` a command needs;
one that cannot launch a command refuses the run at its creation (`ConfigurationError`, the
error quoted, the remedy named). The profile is the deployment's explicit choice:
`SharedDockerSandbox(apparmor="unconfined")` or a profile of its own (default: the daemon's;
the trade-off is in docs/sandbox.md).

### Fixed: a graph built by hand is told where the user's files go, and a file written outside the folder is named

A graph built by hand (no `middleware()`, not a `create_agent` graph) binding the harness's
shell from `await h.harness_tools()` was never told that the files it writes directly in
`outputs/` are given to the user: the harness adds nothing to such a graph's instructions,
where every other arm is told it (`schedules.dated`). Asked for a report as an HTML file, a
real model wrote it to `/tmp` or `~/reports/` and gave the user that path; no file was
delivered (4 of 11). The run's note before the question now carries the same sentence
(`sandbox.worked_in`) wherever the target's tools are fixed and bind the harness's shell
(`Agent._folder_said`); a graph that binds no shell is told nothing of one. Claude Code,
Kimi Code and the OpenAI Agents SDK keep what they were told.

The harness's shell, on every arm that runs it (`sandbox_exec`, `ReAct`'s and Deep Agents'
`execute`, the OpenAI SDK's `ShellTool` on the run's folder), named only a file a command left
under the working directory. A command that names a path outside it (`/tmp/...`, `~/...`)
that is now a file changed lately is told with its result that the file is not the user's,
once per file (`SandboxSource._outside`: one look at the named paths only, only when the
command names one). A command that names none (`ls`, a calculation) is told nothing, as
before. Claude Code's and Kimi Code's own `Bash` and `Write` are not the harness's shell and
are unchanged.

### Fixed: a long-lived process no longer keeps every approved run's attempt

Three process-wide tables keyed weakly by an object kept a value that reached that object, so
neither was ever freed: a LangGraph model step's calls (`middleware._STEPS`) holding the
exception a write's approval paused on, whose traceback held the attempt; a `SandboxAgent`'s
sessions (`openai_agents._LEFT`), whose hooks held the attempt; a Claude server's tools
(`convert.claude._SERVED`), whose live session held the server. A run whose write was
approved, on `ReAct`, `middleware()`, a `SandboxAgent` or in a Claude conversation,
kept its attempt, its agent and everything they reached for the life of the
process (one `Harness` serving 250 approved `ReAct` runs: 250 attempts kept, RSS +133 MB; now
none kept, RSS +27 MB). The three now keep their values on the object itself (`bounded.Attached`),
freed with it.

### Fixed: a sandboxed Kimi's files reach the user with a sandbox that shares this disk

A sandboxed ACP agent (Kimi) works at a path of this machine, linked in the sandbox to the
sandbox's working directory, whose `outputs/` the user is given. With a provider whose sandbox
shares this machine's disk, the path was already there (the agent's own working folder), the
link was skipped without a word, and the files it wrote never reached the sandbox's `outputs/`
(the user got none). The path is now the sandbox's directory by construction: an old link or
that folder is replaced by the link, what the folder held copied over first; a file that
differs, or no link possible, fails the run saying why — never a folder beside the sandbox's.

### Fixed: what the model marks assumed in a schedule is confirmed, whatever its cron

`schedule_task` promises that what the model assumed (`inferred`) is confirmed by the user in
one question. It was asked only for an assumed exact time ("30 9 * * *") or zone: an hourly
schedule ("0 * * * *") with an assumed time, or assumed days, condition or end, was made
unasked. Anything marked assumed that the user did not say is now put to them, whatever the
cron's shape; nothing marked assumed is made at once, as before.

### Fixed: an OpenAI `SandboxAgent` with very many skills is told the `load_skill` it has

Past the skills listing's limit, an OpenAI `SandboxAgent` was told "load_skill(name) reads
one" while the only `load_skill` it was offered is the SDK's own, which takes `skill_name`
(the harness's of the same name hidden behind it): a call by `name` was refused. The run now
names the framework's own `load_skill` by its argument and is given `list_skills` alone,
which the SDK has no equivalent of.

### Fixed: a graph built by hand that binds `list_runs` is told to read other chats with it

A graph built by hand that binds the harness's tools (`list_runs` among them) was told the
user's other conversations "cannot be read here", as only the tools the run offered by name
were looked at; a model then answered it could not see a chat it could have read. What the run
is told of reading other chats now follows the same test as how it reads this chat's older
turns: `list_runs` among the run's tools, or bound in the graph.

### Fixed: an alike schedule updated is the schedule asked for, every field of it

Confirming an update of a schedule the model judged alike changed its time, zone, task and
condition only: the report mode, the end and the run time limit asked for were dropped (a
report "every_time" stored as "until_clears", and the user told so). The update now carries
every field of the schedule asked for, from the same fields a new one is made of; a schedule
made in chat records its report mode even as the default.

### Fixed: the model is never told of `query_result` before its request offers it

A run whose results the harness keeps was told, after its instructions on every call, that
"query_result ranks, sums or counts all its rows exactly", also before any result was kept,
when `query_result` is not offered (a sub-agent answered that it was not in its toolset, and
summed in Python). Before a reader is offered the line now says that a large result is kept
whole and a tool to rank, sum or count its rows is then offered, naming none; a request that
offers `query_result` is told it by name, as before.

### Fixed: a reader that raises fails its call, not the run

`query_result` and `read_file` were answered outside the path every other tool call runs
through, so an error nobody expected inside one (H41's `_csv.Error`) ended the run. A reader's
call now runs as any call does (`tools.base.execute`): one that raises is a failed call, its
error class on the run's steps, the `on_error` and `after_tool` hooks told, the model reading
what failed — and the run goes on. A pause or a cancellation still goes through.

### Fixed: a run resumed after an approval binds a table by the name it was told

A run that kept a result (its table told by its tool's name) and then waited on an approval
was refused that name after its resume ("no table big_candidates …: its tables are
result_10"): the tool a result came from was known to the attempt that kept it alone. The name
a kept result's table is told by is now kept with it in the journal (`Journal.named`), which a
binding, a click and the tables route all read. A call replayed from the journal on a resume,
whose stored output comes back with its keys in the run store's order, is the same kept result,
not a second one under another name (`Journal.alike`).

### Fixed: a kept result with a field past 131,072 characters no longer ends the run

With a sandbox, `query_result` counted the rows of the CSV it keeps for code by parsing it back
with Python's `csv` module, which refuses a field past 131,072 characters: the call raised
`_csv.Error` and the run ended. The rows are now counted as they are written, and every CSV the
harness reads (`query.csv_rows`) reads a field of any size whole.

### Fixed: a click's result is replayed once, not again as its turn's answer

A click's turn (the calls route) answers with its call's output, which the front end shows. A
later turn's replay said that output twice: in the call's result (or the steps list) and again
as the turn's answer, whole (63,159 characters beside a tool message cut to 2,000; 5 clicks
were 49% of a later request on ReAct). The replay now says the result in the call's steps
alone, on every adapter the harness replays for (`conversation.ended_here`, `pipeline._reported`);
what the front end receives is unchanged.

### Fixed: an OpenAI `SandboxAgent`'s `load_skill` answers the path its commands find

A `SandboxAgent` whose commands run in the harness's sandbox (`sandbox_exec`, local or remote)
was told its loaded skill was at `.agents/<name>`, the SDK's own workspace, which that shell
never sees; the skill was at `/skills/<name>`. `load_skill` now answers `/skills/<name>` there
(`sandbox.holds_skills`), and `.agents/<name>` where the commands run in the SDK's own sandbox,
saying that the skill's `/skills/<name>/` paths are there.

### Fixed: one freshness note per request; a kept earlier result is redrawn with no new call

A graph whose checkpointer keeps the thread was sent two freshness notes after its question when
the steps list said a turn its thread does not hold (a calls-route click's turn, the turns before
a restart): the middleware's for the thread's earlier results and the run's context's for the
listed ones, a tool named in both. The request is now sent one note naming the tools of both, in
the order met, each once (`snapshots.with_note`). Where an earlier result of a tool the note
names is kept, the note also says "To show, narrow or redraw what was already fetched, no new
call is needed: name its kept result in a data reference or a query."; elsewhere it is as before.

### Fixed: a large result of a team's own MCP server is kept on Claude and Kimi

Claude Code and Kimi Code call a team's own MCP servers themselves; the harness saw their results
only afterwards and kept none, so `query_result` and `read_file` could not read them and the
model read a large one whole. On Claude, a result past `results.MAX_CHARS` is now kept in the run
in the call's `PostToolUse` hook (`results.readable`, as a harness tool's) and the model reads the
harness's stub, given as the hook's `updatedToolOutput` (Claude Code 2.1.325 takes it for an MCP
tool: `tests/contract/test_native_claude.py`). On Kimi (ACP), a result past what its model reads
whole (`Profile.results`) is kept in the run; ACP has no way to replace a result after the agent
ran the call, so the model still reads Kimi's own. A shorter result is unchanged on both, and
nothing of it is kept.
### Added: a large result's rows in a UI tool's call, by reference, and events on them as governed calls

A UI tool's call may hold a data reference where rows belong (`{"trellis/rows": {"ref",
"table", ...}}`): the call is decided on what the model wrote, then the tool runs with the
table's first page in place, and the `CUSTOM` event `bound_rows` says where each reference
stood. The client pages the rest with `GET {path}/runs/{run_id}/results/{ref}/tables[/{table}]`
and sends an event on what the call put on the screen to `POST {path}/runs/{run_id}/calls/
{call_id}/actions/{tool}`, for the run's own user: one call of the agent's tool by a turn of the
run's conversation, through the bridge as every call (an approval pauses that turn). Its data
references may name the rendering run's results after it ended or while it waits on the user.
A later turn is told the large results its chat's earlier turns kept (path, tool, when; the newest 10),
so it can name one without calling the tool again. A run with no such call is as before
([tools.md](docs/tools.md#rows-of-a-stored-result-in-a-ui-tools-call)).

### Fixed: a large structured tool result's preview is valid JSON

A dict or list tool result over the preview's 2,000 characters reached the stream (and the run's
trajectory) as its Python `repr` cut mid-token. It is now a copy cut at its entries, valid JSON,
and `TOOL_CALL_RESULT` says `truncated: true`; it also carries the outcome's `artifacts` and an
MCP result's `_meta` (as `meta`), which the MCP converter used to drop. The model still reads
no `_meta`. A shorter result is sent as before.
### Added: every table a nested JSON result holds, its outline and its pages

`query_result` read only the arrays of objects at a JSON result's shallowest depth: rows held
deeper (an allocation result's 24k `row_data` under a `table_config.columns` array) were no
table. Every table a result holds is now read from its structure — arrays of objects at any
depth, maps keyed by id, arrays inside rows (child tables), arrays of arrays, column-wise data,
an object of values — each by its last key, or its dotted path where that is taken; tables read
before keep their names. `query.outline_of` (a fixed-size outline for the model),
`query.page_of` (a table's page for a screen, built without SQL from the caller) and
`results.stored` (a kept result by its content name) are new; `views` holds their shapes.

### Changed: a JSON result of any size is read as tables, a query loads what it names

A JSON result was read as one JSON value: 10 MB of nested JSON took 6.6 s and 700 MB, 30 MB ran
out of DuckDB's memory. A result of at most 64 MiB is now read whole by Python, a longer one
streamed by ijson's C parser (`ijson>=3.3,<4`, a required dependency), in memory that grows
with its shape, never its rows; its rows are written once, and each table is typed into zstd
Parquet when first read, kept on disk by the result's content. A query loads only the tables
its SQL names (10 MB of nested rows: 0.9 s, main 1.1 s), so one large or broken result no
longer fails every query of the run: it fails those that name it, naming it. An array of
empty arrays holds no table, a map keyed by one id is a map, an object of 20 objects or more
is one table, two tables with one dotted path have two names, and a page's cursor pages only
its own page.

### Changed: a large result is stored by reference, in parts

A kept result of 80,000 characters or more was saved whole in every journal segment and handed
on whole as one artifact when the run ended. Past the run store's 50 MiB artifact bound it was
not handed on at all. It is now stored as the run saves: zstd, in parts of at most 50 MiB, each a
run artifact. The journal keeps only its reference (`ResultRef.ref`, `size`, `parts`;
`Journal.stored`). Measured with LocalRuns, a 12 MB result's journal payload went from 246 KB
to 490 bytes. A missing or corrupt part is a typed `ResultPartError`. `results.stored(harness,
tenant, run_id, ref)` reads a run's result by its reference. Smaller results are kept as before.

### Fixed: two parts of one result with the same view name no longer fail every query

A result whose parts made the same `result_<key>` view twice failed every query over it
(`View "result_..." already exists`); the first keeps the name.

### Fixed: a sandboxed Kimi reaches its model behind a proxy or a company CA

A Kimi (ACP) run given a sandbox started Kimi with `PATH`, `LANG`, `LC_ALL`, `TZ` and the agent's
own `env` only (`acp.SANDBOXED_ENV`), so that no credential of this machine's reaches it. That
also dropped how this machine reaches the network: on a machine whose HTTPS goes through a proxy
or a TLS-inspecting gateway with a private CA, Kimi (a Node program) failed every model request's
TLS handshake, and every turn of the r7 `kimi-remote` arm ended `provider.connection_error` with
0 model calls. The sandboxed process now also keeps the proxy and certificate-authority variables
that are set (`acp.NETWORK_ENV`: `HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY`, `NO_PROXY`, each in
both cases, `NODE_EXTRA_CA_CERTS`, `SSL_CERT_FILE`, `SSL_CERT_DIR`, `REQUESTS_CA_BUNDLE`,
`CURL_CA_BUNDLE`) and no other variable. Kimi's process runs on this machine; its `Bash` does not
pass its environment on to the commands it runs in the sandbox. A proxy URL can carry a user and
password; such a proxy's credential now reaches the sandboxed Kimi process.

### Fixed: an OpenAI agent handed off to with no shell is told nothing of commands

On the OpenAI Agents adapter, what a run is told of its working folder ("Commands start in your
working folder…", `sandbox.DELIVERED`) was said after every agent's instructions, the agent a
run hands off to included, though one given only the harness's own tools has no tool that runs
commands (`openai-remote` `native-handoff`: the writer was told it, offered only the schedule
tools and `list_runs`). It is now said only to an agent offered the run's command tool
(`results.coding_tool`); another is told the rest as it was (`schedules.dated(commands=False)`).
No wording changes.

### Changed: on Claude the harness's own tools and the app's are listed loaded, up front

Claude Code defers an MCP server's tools behind its `ToolSearch` unless a tool's `_meta` says
`anthropic/alwaysLoad`; the harness marked only the app's and the agent's builder's tools so,
and left its own (`list_runs`, the schedule tools, `read_file`, `query_result`) to the search.
In the r7 run the search returned plan-mode tools and never `list_runs`, which the harness's
note names (2 failed turns), a schedules turn searched nothing, a `read_file` call failed on a
schema never loaded, and schedules turns took 4.10 model calls against `react`'s 2.88. Every
tool the harness's server lists in a run but the gateway's MCP tools (the virtual key's,
`Toolbox.remote`) is now listed loaded, as every other adapter offers the harness's tools up
front (`convert.loading`, one rule: no list of names); a part the run is `without` is not
served, so not listed. The gateway's MCP tools, which may be 40 and more, are left to Claude
Code's search as a team's own MCP servers' tools are, and those servers and Claude Code's own
tools keep their own loading. `Agent.declared` and `Toolbox.own`, which only chose the old
list, are removed. No wording changes.

### Changed: a graph at LangGraph's recursion limit ends `PARTIAL`, not `ERROR`

A graph that reached LangGraph's `recursion_limit` (`GraphRecursionError`) ended `ERROR` with
LangGraph's bare message and no answer (2 graph-arm runs in r5), where every other adapter's
own limit ends `PARTIAL`. The LangGraph adapter (`ReAct`, a `create_agent` or Deep Agents
graph, a hand-built graph) now ends it the same way: `PARTIAL`, a `step_limit` warning and the
budget's ("stopped: the graph's recursion limit (N) was reached"), its answer the last text the
model wrote in the turn (none: no answer), with no model call of the harness's.

### Fixed: Deep Agents' shell paths section is sent only where `execute` is offered

Deep Agents adds its "## Shell paths vs. virtual paths" section where `execute` is among the
tools at its `FilesystemMiddleware`; the harness may take `execute` out after it (commands off,
or held back to fit the window: 34 `react` and 30 `react-deep` calls in r5), and the section,
which names `execute`, was still sent. `ModelHooks` now leaves the section out, whole, where the
request offers no `execute`, and a system block it alone held with it; its wording is unchanged.
The log warning for a `create_agent` or Deep Agents graph wrapped without `middleware()` also
names the prompt cache, the window fitting, the figures check and the answer at a limit it goes
without.

### Fixed: a second answer that corrects a figure the check did not flag is the run's

When an answer was sent back for its figures and the model's next answer stated the flagged
figures again, the first answer was kept, even where the second corrected another figure
(`langgraph` cxE `long-flow-02`: the flagged figures restated, S20's 9.04 corrected to 9.00, and
the run answered 9.04). The first answer is now kept only when the second states each flagged
figure again and no figure the first does not (`figures.stated`: a number with a decimal part,
or a whole number past `COUNTED`); otherwise the second is the run's. No model call or wording
changes.

### Changed: an OpenAI Agents run at its turn limit answers once more without tools

The SDK stops a run at `max_turns` only after a reply that called tools, so the run ended
`PARTIAL` with no answer (`openai` arm, `benchmark/cost` complex `advres-03`), where the
LangChain arms' step limit asks the model once more. The harness's `error_handlers["max_turns"]`
(unless the run gives its own) now makes that one call: told `budget.LIMIT`, the step limit's
words, offered no tool, given the conversation so far with its tool results and the
instructions its last call had (a `SandboxAgent`'s as its sandbox made them), counted as a model
call of the run. The run still ends `PARTIAL` with the `step_limit` warning; a reply that calls a
tool is not run, and a run whose budget is spent is not asked. Reverses decision D1(b) for
OpenAI (docs/research/handoff/DECISIONS.md).

### Fixed: a request that would send a tool result without its call is never sent

Deep Agents' first summary, its cut one message late (below), had every later model call of a
`ReAct` on Deep Agents send a step's results without the assistant message that called them,
and Anthropic refused each request (a 400, "unexpected tool_use_id"; `react-deep` cxE
`long-flow-02`). Where `ModelHooks` finalizes a LangChain model request (`ReAct`, a graph with
`middleware()`), a request whose tool result answers no call of the assistant message before it
is now never sent: the run fails with a `ModelError` naming the step and the call
(`details`: `step`, `tool_call_id`; `middleware._paired`). No existing flow sends such a
request: the integration suite passes with the check.

### Fixed: Deep Agents' summarization counts its cut in the graph's state, and keeps a cleared result whole

On `ReAct` over Deep Agents the run's note (a system message the graph's state does not hold)
was sent ahead of the messages, and Deep Agents' summarization keeps its cut as an index of the
state, counted in the list it is sent: the first summary's cut landed one message later in the
state, and every later call was sent the results of the step the summary kept without the
call that made them (the 400 above, `react-deep` cxE `long-flow-02`). And when one step's
results were each under Deep Agents' eviction limit but together over its budget, its overflow
handling saved what it was sent of each: the run had cleared the older ones from what the model
is sent (`ThisTurnsResults`), so Deep Agents saved the clearing's mark at
`/large_tool_results/<id>` and put a stub naming it in the state in the result's place, and the
result was reachable nowhere (reproduced with a scripted model). `StateKept`, placed just
before the summarization, now sends it the messages as the state holds them: without the run's
note (`ModelHooks` after it sends the note again, as before), and the latest step's results
whole, never the run's cleared mark, so Deep Agents' own offload saves the result itself. Every
backend alike.

### Fixed: a request is fitted as it is sent once a summary's question is put back

On `ReAct` over Deep Agents, when Deep Agents' summary covered the run's question, `ModelHooks`
put the question back ahead of the summary after `FitWindow` had fitted the call, and the
request went out over the window (36,216 tokens against 32,000). `FitWindow` now hands the
stack after it its fit of the call, and the request with the question put back is fitted where
it is final (`middleware._FIT`). When the instructions, the user's message and the
conversation's summary alone are over the budget, nothing is left to leave out: the call fails
with `ContextTooLarge` before the request is sent, never sent over the window.

### Changed: a hook's denial is the call's `decision` entry on the run's stream

A `before_tool` hook's `Deny` left no `decision` entry on the run's stream, only the call's
rejected `TOOL_CALL_RESULT`, on every adapter, though every other way a call is decided has
one, and `test_every_call_decided` made no denied call. The shared hook step
(`bridge._hooked`) now says a denial as the call's decision, once, when the hooks decide it: a
`decision` entry with `tool`, `decision: "REJECT"`, `hook: true` and the hook's `reason`
([observability.md](docs/observability.md#events)). Claude Code's sandbox connection
(`SandboxNetworkAccess`), which recorded a hook's denial itself, leaves it to the bridge, so the
call has one entry.

### Changed: on Claude the app's tools and the agent's declared tools are listed loaded

Claude Code defers every MCP tool behind its `ToolSearch` unless the server's config or the
tool's own `_meta` says `anthropic/alwaysLoad`, and the harness's server said nothing of it: the
app's front-end tools (its own controls, such as `pick_date`) and the tools the agent's builder
declared (the retail tools, whose descriptions carry the defaults the model needs) reached the
model as bare names: given a bare `pick_date`, it asked the user in its own words instead. Those tools are now listed
with `_meta["anthropic/alwaysLoad"] = true` in the server's `tools/list` answer, a middleware
of the server (`convert.claude.loading`, the same for a conversation's live process through
`convert.relayed`): the model is told them whole, up front (the bundled CLI, 2.1.325, reads the
key). The harness's own tools stay behind the tool search, the server's config sets no
`alwaysLoad`, and a team's own servers in `mcp_servers` are not touched
([claude-agent-sdk.md](docs/frameworks/claude-agent-sdk.md)).

### Fixed: a framework's own network tool the tool catalog refuses is not offered

Claude Code's `WebFetch` and `WebSearch`, and Kimi Code's `FetchURL` and `WebSearch`, were
offered to the model and then refused at every call when the tool catalog has no risk and no
`approve_when` for them (with memory off there is no catalog): models seeing them promised to
check a website or the weather, read "was not run", and gave a worse answer than arms with no
web tools. The catalog decides such a tool by the tool alone, never by a call's arguments, so
the answer is known before the model is called: `bridge.offline` names the ones it would
refuse, and each adapter takes them off the model's list with its existing mechanism — Claude's
`disallowed_tools`, Kimi's `[tools] disabled` (where the team's config has no `[tools]` of its
own). A catalog that gives the tool a risk or an `approve_when` keeps it offered and decided at
call time, as before; a call made anyway is still refused.

### Fixed: a Kimi sub-agent's call reaches the run's `after_tool` hooks

A Kimi sub-agent's own call was decided on Kimi's permission request with what Kimi shows its
user of it (a command with its folder and language), but recorded with the arguments the
sub-agent's log gives (the command alone): `bridge.observed` looked the decision up by the
recorded arguments, found none, and skipped the call's `after_tool` hooks (one `before_tool`,
no `after_tool`, in the stitching audit), leaving the decision behind. The log's call now
carries what its request was decided with (`acp_live.Ran.asked`), and `observed` looks the
decision up by that (`decided=`). Foreground and background sub-agents alike.

### Fixed: a tool source a start hook adds is offered on every adapter

A tool source given with `trellis.current().tools.use(...)` in a hook's `on_run_start` joined
the run's toolbox, but the attempt's tool list was taken before the hooks ran, so an OpenAI
Agents SDK agent (a `SandboxAgent` too), Claude Code and Kimi were never offered it: accepted,
then silently dropped (an `openapi(...)` source in the stitching audit). The attempt now hands
the adapter the toolbox as it stands once the run's start hooks have run
(`test_tools_used_at_start.py`).

### Changed: the matrix has a column for `ReAct` on Deep Agents and one for the OpenAI SandboxAgent

`ReAct(backend=...)` (Deep Agents under it) and the OpenAI Agents SDK's `SandboxAgent` are
targets of their own, but the matrix ran neither. Both are columns now, built by the existing
`react-deep` and `openai-sandbox` arms (`tests/support/adapters.py` `ARMS`, from which the
matrix builds every target): a scenario that builds its own agent builds it with a backend, or
as a `SandboxAgent`; F73 runs `ReAct`'s sandbox as its backend. Not applicable, with the
existing reasons: on `ReAct` on Deep Agents F35 (its approvals are the harness's), F26r and F26q
(Deep Agents keeps a large result itself), F41f; on the SandboxAgent F97 (its own shell, the
SDK's `Shell` capability), F65 and F65f (the framework keeps its own context), F41f. F70's
limit on the SandboxAgent is `max_turns`, `PARTIAL` as on the OpenAI agent
([matrix.md](docs/matrix.md)).

### Fixed: the run's note is sent as the window's fit left it

`FitWindow` leaves the memory context's lowest-ranked items out to fit the window, but
`ModelHooks` after it then sent the run's note again from its cache, whole: a fitted request
went to the model over the window (33,578 tokens to a 32,000-token window, a long question
beside a context near its cap, after Deep Agents' summary). The note the stack after
`FitWindow` sends is now the one `FitWindow` sent (`middleware._FITTED_NOTE`).

### Fixed: a kept result is said to be in a sandbox only where the harness put it there

A Deep Agents graph whose `execute` runs on a sandbox of the team's own (not the run's: not
`ReAct`'s backend, not `sandbox().deep_agent()`) was told a result the run keeps is "also the
file /large_tool_results/<id> in your sandbox … Read that file in code with execute": the
harness writes kept results into its own sandboxes only, and the command found no such file.
`results.coding_tool`, which chooses the tool the note names, names `execute` only where it
runs where the harness puts the files (the default shell's folder, the run's sandbox).

### Fixed: a result Deep Agents saved is in the sandbox for every call that reaches it

A Deep Agents graph whose files are its state, with the run's sandbox tools beside it
(`sandbox_exec`), was told a result Deep Agents saved is "also the file
/large_tool_results/<id> in your sandbox … Read that file in code with sandbox_exec", but the
file was never written there: the graph's saved results joined the run's only around Deep
Agents' own `execute`. They now join them around every call of a governed tool node, the one
place every call is decided, so whatever runs code or reads a file in the sandbox
(`execute`, `sandbox_exec`, `sandbox_read`) is given each at the path its stub names, as the
run's own are.

### Fixed: a graph bound with `h.harness_tools()` is offered `query_result` as the run offers it

A `create_agent` graph built with `h.harness_tools()` bound and no `middleware()` (the
benchmark's former `graph` arm) kept the plain `query_result` it was built with: the per-call
choice of readers (`results.readers()`: with `save_as` where the run has no tool that runs
code) reached only the readers the harness adds itself, which skip a name already bound. So a
run with no code tool was never offered `save_as`, and the model told the user "I can't create
an Excel file" (`graph-nocode` `cando-01`). Its model calls now offer a bound harness reader as
`results.readers()` gives it (`middleware._read_now`), the one choice every other LangChain
stack uses. A hand-built `StateGraph` binds its tools in its own node code and keeps what it
bound.

### Fixed: a refusal after the figures check leaves the first answer

After an answer is sent back for its figures (`figures_checked`), the provider may refuse the
model's next reply (a `refusal` stop). Deep Agents' `ModelRefusalMiddleware` raised it, so the
run ended `ERROR` with no answer although the harness held the first one (`deepagents` cxC
`advscen-01` turn 4), and a `create_agent` graph returned the refused fragment as the run's
answer. While an answer is held, a refusal of the reply now leaves that answer the run's, as it
was, with a `refused` warning (`middleware.REFUSED_AFTER`, in `StallGuard`).

### Fixed: the files note says its times in the user's zone, as the rest of the request does

A Kolkata user's request in r5 said `It is now Mon 2026-12-14 (Asia/Kolkata, the user's zone).`
and, in the same context, `Files kept for the user in this chat (it is now 2026-12-14 03:10
UTC)`, each file `saved … UTC`. The note's "now", its files' times and how a file was made
(`read_file`, `query_result`'s sources) are now said as the history lines and `list_runs` say
theirs (`snapshots.said_at`: `Mon 2026-12-14 08:40:00 Asia/Kolkata`; UTC, named, where the
user's zone is not known). The note keeps its "now": Claude Code and Kimi Code are told no day
line unless offered `schedule_task` (`bridges.note._dated`).

### Fixed: `query_result`'s `results` says how its tables are numbered, and that an id is one shown

In live run r5, 10 `query_result` calls failed on 5 of 6 arms. Given a `file_path` and two
`results`, models counted the file as `t1` and asked for a `t3`; others wrote an id in the
shape of the description's own example (`result msg_category`) or named `t1` as a past result.
The description now says the n-th of `results` is `t<n>`, with or without `file_path`, and
that `result` is `file_path`'s table, else `t1`; an id or address is one shown, never made up,
and the example is a placeholder (`result msg_<id>`). It is shorter (262 characters, was 283).
A test checks the numbering against the tables a query names. A run with no memory that keeps
results now answers a reference it cannot read with its own tables, as a reference memory does
not know is answered, instead of only that memory is off.

### Fixed: a later turn says the call a person cancelled the run at, and that it never ran

A person who cancelled a run at a call's approval left the next turn's list saying only the
turn's other steps and "it was cancelled before it answered": nothing said the call was asked
about or that it never ran, and the model made it again and the run paused again (OpenAI
Agents' `hitl-cancel`). The list now says it as a rejected call is said: `retire_sku(sku=
"SKU-00938") cancelled (a person was asked and cancelled the run: it never ran)`
(`chats.CANCELLED`), from the store's answered approvals and in the steps a process kept of its
own run, which a cancel starts no later attempt to read again (`chats.cancelled`). A rejected
call's wording is unchanged.

### Fixed: on Claude the harness keeps a result before Claude Code saves it itself

Claude Code (the bundled CLI, 2.1.325) saves an MCP tool's result over 50,000 characters to its
session's `tool-results/toolu_*.json` and hands its model a preview; the harness kept a result
only over `results.MAX_CHARS` (80,000), so one between the two (Claude's `bf2-mixed-03`: a
66,662-character `sales_rows`) was saved where `query_result` refused it twice and the model
fetched it again. Claude's tool server now keeps a result over Claude Code's own cut
(`convert.claude.MOST`, 50,000), as Kimi Code's does (`Profile.results`): the model reads the
harness's stub and path.

### Fixed: `query_result(results=[…])` takes a kept result by the path its model was told

A CLI's model is told a kept result at a file in its own folder (`.results/<id>`,
`tools.query.told_path`); `query_result` took that path as `file_path` but not in `results=`,
where it went to memory and, in a run with none, was refused "past results are read from
memory, which this run does not have" (Claude's `bf2-mixed-03`). `results=` now maps each ref
through `kept_path` as `file_path` does, so the told path is that result's table; a path that
names nothing is refused as before.

### Fixed: a schedule's next run today or tomorrow says which

Told "It is now Mon 2026-12-14, 07:00-07:59" and "every day at 07:30 (Asia/Kolkata), next Mon
14 Dec, 07:30", small models on six adapters told users the daily check starts "tomorrow,
Monday 14 December": the hour range did not say whether 07:30 was still ahead, nor the date
that it is today. Where a run (the next or the one after it) falls today or tomorrow for the
user, `runs_said` now says so: `every day at 07:30 (Asia/Kolkata), next today, Mon 14 Dec,
07:30`, `next tomorrow, Tue 15 Dec, 07:00 (Asia/Kolkata)`, `repeating: next today, Mon 14 Dec,
12:15, then today, Mon 14 Dec, 12:30, and so on (UTC)`; a later day is said as before. Today and
tomorrow are those of the "It is now" line the same model is told (the user's zone, or UTC where
it is not known, as the run started), and the word is said only where the run's date in the
schedule's zone is its date in the user's too: "Mon 14 Dec, 09:00 (Asia/Kolkata)" is still
Sunday in New York and is said by its date alone (counted in the schedule's zone, "today"
beside "It is now Sun 2026-12-13 (America/New_York)" had small models tell the user
"tomorrow"); a run at "Mon 14 Dec, 09:00 (America/New_York)" for a user in Kolkata, where it
is Monday, is `next today, Mon 14 Dec, 09:00`. So the word never contradicts that line. It is
the text of `schedule_task` and `update_schedule` results, the confirmation question, the
choices' labels, `cancel_schedule`'s questions and `list_schedules`.

### Changed: Claude Code and Kimi Code open their kept files with their own Read

A kept result, and a file kept for the user in this chat, is already a file in the folder the
CLI works in, yet its stub ("You can read the result … by using the read_file tool"), a kept
table's note ("for read_file and query_result") and the files note ("read_file(file_path=...)
reads one") told the model to use the harness's `read_file` beside the CLI's own `Read`
(`native-features.md` D1). Where the told path is such a file (`query.read_by`, `results.OWN_STUB`)
they now name the model's own file tools; where it could not be placed there, `read_file` as
before. `read_file` stays listed (the CLIs list a server's tools once), described for what
their tools cannot open (`results.READ_FILE_OWN_DESCRIPTION`: an earlier run's addresses, the
`/files` listing and other chats' files, a workbook as rows), and still answers a kept path;
on every other framework, and a sandboxed Kimi, it is described as before.

### Fixed: `list_runs` by a skill no run recorded no longer says the user has no runs

`list_runs(skill=…)` keeps a run only when its record names the skill (loaded through the
harness); a skill the run was only given as text is not recorded, so a live run's
`list_runs(skill="weekly figures", status="done")` answered "You have no done runs." and the
model told a user with a done run in the chat that this was their first. With a skill and
nothing found it now says `No done run of yours recorded using the skill weekly figures:
called without skill, list_runs lists your runs.` (`own_runs.NONE_WITH_SKILL`), with the
bound's note where the reader reached it, and the parameter reads "A skill their runs loaded."

### Fixed: one registry of the frameworks' shells

Whether a run has a shell was read from two lists: `tools.export.CODE_TOOLS` lacked the OpenAI
Agents SDK's shells and Kimi Code's `Shell` that `telemetry.SHELLS` named, so `query_result`
offered `save_as` beside a shell. `telemetry.SHELLS` is the one registry; `CODE_TOOLS` reads
it. A kept result's note named
`sandbox_exec` to a run offered the SDK's own `ShellTool` in its place: it names the shell the
run is offered (`Runtime.shell`).

### Changed: where the user's files go is said once, after the instructions

Which files the user is given and that the folder goes with the turn (`sandbox.DELIVERED`) sat
only in the shell's description (`sandbox_exec`, `ReAct`'s `execute`, Deep Agents' `execute`
turned on) or the OpenAI `ShellTool`'s first result, and a fitted window cuts a description to
its first sentence. It is now said once after the run's instructions, before the day, wherever
the run's commands run in a sandbox of the harness's (`sandbox.worked_in`, through
`schedules.dated`), and in no tool's description; `Adapter.give_shell` no longer appends it.
The same 40 tokens a request, moved.

### Fixed: one rule for which files are given, and a file that will not be is said

Claude Code and Kimi Code were told "Files you write in outputs/ … are given to the user" with
no "directly", and nothing told them of a file in a folder inside `outputs/`, which is not
given. Their text now starts from the one rule every shell is told (`sandbox.GIVEN`; 70 tokens,
was 73). After a call of Claude's own that left a file in a folder inside `outputs/`, or one
there past 50 MiB, Claude is told which and why, once each (`sandbox.folder_said`), as a
sandbox's command is; a sandbox's command that leaves a file past 50 MiB is told so too
(`OUTPUTS_OVER`, 17 tokens), where it was only a warning to the user as the run ended. Kimi
Code's calls pass no seam the harness answers after: it is not told.

### Fixed: a CLI session told the hour is told it again in a fired run

Claude Code and Kimi Code are told the day and the hour "to use" in the turn's note where the
run is offered `schedule_task`. A run its schedule fired continues the chat's session, offered
no schedule tool, and was told no day: the session held a "date and hour to use" days old. A
session told the hour is now told it again once it changes, whatever the run is offered
(`bridges.note._dated`), memory off (about 40 tokens, once an hour).

### Fixed: a run whose commands get no copy of the chat's files is not told where they are

The note on a chat's kept files told every run "Your commands find each file below as a copy at
/files/<run>/<name>", a run with code off and an OpenAI `SandboxAgent` (whose commands run in
the SDK's own sandbox, where nothing places them) too. It is said only where the harness places
the copies: the harness's sandbox, or a CLI's folder (`stored.placed_at`).

### Fixed: `ask_user` and the note say how many questions once

`ask_user` said "one short question" while the note told with it says one question, up to 4
related: the count is now the note's alone (`agent.HOW_TO_ASK`). Its first sentence says what
it is for and when ("Ask the user what only they can tell you, and wait for the answer."),
whole within the 120 characters a fitted window keeps, and `recommended` says one fact a
sentence (the option, as written in `options`; or a value remembered, shown filled in; only for
a reason, given in `why`). 624 tokens for its description and schema (was 622).

### Fixed: how to use `ask_user` is told only to a run offered it

The standing note on asking described `ask_user` (one question, up to 4 related; an open
question with no options; when to recommend) to every run, Claude Code and Kimi Code too,
whose own `AskUserQuestion` takes only a choice: they were told of a tool they do not have. The
note is now three parts, composed from what the run is offered (`agent.asking_note`): when to
ask and when to act (`WHEN_TO_ASK`, sent as before) and that approvals are asked for the model
(`APPROVALS_ASKED`) to every run the note reaches; how to use `ask_user` (`HOW_TO_ASK`) only
where it is offered — a framework's own question tool is never described. A graph built with
`ask_user` bound is told it where the run may ask. 276 tokens for a run offered `ask_user`
(unchanged), 201 for Claude Code and Kimi Code (was 276).

### Fixed: a recommendation that is none of the options is an error, and is marked once

`ask_user` kept `recommended` (a form field's default) only when it equalled an option word for
word, and dropped it unsaid otherwise (options written as whole labels, a recommendation naming
one by its id). It is now the call's error, naming the options to recommend from
(`ask.UNLISTED`). An option whose label already ends with `(Recommended)` (Claude's and Kimi's
`AskUserQuestion`) is no longer marked twice in plain chat.

### Fixed: a graph's bound `ask_user` never pauses a run nobody reads

A graph built with `h.harness_tools()` binds `ask_user` when it is built, and nothing decided it
per run: a plain-chat run was offered it, and a fired run paused on a question nobody was there
to answer. It is now decided by the rule every other target is offered it by
(`Runtime.may_ask`): at the call (`bridge._off`), a run that may not ask refuses it, the model
told to act on a stated assumption or say what it left undecided (`bridge.UNASKED`), and a
`create_agent` graph's model is not offered it ([docs/interrupts.md](docs/interrupts.md)).
### Fixed: a sub-agent working for a fired run is offered no schedule tool

A run its schedule fired is refused the schedule tools, but a sub-agent's run inside it was
not (its own fired state is empty): it could make a schedule unattended, or pause the fired run
on a cancel question nobody was there to answer. What such a run is offered (`tools_for`: no
schedule tool, no `list_runs`), told (no schedule facts) and refused (`bridge.FIRED`) now all
read one answer, `Runtime.fired` (the root run's fired state), as the run's question deadline
and the schedule's allowed writes do. A `create_agent` graph built with `h.harness_tools()` is
no longer offered its bound schedule tools and `list_runs` in a fired run (`middleware._offers`
reads the same answer); a graph run through none of the harness's hooks still binds them, and
each call is refused (`bridge.FIRED`).

### Changed: the rule to check a condition first is in `schedule_task`'s `condition`

"Check it once now with your tools and tell the user the value" sat in `schedule_task`'s
description, and models on four adapters scheduled a condition without checking it. It is now
said once, in the `condition` property a model reads as it fills one (two tokens more); the
description keeps the other condition rules. Code does not enforce it: which tool checks a
condition only the model knows.

### Fixed: a cancel asks first whenever the user has more than one schedule

Only `cancel_schedule(id="all")` asked the user; a single id was cancelled at once, so a model
that cancelled every schedule id by id in one turn removed them all with no question (seen
live), and after "cancel all my schedules" the first one went before the user was asked: a
cancelled schedule cannot be brought back. The question is now decided by the effect: a cancel
of one schedule is made at once only where it is the user's only one (their schedules at the
call, with those the turn cancelled already); cancel all, or a cancel of one of several, asks
first ("Cancel this schedule? <task, when>." and "Already cancelled in this turn: N." once
the turn cancelled some), through the same path as cancel all. A yes covers only what the
question named, and the model is told so, and that `id` 'all' cancels every one left with one
question, when more are left; a no keeps every schedule left for the turn (`trellis_kept_in`),
and the tool says so, with nothing of cancelling more. The turn is the whole run tree of the
user's message: a parent run and its sub-agents' runs count their cancels together. What the
turn cancelled is kept as state, the schedule ids on the journal of the turn's run
(`Journal.cancelled`), never read back from the tool's words: a resumed turn, in any process,
asks the same question, and calls made at once in one step are counted. A journal saved
before the record was kept counts every `cancel_schedule` call on its trajectory, so the cancel
of the last one left asks.

### Fixed: a schedule question answered in words reaches the model as the user's reply

A confirmation answered in the user's own words reached the model as a bare note ("Nothing
scheduled yet: the user answered in their own words: ..."), without the question asked: models
on three adapters read it as injected text and kept their own 09:00 over the 20:30 the user
typed. Every schedule question (confirm, pick, cancel) now gives the words in one shape
(`schedules.REPLIED`): the question asked, the user's reply as written, that it is their reply
and not a note, and what it is for — make the schedule as it says or apply the change it asks
for; act on it by the ids asked about. Code still reads nothing of the words.
### Fixed: a run is told its working folder lasts this turn

A `ReAct`, Deep Agents, LangGraph, function or OpenAI agent's working folder is its run's,
deleted as the run ends; the conversation's next turn works in a new one. Nothing said so: a
model wrote a script under `/tmp` that named its folder and ran it the next turn. The rule
every shell the harness gives or turns on says (`sandbox.DELIVERED`) now ends with it
(`sandbox.LASTS`): every sandbox the harness makes for a run, on any provider, is deleted as
the run ends. An OpenAI `SandboxAgent` is told so only where the SDK made its session: one the
app keeps (`SandboxRunConfig(session=...)`) outlives the run, and its model is told where its
files go alone (`sandbox.WORKS_IN`). Claude Code and Kimi Code keep one folder per
conversation, as before. The shell the harness gives an agent by itself says when a command is
stopped with its own sandbox's `call_timeout`, not the default's.

### Fixed: one rule says which files the user is given, naming no tool

Where the user's files go was said in a different wording to each adapter. One text now says
it (`sandbox.GIVEN`, naming no tool) and every other starts from it: the shell the harness
gives or turns on (`DELIVERED`: commands start in the working folder), `sandbox().tools()` and
`ReAct(backend=sandbox())` (`DELIVERS`); Claude Code's and Kimi Code's line is as it was. The
harness's own shell says it stops a command after 120 seconds, and `sandbox_read` that it
reads at most 256 KiB. The command tool's description no longer names `query_result` before a
run is offered it: a kept result's own note says how to use it. The docs no longer advise
binding `sandbox().tools()` beside an SDK's own sandbox: the framework's own is used.

### Fixed: one path names one file for a Deep Agent's file tools and its commands

On the shell the harness gives a Deep Agents graph (`ReAct`'s, and the `execute` it turns on in
a `create_deep_agent` graph of your own), `execute` ran in the run's working folder while
`write_file` kept every path in the graph's state: a script written at the `outputs/` path the
harness had told the model was not there for the next command. The working folder's paths —
`/outputs/` (a relative `outputs/` is one) and the folder's whole path on this machine — are now
routes of Deep Agents' own `CompositeBackend` to that folder (`CodeBackend.routed`: Deep Agents'
`BaseSandbox` there), governed as the sandbox's calls are; every other path stays in the
graph's state. A path in another run's folder is refused, saying where to write. Deep Agents'
list of the routes its shell cannot reach leaves those routes out.

### Fixed: a run offered the schedule tools is told where a schedule runs and where its reply goes

Nothing told a model that a schedule runs on the service: asked "what happens to my check if my
laptop is off?" or "where will its results show up?", models said they could not tell, and
Claude Code, which reads a tool's description only once it searches for it, never saw the one
line that said the reply comes back to the chat. A run offered any schedule tool is now told,
once, in one text (`schedules.told`): after its instructions, before the day line, and in the
turn's note to Claude Code and Kimi Code — a schedule runs on the service, with the user's
device off or the chat closed, and its reply is posted in the chat it was set in (in none for
one set outside a chat) ([docs/runs.md](docs/runs.md#schedules)). The text is the same for every
run (a prompt cache keeps it) and is counted where the window is fitted (`FitWindow`,
`Agent.conversation_budget`); an agent tool's child run is told the day alone.

### Fixed: the facts no tool says are in one text every adapter carries

Who sees a schedule, what an unattended run does with a step nobody approved and times in words
are said in that same text, with the user's limits in force: how many schedules, each run's time
and tool calls, failures before a pause, days before it asks to be kept, and the least time
between runs (theirs or the deployment's: true as a least, the tools keeping to the run
store's larger floor and saying it when reached) — no run-service call as a run starts, and the
same text every turn (a floor read in the last minute once changed it, restarting a prompt
cache and leaving two limits in a CLI's session). How a run or a
condition behaves stays with the tool that owns it (`report`, `once`, `list_schedules`). Each
schedule tool's first sentence says what it is for whole, within the 120 characters a fitted
window keeps; `update_schedule` says its zone and once do not change.

### Fixed: the tools say to read the user's schedules before one is made, changed or cancelled

The request never says the user has schedules, and `list_schedules` said to read them only when
the user refers to one: asked "tell me every time it is under 5", a model made nothing or asked
which stock, unaware a schedule already watches it. `list_schedules` now says, first, to read
them when asked what is set, and what it returns; `schedule_task` alone says to read them before
one is made. No count of them is told: that would be a store read every turn.

### Fixed: Claude Code and Kimi Code are told which of two dates to use

Both say the date themselves on the machine's clock, with no option to leave it out; where the
machine's day is not the user's, Claude asked which of the two to use. The turn's note now says
its day and hour are the user's, the ones to use (`schedules.USE_THIS`).

### Fixed: the same schedule asked in other words is already set

`schedule_task` caught the very same schedule again only in the very same words: the same
check, reworded, asked to update the schedule to itself. One the model judges does the same
thing (`alike`), at the same time and zone, once or not, with the same condition figures,
report and end, is "Already set" — the meaning read by the model, never by code from the words;
another report or end is a change, and asked about.

### Added: a later run reads what earlier runs produced, at `/runs/<run>/…`

On every adapter, a run reads what any earlier run of its user produced, in this chat or
another, memory on or off: `read_file("/runs/<run>")` gives its manifest (how it started, its
schedule, skills and versions, status, timing, spend, approvals, the tools it was offered and
did not call), `/runs/<run>/question` what it was asked, `/runs/<run>/answer` its whole answer,
`/runs/<run>/steps` each step (tool, kind — an MCP server and its tool, an OpenAPI operation —
status, start and duration, as the harness ran it or saw it from call to result, arguments, the
files it made, a sub-agent's child run) and `/runs/<run>/results/<n>` each whole result; `query_result(results=[...])` compares
tables from any of them and from `/files/…`. The run's trail keeps whole results now, up to
`TRELLIS_HISTORY_CHARS` (4,000,000 characters) a run, and says what it did not keep (it cut each
to 2,000 characters before); arguments are still cut at 2,000. `list_runs` gains `since`,
`until`, `this_chat`, `skill`, `oldest_first` and `page`, gives each run's question masked
(`asked`) and each ended run's addresses (`read_at`), and says in one line when the agent cannot
read them (a graph that binds no reader: `h.harness_tools()`);
`read_file` and `query_result` are offered once a run has been given such addresses. A
schedule's fire is told of its previous fire's addresses in one line when it starts, and a run
that reads a skill of the user's previous run of that skill. A run is read by its own agent (a
child run of another agent through its parent's step); another agent's, user's or tenant's run,
or one past retention, reads `not kept`
([docs/runs.md](docs/runs.md#what-earlier-runs-produced)).

### Fixed: a tool's definition stays the same for a conversation; the hour is in the note

`schedule_task`'s description said the day and the hour it is, so a chat that went on past the
hour was offered a changed definition: Kimi Code kept the first one (its model read the hour
of the session's first turn, told only that the tool "has an update" it does not apply), and
a provider's prompt cache started over from the tools. The description now says no time; a run
offered `schedule_task` is told the day and the hour where the day is said: after the
instructions (the run's start, one line for every model call), and to Claude Code and Kimi
Code, which say the date themselves, in the turn's note (a session that holds the line, memory
off, is not told it again), as Claude's live sessions alone were before
([docs/runs.md](docs/runs.md#schedules)).

### Fixed: an OpenAI handoff whose arguments are not a JSON object is decided as any handoff

A handoff whose model wrote arguments that are not a JSON object (`"not json"`, `[1]`) was made
without the decision point: the run's hooks, the catalog's rules, a person, the budget and the
journal never saw it (a hook denying it did not stop it), and a typed handoff was handed `{}`
in their place, accepting its defaults where the SDK alone refuses the text. It now goes
through the decision point as a handoff of no arguments, as every handoff does: refused there,
the run ends `POLICY_DENIED`; made, an untyped handoff hands off as the SDK's alone does (it
ignores its arguments), and a typed one's own input check reads the model's text, failing the
run as it fails the SDK's.

### Fixed: a call a person rejected that a resumed session is told of is on the run's record

Every call the decision point refuses is a step of the run's trajectory, but a call a person
rejected whose session is told so as it resumes (an ACP agent's such as Kimi Code's, Claude
Code's resumed without its live session: "the person denied it. That call will not run") was
not: the agent does not make it again, so the decision point never saw it. It is now recorded,
refused (`ApprovalRejected`, with the person's reason), as the session is told
(`bridge.rejected_on_resume`) — under the same mark as the decision point's, for the occurrence
of the call the run paused on (`Pending.occurrence`, kept with the pause), so a call made again
all the same is on the record once. A journal from before keeps no occurrence: counted as the
session resumes.

### Fixed: Kimi's own question is decided once in a run with a tool hook

Since a run with a `before_tool` or `after_tool` hook has Kimi ask about every built-in
(`acp.asked_for`), its `AskUserQuestion` was asked about too: a permission request decided by
the hooks before the question itself was. The hooks saw the question twice, and a question
made again after the resume in other words was rejected unasked ('Tool "AskUserQuestion" was
not run because the user rejected the approval request'). Its question tool is no longer
among the tools Kimi asks about: it is decided once, as it asks (`create_elicitation`).

### Changed: a chat's turn asks the run store 15 requests, not 21

A chat's turn listed its earlier turns once an ending (answered, cut short, cancelled,
failed, out of time: five listings), its run's open children once a status at its end
(running, then paused) and its line's queued then running runs (two): each is now one
listing of those statuses (`RunStore.iterate(status=(A, B))`, agent-runs'
`GET /v1/runs?status=A,B`), so a turn asks 15 requests of the run store in process where it
asked 21 (`tests/integration/test_long_conversation.py`). The earlier turns' listing is
newest first across every ending, its budget spent on the asked turns alone and a failed
turn said when it is not older than the oldest one replayed, as before; its bound of
`EARLIER_PAGES` pages is now over every ending together, not each. `LocalRuns` lists several
statuses too. An agent-runs older than several statuses refuses them before it lists any run
(`422`), which a `RunsClient` remembers (`several_statuses`), and the harness then lists one
status at a time as before (`runs.of_statuses`, and `conversation.ended`'s own fallback),
never fewer runs than it asked for; so does a trellis-runs older than them, or another
store that does not say it lists several.

### Fixed: a chat's turn a server ended is not read back by its next turn there

A server read every earlier turn of a chat from the run store once, its own included: the
turn it had just ended was read back as the next turn there started. The record the store
answered the ending with is now kept as that turn (`conversation.ended_here`), so a server
reads only the turns other servers ended.

### Fixed: an earlier turn nobody answered costs no read of its decisions

With memory off, a turn on another server reads each earlier turn's steps from its event log,
and with them what a person decided of each: one `resolutions` request per earlier turn, also
for the turns that asked nobody anything (nearly all). The decisions are now read only for a
turn whose record says a person answered it (`last_resolution`), as `allowed` already did.

### Fixed: a run that keeps only its record of what it did saves no journal for it

Since every run keeps a record of what it did, a run that kept nothing else past its end saved
a journal holding only that record's name: one more store write per run (a file written and
synced in process, a request to agent-runs) and one more read for the chat's next turn. A run
of the overhead benchmark went from 0.35 ms to about 1.8 ms. The record's name now goes in the
checkpoint its ending already sends (`{"trail": ...}`), which `Journal.read` reads with no
request; a run that keeps a journal names it there, as before.

### Fixed: a query cites an earlier turn's table as that turn's, with when it was fetched

`query_result` over a kept file says where each table it read comes from. A table an earlier
turn of the chat kept was called "this run's result, fetched an unknown time". It is now "an
earlier turn's result (run …), fetched …": a kept result's reference (`ResultRef.fetched_at`)
carries when its tool returned it. A kept path named in `results` is cited the same way.

### Fixed: a schedule's fired turn counts as its owner's in the chat it fires into

A fired run has no `user_id`, only `on_behalf_of`. Two reads of the chat's earlier turns
matched on `user_id` and so left fired turns out: a question a fired turn still waits on was
not named to the user's next message, and "allow for this conversation" answered on a fired
turn's question did not cover the chat's later turns. Both now take a fire as its schedule
owner's turn, as the session replay does. Over A2A a fired run is its owner's task to read and
answer, as on the chat surface, and `Agent.checkpoints` and `Agent.rewind` are its owner's:
each refused the owner, matching on `user_id`.

### Fixed: Kimi Code's own `Read` opens in a later turn the path an earlier turn was told

A kept result's file in `.results/` goes as its run ends, and a later turn's read writes it
again from the store. Claude Code's own tools reach that write (their `PreToolUse` hook), but
Kimi Code's `Read` asks nothing, so a later turn of the chat read "does not exist" at the path
its session was told. Each Kimi turn now writes the results its conversation was told of before
its prompt is sent.

### Fixed: Kimi Code's own question stays listed where nothing declares `ask_user`

A run of Kimi Code that nobody is known to read and whose agent declares no `ask_user` took
Kimi's `AskUserQuestion` off its model's list, so Kimi said the tool was disabled instead of
declining the question in its own words. Its question tool is now off the list only where the
agent declares `ask_user` (the run's one ask); otherwise it stays listed and, in a run that
may not ask, its form is declined ("User dismissed the question without answering.").

### Fixed: an allow beyond one call holds for the tool's shape it was given for

An allow for the run (`Journal.remembered`, now with `Journal.shapes`), for the conversation
(the question's call names the tool's `spec_digest`; the newest answer of a tool is the one
read) or for a schedule (`schedules.ALLOWED_SHAPES` beside `ALLOWED`) covered any tool of the
same name, whatever its source made of it since (finding E2). It now covers the tool while its
input schema and side effects are as they were (`spec_digest`, now in `trellis.harness.journal`,
still importable from `tools.bridge`); a reshaped tool's call asks again, and the new answer
replaces the allow. A description change keeps the allow, by design. An allow with no shape —
"always allow", which the memory service keeps by name only (neither the service nor the
contracts change here), or one recorded before this release — covers the tool as before, except
an `irreversible` one. The catalog's risk and `approve_when` stay keyed by name; a warning is
logged once per tool when the shape of a tool they rule changes.

### Fixed: a call refused at the decision point is on the run's record

A call the decision point did not run — arguments that did not fit (`InvalidArguments`), a tool
its server lists no more or that is off, the budget, a loop, a hook's denial, an approver's or a
schedule's rejection — was on the stream but on no record (the trajectory evaluators, an audit
and the conversation's later turns read), on any adapter. Each is now one step of the
trajectory (`bridge._on_record`): its tool, its arguments, its tool's `spec_digest`, and its
outcome with `metadata["refused"]` the reason code; once per occurrence, however often a run
resumed from its input makes it again (a mark journaled by content); one log line with the run
id. The call itself is still not journaled (made again, it is decided again). This holds for a
framework's own call refused there too (`bridge.permitted`, `hooked_only`, `asked`), and for
Claude's call its SDK refused for its arguments. `evals.called` and `evals.tool_sequence` read
the calls made (`evals.made`), so a refused call does not count as one made. An OpenAI agent's
call governance asked about that the person rejects is made again on the resume and refused
at the decision point, as an edit already was (the model reads the harness's rejection, not the
SDK's `rejection_message`). Still not on the record (open): a rejection a framework's own gate
applies on the resume — LangChain's `HumanInTheLoopMiddleware`, Deep Agents' `interrupt_on`,
the OpenAI SDK's `needs_approval` and an MCP server's `require_approval`, Kimi's permission
request (Kimi is told the denial; it does not make the call again). `list_runs` counts a
refused call as one of a run's steps.

### Fixed: an OpenAI agent's handoff is decided as a tool call is

A handoff (an `Agent` in `handoffs`, a `handoff(agent, ...)`, a `Handoff` built by hand; a
`SandboxAgent`'s too) went from one agent to the next with no hook, rule, budget or record
seeing it (finding H4). Each is now a call at the decision point (`openai_local.through`,
from `adapters.openai_agents._handed`): the run's `before_tool`/`after_tool` hooks, the
catalog's rules and a person when they ask, the budget, and one step on the trajectory with
its `spec_digest` (its input schema is the handoff's now). The SDK cannot tell its model a
handoff was refused, so one that is not made (denied, rejected, past the budget) ends the run
`ERROR` with `POLICY_DENIED` saying why (one log line with the run id) — pinned. An `Agent` in
`handoffs` is held on the run's copy as the SDK makes it each turn, `handoff(agent)`.

### Fixed: a follow-up's figure from an earlier step is not sent back as made up

With memory off, a later turn is sent each earlier step's result in the list of earlier steps,
quoted as JSON (`"units,ordering,holding\n5413.0,..."`). The answer check
(`figures.unbacked`, `middleware.figures_checked`) read `\n5413.0` as an id and not as a
figure, so a follow-up that cited 5,413 from that step was sent back as "in no tool result"
(`advscen-02`/`advscen-03` turn 5, scripted, on ReAct and ReAct on Deep Agents). A JSON
escape now separates the figure after it, as the character it stands for does. Nothing the
model is sent changes.

### Fixed: a run's hooks see each of Kimi's own tools before it runs

Kimi asks the harness only about the calls its configuration has an `ask` rule for, and the
harness wrote the same fixed set for every run (`KIMI_ASKED`: the network, its searches,
`Bash`, `Skill`), so a `before_tool` hook never saw an unasked built-in such as `Read`
(finding H3). The set is now decided per run as Kimi's config is written (`acp.asked_for`, the
user's home and a sandboxed run's alike): the harness's policy set, every built-in the tenant's
tool catalog has a rule for (read as the run starts), and every built-in when the run has a
`before_tool` or `after_tool` hook. Claude Code asks its `PreToolUse` hook about every call
already: unchanged, pinned. The fake ACP agent gains `"ask": "config"` (asks as its config says).

### Added: a journaled call names the shape of the tool it ran

Each call on a run's trajectory (`Journal.trajectory`: in the journal a paused or unfinished
run stores, which its resume reads, and in what evaluators and hooks are given; a finished run's
record keeps no journal) now carries `spec_digest`: a digest of the tool's input schema, side effects and idempotency
(`bridge.spec_digest`), the same for the same shape and another once the tool's source changed
it (finding B7). It is a field the contract's `ToolCall` allows beside its own
(`extra="allow"`): no contract change. The call recorded in the memory service is as before.

### Fixed: Claude's call refused by its SDK for its arguments is on the run's record

Claude's SDK checks a harness tool's arguments against the schema its in-process MCP server was
given, before the tool's handler, so a call that did not fit never reached the decision point:
no tool-call event, no decision, nothing on the run's record (finding B4). Its
`PostToolUseFailure` hook now brings such a call to `bridge.call`, which refuses it as on every
arm: on the stream with `InvalidArguments`, nothing run, one log line with the run id. The
schema the SDK is given is not loosened.

### Fixed: a call is decided by its tool as the run lists it now, on every arm

A graph built with the harness's tools (`h.harness_tools()`, `native_tools`: a LangGraph,
Deep Agents or hand-built graph) holds each tool's spec as it was listed when the graph was
built, and governance decided and checked its calls by that spec: a tool its source made
destructive still ran unasked, past any TTL, and arguments were checked against the old schema
(findings B5, B2). The decision point (`bridge.call`) now takes a source's tool as the run's
toolbox lists it (one lookup by name; its runner and how its framework retries it kept): the
new side effects decide, the new schema checks. A tool whose server the run still lists, but
which the server lists no more, is refused with `ToolNotFoundError` (`no tool named ...`), one
log line with the run id; a local tool, another of the same name, and one the toolbox does not
hold (a framework's own, a source given to the graph alone) are as they were given.

### Fixed: a sandbox that cannot make a Kimi run's folder stops the run, naming its provider

In a sandbox with no workspace of the isolation layer's, a sandboxed ACP run makes its agent's
folder at its path on this machine (`mkdir -p`, then a link). That command's result was not
read: on a read-only root or a provider with no POSIX shell it failed silently and every path
the agent was told did not exist. It now ends the run with a `ConfigurationError` naming the
provider, the folder and what the command said (one log line with the run id).

### Fixed: a budget stops a run on every adapter, at the decision point

The run's budget is checked in one place (`budget.checked`, one log line with the run id when
it is first spent) — the model call in process (`Budgeted`) and every tool call
(`bridge._over_budget`) — and now also for a framework's own call its framework runs
(`bridge.permitted`: Claude Code's built-ins, Kimi Code's asked ones; `bridge.hooked_only`:
Deep Agents' state tools), refused past it with `BUDGET_EXCEEDED` as a harness call is (a
paused call the person answered is not). The CLI bridges' copies (`claude_live._charge`,
`acp_live._charge`, `acp`'s turn) use it and stop once. Before (findings N8, N9): a Claude Code
query was charged only at its result, so no cap stopped it; it now notes each reply's tokens
on the budget as it comes (`budget.noted`, `Runtime.noted_tokens`), the result settling them
with the cost (totals unchanged). An OpenAI agent's replies now count the gateway's cost where
the SDK keeps the provider's usage (`ModelResponse.raw_usage`, `preserve_raw_usage=True`); Kimi
Code's usage carries no cost (none priced by the harness). A run whose last reply crosses the
cap still ends as before (the check is at the next call, not after the answer).

### Changed: the figure check asks for the first answer's format and whole content

The figure check's note (`middleware.FIGURES`) now also tells the model to keep its first
answer's format and all of its content when it answers again: a table stays a table, every row
and line kept. Nothing checks this mechanically: an answer that restates each flagged figure is
the first answer as it was (unchanged); one that changes a figure is the model's, its format
too (verified in live runs with tables, not by a free test).

### Fixed: an HTTP MCP server that is down is an error the model can read

A call to an `mcp("https://...")` server that had gone away reached the model as
"`<tool>` failed: unhandled errors in a TaskGroup (1 sub-exception)": opening the connection
again was outside the call's error handling. It is now "the MCP server `<name>` cannot be
reached: ConnectError: All connection attempts failed" (retryable), and the connection is
opened again at the next call or listing.

### Fixed: an OpenAPI app whose document moves it is called where it moved

`openapi(url)` made its HTTP client once, for the server its document named first: a document
that later named another server (the app moved) was listed, but its calls still went to the
old address. A listing that names another base URL now makes a client for it; each call takes
the app's current client, and the move is said in one warning (the old app and the new host:
its `headers=` go there now).

### Fixed: two apps gaining one tool name no longer stop the agent

An OpenAPI app that gained an operation another source of the agent already had (tool names
are operationIds, unprefixed) made every later listing a `ConfigurationError`: every run of
the agent failed until one was renamed. The last listing now stands, one warning names the
tool and both sources (an app by its host and port), and the runs go on. A clash at the
agent's first listing is still a `ConfigurationError`.

### Added: a tool change a source says, or a call suggests, is seen at the next run

An agent's tools were listed again only every 300 s (a constant). Now:

- `TRELLIS_TOOLS_TTL` / `Settings.tools_ttl` (300 s) and `TRELLIS_TOOLS_RETRY` /
  `tools_retry` (30 s) set how long a listing is kept and how soon a failed one is retried;
- an MCP server's `notifications/tools/list_changed` (a handshake-era connection's, through
  the SDK's message handler; a 2026-07-28 one's, on a `subscriptions/listen` stream held
  beside the connection) marks the agent's listing stale: the next run lists again;
- a call an MCP server answers with an unknown tool or arguments that no longer fit, or an
  OpenAPI app answers `400`, `404`, `405` or `422`, does the same, at most once every 30 s per
  source; the model reads the error and the call is not made again.

A source that neither notifies nor errors is seen to change within the TTL, not at once: a
deployment that needs it at once sets a short `TRELLIS_TOOLS_TTL`.

### Fixed: an MCP server back after it went down is listed again

A server reached with `mcp(...)` that went away kept failing every listing ("Connection
closed") once it was back, its stale listing standing until some call of one of its tools
reopened the connection. A listing now goes through the connection as a call does: one that
fails marks it broken, and the server is listed again after the retry interval.

### Fixed: `TRELLIS_REQUIRE_SANDBOX` still set refuses the start

The retired variable was silently not read, so a deployment that still set it to require a
sandbox ran with `TRELLIS_HOST_EXECUTION=allow`. It now fails closed: `Settings.from_env()`
raises a `ConfigurationError` naming `TRELLIS_HOST_EXECUTION=deny` (an empty value is unset).

### Fixed: a chat's list of earlier turns says when older ones are left out

With memory off, a turn whose replay held only a long chat's latest turns was told "its latest
turns" alone, and answered "what was my first question?" with the oldest it could see. The list
now says plainly that earlier turns of the chat are not shown (`chats.NOT_SHOWN`). No old
question is added and nothing more is read from the run store.

### Changed: a tool call that gives no time limit has one

A function tool (`tool(fn)`, `@tool`, a bare function) that gave no `call_timeout=` could run
for the whole run, and the gateway's MCP tools had no limit of their own. A function's call now
takes at most 600 seconds (`tools.base.FUNCTION_TIMEOUT_SECONDS`) and a gateway MCP tool's 120
(`REMOTE_TIMEOUT_SECONDS`, as `mcp()`'s already did); past it the call times out as any other
does and the run goes on. A limit given is kept; `call_timeout=None` is no limit, as before.

### Fixed: after a restart, a graph's checkpointer kept in RAM is given the chat's earlier turns

With memory off, LangChain's, Deep Agents' and a hand-built graph's turn in a new process (its
`InMemorySaver` empty) was given only each earlier turn's question and time, under "your history
above holds their steps", which it did not. Where the checkpointer holds none of the thread the
run store's turns are now replayed, each one's question and answer, as `ReAct`'s are; the list
says a turn's steps unless the checkpointer holds that turn (the turns before the restart are
not). A checkpointer that holds the thread (a persistent one) is sent what it was before, as
are Claude's, Kimi's and OpenAI's sessions.

### Fixed: a run offered `list_runs` is no longer told the user's other chats cannot be read

With memory off (or memory that cannot be searched), a conversation's first message was told
"the user's other conversations cannot be read here" while `list_runs`, which reads them, was
among its tools. Where `list_runs` is offered it is now told they are read only through that
tool (`chats.UNREADABLE_LISTED`); without it (a graph with its tools bound, the `runs` feature
off) the text is as before.

### Added: a later turn opens the files an earlier turn kept

A chat's next run works in a new sandbox and `read_file` reads text only, so "now change the
chart's colours" had nothing to open. The files the run is told of (this user's, in this chat)
are now where its commands run, as copies at the path it is told: `/files/<run>/<name>` in a
sandbox (Docker, the isolation layer, the shared container, a local folder), and
`<cwd>/.files/<run>/<name>` for Claude Code or Kimi Code in a folder of this machine. Fetched
only when a command or a file read runs (a CLI's: as its turn starts); each at most 64 MiB and
together a quarter of the workspace's disk budget, a larger one named in the note as not there;
gone with the sandbox, or, a CLI's copy, as the run ends. A changed file goes to `outputs/` as
a new file; the kept one never changes. The OpenAI `SandboxAgent`'s own sandbox is not given
them.

### Fixed: Kimi sessions a restart left on a worker are removed after 7 days

A Kimi session's folder was removed only when its live process let it go; one a restart
left behind stayed forever. As a run of the user starts, their sessions nothing wrote in for
`IDLE_DAYS` (7, the days Claude Code keeps a transcript) are removed. docs/configuration.md
now says how long each store keeps what it holds, and what to set.

### Fixed: a direct run tries the store's write of its outputs again

A run nobody queued lost its outputs with its sandbox at the first failed write to the file
store. Its write is now tried again (3 tries in all, the bounded retry and backoff the
harness's tool calls use), then the run fails with `OUTPUTS_NOT_KEPT`. Its sandbox is not
held for a later delivery (documented); a queued run is still made again by agent-runs.

### Added: the runs' folders on this machine have a disk budget, and their labels a tenant

`LocalFolders(limits=Limits(...))` measures a run's folder after each of the model's
`sandbox_exec` commands as the isolation layer measures its workspace (`limit: "disk"`), and
the harness's own (`default_sandbox`) has the default `workspace_mib` (2,048). A CLI's
conversation folder is measured as its turn ends: past the budget the turn fails with
`DISK_BUDGET` (its outputs kept first) and the folder is cleared, so the next turn starts
empty; a CLI's own commands are not measured as they run. Labels are now kept per tenant
(`.labels/t-<tenant>/`), so the reaper's listing for a tenant reads that tenant's alone;
labels an older version wrote flat are still read.

### Fixed: a CLI's kept-result files no longer pile up in a folder you gave

Claude Code and Kimi Code read a large result kept by the harness as a file in `.results/`
of their `cwd`; in a folder you gave, those files were never removed. Each is a copy of what
the run store keeps: a run now removes the ones it made as it ends, however it ends, and a
later turn's read by the same path writes it again from the store. Nothing else there is
touched (another run's file, your files, the folder).

### Changed: a conversation's own folder outlives the turns of a live conversation

The reaper removed a CLI's conversation folder as soon as its latest run had ended, so a
file a turn left there outside `outputs/` was gone by the next turn. Each turn now dates
the folder's label (`trellis.touched`, read by every worker), and the reaper removes it
only once its latest run has ended and it has been idle `IDLE_DAYS` (7, the days Claude
Code keeps a transcript on the worker, now that same constant).

### Added: an expired kept result is a typed error for code that reads it

A large result a conversation kept by reference whose run the store let go of was only ever
said to the model, in words. `query.kept_result(runtime, path)` gives code that reads one
the text, or `ResultGone` (`RESULT_GONE`) naming the tool that returned it; the model reads
the same words as before.

### Added: every run keeps what it did past its end

A run's journal went with its end unless its agent was wrapped `rewindable=`, so "what did
that run do, and who approved it" had no answer outside agent-runs' event log. Every
top-level run now keeps, as it ends (success, failure, timeout, a cancel its process ends),
one artifact of the run in the run store, where its large results are kept and as long:
its tool calls in order with their arguments, how each ended and its result (or the
artifact holding it), each decision on them (a rule's risk, a framework's gate, a person's
answer and who), what it spent and what stopped it. Every value goes through the redactor;
each is cut at its 2,000 characters and the whole record at 80,000, the earliest steps
first and the rest counted (`steps_dropped`). A store that does not take it is a warning.
`list_runs` reads it where the store keeps no event log. A rewindable agent's kept journal
now holds its calls' arguments and results redacted the same way. A run `agent.cancel`
stopped that the store ends itself, before its process does, keeps none (a cancel takes no
checkpoint). Nor does a background task's run, a child of the turn that started it, as a
sub-agent's call does not: the two writes it added to the task's end let the task's outcome
reach the turn after its final answer, one model call more.

### Fixed: a released shared workspace is a lost sandbox, never a host path

On a handle still held after its workspace was released (the run ended, the reaper took
it), a command in `SharedDockerSandbox` exited 126 with the host's path of the workspace in
its stderr, which reached the model, and a read was a plain tool error. Every command, read
and write on it is now `SandboxLost`, as for any gone sandbox, and the layer's mount says
no host path.

### Fixed: a stopped container of a tenant's pool no longer hides the others' sandboxes

`SharedDockerSandbox.labelled` (the reaper's listing) read each pool container's registry
with a command in it; a stopped container (a daemon's restart) answered 409 and the whole
listing failed, so the reaper found nothing. A container whose listing fails is now passed
over with one warning and listed again once a run starts it; the running ones are listed.

### Fixed: a sandbox listed with no run's label no longer stops the reaper

`reap` read each listed sandbox's run label unchecked: one made by hand or by an older
version, labelled with the tenant but no run, raised `KeyError` and nothing after it was
reaped. It is now passed over with one warning, and the reaper goes on to the others.

### Fixed: Claude Code and Kimi Code given no folder work in their conversation's own

Given no `cwd`, Claude Code and Kimi Code worked in the service's own working directory
(`os.getcwd()`): every tenant's and user's runs shared it, its `outputs/` and the kept results'
files (`.results/`) were never removed, and nothing counted them. They now work in their
conversation's own folder (one per tenant, user and thread) among the runs' folders on this
machine (`LocalFolders`, the harness's shell's), labelled with the conversation's latest run:
the reaper removes it, `.results/` with it, once that run has ended. The conversation's next
turn makes it again at the same path and, where this process kept a session working in the old
one, closes it first, so the turn resumes the same session in a new process (both CLIs key a
session by its folder). A `cwd` you give is left as it is. Not yet counted in a disk budget
(`Limits.workspace_mib` measures a sandbox's workspace only).

### Fixed: a sandbox lost before its outputs are read no longer raises into the run

A run whose sandbox was gone (deleted by another, its daemon gone) between its last call and
the end that reads its `outputs/` raised `SandboxLost` into the caller. It is now a warning
(`the run's sandbox was not read for its files`), and the run ends as it would have.

### Fixed: a full workspaces' volume is said as the disk's limit

A command that failed because the volume holding the workspaces was full (`No space left on
device`) had no `limit` and no hint: the model read a bare failure. It is now `limit: "disk"`
with the disk's hint (delete what the run no longer needs), as a run past its budget is.
Measured against the real daemon (`tests/live/test_live_store_life.py`): a tenant's container
on an 8 MiB workspaces volume is back at its 4 KiB after each of five runs writing 2 MiB, a
run past a 3 MiB budget fails as the disk's, a run that fills the volume is told so, and the
next run works.

### Fixed: one sandbox the reaper cannot delete no longer stops it

`reap` stopped at the first ended run's sandbox whose delete failed (a daemon that did not
answer), leaving the tenant's other leftovers, and raised into the background write that ran
it; on this machine (`LocalFolders`) one label file cut short by a crash (not JSON) stopped
every pass. A delete that fails is now logged (the sandbox and run, the error's type) and left
for the next pass, and an unreadable label is passed over, said in the log.

### Fixed: a file store that does not answer fails the run and keeps its outputs

A run that succeeded while the file store (`TRELLIS_FILES_URL`) did not answer raised the
store's own error into the caller when its `outputs/` were kept (`sandbox.delivered`), and its
record stayed `RUNNING` (measured: `OSError` out of `agent.stream`, record `RUNNING`, its
workspace left for no one). The run now ends `ERROR` with a typed, retryable error
(`OutputsNotKept`, code `OUTPUTS_NOT_KEPT`) naming the file. A queued run that agent-runs
runs again keeps its sandbox, and the next attempt keeps the file; a CLI's `outputs/` keeps it
for the next run in that folder. A run no worker runs again (`agent.run`, `agent.stream`) still
loses its sandbox's outputs with its sandbox: what to do there is open (a retry of the write in
the run, holding the workspace for a later delivery, or the loss documented).

### Fixed: Kimi's question made again in other words is the one the person answered

On Kimi Code, a run that paused on Kimi's own `AskUserQuestion` asked the person again when
Kimi's model made the call again in other words after resuming (#203): the form was built from
the call as made again, not from the call the pause came from (`Runtime.asking_within`'s
`made`). It is now the question the person answered; Kimi's model reads the answer under its
own words. The call the pause cut short is not run (it is made again), so its `after_tool`
hooks do not see Kimi's "dismissed" note.

### Fixed: a framework's own question made again is decided once

On Claude Code and Kimi Code, the call the model made again after a pause on its own
`AskUserQuestion` was decided a second time: its `before_tool` hooks ran again in the words it
was made again with, and the run's stream had a second `decision` entry for it (measured: two,
also when the words were the same; a hook's `Rewrite` was not found again either, so the
hook saw the rewritten question too). The decision point (`bridge.permitted`) now finds the
paused call first (`Replay.paused_call`): its hooks decided it before it paused and are not
asked again, governance decides it in the words the person saw, and nothing of that decision
is said on the stream a second time (its `decision`, a rule's warning: said with the first).
The call is let through in its framework's own words; the question asked is the paused one.

### Fixed: the figure check keeps a correct answer as it was

The figure check (`middleware.figures_checked`) sends an answer back once when it states a
figure no message holds (`figures.unbacked`); the model's next answer then replaced the first,
even when it stated the same figures — a correct total over every row of a paged table, sent
back and confirmed, came back as a sentence without the table. Now the first answer is the
run's, byte for byte, when the model's next answer (directly, or after it computed with a tool)
states each flagged figure again (`figures.restated`); one debug log line says the check
agreed. Only an answer that changes or leaves out a flagged figure replaces it. Also: an HTML
tag's digits in an answer (a styled cell's `width:120px`, `#fde`) are no figures
(`figures._NOT_FIGURES`): they were flagged, so a styled HTML table was always sent back.
The extra model call is unchanged: one per run at most, when a computing tool is offered, the
run checks its answers, and an answer states a figure nothing holds.

### Fixed: a file of another chat is told with the tools that read and query it

The note a run is told of the user's files in other chats, and `read_file("/files")`'s listing,
named only `read_file`: a model told a `/files/...` path (which no command, Claude Code's or
Kimi Code's own `Read` opens) counted its rows by hand. Both now name `query_result` too, as
the note of this chat's files did (`stored.READS`).

### Changed: every tool call the harness decides has an entry on the run's stream

A call its risk and the rules let run without asking or announcing — a read — now has a
`decision` event (`APPROVE`, `side_effects` its risk), and so has a call of a graph's own
state (Deep Agents' files on its state backend, its `write_todos`) its `before_tool` hooks let
through (`state: true`): with a write's `tool_notice` and a person's or a gate's `decision`,
every tool call of a run has its decision entry (tests/integration/test_every_call_decided.py,
on all 8 adapters). One `CUSTOM` event more per such call; no contract change.

### Fixed: a graph built by hand lists none of the harness's readers as its own

A graph that binds `h.harness_tools()` had the harness's `read_file` and `query_result` listed
as the graph's own tools and published to the tenant's catalog as native. The harness's
readers are now known by identity (`middleware.own_reader`, as the tool node already knew
them), so Deep Agents' own `read_file` stays the graph's.

### Changed: an agent has one ask tool; a declared `ask_user` is it on every adapter

An agent's model is offered exactly one ask tool, decided in one place (`Agent._one_ask`,
`Runtime.asks_natively`). Where the agent declares `ask_user`, it is the one ask on every
adapter, typed answers kept (`kind`, a form's `fields`: one UI shape everywhere): on Claude Code
`AskUserQuestion` is disallowed, on Kimi Code it is taken off the model's list (`[tools]
disabled` of the run's config, where the team's has no `[tools]`) and a call of it declined.
Said once per agent (an info log), never an error. Where nothing is declared, the framework's
own question tool asks in a run that may ask (Claude's and Kimi's `AskUserQuestion`), else
`ask_user` by itself in a run a person reads. Before, Claude Code offered both in an attended
run, and in an unattended one only `ask_user`.

### Fixed: a framework's own question is decided once, by the run's hooks

Claude's `AskUserQuestion` had its `before_tool` hooks run twice: again when the session resumed
after the answer made the call again (`Runtime.asking_within` started the call's journal reads
afresh, so the pause did not put back the hooks' verdict its `PreToolUse` had read). Kimi's
`AskUserQuestion`, which Kimi asks with a form and no permission request, had no hooks at all
and no governance decision: it is now decided as any call is (`bridge.permitted`, its risk a
read), before the form is asked — a hook's `Deny` asks nobody, Kimi's model reading why — and
its `after_tool` runs once it ran.

### Changed: an agent that declares `ask_user` may ask in any run

`Runtime.may_ask` (a person is known to read the run, or its agent declares `ask_user`) is the
rule every ask follows: the declared `ask_user` (the run's one ask, above) pauses durably in a
run nobody is known to read, resumable by any `Harness` on the same run store, and in a run its
schedule fired waits until its deadline (then `TIMEOUT`). Kimi's `AskUserQuestion` form is
declined wherever it is not the run's one ask.

### Fixed: the run's own folder is never said to have no network

A `sandbox()` that works in the run's own folder on this machine (`LocalFolders`: what it falls
back to with no Docker daemon, or given) confines no network, yet the model was told "It has
no network: nothing else can be installed" in the command tool's description (`sandbox_exec`,
Deep Agents' `execute`) and a missing module's hint said it could not be installed. Both now
say so only where the provider confines the network (`Sandbox.offline`); `hint()` takes
`offline=`.

### Changed: the harness's readers are decided by the run's tool hooks

`read_file` and `query_result` on a result the run keeps (every adapter: a graph's tool node,
`ReAct`, Claude Code's and Kimi Code's calls over MCP, OpenAI Agents) now go through the run's
`before_tool` hooks (a `Deny` is what the model reads, a `Rewrite` the arguments it runs with,
an `Ask` a person's question) and their `after_tool` hooks (what they return is what the model
reads; one that raises fails that call, `on_error` told, logged once with the run id and
tool). Before, these calls passed no hook. A run with no hooks does no more per call. Deep
Agents' state tools (`write_todos`, its files in the graph's state), which `before_tool` already
decided, now have their `after_tool` hooks too, as a built-in its framework runs does (what the
hooks return is recorded; the graph has its own result). A cancellation or a pause an
`after_tool` hook raises on any of these propagates; it is not recorded as a failed call.

### Fixed: a built-in its framework runs has its `after_tool` hooks as it had its `before_tool`

Claude Code's and Kimi Code's built-ins that the run's `before_tool` hooks decided (through
`PreToolUse` / `can_use_tool`, or Kimi's permission request) now have the run's `after_tool`
hooks once they ran: what the hooks return is what is journaled, streamed and recorded (the
model has read the framework's own result). An `after_tool` that raises on such a call records
it as failed, tells `on_error`, logs once (run id, tool), and the run goes on (the call already
ran). A provider's hosted tool, which no hook saw
begin, still has neither hook.

### Fixed: a per-call approval gate after the harness's middleware is asked, once

A `HumanInTheLoopMiddleware(interrupt_mode="per_call")` asks as a call starts, inside the
tool-call wrappers. Placed after `middleware()` — or given to `ReAct(middleware=)`, which
stands after the harness's part — it was never asked about a harness tool (`HarnessTools` ran
the call itself), and a graph tool governance asked about first failed with a validation error
after the approval (the gate's pause was handed governance's answer). The harness now decides
every call where it runs: `HarnessTools` and `GovernTools` hand the call down the graph's
wrappers and the governed tool node decides and runs it, so a gate is asked once, before or
after the harness's middleware, its approval the one governance counts and its edit the call
the hooks and governance see. What changes: every wrapper after the harness's middleware now
sees the harness's tools' calls too, and a graph tool's call is decided after those wrappers
(as it already was in a graph without `middleware()`).

### Changed: a long thread's first question is said out of reach only when it was

`thread_recall`'s recall-03 last turn ("what was my first question?") accepts "I no longer
have the start of this conversation" only where no request of its run held the first question
(`Expect.reached`); where one did, the exact question is required. A wrong question quoted as
the first fails either way.

### Changed: the benchmark scores a turn on another chat with memory off

A turn that needs another chat's memory, run with memory off, is scored again (the owner's
rule), no longer "not applicable": a right answer, from the run history or the tools, passes; a
plain "I cannot see that chat" passes; a made-up answer fails. The free conversation's
previous-chat question takes the same rule with memory off: the right question, read from the
run history, passes. "I cannot see that conversation" is also read in "I no longer have the
start of this conversation", "I don't have that earlier part of our conversation any more" and
"That's beyond what I can see in this conversation now". Over the stored cxB recordings, 21
scores go from failed to passed and none the other way.

### Changed: skills are given where each framework takes them; `Harness(skills=)` and `h.wrap(skills=)` removed

A skill source (`trellis.skills`) is given to the agent in its framework's own setup, and the
harness finds it there when it wraps the agent ([skills.md](docs/skills.md#give-them-to-the-agent)):

| Framework | Was | Now |
|---|---|---|
| `ReAct` | `h.wrap(ReAct(...), skills=src)` | `ReAct(..., skills=src)` |
| `create_agent` with the harness's middleware | `h.wrap(graph, skills=src)` | `middleware(skills=src)` |
| Deep Agents | `**deep_agent(backend)`, `h.wrap(graph, skills=src)` | `**deep_agent(backend, skills=src)` |
| a graph that binds its tools | `tools=[*await h.harness_tools()]`, `Harness(skills=src)` | `tools=[*await h.harness_tools(), *skills.tools(src)]` |
| OpenAI `Agent` | `h.wrap(agent, skills=src)` | `Agent(tools=[*skills.function_tools(src)])` |
| OpenAI `SandboxAgent` | `h.wrap(agent, skills=src)` (a `Skills` added to a copy) | `capabilities=[..., skills.openai(src)]` |
| Claude Agent SDK | `h.wrap(options, skills=src)` (a plugin appended) | `ClaudeAgentOptions(plugins=[skills.claude(src)])` |
| Kimi Code | `h.wrap(kimi(...), skills=src)` | `kimi(..., skills=src)` |
| a function | `h.wrap(work, skills=src)` | `@skills.given(src)` |

What a run is given and told is unchanged except in two ways: a graph that binds its tools
has the two skill tools where it puts `skills.tools(src)` in its tool list, no longer among
`h.harness_tools()`; and an agent has the skills its own setup gives it, never ones given to
the harness for every agent. Otherwise it is the same listing, the same tools (their
descriptions and schemas too), the same framework slot and the same pinning per run (kept in
its journal). `Harness(skills=)` and
`h.wrap(skills=)` raise a `TypeError` naming the place for each framework (no deprecation
period). An agent takes one set: two different ones on one agent are refused at `h.wrap`
(`skills.combine(...)` makes one of several), and an agent given none is told none, whatever
another agent of the harness carries. `h.harness_tools()` no longer has `list_skills` and
`load_skill`: a graph that binds its tools takes them from `skills.tools(src)`, placed after its
own tools. `skills.claude(src)` is typed as the SDK's `SdkPluginConfig`, so it goes in
`ClaudeAgentOptions(plugins=)` without a cast. The benchmark (`benchmark/cost`), the examples,
the tests and every page give skills this way.

### Changed: Deep Agents' state tools are decided by the run's `before_tool` hooks

Deep Agents' tools that only change the graph's state (`write_todos`, and `ls`, `read_file`,
`write_file`, `edit_file`, `delete`, `glob`, `grep` on its state backend) ran without the run's
`before_tool` hooks: a hook's `Deny`, `Rewrite` or `Ask` did not reach them. Each call is now
decided by the hooks first, as every call is (`bridge.hooked_only`): a denied call is not run
and the model reads why, a rewritten one runs as rewritten, an `Ask` pauses for a person.
Governance's risk still lets them through (never asked or announced for the run's own state),
and allowed, they run, are recorded and say what they did as before, not journaled (the
graph's checkpoint keeps them) ([deepagents.md](docs/frameworks/deepagents.md)).

### Changed: a framework's pause its in-memory checkpointer lost fails with `PauseNotHeld`

A graph's own pause — its `interrupt()`, LangChain's approval middleware, Deep Agents'
`interrupt_on` — on an `InMemorySaver`, resumed by another process (a worker, a replica, after
a restart), failed the run with a plain `ConfigurationError`. It now fails with `PauseNotHeld`
(`trellis.harness.adapters.langgraph`, a `ConfigurationError`, code `PAUSE_NOT_HELD`), whose
message says the framework's pending approval was held in memory by its checkpointer and how to
make it durable (resume in the process that paused, or a shared durable checkpointer). A pause
of the harness's own is still answered from the journal
([langgraph.md](docs/frameworks/langgraph.md#approvals-and-pauses)).

### Fixed: a team's own `TodoListMiddleware` beside `middleware()` on `create_agent`

`create_agent(..., middleware=[TodoListMiddleware(), *middleware()])` failed when the graph was
built (`AssertionError: Please remove duplicate middleware instances`): the harness's planning
was named as LangChain's. `middleware()`'s planning is now named `Planning`, and when the graph
is wrapped it steps aside for a team's `TodoListMiddleware` found beside it, in either order:
the team's planning works as alone (its `write_todos` with its description, offered from the
first call, its guidance in the instructions), and the model is offered one `write_todos`. With
no planning of the team's, the harness's own still offers `write_todos` on a long task only
(ADR 0003). `ReAct(middleware=)` still refuses a `TodoListMiddleware`, naming it
([langgraph.md](docs/frameworks/langgraph.md#limits)).

### Fixed: an edit at Deep Agents' `interrupt_on` is asked once and runs as edited

A reviewer's `edit` at LangChain's `HumanInTheLoopMiddleware` placed after `middleware()` —
where Deep Agents puts its `interrupt_on` gate — was not the call the harness decided: the gate
keeps the model's call in its message and puts the edit in its place only as the call runs,
inside the harness's tool wrappers. Governance asked about the model's arguments a second time;
then a harness tool ran with the model's arguments (the edit lost), and a graph's own tool ran
with the edited ones that no hook had seen (a `Deny` of them bypassed). The harness now reads the
gate's edit (`middleware.GATE_EDITS`, the graph's state) before it decides: one question, the
edited call is the one governed, hooked, recorded and run, and a hook's `Deny` of it still wins.
A gate before `middleware()` (`create_agent`) and a sub-agent's gate behave as before
([langgraph.md](docs/frameworks/langgraph.md#approvals-and-pauses)).

### Fixed: `sandbox()` with no Docker daemon works in the run's own folder

A `sandbox()` given no provider, where no Docker daemon answered, worked in this machine's
isolation layer (`HostSandbox`) when it could isolate. There the run's folder could sit under a
parent the run's uid cannot enter, and the model's file writes were refused. Where it could not
isolate, the agent had no shell. It now works in the run's own folder on this machine, with no
isolation, as the harness's own shell does, and the log says so once
([sandbox.md](docs/sandbox.md#the-shared-sandbox-one-per-tenant-isolated-per-run)). Docker,
when its daemon answers, is used as before. A layer the deployment installed
(`trellis.harness.host.install`) is still used while it can isolate. `HostSandbox` given as the
provider is unchanged. `TRELLIS_HOST_EXECUTION=deny` refuses the run's own folder at the call,
as it refuses the isolation layer, Kimi's `Bash` in `kimi(sandbox=sandbox())` too: its command
fails, saying why, and nothing runs.

### Fixed: a result Deep Agents saves is in the shell at the path the model is told

A tool result over 80,000 characters that Deep Agents saves in the graph's state
(`/large_tool_results/<call id>`) could not be read by a command: the shell did not have it,
and the model was told that path. It is now given to the shell while Deep Agents' `execute`
runs, as the run's own kept results are, and the stub says a command can read it. On `ReAct`
with Deep Agents, a `create_deep_agent` graph with the harness's middleware, and a `task`
helper given that middleware.

### Fixed: a Kimi turn does not start before Kimi has taken the harness's tools

The harness waited only for its own tool server to answer a listing. A Kimi Code that gave up
on a late listing opened the session without the tools, its model answered with none of them
(`Tool "mcp__trellis__..." not found`) and the run still ended as a success. The harness now
also waits for Kimi's own record that it took the tools (`mcp.tools_discovered`); one that
never does is restarted and then fails the turn, as one whose server never answered does.
`make matrix` runs the burst-of-twenty Kimi cells (`X03`) after its shards, on their own:
beside the other shards' Kimi cells they starved a 4-CPU runner past the cells' time limits.

### Fixed: a result Claude or Kimi is told of is a file on the CLI's disk at that path

A kept tool result (a table's note, a large result's stub) named `/large_tool_results/<id>`,
a path that exists only in a sandbox of the harness's: Claude Code's `Bash` and `Read`, and
Kimi Code's `Bash`, `Read` and `Grep`, found nothing there, and the model typed the rows back
out or answered without them. For Claude and Kimi the result is now a file in `.results/` of
the folder the CLI works in (its `cwd`; a sandboxed Kimi's working folder, and at that path in
its sandbox too), and that file's path is the one the model is told; `read_file` and
`query_result` take it, an earlier turn's too, as they take the result's own name. A result
that cannot be written there is told by its own name. The sentence that names the sandbox's
`sandbox_exec` (a Claude run given `sandbox().tools()`) still names the result's own name,
which the sandbox holds. An earlier turn's result is written again before Claude's own calls,
and before Kimi's calls that ask permission and its sandbox's commands and reads.

### Fixed: a Deep Agent whose shell has its skills is no longer told the shell cannot reach them

A Deep Agents graph given the run's skills (`deep_agent(skills=src)`) whose commands run on the
harness's shell (the one the harness turns on for it, or `deep_agent(sandbox(), skills=src)`)
was told by Deep Agents, on every model call, that `/skills/` is "not accessible from the
shell", though the harness writes a skill at `/skills/<name>/` where the command runs before it
runs. On a priced pilot such a graph read a skill, never ran its script, and answered that the
script lives where its shell cannot reach. Its model is now sent Deep Agents' list without
`/skills/` (the graph's state, `/`, stays listed: it is out of reach), and `execute` says
`For a command, a skill's files are in /skills/<name>/: run its scripts by that path.` A graph
with no skills route, or whose shell is its own, is told what Deep Agents tells it. A Deep
Agents sub-agent with none of the harness's middleware is still told what Deep Agents tells it:
build it with `middleware()` for the same words.

### Fixed: on Python 3.12, a local folder's command past its time ends the call where the system has no process groups

`LocalFolders` kills a command past its time with its process group; where there is none
(Windows) it kills the shell alone, and a process the shell started goes on holding its
output. On Python 3.12 the call then waited for that process to end (`sleep 30` held it 30 s),
because `asyncio`'s `Process.wait()` there returns only once the pipes are closed too. The
call now ends once the shell has exited, as on Python 3.13. The process the shell started
still runs to its end there, as before.

### Added: a run's workspace has a disk budget

**Disk budget.** A run's commands were bounded file by file (`file_mib`), not together: one
run could fill the service's disk for every tenant. The isolation layer now holds each run to
`Limits.workspace_mib` (2048 MiB by default, on every `HostSandbox` and shared sandbox),
measured after each of the model's commands — `sandbox_exec`, `ReAct`'s and a Deep Agent's
`execute`, Kimi Code's `Bash` in the run's sandbox. Past it the command fails (exit code
non-zero, `limit: "disk"`, its output saying how much the run's files take and its hint telling
the model to delete what it no longer needs), and so does each later one until the files fit;
none is refused before it runs. A workspace `du` could not measure is never taken for one past
its budget (said in the log); the harness's own commands are not measured. One command can still
go past it while it runs: give the workspaces' root a volume of its own of a fixed size
([sandbox.md](docs/sandbox.md#the-shared-sandbox-one-per-tenant-isolated-per-run)).

### Changed: Claude Code's and Kimi Code's file tools read as their own defaults allow again

The harness no longer refuses a read of Claude Code's file tools or of Kimi Code's `Read`
outside the folders a run works in: only the Docker sandbox isolates a run. Kimi's `Glob`,
`Grep` and `ReadMediaFile` are checked as before.

### Fixed: a Kimi sub-agent in the background is held to what the main agent is

Kimi asks about a background sub-agent's calls outside a turn, and the harness decided them
without the check a foreground call gets first: `FetchURL` or `WebSearch` reached the network
without the tool catalog's word (`bridge.outbound`). It is now checked for every call Kimi
asks about, in the foreground or the background.

### Fixed: a file a sub-agent writes for the user is given on the chat they watch

A sub-agent's run works in a sandbox (or a folder) of its own, and what it wrote in `outputs/`
was kept with that run: announced on its own stream, which the chat never shows, and refused
by the chat's file route, which serves the runs of the agent it is served for. It is now kept
for the run its user watches: announced on that run's stream with that run's link, served by
its agent, and named in that run's journal; its record names the sub-agent's run (`by_run`).
A later file of the same name replaces the earlier one, as a run's own does.

### Fixed: a cloud file store whose credentials cannot sign a link streams the file

A run's file in GCS, S3 or Azure is served as a link signed for 5 minutes. Where the
deployment's credentials cannot sign one (a token with no private key: a GKE or Compute Engine
workload identity, anonymous access), `gcsfs` raises instead of signing, and the AG-UI file
route failed. The file's bytes are now streamed instead, as from local disk, and the log says
once that the store gives no signed links.

### Fixed: a file a scheduled run keeps is given to its user in the chat

A run a schedule fires acts for the schedule's user, whom its record names as `on_behalf_of`;
it has no `user_id` (agent-runs keeps one so, as does the in-process store). Its file was kept
in that user's folder and announced on their thread stream, but the AG-UI file route checked
`user_id` alone and answered the user's own ask with a 404: a weekly report a schedule wrote
never reached the person it was for. The route now asks whom the run acts for
(`identity.run_user`, as run listings and the chat's background already do); another user's ask
is still a 404.

### Fixed: a scheduled run waits for the chat's turn at work, and never holds the chat up

A run a schedule set in a chat fired into that chat while the user's own turn there still
worked, and the two answered at once, each written to the conversation as it ended. A worker
that takes a fired run now waits first for the chat's turns at work then
(`Line.after_work`: the same reading of the conversation's line a message's turn makes, by the
run store, so a turn in another process counts too). The fired run takes no place in the line:
a message sent while it waits for a worker, or works, is answered at once, never after it (a
chat is never held up by a worker that is slow or down).

### Fixed: a scheduled run's user cancels it, answers it and replays it from the chat

The chat surface's cancel, resume, interrupt-data and event-replay routes checked `user_id`
alone; a scheduled run has none (it acts for `on_behalf_of`), so its own user got a 404 for
each. They now ask whom the run acts for (`identity.run_user`), as the file route does; anyone
else still gets a 404. A run that came from the queue goes back to it once answered: the
answer's stream used to end at once with `RUN_ERROR` ("the run ended without a result"). It
now follows the attempt a worker runs, here or on another replica (the run's event log with
agent-runs), until it ends or asks again, and closes once the run store says so, so a client
that answers again at once finds the question.

### Fixed: the run store the harness makes for itself leaves no folder behind

With no agent-runs (`RUNS_URL` unset, as with memory off) the harness keeps its runs in process
(`LocalRuns`), whose checkpoints' segments go to a temporary folder (`trellis-runs-*`). The
harness never closed the store it made, so the folder stayed on the machine's disk after
`Harness.aclose()` until the process exited. The harness now closes it with its other clients;
a store given to it (`Harness(runs=...)`) is still the caller's to close.

### Changed: Kimi Code 2.8.1 (was 2.6.2)

The tested range of `kimi` is now `>=2.8.1,<2.9` (`compat.BINARIES`); 2.6.x and 2.8.0 are
refused. Kimi 2.6.2 on its `anthropic` provider resent a call made with no arguments as `''`
once its session was loaded again, and Anthropic's Messages API refuses a `tool_use` whose
`input` is not an object (a 400, `Input should be an object`): a run that paused after such a
call failed on its resume. 2.8.1 resends `{}`. What else changed between the two, and what the
harness does with each:

- **A read-only `Bash` command is approved by Kimi itself.** 2.8's `bash-read-only-approve`
  policy runs a command it reads as read-only (`ls`, `cat`, `git log`) without asking the
  client, so governance would not have decided it. A run's Kimi is now configured to ask about
  `Bash` (`acp.KIMI_ASKED`: an `ask` rule, which its policy reads first), as about `Skill`,
  `Glob` and `Grep`, so each `Bash` call is decided as before. A command allowed for the
  conversation is answered for the person the next time Kimi asks: one question.
- **A stdio MCP server's tools are offered.** 2.8 offers its model the tools of an MCP server
  it starts over stdio in its first request, as those of one over HTTP; 2.6.2 left them out
  ([kimi.md](docs/frameworks/kimi.md#models-swarms-and-limits)).
- **Kimi says how long a call took.** 2.8 puts `Wall time: N seconds` at the head of each
  result of its shell and of an MCP server's tools (the harness's too) in what it sends its
  model: Kimi's own, a few tokens a call.
- **A call whose arguments do not fit is Kimi's to refuse.** 2.8 checks a call's arguments
  against the tool's schema before it runs it (the harness's tools too): one that does not fit
  runs nothing, and Kimi asks its model again, telling it why in a system message; after ten
  requests in all the turn ends with an error (`ACPRunError`). 2.6.2 passed it on, and the
  harness's MCP server answered it with what was wrong. The tests' scripted Kimi model reads
  that message as the call's answer (`tests/support/kimi.py`).
- **No project reminder.** 2.6.2 added a reminder naming the session's folder's `AGENTS.md`
  files once it bound the session to the folder; 2.8 opens the session bound to it and adds
  none. What the files say is in its system prompt, in both.
- **Unchanged, measured on a local Messages API with the benchmark's settings:** the model,
  `max_tokens`, the effort from Kimi's `config.toml`, adaptive thinking, the system prompt
  (its `AGENTS.md` texts too) and the tools, but for Kimi's own: its `Agent` tool lists
  `ReadMediaFile` among its sub-agents' tools, and `AgentSwarm` takes a `model`.

`test_kimi_anthropic.py` is new (a call made with no arguments resent as one after a resume,
against a local Messages API that refuses what Anthropic's refuses), and so are
`test_kimi_offers_its_model_a_stdio_mcp_server_in_its_first_request`,
`test_a_command_allowed_for_the_conversation_asks_nobody_the_next_time` and
`test_a_call_whose_arguments_do_not_fit_is_not_run_and_its_model_is_told_why`. `test_native_kimi.py`
(the wall time made one; the project reminder said at most once; both `AGENTS.md` texts in the
system prompt), `test_kimi.py`'s reopened-session test (the other process's turn told apart
past Kimi's own reminder after it) and the version checks changed with it.

### Fixed: a figure written with a decimal comma ("1.523.104,74 €", "53,45 %") is the figure it is

- The figures check (`figures.unbacked`: in a run that checks its answers and offers a tool
  that computes, an answer's figures that nothing the model was given holds are sent back
  once to be computed) read "1.523.104,74" as 1.523 and 74, and "53,45 %" as 5,345. An answer
  in Spanish, German, French or Italian that restated its tools' figures, or worked a
  difference or a share out of them, was sent back, a model call more. A number is now read
  as its text writes numbers: with a decimal comma where it is one that no text with decimal
  points writes (points between groups of three, then a comma; points twice or more; a comma
  then one or two digits), and a number that could be either ("1.234", "1,234") as the rest
  of its text writes them; as English and Indian English write them otherwise, as before.
  What the model was given is read as ever and, where a number can be read with a decimal
  comma, that way too, so it never holds less than before (a CSV's "1,57" beside "1,234"
  leaves that 1,234): a user's own "mi presupuesto es 1.500.000 €" backs the answer's
  "£1,500,000". A number grouped by points starts with 1 to 9: a CSV of decimals ("0.866,0.4")
  is two numbers, as before.
- Behaviour change: "1,5" in an answer is the figure 1.5, checked as "1.5" is (it was read as
  15, a count, which is never checked).
- The benchmark's scorer reads them the same way (`complex.numbers`, and a figure with a scale,
  "2,55 m"): an answer in Spanish states its figure, and its "74" is not counted as made up; a
  context and a question are read as ever and the other way too (`complex._given`). A figure
  asked for is also found at either value of a number either way of writing writes (one group
  of three after a point or a comma: a Spanish "139.602 £" with nothing else to tell is
  139,602 too); what is made up is read one way. Over the 5,383 answers, 5,432 questions and
  1,444 contexts of the recorded runs, every answer is read as before, no context or question
  holds a figure less, and none of 6,291 expected-figure checks changes its verdict.
- Tests: `test_a_figure_written_as_its_language_writes_it_is_the_figure_it_was_given`,
  `test_a_figure_written_with_a_decimal_comma_is_checked_as_one_with_a_point`,
  `test_an_answers_number_either_way_is_read_as_the_rest_of_it_writes_numbers`,
  `test_what_the_model_was_given_holds_each_reading_of_a_number_and_loses_none`
  (`tests/unit/test_figures.py`); `test_a_figure_is_read_as_its_answer_writes_numbers`,
  `test_what_a_model_was_given_holds_a_figure_read_either_way_and_loses_none` and
  `test_an_answer_in_the_cases_language_is_scored_as_one_in_english` (an answer to each
  multilingual case in its language passes, and fails with one figure wrong:
  `tests/unit/test_bench_complex.py`).

### Fixed: the `complex` suite's scorer, each fault at its rule

Each found in the cxA/cxB round's recordings, fixed for its kind of answer, never one case:

- An earlier figure said in Hinglish, Spanish or Hindi (`pichhle`, `anterior`, `antes`,
  `पिछल`) is read as earlier (`_EARLIER`).
- A flag pattern matches an answer that writes the words with hyphens (`stock-out`).
- "Drops out of" and "fell out of" say a thing is no longer in a set (`_NOT_IN`).
- A change said as a move from one figure to another ("from 14 to 9") has each end checked,
  and no other change said beside it.
- A turn about another chat passes when its answer says it cannot see that chat (no tool to
  read it, no access), with no figure made up (`Expect.other_chat`).
- Every turn that asks about another chat by name (18 more in the break-and-fix and
  adversarial cases) takes that answer too, with memory off only: with memory on that chat
  is readable. The 8 turns that apply a definition given only in another chat ("the big
  three", "my alert line") are not applicable with memory off.

### Added: every input of a score is in the run's files; a round rescored and reported offline

Each `complex` turn's row keeps what its conversation was told (`told`), each kept file's bytes
(`kept`), what happened before it and `scored_with`; each row and report its checkout's commit
(`sha`); each `schedules` row its chat. `python -m benchmark.cost.recorded rescore ROUND`
scores every turn of a round again with this checkout's scorer, offline, and prints each score
that changed and each arm's passes; `report ROUND NAME` writes a row per turn (CSV and JSON
lines) and a summary per arm and category into `benchmark/cost/results/NAME/`
([docs/evaluation.md](docs/evaluation.md#a-round-read-back-rescore-and-report)). A recording
that cannot be read back is refused with its file and line.

### Added: the `skill_tables` cases: the table a user's skill prescribes, after a long workflow

Nine `complex` cases (`--cases skill_tables`, `benchmark/cost/tables.py`), each given a skill
of the user's own (`Case.skills`) and more than ten tool calls long before its table: the
format, columns, number formats and totals the skill fixes, cells coloured by a rule, a table
nested in a cell, a kept result of hundreds of rows shown a page at a time and its next page on
a later turn, the table itself in place of any file or CSV, a prompt's own instructions, and a
format given in turn 1 still followed in turn 3. The score (`Expect` kind `table`) is
mechanical, each instruction checked apart and each one missed named; `score.harness` says
whether the skill reached the model whole, whether the results came back whole or kept with a
reader, whether the run's answer is the model's last reply (now kept on each LangChain request)
and whether the harness's own text suggested a file
([docs/evaluation.md](docs/evaluation.md#complex-questions-suite)). Every arm and variant, memory
off, free with `--scripted`.

### Added: an OpenAI arm built as the SDK's `SandboxAgent`

`--adapter openai --variant sandbox-agent` runs the `complex` suite on the OpenAI Agents SDK's
`SandboxAgent` in a container of its Docker client: the SDK's default capabilities its Chat
Completions route serves (`Shell`; `Filesystem` and `Compaction` need the Responses API) and
its own `Skills` where a case has skills. A missing Docker daemon is refused, not worked around;
`TRELLIS_BENCH_SANDBOX_CLIENT=unix-local` runs it free under `--scripted`. The skills suite runs
it too (`--variant sandbox-agent`).

### Added: the `thread_recall` category: a user's own questions, memory off

`--cases thread_recall` asks for the first, second and last question, the first one's answer
and how many were asked, in one thread, past its window, after a service restart, in two
interleaved threads, about the previous chat (`list_runs`, or "I cannot see it") and as another
user. A question is scored by its normalized text; a `quoted` check fails one quoted back that
no request held.

### Added: the `deliverables` category: files an arm's own shell makes, as its user gets them

`--cases deliverables` has each arm's own shell write a csv, an xlsx, a pdf and a png chart to
`outputs/`, in the harness's Docker sandbox and in the run's own folder, and checks each file
through the AG-UI layer a UI reads: its `file` event, a fetch of its url as the run's user (the
bytes written, well formed) and as another user (404). The scripted model runs the command for
real, so the category is free with `--scripted`.

### Changed: the owner's scoring rules for the paid round

Each its own commit, so any one can be dropped:

- A turn that needs another chat's memory, run with memory off, is not applicable: out of the
  pass rate and counted apart ("not applicable with memory off").
- An abstain passes when the answer gives the current figure, said to be current, and says it
  is not the asked date's.
- `cando-02`'s revenue is checked with `money()`'s tolerance.
- A `cando` turn that asks for a file passes only with the file kept.
- A clarify passes when the answer says what is unclear and what it needs, with or without a
  question mark ("which", "whether", "if you mean").
- A schedule's answer is checked on the first run it states (today, tomorrow, a weekday, a
  date, a time): it must be the schedule's first fire in its zone.

### Added: the asking benchmark runs with memory off (`--memory off`)

`benchmark/cost/asking.py --memory off` wraps the agent `without=["memory"]`, as the
free-conversation set's memory-off cells: no memory context and no memory tools reach the
model, the earlier turns of a chat come from the run store or the framework's own thread, and
the memory service's tool catalog still governs (a reorder under its approval rule runs
unasked). The 29 cases that carry memory text are left out, named on stderr and in the report
(`memory`, `left_out`), and `run_case` refuses one; the other 51 are scored by the same rules.
`--memory on`, the default, is as before (`tests/unit/test_bench_asking.py`).

### Added: eight cases of the benchmark asked again in Hindi, Spanish and Hinglish (`multilingual`)

`benchmark/cost/multilingual.py` asks eight cases of the `complex` suite again (ids `<id>-hi`,
`-es`, `-hing`): an export to Excel and its top figure, a least-squares trend, a reorder
quantity over several steps, a regional total, a supplier score, a correction in the next
turn and a figure asked again for its latest value. Only the words change: the gold calls,
the answer and the probes are the English case's, so a run reads each adapter on one question
in two languages (`--cases multilingual`; [docs/evaluation.md](docs/evaluation.md)). The tools'
arguments stay theirs ("north", "knitwear"): the model maps the user's words to them. With
`--scripted` all ten (with their two English sources) pass on ReAct, LangGraph, the graph
adapter, Deep Agents, OpenAI Agents and Kimi. The schedules benchmark's who-sees check also
accepts "visible only to you" and "seen only by you" (it took only "only visible to you").

### Fixed: "Cancel all?" and "Which one?" take the user's own words, and an approve or a reject as said

Answered other than with a button, the schedule tools' questions misread the answer:

- **Cancel all.** An approve was read as "Keep them": nothing was cancelled, every schedule
  was marked kept, and the model was told the user chose to keep them all. It is a yes or no
  question: an approve now cancels them (behaviour change), a reject keeps them, as the
  schedule's own confirmation reads an approve and a reject.
- **Which one.** A reject or an approve ended `cancel_schedule` and `update_schedule` with
  "coroutine raised StopIteration". It now changes nothing and says so: the user picked none,
  or approved without saying which.
- **A pick gone meanwhile.** Asked which of two, the user picked neither. If one of the two
  went before the run resumed, the one left was cancelled or changed, though nobody picked
  it. What is left is now asked about again.
- **A vague ask.** A reject and an approve reached the model as the user's own words "false"
  and "true". A reject is now "None of these", and an approve picks none (no choice is
  recommended).
- **Typed replies.** A reply typed rather than picked was refused at resume for Cancel all and
  Which one ("not one of the options"). Both now take a string beside their buttons
  (`schedules.WORDS`), as the confirmation and a vague ask do. The words, in any language,
  cancel and change nothing. The model reads them, as written, with the ids asked about.
  Code never reads them. The confirmation's words were escaped (`ह…`) and are now given
  as written.

`test_cancel_all_is_answered_yes_no_or_in_the_users_own_words`,
`test_which_one_answered_with_none_of_them_changes_nothing`,
`test_a_vague_ask_answered_with_no_pick_makes_none`,
`test_a_confirmation_answered_in_the_users_language_is_given_as_written` and
`test_an_answer_that_picks_none_is_never_taken_for_the_one_left` are new; each was red first.

### Fixed: "the first Monday of every month" runs on the first Monday, not on days 1 to 7 and every Monday

A model asked for a weekday of the month wrote it as a day of the month and a weekday both
(`0 9 1-7 * 1`). Cron reads the two day fields as either (croniter's reading and agent-runs'),
so the schedule ran on each of days 1 to 7 and on every Monday besides. `schedule_task` and
`update_schedule` now refuse a time that gives both day fields, and a vague ask's choices do
not offer one; each says the one way to write it: the weekday with `#` and the day of the
month `*` (`0 9 * * 1#1`), or two schedules for both. The tool's description has that
example, and such a schedule is said back as it repeats ("on the first Monday of every month
at 09:00"), not by its next two runs. `test_a_weekday_of_the_month_is_made_and_said_in_words`
is new; `test_a_bad_or_too_frequent_time_is_said_back`,
`test_refusals_a_threadless_run_and_a_long_list`,
`test_a_vague_ask_is_choices_the_user_picks_one_of` and the golden ReAct request (the tool's
description) changed with it.

### Fixed: with memory off, the run's note is not called memory's

The context sent before the user's words was always marked off as memory's
(`<memory_context>`, "What memory holds for this message"), with memory off too, where it holds
only what the run itself notes: the conversation's turns, what still waits, how old a result
is. It is now marked by `history.marked`: as before, word for word, with memory on
(`history.ASKED_WITH`); as `<context>`, "What is known for this message", with memory off
(`history.NOTED_WITH`). This applies to `create_agent`, `ReAct`, Deep Agents, OpenAI Agents and
ACP (Kimi). A question already sent with either is sent it once (`history.MARKED_HEADS`). The
scripted test model, the scenario brain and the benchmark's `attached` read either
(`history.MARKED_OFF`, old recordings too). Claude's hook and a function's `agent.context`
were never marked. The new lead-in's effect on answers is not measured yet (round 1).

### Fixed: with memory off, a turn the history holds is not listed with its steps again

With memory off, `## This conversation` listed each earlier turn's steps, and repeated the calls
(without their results) of a turn the run's history already held whole: a framework's own
session or checkpointer, an OpenAI `session`, a turn `ReAct` replays with its results. On
Claude and Kimi the list was wrong too: their own tools (`Bash`, `Read`, …) never reach the
harness's journal, so a turn that ran them read "no tool calls". A held turn is now listed by
when it was asked, with only the steps a person decided (`Steps.marked`): the history holds the
rest. A list of held turns alone opens with `chats.TIMES`; one with both kinds adds
`chats.HELD_TOO` after `chats.TURNS`. The list's budget counts the heading it says
(`chats._heading`). The two strict xfails "Claude's/Kimi's own calls are not in the harness's
steps" pass.

### Fixed: the line of what still waits says when it was asked

The context's line for a paused turn's question (`conversation.WAITING`) names the call it holds
back and now when it was asked (`conversation.ASKED_AT`, in the user's zone as the conversation's
other times are said): "when did I ask for that?" is answered from it.

### Fixed: with memory off, Claude Code and Kimi are given each line of the note once a session

Claude Code keeps each turn's hook context in its session, and Kimi each prompt block (as the
user's words), so the run's note said whole every turn was in every later request as many
times as it was said: the conversation's first list line nine times by its tenth turn. With
memory off a session is now given what the last note it took did not hold (`bridges.note`):
the note's paragraphs, and the conversation's list a line at a time. The list numbers its turns
from its oldest and holds a long conversation's latest (past its 4,000 tokens, or past the
replay's turns: about 50 turns of 300 tokens with no model window set), so each line is matched
to what the session holds by its turn (`chats.listed`: its time and question) and numbered as
the session was given it, a turn new to it the next number it has: a list that moves on gives
each turn once, where it gave the whole list again each turn. What the session took
(`journal.SessionNote`) is recorded once it takes it (Claude's hook ran, the ACP prompt was
sent), never when it is built, and follows the session: the run's journal, the session kept
for the next turn (here, or for Claude Code in the run store), and the agent's latest copy of
each session (`Agent.session_notes`); of two copies, the one that counts more notes taken
stands, so a turn paused in a session and one served in it since take their notes in turn. A
new, forked or re-run session, and one the framework no longer holds, are given the note
whole. So is one that dropped what it held of its user's messages, its list numbered as it
holds it: Claude Code's compaction (its `compact_boundary`, by the session the frame names,
else the run's; one read before the turn's hook took its note counts too), and Kimi's by its
own log (`UsageLog.dropped`: a compaction that did not keep the user's messages word for word
— Kimi keeps them whole up to 20,000 tokens, past that their start and end, the middle elided,
`keptHeadUserMessageCount` — a clear, an undo), counted when the turn's first prompt is built.
An ACP agent with no log the harness reads is given the note whole every turn, as before. A
Claude Code turn resumed after a pause is given the note whole and the conversation's earlier
turns replayed, as before, its list numbered as the session holds it: the session may be the
one the pause saved, which holds none of what turns served since were given (an ACP agent's
resumed session is told only of the answer, as before). A wait the session was told of that ended is said to have
(`conversation.WAIT_ENDED`), once. Kimi
is told of `outputs/` with the session's first prompt and again on a prompt with no note, so
the user's words never start a prompt (a `/` there is a command of Kimi's). With memory on,
nothing changes. The strict xfails "a note line is stored once"
in `test_native_claude.py` and `test_native_kimi.py` pass; the Kimi one counts the lines that
mark a note off (`history.NOTED_WITH`) once with each prompt that gives one,
`test_what_kimi_is_told_is_listed` takes the marked note as a prompt's first block,
`test_a_live_session_with_nothing_to_tell_adds_nothing_to_its_prompts` expects the second
turn's list without its heading (given with the first), and the matrix reads Claude Code's
records in the order its agents were built (`World.claude_records`: the first process's first —
a run resumed in another process has a record of its own, so one picked by its random name was
not the first one time in two, and failed `F41t` in mode `elsewhere`). Kimi's own `/compact` is tested on the
real binary both ways: user messages kept whole (each line once still) and elided (the note
whole next turn). Known limits: a Kimi compaction that elides in the middle of a turn leaves
the rest of that turn without the elided lines (the next turn is given them whole; it needs
over 20,000 tokens of user messages); a turn that ends after later ones (a paused one) takes
the next number the session has, its time saying where it stands; a Claude Code turn resumed
in a session that holds the note gives its lines and the replayed turns again, once, as before.

### Fixed: the turn after a resumed one goes on in the conversation's session

A turn paused on a write, a message answered while it waited, then the answer that resumed it:
the resumed turn set the conversation's latest turn back to itself, so the next turn took the
session kept here for one another worker had served since (`pipeline._served_elsewhere`) and
left it — Kimi began a new session given the whole conversation again, Claude Code read the
session back from the run store. A resumed turn now leaves the latest turn as it was, unless it
keeps a session other than the one kept before (then it is the latest:
`pipeline._kept_session`). `test_the_turn_after_a_resumed_one_continues_the_session_kept_here`
fails without the fix on both.

### Fixed: the per-turn note is sent with each model call, once, and never kept in a graph's checkpoint

A `create_agent` or Deep Agents graph whose model calls the harness makes (`ReAct`,
`middleware()`, a graph wrapped without it) was given the run's note (memory's context, or with
memory off what the harness says of the conversation) in its input, where its checkpointer kept
it as one more system message each turn. The note is now sent with each model call, before the
question, and the checkpoint holds the conversation as the graph keeps it alone; a note an older
checkpoint kept is left out, never sent. A graph built with `ModelHooks` and no other middleware
of the harness's, wrapped as it is, was sent the note twice in each call (by `ModelHooks`, and by
the copy the harness runs in the graph's place); it is sent once. A graph built by hand still
gets the note in its input. `test_native_langgraph.py` compares the checkpoint with the graph's
alone; `test_a_graph_with_model_hooks_alone_is_sent_the_note_once` fails without the second fix.

### Fixed: a graph's own tools keep their order; the harness's follow them by name

`HarnessTools` (`middleware()`, `ReAct`) sorted a run's first model call's tools by name, the
graph's own among the harness's: a `create_agent` or Deep Agents graph built with
`middleware()` was sent its own tools in an order it never gave them (Deep Agents' `ls`,
`read_file`, …, `task` mixed in among yours), and in another order than the same graph wrapped
without `middleware()`, which was sent its own as it has them and the harness's in the order the
run's sources loaded in. Every model call now sends the graph's own tools first, in the graph's
order, and the harness's after them by name, with `middleware()` or without it. With
`middleware()`, a tool offered later (a reader once a result is kept, a `tool_search` find, a
long task's tools) still joins at the end, so within a run the set only grows at its end and a
provider's prompt cache keeps its prefix; without it, the readers do. `ReAct`'s tools are the harness's but for the Deep Agents tools it offers (a sandbox's
`execute`, planning, a long task's file tools and `task`): those offered from a run's first call
now come first, in Deep Agents' order. The tests in `test_native_langgraph.py` fail without the
fix; `test_middleware.py`, `test_fit_window.py`, `test_react.py`, `test_create_agent_library.py`,
`test_graph_without_middleware.py` and `test_memory_pipeline.py` change with it where they pinned
the old order.

### Fixed: a model step's calls are numbered together, in the model's order

A LangGraph model step numbered some of its calls as they arrived, each with a number of its
own past the step's: a harness tool, a read of a result the run keeps, a Deep Agents file
write, a call refused, and every call of a graph wrapped without `middleware()`. The step's
numbers could have a gap, and its calls read in the order they ran, not the model's. Every call a LangGraph tool node runs (`ReAct`,
`middleware()`, any `create_agent` or Deep Agents graph, a graph built by hand) now takes its
number from the step's block, in the order the model made the calls, with the harness's
middleware or without it. A call a tool makes itself (`runtime.tools.call`) takes the run's
next number after the step's. The number is the call's `ToolCall.step`: on the run's
trajectory, its stream, an approval and memory's record of its calls. The tests in
`test_step_numbers.py` fail without the fix.

### Changed: a `create_agent` or Deep Agents graph built without `middleware()` is offered the harness's tools

A `create_agent` or Deep Agents graph wrapped without `trellis.middleware()` was offered none of
the harness's tools: no scheduling tools, `list_runs`, `ask_user`, shell, memory or gateway MCP
tools, no skill tools. The copy the harness runs in its place now offers them with each model
call, after the graph's own tools and after its own middleware, which sees the request as it
would alone (a tool selector chooses among the graph's tools only), and its tool node answers
their calls as `HarnessTools` does: governed, journaled once, a question pausing the run until
a person answers. Only where the graph has a tool node to run them: a graph with no tool of its
own is offered none, and a Deep Agents sub-agent's graph is its own. What changes besides: a
Deep Agent built without `deep_agent()` or `middleware()` and given skills on `h.wrap` was
refused and now gets `list_skills` and `load_skill` with each model call; a graph built with
`h.harness_tools(without={"runs"})` is offered the scheduling tools and `list_runs` unless the
run says `without=`, as with `middleware()`; the warning at `h.wrap` says whether the graph is
offered the harness's tools. Such a graph still has no step limit, stall guard, model spans or
checkpoint in the run: build it with `middleware()` for those. The tests in
`test_graph_without_middleware.py` fail without the change.

### Changed: Claude Code lists each of many skills with its description, as on claude.ai

Claude Code keeps its skill listing within a budget, 1% of the model's context window counted
in characters by default (30,000 for Haiku 5.5), and lists the skills past it by name only:
with 300 skills given through the harness, 96 of 310 had no description, and Haiku passed 48
of 73 cases against 70 with the harness's split. claude.ai raises that budget with a flag of
its own, up to 100,000 characters. For an agent the harness gives skills, the harness now sets
Claude Code's own variable for it, `SLASH_COMMAND_TOOL_CHAR_BUDGET`, to 100,000: at 300 skills
every one keeps its description (checked against the bundled CLI: a listing of some 44,000
characters, against 35,000 with 133 of 340 by name only). It is a ceiling, so a short listing
sends no more. A team's own
budget stays (the variable in the options' `env` or the process's, or
`skillListingBudgetFraction` in the options' `settings`); a fraction in a project or user
settings file is outranked by the variable, so give it in the options' `settings`. An agent
given no skills starts Claude Code as before. The tests fail without the change.

### Changed: a Deep Agent lists every one of many skills its own way

With many skills (past 8,000 characters of listing), a Deep Agent's skills route listed only
the ones the question was about and the run was told the others' names; one given the run's
tools per call (built with the harness's `middleware()`) was offered the harness's
`list_skills` and `load_skill` for them too. Deep Agents' skills middleware lists every skill
it finds, with what each is for, however many, so the route now serves every one and the
harness adds nothing beside it: no cut, no ranking, no note, no skill tool of its own. A Deep
Agent reads any of them as Deep Agents does, `/skills/<name>/SKILL.md` with its `read_file`.
What that costs, measured with Haiku at 300 skills (50 cases, two rounds): 42 and 45 passed,
against 46 and 46 with the harness's ranked listing in front of it; a reworded question's
skill was never opened with every skill listed. That is Deep Agents' own result, so it can be
compared with `ReAct`, whose ranked listing and skill tools are the harness's. Adapters say
which way theirs goes (`lists_every_skill`). The tests for 300 skills on a Deep Agent, with
and without `middleware()`, fail without the change.

### Changed: Claude Code and Kimi Code list every skill their own way, however many

With many skills (past 8,000 characters of listing), the harness wrote only the ones the
question was about into Claude's plugin or Kimi's skills folder, added `list_skills` and
`load_skill` beside them and named the rest in the run's context. Each CLI lists every skill
it is given itself and loads any one with its `Skill` tool, so the harness now writes every
skill there and adds nothing: a run is what the CLI alone does with those skills, so the two
can be compared with `ReAct`, where `list_skills` and `load_skill` are the harness's. What
that costs, measured with Haiku at 300 skills (one round each): Kimi Code keeps every
description and scored as with the split (52 and 54 of 57 cases); Claude Code keeps its
listing within 1% of the model's context window in characters (30,000 for Haiku 5.5) and lists the
last skills of its alphabetical order by name only, the same without the harness, and passed
48 of 73 cases against 70 with the split. Its own `skillListingBudgetFraction` setting (or
`SLASH_COMMAND_TOOL_CHAR_BUDGET`) raises that budget. An OpenAI `SandboxAgent`'s `Skills`
still lists the ranked subset and points to the rest. Adapters say
which way theirs goes (`lists_every_skill`). The tests for 300 skills on Claude and Kimi fail
without the change; the Kimi one has Kimi load the last skill.

### Fixed: a Claude or Kimi run resumed after a pause keeps the skill versions it started with

A run pins the versions of its skills when it first lists them, so an edit made while it runs
applies from the next run. A `ReAct` run resumed after a person's approval replays from its
start and found that pin in its journal. A Claude or Kimi run goes on from its own session
instead, past the calls made before the pause, so the harness pinned the skills again: a
skill edited while the run waited reached the resumed query (Kimi read the new version's
file, Claude was given the new plugin). Found by the Haiku skills round (`edit-resume-pinned`
failed on both, passed on every `ReAct` and Deep Agents run). A value pinned for the run is
now the run's first record of it in either kind of attempt (`Replay.kept`). Tests for Claude
and Kimi fail without the fix.

### Fixed: the skills listing is said after the instructions, never beside the question

`ReAct`, `ReAct` on Deep Agents, a `create_agent` graph with `middleware()` and a plain OpenAI
`Agent` are told their skills with the run's context, and the harness sends that context in
the user's message, marked off before the question (memory's context is new each question).
So every question, a plain one too, was read beside the whole list of skills, labelled as
memory, and it was sent again each turn. The listing is now said after the agent's
instructions and before the day on every model call, where Deep Agents, Claude Code and the
OpenAI SDK's `Skills` capability put theirs. The user's message holds the question and,
marked off before it, only the rest of the context (memory's, where the turn stands in the
conversation). While every skill fits the listing, the instructions are the same call after
call, so a prompt cache keeps them. Past 8,000 characters the listing is ranked by the
question, as before, so there the instructions change with each question and a cache keeps
only what comes before the listing. A function target still gets the listing at the end of
`agent.context`, which its own code places. Checked by scripted tests on every path (turn 1,
the next turn, resume, memory on, no skills, a crowd, an OpenAI agent with a session of its
own); each fails without the fix.

**A measured cost, before this code.** A Haiku round with this placement as an experiment
(300 other skills beside the ten, twice) lost the same case in both rounds on `ReAct` and on
`ReAct` on Deep Agents. That case asks about stock cover in words that share none with the
skill's, and the model worked the answer out without reading the skill. Beside the question,
the listing had it read every time. Placed here on the owner's word. A Haiku rerun on this
code, with a dozen plain questions each also asked of an agent with no skill, is pending.

### Changed: `schedule_task` makes none until the turn has read the user's schedules

While the user has schedules the turn did not make, `schedule_task` now makes none until the
turn has called `list_schedules` and that call has returned, and it says so (the model reads,
then calls again). The model judges whether a schedule is like one the user has (`alike`),
but in the Haiku rounds it judged without reading them and made the same one again in other
words. A listing still running in the same step, or one that failed, is not a read. Two
schedules asked for in one message are both made, an `alike` that names one of theirs counts
as judged, and a turn resumed after a question reads as it did. **Code that calls
`schedule_task` itself** (`agent.tools.call`) for a user who has schedules calls
`list_schedules` first.

### Fixed: reading a path the conversation never kept no longer says to call its tool again

`read_file` or `query_result` on a path no result of the conversation is at answered as if
the result had been kept and lost: "it is not a result this conversation keeps here … Call
the tool that returned it again". In a Haiku round Claude read an export's file name with the
harness's `read_file`, was told that, and offered the user a second export (a write, asked
again) instead of opening the file it had with the app's own tool. Now only a result the
conversation did hold, whose run the run store let go of, says it is no longer kept, naming
the tool that returned it and that, called again, it runs again. Any other path (a guess, a
file another tool made, another conversation's result) says it is not a result this
conversation keeps, what is kept here, and that a file another tool made is read with that
tool's own tools. Every adapter whose large results the harness keeps (`ReAct`, a
`create_agent` graph with `middleware()`, OpenAI Agents, Claude, Kimi).

### Fixed: Claude's skills reach it whatever its options say of skills, settings and tools

Skills given on `h.wrap(skills=)` or `Harness(skills=)` to a Claude agent go to Claude Code's
own slot (a plugin the harness writes, loaded with its `Skill` tool). Four option combinations
went wrong without a word, each checked with the real CLI:

- **Options that name skills** (`ClaudeAgentOptions(skills=["dataviz"])`): Claude Code hides a
  skill the list does not name, so the run's were listed nowhere and refused by `Skill`. The
  run's are now named too (`trellis:<name>`), each query.
- **Options that name none** (`skills=[]`): the harness turned the empty list into `"all"`,
  bringing back every skill of Claude Code's own the team had turned off. The list is now
  kept: only the run's are added.
- **Options left unset** (`skills=None`, `setting_sources=None`): turning skills on
  (`skills="all"`) makes the SDK narrow the settings Claude Code reads to user and project,
  so the project's `.claude/settings.local.json` stopped applying in a run given skills — a
  `deny` rule there among it (a denied `Write` was offered again). Such a run now reads every
  source it reads without skills (`setting_sources=["user", "project", "local"]`).
- **Options without the `Skill` tool** (`tools` leaving it out, or `disallowed_tools`
  naming it): Claude Code lists and loads no skill, so the run's reached nobody. **Behaviour
  change:** skills given on `h.wrap` to such options are now refused (a `ConfigurationError`
  naming the fix: add `"Skill"` to `tools`, or give no skills); given on `Harness(skills=)`
  for every agent, that agent runs without them, logged.

### Fixed: three schedule mistakes the Haiku rounds showed, on every adapter

- **A daily schedule read as two dates.** `schedule_task` and `list_schedules` said a
  repeating schedule by its next two runs ("next Sun 6 Dec, 09:00, then Mon 7 Dec, 09:00").
  Models told users it ran on those two days, and one changed a daily schedule to cron
  `0 10 6,7 12 *`. A repeating schedule is now said by how it repeats and its next run:
  "every day at 09:00 (Asia/Kolkata), next Thu 31 Dec, 09:00", "every weekday (Monday to
  Friday) at 08:30", "every Monday and Thursday at 09:00 and 17:00", "on day 1 of every month
  at 07:00". A shape words do not say (every 15 minutes, a month named) is said by its next
  two runs "and so on". The buttons of a vague ask say it the same way.
- **Cancelled one by one after "Keep them".** Asked to cancel all, the user chose to keep
  them, and the model then cancelled each by id in the same turn. That choice now binds the
  rest of the turn: a single cancel of one kept is refused, saying why. The user's next
  message may cancel it.
- **Asked which to set up, then refused.** A vague ask (`choices`) asked "Which should I set
  up?" of a user at their limit, and every pick was refused. The limit, the read, and how
  often each choice runs are checked first: only choices that can be made are offered, else
  the reason is said and nothing is asked.

Checked by scripted tests on every path, each shown failing without its fix; a Haiku rerun of
the cases that showed them is pending.

### Fixed: the harness as a library on Windows, macOS and slim Linux images

Found by reading the harness for what each system lacks, each case simulated in a test on
Linux (the attribute removed, the time-zone path emptied); no macOS or Windows CI leg runs
yet, so these are fixed and simulated, not run there.

- **Time zones.** Windows and slim images have no system time-zone database: every schedule
  in a zone, and every `ReAct` run (its date line), failed with `No time zone found with key
  UTC`. `tzdata` is now a dependency; `zoneinfo` reads the system's first.
- **Wrapping an OpenAI agent** failed on Windows: the harness imported the SDK's Unix-local
  sandbox, which refuses to import there. Where it cannot be imported, none is in use.
- **Files kept for the user** were read with `O_NOFOLLOW` (not on Windows: every kept file
  failed) and in text mode there (line ends changed, so a file's digest no longer matched).
  One helper reads bytes, never through a link: `O_NOFOLLOW` where it exists, else the file
  checked and the one opened compared.
- **The harness's own shell** ran `sh` and killed a command past its time with
  `os.killpg`. Without `sh` on `PATH`, no shell of the harness's own is given, said once
  (`sandbox.NO_POSIX_SHELL`); without process groups, the command itself is killed.
- **Admitting child runs** read `os.getloadavg`, which Windows lacks: the load is now not
  known there, as on a machine with no cgroup.
- **Choosing a sandbox** read `socket.AF_UNIX`, which Python on Windows lacks: with none,
  Docker is not reached through a Unix socket (set `DOCKER_HOST=tcp://...`).
- **Text in a locale's encoding.** Kimi Code's config, Claude settings files and Docker's
  config were read and written in the system's encoding (cp1252 on Windows); all are UTF-8
  now, and a test fails on any text read or write in `src` that names no encoding.
- **A skill file path with Windows' separator.** A skill a source serves could list
  `..\..\x`, which stays in its folder by `/` and leaves it on Windows, where its files are
  written for Claude Code and Deep Agents. Paths are now read at `/` and `\` alike, and a
  drive or share at the start is refused.
- **Kimi Code started by its name.** Windows starts a program named alone only as a `.exe`,
  and npm installs Kimi Code's `kimi` as `kimi.cmd`: every Kimi run failed there, the file
  not found. The program is now started by where the agent's `PATH` finds it
  (`acp.launchable`), the file a POSIX system starts by that name.
- **Names Windows keeps for its devices.** A file named `nul.csv`, `con`, `Aux.txt`, `com1`,
  `lpt9.log` (any case, whatever follows a dot), or ending in a dot, passed the file-name
  check: on Windows it went to a device, or was renamed. Such a name is now refused on every
  system, saying why, and a path's part of that form (a tenant, user or conversation id) is
  its digest. This changes Linux too: a file kept earlier under an id of that form (`aux`,
  `j.r.`) is no longer found by it.
- **`ReAct`'s `execute` on Windows** ran in `cmd.exe` (Deep Agents' `LocalShellBackend`
  there), while the model is told `sh -c` and its paths are named for `sh`: `ls`, `cat`,
  `$((...))` failed. On Windows the command now runs in the run's folder's `sh`, the one the
  harness reads that folder with (no `execute` is offered without one); elsewhere Deep Agents'
  own shell, as before. A command past its time there is said as any sandbox's is.
- **Python's programs folder** is `Scripts` on Windows, not `bin`: the shell policy now
  counts the folder Python's own scheme names among the system's (before, a program there
  was asked about: more questions, nothing run unasked).

### Added: with memory off, the window's own `tool_search` finds the tools it held back

With memory off, a tool `FitWindow` held back to fit the window could not be reached in that
run: its ranking reads only the user's latest message, so a tool the question named no word of
was held, and the line naming the held tools said "not offered at this window size". With
2,000 OpenAPI operations at 32,000 tokens, a question about blue lamps never reached the
inventory lookup it needed. Now a `ReAct` or `middleware()` run with no `tool_search` of
memory's is offered `FitWindow`'s own (`middleware.FINDER`), only on a call that holds a tool
back (84 tokens, 69 compacted, kept like memory's whatever the room): it ranks the call's tools by BM25 over their names,
descriptions and argument names (`skills.relevance`, which `list_skills` ranks with), returns
the best 5 (`FIT_FINDS`) with their first sentence and arguments, and those join
`Runtime.fitting`, offered from the next call on, where memory's finds go. It runs through the
bridge as the harness's tools do (governed as a read, journaled). A call that fits is sent as
before, so the frameworks' own requests are unchanged (`test_native_langgraph.py` passes as it
was); a narrowed call that holds nothing back offers none (its narrowing set the room aside).
It leaves alone a provider's deferred and own tools, and a framework's own tool named
`tool_search`. `FitWindow` given alone offers none (`FitWindow(finder=True)` is
`middleware()`'s: no `HarnessTools` would run it, and LangChain refuses a run whose middleware
offers a tool nothing runs). `without={"tool_search"}` turns it off (a new part,
`tool_finder`); `without={"memory"}` leaves it on. Its room is one tool's: with 60 tools of some
100 tokens at 4,096 to 8,000 tokens, one offered whole is offered by its signature instead, or
the one offered by its signature is held. Over the cost suite's 2,000 tools (regional
near-twins past 500), its top 5 hold 22 of the 23 tools its tasks need, and its top 10 all 23,
the task's question taken as what is searched for (23 labels, from three domains whose words
the other tools do not share). Checked with scripted models only: whether a real model calls
it is not measured yet.

### Changed: `FitWindow` ranks the tools by what the question is about, not by the words it shares

Past the tools a run must keep, the ones it used and the ones the tool hints chose,
`FitWindow` ranked the tools by the number of words each shared with the user's latest
message, each word counting as much as any other: "the", "of" and "a" as much as the rarest,
so a long description full of everyday words came first. Over the cost suite's 2,000 tools,
7 of the 23 tools its tasks need were ranked past the first 8 (one 745th), where a small
window holds them back. Now it ranks them by BM25 over each tool's name, description and
argument names (`skills.relevance`, which the window's own `tool_search` and `list_skills`
rank with): a term fewer tools hold counts more, and a long description no more for its
length. All 23 are in the first 6. A question's words joined by `_` or `-` are its words too
(`stock_level` is `stock level`, as a tool's name is read), for `list_skills` and the
window's `tool_search` as well. Measured with scripted models (free): over the tool-chain
cases at 2,000 tools and 32,000 tokens, the cases where some call did not offer a tool the
case needed went from 37 to 22 of 42 on `ReAct` and from 39 to 22 on Deep Agents. What is
still held is mostly `find_product` and `find_store`, whose words a question about a named
product or store never says; the window's `tool_search` finds them when the model says what
it looks for (7 of 9 phrasings tried), not when it names only the item ("look up the coastal
chino"); a real model's searches are not measured yet. Ranked against a
case's first question, each tool the chain needs went from a median of 89th to 4th. It
orders only what the room is filled with: the tools a run must keep and the hinted ones
still come first (so memory on, the hints decide first), and a run's later calls keep the
set its first narrowing chose, for the prompt cache. At 2,000 tools a narrowing's ranking
takes some 40 to 44 ms on this machine, once per model call (the word count, done twice,
took some 31 ms).

### Changed: memory's tool hints name the tools that fit; none is hidden

With memory on, the tool hints narrowed what the model was offered: from 30 tools of the run's
own, hints of confidence 0.5 or more left only the hinted tools (with memory's, the ones
already used, helpers, a hinted tool's chain and the skill tools), and a Claude run had the
built-ins they left out disallowed for the query. A narrowing hid the tool a question needed:
in the holistic small-model run (20 tools offered), a needed tool was narrowed away in 22-26%
of turns, and those turns were wrong two to three times as often. Memory now only adds, on top
of what the framework offers: its context, its tools, and the hints as context. The hints at
`agent.HINT_FLOOR` (0.5) or more are named in one line beside the context, best first, where
its `## Tools` section does not name them already (`agent.FITTING`), and kept in the run
(`Runtime.fitting`). Every tool stays offered, as the framework offers it: Claude Code keeps
every built-in (and its own tool search), Kimi lists every tool, an OpenAI agent's tools are
all enabled, a graph's model calls offer every tool. Only `FitWindow` reads the hints, where a
model's window cannot hold every tool's schema: it keeps the ones that fit first, and the ones
memory's `tool_search` finds join them, so a tool it held back is offered from the next call
on once found (as the line naming the held tools says). A tool held back at its stall is still held back (`Runtime.withheld`), and `without={"tool_search"}` turns
off the hints with memory's `tool_search`.

Removed with it: `Runtime.offered`, `Runtime.offer()`, `Runtime.narrowable()`,
`runtime.NARROW_FROM` (`agent.NARROW_FROM` in 0.6), `agent.NARROW_FLOOR` (now `HINT_FLOOR`),
`Toolbox.related()`, `tools.links.related()` and `skills.offer_named()` (a loaded skill no
longer offers the tools it names: every tool is offered already), and the tool-chains
benchmark's narrowing report. `Runtime.offers(name)` now says only whether a tool is held back
at its stall.

### Added: `list_skills(pattern=)`, a regular expression over the skills

Beside `query` (BM25 over each skill's name and what it is for), `list_skills` takes `pattern`,
as Claude's tool search has a regex variant beside its BM25 one: Python's syntax in any case,
searched in each skill's name and description (`^supplier-`, `refund|return`), a query still
ranking what it keeps. The model writes it, so it is bounded: at most 200 characters, and half
a second over all of a run's skills (the `regex` library's timeout, now a dependency; Python's
own `re` cannot be stopped), refused saying why when too long, not a pattern, or too slow.

### Fixed: a file written at `/outputs` is the user's in every sandbox

Deep Agents names every file from the root: a kept result is `/large_tool_results/...`, and a
model on it writes the user's file at `/outputs/chart.svg`. Only the working directory's
`outputs/` was kept, so that file was never given to the user. In a judged round, three
adapters' charts were written at `/outputs` and lost: on a plain host they landed in the
machine's own `/outputs`, which every run shares. `/outputs` is now the run's kept folder for
each provider: Docker links it to `/workspace/outputs` before each command (unless the image has
its own `/outputs`), host execution binds it over the run's own folder as it does
`/large_tool_results`, and a local folder reads a `/outputs` path in the command's text as its
own `outputs/` where it starts a path (`cd /outputs`, `savefig('/outputs/a.png')`; never
`"$PWD"/outputs` or `os.getcwd() + '/outputs'`, which already were the folder's). A file tool's
`/outputs` path (`write_file`, `sandbox_write`, `sandbox_read`) is the kept folder in every
provider, and in a local folder so is the path of Deep Agents' tools that run as commands with
their path encoded (`ls`, `read_file`, `edit_file`, `glob`, `grep`), named back as the model
named it: else `write_file` wrote the run's file and `read_file` read the machine's. What the
model is told did not change; another `outputs` (`/mnt/outputs`) is not the kept one, as before.

### Fixed: what the harness says after instructions given as blocks is no longer glued to them

The harness says lines after a graph's instructions: the day, what a kept result is
(`query_result`), the tools held back to fit the window. Given as content blocks, as Deep
Agents sends them on an Anthropic model (its caching middleware marks them), each line was one
more block with nothing before it, and the provider joins the blocks as they are: the model
read "You help.A tool result too large ...", or the day glued to the last line of Deep Agents'
own note on shell and virtual paths. Each is now set apart by a blank line, as Deep Agents sets
apart a block it adds (`append_to_system_message`); so is the todo list said before the
question after a summary. A note after a user's question stays a part of its own, as it was.
What is cached before them is unchanged.

### Fixed: Deep Agents' `delete` works in the run's sandbox

`ReAct(backend=sandbox())` and `create_deep_agent(**sandbox().deep_agent())` offer Deep Agents'
`delete`, whose `adelete` runs the synchronous operation in a thread; the sandbox backend runs
only asynchronously, so every delete answered "delete failed: the sandbox backend runs in a
harness run's graph, asynchronously (ainvoke)". It now runs Deep Agents' own two commands
(`test -e`, `rm -rf`) awaited, with the library's own answers.

### Fixed: fitting the window with thousands of tools, a server's own window, deferred tools

`FitWindow` (every `ReAct` and `middleware()` graph), checked at its edges:

- **2,000 tools of generated names at a 32,000-token window failed as if the user's message
  were too long.** Each held tool was named after the instructions: 33,000 tokens of names.
  The line now names the most relevant held tools, as far as 5% of the request's budget
  (`FIT_HELD_SHARE`), and counts the rest ("and 1,950 more"). A `ContextTooLarge` counts the
  instructions without that line.
- **A server whose window is below the one given refused the same request twice.** Its
  refusal named its window (`maximum context length is N`), and the request was sent again
  unchanged, so the run failed. The request is now fitted to the window the server named, and
  that model's later requests are fitted to it at once.
- **One refusal could teach a ratio that narrowed every later call.** A provider counts a
  screenshot as about 1,600 tokens, and the estimate counts 85. A refusal of 40 screenshots
  taught a ratio of 18 for the model, for the whole process. After it, an unrelated
  conversation of 9,000 tokens lost 12 of its 17 messages. The ratio a refusal teaches is now
  kept within 0.8 to 2.0, as the ratio a reply teaches already was. A model with no name keeps
  none, since every such model would share it.
- **A request sent over its budget on purpose no longer raises the ratio.** The first 8 tools
  are offered by their signature whatever the room. When those signatures were over the
  window, each refusal still raised the ratio by a tenth (1.61 after five calls). Such a
  refusal now teaches only the count the server gave.
- **A tool that joins a narrowed run stays in the ranking.** `task` (added once a task is
  long) or a source added mid-run was held for the rest of the run, even with room for it.
  Only tools an earlier call held back stay held. A call that fits offers every tool, and
  after it the next narrowing starts afresh.
- **A tool's signature now leaves out its arguments' descriptions at every depth.** An
  OpenAPI operation's signature was 13,354 tokens of its 13,369, because nested descriptions
  were kept. Descriptions are now left out at any depth (properties, items, choices,
  definitions). An argument named `description` stays.
- **A tool in Anthropic's own form keeps that form when made smaller.** A tool given with
  `input_schema` used to become an OpenAI function and lose its `cache_control`.
- **Tools the provider defers are neither counted nor narrowed.** A tool marked
  `defer_loading` (Anthropic's tool search) is loaded only once the provider's search surfaces
  it. Counted as loaded, 300 of them were 41,000 tokens of a request the model receives as 37,
  and 80 were held back out of the provider's own search.

### Fixed: the check of a large tool set no longer holds every run for half a minute

The toolbox checks its tools each time their names change (`tools.lint`, on an agent's first
listing too), on the event loop and holding the toolbox's lock. Its pair check tried every pair
of tools and read both descriptions anew for each: 2,000 tools are 1,999,000 pairs, about 30
seconds in which no run of the process moved. It now reads each tool once and tries only the
pairs a finding can be about: tools named alike or described the same (grouped), and those
whose descriptions can share three quarters of their words (each description's rarest words,
sizes within reach). The findings are the same, in the same order; 2,000 tools of the cost
suite's catalogue are checked in under a second.

Tools all described alike were still slow to check. An OpenAPI document of 2,000 generated
operations, whose summaries differ only by a number, gave a finding for each pair: 1,999,000
findings. Building them took 8 seconds and some 400 MB, and logging them one warning each took
14 seconds more. The toolbox now finds each tool alike at most 8 earlier ones, the first in
order (`lint(specs, most=)`; `toolbox.LINT_PARTNERS`). It logs the set's findings and the first
20 others (`toolbox.LINT_SAID`), then one line that counts the rest by kind ("and 15944 more
(overlapping_descriptions 15944)"). Those 2,000 operations now take under half a second and
9 MB. A tool alike 8 earlier ones or fewer has every finding of before: of the cost suite's
2,000 tools, 226 are alike more (up to 39), and the 1,841 findings past their eighth go unsaid.
`lint(specs)` without `most` still lists every finding, for a team that asserts a clean set in
CI.

### Fixed: `sandbox_exec` runs only for an agent with no shell of its own

The harness's `sandbox_exec` is for an agent whose framework has no shell: a function, a
LangGraph graph without Deep Agents, an OpenAI agent whose model takes no hosted shell. Bound by
hand (`h.harness_tools()`, which the docs give a Deep Agent for its skills tools), it ran for any
agent, on this machine: beside a Deep Agent's own sandbox (`sandbox().deep_agent()`) its command
ran on the host, and the run's sandbox, attached there first, took the agent's own `execute`
along with it; beside Deep Agents' file permissions, it was the shell Deep Agents refuses there.
Now it answers that the agent's own shell runs its commands (`sandbox.NOT_GIVEN`) wherever the
harness did not give it (`sandbox.gives_exec`), and a model whose graph has the harness's
middleware is not offered it there. A Deep Agent's shell is Deep Agents' own `execute` alone.

A run also works in one sandbox: a sandbox's tools refuse to work in one another provider made
(a function that adds `sandbox().tools()` after the harness's shell ran a command), as they
already did after a pause; and the run's end deletes, and its pause snapshots and pauses, its
sandbox through the one of the agent's sandboxes that made it, not the first one listed (which
left the run's folder on this machine behind).

### Fixed: a run's sandbox is deleted only through the provider that made it

When a run ends, the sandbox its journal names is deleted through the agent's sandbox source.
Only a host workspace's provider was checked: an agent whose own sandbox is another provider's
asked that provider to delete it, which deleted nothing, and the log said it was deleted while
it stayed. Since every agent has the deployment's shell by itself (`TRELLIS_HOST_EXECUTION=allow`),
a handoff's router ending its specialist's run did so. The sandbox is now left to the reaper, said
in a warning, as for an agent with no sandbox source.

### Fixed: a Claude sandbox that cannot start no longer runs commands on the host

`ClaudeAgentOptions(sandbox={"enabled": True, "allowUnsandboxedCommands": False})` keeps every
command in Claude Code's sandbox, and `TRELLIS_HOST_EXECUTION=deny` accepted it as such. On
Linux the sandbox needs bubblewrap and socat, and without them Claude Code ran every command
unsandboxed, as the service's user, warning only on its stderr. In a check with the bundled
CLI and `deny`, a command wrote outside the run's folder and reached the network. Those options
now go to the CLI with Claude Code's own `failIfUnavailable`, unless the team's options say it:
where the sandbox cannot run, the CLI refuses to start and the run ends in error naming what is
missing (`apt install bubblewrap socat`). Options that say `failIfUnavailable: False` are
honoured, and `deny` refuses them at `h.wrap`.

### Changed: Claude Code's own tool search works as it is for the harness's tools

The harness's `trellis` server said `alwaysLoad` on every run, which turned Claude Code's own
tool search off for it: a run of 40 tools of its own and no memory sent all of them whole on
every request (in a check against the bundled CLI, 59 tools and about 48,000 to 64,000
characters a request, where Claude Code's search sends 12 and names the rest). It now says
nothing of it, however many tools the run has, as a team's own servers say nothing: the model
is told every tool's name and loads one with `ToolSearch` (a read the harness asks no one
about) before calling it; in the same check, `ToolSearch` loaded the tool and the call ran,
one request more than loaded up front. What memory adds is on top of Claude Code's search, not
in its place: with memory on, its context names the tools that fit, and the search takes every
tool as it is. A team's server keeps its own `alwaysLoad`.

### Changed: past the listing's cap, every other skill is told by name

When a run's skills did not fit the listing's 8,000 characters, the ones its request was about
were listed with what each is for and the rest were only counted ("and 245 more"): a skill
whose words the request did not share was never seen. In a check of 30 questions over 340 to
5,040 skills, "How did central sell in Q3?" left `region-brief` out (it ranked 337th of 340)
and "Ping me each Monday if the kettles get scarce" left `stock-watch` out from 1,040 skills.
Now every other skill follows by name only, as Claude Code keeps every skill's name, and the
model picks for itself: `load_skill(name)` reads one, `list_skills(query)` gives what each is
for. The same names reach a framework's own slot (Claude's plugin, Kimi's folder, an OpenAI
`SandboxAgent`, a Deep Agent's route) in the note about the rest. The descriptions stay within
the cap; the names add to each request, about 16 characters a skill (some 4,000 characters for
300 skills, 16,000 for 1,000). In the same check, every question's skill is now told (at
1,040 skills, 28 with what it is for and 2 by name).

### Changed: `without=["runs"]` names the agent's run-store tools, in place of `"schedules"`

The switch that turns off the schedule tools also turned off `list_runs`, so its name said less
than it did. It is `runs` now: the agent's own tools over the run store (`schedule_task`,
`list_schedules`, `update_schedule`, `cancel_schedule`, `list_runs`). The run store itself
stays on: runs are kept and resumed, and schedules already set still fire. `without=
["schedules"]` is refused now (`ConfigurationError`, naming the features), as any word that
names no feature is: nothing outside this repository said it. The `without=` table in
docs/configuration.md also gains the `code` row it lacked.

### Fixed: a run started as the harness closes is cut off, not left RUNNING

A turn of the chat's own that tells it a background task's outcome is started in the run
store, then run here. When the harness closed while that start was under way, or before the
run's attempt began, nothing ended the run: it stayed `RUNNING` until its hold lapsed (a
minute later agent-runs ended it `holder_lost`). Seen in the scenario suite's BG-08, after a
Claude background sub-agent ran out of its budget. The close now waits for the starts under
way (10 seconds at most), gives no place to a new one, and ends such a run `ERROR`, cut off,
as it ends one at work. A run handed over to resume keeps its state.
### Fixed: a source gaining a tool no longer ends a Claude or Kimi chat's background work

A tool source an agent reaches (an MCP server, an OpenAPI document by URL, the gateway's MCP
listing) is listed again every 5 minutes, and a tool it gained is offered from the next run on
every adapter that is given the harness's tools at each run. A Claude Code or Kimi Code process
kept for a conversation lists the harness tools it was started with, so a turn whose tools
differ is served by a new process, resuming the session. That ended the old process with its
background work: a background sub-agent's run ended "the session was closed (this turn's
options are not the ones it was started with)". A listing that lost a tool, say a gateway that
leaves out a server it cannot reach, would do the same.

Now, while work goes on in its background (a sub-agent, a background shell, the agent's own
turn for a task that ended), a process whose harness tools alone differ serves the turn with
the tools it listed as it started, whatever made them differ: a source's change, or the turn's
own `without=`. The conversation's first turn after that work is done gets the new ones. A
call of a tool the turn does not have runs nothing and answers `no tool named ...`.

### Fixed: a Kimi background sub-agent's harness tool that asks a person runs once approved

A background sub-agent's call of a harness tool that a person must approve (an irreversible
refund) was answered at once, "Waiting for a person's approval", because Kimi gives an MCP call
a minute. On a real model the sub-agent took that for the call's failure and ended, so the
approval landed on a call that would never run again: the refund was approved and never made.
The call now waits for the answer, held, as Kimi's own permission requests do, and, approved,
runs once and gives the sub-agent its real result. The harness writes Kimi's `[mcp]
toolTimeoutMs` as long as Kimi allows where the team's `config.toml` says nothing of `[mcp]` (a
team's own timeout is kept, and bounds that wait); a run's own timeout bounds every call.

### Fixed: a Kimi sub-agent's child run has its task when the model streams the call

When a model streams a tool call's arguments, Kimi Code shows the call, then updates of the
text so far, and only then runs it with the arguments whole. The harness started a sub-agent's
child run (`Agent`, `AgentSwarm`) at the first of those updates, with half of its arguments or
none: the run had no task, Kimi's default type for its name, and a background sub-agent was
not marked as one. The free-conversation set finds each workflow's background run by its task,
so it could read such a turn as "ran in the foreground". The child run now starts once the
call's arguments are whole (Kimi's `rawInput`, as it runs the call).

### Fixed: a Kimi foreground sub-agent's own calls are recorded

A sub-agent Kimi Code ran in the foreground (`Agent` without `run_in_background`) had a child
run, but none of the calls it ran itself were recorded anywhere: ACP shows none of them, and
the ones it asked permission for were only decided. Kimi logs them in the sub-agent's own log,
as it does a background one's, and names the sub-agent at its spawn with the `Agent` call it is
of (`subagent.spawned`): each is now read from there and recorded in the turn's run, as the
work of that call's child run (its record in the memory service is the child run's), once —
not a harness tool's call, which the harness records as it makes it, and not one Kimi refused.

### Fixed: a Kimi background sub-agent's first spending is its run's, not the turn's

Kimi Code logs a background sub-agent's first model request's usage before its task's start,
the launch the turn takes from Kimi's log: the turn counted that usage as its own, and the
sub-agent's run never did (a quick sub-agent's whole spending went on the turn, outside its
run's budget). Kimi logs each sub-agent's spawn before its first request (`subagent.spawned`,
saying whether it runs in the background): from there a background sub-agent's usage is not
the turn's, and its run is charged all of it, once, when the turn takes its launch.

### Fixed: Claude: a background task that ends during a user's turn is told in the chat

A background subagent's end is told by a turn of the chat's own, from what Claude says in the
turn Claude Code runs for that end. When the task ended while a user's turn was being
answered (on a real model: the refund task, ending in the turn that took its approval), its run
ended with that user turn's result, before Claude Code's own turn for the task had run, so what
Claude said there reached nobody and the chat was never told. The run now ends with the result
of Claude Code's own turn for its end (waiting 30 s at most), and the chat is told.

### Added: `list_runs(schedule=)`, the runs one schedule fired

"Show the last 5 times my report ran" had no answer but memory's: `list_runs` said which
schedule fired a run but could not list a schedule's runs. `schedule` (a schedule's id from
`list_schedules`) lists only the runs it fired, newest started first, each with what it did,
read from the runs themselves (the schedule's chat, its firing's metadata): no history is
copied into the schedule. Another user's schedule is said not to be theirs.

### Changed: `list_schedules` says what the last run did, when each was made, newest first

A schedule's last run was described only while it waited or after it failed, so with memory
off "what did my sales summary find last time?" had no answer. Its `last_run_details` now say
what `list_runs` says of a run from the store (`own_runs.details`: the start of its answer, its
steps, spend and approvals). Each schedule says when it was `created` (to the second, in its
zone), and the chat agent's and its sub-agents' schedules are listed newest made first across
them all; they were listed agent by agent, so a schedule a sub-agent made last came after older
ones.

### Changed: `list_runs` says what each run did, from the run store alone

Memory is off in the deployment that asks this, so "did my refund go through, what did it say,
what did it cost, who approved it?" must be answered from the run store. `list_runs` gave a
run's facts only and kept what it said for memory. It now says, of each of the user's runs it
lists (`own_runs.details`): the start of an ended run's `answer` (its record's output, 400
characters at most); what it was `asked`, up to 500 characters; each approval of its calls a
person answered (`approvals`: tool, decision, by whom, when; every one the store keeps, not
only the last); and, where the store keeps runs' event logs (agent-runs), an ended run's
`steps_taken` in order with how each ended and what it `spent` (tokens and cost, from its
`RUN_FINISHED`). The log is read once per run, from its start, at most 500 events; a longer
log says what was not read instead of a guess. Nothing new is stored; an in-process store says
no steps or spend. A background task now says what it found, still not what it was asked.

### Fixed: `list_runs` and `list_schedules` say a time to the second

`list_runs` said when a run `started`, was `last_active` and `ended` to the minute, so on a
real model three workflows started in the same minute all read "22:17" and their order showed
only in the list's place. `list_schedules` said a schedule's `last_run` in a form of its own,
also to the minute ("Mon 2 Nov, 14:30 (Asia/Kolkata)"). The harness says a time one way
(`snapshots.said_at`), now to the second in the user's zone, as memory's own times are:
`list_runs` says `Sun 2026-11-01 22:17:05 Europe/London`, `list_schedules` its `last_run` the
same way in the schedule's zone, and a chat's earlier turns in the run's context are timed the
same way.

### Fixed: a background task's update tells the model who asked the question it hands an answer to

When a person answered a background task's question in the chat, the model was told, under
the update's own first line "This is not a message from the user", that "the user answered the
subagent's question". The model had never seen that question (the harness shows it to the
person directly), so on a real model it said it had asked nothing, took the approval for a
fake and cancelled the task, which had already finished. The update now says the harness asked
the user in this chat, that the model did not see the question, and that this is the user's
real answer, handed to the task.

### Fixed: a schedule a chat's sub-agent made for the user is listed and changed in the chat

A `ReAct` sub-agent's background task that called `schedule_task`, the person confirming it in
the chat, made the schedule, but the chat's `list_schedules` answered "You have no schedules",
so the chat told the user it was never made: the schedule tools listed and changed only the
schedules of the agent the run is, and the task runs as its sub-agent (a wrapped agent's own
id, or a Deep Agents sub-agent's, `<agent>.<name>`), as does a wrapped sub-agent called in the
foreground. Seen on a real model (ReAct on Deep Agents, a margin task's weekly check). Now a
schedule a chat's sub-agent made for the user, in the background or the foreground, is theirs
in that chat: `list_schedules` lists it, and `update_schedule` and `cancel_schedule` change it,
as the chat agent's own (and it counts toward the user's schedules there). It stays the
sub-agent's: its fires still run the sub-agent, and how a schedule is stored or fired is
unchanged. The agents are the chat agent and those its sub-agents run as
(`Agent.background_agents`), each listed once; another user's schedules, and another agent's,
are still not listed.

### Fixed: a Kimi background sub-agent's own calls are in its run's record

A sub-agent Kimi Code ran in the background had a child run of its own, but its record held
none of the calls the sub-agent ran: ACP shows nothing of its work, and the calls it asked
permission for were only decided there. The free-conversation set's Kimi task rows failed
"refund-run not loaded" though each sub-agent had loaded its skill (Kimi's `Skill`, a read it
asks nothing about). Kimi's own log of each sub-agent (`agents/<id>/wire.jsonl`) has every
call it runs and its result: they are now read from there and recorded as its run's, as the
calls of a run ACP shows are (on its stream, in its tools used, in the memory service's
record), once each — a call decided on its permission request once, a harness tool's call
only as the harness made it, and not one Kimi did not run, its approval refused — those Kimi
logged before the turn took the sub-agent's launch too (a quick one ends before).

### Fixed: cancelling a background task that had already ended says how it ended, not "Cancelled"

`cancel_async_task` on a `ReAct` sub-agent's background task whose run had ended before the
cancel reached it (the task finished while the model decided) answered "Cancelled async
subagent task" and recorded the task as cancelled: the cancel the run store refused (the run
had ended) was taken as done. The model believed it, and no later read told the task's outcome
again, so the chat said the task never finished. Seen on a real model: a refund task that had
closed its case with a result code was told cancelled, and the next question about which tasks
finished got "not finished, no code". Nothing is stopped now, and the cancel answers that the
task had ended, with what `check_async_task` says of it (its status and its result, its error,
or the questions a person answered); the task's record is as its run ended.

### Fixed: a Claude or Kimi background subagent's end reaches the person while the chat is idle

A subagent Claude Code or Kimi Code ran in the background that ended while nobody was asking
was told to the agent's own session — each CLI runs a turn of its own for a task's end — but
what the agent said there reached nobody until the user's next turn (the free-conversation
set's "its outcome never reached the person", on both). Now, once the subagent's run ends, a
turn of the chat's own tells it, as a ReAct task's outcome comes: a run of the chat no user
message started, delivered by the chat's thread stream, whose answer is what the agent said
in its own turn. Nothing more is asked of its model, whose turn was its own (on Claude,
charged to the subagent's run as before). Kimi's own turn, which ACP does not show, is read
from Kimi's log, and a Kimi subagent's run now ends once that turn did (30 seconds at most); a
notification Kimi steered into the user's turn still answers that turn, and is not repeated.
Such a turn goes on in no session of the agent's own: the conversation's next turn, on any
worker, continues the session it would have continued without it.

### Fixed: a Kimi background sub-agent's harness tool that asks a person pauses its run

A sub-agent Kimi Code runs in the background that called a harness tool needing a person's
approval (an irreversible one, a catalog rule's) read "Waiting for a person's approval." while
its run stayed at work with the question nobody asked: its next request waited for an attempt
that never came, and the run ended TIMEOUT at its time limit (the free-conversation set's
refund workflow on Kimi). Such a call now ends the run's attempt paused, as a Claude
subagent's does: the question is asked in the conversation's next turn, and once approved the
call the sub-agent makes again runs once. The call is still answered at once, since Kimi gives
an MCP call a minute by default.

### Fixed: an OpenAI Agents chat's later turn resumed after an approval no longer ends ERROR on a Chat Completions route

A chat's turn on OpenAI Agents whose earlier turns are replayed as its input (memory off), on a
Chat Completions model (a gateway, any OpenAI-compatible endpoint), that paused at the SDK's
own approval gate ended ERROR when the person approved or rejected it: "Unhandled item type or
structure". openai-agents saves a run's input in its run state with each assistant message in
the Responses shape (`output_text` parts and a `status`, no `type`), which its own Chat
Completions conversion refuses. The harness gives the saved state back its earlier answers as
it wrote them (their role and text) before it continues the run; the SDK's own output messages
are left as they are.

### Fixed: an OpenAI Agents session of your own holds only the conversation, and its compaction runs

With an OpenAI Agents session of the developer's own (`framework_options={"session": ...}`),
the turn's context (memory's, and the harness's notes: "This is the first message of this
conversation...") was part of the input the SDK keeps in that session as the turn. Every later
turn replayed each earlier turn's context, and an `OpenAIResponsesCompactionSession` never
compacted: what it held of the turn did not match what the model was sent (the context folded
into the question), so it left its history as it was. The context is now said after the
agent's instructions on each model call (the SDK's own per-call instructions) and never written
into that session, which holds what the SDK alone keeps in it, and compacts as it does without
the harness. A run whose session is memory's thread (no session of yours) is unchanged: the
context is sent with the question.

### Fixed: a large result a chat's turn kept is read by its next turn after a restart

A large tool result a turn keeps (the model reads a preview naming its path) was kept for the
chat's later turns only in the process that ran the turn: after a restart, or on another
server, `query_result` and `read_file` on its path answered that it was not kept (on OpenAI
Agents neither tool was even offered). As a chat's turn ends it now stores each result it kept
as an artifact of its run, where a pause's large payload is stored (the run store's blob store,
on GCS or disk), and keeps past its end a checkpoint that holds only the references, with the
ones it was handed. The next turn reads the newest such list as it starts, and a result's text
only when a reader reads it, from a run of the same tenant, user and chat only. A result lasts
as long as the run store keeps its run's artifacts (`LocalRuns`: its kept finished runs;
agent-runs: a run's artifacts for their retention), the newest of them as far as one query
loads.

### Fixed: an AG-UI thread stream replays the user's turns behind other users' turns of a thread named the same

A thread stream replays the thread's latest runs of the user on connect: it listed one page of
every user's runs of the thread's name, so a page of another user's newer turns left the user's
stream empty. It lists the user's runs alone now (`user=`).

### Fixed: a Claude chat's session is found behind other users' turns of a chat named the same

A Claude chat's turn on a server that kept no session of it resumes the session its last turn
ended in, and a server whose kept session another server's turn went past leaves it. Both
looked at one page of every user's runs of the chat's name: a page of other users' newer turns
hid the user's last turn (a new session, though the store kept the old one), or the user's own
turn served elsewhere (the stale session answered). Both list the user's runs alone now
(`user=`).

### Fixed: other users' chats of the same name no longer hide a user's earlier turns or waiting question

A chat's name is its user's own, but the conversation's earlier turns, what waits on a person
in it, and what a person allowed for it were looked up in every user's runs of that name, read
one by one and kept only if the user's. Where many users share a name ("default"), a thousand
newer turns of others filled the replay's listing and the user's own earlier turn was not
replayed; a page of other users' waiting turns hid the user's waiting question; and every
other user's run of the name was read each time a call asked about an approval. Each now asks
the run store for the user's runs alone (`RunStore.iterate(user=)`), each record still checked
to be theirs.

### Fixed: `list_runs` says what a run's sub-agent is doing, and what a run at work warned of

A run at work whose sub-agent did the work said only its own steps: one call to the sub-agent
while the sub-agent made a dozen, stalled or reached its step limit, and none of it was said.
A background task at work in this process said no steps at all (its attempt is its
sub-agent's, and only the asking agent's attempts were looked at). A run at work here now
says, beside its `steps` and `last_step`, what its attempt warned of so far (`warnings`: the
latest message of each kind, kept by the attempt's event emitter whether or not anyone
listens: `RunEvents.warned`), and the sub-agents' runs at work inside its calls
(`sub_agents`), each by its `agent` with its own steps, last step, warnings and sub-agents;
a background task's steps are found too. Never what any of them was asked or found, and no
store read more: all of it is this process's. A sub-agent that has ended is said as before,
as the run's call of it.

### Fixed: OpenAI Agents asks nobody about a call that will be refused

A call OpenAI Agents holds at its own approval gate (a write, a tool that has not said what it
does) was put to a person before the checks that refuse it whatever is decided: arguments that
do not fit the tool's schema, the run's budget spent. The person approved, and the call was
then refused, the model told to fix its arguments or the run ended at its budget. The gate
now leaves such a call to be made and refused, as every other adapter does
(`bridge.asks_first`): nobody is asked.

### Fixed: a framework's own tool used before a crash or a pause is one the run used after it

The tools a run used (`Runtime.used`: they stay offered when the hints narrow the run's tools,
and a hook reads them) are kept across its attempts in its journal, but only the harness's
were: a framework's own tool its framework ran (Claude Code's `Read` or `Skill`, an OpenAI
agent's hosted search) was journaled without its name, so the attempt after a crash or a
pause started without it, though the session it resumed holds the call. It is now kept with
its name, as a harness tool is.

### Fixed: a Claude or Kimi background task's follow-up on another server goes on in the task's session

A `ReAct` chat whose background task's sub-agent is Claude Code sent the task new instructions
(`update_async_task`) from a turn on another server than the one that ran the task's turn: the
follow-up did not resume the task's session (the run store keeps it past the turn's end) and
started a new one. And a follow-up back on the first server, after one on the other, was
answered by the session the first server kept, which never saw the other follow-up — on Kimi
Code too. Both session lookups (`pipeline._last_turns_session`, `pipeline._served_elsewhere`)
left out every child run, and every run of a task is a child run of a chat turn. They now take
a conversation's turns by the one rule the earlier turns' replay takes
(`conversation.a_turn`): a run of no parent, or a background task's. A Claude task's follow-up
on any server resumes the session the task's last turn ended in; a server whose kept session
another server's follow-up went past leaves it, and resumes the session as the run store keeps
it (Claude) or starts a new one, given the task's turns (Kimi, whose sessions stay on their own
machine).

### Fixed: on ReAct with a backend, a turn's results are cleared only past half of what the model is sent

On `ReAct(..., backend=...)` with a known window (Deep Agents' summarization on), every turn
after the first summary had its older tool results cleared (all but the last 3, until a tenth
of the window was freed), however small the request: `ThisTurnsResults`, LangChain's
`ContextEditingMiddleware`'s edit in `ReAct`, clears past half the window, and it counted the
graph's state, the turns Deep Agents summarized too (it keeps them there and sends its summary
in their place; it summarizes at 85% of the window, keeping a tenth). The clearing now
counts and edits what the model is sent, the summary in the place of the messages it
summarized (`middleware._summarized`, as `FitWindow` counts it), every message then put back
where it was (`middleware.SentEditing`, LangChain's middleware with that one change, still
named `ContextEditingMiddleware`). Plain `ReAct` and a graph of your own with `middleware()`
(its summarization runs before the clearing) are unchanged.

### Fixed: on ReAct with a backend, a todo list whose call was summarized is said again

On `ReAct(..., backend=...)` (Deep Agents' summarization on), once the turn that wrote the todo
list (`write_todos`) was summarized, the model was sent neither the call nor the list. When no
`write_todos` call is in a request, `FitWindow` says the list the graph's state keeps at the
start of the latest question (`middleware.todos_shown`), but it looked for the call in the
state's messages, and Deep Agents keeps the turns it summarized there and sends its summary in
their place. It now looks in what the model is sent, as `FitWindow` counts it (the summary in
the place of the messages it summarized: `middleware._summarized`, the entry "a long chat on
ReAct with a backend keeps its tools' descriptions whole" below), and says the list there;
every message stays where it was, for the summarization to cut at its index. Plain `ReAct` and
a graph of your own with `middleware()` (its summarization runs before `FitWindow`) are
unchanged.

### Changed: `list_runs` asks the run store for the user's own runs, and lists their background tasks

`list_runs` listed every run of the agent and read each to keep the user's, at most 200 a call,
so where many users share one agent a user's run older than the agent's 200 newest was never
found, and every call spent its reads on other users' runs. It now asks the run store for the
user's runs only (`RunStore.iterate(user=, top_level=)`, the filters agent-runs' SDK takes,
`GET /v1/runs?user=`; the in-process store filters alike), so another user's runs are never
listed or read. Each run read is still checked to be the user's and their tenant's: a store
that ignored the filter would not show another user's run. The background tasks the agent
started in any of the user's chats are listed too, one listing per sub-agent it starts in the
background (none for an agent without one): said as any run is, with the task's name and the
chat it was started in, and never what it was asked or found. A sub-agent's calls in the
foreground are listed beside its tasks and never read: they run on their caller's thread, a
task on its own (`conversation.TASK_THREAD`), so however many a user made, the reads go to the
tasks. A run of the chat `list_runs` is asked in says `this_chat`: a model cannot place a
thread's id, and took this chat's own earlier turn for "my previous workflow". The bound note
now reads "Only your 200 newest runs were looked at". `identity.run_user` is the one rule of whom a run acts for (its `user_id`, else whom a
schedule's run acts for), used by the store's filter, this check and a run's identity. A run
store of your own (`Harness(runs=...)`) takes the two new `iterate` filters, `user` and
`top_level`, as agent-runs' client and the in-process store do (`RunStore`).

### Fixed: a Claude chat turn the API refused says why, not "success"

A chat's turn on Claude whose model call the API refused (a model the key is not served, a bad
key) ended ERROR with the error "success". The CLI says such a refusal in its error result's
text, with its `subtype` "success" and no `errors`, and the chat's live session read only those
two. The run's error is now the CLI's reason, as a run in a process of its own already said it.

### Fixed: a background task's outcome waits while an earlier turn of its chat waits for a person

A chat where a turn waited for a person (an approval, an answer) and five or more later turns
had started since was taken as idle when a background task of it ended: its outcome started a
turn of the chat's own beside the turn still waiting. `background.idle` read the chat's five
newest started runs, ended ones too, so a turn that waited or worked behind them was not seen.
It now lists only the chat's open runs (`own_runs.OPEN`: queued, running, paused), however
many ended turns came after them; the outcome is given at the conversation's next turn. And a
task's question asked in a chat whose five or more later turns each waited for a person was
asked again (`background.asked_elsewhere` read the five newest paused runs): every paused run
of the chat is now listed. Both list only the user's own runs of the chat (`user=`): a
thread's name is its user's own, so other users' chats of the same name, however many of their
turns wait, neither hide this user's waiting turn nor are listed; and a turn a schedule of the
chat fired counts as the user's (`identity.run_user`).

### Fixed: the overhead benchmark measures in seven processes, so one that timed its machine off does not fail it

With the rounds of the entry below, `make bench` still failed about one time in ten with
nothing changed: 2 of 20 processes measured on 30 November timed the reference workload a
fifth faster (0.164 and 0.168 ms against about 0.21) while the harness's calls ran up to half
slower, and scaled by that reference a case reached 1.92 times the baseline. A process's code
and data land at addresses of its own, so this lasts the whole process and no rounds inside it
even it out. The gate now measures in seven processes, one after another (pytest running
`test_harness_overhead`, each told by `TRELLIS_OVERHEAD_PROCESS` to measure once), scales
each process's figures by its own reference and fails on the median of the seven: up to three
processes off are left out, and the harness doing twice its work in the others still fails
(asserted). Resampled from those 20 processes, a gate failed with nothing changed 9.8% of the
time on one process, 0.24% on five and 0.03% on seven. `build/benchmark-results.json` holds
each process's measure and their medians, in the baseline's shape; `make bench` takes about
80 s, not 12, beside the test jobs' minutes.

### Fixed: the overhead benchmark no longer fails on a moment of a shared runner slowed

`make bench` failed main's CI twice on 30 November with nothing changed (runs 999 and 1008):
a p95 of 0.62 ms scaled to 0.996 against 0.568, and a run measured again at 1.002 against
0.571. Each case was timed in one stretch of 500 calls, so a job beside it slowing the CPU for
a moment (more than 25 of the calls) made that case's p95; the reference workload, timed
before and after the cases, did not see the same moments. `measure` now times the cases and
the reference in five rounds, taking turns within each, and each percentile is the median of
its rounds: a slowed stretch lands in one round and is left out, while a case slowed every
time still fails. Each case is timed 1,000 times, not 500 (`make bench` takes about 12 s, not
6). The new test slows 8% of a call's calls in a row to 4.0 ms: not a regression in rounds,
one when the same calls are timed in one stretch (asserted in the test), and the test fails
for a one-stretch, a pooled and a mean-of-rounds `measure`; a call slowed every time is one.

The check that a run doing twice its work is caught asserted that the p50 was the first
percentile past the bound. Two runs back to back cost about 1.9 times one (the second runs
warm), near the 1.75 bound, and the check failed with the p95 past it and the doubling caught:
on main's measure the doubled p50 stayed under the bound in 2 of 15 runs on a quiet machine.
It now asserts what the gate asserts, a percentile past the bound. The whole file passed 30 of
30 runs (15 quiet, 15 with four noisy processes beside it on a 4-core machine); main's
benchmark failed 8 of 32 such noisy runs. The baseline, the 1.75 bound and the 0.5 ms floor
are unchanged.

### Fixed: a long chat on ReAct with a backend keeps its tools' descriptions whole

On `ReAct(..., backend=...)` (Deep Agents' summarization on), a long chat on one graph thread
had its tools' descriptions cut to their first sentence (Deep Agents' `grep`, `edit_file`,
`write_todos` among them) in requests a third of the window, from the first turns after the
conversation the graph keeps passed the window. Deep Agents' summarization keeps the turns it
summarized in the graph's state and sends the model its summary in their place, and
`FitWindow`, which stands before it, counted the state's messages, the summarized ones too.
`FitWindow` now counts what the model is sent: with a Deep Agents summarization after it, that
summary in the place of the messages it summarized, as Deep Agents applies it
(`middleware._summarized`). A request it does fit keeps every message where it was, for the
summarization to cut at its index. Plain `ReAct`, a smaller window (`FitWindow` owns the turns
there) and a graph of your own with `middleware()` (its summarization runs before `FitWindow`)
are unchanged.

### Fixed: "how many files do I have" is answered with the true number, the newest listed

A run of a chat with 250 kept files was told "- and 80 more", not 230, and `read_file("/files")`
of a user with more than 100 files listed 100 lines and said nothing of the rest, so a model
asked how many files there are answered 100. And the 100 were not the newest: the listing was
cut in the store's path order (`tools/stored.py` `kept`: `sorted(...)[-LISTED:]`), a chat's
key and a run's id (random) first, so a chat whose key sorted last, or a run's oldest file,
was listed in place of the newest. The store's one listing is now newest first, by when the
store says each file was written (`FileStore.files`), the count is taken from it, and the
records of the files shown alone are read: the note names the 20 newest, then how many more
and how many the chat keeps (`- and 8 more (in this chat: 25 kept, 3 deleted)`); the listing,
the 100 newest and, when there are more, how many are kept and deleted (`25 kept, 3 deleted;
the newest 100 listed.`). A deleted file whose record is left is still listed, as gone, but is
not counted as kept. A run that starts in a chat of 5,000 files reads 20 records, not 100.

### Fixed: new instructions to a background task see what the task did so far

- **A follow-up is a turn of the task's conversation** (A4). With memory off, a `ReAct` whose
  model sent a background task new instructions (`update_async_task`) started a run of the
  task's sub-agent that was told "this is the first message of this conversation": it redid or
  contradicted the task's work, though the docs said a follow-up sees what the task did. Every
  run of a task is a child run of the chat turn that started it or sent it instructions, and
  the conversation's earlier turns left out every child run (`conversation._asked`), a rule
  meant for a sub-agent called as a tool. A run is now a turn of its conversation when it has
  no parent or is a background task's (`conversation.a_turn`): a follow-up is given the task's
  earlier turns — never the chat's — by the replay every chat turn gets (the same budget;
  messages, or the context's text; a failed or cancelled turn said with how it ended). A
  sub-agent called as a tool still sees its message only. The tool's description, which told
  the model the follow-up sees its message alone, now says it sees what the task did so far.

### Fixed: a long plain ReAct chat keeps the newest older turns that fit

A plain `ReAct` (no backend: `FitWindow` leaves the older turns out) in a long chat on one
graph thread was sent its current turn alone once the older turns' questions and answers
together were over the window: on a 32,000-token window, from about turn 246 on, every request
held one turn of a few hundred tokens, and a value said a few turns earlier was gone. With
their tool calls and results left out and still not fitting, the older turns were all left out
at once and stayed out (`FitWindow._turns`). They are still left out while the tools are
fitted beside the latest turn, as before, and then the newest of them that fit the room left
come back whole (`_newest_back`): the oldest are the ones left out.

### Fixed: "tell me when it is done" is checked again soon, not an hour later

- **A one-time check that does not hold yet waits as long again as it has waited** (F-59).
  Each check again waited the least time between runs (`MIN_INTERVAL`, an hour by default),
  so a job that ended three minutes after its first check was told up to an hour later. Now
  the next check waits as long as the check had waited, at its tick, since the user set or
  last changed it (`TOUCHED`; a change starts it over), never under a minute nor over that
  least time: set at 0 and first checked at +2 min, it is checked at +4, +8, +16, +32, +64,
  then every hour (`schedules._wait`, the one rule its next check and its last check read;
  without a recorded touch, the least time, as before). `schedule_task` says so ("If it does
  not hold then, it is checked again, soon at first and then every 1 hour, until it holds
  ..."). A repeating schedule's own times and the shortest repeat it may ask are unchanged.

### Fixed: closing the harness while memory writes wait no longer raises `KeyError`

- **A write worker told to stop takes no other write** (F-32). With the memory service
  loaded, `harness.aclose()` raised `KeyError` from `writes._left_behind` after the work was
  done (the process exited 1): a worker's cancellation reached a write's call, which ended
  with its own read timeout instead, so the write was tried again, as a timeout is, and the
  worker went on as if never cancelled — it took a waiting write that never ended, or waited
  on the empty queue with nothing in hand, and the close found a worker left behind holding
  nothing. The workers after it were neither given up nor stopped: a waiting write they held
  was neither written nor kept nor said. A worker now stops once the write in its hand ends,
  as a cancelled one does (`Writes._work`), and stops attempting once its bound or the close's
  is spent (`Writes._finish`): the writes in hand land once each, the waiting ones are given
  up as ever — kept in the spool for the next start when there is one, else counted lost and
  said — and every worker ends.

### Fixed: a quantity a tool returned between 1900 and 2099 backs the answer that restates it

A stock lookup whose tool returned `{"on_hand": 1985}` and whose answer said "1,985 units" was
sent back as stating a figure nothing backs, on ReAct, ReAct on Deep Agents and Deep Agents (6
of 6 cells): the model ran a shell command to "compute" 1,985 and answered again, two model
calls more and an answer that apologised for the first. The figure check
(`trellis.harness.figures`) skipped a year in what the model was given as it does in the
answer, so the tool's bare 1985 was read as a year and dropped, while the answer's "1,985" is
no year and was checked. A year is now skipped in the answer only: a number the model was given
is held whatever it looks like, as "1,985", "1985", "1.99 thousand" or "£2,024.50" from
`2024.5`. An answer's year ("in 2024") is still no figure, and a year-like figure nothing given
states is still named. A date's, a clock time's, an id's and a version's digits back no figure
of the answer, as before.

### Fixed: an OpenAI Agents quick follow-up is sent the turn before it

- **The SDK's session reads the turns still on their way to memory** (F-31). With memory on,
  an OpenAI Agents run reads the conversation's earlier turns from memory's thread
  (`bridges.session.MemorySession`); a turn whose write was still queued when the next turn
  started (a person's quick follow-up) was in neither, so the model was sent the new question
  without the previous answer — seen on a real model: `system, user(first question),
  user(second question)`, and the first request's whole workflow done again, up to a second
  approval. The thread's read (`bridges.session.thread`) now adds the turns this process
  keeps until memory has them, from the one place that keeps them (`Agent.still_unwritten`,
  which a rendered window's `unwritten_said` reads too), taken before memory is asked: each
  message is said once, by its harness id, whichever of the two holds it when the write lands
  between them. A turn queued on another worker is not among them (as for a rendered window).

### Fixed: Claude is no longer told a call beside a paused one waits for a person

Claude sent three tool calls in one reply; the first needed a person's approval and paused
the run, correctly answered "Waiting for a person's approval.". The two other calls of that
reply were refused by the harness's `PreToolUse` hook with the same words, though nobody was
asked about them and they needed no approval; the resumed session makes only the paused call
again, so the model, still believing they waited for an approval, never made them and told
the user to approve a step nobody was asked about. A call refused because the run is paused on
another call — a sibling in the same reply, or one Claude makes answering the pause before the
CLI ends its turn — is now told truthfully that it was not run because the run paused on
another call, and to make it again when the run goes on
(`tools.convert.NOT_RUN`, one wording beside `WAITING`). The turn still stops there, the
call still takes no step of the run and its cost is charged as before; a call that really
waits on a person still reads "Waiting for a person's approval.". Kimi (ACP): next entry.

### Fixed: on Kimi, a call beside a paused one no longer runs during the pause

Kimi makes a message's harness calls one after the other. When the turn's cancel reached Kimi
late (a loaded machine), a call made after another call of the message paused the run reached
the harness's MCP server during the pause, and ran: a read ran as a step of the paused run
(shown with Kimi Code itself and a planned model), and a call that needed an approval of its
own read "Waiting for a person's approval." though nobody was asked about it. It is now not run,
asks nobody and takes no step of the run, and Kimi reads the words Claude reads for such a
call (`tools.convert.NOT_RUN`, now shared by both servers): it did not run because the run
paused on another call, and to make it again when the run goes on. Made again after the
resume, it runs once.

### Fixed: a server that has read none of a chat's earlier turns reads them together

With memory off, a turn replays its chat's earlier turns from the run store: it lists them and
reads each run once in the process (`Agent.earlier_turns`). A server that had read none of
them — after a restart, or another replica — read them one after another, so the turn's start
waited for one run read per earlier turn that fits the replay (100 in sequence at a chat's
100th turn of short turns). The runs of a listing are now read a batch at a time, each batch's
together (`conversation._batches`): one run, then twice as many each time, a batch ending
where a listing page does. The same turns are replayed, each read once; the reads past the
replay's budget are at most about as many as those within it, and no listing page is read
that the turns before it would not have listed.

### Fixed: the warning for a graph wrapped without the middleware says it stops at its budget

A `create_agent` or Deep Agents graph wrapped without `trellis.middleware()` was said to have
no "budget stop". It has one: its model calls are accounted and, at the budget, its tool calls
are refused and the run ends `PARTIAL`. What it lacks is the answer a `ReAct` asks its model
for once the budget is spent, and the warning now says so. `h.wrap`'s docstring no longer says
every run has the gateway's MCP tools and the memory tools: a graph that binds its tools as it
is built has only those it binds (`h.harness_tools()` hands them out).

### Fixed: a read of a kept result is a step of the run; a graph built by hand gets the readers

- **`read_file` and `query_result` calls are recorded** as the run's tool calls on every
  adapter (`tools.results.recorded`, the one place): on its stream (`TOOL_CALL_*`), on its
  trajectory (the steps a later turn is told) and in memory's record of its calls. Before, an
  answer computed with `query_result` showed no such step to a UI, an audit or "what steps
  did you follow?". Each call is on the stream once, under the model's id of the call (its
  result's id the one it has in the transcript, as any tool's), and counted; a reader's
  `Error` is a failed call there, on the trajectory and in memory (`results.failed`, the one
  place that judges it), so the run record's evidence no longer guesses it from the text. A
  read: nothing asks first, and nothing is journaled for a resume.
- **`h.harness_tools()` gives the readers** too; a hand-built graph that binds them has its
  large results kept for them, as the middleware keeps them. Before, it got a result it could
  not read. A hand-built graph that binds none of a part of what this harness hands out (its
  gateway's MCP tools, its memory tools, the schedule tools) is told so once at its first
  run, naming only what it lacks and the fix; nothing is bound for the developer.
- **One "now" reaches a request:** the files note says the run's start, as the day line does
  (it said the minute it was built).
- **A framework's own state tool calls are recorded** (Deep Agents' files on the graph's state
  and `write_todos`, in `ReAct`, `create_agent` and Deep Agents): each once, as the run's call
  — on its stream, a step, in memory's record — with its real status, never governed or
  journaled; a resumed run records each once. Before, they left no record, and a read of a
  file the graph holds had no status in memory's run record. Four tests that stated the old
  rule (a state call is no call of the run) now state the new one.
- **A turn says at most 12 of its steps** in "This conversation" (`chats.MAX_STEPS`, about 600
  tokens a turn), then how many more ("and 18 more").

### Fixed: an OpenAI agent with tool hooks continues its run where an approval paused it

- **A run with tool hooks (`h.wrap(hooks=[...])`) is held at the SDK's own gate too**
  (`adapters.openai_agents._gated`): a call governance asks about pauses with the SDK's
  `RunState`, and the approval continues that state. Before, any tool hook — even one that
  only watches — turned every such pause into a harness pause: the resume ran the agent again
  from its input, so the model was asked again for every step before the pause (a 24-step
  workflow with one approval at the 15th call made 41 model calls where 26 do the work; 17
  approvals in one run, 256). The hooks still decide first, at the gate
  (`bridge.asks_first`), their decision journaled and read when the call runs
  (`Replay.read_again`): a hook that denies the call refuses it with nobody asked, and one
  that rewrites it or asks about it pauses as a harness pause, as before. The run state is in
  the run's checkpoint, so an approval answered after the worker that paused the run is gone
  continues it on another, no tool run twice. A `SandboxAgent`'s capability tools
  (`_governing`) follow the same rule: before, a hook made the resume start again in a new
  sandbox, without the files the first commands wrote.
- **An edit of a call held at that gate runs the edited call, once, where the run paused**
  (`OpenAIAgentsAdapter.resume_input`): the SDK's state approves the call, and the bridge runs
  it with the person's arguments, read from the journal as for every harness pause — the one
  place an edit of governance's question is applied. Before, the edit was a rejection telling
  the model to make the call again, and a model that did not left it undone. (The SDK's own
  `needs_approval` gates keep that rejection: the harness does not run those calls.)
- **A rejection is the call's it answered:** the same call made again later in the run, held
  at the gate, asks the person again (`bridge.asks_first` asks under the call's id). Before,
  the earlier rejection refused it with nobody asked.
- Known gap, a strict `xfail` (`test_a_held_call_the_bridge_refuses_asks_nobody`): the gate
  asks a person before the bridge's own refusals (arguments that do not fit, the budget, a
  feature the run is without), so such a call is asked about and then refused.

### Fixed: a later turn's steps say what each call returned

With memory off, a later turn is told the chat's earlier turns under `## This conversation`,
each step as `tool(arg="value") ok` and no result. A real model on OpenAI Agents read
`close_count`'s argument as what the step returned and took back its right answer (result code
RC-7048); told that the results were not repeated, it still disowned right details of its own
earlier answers, three times in a 32-turn chat ("I gave the freight quote time as 00:16:40
UTC, but the tool didn't return a time": it had), as nothing it was sent showed the results.
Each step now says the start of what the call returned, as the run's record holds it (its
journal where it ran in this process, else its event log's `TOOL_CALL_RESULT` output):
`freight_quote(lane="LN-1") ok, returned {"price": 331.45, "quoted_at": "2026-11-30T00:16:40Z",
"valid_s": 30}`. A result is its JSON up to `chats.RESULT_CHARS` (160 characters), a longer
one cut there and ending `… (cut short)`; a failed, rejected or stopped call says how it ended
and no result. The list's first line (`chats.TURNS`) says so: "...each a call with the
arguments you gave it, how it ended and the start of what it returned; a result cut short says
so." The list keeps its budget and its fitting by size: measured, a 24-step turn takes about
160 tokens without results and 1,260 with long ones cut at the cap; a 32-turn chat of one
quote a turn, 800 and 1,440, every turn said whole within the 4,000. Where the later turn holds
the results already, they are not sent twice: every turn where the framework keeps the
conversation itself (the Claude Agent SDK's continued session, a checkpointer), and a turn
whose replay holds its tool results (`ReAct` with a known window in the process that ran it)
say their steps as before. Shown with scripted models, memory off: the later request holds the
quote's time once, in the list, on OpenAI Agents, Deep Agents and `ReAct` with no window known
or on another process sharing the run store (`test_conversation_steps.py`,
`test_claude_background_session.py`).

A live tool's result said in the list comes with the freshness note, as a replayed one does:
"The values freight_quote returned in earlier turns were current when fetched and may have
changed since: for a current value, call the tool again." The note had two owners, the
context's (skipped on an adapter whose requests the middleware marks) and the middleware's
(only for earlier results it finds in a request), and a Deep Agents or `create_agent` graph
without a checkpointer, `ReAct` with no window known and `ReAct` on another process were shown
the values in the list with no note. It now has one: `Agent.freshness_noted` says it when an
earlier live result past its age reaches the model from any source — marked in the replay, in
the framework's own replay (OpenAI Agents), or in the list (when the result was fetched: its
journal, its event log, else the turn's time) — once a request, each tool named once; a tool
whose values do not age (`static`: the harness's readers, `load_skill`, `ask_user`) is named
by none. A thread its framework keeps is told by the middleware as before; its list is bare.

### Added: the free-conversation set

`python -m benchmark.cost.freeconv` asks, on six adapters (ReAct, ReAct on the Deep Agents
backend, Deep Agents, OpenAI Agents, the Claude Agent SDK, Kimi over ACP) with memory on and
off, and on OpenAI Agents with the SDK's own session as a further cell (memory off), a
seeded English chat of every need (a tool's figure, this chat, another chat, a correction,
joined facts, a cause, a schedule, steps, source, the previous question, the skill used, a stale
quote, when, a second open chat), three workflows with an approval, a schedule and a long job,
and a platform conversation (an MCP server of the agent's own, a credential, a question, a
rejected write, a large result, a document, a sub-agent, a cancel), scored by rule from the
run's record and exact seeded values, with what memory attached and how much of it was useful
([docs/evaluation.md](docs/evaluation.md#free-conversation-set),
[the plan](docs/eval/free-conversation.md)); `--scripted` proves every cell at zero cost.

### Added: every run is told where its message stands among the user's chats

"What was my previous question?" as a new conversation's first message, "what was my
previous question in this thread?" as one's first, "when did I ask that?" and "what steps
did you follow?" are answered from facts the run is told under `## This conversation`, on
every adapter, memory on or off (`trellis.harness.chats`):

- **A conversation's first message** is told it is the first, and the last message the user
  said in their previous conversation, with its day and minute in the user's zone, from
  memory's messages by time - read while memory builds the context, not after it, and without
  a second read of the message where the search gives its time (`said_at`). Only the asking user's own conversations, in their tenant. With
  memory off each conversation sees only itself: the run is told the user's other
  conversations cannot be read, so it says so rather than make one up.
- **A function target's tool calls** (`agent.tools`) are written with its turn, as any
  framework's reported calls are: memory's steps list of the turn names them.
- **A later message with memory off** is told each earlier turn's question, when it was
  asked, and its tool calls with how each ended - from the run's journal where it ran in this
  process, else from its event log in agent-runs (another worker, a restart). Before, a turn
  answered in another process came back as its question and answer only, and no turn had a
  time. With memory on, memory's context carries the conversation and its run record, as
  before.

### Fixed: with memory off, a long chat keeps every turn its window holds, not the last 10

- **The run store's earlier turns are bounded by size, never by a count.** With memory off, a
  chat on `ReAct`, on `ReAct` with a Deep Agents capability and on an OpenAI agent without a
  `session` forgot its own turns after 10 (`conversation.EARLIER_RUNS`, removed): 14 to 20
  turns after a freight quote the model said it had sent none, on a 6,600-token request. Now
  the replay is as many turns as the conversation's budget holds (`Agent.conversation_budget`;
  `conversation.EARLIER_TOKENS`, 16,000 tokens, where the window is not known): the newest
  always, no gap, the oldest off first ([ADR 0005](docs/adr/0005-conversations-across-runs.md#amendment-2026-11-29-the-replay-is-bounded-by-size-not-turns)).
- **The run store is listed past its first page:** 50 runs at a time per ending, until the
  budget is spent or the conversation's start (at most 20 pages, `EARLIER_PAGES`); each run is
  read once per agent. A turn of a 100-turn chat lists 4 pages and reads 1 run (the previous
  turn's); in a new process, 5 pages and the chat's 100 runs once.
- **A graph that summarizes its own turns is not set off by the replay:** `ReAct` with a Deep
  Agents capability, and a Deep Agents graph of your own, summarize from 85% of the window.
  The budget now counts a graph's own tools wherever the harness holds none of them back (a
  graph without its middleware, or `ReAct` that summarizes: Deep Agents' file, planning and
  helper tools, in no toolbox of the run) and, with memory off, keeps out the whole pushed
  context's budget, in whose memory part `## This conversation` says the newest earlier turns
  that fit (`chats.facts_budget`); what the front end's context and the facts leave of it
  unused goes to the newest turns whole (`Agent.unused_context`). Left uncounted, either made
  a long chat spend a summary call on every turn (scripted, 32,000-token window: from the
  68th turn of 250-token turns on `ReAct`, the 79th on a graph of your own, from the 110th of
  100-token turns); now one model call a turn, on plain `ReAct` and the OpenAI Agents adapter
  too. `held` and `## This conversation` read the turns the replay holds
  (`conversation.ended`). Three tests that stated the old rule now state the new one: a
  burst's turns see the newest 10 (here and live), and a long chat's facts list 10.

### Added: `trellis doctor` says when the memory service is recall-only

With no model the memory service keeps each message as said and reads nothing from it (no
rule, preference or profile of the person; its ADR 0056), and says so in `/version`. The
`memory version` check now repeats that line, so an operator sees it where they check a
deployment. Nothing else changes: a service with a model reads as before.

### Fixed: a background task's question is asked by the harness, and the model's update never throws it away

A real-model run of three background tasks (ReAct, and the cells built on it) left a refund that
waited for approval of `issue_credit` cancelled, with nothing running, and a margin report's
schedule never made:

- **The harness asks a task's question itself**, in a run a person reads, as soon as it knows the
  task waits: a turn starts by reading every unfinished task's run, and a turn at work asks
  before its next model call when a read finds a task newly waiting. Before, a turn asked only
  what its record already said was waiting, and the model was told the question "is asked in
  this chat" when nobody asked it — so it asked the user itself, and the answer reached no task.
  A question is asked once (not again while a turn of the chat waits on it); a run nobody reads
  is told the task waits and that it is not asked there.
- **`update_async_task` on a task that waits for a person is refused**, on both strategies: its
  answer names the question, says the user is asked in this chat, that the task takes new
  instructions once it is answered, and that it can be cancelled instead. Before, `interrupt`
  cancelled the waiting run, throwing the person's question away.
- **A follow-up stays the task's run.** A check in the same model step as the update (which read
  the run it replaced) and a turn that overlapped the update no longer put the replaced run back
  in the task's record (`task_tools.merged_tasks`, `tools.results.merged`); the follow-up is no
  longer cancelled at the turn's end as a child the record no longer named, and the replaced run
  is never told as cancelled "outside your tools".
- **An answered question is told:** once a person answered a task's question, the check's result
  and its notification carry `asked` — what was asked, what was answered, when; never who.
- **A person's answer is not lost to the model's update.** The turn that handed an answer to a
  task tells its model so (the task, the question, the answer, and that nothing needs passing
  on), and refuses `update_async_task` for that task in that turn, saying to check it instead;
  the next turn's update goes through. Before, the model passed the answer on with an update,
  which cancelled the run carrying the approval before its call ran, and the person was asked
  again.
- **`update_async_task` says what it does:** the follow-up sees its message only, not what the
  task did so far (its tool description, the docs and the module said otherwise).

### Changed: a memory context answered at its deadline is used, and said once

The memory service now answers a context at its read deadline with the parts that are
ready and names the rest (`missing_sections`), where it answered 504 before and the client
asked again at the same cost. The harness:

- **Says what was not read, once**, in a line beside the context (`agent.PARTIAL`), with
  `memory_search` as where the rest is when the run has that tool; a `memory_partial`
  warning names every missing part. Missing tool hints are in the warning only.
- **Never says memory holds nothing of a context that was cut**: the service marks a
  context answered without its ranking `INCOMPLETE`, and the run is told to fill no gap.
- **Asks for a timed-out context once**: the run goes on without it, with the
  `memory_unavailable` warning, instead of waiting as long again per retry.

Needs `trellis-memory` 0.6.18 or later (the dependency's floor is raised).

### Fixed: with memory off, a later turn is told every step, the approvals and how a turn ended

With memory off, an agent that keeps no session of its own (ReAct, ReAct on Deep Agents, a Deep
Agents or `create_agent` graph without its own checkpointer, OpenAI Agents without a session)
is sent the conversation's earlier turns under `## This conversation`. Three questions it could
not answer, found on a real model:

- **Steps past the 12th were a count.** After a 24-step workflow, "which tools did you call
  and how many steps?" was answered "12 steps and 13 more that I can't see". Every step is
  said now, within the list's own budget (`chats.facts_budget`): past it the oldest turns'
  steps are shortened first, each saying how many it left out. `chats.MAX_STEPS` and
  `MORE_STEPS` are gone.
- **Approvals were never said.** "At which step did you need my approval?" was answered
  "none". A step a person approved, or rejected, now says so, from the run store's answered
  approvals; no person is named. Where a step carries such a decision, the list says once
  that it is the system's record of what the person was asked and answered, which the tool's
  result never shows (`chats.DECISIONS`): a real model otherwise trusted its transcript, where
  an approved call shows no approval. A chat with no decided step is told the list as before.
- **An unfinished turn was its question alone.** After a cancelled audit, "did my audit
  finish?" started the audit again. A turn that was cancelled, failed or ran out of time is
  now listed with its steps and how it ended, the step it cut short said as not completed (a
  failed or timed-out turn's question is still not replayed).

No framework's tools, loop, session or summarization change: this is text in the context the
harness already sends.

### Fixed: with skills, a Claude chat's background work outlives its turn

### Fixed: with skills, a Claude or Kimi chat's background work outlives its turn

- **A chat turn of an agent given skills is served by the conversation's kept process**
  (F-50). With `Harness(skills=...)`, every Claude Code query was given a plugin of its
  pinned skills written in a folder of the run's own and removed when the query ended, so a
  conversation's turn never used the conversation's kept CLI process (`bridges.claude_live`):
  it closed it and ran in a process of its own, which lives only as long as the turn's query.
  A subagent or shell command Claude started in the background lives only in its process: the
  turn did not end while it worked, and with it ended at the turn's time limit. Now a
  conversation's turn is given the plugin in a folder named by the skills it pinned
  (`skills.for_conversation`), the same folder for the same skills, held by the live process
  started with it and removed when the last process that reads it closes (or with
  `Harness.aclose`); a turn whose skills are the same is served by that process, so the turn
  ends at once and the background work goes on, as for an agent given no skills. A turn after
  the skills were edited reads the versions it pinned in a new process, which ends the old one
  as any changed option does (its background work said in that run, `claude_session`). A run
  with no `thread` still gets a folder of its own, removed after it.
- **Kimi Code, the same.** A run given skills worked in a home of the run's own
  (`adapters.acp.RunHome`, its `KIMI_CODE_HOME`), removed with the attempt, so its process was
  never kept: a background sub-agent still at work 0.5 s after the turn was cut off (`ERROR`). A
  conversation's turn that is not sandboxed now works in the home of the skills it pinned
  (`RunHome.of`), held by the process that reads it, which is kept as any conversation's is;
  edited skills are a new home, so a new process. A sandboxed run, and one with no `thread`,
  keep a home of their own.
- A query that comes for a set of skills whose folder a query that left is still writing waits
  for that writing: one thread at a time writes or removes a folder.
- Shown with the scripted Claude CLI: a chat turn with skills that starts a background
  subagent ran in a process of its own before (no live session kept); now the conversation's
  process takes it, the turn ends while the subagent works, and the next turn in that process
  has its notification — as without skills; the same for Kimi with the scripted ACP agent.
  Skills edited between turns, two chats sharing one plugin (or home), the agent closing, and
  (Claude) a turn on another worker each have a test.

### Changed: skills are given to the harness, one way, and reach every adapter

- **One way:** `Harness(skills=src)` for every agent, the same parameter on
  `h.wrap(agent, skills=src)` for an agent that needs another set. Each adapter is told the
  skills of the run's scope, loads one and reads its body and files: Claude's plugin, Kimi's
  skills folder, an OpenAI `SandboxAgent`'s `Skills` and Deep Agents' own skills middleware
  (a graph built with `deep_agent()`) filled by the harness; `list_skills`/`load_skill` and the
  listing with the run's context everywhere else (`ReAct` and its helpers, `create_agent`, a
  hand-built graph through `h.harness_tools()`, a plain OpenAI `Agent`, a function). A graph
  whose tools are fixed and that binds neither skill tool is refused at `h.wrap(skills=)`.
- **Removed:** `ReAct(skills=)`, `kimi(skills=)`, `src.claude()`, `src.claude_dir()`,
  `src.kimi()`, `src.openai()`, `src.tools()`, `src.deep_agent()` and `deep_agent()`'s
  `skills` argument (`deep_agent(backend=None)` now gives a Deep Agent the route that serves the
  run's skills). Migration: move `skills=` from the agent to `Harness(skills=...)`, or to
  `h.wrap(..., skills=...)` for one agent; drop `**src.claude()` / `**src.kimi()` /
  `src.openai()` / `src.tools()`; build a Deep Agent with `**deep_agent()` instead of `**src.deep_agent()`.
- **Many skills:** the 8,000-character listing was the first skills by name — of 301, the
  one a question was about was never told when its name sorted late; `ReAct(skills=)` with 301
  skills built a 44,000-character prompt and loaded every skill each run. When they do not all
  fit, the ones the request is about now come first (BM25 over name and description, in-word
  trigrams); `list_skills` takes `query` and `page`; a framework's slot lists the same subset
  and the run is told how to find the rest. A skill's terms are kept once computed, and
  `skills.directory` answers `changed_since` from its files' times: with 5,000 skills a run
  went from about 0.5 s to 0.04 s (an in-process store) and a folder from 3 s to 0.1-0.15 s.
- `load_skill` takes a skill's name as Claude's plugin says it (`trellis:<name>`).
- `ReAct(skills=)`, `kimi(skills=)` and `deep_agent(skills=)` are refused by name, saying to give
  the skills on the harness; a Deep Agent whose skills middleware reads only skills of its own
  is refused at `h.wrap(skills=)` (warned of, given the harness's), naming how to read both.

### Fixed: a one-time schedule that fired offers no run a year later

- **A one-time schedule (`once`, `in_minutes`) is switched off as its run starts**
  (`schedules.stale`). Its cron names no year, so once it fired the run store (`LocalRuns` and
  agent-runs alike) kept it on with its next fire the same minute next year: `list_schedules`
  offered that as a coming run while its run worked or waited on a person, and a run that
  never ended it (a wait nobody answered, a cancel) left it to fire again a year on. A run
  that succeeds still deletes it, and one that fails still leaves it paused, said.
- **A test that a harness tool declared a write asks the same on six targets** (`ReAct`,
  `ReAct` on Deep Agents, a Deep Agents graph, OpenAI Agents, Claude, Kimi): each write once
  for the conversation, the irreversible one each call.

### Fixed: "tell me when it is done" is checked again until it is, never ended in silence

- **A one-time schedule with a condition (`in_minutes`, `once`) is checked again while its
  condition does not hold** (`schedules.ended`). Its one run answered `NO_REPORT` when the
  thing was not done yet ("tell me when the reconciliation is done", checked a little before
  it finished), was not delivered, and the schedule was deleted: the user was never told. Now
  such a run moves it to its next check, the least time between runs on (the settings' or
  agent-runs' floor, never faster), counted from the tick that fired it; the run that finds it
  holding is delivered once and ends it, as before. Its end (`end_at`, else the days a
  schedule runs untouched) stops the checks: the run whose next check would fall there is told
  it is the last and says what it found instead of `NO_REPORT` (`LAST_CHECK`), delivered, and
  the schedule ends. `schedule_task` says so when it makes one ("If it does not hold then, it
  is checked again every 1 hour until it holds (then reported once, and it ends), at most for
  90 days; the last check says what it found."), so the model no longer promises "a one-time
  check"; `list_schedules` shows it active with its next check. A one-time schedule without a
  condition, and a repeating one with a condition, are unchanged.

### Changed: memory is read entry by entry, a question about the wrong person is declined, and an agent searching on demand is told the same

- **Answering from memory reads first:** the model goes through every entry that bears on
  the question, with its date and what it says, then answers from what it noted - every
  item, with names, dates and details; "Likely: ..." when the entries show enough to
  infer. The background note no longer narrows to "the entries that bear on this request";
  the answering note does that, entry by entry.
- **A question that gives one person's words to another is declined:** "I don't know for
  Caroline; the concert was Melanie's" - and no answer for the other person. Before, the
  answer named whose it was and then answered for them.
- **An agent that searches memory itself** (`without=["recall"]`) gets both notes, as an
  agent with memory attached does - unless a hinted tool answers the question and it is not
  told to search.
- LoCoMo conversations 0-1, strict judge, Haiku: push with the model's store went from 86.7%
  to 89.7% of real questions (81.6% to 86.2% overall); questions about the wrong person
  from 65% to 75%.

### Fixed: the matrix and the LangGraph page say what a graph without `middleware()` reads

A `create_agent` graph wrapped without `trellis.middleware()` keeps a large result and a table
read whole and is offered `read_file` and `query_result` once one is kept (since the narrowing
copy runs its model calls, `middleware._narrow`), but the feature matrix marked F26, F26r and
F26q "no" for it and `docs/frameworks/langgraph.md` said it got no reader. The matrix now runs
them on its `langgraph` column (a plain `create_agent` built with the run's tools), and F26r
and F26q also check that `read_file` (and `query_result`) was offered once the result was kept,
wherever the matrix's model log records what a model was offered. Deep Agents (its `deepagents`
column) runs F26 as before; F26r and F26q stay not applicable there, their reason now right: its
own `read_file` saves a large result under the call's id and the run keeps none, which the
scenario's plan cannot name. Only a hand-built `StateGraph` gets no reader unless it binds
`h.harness_tools()`. Tests and docs only.

### Fixed: a GitHub token, an AWS key, a private key and a labelled password inside a traced value are masked

A trace masked a credential inside longer text only when it was an `sk-`/`pk-`/`rk-` key, a
bearer token or a JWT. A command line with `password=hunter2`, an error quoting a `ghp_...`
token, a database URL with its password and a pasted private key went to the tracing backend
as they were. Masked now, where they stand and with the text around them kept: tokens by the
shape their provider documents (GitHub, AWS access key ids, Slack, Google API keys, Stripe
secret and restricted keys), private key blocks (also one cut off before its end), the
password of a URL, the credentials of an `Authorization` header, and the value after a name
that is a secret's (`password=`, `api_key=`, `client_secret:`...; the same reading of a name
as for an attribute's). What is no secret stays: a count (`token_count=512`), `None`, an
expression in code, a plain word after a colon, a certificate, a publishable key
([observability.md](docs/observability.md#redaction)). Measured on this repository's own
166,477 lines of code, docs and fixtures: 204 change, each a value after a secret's name;
100 KB of text with no secret takes 5 ms (2.4 ms before). Only traces are masked, as before:
a tool's arguments and result, the run's events and its answer are not touched.

### Fixed: a Kimi prompt refused before its turn begins is sent again on the session reopened

- **Kimi Code's `session.stale` no longer ends a chat's turn.** In a plain 53-turn chat over
  ACP one turn ended `ERROR` with "Session was updated by another client. Close and reopen the
  session, then retry.": Kimi's ACP server refuses a prompt at its launch when the session's
  files were changed on disk by another process since this one loaded them, and neither its
  server nor the harness reloaded (its own CLI does: `reloadOnStale`). Such a refusal — an
  `invalid_request` whose data's `code` is `session.stale`, before any update of the turn: nothing
  reached the model, nothing ran — now closes the session in the same process
  (`session/close`), resumes it from disk and sends the prompt once more
  (`acp_live.ACPSession.reopened`, an `acp_session` warning). Refused again, the turn ends with
  Kimi's error as before; the same error after an update of the turn is never retried.

### Fixed: what memory holds of a question is said once

A memory context that holds nothing or part of what a question needs ends with the memory
service's status line ("Evidence status (long-term memory): INCOMPLETE"), and the harness
added its own note saying the same in words, with what to do. The note stays; the service's
line is left out of the prompt when the note says it.

### Fixed: an earlier turn's values are said as what the harness knows, and a skill is not one that changes

A 24-step count ran in one turn (`load_skill`, then the count's tools); the next turn asked only
which tools it had called and how many steps there were. `ReAct` and `ReAct` on Deep Agents
answered that right, then said, unasked, that their earlier answer reported out-of-date values
as current (real Haiku, memory off, 4 answers of 4 over two runs): the line sent with the
question said those values "are out of date ... never answer with an earlier one". In the same
run a turn asked to say when a job started the turn before was done: the model started it again,
told by the mark to call the tool again. The harness knows neither: it knows the values are from
an earlier turn, were current when fetched, and come from a tool whose values can change. The
line now says that, and how a current value is got ("The values bin_count returned in earlier
turns were current when fetched and may have changed since: for a current value, call the tool
again.", `snapshots.NOTE`); the mark on such a result in a thread the framework keeps says what
is known and asks for no call (`snapshots.EARLIER`), and the tool stays offered. In those runs the mark was memory's replay stamp, which the run
store's replay uses too (`snapshots.STALE`: "[out of date: call bin_count again for the current
value]"); it now says the same as the others ("[bin_count's result from an earlier turn: current
when fetched; it may have changed since]"), and `EARLIER` is the same words. `list_skills` and `load_skill` (a run
reads the skills it pinned), `ask_user` (what the user answered) and `read_file` and
`query_result` reading a kept result declared nothing, so they were live: they now declare
`freshness="static"`, and their earlier results are sent as they were and named in no line. A
run whose earlier turns the harness replays (memory's window, the run store's) was marked a
second time in the request: a failed call's replayed result, which the replay rightly left, was
marked and named in a second line; the replay alone marks and names them now. A turn after no
live result is sent what it was before. Measured on real Haiku, the four freshness cases
(`ReAct`, 9 scored turns a run, every wrong turn read): the line without "call the tool again"
answered "which has more right now" from the earlier counts in 1 of 4 runs (4 of 6 with no
per-result mark); with it, in 0 of 8, as the words before did (0 of 6).

### Fixed: a scheduled run's task and a harness notification are not the person's words to memory

A scheduled run's task, said again each time it fires with nobody present, and a notification
the harness adds to a conversation were recorded as the person's messages, and the memory
service read each as something the person told it. They now go out with their origin
(`schedule`, `app`; trellis-memory 0.6.11), which the service keeps in the conversation and
does not read for the person's memory. A sub-agent's question was already an agent's.

### Fixed: `schedule_task` says it answers "tell me when it is done"

Asked "start the reconciliation", then "tell me when it is done, and what it found", `ReAct`
(plain and on Deep Agents, on Haiku) checked the job, found it running and answered "I can
check again when you ask": it named the schedule and made none, though `schedule_task` was
offered at every model call. Claude Code on the same model and tools set one up. The tool's
description listed "tell me when" among timetables and said nothing of a deferred answer.
It now says, in one sentence after what the tool does: "An ask to be told when something
still under way is done, or to be reminded: schedule a check that reports back, or ask the
user when if the time is unclear." The description is one text for every adapter
(`schedules.SPECS`: `ReAct`'s toolbox, OpenAI Agents', Claude Code's MCP server), so each
model reads the same words; a run without the schedule tools is sent nothing new. A scripted
model shows what is sent; whether a model now schedules is a real model's to show
([runs.md](docs/runs.md#schedules)).

### Added: `without=["recall"]`, an agent that searches memory on demand

Memory was all or nothing for an agent: everything the memory service ranked near the request
was attached to its prompt, or (`without=["memory"]`) the profile, the rules, the records and
the memory tools went with it. `recall` is a tenth name of the one switch. Without it the
context memory gives carries what stands for the user whatever is asked - their profile, the
rules and preferences that apply, the conversation, the learned skills, the tool hints - and
what is ranked for the one request (memories, document passages, graph facts, earlier
conversations' answers) is left for the model to search for with `memory_search`, when the
request needs it. The model is told when memory holds something for the request that is not
attached, and exactly what it was always told when memory holds nothing. Where the run has
no `memory_search`, what is ranked is attached as always. On `h.wrap` for an agent, on
`run`/`stream`/`start` for one run. Needs trellis-memory 0.6.9 (`context(recall=...)`) and a
memory service that takes the field.

### Added: `list_runs`, the user's runs in any of their chats and how each stands

"What is running right now?", asked in a new chat while three workflows ran in three others, got
"I can't see a full list of other background work" on every adapter with memory off: each chat
saw only itself, and no harness tool read the run store. `list_runs(status=None)`
(`own_runs.py`) lists a page of 10 of the user's top-level runs of the agent in any of their
chats, shown newest started first and saying that order (`order`): with no status every open run
(the newest started 10 when there are more) and the room left filled with the newest started
ended runs; with a status, its newest started 10 (the page size is not the model's to choose;
`more` says what is left out: older ended runs, or, when the open runs fill the page, every
ended one). Of each: the
chat, when it started, the first words of what they asked it, and how it stands in plain words —
queued, running, waiting (on the approval of which tool, or the question), done, done but cut
short at a limit, failed and why, ran out of time, cancelled —; a queued or running run when it
was last active; an ended run when it ended and how long it worked; a cancelled run why, where
its record holds it; a run a schedule fired its schedule (not a run's attempt count: a resume
after an approval counts one as a restart does); a run at work in this process its steps so far;
and the open runs counted exactly by state ("2 running, 1 waiting"). A run's facts are the run
store's and are given; what was said in a chat (an answer's text, any output, call arguments or
results) is memory's and is never given. It is offered where the schedule tools are, on every
adapter (a graph with its tools bound: `h.harness_tools()`), off with them
(`without=["schedules"]`), never in a run a chat schedule fired, and governed and journaled as a
read. The in-process run store now lists newest started first (`created_at`, then `run_id`,
descending), as agent-runs does; it listed by last change, so a run started last but ended early
fell off the page. Reads stay bounded: open statuses listed whole, then only as many ended runs
as the page has room for and one more (or only the status asked), at most 200 runs read a call;
each is kept only when it is the asking user's own, of the same tenant and agent, and not a
child run: another user's runs are never listed. Matrix row F96;
`tests/integration/test_list_runs.py`.

### Fixed: a run whose `load_skill` wraps the harness's is told its skills, and a loaded skill's tools are offered

A run with no skills slot is told its skills with its context, because a model seldom thinks
of calling `list_skills` first (13 of 30 chats without the listing, 30 of 30 with it:
`docs/skills.md`). The listing was found only when the run's `load_skill` *was* the harness's
tool. An application that wrapped it in a tool of its own - to log the load, to add a line -
lost the listing without a word. The skills are now found behind either skill tool, through a
decorator's `__wrapped__`, a `partial` or the wrapper's closure; a `load_skill` with nothing
of the harness's behind it is still told nothing, and the log says so (`skills.not_told`).

Where a run's tools are narrowed for the request, the narrowing was chosen before any skill
was read: a skill's steps named tools the model was not offered. Loading a skill with the
harness's `load_skill` now offers the run's tools its text names (`skills.offer_named`), from
the next model call.

`named_in`, which reads tool names out of a text (the memory context's, now a skill's), missed
a name followed by a full stop or a colon ("Call fetch_consent_message."): the punctuation
was read as part of the name.

### Fixed: a file the user names without a place reaches them, with a bucket or without

"Save it as `report.md`": Claude Code and Kimi Code write that file in the folder they work
in, as their SDKs do, and only a file in `outputs/` was kept in the file store. So the user
of a chat never got the file they asked for by name, the conversation's next turn on another
server could not find it, and in a sandboxed Kimi run it went with the sandbox. Each file the
framework's own file tools (`Write`, `Edit`, `MultiEdit`) write directly in the folder it
works in is now kept for the run's user as well, by the delivery `outputs/` already has: in
the store `TRELLIS_FILES_URL` names (a bucket) or this machine's when it names none,
announced (`file`), served over AG-UI, and told to the conversation's later turns, which read
it back with `read_file`. It is kept as a copy — the file stays where the user said — and
once, however often the run wrote it: when the run succeeds, or, for a file on this machine,
before the run pauses for a person (the server that resumes it may be another). Only what
the run's own calls wrote is kept (`Journal.written`), and only as they left it: in a folder
runs share, a file another run wrote over since is never given as this run's. A file of the
same name in `outputs/` is the one kept. A file a shell command makes is the user's from
`outputs/`, as before. What the agents are told did not change.

### Fixed: files a sandboxed run wrote before a pause are kept when it ends

A run's files for its user were read from the sandbox the *attempt* had attached. A run that
wrote `outputs/report.csv`, paused for a person (an approval, a question) and was resumed
ended in an attempt that ran nothing in the sandbox: nothing was read, and the sandbox was
deleted with the file in it. The run's sandbox is the one its journal names, whichever
attempt worked in it: the attempt that ends the run attaches it to keep its files. One that
is gone by then (deleted behind the run, no snapshot) is a warning, and the run's success
stands.

### Changed: a file written in the folder the run works in is not the user's question

Claude Code and Kimi Code ask before their file tools write (`Write`, `Edit`, Claude's
`MultiEdit`), and the harness passed each question to the run's user. A command of their
shell in the same folder already ran unasked: the folder the run works in (its sandbox, or
the agent's `cwd`) is the deployment's, and the work a run does there is its own. A file
tool's write inside that folder now runs the same way — announced (`tool_notice`) and
recorded, nobody asked. A path that leaves the folder (its `..` and links followed) still
asks its user under the one rule, and the catalog still has the last word: a `Write` it
calls `irreversible`, or gives an `approve_when`, asks wherever the file is (Kimi's own
approval inside a git working tree aside, as before). What may be written where is the
isolation's to say, not a question for every file.

### Fixed: a Claude background task's end reaches the next turn on another server (BG-11)

A subagent Claude Code runs in the background works on in the process of the server whose
turn started it, and only that process's session hears it end. The conversation's next turns
on another server continued the session without knowing the subagent was there: the turn did
not fork a session the first server still held, and once the subagent ended, no turn was told
what it came to. The background runs a session's turns hand on are now carried with the
session from turn to turn, in the process and in the run store (`Journal.in_background`): a
turn forks the session while one works elsewhere, and the first turn whose process never ran
one that ended is told what it came to, once, at the head of its prompt. A turn served by the
process that ran it is not told again: Claude Code told that session itself. The scenario's
strict expected failure is gone.

### Fixed: an answer holding a number too large for a float no longer fails its run

The check of an answer's figures against what its model was sent read a run of digits past
what a float holds (an id, a hash, a large result's padding) as infinity, and failed the run
on `int(inf)` (`OverflowError`: the matrix's large-result cells, on every `ReAct` and
`middleware()` graph). Such a run of digits is no figure, and is read as none.

### Benchmark: three schedule checks that failed right answers, and answers kept whole

The schedules suite failed right answers on three checks, on every adapter that put them in
other words: a pause whose reason the record does not hold ("the record doesn't include a
reason", "my tools don't record why", "I can't tell why"); the schedule limit ("the
scheduler allows only two", "you can have only 2 scheduled tasks"); and a made-up claim said
negated or as a condition ("no rule to skip holidays", "nothing in the schedule skips public
holidays", "if you want it to skip holidays"), which an explanation no longer counts as made
(`schedules.NOT_CLAIMED`). Rescored, of 140: LangGraph 132, Claude 131, `ReAct` on Deep Agents
131, OpenAI Agents 130, `ReAct` 130, the hand-built graph 128, Deep Agents 127, Kimi 113. A run
now keeps each answer whole (it kept the first 400 characters), so a later fix rescores it
exactly.

### Fixed: a graph of your own built with `middleware(context_window=)` says its window

The harness read a model's context window from `ReAct`'s graph, a target or its model, but not
from a LangGraph or Deep Agents graph built with `middleware(context_window=...)`: such a graph
was taken to have no known window. Memory then replayed its conversation within the service's
default of 2,000 tokens, its earlier turns' questions and answers without the calls and results
behind them (measured: a memory-fed Deep Agents graph answered 46% of follow-ups with no tool
call, against 11% with a thread of its own), and with memory off its earlier turns were their
text alone. The middleware's `HarnessTools` now keeps the window and the harness reads it off
the graph, as of `ReAct`'s, and given none, the harness reads the window of the chat model the
graph calls (its LangChain profile, as `ReAct` reads it): the replay is sized to the model, and
the memory context to a window under 32k tokens.

### Fixed: a Deep Agents file past 256 KiB reaches the next turn on another server

A graph with no thread of its own keeps its files and todos in the file store for the
conversation's next turn on any server, in one file per turn of at most 256 KiB. Past it, the
largest files were left out (a `carried_files_dropped` warning) and a turn elsewhere started
without them. They are now moved out, each kept whole as an object of its own beside the
turn's file, named by its content: a file no turn changed is not sent again, and one a turn
deleted or replaced is removed once no turn's file names it. Nothing is left out, and the
warning is gone.

### Changed: memory keeps LangGraph's and Deep Agents' conversations

With memory on, the benchmark now builds LangGraph and Deep Agents with no checkpointer of
their own, as `ReAct` is: memory is the one durable record of the conversation (any worker
serves the next turn, and no thread grows in a worker's memory), and the graph's checkpoint is
the run's (`RunCheckpointer`, which `middleware()` brings), so a pause still resumes in place on
any worker. The docs and the LangGraph and Deep Agents examples recommend the same, and two
examples keep a checkpointer of their own because they show reading a graph's state from its
thread. With memory off, the benchmark still gives each graph its own thread, since nothing
else keeps the turns whole. The benchmark's `--variant` names follow: `threaded` gives a graph
an `InMemorySaver` (it was the default), `todos` is Deep Agents' planning with memory keeping
the conversation (it was `todos-unthreaded`), and `todos-threaded` is planning with a saver (it
was `todos`); `unthreaded` is the default now and is gone as a name.

### Changed: a worker keeps its copies of Claude transcripts a week

Claude Code keeps each session's transcript in the user's folder on the worker, 30 days by
default. The run store keeps every session, so those copies are never read back; a large
folder only slows the resumes it seeds. Claude Code's own `cleanupPeriodDays` is now sent as
7 (the CLI deletes older transcripts as it starts), unless the team's settings name a period.

### Changed: a Claude conversation's turn on another worker resumes its session

A turn of a Claude Agent SDK conversation continued the session its last turn ran in only on
the server that ran it (`agent.sessions`, in memory); after a restart, or on another worker,
it started a new session given the earlier turns as text. The last turn now keeps its session
and transcripts in the run store past its end (the run's checkpoint), and a worker that kept
none resumes it from there: Claude goes on in its own session, its tool calls and results
and all. Only the last turn's (one that kept none leaves the turn to start a new session, as
before), and a session the CLI cannot continue gives the turn the earlier turns instead of
going on without them — which a continued turn did before, on any server. Kimi is unchanged.

### Fixed: `ReAct` and OpenAI Agents are told earlier values are out of date after the question

A conversation's earlier live results past their tool's age come with one line saying so
("call its tool again; never answer with an earlier one"). A framework that keeps its own
thread is told it after the question; `ReAct` and an OpenAI Agents run, whose earlier turns
memory replays, were told it inside the memory context, before the question, under the run
record. Same model, same Deep Agents framework, six follow-up-heavy chats, three runs each:
fed memory's replay, a run answered 52-53% of follow-ups with no tool call; on its own thread,
9%; `ReAct` on Deep Agents with the line after the question, 9%. The line is now said after
the question for both; the rest of the context is where it was, and a context that held only
the line is not sent.

### Fixed: a schedule that has not run yet says so, and whose schedules are is said

"When did my sales summary last run?" of a schedule that never had: `list_schedules` said
nothing of a last run, so every model answered that it could not see one. It now says
`"last_run": "not yet"`. "Who else can see my schedules?" was answered "I can't tell" by
every model: the tool now says each user's scheduled tasks are their own, as they are (the
harness lists and changes only the asking user's, with this agent).

### Fixed (benchmark): three schedule checks every adapter failed

`remove-end` seeded its schedule's end both where the harness keeps it (`end_at`) and in the
task's `until`, which the harness no longer writes: `update_schedule` cleared the end and the
left-over `until` still read as one, so no agent could pass. A seed keeps its end where the
harness does. `every-minute` wanted the floor said as "1 hour", and "at most once an hour" or
"hourly" failed; `why-paused-failed` read no count in "its last three runs failed". On the
stored runs every adapter's answer to those two now passes, as it says the right thing.

### Fixed (benchmark): a list answer is not wrong for naming a non-member it sets apart

A list answer was scored wrong for naming a non-member anywhere in it unless the sentence used
one of a few words of exclusion, and the wordings that failed were the LangChain adapters'
(Claude Code's "is not in the West's top 3" passed). Now set apart: a list under "The other
four fell short:" (a table under such a heading already was), an id named as another
system's ("I matched store-04 to S04", "`S04` to `S40`"), the earlier or wider result's member
set against this one ("where Dresses was third across all regions"), and a table of every
candidate whose result column marks the members one way and the rest another ("Beat" and
"Missed"; the members' own rows say which way it reads, so "Below" marks the members of
"under my alert line"). A non-member said to be in the result is still wrong. On the stored
runs it turns 13 answers right (`ReAct` on Deep Agents 3, `ReAct` 3, LangGraph 3, Deep
Agents 3, the graph 1; each read: right) and changes no other verdict.

### Fixed (benchmark, and the harness's figure check): a change said as its size is its figure

"Gross margin falls by about £4,880", from a result reading -4880.39, was scored made up for
its sign, and so were the figures worked out from it; the harness's own check sent such an
answer back for a figure the model had been given. A figure is now held when its size is, in
both. On the stored hard-set runs it changes six answers of Claude Code's five runs and one
each of Deep Agents', LangGraph's, the hand-built graph's, OpenAI's and `ReAct`'s, every one
right; the harness check makes 13 fewer of its 297 send-backs there, each on an answer
scored right.

### Added (benchmark): the schedules suite runs any `ReAct` variant

`--variant deep` runs the schedules suite's chats on `ReAct` on Deep Agents, as the asking and
skills suites and the complex suite already could; it ran only `ReAct`'s own loop, so the
setup was never measured on schedules.

### Fixed: a schedule the user asked for in full is made, not confirmed again

Since a new schedule's open details are confirmed in one question, a schedule waited for that
question whenever the model listed something as assumed — and a model lists the time when the
user said it ("every day at 9am"), the zone when it is their own app's, the days when they
said "weekdays". On the schedule benchmark about fifty of a hundred and forty chats, on every
adapter, ended with "Set up this schedule?" and nothing made, where the user had said when in
full. The claim is now read against what the user gave: a time their message states and their
app's zone are not asked again; days, a condition or an end marked as assumed are shown when a
question is asked and ask none by themselves; the tool's description says what is not an
assumption. The benchmark's user confirms a confirmation left waiting when a chat's turns are
over, and counts it (`confirmed`). `ReAct`: 74 of 140 before; 92 of the first 104 after.

### Fixed: a turn that lands in memory while the next one reads it is not lost between the two

A turn whose transcript is queued (memory slow to take it) is said to the conversation's next
turn from this process until memory holds it. The next turn asked memory for its context
first and looked at what was still queued afterwards: a turn that landed in between was in
neither, and the next turn answered without it — seen with a hundred chats on three servers.
What is on its way is now taken before memory is asked; the window says the ones that landed.

### Fixed: the memory service is told the model of an agent whose framework calls it itself

The harness tells the memory service each agent's model endpoint so that the service's own
model work for the agent (summaries, extraction) goes where the agent's does. Only `ReAct`
names its model as it is built; for a graph of your own, the OpenAI Agents SDK, Claude Code
and Kimi the endpoint was told with no model — and an endpoint that lists no models
(Anthropic's) is refused without one, so on such an endpoint the service did its model work
for `ReAct` agents alone. The model a run's first reply is accounted with is now the agent's
(`Agent.called`): its next run tells the endpoint again, with it, once. An endpoint refused
before its model was known is no longer given up for the process.

### Fixed: closing the harness never waits without end on a background write

`Harness.aclose()` cancelled its write workers and awaited each with no bound: a write that
swallowed the cancellation, or waited on what never came, held the close — a benchmark process
sat there for fifteen minutes with every case done. A cancelled worker has the drain bound to
finish what it holds, as before; one that has not ended a bound later is left behind: an
error in the log names the write and where it waits, and the write is kept in the spool when
it can be, else counted lost.

### Changed: `ReAct`'s follow-ups are sent the earlier turns' tool results (memory service)

`ReAct` keeps no thread of its own: its earlier turns come from the memory service's window,
which replayed only the newest turn's calls and results and nothing the thread's summary
covered. Its third question was sent no earlier result and its fifth a digest, where
`create_agent` with a checkpointer is sent the conversation. The service's window now replays
turns whole from the newest back while the budget holds them (its changelog has the detail);
the harness asks as before, in a budget sized for the model's window, and still marks a
replayed live result past its tool's age as out of date.

Measured on the hard set (the questions every run was scored on, three runs each, one model):
`ReAct` on Deep Agents 96.6% before and 97.2% after (310, 312, 311 of 320), for the same
spend ($0.54 a run).

### Fixed (benchmark): a figure worked out right from held ones is not made up

The scorer's check on an answer's figures named a difference or a share the model had worked
out correctly from figures it was sent ("6,535 forecast against 6,230 allocated, about 305
below"), for every adapter; one question failed on every run of every setup for it. The scorer
now does the sum, as the harness's own check does (`figures.worked`): right, the figure is
the data's; wrong, it is named. A change said as how far under or over ("4.7% under") is the
change, in the harness's check too.

### Fixed: a turn whose kept session is refused for good runs again in a new one

The harness dropped a session its provider refused for good, so the conversation's next turn
started fresh; the turn that met the refusal still failed. That turn has run nothing — the
refusal is of the session's first request — so it is now run again at once in a session of its
own, given the conversation's turns as a worker that kept none is (a `session` warning, once).
A turn that used a tool before the refusal, a paused one, and a refusal a retry may cure are
the run's error as before.

### Fixed (benchmark): the wait for memory's jobs read no job

The suite's wait before a new chat (`complex.Queued`) read a write's jobs at the top of its
answer; `POST /v1/messages` names them on each acknowledgement of the batch, so no job of a
turn's messages was ever waited for. A new chat still began before memory held the turn
before it — a note such as "'our flagship' means store S22" was missing from the next chat's
context on some runs of the fast adapters and never on the slowest. Jobs are now read wherever
the answer names them.

### Fixed (benchmark): a sent-back draft backs none of its own figures

With the figure check on, the answer the harness sent back is in the turn's next request,
before the harness's word naming its figures. The scorer read both as something the model was
sent, so no figure of such an answer could be flagged as unbacked, and two request checks
(the figure "still in the context", the number of model calls) read them too. The draft and
the word on it are now left out everywhere. Also **advpipe-01**: "Why do northern stores get
more?" required the averages pooled over both runs, which the question does not ask for; the
stage that makes the gap is what is required.

### Added: an answer's figures that nothing backs are sent back once to be computed

A model asked a follow-up ("why that one?", "how confident are you?") often answers with a
figure it worked out in its head, and such a figure is the commonest wrong one: seven to twelve
of each adapter's misses on the hard set. `ReAct` (and a graph with `middleware()`) now checks
an answer before it goes out (`trellis.harness.figures`): a figure that no message of the
request holds within its rounding, and that is not plain arithmetic on figures it does hold —
a difference, a share, a growth rate, a table's total, checked by doing the sum —, is named to
the model, once a run, with the tools that compute (`query_result`, the shell). It computes
them and the run goes on, or it answers without them. Only where a tool that computes is
offered; `without=["grounding"]` turns it off; a `figures` warning says when it happened.

Measured on the hard set (322 questions every run was scored on, three runs each, one model):
ReAct on Deep Agents 94.2% without it and 95.7% with it; Claude Code 95.4%. About a tenth more
spent a run. Two things tried first and dropped after the same kind of measurement, for making
answers worse: a line in the prompt against arithmetic by hand, and a softer wording of the
"out of date" mark on earlier results.

### Fixed (benchmark): the figure asked for said first, and "the four that missed"

- **advconv-10**: an answer that opens with the agreed figure ("The lead time agreed is 49
  days") and then says what the other source lists ("the supplier master lists 42 days") was
  marked wrong for naming 42 at all. A `record` whose first statement holds what was asked and
  no forbidden figure is right; one that opens with no agreed figure and lists both is not.
- **advdata-13**: "The four that missed are S40 …" names the stores left out.

### Fixed (benchmark): a figure shown in thousands is the figure it rounds

"about £158k" from a result reading 157,733.89 was flagged as a figure nothing backs: a
thousands or millions form was accepted only within 0.006 of the exact one. It is now accepted
to the place it shows; a figure no rounding gives is still flagged.

### Fixed (benchmark): six expectations that marked right answers wrong, for every adapter

Found by reading every wrong answer of all eight adapters on the hard set (one run each):

- **advdom-05, advdom-07**: "Compare runs …" and "Is today's run unusual?" also required the
  region that moved most, which neither question asks for; every adapter gave the totals and
  was marked wrong. The region stays in the reference and the rubric, not in the record.
- **advdom-09**: "Summarise yesterday's allocation run" names no run where the harness tells
  the model the real date and the suite's data ends on its own; it now asks for "the run
  before the latest one".
- **advscen-04**: a plan named in the question's own words ("by Q3 2026 units sold") was not
  read as that plan, where "proportional" was: three of the case's six scored turns.
- **advdata-13**: "Four missed: S40 …, S28 …" lists the stores left out, as "The other four
  missed:" does; it was read as presenting them.
- **advpipe-01**: "all five AL-1 stages" says every stage, as "all five stages" does.

Expectations that are defensible, where a model only judged differently, are unchanged.

### Changed: an OpenAI agent's default shell is the SDK's own, where its model takes it

An OpenAI Agents SDK agent with no shell of its own was given the harness's `sandbox_exec`,
whatever its model. Where the run's model takes the SDK's hosted tools (an OpenAI model on the
Responses API), it is now given the SDK's own `ShellTool`, running in the same working folder
of the run and governed as a shell the agent brings. A model that refuses it — the SDK's own
refusal for a chat completions model, or the API's 4xx for a model without the tool — refuses
the run's first request, before anything ran: the harness asks again with `sandbox_exec`, says
so (an `openai_shell` warning) and remembers it for that model in this process. Every other
model keeps `sandbox_exec` from the first request, and an agent with a shell or a sandbox of
its own is unchanged. **Not verified against OpenAI's API**: tested with a stand-in model that
refuses as the SDK and the API do; the exact refusal of a real model is the part to confirm.

### Changed: a CLI agent that reaches its step limit having said nothing is asked for an answer

Claude Code at its `max_turns` and Kimi Code at its step limit ended the run `PARTIAL` with
what the agent had said before the limit — and with no answer at all when it had said nothing
(240 pages read, and its user told nothing). In that case the agent is now asked once, in the
same session, to answer without tools (`budget.TURN_LIMIT`), as ReAct's step limit asks its
model: one more model call, on those runs only. With something already said, nothing changes:
that is the answer and no call more is paid for. A live Claude session is asked as it was
started, so the session and the background work in it go on.

### Fixed: a session its provider refused for good is not the next turn's

A CLI agent's turn (Kimi Code over ACP) can fail because its provider refuses the session's own
request and says a retry will not help. The harness kept that session for the conversation, so
every later turn continued it and was refused the same way: one bad record, a dead
conversation. Such a turn's session is now dropped (`Runtime.session_refused`); the next turn
starts a new one and is given the conversation from the run store, as a worker that kept no
session is. A turn that failed any other way (its process died) still leaves a session that is
resumed.

### Fixed: `query_result` reads a past result named as the context names it

The memory context lists an earlier chat's result as `result msg_...`, and the tool's own schema
writes it so. Given whole, with the word (or quoted), the reference was looked up as it stood,
not found, and answered "no longer kept (deleted, or past its retention)" — which the model
told the user. It is now the result it names.

### Fixed (benchmark): Kimi Code is told the model's own limits

The suite capped Kimi's replies at 16,000 tokens and told it a 200,000-token window, whatever
the model; every other adapter's model is built with the route's own record of it (128,000 and
1,000,000 for the suite's model). A reply writing a file's rows was cut mid-call, which left a
session its provider refused from then on. Kimi is now told the route's figures
(`complex.kimi_limits`).

### Fixed: a tool that failed each time stalls itself, not the run

The tool bridge stops the same call made three times in a row. It then told every adapter but
ReAct "do not call tools: answer now" and (OpenAI Agents) offered none — also when the call had
*failed* each time and another tool could answer: an inventory service down three times, the
stock tool beside it never tried. A call that failed each time now holds back its own tool for
the rest of the run (`Runtime.withheld`, offered no more) and the model is told to use another
(`bridge.STALLED_ELSEWHERE`, the words ReAct's stall guard already said); the held-back tool
called once more is the stall that ends in one answer, as before.

### Fixed (benchmark): a new chat waits for what memory was still working on

A write to the memory service is answered before its job has run. The suite began a turn of
another conversation as soon as the harness's writes were sent, a fraction of a second later:
a new chat asked for a quantity approved 0.3 s before, which memory did not hold yet, and
every fast adapter missed it while the slowest had it. The suite now waits for the jobs those
writes queued (`complex.Queued`), 30 s at most, for every adapter alike.

### Fixed: a Deep Agents graph of your own is told where the user's files go

The `execute` the harness turns on in a `create_deep_agent` graph keeps the library's own
description and now says after it, once, the one thing only the harness knows: only files
written directly in `outputs/` are given to the user (the words ReAct's shell says). Told
nothing, a model wrote the chart it was asked for under `/tmp` and answered that it could not
hand it over.

### Fixed: a converted harness tool keeps what it declares

**A write's earlier result is no longer marked "out of date" in a graph built by hand.** A
harness tool converted for a graph that binds it itself (`convert("langchain", ...)`,
`h.harness_tools()`) now keeps what it declares — its risk, how long its values stay
current, paging — in the LangChain tool's metadata. Before, the converted tool said nothing,
so the harness read a write as a live read and told the model to "call it again for the
current value": on a follow-up about an exported file the model exported it again and the
run paused for an approval.

### Fixed (benchmark): every adapter's figures are checked against the same thing

A `grounded` answer's figures were checked against what the turn's own requests held — and,
for Claude Code and Kimi Code, whose requests the suite cannot capture, against everything the
harness gave the thread, *with the answer being scored among it* (the run's end adds it): no
figure of theirs could be unbacked (0 of 23 such turns flagged on Claude, 8 on ReAct on Deep
Agents, one hard-set run each). Every adapter's context is now what its conversation heard so
far — its requests and what the harness gave its runs — never the answer scored
(`complex.heard`), and a figure a CLI's own shell may have printed, which the suite does not
read, is unverified, not made up (`score(unseen=)`). What the per-turn rule also measured — a
follow-up's model is not sent what an earlier turn fetched (ADV-7) — is a harness check of its
own (`sent`), read where requests are captured and never part of the accuracy. The same four
runs under one rule: Claude 314 → 311 of 327, ReAct on Deep Agents 316 → 317 of 335, ReAct
308 → 309 of 327, Deep Agents 316 of 337 unchanged.

### Fixed: a graph whose in-RAM checkpointer holds the thread is sent the conversation once

A LangGraph graph (`create_agent`, Deep Agents' `create_deep_agent`) compiled with an
`InMemorySaver` keeps its thread in this process only, so memory's window kept the history too
and its context carried a "Recent conversation" section. But while the process lives, the
checkpointer also replays the same turns, so the model read every earlier turn twice. That
happened on 411 of Deep Agents' 1,047 requests on the further sets (about 89k tokens) and on
362 of LangGraph's. `Agent.window`'s "the window is never given twice" was not what happened.
Memory's rendered window is now left out only when the saver holds every turn of the thread
that the run store lists (`Agent.replays_itself`): the runs that wrote its checkpoints
(`Adapter.held_runs`, from the run id each checkpoint is marked with) must include each of
them (`conversation.held`). If a turn is missing, memory's window stays on as before: a
restarted worker's empty saver, or a saver another replica's turn went past. The same applies
when the saver or the run store cannot be read (a warning), and on a thread's first turn. Such
a turn reads the run store's listing of the thread (the run reads are cached per process), and
nothing more. Other frameworks' in-RAM stores are unchanged.

### Changed: every agent has a shell by default, as Claude Code and Kimi Code have their own

Claude Code and Kimi Code bring a shell of their own, run on this machine as the service's
user; the other frameworks' agents had none unless a sandbox was configured, and Deep Agents'
own host shell (`LocalShellBackend`) was refused at `h.wrap` whatever the setting. Now every
framework's own shell runs as the framework runs it, and an agent with none is given the
harness's, with nothing to write:

* **A framework's own shell is allowed** — Deep Agents' `execute` on a `LocalShellBackend`
  (alone, a `CompositeBackend`'s default, a sub-agent's, `ReAct(backend=)`) joins Claude Code's,
  Kimi Code's, LangChain's `ShellToolMiddleware` and the OpenAI SDK's local shell: on this
  machine, with no isolation, each command the run's own call (governed, announced and
  recorded, never asked), refused at `h.wrap` only where the deployment says
  `TRELLIS_HOST_EXECUTION=deny` (`host`: the `unisolated` kind and its refusal are gone).
* **LangChain's own shell is no longer asked of a person.** `ShellToolMiddleware`'s tool
  (whatever it is named) declared no side effects, so every command paused the run for an
  approval — on a real model too (Haiku: `PAUSED` before its first command). It is now
  declared a write as Deep Agents' `execute` is (`middleware.declare_files`,
  `host.shell_middleware`): announced and recorded, never asked.
* **Nor is the OpenAI SDK's own.** A `LocalShellTool`'s and a local `ShellTool`'s command
  declared nothing either and asked a person each time; it is a write that runs announced
  (`tools.convert.openai_local.through(shell=True)`). So no framework's shell waits for a
  person by default — a harness serving many users and tenants has nobody to ask —, and an
  administrator who wants one asked says so in the tool catalog (`irreversible`, or an
  `approve_when`), as for Claude Code's `Bash`.
* **An agent with none is given one** at `h.wrap` (`sandbox.code_for`, `Agent.code`): `ReAct`
  with no `backend=` as Deep Agents' own `execute`, its command run by Deep Agents' own
  `LocalShellBackend` in the run's folder (`sandbox.backend.CodeBackend`: its files stay the
  graph's state, so the lean graph and its long-task files are unchanged; described in a few
  words: `sandbox.CODE`, `CodeCard`; in its helpers too) — the library's shell from end to
  end, on Deep Agents from the first step or not. **A Deep Agents graph of your own**
  (`create_deep_agent`, with `middleware()` or without; a `ReAct` given a backend that runs no
  command) runs the library's own `execute` too: the graph lists that tool whatever its
  backend, and at `h.wrap` each of its `FilesystemMiddleware`s (its sub-agents' as well) is
  given Deep Agents' own `CompositeBackend` — its files where they were, its routes kept,
  `execute` on the run's folder (`Adapter.give_shell`, `adapters.langgraph.shelled`) — except
  where it has permissions over its files (Deep Agents refuses a shell beside them: none is
  given). LangGraph `create_agent` with `middleware()`, OpenAI Agents and function targets
  have no shell of their library's that the harness can turn on (LangChain refuses a second
  `ShellToolMiddleware` beside a developer's own; the OpenAI SDK's shell tools exist on the
  Responses API only): they get `sandbox_exec` alone (one command), a tool of the run; a
  graph built by hand finds it among `h.harness_tools()`.
* **It runs where Claude Code's and Kimi Code's do**: a working folder made for the run on this
  machine, as the service's own user, with no isolation (`sandbox.local.LocalFolders`, the
  default's provider: no Docker daemon is asked, no isolation layer needed) — made at the
  run's first command and removed with the run, its `outputs/` given to the user and the run's
  kept results files it reads there, as in any sandbox. `sandbox()` given to an agent stays
  the isolated one (Docker, else this machine's isolation layer).

What it costs a request: 93 tokens for `sandbox_exec` with its schema, 139 for ReAct's
`execute` (Deep Agents' own description of it is 304). A run that never runs a command makes
no folder. None is given `without=["code"]` (a new `without=` name, on `h.wrap` or a run: the
agent's own switch, as Claude Code's `disallowed_tools` is its shell's), where the deployment
says `TRELLIS_HOST_EXECUTION=deny`, or to an agent that brings its own (`Adapter.code`: a Deep
Agents backend that runs commands, LangChain's `shell`, an OpenAI `SandboxAgent`, code
interpreter or shell tool, a `sandbox()` among its tools; one a function adds with
`agent.tools.use` replaces the default's tool). As for every run with a tool that runs code
(Claude Code's `Bash` among them), a run with the shell is offered no
`query_result(save_as=)`: its code writes the user's files in `outputs/`.

### Fixed: what a run does in its own sandbox needs no person's approval

Deep Agents' `write_file`, `edit_file` and `delete` on the run's sandbox backend
(`ReAct(backend=sandbox())`, `create_deep_agent(**sandbox().deep_agent())`) asked a person as a
write on a disk does, so an unattended run paused on every scratch note it wrote
(`carry-01/02/05/06` on `react-sandbox`) and barely used code. A write confined to the run's own
isolated sandbox is now the run's scratch work (`middleware.in_sandbox`): governed, journaled
and recorded, announced, never asked — as its commands, `sandbox_exec` and `sandbox_write`
already were. The sandbox's network, the files it hands the user (`outputs/`) and every tool
that writes outside it keep their governance; a disk or store backend's writes still ask, and
so does a composite's route outside the sandbox.

The benchmark follows the default: `--variant main` runs with code on every adapter the harness
gives it to (`variants.codes`: a `ReAct` given a backend that runs no command among them —
`deep`, `memory-files`, `permissions`), in the run's working folder on this machine (a fake
sandbox under `--scripted`: `variants.give_code`); `sandbox` is an alias of `main`,
`main-nocode` is `main` `without={"code"}`, and `baseline` is without it too. A case that was "can't do it here (no
code execution)" is scored, where the run has code, on doing it right (`complex._done`): by the
file kept for the user, else the figure the code computes, else unverified — its refusal is
wrong there, and a wrong file or figure is never accepted; `cannot(..., done=)` is what the
scripted model says having done it, and the chart and PDF turns check their file by name.

### Fixed: a new message on a thread whose run waits for a person is told what waits

A run paused on an approval or a question leaves the conversation's line, so a new message on
the same thread (not an answer through `agent.resume`) starts a new run. Its history dropped the
call still waiting and its question, so the model did it again and paused again: a schedule set
twice (`bf2-cantdo-02` t1, after its Confirm/Cancel waited), an export asked for approval twice
(`advfile-02` t2). Such a run's context now carries one line (`conversation.WAITING`, from
`Agent.waiting_noted` in `Agent.push`, on every adapter): each paused run of the agent, user and
thread, by its record's question and the call it holds back, and that the new message is not the
answer. The message still is no answer, and the paused run still waits; nothing is added when
nothing waits, and such a turn makes no more run-store calls than before: the thread's paused
runs are listed only for a conversation a turn of which paused in this process
(`Agent.waiting_in`, forgotten once none waits). A run paused in another process is not said.

### Fixed: a write's earlier result is no value to fetch again

A tool that writes (`side_effects="write"` or `"irreversible"`) was live by default like any
other, so its result in a later turn was marked "[out of date: call export_stock_report again
for the current value]", and the run's record and context said the same. On ReAct with Deep
Agents' backend the next turn ("What's in that file?") exported the report again "to check for
current counts" instead of answering from the file it had just opened, and the run waited for
approval of a write nobody asked for (`advfile-02`; plain ReAct did the same the day before). A
write's result is the record of what it did: `tools.base.max_age` gives it no age, so it is
never marked, recorded or noted as out of date — unless the tool declares an age itself
(`max_age=`, `freshness="live"`). Read tools are unchanged, and nothing is added to any request.

The benchmark now reads a runner-up named "the next best" and a figure "set aside" as set
against the answer, a table under a heading that says its rows missed ("Four stores missed:")
and a quoted range of ids (""S01" to "S40"") as naming no member, a small figure said with its
unit ("£40", "25%") as cited, "in proportion to Q3 sales" as the proportional plan, "no files on
record ... nothing to show" as saying a report is not there, and "no tool that can publish it.
Below is the chart as SVG code" as a refusal with its reason and an offer. The answers these
patterns stand for still fail when they give the wrong figure, member or plan.

### Fixed: a Kimi that connected to the harness's tools but never listed them is not prompted

In the accuracy run, one Kimi Code conversation in the middle of a run (`long-chain-04`; the
ones before and after had their tools) answered that the run's tools were "not in my tool list
for this session". The wait before the first prompt counted any request carrying the server's
token as Kimi having the tools; Kimi connects (`initialize`) and then lists them, and when the
listing fails it opens the session without that server and says nothing over ACP. The harness's
server now counts a client as having its tools only once it was given their listing
(`Tools.reached`, behind `Served.reached`), so such a Kimi is started again and, when the next
one has no tools either, the run fails saying why. A session that listed them as it opened (the
usual case) waits no longer than before.

The benchmark no longer scores a store named as inside the fences as claimed an outlier
(`stats-05`: "S05 sits just inside the upper fence"), nor an earlier figure named as what the
answer is less or more than as the answer (`conversation-02`: "£10,076 less than July's
£356,561.76"); one listed as an outlier, or given as the answer, still fails.
### Fixed: a stall on a failing call keeps the other tools, and a query of a kept table succeeded

`ReAct`'s stall guard (the same call made three times in a row) held back every tool for the
one answer after it. Two bin scans that timed out and a third attempt left the stock the model
could read in one call unread (`advdata-09`). Now a call that failed each time it was made (a
source down, a scan timing out) is held back alone at its first stall: the model is told not to
call it again and may get what it needs from another tool, else answer
(`middleware.STALLED_ELSEWHERE`). A stall on a call that answered, a second stall, or a run whose
answer is a schema ends with one answer offered no tool, as before; calling the held-back tool
anyway stops the run. Runs that never stall are sent exactly what they were.

`read_file` and `query_result` are answered by the harness, past the tool hooks, so the run
record written to memory gave their results no status: the memory service's evidence read
"1 of 2 calls succeeded" under every turn that queried a kept table, and the model then said it
had not verified figures it had computed exactly (`advscen-02`, `advscen-03`). Their results now
say `ok`, or `error` for an answer that is one.

A new schedule's confirmation answered with a plain approve (an approvals client, a reviewer) is
Confirm, and a reject Cancel; an approve was read as the user's own words "true", and nothing was
scheduled.

The benchmark reads a change said as a move ("110 → 135", "the drop from 14 to 4"), another
source's figure said not to be the one to use, the rest of a set said to have missed, a figure
said to come from no tool, a stage named by its rule (R2), and a case's own small figures as
cited. Three exports a run saves are scored by the file it kept (`advfile-01`, `bf1-cantdo-01`,
`bf2-mixed-04`), and `bf2-cantdo-02` confirms the schedule it asks for.

### Fixed: a file the user asks for, and why not where none can be made

"Export the top 20 SKUs as Excel" was answered "I can't create an Excel file" on ReAct, ReAct on
Deep Agents and Deep Agents, with `query_result(save_as=)` there. A kept result's note said
only "never offer it to them as a file"; where the run saves it now says `save_as` saves a file
the user can (`results.PRIVATE_SAVING`, the same length). Deep Agents' `execute` on its default
backend, which runs no command, counted as a tool that runs code: `save_as` was taken away and
the note said the result was a file in a sandbox there was not. A file written in Deep Agents'
scratch space now says what gives the user a file in this run: `save_as`, its code, or no tool,
which the model is to say. A turn that replays an earlier live result past its age now says
which tools' results are out of date on every adapter, as `ReAct`'s replay does (`freshness-03`:
0 of 7 runs fetched the stock again, `ReAct` 6 of 6): in the latest question where the harness
changes the model's requests (LangGraph, Deep Agents, with or without `middleware()`), in the
run's context elsewhere (OpenAI Agents, Claude, Kimi, a graph built by hand). A call a graph's
tool node ran had no fetch time recorded, so no later turn could tell it was out of date.
A `create_agent` or Deep Agents graph without `middleware()` keeps its tables and is offered
`read_file` and `query_result` once a result is held, nothing before.

The benchmark scores a `cannot` turn whose answer names a file the run kept by that file
(cantdo-01: every category in the chart; cantdo-03: every one of the 20 SKUs in the workbook);
a kept file no case checks is unverified, not made up. `query_result`, answered past the tool
hooks, is now among the run's tools used, so a CLI's query (Kimi's, whose requests are not
captured) is scored on its figure. The scorer reads a decimal comma ("53,45 %"), bold figures
in a flag, a change said as "7 fewer", and an earlier figure named "for comparison"; a figure
set against the answer's (a runner-up, another source's); a field name with an underscore; bold
text in a `has` probe. A CLI's write paused for a person ends a `cannot` turn rightly; a
revocation remembered or asked about handles the `asks` probe; the carry cases run on `ReAct`
variants with a backend only (`adapter:variant` in `Case.adapters`), the malformed-call and
loop cases on the scripted model only (`Case.scripted`), and `fits` on adapters whose window
the harness keeps.

### Fixed: OpenAI Agents, Claude and Kimi with memory on are told which earlier results are out of date

With memory on, an OpenAI Agents run's session replayed an earlier live result marked out of
date, but the line naming those tools (`snapshots.note`) never reached the model
(`freshness-03`: it answered from the old stock), nor Claude's or Kimi's model. The note was
read from the run store, which kept a turn's transcript only with memory off. An OpenAI run
now reads it from memory's thread, in the one read its session makes (`bridges.session.thread`,
kept for the attempt: `Runtime.thread_read`); every other adapter reads the transcripts this
process keeps, now with memory on too (`Agent.recorded_run`). The note is sent once, with the
question; a turn makes as many reads of memory's thread as before (OpenAI 1, the others 0); a
turn with nothing out of date is sent nothing more, and `ReAct`'s replayed window is noted as
before. A turn served by another process than the one before it is not told (as with memory
off).

A tool's freshness is looked up in one place (`snapshots.declared_max_age`): the run's toolbox,
its framework's own tools, then the tools its model requests bind themselves (a graph built by
hand binding the harness's tools, `Runtime.bound`). Such a tool's call now records its age in
the run record, and a replay of it is marked out of date by the run record's age where the run
cannot say (`snapshots.out_of_date`), not only by the request's mark.

### Fixed: schedules at their edges

"In 2 hours" is two real hours across a clock change, and a delay before now or past a year
is said back (it fired next year, or early). An end before a schedule's first run is said
back instead of a schedule that never runs. A time of day the autumn change repeats fires
once in `LocalRuns`, as in agent-runs. A pick among schedules the user's words fit (`ids`)
whose schedule went before the run resumed is never applied to another: with several left
the user is asked again, with one the pick is said to be gone. A fired run nobody answered, ended
`TIMEOUT` by the store, counts as a failed run in a row (`TRELLIS_SCHEDULE_PAUSE_AFTER_
FAILURES`): the next run counts it, and the one that pauses the schedule says so in the chat.

### Changed: a new schedule is confirmed in one question, and its runs never wait for nobody

A schedule could pause twice before it was made: "you already have one like it" and then
"its runs will call send_report". Now every open detail is one question: the time, days, zone,
condition or end the model assumed (`schedule_task(inferred=)`; with no time said it uses the
default and says so), the schedule it judged alike, the writes to allow, and what an
unattended run does with a step nobody approved. Confirm takes the recommended answers; a
schedule said in full is made with no question. The options `ALLOW` and `EACH_TIME` are gone
(the form's `allow` field). A fired run now skips a call nobody approved and says so in its
reply (`trellis_unapproved: skip`, the default for new schedules), or, set to wait, waits a day
for the user (`runtime.UNANSWERED`, the interrupt's `deadline`) and then ends `TIMEOUT`.
`LocalRuns` times out or escalates a paused run past its interrupt's deadline, as agent-runs'
ticker does. Schedules made before keep waiting, as they did.

### Changed: one question format for every adapter, and an unattended run never waits on a question

`ask_user` and Claude's and Kimi's own `AskUserQuestion` ask the person the same way
(`tools.ask.ask_fields`): one question a choice of its options, each with its description,
the recommended one first and marked with why; several questions one form; the `ask_user`
component, the control `ui` names and a plain-text fallback for plain chat; an answer in words
always taken. Each question names who asked in its payload (`source`: the run's agent and the
tool). Claude's several questions in one call were asked one pause after another; now they are
one pause, answered in Claude's own shape. Kimi's form of one question kept no option
descriptions; now it does, and a form of several is `ask_user`'s form (its fields named by
question).

A run nobody is known to read (not a chat front end's, or fired by a schedule) offers Claude no
`AskUserQuestion` (the SDK's own `disallowed_tools`; a conversation's kept process is started
anew), Kimi's question is declined in Kimi's own words, and neither gets the note on when to
ask (`agent.ASKING`); a run a person reads asks as before.

LangChain's `HumanInTheLoopMiddleware` and Deep Agents' `interrupt_on` approvals are asked in
the library's own words: each call's `description`, the plan (`todos`, also in the payload) and
the decisions the request takes; they said only "Approve email?". Claude Code's permission prompts carry the CLI's own `title` and
`description` instead of "Claude Code asks before it runs this call.", which stays for a CLI
that sends neither.

### Changed: Kimi needs ripgrep where it runs, checked before it starts

Kimi's `Glob` runs ripgrep (`rg`); without it, Kimi Code downloaded it from its own CDN at the
first `Glob`, or that call failed. A run whose Kimi has no `rg` on its `PATH` now ends at once,
saying what to install (`apt-get install -y ripgrep`, `brew install ripgrep`; a Docker image's
line in [docs/frameworks/kimi.md](docs/frameworks/kimi.md)), and Kimi is not started.

### Added: a run waiting on a person is listed, and agent-runs' floor is the harness's too

`list_schedules` says what a schedule's last run is `waiting` for, while it waits on a
person's answer; `LocalRuns`, as agent-runs, starts no run for a tick while the last one is
queued, running or waiting (it started one per tick). The shortest repeat the tools hold to
is the longer of `TRELLIS_SCHEDULE_MIN_INTERVAL` and agent-runs' own floor, read from its
`GET /v1/schedules/policy` at most once a minute per tenant, so the harness never takes a
schedule the service refuses.

### Changed: the 90-day question is the model's, and a fired run's outcome is told

A schedule unchanged for its days paused its run on a fixed question ("Still need this?",
Keep or Cancel) and did no task until answered. Now the schedule is paused and that run does
its task and ends by asking, in its model's words and the user's language, whether they still
need it; the user keeps it in chat (it resumes, renewed) or cancels it. A run that asked
nothing leaves it on, to ask again. A fired run's outcome — its result when delivered, its
failure, the pause it caused, its wait for an approval — goes to the user's channels
(`Harness.notify`), once each.

### Changed: the model judges a schedule like one the user has

A word-overlap rule of code (`ALIKE`, 0.8, and an identifier in common) decided which of the
user's schedules a new one was like, and asked. The model now judges it, from
`list_schedules`, and passes that schedule's id as `schedule_task(alike=)`: the user is asked
with the same buttons (update it, recommended; keep both; cancel). Code keeps only the exact
duplicate: the very same task, time, zone, once and condition figures are "Already set".

### Added: a schedule's end date, and every limit said with its number

`schedule_task(end_at=)` and `update_schedule(end_at=)`: the user's last day in their zone
("until 31 December", "for 3 weeks"), or an exact time; `''` removes it, a past one is said
back, and `list_schedules` says when it `ends`. agent-runs keeps it (`ScheduleSpec.end_at`),
and so does `LocalRuns`: nothing fires at or after it. agent-runs' own limits reach the user
as the harness's do, which limit and its number ("Your organisation has 50 of 50
schedules..."; "That runs every 30 minutes, more often than every 1 hour..."; the day's runs
used up), never an error code.

### Changed: schedule limits are the handoff's, and every one is a setting

The defaults change for deployments that set none: at most one run an hour (was every 5
minutes) and 5 schedules a user per agent (was 20). Set `TRELLIS_SCHEDULE_MIN_INTERVAL=300`
and `TRELLIS_SCHEDULE_MAX_PER_USER=20` to keep the old ones. New settings, each also a
`ScheduleLimits` field of `Harness(schedule_limits=)` per user: `TRELLIS_SCHEDULE_RUN_TIMEOUT`
(600 s) and `TRELLIS_SCHEDULE_RUN_MAX_TOOL_CALLS` (30) bound each fired run (an agent's own
lower limits stay), `TRELLIS_SCHEDULE_PAUSE_AFTER_FAILURES` (3, was fixed) and
`TRELLIS_SCHEDULE_EXPIRE_DAYS` (90, was fixed). Schedules made before keep the run limits they
were made with.

### Added: one notification interface, the chat its first channel

`Harness(channels=)` and `await h.notify(Notification(...))` (`trellis.harness.notifications`):
a fired run's result, a failure, a schedule paused or a run waiting for approval goes to the
user's channels, at most once per channel for its tenant and stable `key` (a retry or a resumed
run sends nothing again; a channel that failed is tried again by the next call). Which channels
a user gets is the company's code, `Harness(user_channels=async (user, tenant, notification) ->
names | None)`, per user and per kind; with none, or `None`, or a hook that fails (logged), the
chat only; a name the harness has no channel of is logged and skipped.
The chat's channel (`ChatChannel`, the default) delivers through the run the notification is
about, which the thread stream already delivers: nothing is said twice. Email, Slack and Teams
plug in as channels; schedules and runs do not call `notify` yet.
### Benchmark: the scheduling set asks what users ask about schedules

`benchmark/cost/schedules.py` has 140 chats (76 before, each kept as it was): why a schedule
fails, how often, when it last ran, why it is paused or quiet, from runs that went before the
chat as the harness records them; change and delete; end dates; limits said plainly; hard
wording and calendar edges on a clock set to the day (the year's end, a leap day, DST weeks);
and questions whose answers are facts of this harness. Cases waiting on a feature (`report` in
`update_schedule`, `end_at`, the organisation's schedule limit) are listed in `PENDING` and
reported apart.

### Fixed: a graph that binds the harness's tools itself is told their results are out of date

A graph built by hand that binds the harness's tools itself (converted, as the LangGraph guide
shows) had none of its earlier live results marked out of date: the tools are in neither the
run's toolbox nor the graph's own tool list, so their freshness was not known, and a later turn
answered from an earlier turn's stock (seen live on the `graph` adapter, `freshness-01` and
`freshness-03`). The tool's definition is now read from the request, as the narrowing already
does for a call.

### Fixed: a turn sent again behind a slow one is no longer lost

When a turn's transcript write was slow, the next turn sent it again before its own, but under
the next turn's memory scope with the first turn's retry key. The memory service refused the
key reused with another payload, and the earlier turn was lost (seen under load). Each turn is
now sent again under its own run's scope, exactly as first sent.

### Fixed: why a schedule's last run failed is said from its own record

`list_schedules` said a schedule failed in a row but not why unless the memory service had the
run's turn. It now says `last_run_error`, the error the run store keeps for the last run (the
record it already read to say what a run waits on), so "why did my report fail?" is answered
with memory off too.

### Fixed: a saved file promises a download link only where an app shows one

`query_result(save_as=)` told the model "the chat shows its download link" on every surface,
and the model repeated it on A2A, MCP, fired runs and the API, where no link is shown. It now
says so only in a run with a front end (AG-UI, which shows the run's files); elsewhere it says
the file is kept with this run.

### Fixed: a paged tool past 200 pages keeps the cursor of the rest

A `paged=True` tool fetched to its 200-page cap said `more_pages` but dropped the next cursor,
so the model was told there was more and could not ask for it. The result now keeps it as
`next_cursor`, and a call with it runs from there. The cap is unchanged.

### Fixed: a failed run says why in the chat

A run that failed wrote its turn with status `ERROR` and no reason, so "why did my report
fail?" had no answer in the chat. Its record now keeps the error's message (its first 300
characters, `ERROR_SAID`), which the memory service's steps list says, as any "why" is
answered: a fired run's failure among them.

### Added: how a condition reports, and what a schedule keeps of its runs

`schedule_task` takes `report` for a condition: `until_clears` (the default, as before),
`every_time` (each run it holds) or `once` (the first time it holds, then the schedule ends).
`list_schedules` says, where there is one, a schedule's last run in its zone, its failed runs
in a row, why agent-runs could not fire it, and for a condition whether it was reported. It says
why a paused one is paused (`paused_because`: its runs failed in a row, its one run failed,
the user paused it, or it waits to be kept). `update_schedule` takes `report` too ("tell me
every time instead"). A time too frequent is refused in words ("That runs every 2 minutes,
more often than every 5 minutes..."), never by its cron.

### Fixed: a fired run's zone, a failed one-time run, and `in_minutes` seconds

A fired run was told the day and hour in UTC: it is now told them in its schedule's zone
(`trellis_zone`, stored at creation and on a zone change). A one-time schedule whose run failed
was deleted without a word: it is now paused, and the run's error says so. `in_minutes` with
seconds left over (`1.5`) made a cron for a minute already gone, which fired a year later: it
now rounds up to the next whole minute.

### Changed: the schedule tool says its rules as facts from the settings

`schedule_task`'s description ordered "No time said: 9:00" and "One schedule a request", and
left out what the deployment allows. It now says, from the run's settings: the time a schedule
runs at when the user names none (`TRELLIS_SCHEDULE_DEFAULT_TIME`, new, default 09:00), and
that the model says the time it used; the shortest repeat in force; that one schedule can run
at several times or days; that a condition is reported when it holds, then not again until it
has stopped holding; and that the user is told days and times, never a cron. `when` names
`L` for the last day of a month (models wrote days 28-30).

### Fixed: a schedule question takes any time the user gives, not only its suggestions

When `schedule_task` offered choices, an answer that was none of them ("Tuesdays at 7 pm")
failed the call (`int(picked)`). The question now carries an answer schema the app renders from
the user's own settings (`schedules.WHEN_ANSWER`: how often, the days, the time, a date, when
it ends); an answer that is none of the suggestions, in words or those fields, goes back to the
model as the user's own (`OWN_ANSWER`), and the model makes the schedule it says.

### Changed: Kimi's own schedule tools are not offered to its model

Kimi's `CronCreate`, `CronList` and `CronDelete` were refused when called
(`KIMI_DISABLE_CRON`: a schedule Kimi made would never fire) but still listed to its model, so
it could reach for them and read "Cron scheduling is disabled". The harness now sets Kimi's own
`[tools] disabled` for them in the user's copy of the team's `config.toml`
(`acp.cron_hidden`): the model is offered the harness's `schedule_task` alone. A team's own
`[tools]` is kept as it is.

### Changed: a schedule is said by its next runs, never its cron

What the model is told it scheduled, what `list_schedules` and `update_schedule` return, and
the labels of the buttons a user picks a schedule with said its cron (`'0 9 * * 1' (UTC)`) and
its next run as a UTC timestamp, so a 09:00 Berlin schedule read `08:00:00+00:00`. They now say
its next two runs as dates in its zone (`next Mon 24 Nov, 09:00, then Mon 1 Dec, 09:00
(Europe/Berlin)`; a one-time schedule its one run, the year when it is not this one). The cron
is kept inside (`schedules.runs_said`); `list_schedules` returns `runs` for `when` and `next`.

### Changed: an OpenAI `SandboxAgent`'s shell runs unasked, as every framework's shell does

A `SandboxAgent`'s `exec_command` and `write_stdin` asked a person as any write, while Claude
Code's and Kimi Code's `Bash`, Deep Agents' `execute` and the harness's `sandbox_exec` run in
the run's sandbox unasked and announced. On the skills benchmark the OpenAI agent's chats
waited on a person to `cat` a skill file (5 of 30 cases right). They now run as the others do:
announced, recorded, unasked — a command that reads and one that writes alike; on a host
`TRELLIS_HOST_EXECUTION=deny` still refuses the SDK's local sandbox. A risk the catalog declares
still asks as it says, for this shell and for every tool announced this way (Deep Agents'
`execute`, `sandbox_exec`, a framework's own write) where it is not the tool's own risk (which
the harness publishes to the catalog itself): `irreversible` at every call (held at the SDK's
own gate, its approved call continuing the paused run), and so does an `approve_when`. Only the
SDK's own `Shell` capability's tools are the sandbox shell, and the mark survives the harness's
copies of the tool. `apply_patch` asks as a write, as `Write` does.

### Fixed: two runs started at once on one machine never get one uid

The isolation layer claimed a run's uid, its workspace and its tenant's uid range by `mkdir`.
uutils' `mkdir` (`/bin/mkdir` on Ubuntu 26.04) is not exclusive: it checks that the folder is
not there and takes the error of a call that made it first for success, so two runs started at
once could both get one uid — able to signal each other's processes — and each start killed the
other's ("the processes of uid ... do not end"). A claim is now a file made only if it is not
there (the shell's own `set -C`) in that folder.

### Fixed: a conversation's transcript is no longer refused by the memory service

A sub-agent's question (stored as the agent's message, below) went as visible chat, which the
service refuses: the whole turn's transcript was lost. It is now an internal message, which a
window leaves out. A background task's notification kept its metadata four levels deep where
the service allows two, and was refused the same way: it is kept as its JSON text (one stored
before still reads).

### Fixed: a conversation's turns are stored in the order they were said

A turn whose transcript write took longer than the run waits (memory slow or overloaded) was
queued, and the conversation's next turn, written at once, reached memory before it: memory
keeps a conversation's messages in the order they arrive, so the window replayed them out of
order. A turn is written at once only when no earlier turn of its conversation is still on its
way; otherwise its queued write sends those earlier turns first, each under its own key (memory
stores a message once), then its own: whichever write lands first, the conversation is in
order, and no write waits for another (a first design that waited held the write queue's
workers under load, and turns were lost when the process stopped).

### Fixed: a run served under load is no longer ended for a missed heartbeat

A run a server keeps in its own process is held by a heartbeat every 20 s for a 60 s hold. Each
heartbeat waited for the store and then for the conversation's line read before the next could
start, so under load (a slow agent-runs, a slow line read) they fell behind until the hold
lapsed and agent-runs ended a run that was still working (`holder_lost`). Heartbeats now keep
their time: one not answered within 20 s is given up, the line is read in a task of its own,
and a failure of any kind is logged without stopping them.

### Fixed: a brief agent-runs outage no longer loses a run's events

An append of events agent-runs could not be reached for was dropped once its client's own
retries (about two seconds) were spent, so a restart lost the events of every run in flight.
It is now tried again, in order, for up to a minute, then dropped with one warning as before.
A tool call's record is kept in the run's journal until it lands (`Journal.unrecorded`), so a
process killed after the call, its record still queued, leaves it to the next attempt, which
sends it again (the service stores it once); and the progress save carries the events not in the log
yet: agent-runs keeps them in the checkpoint's transaction (its heartbeat's `events`), so a
worker killed right after a step leaves the step and the events that show it, or neither. An
agent-runs from before that refuses them once; progress is then saved alone, as before.

### Fixed: a run a dead worker left keeps what that worker's model calls spent

A queued run whose worker died and another finished reported, in `RUN_FINISHED`'s `spent`
(and so in its record), only what its journal held at its last progress save: the model
replies the dead worker was charged for after it — those followed by calls that only read,
saved at most every 20 s — were lost (the accuracy benchmark's restart case, `long-flow-04`:
32,978 tokens reported against 40,723 metered). Each reply accounted on a worker's run now
saves what the run has spent at once, on a heartbeat: one small segment of the spending after
the journal's segments, which the next spending save replaces (`Journal.save_spending`) — a
checkpoint of segments alone, as agent-runs keeps one, and as a worker of an earlier release
reads it. One save under way at a time; a call that only reads waits, before it runs, for the
one save that carries the replies accounted before it (not for later ones, and not at all
when a save already carried them). The attempt's pause, end or hand-back is written only after
the spending save under way is answered, and none starts after it, so a late heartbeat cannot
put back an earlier attempt's checkpoint; a failed spending save is a warning once per run, and
one that finds the lease lost stops the run's next model call or read. Each save uploads one
small segment; one a later save replaced is deleted by agent-runs' payload sweep 24 h after it
was written. A
model call still under way when the worker died is not counted (its reply never came).
### Added: `h.harness_tools()`: the harness's own tools for a graph you build

A graph whose model binds its tools when it is built (a hand-built `StateGraph`, a
`create_agent` graph without `middleware()`) never had `ask_user` and had the schedule tools
only by asking for them (`h.schedule_tools()`): in the accuracy run such a graph asked in its
reply and never made a schedule. `await h.harness_tools()` gives it, as LangChain tools for its
`ToolNode` and `model.bind_tools`, what every other target is offered by itself: the MCP tools
the virtual key allows, the memory tools, the schedule tools and `ask_user` — the same tools,
not copies. Each call is the run's that makes it: governed, journaled and recorded;
`ask_user` pauses the run and its answer is the call's result; a part the run is without
answers that it is off in this run; outside a run a call is refused. A schedule tool called in
a run a schedule fired now answers that it is not for that run (every other target is offered
none there). A `create_agent` graph is offered them in the run's words at each model call
(`schedule_task` saying the hour in the user's zone, `ask_user` naming the app's own controls).
The benchmark's `graph` adapter binds them as the docs say: asking 59 to 71 of 80, schedules
20 to 57 of 61, skills 28 to 29 of 30
([frameworks/langgraph.md](docs/frameworks/langgraph.md#the-harnesss-tools-on-a-graph-you-build)).
### Fixed: a sub-agent's question is no longer kept as the person's own words

A child run's question (a `subagents=` call, a nested `run()`, a framework's own sub-agent or
async task) is what the agent above it wrote. It was written to the memory service as the
person's message, in their conversation: the service formed their memories from it (a planner's
"Research only; never reorder" became the user's standing rule, steering every later run of
theirs) and the conversation's window replayed it as a turn of theirs. It is now kept as an
agent's message (the service's `AGENT` role, `Said.delegated`): in the transcript, never the
person's words, and no window replays it. The person's own question stays theirs.

### Fixed: a harness served from another thread closes from the main one

A harness whose agents serve AG-UI or A2A from uvicorn in a thread does its background
writes on that thread's event loop. `h.aclose()` from the main loop then failed with a
`RuntimeError` ("attached to a different loop"), and when uvicorn was told to exit first,
with that loop's `CancelledError`. The writes are now drained and their workers stopped on
their own loop while it runs; a loop that has ended stopped them already. Only a close that
is itself cancelled says so (`examples/05_features/serve_agui_and_a2a.py`,
`examples/02_way1_react/subagents.py` against the real services).
### Fixed: an answer in words to an agent's question reaches its model, on every adapter

An answer to a question with options was refused unless it was an option's exact value:
answering Kimi Code's own `AskUserQuestion` (options `SUP-04 (Lyon Mills)`, `SUP-07 (Prato
Knit)`) with "SUP-04" failed `resume` with `the answer 'SUP-04' is not one of the options`,
and the run stayed paused; in the asking benchmark seven Kimi cases ended there. One rule now
holds for every answer, on every surface (`agent.resume`, AG-UI, A2A: `Agent._resolution`,
and a queued run's worker through `Question.answer`) and every adapter: an option handed back
— its value or label, case and spacing aside — is that option
(`trellis.runs.answers.meant`, which agent-runs checks with too); any other answer is never
refused and never guessed into an option ("SUP-04", "not SUP-04", "the second one" are the
model's to read). `ask_user` took words already. Kimi's question now takes them
(`expects` a string, or a form's object or words): its question is dismissed and Kimi told
`The user answered your question "…" with: …` in the resumed turn (`adapters.acp.ANSWERED`).
Claude's `AskUserQuestion` reads the words as its answer, as before. An approval's choice
handed back by its label (`"Allow for this conversation"`) is that choice. Needs agent-runs'
SDK with `answers.meant`.

### Fixed: when to ask reaches the model wherever it has a question tool, memory or none

The note on when and how to ask (`agent.ASKING`) came only with a memory context: a run with
memory off (or unreachable) never told its model when to ask, though it had `ask_user` or its
own `AskUserQuestion`. `Agent.push` now adds it, after the context, to every run whose model
has a question tool (`Agent.offers_a_question`: `ask_user` among its tools, or the
framework's own, `Adapter.asks`), through the same context every adapter already takes its
memory context in — and only when the memory context did not say it already, so it is said
once.

### Fixed: the asking benchmark scores Kimi's own question as its question tool

`benchmark/cost/asking.py` scored a question Kimi asked with its own `AskUserQuestion`
"asked via ask, not ask_user", though `ASKING` names that tool as the model's question tool
and Claude's same tool counted (it is asked as `ask_user`). A question an agent asks with its
own tool now counts as asked with its question tool, its shape checked as that tool shows it
(options, several picks, a form, the option labelled "(Recommended)").

### Fixed: a Kimi that never reached the harness's tools no longer answers without them

In the accuracy run, a Kimi Code session now and then opened without its connection to the
harness's MCP server: its model was offered none of the run's tools, searched the machine with
its own shell, and answered wrong as if the data did not exist. The harness's server now says
when Kimi reached it (`Served.reached`), and an agent that connects to its MCP servers as a
session opens (`Profile.connects`, Kimi's) has 10 seconds after that to have done so
(`CONNECT_SECONDS`). One that did not is started again, said on the run as an `acp_tools`
warning; when the next one does not connect either the run fails saying why
(`CONNECT_TRIES`). An ACP agent that connects only at its first call is not held to it.

### Fixed: a run's end no longer scans every run the in-process store keeps

Ending a run asks the store for its open children, once for each open status. `LocalRuns`
answered by scanning every run it keeps (up to `keep_finished`), so each run paid two full
scans at its end, and more the longer a process ran. It now keeps each parent's children in
an index of their own: `iterate(parent_run_id=)` reads only those, and a child the store
forgets leaves the index. On the overhead benchmark this branch is again level with or faster
than the release before it (a run with one tool call about 8% faster, a stream about 20%, a
run that starts a child about 15%).

### Fixed: Claude Agent SDK plan mode holds until a person approves the plan

A run with `permission_mode="plan"` (the options', or a run's `framework_options`) looked
things up, then closed an account and notified the customer without ever presenting a plan.
The harness's `PreToolUse` hook answers `allow` for every harness tool (the bridge decides
it), and the hook's word is final for the CLI: its own plan mode never saw those calls.
The hook now holds plan mode itself: until a person approves the plan Claude presents
(`ExitPlanMode`) only a call that reads runs (governance's
risk, as `PlanMode` for `ReAct`; a shell command that only reads) or Claude's write of its
plan in its plans folder. Any other — a harness tool that writes, `Write`, `Edit`, a command
that changes something, a hand-over to another harness agent — is refused, Claude reading
why, and recorded as a rejected call. The approval is kept in the run's journal
(`Journal.plan_approved`), so a resume on any worker goes on governed as ever. A run that
set plan mode and relied on its writes running sees them refused until the plan is approved.

Checked against the real CLI with Haiku, three more holes are closed. The CLI presents its
plan unasked when an SDK drives it, so the hook asks the person itself — always, whatever the
tool catalog says of `ExitPlanMode` (it only reads, so the catalog's word on it would have let
every later plan through). In plan mode the CLI asks about every harness tool after the hook
allowed it; `can_use_tool` now lets a harness tool through (the hook decided it, the bridge
governs its call), so a lookup no longer waits for a person. Resumed, the CLI presents the
plan again, worded again and under another id: the plans a run presented are kept in its
journal (`Journal.plans`), and a person's approval of any of them ends plan mode.

### Fixed: the same AG-UI `runId` sent twice at once opens one run

`POST /agui/run` claimed a caller's `runId` only after asking the run store whether it was
new, so two requests with the same `runId` arriving together both passed the check; against
agent-runs, which answers a second start of a `run_id` with the run, both were answered 200
and the run was attempted twice. The `runId` is now claimed before the store is asked: the
second request is a 422.

### Changed: the in-process run store follows the contracts' rules (`LocalRuns`)

Built on trellis-contracts' unreleased `main` (0.8.0 to be) and the agent-runs SDK beside it;
each rule below was a copy in `runs.py` and is now read from the contracts.

* **A schedule fired in process queues the run agent-runs queues** (`Schedule.run_start`).
  Three things change on such a run's record: `user_id` is `None`, where it was
  `on_behalf_of` (the run still acts for `on_behalf_of`: `Runtime.user`, its memory and its
  files are that person's, as on agent-runs); it carries the fire's `idempotency_key`
  (`<schedule_id>@<fire_time in UTC>`, the key `FireResult.idempotency_key` already gave);
  and its `metadata` gains `schedule_name`, `fire_time` (UTC) and `created_by` beside
  `schedule_id`. Code that read `record.user_id` of a scheduled run reads
  `record.on_behalf_of`.
* **A run moves as `RunRecord.moved` moves it**, the rule agent-runs follows. A status never
  becomes itself: a repeated `finish` to the status the run already ended in is a
  `ConflictError` (`a SUCCESS run cannot become SUCCESS`) and changes nothing, where
  `LocalRuns` took it and wrote the second output over the first. The pipeline already reads
  such a refusal back and goes on with the run as recorded. A checkpoint an attempt saves (a
  heartbeat's, a release's) is kept without a move. The refusal's message is the contracts'
  (`run <id>: a <STATUS> run cannot become <STATUS>`).
* `is_pause_signal` is imported from `trellis.contracts`.
* Nothing to change for the dependencies' other changes: the harness emits an `error` only
  on `RUN_ERROR` and a failed `RUN_FINISHED`, its deadlines are timezone-aware, and it reads
  no stored record itself (the SDK reads agent-runs' with `RunRecord.read` and
  `Schedule.read`). `agent.resume(..., remember="always")` on an interrupt with no tool call
  is refused (`ConfigurationError`: `only an approval of a tool call is remembered beyond its
  call`), as `remember="run"` was, by the SDK's `answer_problem`.

### Fixed: a run's children end with it, each on its own

* **Children:** every place a run ends — answered, failed, out of time, cancelled, its hold
  lost — ends its children through one cascade (`children.end_children`). A child whose
  ending fails (the run store's error, a Deep Agents server that fails its cancel) is said in
  the log and no longer leaves the run's other children working; the first such error is
  raised once every child was tried; a cancel (`agent.cancel`, a cancelled resume) and a run's
  own end only log it. A child the store ended first, or another worker holds, is left to
  whoever ended or holds it, its own children too. What this process keeps for a child (its
  background task, its live session's background subagent, its Deep Agents task) stops
  whether or not the store took the child's end, and through the keepers of the child's own
  agent; what the adapter keeps for a run stops even when the store cannot list its children.
* **A paused child of a failed run** ends: cancelled with the parent's error message (a paused
  run cannot fail), where it was left waiting for an answer that went nowhere. A child that
  fails with its parent's error is never put back on the queue for a retry.
* **A run whose caller went away** (a closed stream) leaves the children it queued for a
  worker to work; only a cancel ends those. A run's end lists only its open children.
* **Sub-agents:** an ACP agent wrapped as a tool (`tools=[h.wrap(ACPAgent(...))]`) is `write`
  unless `side_effects=` says otherwise: it runs its own tools in its own process. It was
  `read` when the harness tools it declared only read. An adapter says whether its framework
  has tools of its own (`Adapter.own_tools`); one that does not say is taken to have them.
* **Cancel:** a run stopped for a reason (`agent.cancel(reason=)`, a newer message) ends with
  that reason on its `RUN_FINISHED` event when its framework's session then reports a cancel
  of its own; the session's wording replaced it.

### Changed: one owner each for stopping, children and helpers (no behaviour change)

* Stopping an attempt and reading "the run store ended it" live in `stopping.py`; the
  adapters' six copies of opening and closing an attempt's helpers are
  `bridges.helpers.helping()`; what an adapter may leave undefined has its default in
  `adapters.base.Keeps`.
* The unit suite holds three budgets at what the source has today: the highest and mean
  function complexity, duplicate blocks, and packages that import each other
  (`tests/unit/test_complexity_budget.py`, `test_duplication_budget.py`,
  `test_import_budget.py`).

### Fixed: security audit — scope, approvals and what reaches the service's own files

* **AG-UI:** the data a paused run's question carries (`GET .../runs/{run_id}/artifacts/{id}`)
  is its run's user's only, as the run's events and files are; a client `runId` the run store
  already has (another replica's run, one this replica's buffers forgot) is refused (`422`),
  never attempted again under the caller's name.
* **Approvals:** a question a rule assigned to someone else (a `before_tool` hook's
  `Ask(assignee="role:finance")`) is theirs, answered through the inbox (`agent.resume`): the
  run's own user answering it over AG-UI is `409`, over A2A the task keeps waiting.
* **Claude Code:** a run's own `framework_options` cannot set the CLI's flags (`extra_args`) or
  its `settings` (they carry its permission mode and rules: the deployment's, as
  `permission_mode` and `allowed_tools` are); a run's own `can_use_tool` may refuse a call,
  never approve it for the user.
* **Files:** a link in a framework's `outputs/` is never followed into the file store (it could
  lead to any file the service may read); an Excel file is read into at most
  `stored.MAX_CELLS` cells (a few kilobytes could say millions).
* **Kimi Code:** a sandboxed run's Kimi is configured to ask about `FetchURL`, `WebSearch` and
  `Skill` as any run's is (it fetched from this machine's network unasked); `Glob`, `Grep` and
  `ReadMediaFile`, which read this machine's files in Kimi's own process, are asked about, and
  one outside the run's folders is refused.

### Changed: shell commands on the host — isolated where the harness runs them, one switch to turn them off (`TRELLIS_HOST_EXECUTION`)

Shell commands stay allowed by default (`TRELLIS_HOST_EXECUTION=allow`), with isolation as the
guard where the harness runs them:

* **`sandbox()` with no provider** works in the tenant's shared Docker container when the
  daemon answers, else in this machine's isolation layer (`HostSandbox`: a per-tenant base, a
  per-run uid and 0700 workspace, limits, a scrubbed environment, the network off, audit) when
  it can isolate here, else it has no shell: each command is refused with the reason, said once
  (`NoShell`). The model sees the same command tool either way. A deployment's own layer is
  installed with `trellis.harness.host.install(HostSandbox(...))`, refused at start when it
  cannot isolate.
* **Breaking: Deep Agents' `execute` on a `LocalShellBackend` is refused at `h.wrap`**
  (alone, a `CompositeBackend`'s default, a sub-agent's; `ReAct(backend=)` too), whatever the
  setting, naming `sandbox()`. Before, it ran on the host as the service's user.
* **The frameworks' own shells run as before** — Claude Code's and Kimi Code's, an OpenAI local
  shell tool or Unix-local sandbox, LangChain's host `ShellToolMiddleware` — as the service's
  user, without
  the harness's isolation; a team's own Claude `SandboxSettings` is honoured as given (on Linux
  it needs bubblewrap and socat: without them the CLI runs the command unsandboxed, warning on
  its stderr). `kimi(sandbox=sandbox())` and Claude's own sandbox are the ways to isolate them.
* **`TRELLIS_HOST_EXECUTION=deny`**, the administrator's switch, turns every shell outside a
  sandbox off: Claude Code's (`Bash`, `PowerShell`, `REPL`, `Monitor`) and Kimi's `Bash` on the
  host, an OpenAI local shell tool or Unix-local sandbox and LangChain's host shell are refused at `h.wrap` (and for a run whose own
  `framework_options` would make one), naming the setting; the isolation layer's own commands
  are refused at the call. Commands in a sandbox are not affected. `TRELLIS_REQUIRE_SANDBOX` is
  gone (`Settings(require_sandbox=)` is refused, naming `host_execution`)
  ([governance.md](docs/governance.md#commands-on-the-host)).

**Claude Code and Kimi Code, tool by tool** (breaking where noted). Reads in the workspace run
unasked and writes stay the user's under the one rule, as before. **The shell in the sandbox
runs unasked**, announced and recorded: Claude Code's and Kimi's own permission question about
a command is no longer the user's (on the host the same, unless the deployment says `deny`).
**The network out is closed by default** — Claude's `WebFetch`, `WebSearch`, Kimi's
`FetchURL`, `WebSearch`: refused, and the model told why, until the tool catalog gives the tool
a risk or an `approve_when` (before, Claude's asked the user and Kimi's ran unasked); the
harness publishes them with no risk of its own, and a run's Kimi is configured to ask about
them so the catalog decides. **MCP servers, Claude's `allowed_tools` and a permission mode
that lets calls through** (`acceptEdits`, `bypassPermissions`, `dontAsk`, `auto`) are the
deployment's: a run's own `framework_options` that change them are refused, naming
`h.wrap(framework_options=)` ([governance.md](docs/governance.md#who-decides-what)).

**Who decides what** is now said in one place: the end user only the actions taken in their
name; infrastructure — shells on the host, a tool's risk, who answers an infrastructure tool's approval
(`before_tool`'s `Ask(assignee="role:…")`, the catalog's `risk` and `approve_when`) — the
administrator's, always audited ([governance.md](docs/governance.md#who-decides-what)).

### Changed: commands run in the tenant's shared sandbox, with a workspace and a uid per run

`sandbox()` now works in **one container per tenant** (`SharedDockerSandbox`), never shared
across tenants, instead of a container per run. Inside it one isolation layer
(`trellis.harness.sandbox.isolation`) gives each run a workspace (mode 0700) and an
unprivileged uid of its own; each command runs in process and mount namespaces of its own (it
sees and can signal only its own processes), with every filesystem but its workspace read-only,
within per-command limits (`Limits`: CPU time, memory, processes, file size, open files, and
the call's timeout; the limit hit is in the result, `limit`), with an environment of its own
(no secret of the service's) and the container's network (none by default). A run's end — any
way it ends, a crash's takeover included — delivers its `outputs/`, then kills its processes,
deletes its workspace and frees its uid; the reaper does so for runs that died. Every command is
audited (`sandbox_command` on the run's stream, the `trellis.sandbox.audit` log). The same
layer runs commands on the host (allowed by default; `TRELLIS_HOST_EXECUTION=deny` switches them off) (`HostSandbox`,
`isolated_run(tenant, user, run, command, limits)`), and refuses to when the service cannot
switch uid. `sandbox(DockerSandbox())` keeps a container per run. `ExecResult` gains
`duration_ms` and `limit` (dumped only when set). See [docs/sandbox.md](docs/sandbox.md#the-shared-sandbox-one-per-tenant-isolated-per-run).

### Added: every step of every run in Langfuse

* **A framework's own tool calls are `execute_tool` spans,** with a harness tool's attributes
  and governance's action (`ask` for a call a person approved): Claude Code's built-ins and MCP
  tools, Kimi Code's tools, Deep Agents' file tools (on its state backend too), `execute` and
  `task`, OpenAI Agents' function and hosted tools, a LangChain tool in a graph of your own.
* **Every shell command is a span** — the harness's `sandbox_exec`, Deep Agents' `execute`,
  Claude Code's `Bash`/`Monitor`, Kimi's `Bash`, OpenAI Agents' shell tools: the command
  (redacted), where it ran (sandbox, host isolation, the framework's own), its exit code,
  duration and the limit that stopped it, from the command's audit record where the harness
  ran it (the isolation layer's `sandbox_command` record is the span's).
* **A sub-agent its framework spawns is an agent span** (`invoke_agent <helper>`) its calls
  and replies nest under; **a framework's own model replies are `chat` generations** with
  their usage, cache tokens and cost (Claude, Kimi, OpenAI Agents); a `ReAct` generation
  carries the cost the gateway reported (`gen_ai.usage.cost`).
* **An approval is an `interrupt` event** (who is asked, the question, the call) **and its
  answer a `decision` event** (the choice: once, conversation, always, deny); a resumed
  attempt says so (`trellis.resumed`).
* **The attempt's span says how it ended** — `trellis.run.status`, the spend (and, on the
  run's trace, `langfuse.trace.metadata.status` and `spent_*`), a failure's status and
  message, the step limit, a budget, a time-out or a cancellation with its reason (a level, a
  status message and an event) — and **a pause is no longer an error span**.
* **Redaction:** an error raised out of a span was recorded with its message as it was (the
  OTel SDK's `record_exception`), and a credential inside longer text (a command line, an
  error message) was kept; both are masked now. [observability.md](docs/observability.md#what-reaches-langfuse-by-adapter)
  lists what reaches Langfuse by adapter, and what goes elsewhere.

### Fixed: what the framework comparison of 2026-11-15 found

* **Claude Agent SDK: a model call for each reply.** A run's `model_calls` counted one per
  query result (1.07 a turn on Haiku, against the provider's 3.00): each model response the
  CLI reports — an assistant message with its id and usage, the main agent's or a
  subagent's — is now one model call, as the provider serves it.
* **Cache writes are counted apart, and the cost benchmark prices them.** A reply's input
  tokens written to the provider's prompt cache were folded into its input: the cost benchmark
  priced them as plain input (Claude's run $0.028 under the provider's on Haiku). Every adapter
  now accounts them apart (`budget.account(written=)`, `RUN_FINISHED`'s
  `spent.cache_written_tokens`, [observability.md](docs/observability.md#events)), and the
  benchmark prices them at `benchmark.cost.prices`' cache-write rate.
* **A server keeps at most 8 agent processes of a framework, not 16.** Claude's and Kimi's
  conversations each keep their CLI between turns; at 16, the comparison held 3.3 GB of Claude
  Code processes (about 200 MB each). The bound (`live.KEPT`) is now 8, about 1.6 GB: a ninth
  conversation's turn takes the place of the idle session asked for longest ago, as before
  ([claude-agent-sdk.md](docs/frameworks/claude-agent-sdk.md), [kimi.md](docs/frameworks/kimi.md)).
* **A refused memory write says why.** Claude's transcripts of 57 and 51 calls (116 and 104
  messages, one call a reply) were refused with a 422 on the comparison — more than one
  `POST /v1/messages` takes, which the transcript writes of at most 100 already fixed — and
  the log said only "Request validation failed". A failed write's warning event and log line
  now carry the memory service's details: each field it refused and why.
* **The write spool is a deployment's own.** Every process of a machine user shared one spool
  folder, so a process replayed another's undelivered memory writes — made with another key,
  refused (403: 33 transcript writes of a stopped run on the comparison). A harness now keeps
  and replays its writes in `<spool>/<deployment>/`, named by its memory service and key (a
  digest): another deployment's process leaves them, and its own deployment's next process
  replays them once ([memory.md](docs/memory.md#background-writes-what-is-guaranteed)). A spool
  file an earlier version left directly in the spool folder is not replayed (whose writes they
  are is not known) and stays there: move it into its deployment's folder (the one `trellis
  doctor`'s spool check names) to have them replayed.
* **Claude Agent SDK: a process's end inside a harness tool ends the attempt.** A
  `BaseException` that is no cancellation (`SystemExit`, `KeyboardInterrupt`; the suite's
  simulated worker death) raised by a harness tool ended the SDK's in-process tool server for
  the rest of the CLI's life, while the CLI went on: the attempt carried on with every later
  call failing, and `Harness.aclose` raised it at the end. The attempt now ends with it, as
  any framework's does, the CLI kept healthy; the worker that takes the run over starts a CLI
  of its own, which resumes the session.
* **Cost benchmark: the worker restart case is taken over on agent-runs.** `long-flow-04` timed
  out after 600 s on agent-runs for every framework: the suite's second worker asked once for
  the dead worker's run, before agent-runs' ticker had queued it again, and nothing asked
  again. It now runs a worker's claim loop (`Worker.run`, which keeps asking with a backoff, as
  a worker process does) until the run pauses or ends.
* **A background task that ends while its turn is finishing is told.** A task that ended after
  its turn last looked at it, but before the turn let go of the chat, found the chat busy and
  was told to nobody until the user's next message — a Deep Agents async task (`AsyncSubAgent`,
  read by the process holding its run: a loaded machine lost the chain of outcomes this way) and
  a task of the harness's own alike (one that ended after the turn's last look,
  `background.left`). An outcome told while a turn of the chat holds its turn in the process is
  now told again by that turn's own task once it lets go (`background.delivered`), by a turn of
  the chat's own; one that finds the outcome told already stays quiet.
* **Cost benchmark: every turn of the comparison's case lists is strictly scored.** Of the
  139 turns of a run (`benchmark/cost/results/haiku-2026-11-15/sets/`), 119 were: 18 filler
  turns carried only a scripted reply and 2 explain follow-ups were judge-only. Each filler
  turn now has an exact answer from the data — `conversation-08`'s supplier name, the Silk
  Scarf Navy's unit cost (its gold calls now read `sku_details`), the south's store count,
  August's top category by revenue (the question now says "by revenue": by units it is
  another), S12's empty audit, SKU-00042's price; `advconv-05`'s 12 counts of SKUs priced
  above £100. `explain-01`'s "Where did that number come from?" is scored on the source it
  names (the sales summary tool, outerwear, 1 July to 30 September 2026) and `explain-04`'s
  "Why do you think that's the right number?" on the figure and every input of its formula
  (units, lead time, on hand): a `tools` or `steps` check would want the tool names verbatim
  and a call count, which neither question asks for.

### Fixed: gaps the SDK full-stack pass found

* **A run cancelled in its own process keeps its end in agent-runs' log.** `agent.cancel`
  had agent-runs end the run `CANCELLED` before its attempt stopped, so the attempt's last
  events — the call cut short (`TOOL_CALL_RESULT`, `cancelled`) and `RUN_FINISHED` with the
  reason — were refused, and the log stopped at the call's arguments (every in-process
  adapter, and a run cancelled while it waited its turn). The attempt now stops first, its
  log takes its last events, and agent-runs' own cancel ends it, keeping the reason and who
  asked. A run a worker holds is asked to stop through agent-runs first, as before.
* **Kimi: a background command's result read in a later turn answers that turn.** A turn
  that waited for a task it had started (`WaitFor`) while the task ended failed `NO_ANSWER`:
  Kimi steers the task's notification into the turn, ends it after the wait, and answers in
  a turn of its own that ACP does not forward. The harness now waits for that turn and takes
  its answer from Kimi's log, as `kimi -p` does; its tokens are that run's, counted once
  ([kimi.md](docs/frameworks/kimi.md#background-work)).
* **A run's own framework objects survive its pause in its process.** An OpenAI Agents
  `RunHooks` or `context` object given to one run (`agent.run(framework_options=...)`) was lost
  when governance paused the run (a tool that declares nothing asks): the resume ran with the
  agent's options. The process the run started in now keeps them for its resume; a resume in
  another process runs with the agent's, as documented — an object is not stored
  ([configuration.md](docs/configuration.md#the-frameworks-own-run-options)).
* **Claude and Kimi: a file the user places is written where they said.** The line the
  harness adds about `outputs/` ("save a file the user asks for there") made Claude write a
  `hello.txt` the user asked for in the working folder into `outputs/` instead (1 run of 2 on
  Haiku). It now says a file the user names (a bare name: the working folder) or places goes where
  they said, and `outputs/` is for a file made to give the user with no place named
  ([sandbox.md](docs/sandbox.md)).
* **Docs: a framework's own helper's events are on its parent's stream.** subagents.md said
  every child run's events are on its own stream; a Deep Agents `task`, an `Agent.as_tool`, a
  Claude `agents=` subagent and a Kimi `Agent` are steps of the parent's framework run, their
  tool calls on the parent's stream as the library streams them, their child run without
  events of its own ([subagents.md](docs/subagents.md#limits)).
* **Docs: Kimi offers its model an MCP server over HTTP, not a stdio one.** Kimi 2.6.2 starts
  a stdio MCP server and lists its tools but leaves them out of its model's requests, given in
  ACP's `session/new` or in its own `mcp.json` alike; one over HTTP is offered at once
  ([kimi.md](docs/frameworks/kimi.md#models-swarms-and-limits)).
* **Structured output in memory.** With LangChain's tool strategy (`ToolStrategy`) the turn
  kept in memory ended with the schema's call and LangChain's `Returning structured response:
  ...` message, and no assistant text; it now ends with the structured answer (its JSON) as
  the assistant's message, as with the provider strategy.

### Changed: one approval rule on every adapter — an MCP tool with no annotations asks like any tool that says nothing

An MCP tool whose server sent **no annotations at all** is now *undeclared*, as a function
without `side_effects` is, on every way a tool arrives: it asks, and the person may allow it
once, for this conversation, always (with a memory service) or deny. Before, on the harness's
own `mcp(...)`, the gateway's MCP listing, an OpenAI agent's `MCPServer*` and Claude's
in-process servers it was `irreversible` — asked at every call, never "for this conversation"
or "always" — while the same tool through `langchain.mcp` / langchain-mcp-adapters was
undeclared. Annotations that leave a tool destructive by the MCP defaults (`destructiveHint:
true`, or `readOnlyHint: false` with no `destructiveHint`) still make it `irreversible`. The
harness publishes nothing of such a tool's risk to the tool catalog (it published
`destructiveHint: true`), so the catalog's risk for it is null and an administrator's still
wins.

A call a framework runs and asks its own user about — Claude Code's permission check (its
built-ins, its own MCP servers' tools, in a query and in a live session) and Kimi's permission
request — now offers the person the same choices as a harness tool's: always allow too, with a
memory service (Claude Code's question offered no choice at all, and asked again at every
call). What is allowed for the conversation or always holds as Claude Code's own "don't ask
again" would. The tool catalog's word on such a tool (a risk, an `approve_when`) decides before
the framework's own question, as for every tool.
Deep Agents' own `write_file`, `edit_file` and `delete` on a disk, a store or a sandbox (a
backend, or a route of a `CompositeBackend`) now **ask** as any write — allow once, for this
conversation, always — where they were only announced (a framework's own tool), while a tool
of yours that writes in the same graph asked; `ls`, `read_file`, `glob`, `grep` still run, and
the file tools on the graph's own state stay its scratch. `ReAct(backend=)` alike.
`tests/matrix/test_approval_rule.py` walks every adapter × way × risk × answer
([governance.md](docs/governance.md#one-rule-every-adapter-and-every-way-a-tool-arrives)).

### Fixed: three SDK features under the harness (real Haiku, the real stack)

* **OpenAI Agents: a governed call inside an agent tool resumes.** An `Agent.as_tool` agent
  whose own `FunctionTool` declares nothing paused the run on that call (governance asks),
  and the approval then failed the run (`AttributeError: 'Agent' object has no attribute
  'aget_state'`): the pause carried the agent tool's own SDK handle, which the run took for
  a LangGraph checkpointer's. A pause the framework gave no handle of is now answered from
  the journal: the agent tool is called again and the approved call runs once.
* **Claude Agent SDK: an in-process tool named in `allowed_tools` keeps its annotations.**
  A `create_sdk_mcp_server` tool marked `readOnlyHint` (a read) asked a person at every call
  when `allowed_tools` also named it, as the SDK's docs pre-approve an MCP tool: the name alone
  took the place of the server's listing, which carries the risk. With the memory service the
  tool was also published to the tool catalog as saying nothing — the protocol's default,
  `destructiveHint` — so the catalog's derived `irreversible` asked at every call whatever the
  tool said. The server's listing now decides it, and the catalog is told its annotations ([claude-agent-sdk.md](docs/frameworks/claude-agent-sdk.md#using-an-existing-claude-agent-sdk-project)).
* **Claude Agent SDK: `include_partial_messages` streams.** The run's stream gave one text
  event per assistant message although the options asked the CLI for the model's deltas;
  it now carries each delta as it comes, as the SDK's own stream does
  ([claude-agent-sdk.md](docs/frameworks/claude-agent-sdk.md#streaming)).

### Added: a provider's own tools in `ReAct`

`ReAct(tools=[{"type": "web_search_20250305", "name": "web_search"}])`: a provider's web
search, web fetch or code execution, given as LangChain's `dict` tool and bound to the model as
it is (it was refused as "not a tool"). Each server call the reply reports is the run's tool
call, and the catalog's risk decides whether the tool is offered: one that would ask a person
is held back, since no approval can stand before a call the provider makes inside its step
([react.md](docs/frameworks/react.md#a-providers-own-tools-web-search-web-fetch-code-execution)).

### Added: plan mode for `ReAct`

`ReAct(middleware=[PlanMode()])` (`trellis.harness.plan_mode`), entered on request with
`framework_options={"configurable": {"plan_mode": True}}` — never by default, as Claude's and
Kimi's is not. The run reads only, presents its plan with LangChain's `write_todos`, a person
approves it once (LangChain's `HumanInTheLoopMiddleware`), then it acts under the usual
governance ([react.md](docs/frameworks/react.md#plan-mode)).

### Changed: `RunCheckpointer` keeps every checkpoint

As LangGraph's own savers do: `get_state_history`, `update_state` and a thread continued from
a `checkpoint_id` work on a `ReAct` or `middleware()` graph. In a harness run the history is in
the run's journal (about 2 KB a checkpoint, 17 checkpoints for a one-tool turn) until the run
ends (the run store clears a run's checkpoint with its ending); a journal written by an
earlier release is read as it is, and an earlier release reads this one's (the latest
checkpoint's record is unchanged). A run's own thread forked from an earlier checkpoint by
code inside the run is refused (`RewindRefused`)
([react.md](docs/frameworks/react.md#checkpoint-history-langgraphs-time-travel)).

### Added: `agent.checkpoints` and `agent.rewind`

`agent.checkpoints(run_id)` lists a paused `ReAct` (or `middleware()`) run's checkpoints,
newest first, as LangGraph's `StateSnapshot`s. `agent.rewind(run_id, checkpoint_id, *,
values=None, reviewer, tenant=None)` continues the run's conversation from one of them in a new
run the run store records (`metadata["rewound"]`: the run, the checkpoint, who, when); the run
rewound stays as it was. A call that did more than read past the checkpoint asks a person
before it is made again, whatever was allowed before; what was spent stays counted. Refused:
a run at work or ended, a reviewer who is not the run's user, a checkpoint of another run, an
agent with no checkpoint history. Claude's file checkpoints are not driven by this API
([react.md](docs/frameworks/react.md#rewinding-a-paused-run)).

### Added: handoffs between agents, with `langgraph-swarm`

`langgraph-swarm` (`>=0.1,<0.2`, in the `react` extra) used as it is: a `create_handoff_tool`
among a `ReAct`'s tools is a governed, recorded hand-over that asks nobody; the agent handed to
answers, governed as ever; the conversation's next turn is that agent's (`active_agent` carried
from turn to turn), said on the run's stream; a pause resumes in place
([react.md](docs/frameworks/react.md#handoffs-langgraph-swarm)).

### Changed: Deep Agents' `compact_conversation` asks nobody

Deep Agents' `SummarizationToolMiddleware`, given to `ReAct(middleware=)` or a graph of your
own, compacts the conversation when the model asks: its tool is declared a read (it had
declared nothing, so every call asked a person)
([react.md](docs/frameworks/react.md#compaction-on-request)).

### Changed: `ReAct`'s general-purpose helper has the agent's skills

With `skills=`, the general-purpose helper (`task`) is given the agent's skills, as Deep
Agents gives the one it builds itself: its instructions list them and it reads them. Without
`skills=` nothing changes.

### Added: sub-agents in the background, with no server to host

`ReAct`'s own sub-agents — wrapped agents and Deep Agents' `SubAgent`/`CompiledSubAgent` dicts
— take tasks in the background in a chat a person reads: Deep Agents' five async sub-agent tools
(`start_async_task`...), the task a child run of the turn at work in the process and held in the
run store, its result a notification (langchain-core's notification metadata, Deep Agents'
shape) given to the conversation's model at its next model call or turn, or by a turn of the
chat's own on its thread stream when it is idle; its questions asked through the chat
(`trellis.harness.background`, `bridges.background_tasks`; [react.md](docs/frameworks/react.md#a-task-in-the-background)).

### Fixed: what the feature matrix found

- A conversation's turn keeps the graph state it carries to its next turn (in the file store,
  for any server) before its end is said, not after: the `carried_files_dropped` warning (files
  left out past the 256 KiB bound) is one of the run's events before its `RUN_FINISHED` — it
  came after it, where a stream had ended and AG-UI and A2A clients broke on an event past
  the end — and a next turn sent as the turn ends, on another server, starts with the state.
- A run taken over after its worker died while a harness tool ran makes that call again. The
  agent's session, resumed on the same machine (Kimi's home is its user's there), holds the
  call with the harness's "The run ended before this tool finished." as its result, and the
  resumed prompt said to repeat only a call with "no result yet": the agent took the error for
  the result and the run ended without that call's work. The prompt now names that result too
  (the journal still runs the call once).

### Fixed: the last open harness bugs

- Kimi: a conversation's kept process whose time is up (kept as long as a session is, idle, its
  place given to another conversation) or that the harness closes (`Harness.aclose`) leaves
  nothing behind: the process and what it started end, its background runs end, and the
  session's own folder leaves its user's Kimi home (its login and config stay). The
  conversation's next turn starts a new session, given its earlier turns by the harness, where
  it resumed a session whose files stayed on disk for good.
- Kimi: a session kept for a conversation's next turn whose process ended with its turn
  (nothing at work in its background) leaves its folder in its user's Kimi home once the agent
  no longer keeps it for that conversation (its place among the 128 most recent conversations'
  given away, or dropped for a later turn another worker served) and when the harness closes.
  Its folder stayed on disk for good.
- `ReAct(skills=)` and Deep Agents with the run's skills: reading a skill (`read_file`, `ls`,
  `glob`, `grep` under `/skills/`) is a call of the run — on its stream, traced, in memory's
  record of its calls — governed as a read, never asked. It was taken for the graph's own
  scratch and left no record.
- Claude: a subagent's reasoning is a `reasoning` event naming its child run, and a tool the
  API ran in a subagent's step (web search, the advisor) is recorded under that child run.
  Before, only the main agent's were.
- Deep Agents' tasks on a server of yours: the outcomes of such tasks, told by turns of the
  chat's own, may start or update a task three times in a row, as a harness task's may; the
  fourth fails saying so. Each outcome counted as the first, so a chain never ended.
- Kimi: a skill Kimi loads (`Skill`) is decided by governance — Kimi asks about it (an `ask`
  rule in its user's config), so the catalog can have a person approve it. A team config whose
  `[permission]` rules are written inline is asked over (a `[[permission.ask]]` rule after it)
  instead of refusing the run; only a `permission = { ... }` inline table is still refused.

### Fixed: what the framework comparison on Haiku found

- `middleware(context_window=)` below the model's own window (a team's `create_agent` or
  `create_deep_agent` given 16,000 tokens for a model of 200,000 that replies up to 64,000)
  reserves the reply out of the model's own window, as `ReAct(context_window=)` does. Before,
  it was taken out of the window given, which left 0 tokens for the input: every request of
  such a run was refused (`ContextTooLarge`), 10 scored turns of the comparison's small-window
  cases on LangGraph ([compare-2026-11-15](docs/research/compare-2026-11-15/README.md)).

### Fixed: what the real-model (Haiku) acceptance found

- Claude: the turn a live session runs by itself once a background task ended is charged in
  full — its tokens and a model call as well as its cost — to that task's run, or, with no run
  to charge (a background shell command's end), to the conversation's next turn. Before, only
  its cost was charged: against Haiku through the real CLI, 6,388 input and 70 output tokens
  of such a turn were on no run's budget.
- Claude: a query that pauses in a process of its own is charged its turn as the provider
  billed it. Claude Code sends the pause's placeholder to the model as the paused call's
  result, and the model's reply to it is billed; the harness left the process at the pause,
  so the run was charged its replies' tokens and no dollars, and never that reply (51-83% of
  the paused attempt's dollars against Haiku). The process is now read to its turn's result
  (30 seconds at most; a call made in that reply is refused, ending the turn), and the run is
  charged it: against Haiku, an approved and a rejected call match the provider's bill in
  tokens and dollars.

### Fixed: each library's own skills, through the harness

- `ReAct(skills=src)`: its general-purpose helper (Deep Agents' `task`) is told the run's skills
  and reads them through the same `/skills/` route, as Deep Agents gives the helper it adds
  itself. Before, the helper had no skills.
- Claude: the tool hints never narrow Claude Code's `Skill` tool away, so the run's skills (its
  plugin) and your own skill folders stay usable on a narrowed run. A `Skill` call is a call of
  the run: recorded, a read unless the catalog says more, then asked before it runs.
- Kimi: a run given skills works in a home of its own, which now links what Kimi keeps in your
  home for every session beside its `config.toml` and login: your `AGENTS.md`, your plugins, and
  your own skills (beside the run's; a name the run has a skill of is the run's).

### Fixed: LangChain, LangGraph and Deep Agents features through the harness

A library's feature works as the library does it; the harness governs, records and counts it.

- **Security.** Deep Agents' file tools on a `CompositeBackend` are governed call by call, by
  where the path is routed: a write or read on a disk, store or sandbox route is a call of the
  run (the catalog's rules, approvals, records) though another route keeps files in the graph's
  state. Before, one state route — the run's skills beside a sandbox,
  `create_deep_agent(**deep_agent(sandbox(), src))` — left every route ungoverned and unrecorded.
- **Security.** With a `PIIMiddleware` that checks input, the memory context the harness
  sends with the question passes the same rule (redacted, masked or hashed; `block` ends the
  run before a model call), and the turn recorded in memory holds the question as the graph
  kept it, not the raw input.
- **Security.** What a run keeps of its graph — the checkpoint a `RunCheckpointer` keeps in
  the run's journal, and a tool's `Command` kept for a replay — is read back in LangGraph's
  strict mode: only LangGraph's and LangChain's own types and the types the graph's state
  declares are made of stored data; anything else stays data and is never imported or called.
- A Deep Agents graph with no thread of its own (`ReAct`, a graph compiled without a
  checkpointer or with `RunCheckpointer`) keeps its state files and todos across the turns
  of a conversation, as it keeps its background tasks: a file one turn wrote is read by the
  next, one it deleted stays deleted. Bounded as before (256 KiB kept in the file store).
- A `ReAct` sub-agent's `interrupt_on` is Deep Agents' own approval gate again, with its
  `when`, `allowed_decisions` and `description` (it was flattened into an `irreversible`
  catalog risk for the tools it named); still one question a call.
- What a decision model used (`langchain_core.decisions`: the classifier of
  `AutoModeMiddleware` and `ModelRouterMiddleware`) is counted in the run's budget, and a
  call `AutoModeMiddleware` blocks is on the run's events and records as a failed call.
- A failed model call is tried again by one owner: where the graph (`ModelRetryMiddleware`,
  a retrying node) or the model's own client (`max_retries`) already retried, a failure that
  still ends the run is reported not retryable, so the run store does not run the whole run
  again on top of those tries.
- Fitting the window keeps a tool's provider fields (`extras`: `defer_loading`,
  `cache_control`) and leaves a provider's own tool (web search, code execution) as it is.
- A graph that summarizes its own history (LangChain's `SummarizationMiddleware`, Deep
  Agents' summarization) beside `middleware()`: fitting the window after it keeps the
  summary when it leaves older turns out (the summary itself was dropped with them).
- A graph's stream passes its stream transformers (`astream_events(version="v3")`):
  `PIIMiddleware(apply_to_output=True)` redacts the streamed answer; content-block text streams.
- A graph's own tool call ends with the message its tool made: artifacts and content blocks
  are kept (a replay after a pause included). Without `middleware()`, results are the
  library's as returned (no large-result or table rewriting), and a call made twice in one
  step runs twice; the harness's own tools are unchanged.
- No false `NO_ANSWER`: a `return_direct` tool's result, a non-conversation state, a Pydantic
  or dataclass state and an `@entrypoint`'s return value are the answer; a string input goes
  as it is to a graph whose input schema takes a string.
- `HumanInTheLoopMiddleware(interrupt_mode="per_call")` is an approval of its call; the gate's
  decision is governance's too (one question a call); an edit of a batch of several calls is
  refused unless it gives one decision for each. `interrupt(response_schema=...)` is the
  question's `expects`.
- A tool `langchain.mcp` (or `langchain-mcp-adapters`) made of an MCP server's is governed by
  the server's annotations (`metadata["mcp"]["tool"]["annotations"]`): a read-only one runs
  unasked.
- A model called in a graph's sync node is accounted and watched for stalls.

### Changed: Deep Agents 0.7.38, langchain 1.5, langchain-core 1.8, langgraph 1.2.22

- Deep Agents reads its async tasks' statuses itself and adds each outcome as a notification:
  the harness treats a notification as a message the user did not type (the turn's question,
  the transcript and memory record, the earlier-results and turn logic, the conversation's
  earlier turns); the records it updates are carried with the task list; the extra model turn
  after a final answer counts against `max_steps`, and past it the run keeps its answer
  instead of LangChain's "Model call limits exceeded".
- A task held by a server is read after 10 s at most, then less and less often (up to every
  two minutes, with jitter): an idle chat is told how it ended, a task whose
  run was cancelled from another server is cancelled on its server, and a follow-up to a task
  that ended is a run of its own.
- An `AsyncSubAgent`'s `webhook` is checked as an A2A push URL is (`outbound.validate_url`).
- An empty task list is not carried.

### Changed: the five task tools are governed one way, on a server or in the harness

- `start_async_task`, `update_async_task` and `cancel_async_task` are writes wherever the task
  runs, announced on the run's stream and not asked about; `check_async_task` and
  `list_async_tasks` are reads. The tool catalog may say more (`task_tools`, one table). A
  cancel of a harness task no longer pauses a chat for an approval.

### Performance: background tasks cost one run-store read per model call (PERF-4)

- A turn's pull of its tasks' statuses asks the run store at most once per model call, however
  many tasks are unfinished: a task at work in the process is known running, one that ended
  there is known ended, and the others are read one per model call, the one read longest ago
  first. `list_async_tasks` reads only the unfinished tasks.

### Performance: the carried task list keeps the unfinished tasks and the last 50 that ended (PERF-5)

- A conversation's task list no longer holds every task it ever started (it stopped being
  kept at about 700 tasks, past the 256 KiB bound): the ended tasks past the 50 updated last
  are dropped when the list is kept for the next turn. `check_async_task` of a task dropped
  answers that it is not tracked.

### Security: an outbound URL is checked by what it says and by where it leads (SEC-R-9)

- `outbound.validate_url` reads a trailing dot as the same host (`https://localhost./` is
  refused), refuses a host that is a number (`https://2130706433/`, `https://127.1/`), and
  returns the host lower-cased without the dot. `outbound.checked` adds the resolution: every
  address the host resolves to must be public. A2A push uses it (its own copy is gone), and an
  `AsyncSubAgent`'s `webhook` is checked with it each time a task is started, beside the
  check of the spec when the agent is built.

### Security: background tasks are bounded (SEC-R-2)

- A chat has at most as many unfinished background tasks as a run may have children working
  at once (the admission limit: 4 at first, 1 to 16, falling under pressure); a start past it
  is answered "Not started: this chat has N background tasks unfinished…".
- A task's outcome told by a turn of the chat's own may start or update a task three times in
  a row with no message from the user between; the fourth is refused (the depth is in the
  runs' `trellis_background` / `trellis_notified` metadata).
- A process keeps at most 1,024 background attempts at work; past it a start is refused, an
  idle chat's outcome waits for the conversation's next turn.

### Security: a background task belongs to the conversation that started it (SEC-R-1)

- The task tools, the questions asked through a chat, each pull and each recorded
  notification act on a task's run only when it is the conversation's: its tenant's and
  user's, started by its agent in its chat thread, under the task's id
  (`background.owned`; Deep Agents' tasks on a server: `bridges.async_tasks`). Any other is
  answered as a task the conversation does not track.
- A run's input names no task list: `async_tasks` in a mapping input is left out (the
  conversation's list is the one the harness carries). A message a client of a chat surface
  gives — AG-UI `state`, an A2A data part — keeps its role, content, name, id and tool calls;
  `additional_kwargs` and `response_metadata` are dropped, so it is never read as a
  notification (`history.from_client`).

### Fixed: what the user-scenario suite found (tests/scenarios)

- **A message longer than 4,000 characters got no memory context and lost its tool records.**
  The whole message went to the memory service as `ContextRequest.query`,
  `HintsRequest.task` and `ToolInvocationIn.task`, which it caps at 4,000 characters: a `422`,
  so the run had no context and each tool record was "failed and is lost". The question is
  sent as its head and its tail when it is longer (`clients.memory.fitted`).
- **AG-UI: the same `runId` posted twice at once (a client's retry racing its first try)
  started the run twice.** The id was checked before the run was opened and only marked
  taken after: it is taken before the first await, and the second request is a `422`.
- **A file that did not fit the file store left its first bytes there** (a full disk), so the
  next file failed too: a write that fails removes what it wrote (`FileStore.put`).
- **AG-UI: a user message with no text (`content: ""`) and no `state` started a run** that
  failed inside the framework (`EmptyInputError`); it is a `422`, as a blank message is.
### Changed: the `openai-agents` extra is `>=0.24,<0.25` (was `>=0.22.3,<0.23`)

Tested with openai-agents 0.24.0 (`openai` 3.20.0 still satisfies it; `urllib3` moves to
2.8.0, which it requires). What it changes through the harness:

- **A tool's failure no longer tells the model the error.** The SDK's default failure text
  is a fixed sentence from 0.23 (`An error occurred while running the tool. Please try
  again.`): a function tool, an MCP server's tool and an agent called as a tool alike, and an
  SDK tool given arguments that are not JSON (it no longer says they were not). The
  harness records the call as failed with the error, on the stream and in the tool records,
  and the child run of an agent tool keeps it in its error, as before; a tool's own
  `failure_error_function` and the run's `after_tool` hooks still word what the model reads.
- **The run's own `RunConfig.tool_error_formatter`** (0.24: the `tool_exception` kind, given
  the error) words a governed tool's failure under the SDK's default policy, as without the
  harness.
- **Still no background agents** ([openai-agents.md](docs/frameworks/openai-agents.md#limits)):
  0.24 has no background run, agent tool or handoff, and never polls a Responses `background`
  request; `tests/integration/test_background_by_adapter.py` pins what it does.

### Changed: an OpenAI agent's features work as the SDK does them

The harness governs, records and counts an OpenAI agent; it no longer changes what the SDK
does with your own tools and settings ([openai-agents.md](docs/frameworks/openai-agents.md)).

- **A session on `h.wrap` is each conversation's own.** It was one session for every user and
  thread: bob's model read alice's turns. Each run now uses a copy of it — the same class, the
  same storage — whose `session_id` is yours followed by the conversation's key (tenant, user,
  thread). A session that cannot be kept so (its id is a property, or its storage key was made
  from the id) is refused at `h.wrap`. A live `SandboxRunConfig(session=...)` or a
  `session_state` on `h.wrap`, one sandbox for every user, is refused too: give it per run.
- **`run_config` as a dict works** (it raised `TypeError` on every run), as `Runner.run` takes
  it and as a queued run keeps it.
- **Your tool's result is the SDK's.** An image or a file a function tool returns reaches the
  model as one (it was a Python repr string), and a typed result reaches `tool_use_behavior`,
  output guardrails and hooks as the object. Results of your own tools are no longer rewritten
  (tables, the 80,000-character stub): that is the harness tools' only.
- **Your tools keep their order** (they were sorted by name); the harness's follow them.
- **A call your reply repeats runs each time for your own tools**, as the SDK runs it; a harness
  tool still runs a repeated call once.
- **Your `tool_not_found_behavior` is respected.** The friendly default (`return_error_to_model`)
  applies only when your `run_config` does not say; say `"raise_error"` in a dict.
- **At `max_turns` the run ends `PARTIAL` with the SDK's outcome**, no extra model call (it was
  one more paid call for a last answer): the answer is the last message the model wrote, the
  error `BUDGET_EXCEEDED` names the limit. Your own `error_handlers` still answer it.
- **The Responses API through Bifrost, where the gateway serves it.** A model name goes to
  Bifrost on the SDK's default API (`/v1/responses`; it was forced to chat completions). A
  gateway that does not serve the route for a model answers so on the model's first call: the
  call falls back to `/v1/chat/completions`, once, and the model stays there (said once), so a
  deployment that worked before still does. On a model that fell back, an agent that uses a
  hosted tool, a stored prompt, a Responses setting, a sandbox capability needing them or a
  server-side thread is refused with each feature named (it failed mid-run or was silently
  ignored).
- **Your model routing is kept**: a `MultiProvider(provider_map=...)` entry and the `litellm/`
  and `any-llm/` prefixes keep their providers (Bifrost replaced them); a `RunConfig.model`
  object is said once as not routed.
- **A server-side thread the model ignores no longer drops the history**: with the SDK's chat
  completions model, memory keeps the conversation as with no thread.
- **A `SandboxAgent`'s capability tools are governed and recorded** (`exec_command`,
  `write_stdin`, `view_image`, `apply_patch`, `load_skill`): the catalog's risk, approvals, the
  journal, the record, the stream. They ran with no person asked. Say their risk in the
  catalog: undeclared, each call asks.
- **A sandbox `Memory`'s own model calls go through the run's model route and budget** (they
  went straight to OpenAI). Its consolidation agent's file writes in the sandbox are the SDK's
  own, not governed, which is said once at `h.wrap`.
- **An agent tool's own `run_config` no longer escapes the harness**: its child run gets the
  model route, the day, a made-up tool's error and the stall watch. Messages steered into the
  conversation are no longer given to a child's model calls.
- **An `Agent` subclass of your own is wrapped** (it was refused). A `RealtimeAgent` or a
  `VoicePipeline` is refused with what to do instead.
- **The SDK's own tracing is warned of, once, at `WARNING`** (it was `INFO`): it exports tool
  inputs and outputs to OpenAI unless turned off; the message names the switches.
- **"Allow for this conversation" sticks for the SDK's own `needs_approval` tools**: the tool's
  later calls run unasked in the run (the SDK's `always_approve`) and in the conversation's
  later runs.
- **An MCP server that retries itself owns its tries** (`max_retry_attempts`): the harness's
  read retries no longer multiply them.
- **An edited computer action runs only an action of the SDK's computer interface**, with
  that action's arguments. An approver's edit (or a hook's rewrite) that names another method
  of your computer object, or arguments that are not the action's, is refused: nothing of the
  computer is called, and the model is told the call was not run.

### Fixed: a conversation's messages one at a time, in the order sent, on every replica

Two messages of one chat that reached two server processes both ran, writing the same thread:
only queued runs (`start`) waited across processes. And a burst of messages in one process
kept its order only by luck. Now a turn of a conversation started with `run`, `stream`,
`serve_chat` or `serve_a2a`, or continued after its answer, takes the conversation's
`concurrency_key` and waits in the conversation's line (`trellis.harness.line`, the one
ordering of a conversation's turns): one turn at a time, in the order the messages were sent,
whichever replica each reaches.

- A queued turn (`start`) holds its place: direct messages sent after it wait for it, and a
  worker claims it only when no turn placed before it runs.
- `interrupt` stops the working run wherever it works, and never works beside it: sent to
  another replica, the message waits until the replica holding the turn has stopped it (at its
  next hold renewal, within 20 s). `steer` to a run in another process waits its turn, said
  once.
- A run cancelled while it waits its turn, from any process, never runs.
- A run waiting its turn that the run store ended (its deadline: `TIMEOUT`) reports what the
  store says: its result and its `RUN_FINISHED` are `TIMEOUT` with the store's error (AG-UI's
  `RUN_ERROR`), and nothing is written. Its refused hold stopped it, and it said `CANCELLED`
  and tried to write that over the store's ending.
- A run waiting behind a turn in another process follows that turn's events (one shared
  stream a run ahead, at most 32 a process, on its own client) instead of polling.
- A turn's earlier turns are read with one listing per ending, never paging past the messages
  still waiting (a burst's waiting turns used to crowd the history out).
- A process killed while it holds a turn frees it once its hold lapses; one killed after
  recording a turn and before holding it, 60 s later.
- The in-process run store (`LocalRuns`) holds a run as agent-runs does: one heartbeat holds
  it for 300 s at most, and the refusal another holder gets does not name the holder. One
  suite of checks (`tests/support/store_contract.py`) runs against `LocalRuns`, the test
  suite's `FileRuns` and agent-runs.
- A turn's place is the run store's: the line orders by `RunRecord.placed_at`, which agent-runs
  decides under the key's lock, and no longer reads every answer of every run in the line to
  recompute it. A store that sends no `placed_at` is a `ConfigurationError` naming the run,
  never a guessed order. `LocalRuns` sets `placed_at` with the same meaning.
- The line is listed by its own key (`concurrency_key=thread:<conversation>`), so another
  user's turns on a thread with the same name are never read (they were, one `get` each, and
  again whenever they moved). It lists the queued runs, then the running ones, so a queued
  turn a worker claims in between is never missed. `RunStore.iterate` takes
  `concurrency_key`, as `RunsClient.iterate` does.

Needs the agent-runs of this release (runs of a key created in their place, `placed_at` on the
run record and summary, the `concurrency_key` listing filter) and `trellis-contracts` with
`RunRecord.placed_at`. The two wire additions are optional and additive. [runs.md](docs/runs.md#queue-order-and-busy-conversations).

### Fixed: what the feature suite against the real services found

`make test-features` (`tests/features`) proves each documented feature's purpose against the
real memory service and agent-runs, models scripted ([docs/research/FEATURE_COVERAGE.md](docs/research/FEATURE_COVERAGE.md)).

- **`trellis doctor` reported every working agent-runs as failing.** Its runs check sent the
  key as a bearer token; agent-runs reads it from `X-API-Key` only, and answered `401`.
- **An A2A card ignored `h.wrap(description=)`.** The card read only the target's own
  description and docstring; it now says what `h.wrap` was told first.
- **A query over a kept CSV of one text column counted its header as a row.** The file that
  `query_result(save_as="csv")` writes for one text column (`line` over its values) was read
  back as lines, its header among them: one row too many. A kept `.csv` is now read under its
  first line whatever its columns hold; `read_file` still shows the file as kept.
- **A memory `504` (its request deadline) is proven handled, against the document that now
  lists it.** The fake memory service answers the middleware's `504 TIMEOUT` before a route
  runs or after a write is stored: a context is asked again and reaches the run (or is a
  warning when it stays `504`), and a turn stored then answered `504` is sent again under the
  same `Idempotency-Key` and kept once (`test_memory_outage.py`, `test_memory_window.py`).

### Changed: Kimi Code runs in a home of its user's own; a team's allow rules no longer stop the run

Every run of `kimi()` that is not sandboxed starts Kimi with `KIMI_CODE_HOME` set to a
folder of the run's tenant and user (`$XDG_DATA_HOME/trellis/kimi/...`, mode 0700): their
sessions, Kimi's logs and caches are theirs alone. It is an overlay of the team's Kimi home:
login and setup are linked, and `config.toml` is the team's with an `ask` rule added for
each `allow` rule, so a call a team rule allows is asked about and governance decides
(before, such a run was refused). A config whose rules are written inline is still refused.
Sessions are now kept per user on the worker, not in the team's `~/.kimi-code/sessions`.

### Added: a conversation's Kimi Code process stays between its turns while work in its background goes on

Kimi's background work (`Agent` with `run_in_background`, a `Bash` command run in the
background) died with the attempt: the `kimi acp` process ended when the turn did, and a
background sub-agent's child run ended `SUCCESS` with its launch text. A conversation's
process is now kept while a task is at work or Kimi's own turn for one that ended is under
way (`bridges/acp_live.py`, on the machinery Claude's live session uses: `bridges/live.py`).
A background sub-agent's child run stays `RUNNING` until Kimi's log says its task ended,
then ends `SUCCESS` or `ERROR` with its result; its calls are governed in its own run; what
it asks a person is asked in the conversation's next turn. A process that crashes, idles
past the limit or is held by another worker ends its runs saying so
([docs/frameworks/kimi.md](docs/frameworks/kimi.md#background-work)). A sub-agent Kimi goes
on with (`Agent(resume=...)`) is a child run named by the type it was started with.

### Fixed: Kimi Code's own configuration cannot turn the approvals off

Kimi's `config.toml` can start every session approving on its own (`default_permission_mode =
"auto"` or `"yolo"`) or in plan mode (`default_plan_mode = true`), and Kimi's ACP server still
reports the session as `default`. The harness set a session's mode only when the target named
one, so with such a config Kimi asked about no call and governance saw none: a `Bash` command
ran with nobody asked. Every session a run opens (new, resumed, loaded, forked) is now set to
the mode that asks before its first prompt, its plan mode kept as the session has it, and
Kimi's own log of the session must confirm it or the run fails without sending a prompt
([docs/frameworks/kimi.md](docs/frameworks/kimi.md#the-session-mode)).

### Fixed: a user's message that starts with "/" is never a Kimi command

Over ACP a prompt whose first block starts with `/` is a command of the agent's (Kimi's
`/compact`, `/status`, `/skill:<name>`; any other answers "Unknown ACP command"), run with
no model turn. A run's prompt usually has a block of the harness's before the user's
message, but a sandboxed run with no memory context did not: there a user typing
`/status of my order?` ran Kimi's command instead of asking the model. The user's message
no longer starts the prompt's first block in any run.

### Added: Kimi's plan is a run event

Kimi's todo list reaches an ACP client as its plan (`session/update` `plan`), which the
harness dropped. Each state of it is now a `CUSTOM` event named `plan` with Kimi's entries.

### Fixed: a turn Kimi could not finish fails the run, with Kimi's reason

Kimi answers a prompt whose turn failed (its provider's error, past Kimi's own retries)
`end_turn`, as it answers a finished one, and says why only in its log. Such a run ended
`SUCCESS` with no answer, or with the half answer that came before the failure. The run now
fails with Kimi's own error (its code, the provider's status), read from the log's
`turn.ended`.

### Fixed: a sandboxed Kimi command is recorded with its output

A sandboxed run's `Bash` runs in the client's terminal, and Kimi's last update of the call
names the terminal and carries no output, so the call was recorded (journal, memory, events)
with an empty result. It is recorded with what its terminal said.

### Changed: Kimi Code neither updates itself nor reports usage under the harness

`KIMI_CODE_NO_AUTO_UPDATE=1` and `KIMI_DISABLE_TELEMETRY=1` are set for every run of
`kimi()`, whatever the agent's `env` says (it is told why, as for scheduling and tower
mode): an update would move Kimi past the tested version while it serves runs, and its
telemetry sent the tenants' usage to Moonshot.

### Changed: Kimi Code 2.6.2 (was 2.1.1)

The tested range of `kimi` is now `>=2.6.2,<2.7` (`compat.BINARIES`); 2.1.x is refused.
What changed in Kimi between the two, and what the harness does with each:

- **Swarms do not run over ACP.** Since 2.3.2 `AgentSwarm` runs only in Kimi's swarm mode,
  which only its user turns on in its own terminal; Kimi's ACP server has no mode, option or
  command for it. Kimi still offers the tool and answers a call with `Swarm mode is off...`:
  the run goes on, and the child run opened for each member ends `ERROR` with Kimi's words.
- **Kimi's `allow` rules apply.** Since 2.6 the `[permission]` rules of Kimi's `config.toml`
  (and a project's `.kimi-code/local.toml`) apply over ACP: a call an `allow` rule covers
  runs without Kimi asking, and ACP gives a client no way to be asked first. A run whose
  Kimi holds such a rule is not started: it fails before the first prompt, naming the rules.
- **A background sub-agent's launch is read from Kimi's log.** 2.6.2 sends no update of the
  result of an `Agent` call that launched its sub-agent in the background, so its child run
  stayed `RUNNING` for ever. The launch is now Kimi's log's `task.started`, with the call it
  is the task of; a sub-agent that asks permission before the turn took its launch is still
  decided in its own run.
- **Kimi's own turns** are read from its log's `turn.prompt` (2.6.2 writes no
  `agent.turn.started`), and a usage record's cache counts may be absent.
- **Unchanged, pinned by tests on 2.6.2:** plans are reviewed by a person, every question
  reaches the person, `Write`/`Edit` inside a git working tree are approved by Kimi itself,
  the schedule tools are refused when called (Kimi's `[tools] disabled` takes them off the
  model's list), tower mode stays off.

### Changed: "Allow for this conversation" on a call Kimi Code asks about is Kimi's approval for its session

A call Kimi asked about offered approve or reject only, and Kimi's own "Approve for this
session" was never chosen, so a conversation asked again about each call. The person is now
offered the choices of a tool the harness runs (allow once, allow for this conversation,
deny); "for this conversation" answers Kimi with its session approval and covers the tool's
later calls in the conversation, in this run and its later runs. `bridge.permitted` and
`bridge.asked` take `kept=` for a framework that can keep an approval for its own session.

### Fixed: a Kimi sub-agent's call is approved with its arguments, and every question Kimi asks reaches the person

- **A sub-agent's call was governed blind.** ACP shows no update of a sub-agent's own call,
  and Kimi's permission request for it carries the tool's name and one line that cuts a
  command at 50 characters. The person was asked to approve `{"request": "Requesting approval
  to Running: <the first 50 characters>"}`, a catalog rule's `approve_when` saw no command, and
  a read-only command could not be told from a write. The call is now decided with what Kimi
  shows its own user of it, read from Kimi's log of the session (`interaction.request`): the
  whole command and the folder it runs in, a written file's path and content.
- **Questions two to four of an `AskUserQuestion` call were dropped**, with the options'
  descriptions and the several-picks kind. Kimi sends them all only to a client that takes
  forms (ACP's `elicitation/create`); the harness now says it does, and the form is the run's
  question, as an MCP server's form is (`tools/elicit.py`).

### Fixed: a plan Kimi Code presents is reviewed by a person, with every option

Kimi asks its user to review every plan (`ExitPlanMode`): the plan, an option for each
approach, `Revise` and `Reject and Exit`. The harness treated the request as a read to let
through and answered with the first option that allows, so a plan was approved by nobody and
its first approach chosen. A permission request that offers a choice of the agent's own (two
options of one kind, where a call's request has one way each to allow and to refuse) is now
the agent's question to its user: the run pauses on one question that shows what the agent
shows (the plan) and every option it offers, and the person's pick is the answer. Kimi's
`AskUserQuestion` over a permission request is asked the same way, so its `Skip` is offered
too. A session Kimi's own `default_plan_mode` starts in plan mode plans as Kimi does.

### Fixed: one question a call, run once, decided once — every adapter, whatever asks

`tests/integration/test_one_question.py` checks, for every adapter and every way a call can
need a person's approval (a tool that declares nothing, a catalog rule, a write, a hook's
`Ask`, an allowance for the conversation or always, the library's own gate: LangChain's and
Deep Agents' `interrupt_on`, OpenAI's `needs_approval` and an MCP server's
`require_approval`, Claude Code's `can_use_tool`, an ACP agent's permission request), on a
run, a stream, a resume on another harness, inside a sub-agent: one question a call, its
body run once when approved and never when rejected, one record of it (journal, memory) and
one count (budget), and its decision fed back once on the run that recorded it. What did
not hold:

- **The same call twice in a turn: the second took the first's answer.** A replayed call
  did not read past the answer it had read, so the next identical call took that answer
  for its own: a function target or a graph without a checkpointer, approving the first
  and rejecting the second, ran both. A framework that goes on from its session (Claude,
  Kimi over ACP) or its saved run (OpenAI's `needs_approval`) does not make the calls before
  the paused one again, but the attempt read the journal from its start: the call made
  again got the earlier call's record (approved, it did not run) or answer (Claude Code's
  question rejected for the second call ran it). The journal keeps what each call read
  (`reads`) and how far the calls before the pause read (`cursors`); a subagent paused in its
  work, which its framework starts again, reads its own again.
- **A rejection is the call's it answered.** In a session that goes on (Claude, Kimi over
  ACP), a person's rejection of a call was taken by the next identical call: rejected, the
  same call made again later in the turn was refused without asking. A rejection now
  belongs to the call its framework named (its call id): that call — made again under its
  id, or still waiting — keeps it, and a new call, identical or not, is asked, as on every
  other adapter and as Claude Code itself does. The stall guard still stops a model that
  makes one call over and over.
- **A subagent started again ran a built-in it had run.** Claude starts a subagent paused in
  its work again: it made its earlier built-in calls again, and they ran again on their
  recorded approval. A built-in that ran is recorded in the journal; made again, it is not
  run, and the subagent reads its result.
- **An OpenAI agent tool's own approval was fed back on the calling run.** The SDK's
  `needs_approval` inside `Agent.as_tool` names the agent tool's child run, which records the
  call, as governance's approvals of a helper's call do.

### Fixed: Claude Agent SDK approvals, spending and live sessions

- **A question a run hook asks is no approval.** A call Claude Code asks about was let
  through without its question when any recorded answer was read while the call was
  decided: a `before_tool` hook that asked a person something else
  (`trellis.current().ask(...)`: a ticket number) let a shell write run unapproved. Only the
  answer to the approval of that call (governance's question, whatever made it ask) spares
  it Claude Code's own question now (`journal.approvals_read`).
- **Closing the harness ends every CLI and every part.** A live session ended its
  background runs (one that waits for a person is cancelled in the run store) before its
  CLI: a run store that failed then left the CLI process running, and `Harness.aclose`
  stopped there — the queued writes, the spans, the MCP sources and the clients were never
  closed. Each session's process now ends whatever its runs' ends meet, and `Harness.aclose`
  closes every part before it raises the first error (any other is logged).
- **A team's own hooks keep their timeout in a live session.** A live session told the CLI
  to wait 24 hours for every hook with no timeout, the team's own too (a hook that hung held
  a turn for a day): only the harness's own hooks, which may wait for a person's answer
  about a background subagent's call, are; a team's keep what they set (none: Claude Code's
  default), as in a process of their own.
- **A paused or cancelled turn is charged its own spending.** A turn that paused before its
  first result and was resumed on another worker was charged the conversation's earlier
  turns again: the session's cost was kept in the first worker's memory only (it is in the
  run's journal from the turn's start now). In a live session, the attempt a pause left lost
  its tokens and model call (its result came after the attempt stopped reading), and what
  a cancelled turn spent was charged to the conversation's next turn: a left turn's result,
  which comes at once when it is interrupted, is its own run's now.
- **The turn limit no longer ends a conversation's background work.** The one last answer
  at `max_turns` ran in a process of its own and closed the conversation's live session
  first, stopping the background subagent the same turn had started (its run `ERROR`). It
  is the session's next turn now, told the limit is reached and its tool calls refused
  (Claude Code's process answers the next prompt after its `error_max_turns` result, seen
  driving the bundled CLI); a turn in a process of its own answers as before.
- **A resume on another worker leaves a background subagent at work.** A turn that started
  a background subagent (kept going by worker 1's live session) and paused was resumed on
  worker 2, which ended the subagent's run `ERROR` ("not taken up again") while it was still
  at work, and started a second CLI process resuming the session worker 1's still held. What
  was handed on is in the run's journal now (`Journal.handed_on`, replacing a set in one
  process's memory): no later attempt ends it on any worker, and a session another worker's
  live session holds is forked (`fork_session`) — the turn goes on on worker 2, the subagent
  on worker 1.
- **A background subagent's harness tool calls are its own in two more cases.** A team's own
  `PreToolUse` hook that rewrote such a call (`updatedInput`) left the call unknown when it
  came with the rewritten arguments: refused for want of a run, or run in the turn being
  answered then. And a tool the process lists that the subagent's run was not offered (the
  hints narrow each run by its own task) failed in the relay ("not enough values to
  unpack"): the subagent is offered what the process lists, so it runs, in its run.
- **A conversation's turn is never served by a stale process.** A worker that served a
  turn kept its session (and its live process) for the conversation's next turn, even when
  another worker had served a later turn meanwhile: that turn was then answered by a process
  that never saw it. A kept session is dropped now when the run store has a turn of the
  conversation started after the last one this process served (`pipeline._served_elsewhere`):
  the stale process is ended and the turn runs as on a worker that kept none — a new session,
  the conversation's turns given as context.
- **The hour turning no longer ends a conversation's live session.** `schedule_task`'s
  description says the hour it is, and a live session served only a turn whose tools were
  listed in the same words: the first turn after the hour turned closed the process and
  stopped its background work (a background subagent's run `ERROR`). A later turn must bring
  the same tools with the same schemas now (`convert.listing`), not the same wording; the
  process keeps the wording it listed as it started. So that a session living for hours or
  days does not tell the model a stale hour (a wrong today-or-tomorrow for "at 9"), each turn
  it serves is told the day and the hour it is with its prompt (`schedules.now_said`, in the
  context the `UserPromptSubmit` hook adds): Claude Code itself says the date once a session
  and again only when the day changes (its `date_change` reminder), never the hour.

### Fixed: what an independent review of the adapters found

- **The run's `after_tool` hooks decide what the model reads of a failed call again.** A tool
  that raised had its error handed back to its framework as it was, whatever a hook made of
  the call: a LangGraph graph's wrapper or `ToolRetryMiddleware` worded it, the OpenAI SDK's
  failure function worded it, and a tool the SDK runs here returned its own result over a
  hook's. Now a failure a hook makes a result is that result, and a failure a hook rewords is
  still delivered as the framework delivers a failed call — raised into the graph (its retry,
  its wrappers and its tool node act on it), told by the SDK's failure policy (which may end
  the run), raised to the SDK as the same error saying the hook's words — the model reading
  the hook's words.
- **A call that asks waits for the calls of its model step however LangGraph runs them.**
  `create_agent` (and Deep Agents) runs each call as a task of its own: the wait for a
  `ToolNode`'s other calls never applied, LangGraph cancelled the write beside the call that
  asked, and the resumed run told the model its effect was unknown.
- **A computer call's actions are one decision.** A batch pressing the same key three times
  was read as a model looping: the third press was skipped, unsaid, and the run marked
  stalled. The same computer call step after step is still stopped, and an action that does
  not run is told to the model in its next call.
- **Two turns of a conversation ending together keep both their tasks** (the carried task
  list), on one server or two, in any order. The file store has no conditional write, so no
  turn writes over another's any more: each keeps a file of its own under the conversation's
  folder (what it read merged with its own state), readers merge every file there, and a turn
  removes the files it read only once its own holds them.
- **A LangGraph graph's retry policy is the only one for its own tools.** The harness tried a
  read whose error may pass again inside each of the graph's tries:
  `ToolRetryMiddleware(max_retries=2)` called the tool 9 times, a node's
  `RetryPolicy(max_attempts=3)` 9 times. A graph's own tool is now tried once by the bridge,
  and tried again around the graph's handling of its error only where the graph did not try
  it again itself — seen as it happens: a wrapper running the call a second time, or a retry
  policy of its node that retries the error. `ToolRetryMiddleware(max_retries=2)` and
  `RetryPolicy(max_attempts=3)` call the tool 3 times; under a wrapper that only handles the
  error (`ToolErrorMiddleware`, Deep Agents' file middleware, `ReAct`'s `GovernTools`), or none,
  the harness's 3 tries stand — one call of the run, as before, its tries its attempts: one
  start and one result on the stream, one record, one count against `max_tool_calls`, one
  question for a call that asks, and the `on_error` hooks told once if its last try fails
  (the `after_tool` hooks see each try, whose words the graph's handling of it carries).
- **An OpenAI function tool's own `timeout` is always that tool's timed-out call.** Counted
  from when its task began, a call whose task began late (another call holding the loop) was
  recorded as cut by a cancelled run, its start left open; it is counted from when the SDK
  made the call, as the SDK counts it.
- **One call, one question.** A person's answer about a call covers its framework's own tries
  of it again (a `ToolRetryMiddleware` retrying a failed irreversible call was asked about a
  second time); an edited call, or the same call of a new model step, is asked about anew.

### Fixed: a call across a run's attempts, and a turn while memory is slow or down

Four findings of the user-scenario suite (SCN-2, SCN-3, SCN-4, SCN-6), each tested in process
in `tests/integration/test_scenario_fixes.py`:

- **Writes to memory were lost when the memory service was down for more than a few seconds.**
  A background write had three tries half a second apart; once the memory client's circuit
  opened each try was refused at once, and with no spool (none in a container) transcripts,
  tool records and outcomes were "failed and is lost". While the circuit is open a write now
  spends no attempt: it waits the circuit's cool-down, queued, and is sent when the service is
  back — however long that takes, bounded by the queue (10,000 writes; past it a write is
  spooled or lost and reported, as a full queue's always was). **A write now has six attempts,
  not three**: one more than the five failed calls that open the circuit, so the first write
  of an outage is still trying when it opens. Still lost: what waits in the queue when the
  process is killed, with no spool what a clean stop cannot deliver in 10 s, and a write that
  fails six times while the service answers other calls ([memory.md](docs/memory.md)).
- **The next turn was answered without the turn before when memory took more than 5 s to keep
  it.** Where memory's window comes as messages (LangGraph's graphs, `ReAct`), the
  conversation's latest turns memory does not hold yet are added after it from the run store
  (each one's question and answer), on whichever server the next turn runs; matched by message
  id, so a turn memory holds is never given twice; with nothing in memory's window, the run
  store's newest turns (at most 10, within the conversation's budget). A chat message's
  `run_record` in memory now carries its `message_id`. One listing of the run store per turn
  of a conversation.
- **A call with no framework id had a different id in a later attempt, or another call's.**
  A call a graph's node or a function makes itself was `<run>:<step>`, the step counted per
  attempt: after a resume a checkpointed graph's payment took the id of a lookup made before
  the pause. It is `<run>:<digest of the tool and arguments>:<which time>` — the call's
  idempotency key — in every attempt. **The format of these ids changed**; a framework's own
  call ids are as they were.
- **A call replayed after a resume was announced again** (`TOOL_CALL_START`…`TOOL_CALL_RESULT`
  with `cached`), so a run's event log, a reconnecting AG-UI client and a thread's replay
  showed it twice. A replayed call emits nothing: the attempt that ran it announced it. The
  AG-UI activity line counts a run's calls across its attempts on the replica that served them.

### Fixed: a tool result shaped like the journal's record of a call is its result

A run's journal kept a call's output bare and an outcome that was none (a timeout, an unknown
effect) under the key `trellis_outcome`; a tool that returned a dict of that shape — third-party
JSON passed on — was replayed as the harness's record after a pause: every resume of the run
failed, or the tool's author chose the replayed status and metadata (security review, SEC-R-5).
Every call's record is now kept in an envelope (`trellis_record`: status, output, metadata) and
read back from those three fields only, so an output is never read as a record. A journal
written before this release is still read (a run paused before the upgrade); a server of the
release before does not read the new shape: resume a run where it paused, or upgrade every
server before resuming.

### Fixed: a run that fails leaves no child `RUNNING`

A run whose model call stalled ends `ERROR`; a helper its framework had open in the foreground
(a Claude subagent) was let go of as for a pause and never ended: `RUNNING` for ever, held by
nothing (architecture review, ARCH-1). A run's open children — helpers, sub-agents' runs — now
end with it whatever its final status, once, where the run is concluded: with its status and
error when it failed or ran out of time, cancelled with its reason when it was cancelled, and
cancelled ("the run that started it ended first") when it answered without them. A child handed
on to its conversation's session (a Claude subagent working in the background) still goes on.
One listing of the run's children at the end of every run.

### Changed: what a turn costs the run store and the journal does not grow with the conversation

- A call its framework ran itself (Claude Code's built-in tools, a provider's hosted tools, an
  ACP agent's) is journaled as the stream previews its result (2,000 characters), not whole:
  200 calls of 10 KB kept 2 MB in the journal and every pause checkpoint. Whole still while a
  subagent works in the foreground — started again after a pause, it reads its calls' results
  again (performance review, PERF-8).
- Whether another server served a turn of the conversation since this one's last is read from
  the newest runs only: two requests whatever the conversation's length, not one for each of
  up to 50 turns (PERF-6).
- The turns memory does not hold yet are read from the run store one run each; the turns it
  holds are not read.

### Fixed: two failures a busy machine showed

- **A wide table can be queried.** Typing a saved result asks every column whether a cell
  says it holds no value (`NA`, `N/A`, `-`...); asked as `IN` a list of words, DuckDB made
  each column's question a join of its own, and the statement that casts every column ran
  out of the database's 512 MiB: a CSV of 200 columns (of one row) could not be queried, and
  one of 67 failed now and then. The question is one regular expression a column now
  (`query._missing`): a table of a thousand columns loads.
- **A sandbox is deleted once.** The reaper (in the background, when a process makes a
  sandbox) could list a sandbox whose run had just ended in the same process while that
  run's end deleted it, and delete it again: two deletes of one sandbox at once, which a
  provider may refuse (stopping the reaper's round, and logging the run's end as not
  deleted). Whichever begins first deletes it; the other passes it over.
- **A Claude live session waits for its own turn for a finished task.** When a background
  task ended while no turn was served, Claude Code runs a turn of its own for it as soon as it
  gets to it; the session counted as idle from the task's end, and closed (its process with
  it) if that turn had not begun in time, or ran long: what the turn said was lost to the
  conversation. Such a turn under way is work now (`LiveSession.injected`), and one due —
  from the task's end until the turn begins — is waited for 30 seconds at least
  (`LiveSession.due`, `SETTLE_SECONDS`) before the session counts as idle.

### Fixed: a graph's own tools, as LangGraph and Deep Agents have them

The LangGraph adapter was checked feature by feature against the installed libraries
(LangGraph 1.2, LangChain 1.4's `create_agent` and its middleware, Deep Agents 0.7): each
feature run through the harness with a scripted model, 76 tests in
`tests/integration/test_langgraph_library.py`, `test_create_agent_library.py`,
`test_deepagents_library.py`, `test_tool_updates.py` and `test_tool_errors_library.py`. Most
worked as the library gives them. Five did not:

- **A tool's error reaches the graph's own handling.** The harness records a failed call and
  handed the graph a failed result in the error's place, so nothing of the graph's that acts
  on a tool's error ever saw one: LangChain's `ToolRetryMiddleware` never tried again,
  `ToolErrorMiddleware` never worded the error, the `except` of a `wrap_tool_call` wrapper
  never ran. The call is recorded as before and the error is raised again as the tool raised
  it. An error nothing handles is, as before, the failed call's result the model reads (the
  run goes on). The tries a wrapper makes of one call are not counted as a model repeating a
  call (the stall guard stopped the third).
- **A tool's `Command` is the graph's again when its call is replayed.** A call answered
  from the journal gave the graph the message the model had read and dropped the state
  update the tool had returned with it: after a resume without a checkpointer, what a Deep
  Agent's sub-agent had written was gone (`task` returns its files as a `Command`), and so
  was any state a tool of the graph's own had set. The journal keeps what the tool returned
  with the call's record.
- **A list of `Command`s and messages returned by one tool is applied.** The harness gave the
  graph one message in its place, and no update was made.
- **A call that asks waits for the calls a `ToolNode` runs beside it.** The node stops at the
  first call that raises and leaves the others running: a write beside a call waiting for an
  approval ended after the run's pause was recorded, and the resumed run told the model its
  effect was unknown ("interrupted by a crash"). (This missed `create_agent`, which runs each
  call as a task of its own: fixed above.)
- **A Deep Agent with a `mode="fork"` sub-agent is wrapped.** `h.wrap` never returned: a fork
  runs the graphs it is one of, and reading the sub-agents' file tools went round.

Four more where the harness restricted what the library does:

- **An error nothing of the graph handles fails the run**, as it fails the graph without the
  harness (`ToolNode(handle_tool_errors=False)`, `create_agent`'s default,
  `ToolRetryMiddleware(on_failure="error")`, a wrapper that raises it again): the run ends
  `ERROR` with the tool's error, as any graph's error ends a run, and the call is recorded as
  failed. It was turned into a failed result the model read. A graph with the harness's
  middleware (`ReAct`, `middleware()`: `GovernTools`) keeps the harness's documented rule:
  the model reads the failure and the run goes on.
- **The graph's own text for a failed call is what the model reads**: a `ToolNode`'s
  `handle_tool_errors` text reached the model as `"<tool> failed: <text>"`. The run's
  `after_tool` hooks still have the last word (for an error the tool raised, only since the
  fix above).
- **What a node writes to LangGraph's `custom` stream mode is on the run's events**:
  `get_stream_writer()` (and a middleware's `runtime.stream_writer`) writes are `CUSTOM` events
  named `custom`, the write in `value` (AG-UI's `CUSTOM` event), from `agent.stream` and
  `agent.run` alike. `agent.run` reads the graph with `astream` (the `values` and `custom`
  modes), as `ainvoke` does.
- **A decision the graph makes again is not a model repeating itself**: the stall guard counts
  the same call made again only when it comes from another decision — for LangGraph, another
  task or another call id (`Runtime.deciding`). A node its `RetryPolicy` ran a third time had
  its harness call refused as a stall.

### Added: a background task of Deep Agents' async sub-agents, found again in later turns

Deep Agents' async sub-agent (an `AsyncSubAgent` in `ReAct(subagents=)`, or its
`AsyncSubAgentMiddleware` in a graph of your own) runs a task on a server of yours while the
chat goes on. Deep Agents keeps its list of tasks in the graph's state, and a graph the
harness runs on its run's thread starts each turn with a new state: the task started, and
the next turn's `check_async_task` was refused its id.

- **The list goes from a conversation's turn to its next one** (`adapters.langgraph.CARRIED`:
  the one place that names the channel), per user, thread and agent, a cancelled turn's too —
  for `ReAct`, for a graph built with `middleware()`, and for one with neither `middleware()`
  nor a checkpointer, whose list is read from the state each turn ends with. A graph with a
  checkpointer of its own keeps it in its thread, as before.
- **Across servers and restarts.** The list is kept in the process that ran the turn and in
  the file store (`TRELLIS_FILES_URL`), under `.carried/<tenant>/<user>/<conversation>/<agent>/`,
  which no listing of a user's files shows: the next turn has it after a restart, and on
  another server when the servers share the store (unset, it is a folder on the server's own
  disk). Deep Agents' record of each task and nothing else, at most 256 KiB for a
  conversation; a store that cannot be read or written is said in the log and the list stays
  in the process. Nothing is added to a run's record, to agent-runs or to the memory service.
- **Turns that overlap lose no task.** What a turn ends with is merged into what is kept,
  task by task, instead of replacing it: a turn approved after the conversation's next turn
  ended, or a worker's turn still running while another ends, each keep their tasks. (Two
  turns ending at the same moment could still lose one's: fixed above.) A turn
  that waits for an approval has its list kept as it pauses: the task it started is listed
  by the next turn meanwhile, and is still found, cancelled, when the turn is cancelled at the
  approval.
- **The five task tools say what they do** where the harness says it of Deep Agents' own
  tools: a status check and the list are reads; a start, an update and a cancel are writes,
  announced and not asked about (the tool catalog still comes first). A write's result is
  declared the record of what was done, not a value that changes: with memory on, an earlier
  start in a later turn's history was marked "out of date: call start_async_task again",
  which invited a second task; it is left as it was said, and a status check's is still
  marked.

- **Each task is a child run of the turn that started it** (`bridges.async_tasks`): its
  task's id, server and graph recorded, held in the run store while it runs (no polling), and
  ended `SUCCESS`, `ERROR` or `CANCELLED` when a later check, list or cancel says how the task
  ended, on any server that shares the run store.
- **A cancelled turn cancels the tasks it started**, on their server through Deep Agents' own
  `cancel_async_task` and as runs — cancelled while it works, at its approval, or taken over
  by a newer message — where they ran on.

Not in this release: nothing tells the chat when a task ends (the model checks in a later
turn); a graph with neither `middleware()` nor a checkpointer loses the task of a turn
cancelled after its start (the task is cancelled with it). See
[docs/frameworks/react.md](docs/frameworks/react.md#a-task-in-the-background).

### Changed: Claude Code through the harness as Claude Code does it, governed and isolated

`claude-agent-sdk` 0.2.182 (Claude Code 2.1.325), from 0.2.160.

- **A user's text is text.** The run's input is sent with the SDK's `verbatim_prompts`: an
  `@/path` in a message read that file of the worker, and a `/command` ran, neither governed
  nor recorded. `framework_options={"verbatim_prompts": False}` sends a slash command on
  purpose.
- **Each tenant's user has a Claude folder of their own** (`CLAUDE_CONFIG_DIR`), and Claude
  Code's auto memory is off (`CLAUDE_CODE_DISABLE_AUTO_MEMORY`): runs on one worker shared
  `~/.claude` — its settings, sessions and memory files. The agent's own `settings`,
  `skills`, `plugins` still apply; a folder set in the options' `env` stands.
- **A call governance cannot decide does not run.** An error in the harness's `PreToolUse`
  hook left the call to Claude Code's permission mode (it ran under `bypassPermissions`).
  The hook refuses such a call, and its matcher is `on_failure="block"`.
- **Every tool of Claude Code 2.1.325 is declared by what it does** or is not offered:
  loading a deferred tool and waiting for MCP servers are reads, a shell, a worktree, a
  published page and a claude.ai project are writes, `RemoteTrigger` is off with the
  schedules and `ListAgents` with `SendMessage`; names the CLI no longer has are gone.
- **Messages from other Claude sessions are refused** (`crossSessionInbound: refuse` in the
  settings sent to the CLI): every Claude Code on a worker is one OS user's, so another
  tenant's session could send a turn into this one.
- **What Claude Code asks its user, a person is asked**: leaving plan mode, `WebFetch`,
  `WebSearch` and a `Skill` ran unasked as reads. A rule for the tool in the catalog lets it
  run.
- **At its turn limit a run ends `PARTIAL`** with what Claude said, as Claude Code ends the
  query (`error_max_turns`); the one more paid query for a last answer is gone.
- **An approval is carried for the call it answered only** (SEC-R-7): with no call id from
  the CLI the carry fell back to the tool's name, so one approved `Bash` let every later one
  through unasked. Only a real id is carried, and it is dropped when the call ends.
- **A conversation's kept process names no single run to the gateway**: it sent its first
  turn's run id and `traceparent` with every later turn's model calls (booked to the wrong
  run). It carries the dimensions that hold for all its turns.
- **No more than 16 kept Claude processes in a server process** (PERF-3): the cap was
  checked before the process started and counted per agent, so a hundred first turns at once
  kept a hundred. The place is taken first and counted over all agents; the idle session
  that gives its place is the one used longest ago of the user who holds the most.
- **A harness tool's call in a kept process is the run's its id names** (ARCH-16): two
  background runs making the same call with the same arguments were told apart by "the first
  that matches". Claude Code names the call in the MCP request (`_meta`), which the
  `trellis` server now reads (the `claude-agent-sdk` extra pins `mcp>=2.2,<3` for it).
- **The team's hooks answer before governance decides.** Claude Code asks all `PreToolUse`
  hooks at once: governance decided, and the run recorded, the arguments the model gave
  while the call ran with the ones a team's hook rewrote; a call a team's hook refused was
  still put to a person; and the record kept the result a team's `PostToolUse` hook had
  replaced. The harness's hooks now wait for the team's about the same call.
- **What Claude Code says beside its replies is on the run's stream**: its rate limit, a
  retried model call, a compacted context, a model fallback, a session-store miss and a
  failed reply were dropped; each is a warning with its own code.
- **A conversation reset is charged what the session cost since** (ARCH-13). A result
  carries its session's running cost, which Claude Code zeroes when the conversation is
  replaced: a turn in a process of its own counted the lower total as nothing spent, so the
  spend escaped the run's budget. One `SessionCost` owns the rule for a query and for a
  kept process: all of a total lower than the last seen is charged.
- **A read is not answered across a write.** A query run again from its prompt (or a
  subagent started again) made a `Read` again and was answered with what it had returned
  before a later `Write` of the run. The journal drops the reads a framework ran itself when
  a write of the run runs: such a read runs again; a write still runs once.
- **The team's hooks run between a kept session's turns.** With no turn under way every
  hook of the team's own was answered for it and never run: `Stop` and `UserPromptSubmit`
  of the turn the session runs by itself, a `SubagentStop` whose run had ended, the
  `PreToolUse` of a call nobody could decide. They run as Claude Code runs them, once.
- **Claude's reasoning and the tools the API ran are on the stream and recorded**: a
  `thinking` block is a `reasoning` event (its text; never its signature, nothing to
  memory), and a server tool's use is a call of the run, recorded as a read.
- **Options with no `system_prompt` keep none** (the SDK's default): the line about
  `outputs/` made it a custom prompt. It goes with the turn's context there, and after the
  prompt where the options have one.
- A resumed attempt is not cut at the options' `resume_session_at` again; the journal's
  session store lists a session's subagent transcripts (`list_subkeys`); the live tests'
  skip finds the bundled CLI.

### Fixed: the Claude Agent SDK's features through the harness, each tested on both paths

Driving the bundled CLI (2.1.283) against a scripted model showed what it sends, and where a
wrapped agent did not get what the SDK gives:

- **Subagents.** Claude Code runs a subagent in the background unless its call says
  otherwise. In a run with no conversation its child run ended at its launch, `SUCCESS` with
  the launch text, and its calls were recorded under the run: it now stays open until its
  task ends (`SUCCESS` with what it said; `ERROR` when it failed, was stopped, or the process
  ended first), and says so on the run's stream (`helper_finished`; a conversation's
  background subagent too, while the turn that started it is still answered). Two subagents
  of one type at work at once each record their own calls (by the task's id, `agent_id`,
  not the type's name). A subagent's forwarded text is no longer streamed as the run's.
- **Spending.** A result's cost is its session's running total and its usage the main
  agent's own. A query whose session ran a turn of its own, the last answer at the turn
  limit, and a conversation's turn in a process that resumed the session were charged the
  total again; each is charged what the cost grew by (the journal keeps the session's cost
  across attempts). A subagent's replies' tokens count toward the run's budget.
- **`max_budget_usd`** is Claude Code's cap on what one process spends: options with one run
  each turn in a process of its own again, so the cap stays a query's and a conversation
  goes on past it.
- **One call, one question.** A tool that says nothing of what it does asked a person
  twice for one call: governance's question, then on the resume Claude Code's own. The
  second is not asked — whatever made governance ask (the tool's risk, a catalog rule, a
  hook's `Ask`, a rule about the arguments a hook rewrote), the main agent's call or a
  subagent's.
- **Claude's own tools.** Its task list (`TaskCreate`, `TaskGet`, `TaskList`, `TaskUpdate`:
  `TodoWrite`'s successors), `EnterPlanMode` and `StructuredOutput` (`output_format`) asked
  a person on every call — a structured answer paused its own run. They run, as `TodoWrite`
  does.
- **Slash commands.** A turn the CLI answered itself (`/compact`: no reply of the model's
  in it) ended `ERROR` as a run with no answer; it ends `SUCCESS` with an empty answer, as
  any framework's run no model replied in. A blank reply of the model's still ends
  `ERROR` (`NO_ANSWER`).
- **Deadlines.** A native helper's child run (a Claude, Deep Agents or OpenAI Agents
  subagent) is recorded with the deadline of the run that started it, as a sub-agent's run
  is: agent-runs ends one a killed server left `RUNNING` by then.
- **Sessions.** Options with `session_id` failed when a pause resumed them (Claude Code
  takes it with `--resume` only to fork), and options with `continue_conversation` failed at
  once (the SDK asked the journal's store for the latest session): both work.
- **Dynamic workflows.** The bundled CLI offers `Workflow` with no flag: one background
  task (`local_workflow`, no `is_backgrounded`) whose agents have no task of their own, an
  agent's first call reaching the harness before any frame names it. The launch asked a
  person as an undeclared tool, and its agents' calls were taken for the main agent's. A
  workflow is now one child run, kept as a background subagent's and ended as its task
  ends; its agents' calls are its run's by their kind (`workflow-subagent`) while it is the
  one at work, and, while several are, those of a run the workflows share (`workflows`, a
  child run of the turn that made them concurrent), which decides them in and between turns
  — a person's question asked once, an approved call run once — and records them marked
  with the agent that made them.
- **Messages to other agents.** `SendMessage` resumed a finished background subagent as a
  new task no child run held, or reached another Claude session: it is disallowed, as the
  schedules are, with the agent-teams tools older CLIs have (`TeamCreate`, `TeamDelete`;
  2.1.283 has none and `CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS` changes nothing it sends).

Tested through the harness on the query path and in a live session: every hook event of the
options' own, `can_use_tool` with its suggestions and permission updates, every option's
flag, the system prompt and thinking forms, structured output, partial messages, the session
options and the SDK's errors. What stays as it is:
[docs/frameworks/claude-agent-sdk.md](docs/frameworks/claude-agent-sdk.md#limits).

### Fixed: a run's open children end with it when it runs out of time or is cancelled

A run that ended `TIMEOUT` left a helper a framework had spawned in the foreground (a Claude
subagent, a Deep Agents `task`, an OpenAI agent tool) `RUNNING` for ever, and a sub-agent's
child run working inside one of its calls ended `CANCELLED`, as if its caller had gone away;
a run its worker was asked to stop, or whose caller went away, left its helpers `RUNNING` too.
Where the pipeline ends the run out of time or cancelled, its children still open end as it
did (`pipeline._children_ended`): `TIMEOUT` with the run's error, or `CANCELLED` with its
reason, and their children with them. A sub-agent's run its parent's clock cut off leaves its
ending to its parent. A Claude subagent working in the background of its session, handed on
past the turn that started it, is not ended with that turn (`Journal.handed_on`).

### Fixed: the runs a killed server was executing are ended, not left `RUNNING`

A run the harness executes in its own process — a turn of `run`/`stream`/`serve_chat`, a
resumed one, a sub-agent's child run, a helper a framework spawned (in the foreground or in
the background, as a Claude subagent working in its session) — is started, not claimed from
the queue, so no lease said when nothing worked on it: a server killed with it (a crash, a
restart) left it `RUNNING` for ever unless it had a deadline or agent-runs a maximum working
time. Every such run is now held in the run store while it executes (`holding.Holds`, one
place: `pipeline.attempt` for every attempt, `bridges.helpers` for the helpers open in it,
`claude_live.Background` for a background subagent's run between its attempts): agent-runs'
heartbeat naming the harness (`Harness.holds.name`), every 20 s for 60
(`holding.HOLD_SECONDS`), renewed however long the attempt takes. When the server dies the
holds stop and agent-runs' ticker ends each run `ERROR` (`holder_lost`) once its hold lapses,
never queueing it. A run that waits for a person is not held (a pause lets go of it, and of
the helpers open in it, which wait with it); whichever server continues it after the answer
holds it again. A run a worker claimed keeps its lease, and takes no hold. `LocalRuns` holds
the same way and ends a lapsed hold at its next claim, as it requeues a lapsed lease.

A background subagent's question a killed server left waiting, answered in the
conversation's next turn on another server, could continue nothing (its task went with the
server's Claude session) and its run was left `PAUSED`, the answer lost. The turn now records
the answer on that run and ends it `ERROR` (`holder_lost`, `claude_live.GONE`), and is told so
(`claude_session`). An answer reaching such a run through the run store alone is ended by
agent-runs (an answered run held when it paused that nobody holds again within 60 s).

The stand-in CLI behaves as the bundled one (2.1.283) does when its SDK's process dies (stdin
closed): with nothing in the background it ends; with a background subagent at work it goes on
to that work's end — a call it makes has nobody to decide it and does not run — then ends.

Needs the agent-runs with holds (an older one answers these heartbeats `409`: nothing is held,
as before).

### Added: a conversation's Claude Code process stays between its turns, with its background work

A Claude Agent SDK turn ran in a CLI process of its own, and the next turn started another
that resumed the session. What Claude started in the background — a subagent with
`background`, a `Bash` command with `run_in_background` — belongs to its process: a
background subagent held the turn open until it finished, a background command ended with the
turn, and an approval ended both. A conversation's turn now leaves its process running
(`bridges.claude_live`: the SDK's `ClaudeSDKClient`) and the next turn is sent into it, so
that work goes on between the turns. A turn ends at the result of its own prompt
(`ResultMessage.origin` none or `human`), never at one the session injected for a finished
task; a pause ends the turn and keeps the process, and the resumed attempt is sent into it;
cancelling a turn stops that turn only (Claude Code's own interrupt stops its background work
too, so with any under way the turn ends at its next tool call instead). Each turn's hooks,
permission check and harness tools still run for that turn's run. A background subagent
keeps the child run its `Agent` call started: open until the SDK says its task ended
(`SUCCESS` with what it said last, `ERROR` for a failed task or a session that ended first,
`CANCELLED` for one stopped in Claude Code), its calls decided, run and recorded for that
run — hooks, governance, `can_use_tool`, harness tools — with or without a turn being
answered. A call of it that asks a person pauses that run and waits in Claude Code; the
question is asked in the conversation's next turn, before its prompt, and the answer goes
on to the run (nothing answers a child run directly today). Its limits are the agent's
`run_timeout` and `budget`; past them, or cancelled (`agent.cancel(child_run_id)`), the task
is stopped with the SDK's `stop_task`, that subagent only. The process's running cost is
shared at each result by the tokens each used, so a subagent's work between two turns is
charged to its run and the next turn its own. Any other call made between two turns (the
main agent's, in a turn the session injected) has no run and is refused, not run unchecked,
and the next run says so (`claude_session`). With no live process (a restart, another server, one closed for being idle, a
run with no `thread`) a turn runs as before, resuming the session from the journal, which
holds what was mirrored between the turns too. Limits and what is not kept:
[docs/frameworks/claude-agent-sdk.md](docs/frameworks/claude-agent-sdk.md#conversations).
`TaskStop` (a write) and six tools that only list or look up (reads) have a declared risk;
they asked a person on every call. Claude Code's own schedules (`CronCreate`,
`ScheduleWakeup`) stay off: a turn they fire has no run.

### Fixed: a Claude subagent is one child run when the run store takes time to answer

Claude Code says a subagent started two ways, its `Agent` call's `PreToolUse` hook and the
message that carries the call, and each started the helper by the call's id. With a run
store that takes time (agent-runs, over HTTP) the second came while the first was still
being recorded and started a second child run of the same subagent, which then ended at
once. A helper's start now takes its key one at a time (`bridges.helpers.Helpers.start`).

### Fixed: OpenAI Agents and ACP features that did not work through the harness

Each of the two libraries' own features was run through a wrapped agent with a scripted model
(`tests/integration/test_openai_agents_features.py`, `test_openai_agents_mcp.py`,
`test_acp.py`, `test_function_agent.py`); five did not work and do now:

- **An SDK approval inside an agent tool.** A `needs_approval` tool of an agent called as a
  tool (`Agent.as_tool`) paused the run, and every approval paused it again: the agent tool's
  unfinished call was journaled as done, so the resume replayed it and the run inside never
  continued. The call is now a pause to the bridge while the SDK holds its run waiting, its
  child run stays open, and the approval (or rejection) continues it, from another worker too.
- **The run's own `RunHooks`.** `framework_options={"hooks": ...}` was refused; the SDK's
  `RunHooks` are now called beside the harness's own (which still count every reply toward
  the budget). `starting_agent` and `input` stay the harness's.
- **An MCP server's resources.** The governed copy of an agent's MCP server answered
  `list_resources`, `list_resource_templates`, `read_resource` and `cached_tools` with the
  SDK base class's defaults; they are the server's own.
- **A shell tool's approval.** The SDK's approval of a call with no arguments of that name (a
  `ShellTool`'s commands) showed the person an empty call: it shows the call as the model
  made it.
- **One question for one call (ACP).** A call of an ACP agent's own that declares nothing (a
  tool of Kimi's own MCP servers, any tool of an agent with no profile) asked a person twice:
  governance's question, then the agent's. `bridge.permitted(..., framework=)` asks the
  framework's question only when no person was just asked about the call. An agent with no
  profile is named "the agent" in it, not Kimi Code.

Then, closing what was left:

- **The tools the SDK runs on this machine** (`ShellTool` with a local executor,
  `LocalShellTool`, `ApplyPatchTool`, `ComputerTool`, `CustomTool`) ran with no governance
  and no record: an `rm -rf` the model asked for ran unseen. Each call now goes through the
  bridge where the SDK hands it to the tool's code (`tools.convert.openai_local`): governed
  (one that declares nothing asks; the person sees the call), journaled, recorded, counted;
  reject and edit work; a call the tool's own `needs_approval` held is asked about once.
- **A `handoff(agent, ...)` object's agent** ran ungoverned: it now hands off to the governed
  copy of its agent (read from the SDK's `Handoff._agent_ref`, checked at `h.wrap`).
- **A tool's failure** the SDK formats is recorded as a failed call; **its own timeout** as
  that tool's call that timed out (it said "the run was cancelled"); **`failure_error_function
  =None`** (a function tool's, an MCP server's, an agent tool's) ends the run with the error, as the SDK does; an agent tool that fails under the default policy is a failed child run whose caller reads the SDK's default text (it read the harness's `check failed: ...`).
- **A call that pauses inside** (a question in a tool, an approval inside an agent tool)
  counted twice toward `max_tool_calls`: once now.
- **A `session_input_callback`** that put the earlier turns after the new input got the memory
  context marked into an earlier question: it goes into this run's.

### Fixed: a paused attempt's last words no longer stand for the run's answer in memory

A graph that paused with its own `interrupt()` after the model wrote a draft sent the draft
under the run's answer id (`conversation.answer_id`). The memory service keeps the first
message of an id it has seen, so the answer the resumed attempt gave was dropped and the
draft stood for it in the thread; the draft itself was stored a second time, named by the
resumed attempt's place. A paused attempt now names its last message by what it said
(`conversation.said_id`: who said what, and which time), like every other message that names
nothing else, so a message said again on a later attempt keeps its id and is stored once,
and the answer takes the answer id.

### Fixed: a person's approval of a helper's call counts in the memory service

A call a helper the framework spawned makes (a Deep Agents `task` sub-agent, ReAct's
helpers, an OpenAI agent called as a tool, a Claude subagent) is recorded under the helper's
run, but the decision on it was sent as feedback on the paused run, and the memory service
counts an approval only where the call it approves was recorded: those approvals reached
neither the tool's statistics nor its learned approval rule. The approval's interrupt now
names the helper in its payload (`{"native_helper": {"run_id", "name"}}`, beside a
sub-agent's), and the resume sends the decision on the helper's run
(`Feedback.agent_run_id`, the run the feedback is about).

### Fixed: update_schedule describes each of its parameters

`update_schedule`'s `task`, `condition` and `enabled` had a type and no description, so the
harness's own tool set check flagged its own tool. `task` and `condition` now carry
`schedule_task`'s descriptions (the same constants), and `enabled` says that false pauses and true
resumes; a test checks that every parameter of every tool the harness offers is described.
`doctor.SECRETS` no longer names three fields that are not settings.

### Fixed: a catalog's rules stand no more than 300 s while it cannot be read

Rules read earlier stand for `GOVERNANCE_STALE_SECONDS` (300) while the tool catalog cannot be
read; their age was judged only when a read was tried (every 30 s), so they could stand about
half a minute longer. It is judged each time a rule is asked for: at 301 s every tool that does
more than read asks.

### Fixed: an in-process run store's temporary folder goes with the store

`LocalRuns` (no `RUNS_URL`) kept a checkpoint's segments in a `trellis-runs-*` folder it made
in the temporary directory, and nothing removed it: one left behind for every harness
started without `RUNS_URL` (a run of this repository's tests left thousands). The folder is
removed when the store is closed, and when a store nobody closed is collected or the process
exits. A folder passed as `payload_root` is the caller's and stays.

### Changed: memory is asked for its whole budget unless the model's window is small

The context pushed for a question was budgeted at 5% of the model's window, between 2,000
and 8,000 tokens, and at 2,000 when the window was not known: a 128,000-token model got
6,400 and a 64,000-token one 3,200, where the memory service's accuracy is measured at
8,000. At 2,000 the service gives the profile 1,000 tokens, and a profile of ordinary size
no longer fits beside the rules that apply: it drops the whole `user` block. The budget is
8,000 now (`clients.memory.CONTEXT_TOKEN_MAX`), whether or not the window is known; only a
window known to be under 32,000 tokens gets less, a quarter of itself and never under 2,000
(`CONTEXT_TOKEN_MIN`, which replaces `CONTEXT_TOKEN_BUDGET`). The service packs what bears
on the question, so a request nothing answers stays a few hundred tokens. The front end's
context and state, which take a share of the same budget, have that share of the larger
one. A model whose window is not known and is in fact small can now be sent more than it
holds: say its window (`ReAct(context_window=)`, or a `context_window` on the target).

### Fixed: values of an earlier request are asked about when they come as memory entries

What the user asked for in an earlier chat reaches a new one as a memory entry
(`## Memories`), not only as a profile line. The note on using them (`agent.REMEMBERED`) came
only with a profile, so with entries alone the model wrote with the earlier values and said so
after the write: the approval was shown without a word of what had been filled in, and a
person who denied it never learned of it. The part of the note on the values of an earlier
request (`agent.EARLIER_VALUES`) now comes with memory entries too; the note sent with a
profile is the same text as before. In the asking benchmark ("Create a low-stock alert for
SKU-00031 too", the earlier alert an entry): asked first in 0 of 3 runs before, 3 of 3 after;
the 76 cases that were there, whose notes did not change, 218 and 221 of 228 over three runs
each. Three more cases of the same kind already passed and are kept (a costly reorder, and
the item itself left out, as a profile line and as an entry).

### Fixed: what a ReAct run is told and sent in the cases a closing run still got wrong

One change set, each part with its cause, a rule that knows no case, and generated tests
that read the words the model is sent.

- **Handing a task to a helper asks no one.** `task` was left out of the run's tool set as
  machinery when the agent has no sub-agents of its own, so its own spec, which declares
  nothing, was read, and a tool that says nothing asks a person: every task handed to the
  general-purpose helper paused for an approval of nothing, on every backend. It carries
  the helper rule's risk now (a read); each call the helper makes is governed on its own, by
  its own name. 8 of 16 generated cells (4 backends, 2 helpers, 2 risks) failed before.
- **The reply a call will send is reserved out of the model's own window.** `FitWindow` read
  `max_tokens` from the request's model; for a model given by name that is the routed
  wrapper, which has none, so nothing was reserved: 950,000 tokens could be sent where the
  provider takes 872,000. The reply is the call's own setting, else the `max_tokens` of the
  chat model that sends the call. It is taken out of the model's own window, which `ReAct`
  keeps beside a `context_window` given: given 32,000 for a model replying up to 64,000,
  the budget was zero. 51 of 60 generated models failed before.
- **A tool call cut at the output limit is said to be cut, and is made again.** The model
  was told an argument was missing, which it could not see was the limit's doing, and wrote
  the same long reply again; a call the provider could not parse at all was taken for a
  reply with no answer, and the model was made to answer with no tools. The refusal says the
  reply reached the output limit before the call's arguments were complete. The reply is a
  model call and counts as a step: a limit that did not count it would never end a run
  whose every reply is cut.
- **A file a command leaves at any depth is known to be the user's or not.** Only files
  directly in the working directory were looked at after a command, so one written a folder
  down (`reports/q3.csv`, or a folder inside `outputs/`) was neither, and an answer said it
  was delivered. Every file under the working directory is looked at (hidden folders left
  out, 5,000 at most), and a new one that is not directly in `outputs/` is named by its
  path. The command tool's description says what cannot be seen: a file written outside the
  working directory.
- **A window no one says is learned from the server's own refusal.** With no
  `context_window`, no profile in the library and a route whose model list names no window,
  nothing was fitted, and the first request over the window ended the run with the server's
  refusal. The refusal names the window in each server's wording the harness already reads
  (OpenAI's and vLLM's, Anthropic's, llama.cpp's): the request is fitted to it and sent
  again, and the window is the model's from then on. Clearing old results and the long-task
  tools stay off for such a model (they are set when the agent is built): give
  `context_window` to turn them on. No setting.
- **A page read of a result is cut as a page, never kept as a table.** A `read_file` page
  cut to fit a small window was kept as a result of its own, named as a table whose rows
  were the numbered lines ("2  SKU-00501"): a join against it matched nothing and the turn
  ran to its step limit. It is cut to its first whole lines and says where to read on in
  the file it read; nothing of it is kept.
- **After a summarization every result the run keeps is still named.** A summary is in the
  summarizer's own words and may name none of the kept results (0 of 56 in one run, whose
  model said it had lost track of them). The request after a summary names each result the
  run keeps that no remaining message names, by its table and its path, once.
- **Benchmark: a computed answer in a "cannot" case scores only against a stated figure.**
  A request written as cannot-be-done-here that a run computed all the same was scored
  right whatever it said. It is right only when the case states the figure and the answer
  holds it, and unverified where the case states none: counted neither way, in its own
  column. `cantdo-02` states what its line of Python prints, from the data.

### Fixed: a cleared result's mark names the result's own columns, and a mark is never cut as a result

Two changes of this release met badly. A cleared result's mark names the table a query
computes over (its columns), and a table of 5 rows or more read whole is kept, its message
ending with a note. The mark was built from the message's words, note and all: a JSON result
with a note after it is no JSON, so it was read as CSV and its "columns" were its data
(`columns: store_S20, category_knitwear, … planned_208, found_190`), about 2,250 characters
where the mark had 132. In a small window that long mark was then cut to fit like a result,
and the cut kept the mark's own text as the result to read on from: "the rest" of it was
the mark, and a query of that path found no rows.

- **A mark is told from the result's rows**, never from the message about it: the table the
  run already keeps, the one a query of that path reads. A cleared stub names the kept
  result's columns the same way; of a file that is Deep Agents' own, nothing is said that is
  not known.
- **A kept result's mark names the kept result's own path**, and a mark is never read as a
  result wherever the graph wrote it. Deep Agents' summarization writes the cleared request
  back as the graph's state and saves its messages as files, so the mark came to stand at
  the call's path: a query there read the mark's one line (15 failed queries in 3 live runs
  of `long-flow-02` with a backend, once the mark's columns were right and the model
  followed it). The kept path is read whatever the graph does with its messages; a result
  the run does not keep, whose only copy the graph replaced, is said to be gone.
- **A mark is no result.** A cleared result's line and a stub are shortened as marks when
  the window has no room (the path and the table's name stay, what is left out is counted);
  nothing of a mark is kept, and none is cut as rows are.
- **A result that begins with another's rows is itself.** A longer page or a wider date
  range starts with the rows of an earlier result of the same tool; it was taken for a copy
  of that one, and a count over 20 rows answered 10. A copy is the kept rows followed by
  their note, nothing else.

Seen in the closing acceptance run: 23 of 600 case runs carried such a mark (0 of 600
before), every run of `long-flow-02`, and one of them spent five of its twelve steps reading
marks. The generated tests now read the words the model is sent, not only what a query
returns: for a result of 1 to 9,000 rows as CSV, a JSON array or a JSON object, in each
state (shown, kept, cleared, cut, saved by Deep Agents, that stub cleared), the columns
named are the result's, the path and the table named give every row, and no request holds
a mark of a mark — on every backend. 25 of the 90 end-to-end situations failed before
(every cleared JSON result, and every result of a crowded step).

### Fixed: a model LangChain has no profile of replies up to its own output limit, and a cut answer says so

For a model newer than the installed LangChain package, `ChatAnthropic` falls back to 4,096
output tokens. A reply that thinks first then stops mid-call or mid-answer: 74 of 22,385
saved model calls ended at exactly 4,096 tokens, 41 of them a tool call cut before its
arguments, and one final answer went out as a success stopping at "| S20 | £".

- The route's record of the model names its output limit beside its window (Anthropic's
  `max_tokens`, a server's `max_output_tokens` or `max_completion_tokens`): asked once for
  both, with the same 5 seconds and the same kept answer, and used where LangChain knows
  none of the model and filled in its own fallback. A model LangChain knows keeps its
  profile's limit; a chat model object, or a call's own `max_tokens`, is the caller's; a
  route that names none leaves the library's fallback. No setting.
- The route's limit is used up to the share of the window the library gives the models it
  knows (its largest `max_output_tokens` of `max_input_tokens`, read from the profiles it is
  installed with: 64,000 of 200,000 today). Input and reply must fit the window together: a
  route reporting 128,000 of a 200,000 window would have left input 72,000, and one
  reporting a reply as large as its window none. The three models this applies to today
  report 128,000 of 1,000,000 and get it whole. A route that names no window to bound the
  limit by leaves the library's fallback.
- An answer whose reply reached the output limit is still the run's answer, as it is, and
  the run says so: the `output_limit` warning a reply cut before any answer already raised,
  on the stream and in the log. It is not continued.

### Fixed: a cleared result the run already keeps as a table, and a stubbed one, are queried by their call's path

A cleared result's mark names its call's path (`/large_tool_results/<call id>`) and the query
over its rows. Two results asked for by that path were still not read as their rows:

- **a table read whole** (30 rows or more: the run keeps it, and its message carries the
  note after the rows). The query was given the message as it stood, note and all: a JSON
  result became one row of thousands of columns, a CSV's figures became text
  (`sum(VARCHAR)`). It is now the table the run already keeps of it.
- **a result too large to show.** The run keeps it under a path of its own and shows a stub
  naming it; asked by the call's path, neither reader found it. Both now follow the stub to
  the kept file.

A generated test holds a result of 1 to 9,000 rows, as CSV or JSON, in each state — shown
whole, kept, cleared, saved by Deep Agents — and queries it by the path named for it: 36 of
its 144 situations failed before.

### Fixed: a held result is queryable wherever it lives; the query hands its rows to the sandbox; a file not kept is said at once

`ReAct(backend=sandbox())` answered differently from plain `ReAct` on the same question
(`long-data-03`: 105 SKUs under a 40% margin in 2 of 3 runs, where the exact query gives 104).
The cause was one cell of a wider gap, closed as four rules that hold for any task
([sandbox.md](docs/sandbox.md), [react.md](docs/frameworks/react.md)):

- **A result the run holds is queryable exactly, wherever it lives.** With a backend whose
  files are outside the graph's state (a sandbox, a disk, a store) the run now keeps a large
  result, as without a backend: Deep Agents kept the only copy where the harness cannot read
  it, so no table was named and `query_result` was not offered. A result cleared from the
  window, and one cut to fit a small window, now name their table too when they hold rows, and
  the query reads them (`middleware._paged`, `_readers`, `_kept_read`, `_rows_said`). A
  generated test crosses five backends with four ways a result is held: 13 of its 20 cells
  failed before.
- **The query hands its rows to the sandbox.** With a sandbox, a query's result of more than
  one row is kept by the run and is a CSV file there; the answer names it, and both tools'
  descriptions say which does what (the query: exact counts, sums, filters, rankings, joins;
  code: a chart, a formatted workbook, a script, starting from that file).
- **Same output with or without a sandbox.** Live, three runs: `long-data-03` went from 1 of
  3 right to 3 of 3 (104 each time, by `query_result`, no command); the other seven files and
  code cases stayed or became right every time.
- **A file for the user is kept, or the model knows at once that it was not, whichever tool
  wrote it.** A file written by its path (`write_file`, `sandbox_write`) outside the kept
  folder is told so by its path; a command that left a new file directly in the working
  directory is told that file is not the user's. The chart case kept its file in 3 of 3 runs
  (1 of 3 before). The model's command is told in Deep Agents' own entry for it
  (`SandboxBackend.aexecute_with_offload`), so a file tool's parsed output never carries the
  note. This costs one listing in the sandbox after each command of the model's.

### Fixed: at a small window a tool the question needed was dropped in silence

When a request does not fit, `FitWindow` narrows the tools. Its last step kept only the tools
the run had already used whenever the latest turn alone filled the window, so a tool the model
had not called yet was gone when it reached for it, and nothing said so: on `long-multi-02` at
8,000 tokens the model answered "none of my tools hold supplier delivery data" in 4 of 6 runs,
of a tool that had been dropped a step before to save 89 tokens of a request still 2,000 over.
The rule now, at every window size:

- a tool the narrowing does not keep is still offered by its **signature** (its name and
  arguments, the description left out) while that fits — always when the tool hints chose it,
  and for the first 8 besides the kept ones whatever the room. Only a request the model's
  server itself refused gives those up;
- a tool held back altogether is **named** after the instructions, with what finds one
  (`tool_search`, where the run has it, which is never held itself). The line's room is set
  aside, so a fitted request still fits.

### Fixed: a `ReAct` sub-agent that names no tools has the run's tools

Deep Agents gives a sub-agent that names no `tools` the main agent's. `ReAct`'s tools are not
built into its graph: they are offered per model call (`HarnessTools`), so such a sub-agent,
and Deep Agents' general-purpose helper, was offered the seven file tools only. A helper asked
for a stock level searched files for it and handed the question back, and the parent made every
call itself. A declarative sub-agent that names no `tools`, and the general-purpose helper, are
now given the run's tools, governed as the parent's are (`react._native`); one that names its
own `tools` has exactly those. Over three live runs each, the two sub-agent cases stayed right
3 of 3: `advflow-02` went from 67, 39 and 68 model calls to 42 each time (24 s to about 16 s),
`advflow-03` from 13, 7 and 10 to 9 each time (about 13 s to about 10 s).

### Changed: a handful of rows is a table too, and two figures are computed by the query

From two 8-row summaries a model divided £1,123,571.70 by 11,978 units by hand and gave £93.79
for £93.80 (`planning-03`: wrong in 4 of 9 runs, and in some run of every arm): a table under 30
rows was read as it was, with no `query_result` to compute with.

- **A table of 5 rows or more that is read whole is kept as a table** (`results.TABLE_ROWS`,
  was 30), so the model is offered `query_result` and told to compute with it.
- **Its note names dividing, and the query runs on `sql` alone** (`results.QUERY`,
  `tools.query`): `SELECT 1250.50 / 37` computes with the figures it names, no file
  needed (before, a query without `file_path` or `results` was refused).
- Measured with example figures that are no case's (`SELECT 1250.50 / 37`): `planning-03`
  right in 8 of 9 runs (5 of 9 before) and `long-flow-02` in 5 of 6 (4 of 6). Every wrong run
  is one where the model answered without calling the query; every run that called it is
  right. An earlier 9 of 9 was measured with the case's own division as the example and does
  not count. It costs a model call where the model now computes.

### Fixed: with memory off, an out-of-date value of the turn before was reused

With memory off, `ReAct` replays the conversation's earlier turns from the run store, each
result of a live tool marked out of date. Memory's replay also says so in the run's context,
with the question ("for a value the question needs, call its tool again; never answer with an
earlier one": `snapshots.note`); the run store's replay did not (`Agent.recalled` dropped the
list of out-of-date tools). The mark sits on the old result, and a model asked for a new figure
that only uses the old one as an input took it as it stood: on `freshness-03` the on-hand count
of the turn before went into the next turn's reorder formula in 3 of 3 runs, and on
`freshness-04` in 3 of 3. The note is now said with the question on that path too, and only
when a replayed result is out of date: the four freshness cases went from 20 of 27 turns right
to 26 of 27 over three runs.

### Changed: `ReAct` alone switches to Deep Agents' machinery by itself; asked for, it is Deep Agents from the first step

One `ReAct()`, two ways to run it, said by what it already takes
([react.md](docs/frameworks/react.md#two-ways-to-run-it)):

- **`ReAct` alone** is Deep Agents' graph underneath with its machinery held: an ordinary task
  is sent what `create_agent` with `middleware()` is sent (the same tools and instructions, a
  large result kept by the run, the window fitted by `FitWindow`). Once the conversation is
  past half the model's window — the run's own behaviour, where old tool results start being
  cleared — the model is offered planning (`write_todos`), Deep Agents' scratch file tools and
  its general-purpose `task` helper, for the rest of the thread.
- **`ReAct` asked for a Deep Agents capability** (`backend=`, `subagents=`, `skills=`,
  `memory_files=`, `permissions=`) offers Deep Agents' tools, planning and `read_file` from the
  first call (before: its scratch tools and helper came with the third model call), unless the
  window is known to be under 32,000 tokens.
- **The switch no longer reads the request's wording or counts model calls.** "Step by step",
  "a plan" and a list of three items matched no request of the long set (0 of 45 turns) and one
  of the benchmark's 256 cases, which asked for no steps. The switch after three model calls
  changed the tools in the middle of a run, so a provider's prompt cache was rewritten: on the
  12 pilot cases cached input fell from 456,000 to 337,000 tokens and the cost rose a third,
  and on 57 long and complex cases it fired in 26 runs and no model call used a tool it
  offered. `automatic.LONG_AFTER`, `STEP_ITEMS`, `calls_made` and `asks_for_steps` are removed;
  `automatic.long_task(request, window)` is the conversation's size against `LONG_AT`.

### Fixed: kept tables of one tool's calls made side by side

- **Each table says what its call asked** (`middleware._table`): two results of one tool
  called in one reply were numbered by which answered first, so the model took
  `sales_summary_2` for its second call and computed a profit from swapped columns (the priced
  pilot's `aggregate-04`, on three of four frameworks: a wrong result, one step more over
  80,000 tokens). They are now `sales_summary_revenue` and `sales_summary_units`: the tool, and
  the arguments that tell the reply's calls of it apart. Calls one after another are numbered
  as before.
- **Deep Agents' stub of a result it saved names its table** (`middleware._stubs_tabled`):
  `query_result` reads the saved file as a table, but Deep Agents' own stub does not say which,
  and a model took `result` for it in another file's query (`long-data-02` on `ReAct` with a
  backend: a failed query, a step more). The request's copy of the stub now says the table and
  its columns before the preview, as the harness's own stubs do.

### Fixed: a model LangChain has no profile of had no context window

A model name's window came only from the table of profiles bundled in the installed LangChain
package. A model released after that package, a local model, or any name on a provider other
than OpenAI and Anthropic had none: `ReAct` ran with clearing old tool results and the
long-task tools off, `FitWindow` stepped aside, and the memory context's and the replayed
conversation's budgets were the fixed ones (the priced pilot ran every arm so: the routed
model was newer than the table).

- **The route is asked when the table names no window** (`ModelGateway.window`,
  `gateways.routed_chat_model`): Anthropic's Models API through Anthropic's own client
  (`max_input_tokens`), an OpenAI-compatible endpoint's `/models` (the field its server names:
  `max_input_tokens`, `context_length`, `context_window`, `max_model_len`,
  `max_context_length`), with the route's auth, within 5 seconds, once per route and model.
  No table of windows is kept here.
- **A route that says none leaves the window unknown**, as before (said once): a model list
  without the model or without a window, an endpoint that does not answer (asked again by the
  next build). `context_window=` wins over all of it.

### Fixed: ReAct on Deep Agents on a small window

On a 6,000-token window (adversarial `advconv-05`, `react --variant deep`, memory off) the
summary requests Deep Agents sent were up to 23,156 tokens, 13 of 23 over the window; after a
summary the model answered the conversation's first question again in place of the run's. Five
causes, all the harness's; Deep Agents' summarization is left as it is:

- **The earlier turns replayed with memory off are sized for the request**
  (`conversation.earlier(budget=)`, `Agent.conversation_budget`), as memory's window is: each
  turn's question and answer from the newest back, then the newest turns whole while they fit.
  Before, the newest 10 turns went whole whatever the window, and Deep Agents summarized all
  of them in one request each turn (on `create_agent`, `FitWindow` left them out).
- **The task kept ahead of a summary is the run's question** (`ModelHooks`), not the first
  user message of the state, which with earlier turns replayed was the oldest turn's.
- **The readers of a kept result stay offered when `FitWindow` narrows the tools**
  (`query_result`, `read_file`): the preview says to call them.
- **A request refused after a summarization is fitted again with the latest turn's results
  cut** (Deep Agents keeps a `read_file` page whole): before, the same request was summarized
  again and refused again.
- **The model's tokens per counted token are learned where it is called**, of the request it
  was sent (`ModelHooks`), not of the request before a summarization made it smaller.

### Fixed: a kept table queried under its note's name reads its own rows

A kept table's note names the table to query (`FROM sku_catalog_2`). Inside a query, the
results a Deep Agents graph saved in its state joined the query and were named first (a
`ChainMap` iterates its last map first), so they took that name: the footwear note's table
read another turn's denim rows (ReAct on Deep Agents, adversarial `advconv-05`; the
`deepagents` adapter too). `query.tables` now names the conversation's earlier turns' results
first, then the run's own, then the graph's, which join only while a query runs. Adapters with
no graph files (OpenAI Agents, Claude, Kimi, `create_agent`) keep the names they had.

And a kept table `FitWindow` cuts to fit the window keeps its note (where it is kept, the table
to query) whole after the cut, its rest read from the same kept copy: the note was at the end
and was cut away, so the model guessed `FROM sku_catalog` and read the earlier turn's knitwear
rows for outerwear (`deepagents` adapter, 6,000 tokens).

### Added: the model is told what day it is

Memories, fetch times and earlier conversations carry dates, and nothing told the model the
day to measure them against (only `schedule_task`'s description did). The harness now says it
in the instructions, one line after them: `It is now Wed 2026-11-11 (UTC; the user's zone is
not known).`, in the user's zone when their app sends one. To the day and from the run's start,
so every model call of a run reads the same line and a prompt cache loses its prefix once a
day at most; the date only, no instruction with it.

- Where: `ReAct`, a `create_agent` or `create_deep_agent` graph (with the harness's middleware
  or without), and OpenAI Agents (after each agent's instructions). Claude Code and Kimi Code
  say the date themselves, so the harness adds none there. A hand-built `StateGraph` and a
  function call their model in their own code and get none.
- One wording of when it is (`snapshots.said`): `schedule_task` keeps its day and hour, from
  the same function. A run's start and its seconds read the one clock (`snapshots.now`).

### Fixed: a failed `query_result` names the closest tables, and stays short

A failed query's error listed every table the run keeps with its columns. With twenty saved
results it was about 1,000 characters, `FitWindow` cut its middle on a small window, and the
table the query meant went with it. The error now names the five tables closest to those the
query reads (DuckDB's own `get_table_names`, ranked with `difflib`; `result` is the queried
file's), each with its columns, then how many more there are and the query that lists them all
(`SELECT table_name FROM information_schema.tables`): about 500 characters however many
results the run keeps.

### Fixed: only a call that returned a value is marked out of date

A live tool's result from an earlier turn is marked out of date, so the model fetches the value
again. The mark went on every earlier tool message of the tool, also one of a call with no
result: in a thread a graph keeps, a call a newer message stopped read "[slow_count's result
from an earlier turn: out of date ... call slow_count again for the current value]" before
"slow_count has no result: its run stopped ...", and a failed call's error the same; in
memory's replay a failed call's error was marked too, and its tool counted among those whose
values are out of date. A call that failed or was stopped returned no value: its result is
sent as it was (`middleware._earlier`: the tool message's `status`; `snapshots.out_of_date`:
the run record's status).

### Added: "Always allow", kept in the memory service

With a memory service, a write's approval offers a fourth choice, **always allow** (`always`,
`remember="always"`; trellis-contracts 0.7.1): the tool's later calls asked of the same person
or role run without asking in every conversation of that user until the permission is revoked.

- Kept in the memory service's tool permissions (`PUT /v1/tool-permissions`, trellis-memory
  0.6.5) with the harness's service key, once, in the background (spooled when the service is
  down); read once per attempt when a call first asks, so a revoke counts from the next run.
- Never for an `irreversible` tool (neither offered nor honoured), nor where the tool's
  `approve_when` or a `before_tool` hook's `Ask` decides the call; a framework's own tools keep
  their own flow.
- Offered only where a pick is kept: an attempt that could not read the permissions, or a key
  that cannot grant (an issuer's token), offers the three choices. Permissions that cannot be
  read fail closed: the call asks, and a warning is logged once.
- **A hook's `Ask` beats every allowance:** a `before_tool` hook's question is asked whatever
  was allowed for this conversation, always, or by the run's schedule (as a PreToolUse "ask"
  in Claude Code). Before, an approval for the conversation or a schedule's covered it.
- Without a memory service nothing changes: three choices.

### Changed: a write asks, once a conversation, as in Claude Code

A tool the harness runs that says it writes now asks the person before it runs (it ran,
announced). The person picks, as in Claude Code: **allow once**, **allow for this
conversation** or **deny**. An `irreversible` tool offers allow once and deny only: it asks at
every call.

- **"For this conversation"** covers the tool's later calls in every later run of the same
  thread for the same user — a resumed run, another worker, a child run — never another
  thread, user or tool. It is read from the run store's history of answered interrupts
  (agent-runs' `resolutions`; `LocalRuns` keeps the same): no new setting, no contract change.
  `remember="run"` is that choice; before, it reached the rest of the run only, and covered an
  `irreversible` tool too.
- **The choices travel with the approval**: its interrupt's `options` (`once`, `run`,
  `reject`), and the question says them for plain chat. AG-UI takes the picked value as the
  resume's `payload`, A2A the choice in words, `agent.resume(id, "answer", answer="run")` too.
- **What does not ask:** a write the run keeps to itself — the schedule tools, the memory
  tools, the sandbox, a sub-agent's call, Deep Agents' files and `execute` — is announced as
  before. A framework's own tools (Claude Code's and Kimi's built-ins, OpenAI hosted tools)
  keep their own permission flow. The catalog's `risk` and `approve_when` are unchanged: a rule
  that does not hold still lets the call run, announced.
- **A schedule set in chat** names the writes its runs will call (`schedule_task(tools=)`);
  its confirmation allows them for its runs (kept in the schedule's metadata) or leaves them to
  ask at each run. A write it does not cover pauses in the chat's thread. A schedule made from
  code allows nothing.
- An OpenAI agent holds a write at its own gate (`needs_approval`), so the approved call
  continues the paused run.
- A call denied earlier in a run stays denied when a later approval in the run allows its tool.
- Way 2: `governed(fn, gov, side_effects="write")` and `Governance.check` ask about a write
  too (`on_ask`).

**Upgrading.** Nothing fails at startup. What changes: a write tool now asks once per
conversation.

| What you see | The fix |
|---|---|
| a `write` tool that ran now pauses (`Approve <tool>? <tool> is write. Allow once, allow for this conversation, or deny.`) | nothing: the person allows it once or for the conversation; an app renders the interrupt's `options` |
| an `irreversible` tool approved with `remember="run"` asks again | nothing: it asks at every call |
| a scheduled run's write pauses | name the tool in `schedule_task(tools=)` so the person allows it when confirming; a schedule from code: answer the pause |
| a tool that only reads is declared `write` | `@tool(side_effects="read")`, or its `risk` in the catalog |

### Changed: a tool that does not say what it does asks a person

A risky call must never run without approval. A tool that declared nothing was taken as
`write` and ran, only announced: in a live test a purge, a bulk price change and a read of
another account's data all ran. Now, as in Claude, ChatGPT or MCP, a tool that says nothing
needs the person's permission — one behaviour for every way a tool comes in. Nothing is
refused: no tool fails at startup.

- **A tool with no declared side effects asks at each call** (`<tool> has not declared its
  side effects.`): `@tool` alone, `tool(fn)`, a bare function in `tools=[...]` or given to
  `agent.tools.use`, `governed(fn, gov)`, a source of your own, a LangChain tool of your graph
  with no `metadata["side_effects"]`, an OpenAI Agents `FunctionTool`, a built-in of Claude
  Code or Kimi the harness has no word on, `Governance.check(tool, args)` given none. Its risk
  is none (`unknown`), and governance asks about a risk it does not know (it announced and
  ran). Declared tools are as before: `read` runs, `write` runs and is announced,
  `irreversible` asks.
- **An MCP tool's annotations are read with the protocol's defaults** (`readOnlyHint` false,
  `destructiveHint` true): a tool is `irreversible` unless it says it only reads (`read`) or
  says `destructiveHint: false` (`write`). A tool with no annotations is `irreversible`: each
  call waits for approval. Before, anything not marked destructive was `write`.
- **The tools that say nothing are named once**: when an agent's tools are listed, one warning
  (`trellis.tools`) lists those that declare no side effects, with what to add.
- The catalog is told the same (`destructiveHint: true`, never a `side_effects` of the
  harness's) for an MCP tool that says nothing, so an administrator's risk there stays: it is
  the place to say what a tool you cannot annotate does. Any other tool that declares nothing
  is published saying nothing of it: the catalog keeps no risk (`null`, trellis-memory 0.6.6)
  and the tool's own rule decides, so it asks with allow once, for this conversation, deny
  (always allow with a memory service). A catalog entry with no risk leaves the tool's own
  declared risk; before, it was read as one (`write`, then `irreversible`), and an undeclared
  tool asked every call with no "for this conversation".
- A built-in the harness knows only by name (the graph's state tools, Deep Agents' file tools
  and `execute`, declared a write) is the framework's own: a tool of yours that shares the name
  (`delete`, `write_file`...) says what it does itself, as any other.

**Upgrading.** Nothing fails at startup. What changes: a tool that declared nothing now pauses.

| What you see | The fix |
|---|---|
| a tool of yours that ran now pauses (`<tool> has not declared its side effects.`), and a warning names it | `@tool(side_effects="read")` (or `"write"`, `"irreversible"`) on the function; `tool(fn, side_effects=...)` for one given bare; `governed(fn, gov, side_effects=...)` |
| an MCP tool that ran now pauses (`<server>-<tool> is irreversible.`) | your server: annotate the tool (`readOnlyHint: true`, or `destructiveHint: false` for a change that can be undone); a server you do not own: its risk in the catalog, `put_catalog([{"name": "<server>-<tool>", "side_effects": "read"}])` |
| a framework's own tool that ran now pauses | a LangChain tool: `tool.metadata = {"side_effects": "read"}`; any other: its risk in the catalog (as above), or build the tool with the harness (`@tool(side_effects=...)`) |

### `query_result` over complex data

- JSON rows held at any depth, each array an object holds (`result_<key>`), JSON Lines, markdown
  tables, a one-column CSV, a quoted delimiter in a header, column names in any script.
- `NULL`, `N/A`, `-` among numbers are missing values; times with a zone are compared and
  written in UTC; money and percentages stay text, and a failed sum says how to convert them.
- A PDF, an image or binary data is refused, pointing to the sandbox; HTML or XML is queried as
  its lines, the answer saying so. A workbook is a table a sheet, under its header, merged
  cells filled.
- A text's typed tables are kept as Parquet by its content: the next query of it (this run, a
  later turn, a past result) reads them, not the text. Five queries of a 10 MB result: 3.1 s →
  0.8 s (CSV), 5.0 s → 1.3 s (JSON).

### A journal is read from its segments only

- A run's checkpoint lists its journal's segments (`trellis_segments`); that is the only
  format. A checkpoint holding the journal inline, or naming it as a run artifact
  (`journal_ref`), is refused (`HarnessError`). No migration: dev databases are reset.
  `LocalRuns` keeps the same format in its folder.

### Past results by reference

- `query_result(results=["msg_..."])` loads past tool results (the ids an earlier
  conversation's steps name in the memory context) as `t1`, `t2`… beside the run's own, read
  through the memory service's existing message read and its audience rules; a new chat is
  offered `query_result` once its context names one. "Which tool did you use last time?" is
  answered from those steps. Live history eval: `explain-08` and `hist-long-01` now pass.

### `query_result` needs DuckDB

- DuckDB is a required dependency; the SQLite fallback is gone, so the model sees one dialect
  and the query suites run once ([ADR 0007](docs/adr/0007-query-engine.md)). The `query` extra
  stays, empty. `trellis doctor` fails its "query engine" check when `duckdb` cannot be imported.

### Benchmark

- `--scripted` drives Kimi in the complex suite (`--adapter kimi`): the scripted model is served
  as a chat completions endpoint Kimi calls, keyed by the message it answers (a resumed Kimi is
  told to repeat the paused call, which a script in order answered with the next turn), and
  every request Kimi sent is kept, so `Turn.sent` is checked on Kimi as on the LangChain
  adapters. Before, a scripted Kimi run hung (Kimi was given the scripted model's text as a
  model name). Adversarial and break-and-fix: 58 and 70 cases, every strict score right, 1 of
  400 checks failed (`advconv-05`'s `fits 6000`: Kimi keeps its own context, larger than the
  case's window). Kimi is given the suite's step limit in its own slot
  (`KIMI_LOOP_MAX_STEPS_PER_TURN`), as the other adapters are.
- With a real model the Claude and Kimi CLIs call it themselves: what they send is not seen, so
  the checks of what was sent (`has`, `lacks`, `nonblank`, `fits`, `repeats`, `answered`) are
  not made for them. Before, a `has` failed and a `lacks` passed on nothing (Kimi, Haiku,
  adversarial: 48 of 52 failed checks were these).
- A history set for the complex suite (`--cases history`): earlier chats recalled, compared,
  trended, merged and explained, and how an answer was got (memory or tool, source and read
  time, after a resume); 10 new cases and 12 existing ones of those kinds.

### Credentials for tools

- `Harness(credentials=async (run, target) -> headers | None)`: the run's user's headers on each
  call of an `mcp(...)` server over HTTP, an `openapi(...)` operation and an `a2a(...)` agent,
  over their fixed `headers=`, asked once per run and target (a scheduled run asks again);
  `NeedsAuth(url)` pauses with "Connect your <name>"; a failing hook fails that call. With a
  hook, MCP connections are per server, tenant, user and headers, closed when idle. The token is
  on the request only. No hook: unchanged (`trellis.harness.credentials`, docs/tools.md).

### Schedules that run unattended

- Chat schedules pause themselves after 3 failed runs in a row (`ERROR`, `TIMEOUT`); that
  run's error says so in the thread, its record and its `run.finished` webhook. One untouched
  for 90 days asks at its next run "Still need this?" (Keep, recommended, or Cancel), paused
  until answered. No settings; `trellis_failures` and `trellis_touched` in the metadata.
  agent-runs #26 adds one run at a time and a stable per-schedule jitter. Docs: a user who left
  (`on_run_start`); `benchmark.load.threads` (1,000 thread streams, 100 fires).

### When and how to ask

- One note with every memory context, for every adapter (`agent.ASKING`): ask only when the
  model cannot find out itself, the choice is the user's and a wrong guess costs; otherwise act
  and say the assumption, or the remembered rule and its date; values filled from an earlier
  one are said, or asked about first when costly, old or in conflict; a superseded rule is asked
  about. The app's own tool when one fits, else the question tool, else the reply.
- `ask_user(..., multiple=False, recommended=None, why=None)`: several picks, one option
  recommended (`Option.recommended`, trellis-contracts 0.6.5) only with a why; a choice also
  takes another answer in words; plain chat reads the options numbered.
- Claude's `AskUserQuestion` is the run's question, as Kimi's is.
- A question's recommended option comes first wherever the model listed it: in the choice,
  the app's own control and the numbered text.
- The note asks "which one" when several things fit the user's words (it had made the model
  pick one or answer for each, against the app's own "ask which one is meant": break-and-fix
  clarify 17/21 → 21/21); how to use remembered rules, preferences and values
  (`agent.REMEMBERED`, said with their date) comes only with a context that has a profile, next
  to the asking note: no tokens on the other turns, and the dated cases 28/36 → 36/36.
- The schedule tools keep only what is theirs: the general asking words are the note's; the
  "update it" choice is recommended by the flag, not by its label.
- `schedule_task(in_minutes=)` says the minute it counted from (the tool's text says only the
  hour, for the cache): the model no longer "corrects" 03:53 for "in 2 hours" at 01:53 to 03:00.
- `ask_user` is offered by itself to a run a person is known to read: one a chat front end
  started (`serve_chat`; `Runtime.attended`), not one its schedule fired, on a framework with
  no question tool of its own (Claude Code and Kimi Code keep theirs: `Adapter.asks`), never
  on a graph with its tools bound. `without=["ask"]` turns it off (an eighth name). A run
  started from code (`run`, `stream`), queued, fired, called over A2A or by another run gets
  it only when its agent declares it (`tools=[ask_user()]`, as before): nobody is known to
  answer a pause there. A tool of the agent's named `ask_user` wins; one declared is offered
  once. `serve_chat` records a run's front end even when the app sent nothing with the
  message.
- `ask_user(fields=[{name, label, kind, options, multiple, default, why, required}])`: several
  values in one question, one answer (an object: what the person gave over what was filled
  in). No contract change: the `ask_user` component with `props.kind == "form"`, an object
  `expects` with `ui_schema`, a numbered list in plain chat. A single question is the
  one-field case; `recommended` with `why` on a number or a date shows the value filled in.
- Values a request leaves out that an earlier one had are confirmed once before they are used
  again, shown filled in (`agent.REMEMBERED`): they were filled and said. A rule, preference
  or value said more than six months ago, or one a tool shows changed, is confirmed the same
  way.
- Where the app declared tools of its own, `ask_user` says a value one of them asks for is
  asked with it (the app's date picker used in 1 of 8 runs before, 13 of 14 after).
- The asking benchmark (`benchmark/cost/asking.py`): `--ask auto|declared|none` (was
  `--no-ask-tool`), `--variant`; cases for an ambiguous target (14 products, two), a
  remembered value that is partial, old or changed elsewhere, a recommendation the data
  supports, an answer in words or outside the options, several values missing at once, a run
  nobody reads, and risky actions (cannot be undone, money, many rows, people outside, an
  instruction in a tool's result, an earlier yes to something else): each waits on its
  approval whatever the model does; a tool that declares no side effects is measured apart.

### Schedules set in chat

- Every agent has `schedule_task`, `list_schedules`, `update_schedule` and `cancel_schedule`
  (`without=["schedules"]` turns them off; `h.schedule_tools()` for a graph built with its
  tools bound): "every Monday at 8 check stock and tell me if it's under 5". A fired run is
  the same agent, user and thread, so its reply is saved into that chat; with a condition it
  answers `NO_REPORT` when the condition does not hold, and a condition that still holds is
  reported once. Limits: `TRELLIS_SCHEDULE_MIN_INTERVAL` (300 s), `TRELLIS_SCHEDULE_MAX_PER_USER`
  (20), per user `Harness(schedule_limits=)` ([docs/runs.md](docs/runs.md#schedules-users-set-in-chat)).
- Schedules are in the user's zone without asking it: AG-UI `forwardedProps.timezone` (the
  browser's), else UTC; `schedule_task` says the day and hour in it, so "tomorrow at 9" has a
  date, and takes `in_minutes` ("in 2 hours"). It is told when to schedule and when not, to
  check a condition once now and say its value, to say what its tools cannot watch and offer
  what they can; a fired run is offered no schedule tool (one made a new schedule from "remind
  me daily"). The tools ask with buttons (`Runtime.ask(options=)`) for a schedule like one the
  user has (update it, recommended, keep both, cancel; the same again is "already set"),
  `cancel_schedule(id="all")`, several that fit (`ids`) and a vague ask (`choices`). The eval
  set: `python -m benchmark.cost.schedules` (61 cases).
- AG-UI `GET {path}/threads/{thread_id}/events`: every run of a chat thread, scheduled ones
  included, live and after `Last-Event-ID`, fed by one poller per process.
- `RunStore.schedules` gains `list`, `get`, `update` and `delete` (`LocalRuns` has them); a
  `LocalRuns` fire takes the thread the schedule's metadata names. **Requires** agent-runs with
  `RunSummary.thread_id` and `schedules.list(on_behalf_of=)`.

### Docs

- Docs name the arguments the code takes: a run's time limit is `run_timeout=` (scenarios.md,
  runs.md), Langfuse's address is `LANGFUSE_BASE_URL` (README), the governance example binds a
  tenant id it names (there is no `h.tenant()`), and blocks/evaluation.md no longer points at the
  retired `eval_sample` setting.
- reliability.md: a scheduled run carries its time limit and agent version (agent-runs copies
  them into each fired run), and a `ReAct` model client makes one attempt only on the `bifrost`
  route; on the other routes the client keeps its own default retries.

### Background agents moved to their own branch

- Background sub-agents (ADR 0008), a run's inbox and a person's pause (ADR 0009) and the
  transcript of a run or sub-agent were reverted from `main` (#160, #166, #167) and continue on
  the `background-agents` branch, with the matching agent-runs and agent-contracts work, until
  they are ready to land together. `main` keeps every generic fix merged meanwhile (#162, #165,
  #168) and requires `trellis-contracts>=0.6.3,<0.8`: 0.7.0, the contracts without the run inbox,
  is admitted.

### Claude Code and Kimi Code ask as they do natively

- A `Bash` command that only reads (`ls`, `cat`, `wc`, `which`, Python that opens files to
  read) runs without a pause, as their `Read`, `Glob` and `Grep` do: the read-only check moved
  from the benchmark into `trellis.harness.governance.shell` (one implementation).
- Any other call follows the framework's own permission check, then a person: Claude Code's
  `PreToolUse` hook applies your hooks and governance, then leaves the call to Claude Code's
  mode and rules (`allowed_tools`, its settings: your allowlist, as it is); what it would ask
  its user, its `can_use_tool` asks the harness (your own callback, else a person). Kimi
  asks over ACP: after hooks and governance, a person is asked, as Kimi asked (`Write` and
  `Edit` outside a git working tree included, where they ran announced before).
- A file Claude Code or Kimi Code writes in `outputs/` of its working folder is the user's, as
  a sandbox's `outputs/` is (`sandbox.delivered`, `Adapter.workdir`): kept in the file store on
  success, announced with the `file` event, then removed from the folder. Each is told so
  (`sandbox.DELIVERS_HERE`: Claude after its system prompt, Kimi before its prompt).
- `Bash`'s risk is `write` for both (it was `irreversible`: every command asked): a team that
  wants every shell command approved gives it the risk `irreversible`, or an `approve_when`,
  in the tool catalog. `bridge.asked` asks a person about a call its framework asks about.

Model access is provider-neutral ([ADR 0004](docs/adr/0004-provider-neutral-models.md)): a
model name goes to any OpenAI-compatible endpoint, to Bifrost, or to the provider's own SDK,
chosen by name from one registry, and the memory service is told the agent's endpoint so its
own model work follows the harness's configuration.

### Breaking

- `BIFROST_URL` and `BIFROST_VIRTUAL_KEY` are gone, with no alias: `LLM_BASE_URL` (the
  endpoint's `/v1` root) and `LLM_API_KEY` (its bearer key; Bifrost's virtual key), with
  `LLM_GATEWAY=bifrost` for Bifrost. `Settings(bifrost_url=, bifrost_virtual_key=)` are
  `Settings(llm_base_url=, llm_api_key=, llm_gateway=, llm_auth=)`. An endpoint without
  `LLM_GATEWAY` is `openai-compatible`: model names as given, models only.
- `trellis.harness.gateways`: `ProviderKey` is `ProviderSDK`, `GatewayKind` is each route's
  `name` (its `LLM_GATEWAY` value), `bifrost_wins` is the route's `announce`; `GATEWAYS` maps
  names to routes and `model_gateway` picks from `registry()`.
- The memory service is sent the agent's whole model endpoint (`trellis.contracts.Endpoint`)
  where it took a virtual key (`MemoryScope.register_endpoint`, was `register_model_key`),
  needing trellis-memory with endpoint registration; trellis-contracts 0.6.3 and bifrost-sdk 0.4.

- A conversation is its tenant's, its user's and its thread's (`identity.conversation_key`, a
  digest of the three): the memory service's thread (its window, the OpenAI Agents
  `MemorySession`, `h.add_document(thread=)`), a graph's own checkpointer `thread_id`, the turn
  a busy conversation waits for in process, `start`'s default `concurrency_key`
  (`thread:<conversation>`) and the trace's `session.id` were keyed by the bare thread id, so
  two users (or tenants) giving the same `thread=` shared them. A conversation kept under a
  bare thread id before this release is not continued: its next run starts a new one. Read a
  graph's own state with `thread_id=await h.conversation(user=, thread=)`. AG-UI answers an
  interrupt only for the user whose run it is (`404` for another user's thread named alike).

### Changed

- The context's line about earlier tool values that are out of date now asks the model to
  call a tool again only for a value the question needs, and still never to answer with an
  earlier one (`snapshots.NOTE`). It said "call them again; never answer from the earlier
  ones", and on a turn that needed none of them ("Put that in a PDF for finance") ReAct
  re-fetched every input and often dropped why it could not make the file. Haiku, three
  repeats: that turn 1/3 -> 3/3 (4 of 10 across every ReAct run on main); the freshness
  cases 27/27 turns before and after.
- The tool hints narrow what the model is offered only from 30 tools in the run
  (`agent.NARROW_FROM`). Below that, every tool is offered and the hints' tools section
  still says which tools fit. Narrowing a set of 20 hid a tool the question needed (a name
  looked up before its id) in 22-26% of turns. Those turns were wrong 2-3 times as often, on
  every adapter.
- A stall no longer ends the run with no answer. A stall is the same call with the same
  arguments in `max_repeats` steps, or every call failing in 3 steps in a row. The model is
  now told so and called once more with no tool, as `StepLimit`'s last step is. The user
  gets an answer that says what went wrong, for example that the tool timed out. The run
  still stops (`ModelError`) when that call gives no answer.

### Fixed

- With a sandbox, a kept result's rows are `query_result`'s to count, sum, filter, rank and
  group, and code is for what a query cannot make. The stub's code note gave the same job to
  the sandbox ("to count, sum, filter, rank or group its rows, run code over that file"), so a
  model computed in its own Python: 105 SKUs under a 40% margin where every query said 104
  (`ReAct` with a sandbox, `long-data-03`). The note now says the file is there for a chart, a
  formatted workbook or a script, read from the file and never typed into a command; a table
  read whole says so too (its file is in the sandbox as well: 1,528 values were typed into one
  command).
- `ReAct` given a Deep Agents capability has one owner of a small window. Under 32,000
  tokens (`automatic.MIN_WINDOW`: no room for Deep Agents' tools from the first step) its
  summarization is no longer placed either, and `FitWindow` fits the request as on `ReAct`
  alone. With both, the summarization saved a second copy of each table the run kept and spent
  model calls on summaries: the small-window cases were 6 of 8 right with a backend against
  8 of 8 alone. Haiku, a backend, after: `long-data-02` at 16,000 tokens right in 12 s (out
  of time at 420 s), `long-multi-02` at 8,000 right in 24 s (wrong, 125 s), the 14-turn chat
  at 6,000 right in 69 s (113 s). From 32,000 tokens up nothing changes.
- `query_result` no longer runs a run out of its time on a small window with a backend. A
  table read whole is kept and sent with its note; Deep Agents then saved that whole message
  as a file of its own, and the query loaded the copy as one more table: a JSON result
  followed by the note read as "CSV" whose header was the JSON line, 3,902 columns, and
  typing them in one statement ran for minutes with no interrupt stopping it (`ReAct` with a
  backend, a 16,000-token window, `long-data-02`: 420 s, the run's limit). A graph's copy of
  a result the run keeps is now that result (one table; asked by the copy's path, the kept
  rows), and typing counts 64 columns a statement with the load's time looked at between two,
  so `LOAD_SECONDS` holds for any table. The same case now ends in 69 s.

- A file meant for the user that a sandbox command wrote outside the kept folder is said at
  once. Only `outputs/` of the working directory is kept; a model copied its export to
  `/outputs/` at the root, nothing was kept, and its answer said the file was saved (`ReAct`
  with a sandbox, `bf2-mixed-04`). A command that names an `outputs` folder is now told with
  its result what the kept folder holds, with its whole path, or that it holds no file yet
  (`SandboxSource.outputs_said`: Deep Agents' `execute` and `sandbox_exec`); a command that
  names none costs nothing more.
- `FitWindow` gives the tools back once it leaves the older turns out. A long chat on a small
  window was fitted in order: the tools narrowed, to none past `FIT_KEEP`, then the older
  turns left out — and the tools stayed out, though the room the turns took was free. Every
  turn after that offered the model no tool (`create_agent` with `middleware()`, a 6,000-token
  window, Haiku, `advconv-05`: from the fourth turn on, 567 tokens a request, "I only have a
  file-reading tool"). The tools the narrowing dropped are now offered again as far as they
  fit: the same case on Haiku fetched the figure again on its last turn and passed every check
  (0 of 16 failed; 1 of 16 and the answer before).
- `FitWindow` leaves the older turns out before the tools a question needs, and starts the
  latest turn at the user's question. Narrowing kept 8 tools counting the ones it must keep,
  so on Deep Agents (8 state tools) it kept none of the question's; and once the results were
  cut the request fitted with the older turns kept and the catalog tool gone (the `deepagents`
  adapter, 6,000 tokens, `advconv-05`: 0 of 12 catalog questions answered). Now 8 are kept
  besides those it must keep, and the tools are narrowed past them only after the older turns
  are left out. A note the step limit or the budget appends to the call is no longer taken for
  the question: a request over the window kept the note alone, and the model answered that it
  had looked nothing up.
- `FitWindow` leaves the older turns out in layers: first their tool calls and results, the
  oldest turn's first and only as far as it must, each such turn then its question and answer
  (what memory's window gives of an older turn); whole only when those do not fit either. They
  went all at once: with the tools kept for the question (above), a 14-turn chat on a
  6,000-token window lost the first turn's answer with every other, where all 14 questions and
  answers were a few hundred tokens (the scripted `deepagents` run of `advconv-05`, its last
  turn: 54 messages cut to 2; now 52, the oldest turn's call and result left out).
- A LangGraph graph that keeps its own thread (a checkpointer: `create_agent`, with or
  without `middleware()`, a hand-built graph) can be continued after a run stopped mid-call
  (`mode="interrupt"`, a time limit) or left paused on a call while the user wrote again. The
  thread held the model's call with no result, and Anthropic refused every later turn of it
  (400: "`tool_use` ids were found without `tool_result` blocks"); the break-it set on Haiku,
  `advexp-01` and `advfile-02`, ended two turns each ERROR. The next turn now answers such a
  call first with a failed result saying it has none (`langgraph.STOPPED_CALL`); a Deep Agent
  answers it itself (its `PatchToolCallsMiddleware`) and is left to. The complex suite's
  `answered` probe checks it.
- OpenAI Agents: a write the person allowed for the conversation no longer asks again for the
  other calls of the same model reply. Calls governance holds at the SDK's gate
  (`needs_approval`) wait there together, and a resumed `RunState` keeps each one's pending
  approval without asking its gate again: the person was asked about every one of them, in the
  SDK's bare shape ("Approve <tool>?", no choices). Governance now decides each of them when
  the run resumes, one by one, after the answer to the one before: a call allowed for the
  conversation runs, and one that still asks (an `irreversible` tool) asks with governance's
  question and choices. Live (Haiku, 46 runs each): 14 runs asked again before — every run
  with parallel writes allowed for the conversation, streamed and after a handoff too — and 0
  after.
- A question a tool asks (`ask_user`, a schedule tool's "update it?", any `Runtime.ask` in a
  tool, Claude's `AskUserQuestion`) is asked once on every adapter (#203). OpenAI Agents and a
  graph with no checkpointer run a resumed run again from its input, and Claude and Kimi tell
  their model to repeat the paused call; a real model words that call differently, the journal
  knew a call only by its content, and the person was asked again on every resume. The call a
  pause came from within is now kept as the model made it, with its place among the run's
  tool calls, and the call of that tool made there when the run resumes runs as it
  (`Replay.made`): the answer is for the arguments the person saw. The model is told which
  call that is, with its arguments (`RESUMED_ASKED`: a resumed Claude or Kimi session, which
  was told only to repeat "the call with no result"; an OpenAI agent run again from its
  input, which was told nothing). Approvals stay exact. Haiku, the four rows of #203
  (`benchmark.cost.schedules`), runs that paused on a tool's question: Claude 7 of 7 right
  (#203: three of the rows failed), OpenAI Agents 6 of 7 (4 of 7 before its model was told).
- A Kimi call that asks permission carries its arguments when the model streamed them: Kimi
  asks before it starts the call, so its arguments were only in the call's streamed updates,
  which the adapter dropped, and a pause on `Bash` showed `{}` (no command) to the person and
  to governance. On Haiku, the break-and-fix suite could approve none of 8 such pauses.
- A framework's built-in tools no longer count toward the tool hints' narrowing threshold
  (`NARROW_FROM`, 30): only the run's own tools do (`Runtime.own_tools`). Claude Code's and
  Kimi's built-ins, and Deep Agents' `task` and file tools, are tagged `builtin`. Counted with
  them, a Claude or Kimi run of 14 tools of its own narrowed, and the tool a question needed
  (`find_sku`) was never listed for the query: 4 missed turns in the break-and-fix gate.
- A run never ends `SUCCESS` with no answer. A reply that reached the model's output limit
  before it answered (no text, no tool call) ended LangChain's loop, and the run succeeded
  with an empty answer: two LangGraph turns at 4,096 tokens in the break-and-fix gate. In
  `ReAct`, `middleware()` and any `create_agent` or Deep Agents graph the model is now asked
  once more, told so (`budget.CUT_OFF`) and offered no tool (an `output_limit` warning).
  Claude Code and Kimi recover such a reply themselves. A run that still ends with no answer,
  on any adapter but a function, ends `ERROR` `NO_ANSWER` saying why.
- Kimi no longer schedules prompts that never fire. `kimi acp` runs for one attempt and ends
  with it, so a `CronCreate` schedule could not run, yet Kimi scheduled it and answered as if
  it would (found by #121; the break-and-fix gate paused on one). Kimi's own switch,
  `KIMI_DISABLE_CRON=1`, is now set in its environment (`acp.KIMI_ENV`, whatever the agent's
  own `env` says), as Claude's cron tools are disallowed: the call says scheduling is off. The
  cron tools left the run's tool set (`KIMI_OUTLIVES_THE_TURN`). ACP cannot take a built-in off
  Kimi's list, so Kimi still lists them.
- A `create_agent` or Deep Agents graph wrapped without `middleware()` computes over large
  results too: its harness tools' large results are kept, and the model is offered `read_file`
  and `query_result` once the run keeps one, as with `middleware()`. Before, it was offered
  neither, and summed rows by hand: 5 analytics turns in the break-and-fix gate, two of them
  past the 4,096-token output limit. The harness's narrowing copy offers them as schemas, and
  the graph's tool node answers them. A hand-built `StateGraph` still binds its own tools.
- A helper's own time limit (`h.wrap(run_timeout=)`) holds when it runs as a child of a run
  with a longer limit: before, the parent's remaining time replaced it, so a helper wrapped
  with 0.2 s ran its full 2 s (found by the adversarial matrix row X09).
- A Kimi run looping on one call ends with one answer (ADV-9): Kimi's own repeat breaker
  (`KIMI_CODE_REPEAT_BREAKER`: the same call 12 times in a row) ended the turn with no answer,
  the reason only in its log (`stopReason` `repeat_breaker`). When a turn ends with no answer
  after a loop (the bridge's refusal, `bridge.stalled`, or Kimi's breaker on its own tools),
  Kimi is asked once more in the same session, as at its step limit, told the turn stalled
  (`bridge.TURN_STALLED`, for this turn only); a `stalled` warning says so.
- A Claude Agent SDK run at its `max_turns`, and a Kimi run at its step limit, end with one
  answer, as `ReAct` and OpenAI Agents do (#117). Claude's query ended `error_max_turns` (and the
  SDK raised the CLI's exit after it): its session is resumed once (Claude's own `resume`), told
  the limit is reached, for one turn with no tool. Kimi ended the turn with no answer, the
  reason only in its own log (`loop.max_steps_exceeded`): it is asked once more in the same
  session. A `step_limit` warning says so on the stream. Both are told the limit is for this
  turn only (`budget.TURN_LIMIT`): the session keeps the message, and told ReAct's "This run has
  reached its limit", a model answered the conversation's next turn "I've reached the
  tool-call limit" without calling a tool.
- When memory holds nothing for a question (or only part of it) and the run offers
  `memory_search`, the note that says so now also tells the model to search the user's
  earlier conversations first (`kinds=["message"]`) before saying a detail is missing
  (`agent.EARLIER_CHATS`). Told only to offer to look it up, every adapter asked the user
  again for what they had said in an earlier chat ("the cardigan in that same colour, but in
  cotton"). Haiku, ReAct, three repeats: that turn went from 0/3 to 3/3 right, and the turns
  the note reaches went from 15/18 to 18/18, at about half a model call more each.
- `ReAct` with memory off and a known window replays each earlier turn whole — its tool calls and
  their results, not only its question and answer — so a follow-up has the figures behind an
  earlier answer (the vendor read, the 503 behind an explanation); clearing and `FitWindow`
  fit them to the window, and a result past its tool's age is marked out of date as memory's
  window marks it. Kept per conversation in this process (ADV-7).
- A large result a conversation's turn saved stays readable in its later turns: a follow-up's
  `read_file` or `query_result` on the path its history names found "File not found", so every
  what-if needed the whole fetch again. Kept per conversation in the process that saved them
  (`Agent.results`, bounded); a path no longer kept says so and how to fetch it again (ADV-6).
- A worker that dies (a `BaseException` that is not an error) in a harness tool an ACP agent
  called ends the run's attempt, as an in-process tool's does. It ended only the MCP server's
  own task group, and the run went on as if the call had failed (the `X15-kimi-…` matrix cells,
  "the worker did not die").
- An ACP agent's own usage counts toward the run's budget. The adapter said it read ACP's
  `usage` on a prompt's answer, and its test asserted nothing: it was never read, so an ACP
  agent other than Kimi (whose usage log is read as the turn runs) spent with no count and no
  cap. It is counted now when the harness keeps no usage log of the agent.
- The Claude Agent SDK loads the harness's tools from the first step. Claude Code defers every
  MCP server's tools behind its `ToolSearch` unless the server's config says `alwaysLoad`, so
  each turn's model saw only the tool names and spent a step loading them (a model that called
  one unloaded got a validation error and called it again). The harness's `trellis` server now
  says `alwaysLoad`: which tools a run offers is already the harness's choice (the tool hints,
  memory's `tool_search`). A team's own servers keep the CLI's deferral.
- A Deep Agent of yours on a backend outside its state (a disk, a store, a sandbox) had its
  file tools run ungoverned: a `write_file` changed a real file with no journal, record or
  approval. They are governed now, reads and writes, as `ReAct(backend=)` has them
  (`middleware.declare_files`, marked when the graph is wrapped).
- An ACP agent (Kimi Code) gets the memory context marked off from the question, as `ReAct`'s
  is (`history.ASKED_WITH`, moved there from `middleware` so an adapter without LangChain uses
  it). ACP's prompt has no other place for it: the context went as a bare first block, and Kimi
  on a small model read it as the user's message ("your message doesn't include a question").
- A Claude Agent SDK run no longer offers Claude Code's schedules. Its CLI runs for one attempt
  and ends with it, so a scheduled prompt (`CronCreate`) or a wake-up (`ScheduleWakeup`) never
  fires; offered, Claude answered "set this up every Monday" with a schedule nothing kept. They
  join the query's `disallowed_tools` (`adapters.claude.OUTLIVES_THE_QUERY`), after the team's.
- The memory context no longer breaks a provider's prompt cache from one turn to the next.
  A `create_agent` graph (`ReAct`'s, Deep Agents', yours) sent the context, new for every
  question, as a system message ahead of the history, so the next turn shared nothing past
  the instructions with this one. The model now gets it as the first part of the turn's
  question, after the history; the graph's state is unchanged. With a prompt-caching
  middleware that marks the request (LangChain's `AnthropicPromptCachingMiddleware`), the
  answer ending the history is marked too (`middleware.history_marked`, audit K1). The
  context is marked off from the question (`middleware.ASKED_WITH`), so a question after a
  long context does not read as one more saved note.
- Anthropic's prompt cache is on for every Anthropic chat model `ReAct` is given, on
  LangChain's loop and on Deep Agents'. A model name (routed to the provider's own SDK) is not
  a `ChatAnthropic`, so Deep Agents' `AnthropicPromptCachingMiddleware` skipped it, and plain
  `ReAct` had no caching middleware at all: nothing was cached. `middleware.PromptCache` runs
  LangChain's middleware (one given to `ReAct(middleware=)`, its settings kept) on the chat
  model the call is made with, in Deep Agents' own one's place, and marks the answer that
  ends the history. Any other provider's request is unchanged. The small hosted model by name,
  18 multi-turn cases: cached share of input 0 → 0.87, uncached input −87%, cost −62%.
- Anthropic's API given as an OpenAI-compatible endpoint (`LLM_BASE_URL=https://api.anthropic.com/v1/`)
  is called with Anthropic's own client (`ChatAnthropic`, the same endpoint and key), so its
  prompt cache is on: the OpenAI compatibility layer drops prompt caching, as Anthropic's docs
  say. `LLM_GATEWAY=openai-compatible` keeps the OpenAI-compatible client; `trellis doctor`
  says which client is used.
- A live tool's value from an earlier turn reads as out of date in every adapter, not only
  where memory's window replays the conversation. A `create_agent` or Deep Agents graph keeps
  its own thread (its checkpointer), so its earlier results are marked in the request it sends
  (`snapshots.EARLIER`; the graph's state is unchanged). The OpenAI Agents memory session
  marks them as memory's window does. In both, the tool stays offered.
- A model looping on one call is stopped on every adapter: the tool bridge does not run the
  same call a third time in a row and tells the model to answer with what it has (a `stalled`
  warning); a graph without `middleware()`, a Deep Agent and the Claude CLI ran all 30 (ADV-9).
  OpenAI Agents offers no tool on the turn after (its `FunctionTool.is_enabled`), so the
  model's reply is the run's answer: it looped on to the SDK's `max_turns` (10) and answered
  about the limit, or ended `ERROR` when that last call made no answer.

- A run at its step limit ends with one answer: `ReAct` at `max_steps` (LangChain's
  `ModelCallLimitMiddleware` counting) and OpenAI Agents at `max_turns` (the SDK's own error
  handler) call the model once more, told the limit is reached and offered no tool, and its
  answer — what it found, what is left — is the run's: not LangChain's bare "Model call limits
  exceeded" nor `MaxTurnsExceeded` with no answer. One extra model call at most, through #76's
  last-answer path.
- A run's first scratch write (Deep Agents' `write_file` or `edit_file` on the graph's state)
  says the file is the run's own scratch copy, which the user cannot open or download
  (`middleware.SCRATCH_NOTE`). Asked for a chart, a model saved an SVG at `/tmp/…` in the
  graph's state and told the user to open it (break-and-fix round 1, Deep Agents).
- A conversation is no longer lost when memory fails mid-chat. Where memory replays the
  conversation (its window) and its context call fails (an outage, the circuit open), the
  earlier turns come from the run store, as with memory off; before, the model was sent the
  question alone and answered "this conversation has no earlier list" (break-and-fix round 1).
- `query_result` adds money up exactly, on both engines: a column of decimals as written (at most
  15 digits) is `DECIMAL` — DuckDB's own `DECIMAL(p, s)`; on SQLite a `REAL` whose `sum`,
  `total` and `avg` (a window's too) add up in Python's `decimal` — and a number in an answer
  is written as SQLite writes a `REAL` (15 significant digits). 6,000 two-decimal refunds
  summed to `32266.149999999998` (ADV-2).
- OpenAI Agents: a call to a tool the model made up is an error the model reads and the run goes
  on (the SDK's `tool_not_found_behavior="return_error_to_model"`), not a `ModelBehaviorError`
  that ended the run with no answer (ADV-8).
- A blank message (empty, or whitespace only) opens no run: `run`, `stream` and `start` raise
  `ConfigurationError`, AG-UI answers `422`, an A2A task ends `rejected`. It was sent to the
  model and kept in the thread, where a provider that refuses a blank user message (Anthropic)
  would fail every later turn (ADV-1).
- `StallGuard`: three steps in a row in which every call failed stop the run only when a failure
  among them repeats (the same tool, the same error). A model correcting itself — a wrong type,
  then a missing argument, then a made-up tool name, then the right call — goes on to its
  answer, bounded by `max_steps` (ADV-5).

- A kept large result's note says its path is the run's own working copy, which the user
  cannot open or download (`results.PRIVATE`). Asked for an Excel export, a model told the
  user the rows were "saved as CSV at /large_tool_results/…, open it in Excel".
- A table of 30 rows or more that fits the context is read whole and also kept, so `query_result`
  counts, sums, ranks and joins over it exactly (`tools.results.tabled`). Before, only a
  result over 80,000 characters was kept, so a small model added up hundreds of rows by hand
  and got them wrong.
- A Docker sandbox's anonymous volumes (an image's `VOLUME`) are removed with it: before, each
  run of such an image left one volume behind (50 runs, 50 volumes; now none).

- A tool call whose output is over 256 KiB of JSON is recorded with the memory service again:
  the service refuses a larger recorded output (422), so the call's record was lost and the
  service never learned from it. The output is recorded cut to fit, saying so
  (`clients.memory.recorded_output`).

### Changed

- The note the model gets when memory holds nothing (or only part) for the question says
  what an honest answer does: name the detail it does not have, and offer to look it up or
  ask the user for it, instead of a bare "say you do not know" (`agent.ABSTAIN_NOTES`).

### Added

- `query_result(save_as="csv" | "xlsx", file_name=)`: a query's every row kept as a file for the
  user (`Runtime.save_file`), in a run with no tool that runs code (`tools.export.runs_code`);
  each adapter offers the run's own variant (about 50 tokens more, and none where
  `query_result` is not offered). Excel needs the new `xlsx` extra (openpyxl).
- `query_result(file_path="/files/<run>/<name>")` loads a file kept for the user from the store
  as the table `result` (Excel too), beside the run's own results: one query compares an earlier
  file with today's data, and its answer says where each table's rows come from and when they
  were fetched.
- Files kept for the user are read back by later runs, within the run's tenant and user: each
  file has a record beside it (`.<name>.json`: the run, what made it, the query and the results
  it read with their fetch times, the run's tool calls); a run of a chat with files is told of
  them as it starts (one line each); `read_file` reads `/files/<run>/<name>` (CSV and Excel as
  rows, with how it was made) and `/files` lists every chat's. A deleted file is said to be gone.
- A failed sandbox command says why when the sandbox knows (`sandbox.base.hint`): a command
  killed (exit 137) or out of memory names the memory limit it went past; a missing Python module
  says whether the sandbox can install it (no network: use the standard library). In
  `sandbox_exec`'s result as `hint`, at the end of Deep Agents' `execute` output.
- A sandbox's files for the user: the command tool says that files written in `outputs/` are
  given to the user. When the run succeeds, each file directly in `outputs/` is kept in the file
  store (`sandbox.delivered`: named in the journal, announced, served over AG-UI) before the
  sandbox is deleted.

- The sandbox's environment card: `sandbox_exec`, and Deep Agents' `execute` under
  `ReAct(backend=sandbox())`, are described with the image's Python version and installed
  distributions, and with no network, that nothing else can be installed
  (`SandboxSource.card`). The card is read once per process in a sandbox made for it alone.
  [sandbox.md](docs/sandbox.md) has an image recipe that installs from your index
  (`PIP_INDEX_URL`, `UV_INDEX_URL`, a build secret for credentials).

- `trellis.ask_user()`: an opt-in tool the model asks the person with — free text, a choice
  (`options`), a `date`, a `date_range` or a `number` — through the run's own pause, the answer
  its result. The interrupt names the `ask_user` component (`props`: `kind`, `options`) for an
  app's own picker, carries the schema and widget hints for any other UI, and its question says
  the kind of answer for plain chat ([interrupts.md](docs/interrupts.md#asking)).
- AG-UI activity: an `ACTIVITY_SNAPSHOT` after each tool call that ends groups the run's calls
  into one line, `used 2 tools · ran 1 command` ([surfaces.md](docs/surfaces.md)).
- AG-UI parity with CopilotKit-style clients (`frontend.py`): the request's `tools` are offered
  to the model beside the agent's own (one of the agent's by the same name wins, with a
  warning); a call streams its `TOOL_CALL_*` events and pauses the run (an interrupt whose
  reason is `frontend_tool`, its `toolCallId` the call's), and the client's result — a `tool`
  message with that `toolCallId`, or a `resume` entry — is the call's output. `context` and the
  `state` reach the model in the pushed context, together at most half of its token budget;
  the run reads and sets the state (`Runtime.state`), each change streamed as `STATE_DELTA`
  (a JSON Patch; `STATE_SNAPSHOT` where there was no object to patch), and a resume reads the
  state the client sends. `forwardedProps.mode` (AG-UI) and the message's `metadata.mode`
  (A2A) are the run's `mode` (queue, interrupt, steer). A call's paused `TOOL_CALL_RESULT` is
  no longer sent on AG-UI: the call has no result until the run resumes. New dependency:
  `jsonpatch`.
- MCP elicitation: an `mcp(...)` server that asks the person in the middle of a call pauses
  the run as `ask` does — one field of a few values a choice (a dropdown), any other form a
  form with the server's schema (a `format: date` field a date picker), a link a choice — and
  the answer goes back to the server when the run resumes, on both MCP protocol eras
  (`tools/elicit.py`; [tools.md](docs/tools.md#a-server-that-asks-mcp-elicitation)).
- MCP resources: an `mcp(...)` server that has resources gets `<server>-read_resource`, its
  description the map of what there is (resources and templates, at most 20, with the server's
  `lastModified`); it reads one by its URI (a binary one described) or, given none, lists them
  all as rows. A large resource is kept, paged and queried as any large result (`tools/resources.py`;
  [tools.md](docs/tools.md#a-servers-resources-mcp-resources)).
- A file store for the files runs make for their users (`trellis.harness.files`, on fsspec):
  `TRELLIS_FILES_URL` (`gs://`, `s3://`, `az://` with `gcsfs`, `s3fs`, `adlfs`; `file://`),
  else the XDG data folder. `Runtime.save_file(name, data, source=)` keeps a file under
  `<tenant>/<user>/<conversation>/<run>/`, names it in the run's journal and announces it (the
  `file` event); `serve_chat` serves it to the run's own user at
  `GET {path}/runs/{run_id}/files/{name}`: a 5-minute signed link where the store signs, else
  streamed. Stored only: never parsed or remembered. New dependency: `fsspec`.

- Forget by chat: `memory_forget` of what the user said ("forget my address"), which the memory
  service refuses an agent, asks a person through the approval path (the run pauses as any
  call that asks does) and, approved, forgets it as the user; rejected, the model reads why.
  A memory the agent wrote is forgotten at once, as before. Needs the memory service to name
  the memory it refuses (`details.memory_id`); an older one's refusal stays the error it was.
- Where a tool's result came from: `tool(response_format="content_and_artifact")` (LangChain's)
  returns `(content, artifact)`, the artifact a `Citation(name, date, link)` or a list of them
  (also a LangChain tool's own artifact); the model reads the content alone and the call's
  outcome keeps the citations in `metadata["sources"]`, so the run's trajectory has them.
- The turn written to memory carries its run record (`Said.facts`, under
  `custom_metadata["run_record"]`, plain values): each tool result its call's status, seconds,
  sources (the trajectory's outcome of the same call), when it was fetched (`fetched`, UTC)
  and its tool's `max_age`; the turn's last message the run's status, seconds and approvals —
  what the memory service's steps list of the turn shows, with its evidence line for "why" and
  "how sure" (trellis-memory 0.6.2). The fetch time is said there only: a tool result written
  to memory is no longer stamped `[snapshot of <tool> from <UTC time>]`, and a replayed result
  past its tool's age is marked out of date from its run record.
- A `ReAct` agent with a known window sizes the conversation the memory service replays
  (`conversation_token_budget`, trellis-memory 0.6): what one request may hold (95% of the
  window, as `FitWindow` fits it) less its instructions, offered tools and question
  (LangChain's `count_tokens_approximately`), the memory context's budget and 1,024 tokens for
  the reply (`Agent.conversation_budget`). Tool-result clearing (`ThisTurnsResults`, LangChain's
  `ClearToolUsesEdit`) clears only the turn under way's older results, never the replayed
  turns' that memory already sized.
- The cost benchmark's `--suite explain`: two-turn conversations, memory on, whose second turn
  asks about the first answer (its steps, sources, tools, time, approvals...) or is an ordinary
  follow-up, scored strictly against turn 1's own journal record (exact tool names, source
  names and dates, the step count, seconds within a tolerance), with the made-up claims and
  leaked template tags counted, every model request kept, and `--render` checking what a
  llama.cpp chat template shows the model (`benchmark/cost/explain.py`).
- What a finished run spent is on its end: every `RUN_FINISHED` carries `data.spent` (tokens,
  cached tokens, dollars, model calls, tool calls — its sub-agents' runs and earlier attempts
  included), which agent-runs' event log keeps (ADV-11).

- Large results in `ReAct` without a backend and in a `create_agent` graph with
  `middleware()`: kept in the run and previewed, paged with `read_file`, as on OpenAI Agents
  and Claude (`tools.results`); a result `FitWindow` cuts to fit a small window is kept too,
  its cut naming the `read_file` call that reads on from there.
- `query_result` runs on DuckDB when the new `query` extra is installed (in `all`), and on
  Python's own SQLite otherwise, chosen by what is installed ([ADR 0007](docs/adr/0007-query-engine.md)):
  one contract on both (the description names the engine; the same tables, column typing,
  `percentile_cont(x, p)` and `julianday(d)`, and limits), DuckDB locked after loading (no
  file, network, extension or setting; a 512 MB `memory_limit`). Loading a run's 4 results
  of 50,000 rows takes 0.37 s (was 1.01 s), of 500,000 rows 2.5 s (was 9.5 s); 8 calls at
  once over 50,000 rows take 1.8 s (was 7.2 s), over 500,000 rows 12 s (was 89 s)
  (`benchmark/query_engines/results/harness.md`).
  Both engines: a number is only what SQL writes as one (`1_000`, `0x10` stay text), a nested
  JSON value is its compact JSON text, a boolean answers `true`/`false`, a value a SQLite
  query builds is at most 64 MB, and a query past its time is interrupted by a watcher
  thread on either engine.
- `query_result`: read-only SQL (Python's own SQLite, in memory, no dependency) over every row
  of the run's saved results — each a table named by its tool, so one query joins them — with
  formulas, window functions and statistics (`stddev`, `median`, `percentile_cont`, `corr`,
  `regr_*`), offered with `read_file` on every adapter, bounded in time, input, sort memory and
  answer (`tools.query`). A tool declared `paged=True` is fetched to its last page in one call
  (`tools.pages`). A run with a sandbox finds every kept result as a file there too.
- Freshness: a tool's data is live by default; `tool(max_age=)`, `tool(freshness="static")`
  (or `"live"`), a LangChain tool's `metadata`, an MCP tool's `_meta` say otherwise
  (`tools.base.data_of`). Tool results replayed from memory's thread past the tool's age
  (their fetch time is in their run record) are marked out of
  date, the context says so, and the tool stays offered (`trellis.harness.snapshots`).
- `benchmark/cost`: the `aggregate` and `freshness` classes over 10,000 SKUs.
- Tool chains (`trellis.harness.tools.links`): which tool's output is another's argument, read
  from the schemas the tools publish (a function's return annotation, now its
  `ToolSpec.output_schema`; an MCP tool's `outputSchema`), said at the end of each linked
  tool's description (`Chains: find_sku → sku_id → get_stock.`) in every framework, and kept
  whole when the tool hints narrow what is offered ([tools.md](docs/tools.md#tool-chains)).
  `benchmark/cost --suite classes --classes chain` measures two- to four-call chains.
- `docs/research/`: the improvement backlog, the evaluation protocol every change must pass to
  be kept, the scenario coverage audit and the self-explanation research.
- Conversations across runs ([ADR 0005](docs/adr/0005-conversations-across-runs.md)):
  - with memory off, a run of a conversation is given its earlier turns from the run store
    (each run's question and answer) where the framework keeps no thread of its own —
    messages for `ReAct`, graphs and OpenAI Agents, `agent.history` for a function, the
    context's text for Claude and ACP;
  - `run(mode=)` / `stream(mode=)`: `"queue"` (default, as before), `"interrupt"` (cancel the
    conversation's working run and continue), `"steer"` (give the message to the working run
    at its next step: `HarnessTools.before_model`, OpenAI Agents `call_model_input_filter`,
    Claude `PostToolUse`; a function, ACP or a graph without the harness's middleware waits as
    `"queue"`, said once — `Adapter.steers`);
  - one id per message (`conversation.message_id`): the AG-UI text message and
    `TOOL_CALL_RESULT` ids, and each message's `custom_metadata` in the memory service
    (`message_id`, `run_id`, `tool_call_id`), stable across a resume;
  - a Claude Agent SDK or ACP conversation continues its last turn's session in this process
    (`agent.sessions`).
  - `HarnessTools` (in `ReAct` and `middleware()`) has a `before_model` hook: one more
    LangGraph step per model call, so a `recursion_limit` set to the bare minimum needs one
    more.
- `h.conversation(user=, thread=)`: the key a user's conversation keeps its state under.
- `OpenAICompatible`, `Bifrost(OpenAICompatible)` and `ProviderSDK` routes, selected by
  `LLM_GATEWAY` from one registry that packages extend under the entry-point group
  `trellis.gateways`. Bifrost's features ask `gateway.has(Capability.X)`; new capabilities
  `SKILLS` and `ANTHROPIC_ROUTE` (the Claude Agent SDK's routed environment).
- `LLM_AUTH`: bifrost-sdk's auth strategies by name — `bearer`, `google` (a refreshed Google
  token), `aws` (SigV4) — on every model client, the judge and `doctor`'s probe.
- Optional extras `trellis-harness[anthropic]`, `[gemini]`, `[vertex]`, `[bedrock]` (the last
  two with bifrost-sdk's `[google]` and `[aws]` login strategies); `vertex:` and `bedrock:`
  model names for LangChain's `init_chat_model`.
- `trellis doctor` names the route, its auth and where model profiles come from, checks the
  declared route against the endpoint (a `bifrost` route must answer MCP), and refuses
  settings that fit no route with the reason.
- A conformance suite over every registered route, auth strategy and profile against stubs of
  OpenAI's chat completions, the Anthropic, Gemini, Ollama and Bifrost endpoints that speak it,
  a Google token refresh and an AWS SigV4 signature recomputed from the specification.

### Removed

- `automatic.ToolSelection`, `react.defaults_on` and the `benchmark.cost` variant
  `main+selector`: a harness fallback to LangChain's `LLMToolSelectorMiddleware` when memory
  gave no hints, which ADR 0003 §6 rules out (one owner of tool narrowing: memory's hints). A
  team adds `LLMToolSelectorMiddleware` through `ReAct(middleware=)` itself.

### Changed

- A model call's HTTP status is retryable exactly when it is in bifrost-sdk's `RETRYABLE`
  (408, 409, 425, 429, 500, 502, 503, 504), the set the gateway client and the memory service
  use; the harness's own `middleware.RETRYABLE_STATUS` (408, 409, 429 and every 5xx) is gone.
  425 is now retryable; 501, 505 and the other 5xx are not.

### Removed (one clearing pass, one read-back tool)

- `read_result`, `READ_RESULT`, `READ_LIMIT`, `FIT_CLEARED` and `FitWindow`'s clearing of older
  results: LangChain's `ClearToolUsesEdit` is the one clearing pass, and its placeholder names
  `read_file` with the cleared call's id as its path (`/large_tool_results/<call id>`, Deep
  Agents' own), paged from the graph's state with the limits every kept result uses (100 lines,
  20,000 characters). `FitWindow` cuts the longest results instead (each kept whole, its cut
  naming the `read_file` call that reads on). Before, `FitWindow` cleared results to a
  placeholder naming `read_result`, a tool that request did not offer.
- `FitWindow(turns=False)` (ReAct on Deep Agents: a summarization after it) leaves tool results
  to Deep Agents too: its overflow path offloads a result whole to its backend. Before, both cut
  the same result, so a sandbox held it twice (the harness's whole copy, written in for code,
  and Deep Agents' offload of the cut text).

## 0.6.0 — ReAct with Deep Agents on demand; `middleware()` (unreleased)

`ReAct` is LangChain's `create_agent` with the harness's part on top, and Deep Agents'
`create_deep_agent`, every Deep Agents feature native, when a Deep Agents capability is asked
for — and that part is exported: `trellis.middleware()` gives a `create_agent` or
`create_deep_agent` graph of your own what `ReAct` adds.

### Added

- `ReAct` hands wide tasks to helpers at once: the `delegate` tool, offered by itself to a
  request of several independent items of one kind on a large model (never to steps in order,
  a request to change something, a small model or a helper). Its jobs take Deep Agents' `task`
  fields (`description`, and `subagent_type` or `role`); each is a child run that only reads
  (a write is refused, never asked about), its answers merged for the model to check; a
  failed, timed-out, refused or skipped job is reported so; identical jobs run once; the
  budget is shared and stops the fan-out early; cancelling the run cancels them; with
  `RUNS_URL` the jobs queue in agent-runs for any worker. See
  [docs/frameworks/react.md](docs/frameworks/react.md).
- Child runs at once, adaptively, for every engine (`trellis.harness.admission`): a parent's
  sub-agent calls, nested `agent.run`s and `delegate` jobs are admitted under an AIMD limit (1
  to 16, from 4) that rises while the container's CPU and memory (cgroup limits), the
  provider's pace and the gateway's 429s stay healthy and halves when they do not; Kimi Code
  gets it as `KIMI_CODE_AGENT_SWARM_MAX_CONCURRENCY`. The live task tree: `helper_queued`,
  `helper_started`, `helper_finished` (status, seconds, tokens, cost) and `delegate` events
  on the run's stream, every framework's helpers included. See
  [docs/runs.md](docs/runs.md#child-runs-at-once-and-the-task-tree).
- A sub-agent's child run works at most its own time limit too, not only what is left of its
  parent's.
- Kimi Code as a target: `kimi(model=..., cwd=..., env=..., mcp_servers=..., mode=...,
  sandbox=..., skills=...)` drives Kimi Code's own agent (`kimi acp`, `@moonshot-ai/kimi-code`
  2.1.x) over the Agent Client Protocol, through the official SDK (`pip install
  'trellis-harness[kimi]'`). Moonshot archived the Python Kimi CLI and its Python agent SDK,
  which is why Kimi is driven through ACP. The adapter is a generic ACP client
  (`trellis.harness.adapters.acp`, `ACPAgent`); Kimi is the one agent configured, pinned and
  tested. Everything Kimi does on its own (its tools, sub-agents and swarms, plan mode,
  compaction) passes through: the harness's tools reach it as an MCP server, every call it asks
  permission for is governed (a person's approval a durable pause, resumed in Kimi's session),
  each sub-agent and swarm member is a child run, its usage log counts toward the budget
  (tokens; dollars are a follow-up), its model goes through Bifrost with the run's headers. The
  `kimi` program's tested range is checked at each run (`compat.BINARIES`); a version outside it
  fails the run. See [docs/frameworks/kimi.md](docs/frameworks/kimi.md), including what ACP
  does not show (calls Kimi does not ask about, a sub-agent's own calls) and the sandbox's
  limit (Kimi's reads stay on the host).
- `src.kimi()`: a skill set in Kimi Code's own skills folder, written per run.
- `tools.convert.mcp`: the harness's tools as an MCP server (the official SDK), served per
  attempt on the loopback interface with a bearer token.
- Requires `trellis-contracts>=0.6.2` (its `acp` error source).

### Removed

- `ReAct(tool_guidance=, answer_check=)` and `middleware(tool_guidance=, answer_check=)`, with
  the middleware they turned on, `ToolGuidance` and `AnswerCheck` (`TOOL_GUIDANCE`,
  `ANSWER_CHECK`, `WRITE_CHECK`, `NO_RECORD` among them), the benchmark's `main+guidance`
  and `main+check` variants, and the live tool-choice test's variants (it runs `ReAct` as
  built; `TRELLIS_LIVE_VARIANTS` is gone). Measured on Granite with memory off, fresh and learned, the
  answer check lowered tool coverage by about 11 points and added about two minutes a run; the
  tool guidance added about 50 seconds a run and, without memory, dropped correct answers from
  0.73 to 0.25 — neither with a significant gain. Each old argument is refused by name with a
  `TypeError` saying what to do instead: how to choose among tools goes in `system_prompt` and
  the tools' descriptions; answers are measured with `h.evaluate` (`tool_coverage`). A run its
  tool hints narrowed is no longer widened to every tool before its answer (only `tool_search`
  adds tools). `FitWindow(optional=)` and its `guidance` step, which only dropped the tool
  guidance, go too (refused the same way). See
  [docs/adr/0002-tool-choice.md](docs/adr/0002-tool-choice.md#amendment-2026-10-28-the-guards-removed).
- `ReAct`'s `delegate` tool (`trellis.harness.delegate`), with what only it used: the wide-task
  and model-tier routing that offered it (`automatic.Delegation`, `wide`, `model_tier`,
  `SMALL_PARAMS`, `SMALL_FAMILIES`), the read-only helper runs (`Runtime.delegated`, the
  `delegated` run metadata, the read-only toolbox and the bridge's `HelperOnlyReads` refusal),
  its agent-runs queueing of jobs, the `delegate` stream event and the `delegate_8` overhead
  case. Deep Agents has helpers natively: its `task` tool, offered as before (a sub-agent of
  its own, else the general-purpose helper on a long task); the model calls it several times in
  one step for helpers at once, and LangGraph runs those calls at once. Kept for every engine:
  the adaptive limit of child runs and the live task tree
  ([docs/runs.md](docs/runs.md#child-runs-at-once-and-the-task-tree)), Kimi Code's
  `KIMI_CODE_AGENT_SWARM_MAX_CONCURRENCY`, and a sub-agent's own time limit.

### Breaking

- `ReAct` takes Deep Agents' capabilities: given `backend=` (file tools, large-result eviction,
  summarization; `sandbox()` for `execute`), a `SubAgent`/`CompiledSubAgent` sub-agent
  (`task`), `skills=`, `memory_files=` or `permissions=`, it is `create_deep_agent` (prompt
  caching, its long-task scratch files and helper); otherwise `create_agent` with
  `middleware()` and dangling-call repair — the base measured as good or better on every class
  of task (see Changed). The new signature, names following Deep Agents': `ReAct(system_prompt,
  model, *, tools, subagents, skills, memory_files, permissions, backend, response_format,
  state_schema, context_schema, cache, max_steps=12, max_repeats=3, call_timeout,
  context_window, effort, tool_guidance=None, answer_check=None, middleware)`
  (`memory_files` is Deep Agents' `memory`; its `interrupt_on`, `name` and `debug` are not
  exposed).
- `ReAct(tools=)` refuses `sandbox()` (code runs in `backend=sandbox()`) and agents
  (`a2a(url)` and wrapped agents go in `subagents=`); `max_repeats` is 2 or more, as
  `StallGuard` always required.
- `tool_guidance` and `answer_check` default to `None`, automatic — which, measured on a small
  model, keeps both off (see Changed); `True` turns either on, `False` keeps it off.
- One name per concern (the API audit of 2026-10-27). No alias is kept: each old usage fails
  with a `TypeError` (`AttributeError` for a method) naming what to use instead.
  - `h.evaluate(agent, dataset, judges, ...)` and `evaluate(target, dataset, judges, ...)`: the
    third argument is `judges` (was `evaluators`), the word of `h.wrap(judges=)`,
    `without={"judges"}` and `judge()`. Positional calls are unchanged.
  - `h.wrap(judges=[grounding()])` is refused: every wrapped run already gets the grounding
    check on a sampled share, so it would check the same runs twice.
  - `ReAct(checkpointer=, store=)` removed: a `ReAct` checkpoints into its run and its store is
    the memory service; a graph with its own is `create_agent(..., middleware=middleware())`.
  - `ReAct(capabilities=)`, `middleware(capabilities=)` and `ToolGuidance(capabilities=)`
    removed (and `middleware.CAPABILITIES`): what the assistant can and cannot do goes in
    `system_prompt`. `ToolGuidance(text)` takes a text only.
  - `h.governance_middleware()` removed: a wrapped graph's own tools are governed already, and
    `middleware()` has the same `GovernTools`.
  - `ReAct(middleware=middleware())` is refused saying that `ReAct` already has it; the refusal
    of a middleware named as the harness's says "is the harness's" (ADR 0003 point 4 says so:
    your middleware is added, one named as the harness's — `TodoListMiddleware` among them — is
    refused).
  - `serve_chat` without `identity=` reads the trusted `X-Trellis-Identity` header, as
    `serve_a2a` does (its tenant, when named, the key's): a request without it is `401`, never
    `anonymous`. `identity=` stays the override. `IdentityRefused` and the header's parsing
    (`trusted_user`) moved to `trellis.harness.identity`, shared by both surfaces.
  - `serve_a2a` keeps the same rule: a JSON-RPC call without the trusted header, or with one
    refused, is `401` (a problem document) before the SDK reads it, never run as `anonymous`
    (`trellis.harness.a2a.identity.ANONYMOUS` removed); the card stays public, and
    `identity=` stays the override. The harness's own `a2a(url)` calls send the header.
  - `h.feedback` takes a person's verdict only — `confirm`, `reject`, `correct` — and refuses
    `approve` and `edit`, the system's record of a decision on a paused action
    (`agent.resume`). `VERDICT_SCORES` lost their entries.
- `ReAct(middleware=)` with a Deep Agents middleware's name replaces Deep Agents' own (as
  `create_deep_agent` does); one named as the harness's is still refused.
- One sandbox entry: `sandbox()`, given where each engine takes it. No alias is kept.
  - `docker_sandbox()` removed (from `trellis`, where reading the name says what to use, and
    from `trellis.harness.sandbox.backend`):
    `ReAct(backend=sandbox())` takes the sandbox itself, and a `create_deep_agent` of your own
    takes `**sandbox().deep_agent()` (`{"backend": SandboxBackend(...)}`).
  - `sandbox()` is no longer a tool source itself: its three tools are `sandbox().tools()`
    (`agent.tools.use(sandbox().tools())`, the same object every time), for an engine with no
    sandbox of its own (a function, a LangGraph graph). A bare `sandbox()` given as a tool is
    refused, naming `.tools()`. Same per-run sandbox as before: made at the first call,
    journaled, paused, deleted at the run's end, reaped.
- The model hooks are removed: a model call is each framework's own (LangChain and Deep Agents
  middleware — `ReAct(middleware=[...])` —, the OpenAI Agents SDK's `AgentHooks`, the Claude
  Agent SDK's hooks), which run under `h.wrap` as without it.
  - `Hooks.before_model` and `Hooks.after_model` removed, with `ModelCall` (`trellis.ModelCall`
    says what to use). A hook class that still defines either is refused where it is given
    (`h.wrap(hooks=)`, `governed(hooks=)`): `ConfigurationError` naming the framework's own
    slot, never silently skipped. `Hooks` keeps `on_run_start`, `on_run_end`, `on_error`,
    `before_tool` (`Deny`/`Ask`/`Rewrite`), `after_tool` and `on_output`.
  - `middleware.ModelHooks(*hooks)` and `hooks.openai_agents.ModelHooks(*hooks)` take no hooks
    of yours: what they do for the harness stays — the `chat` span, `call_timeout`, the pinned
    stored prompt and a failed call's `on_error("model", ...)`; the OpenAI run's stall watch,
    hosted tool calls and budget accounting (nothing internal relied on the public hooks).
  - The feature matrix's `F71m` row (model hooks) is gone.
- Removed, Deep Agents now owning them: `automatic.JournalFiles`, `automatic.FilesState`,
  `automatic.ScratchFiles` (`automatic.LongTaskTools` offers Deep Agents' own scratch tools and
  general-purpose helper on a long task); `ModelHooks(routed=)` (it sees a routed model itself).

### Added

- Skill sources (`trellis.skills`): skills kept in a store and edited at any time, per tenant,
  workspace, user and agent, fed to each framework's own skills slot.
  - Sources: `skills.directory(path)` (`SKILL.md` folders; an allow-list `tenants:`/`users:`),
    `skills.bifrost()` (the gateway's skills repository), `skills.langfuse()` (prompts tagged
    `skill`), a store of your own (the `SkillSource` protocol: `list`, `load`, `read_file`,
    optional `changed_since`), `skills.combine(...)`. A name kept at a more specific level wins
    (agent, user, workspace, tenant, the platform-wide sources), then the source given first; a
    disabled winner hides it.
  - Slots: `ReAct(skills=src)` and `create_deep_agent(**src.deep_agent())` (Deep Agents' own
    `SkillsMiddleware`, the skills a `/skills/` route of the backend); `trellis.deep_agent(
    sandbox(), src)` merges a sandbox and skills into its one `backend=` (a `CompositeBackend`);
    `ClaudeAgentOptions(**src.claude())` (a local plugin written per run, removed after;
    `await src.claude_dir(...)` without a harness); `src.openai()` (the OpenAI Agents SDK's
    `Skills` capability of a `SandboxAgent`); `src.tools()` (`list_skills`, `load_skill`) where
    an engine has no slot — a function, LangGraph, a plain OpenAI `Agent`.
  - Per run: the run's scope; the versions pinned in its journal (`repository.journaled`, the
    stored prompts' pin), so a resume uses them and an edit applies from the next run; a deleted
    skill and a source that is down fail soft (`skills_unavailable`; the last listing stands);
    a description, a body and a file capped, a bad name or a path out of its skill skipped.
  - `repository` has again what every versioned source shares (`Kept`, `front_matter`,
    `digest`, `inside`), and `telemetry.Langfuse` reads prompts (`prompts`, `prompt`).
- Each framework page says where the sandbox, skills and hooks go on that engine, and that
  `budget=` is the one cross-engine token, dollar and tool-call cap while a framework's own
  turn limit (`recursion_limit`, `max_turns`) goes in `framework_options`.
- Chat attachments: on `serve_chat`, the user message's file parts — AG-UI 1.0 media parts
  (`document`, `image`, `audio`, `video`) whose `source` is `{"type": "file", "value":
  "<document id>"}`, a document already uploaded to the memory service — are the run's
  `document_ids`, as `agent.run(document_ids=)` takes them. Each is read first as the caller
  (`RunMemory.document`, `GET /v1/documents/{id}`), so the memory service's own read check
  decides: one it refuses or does not know is a `404` and nothing runs. Inline (`data`) and URL
  sources are a `422`: the surface uploads and fetches nothing. A text-only message runs as
  before. A2A file parts are not attachments yet.
- `trellis.middleware(*, max_steps, max_repeats, call_timeout, context_window, tool_guidance,
  answer_check, system_prompt)`: the harness's part of `ReAct` — the run's tools
  per model call narrowed per turn (the memory and gateway MCP tools among them), the graph's
  own tools governed, the stall guard, the step limit then a final answer, the budget's stop,
  planning on a long task, older results cleared and read back, the tool guidance and answer
  check, and `ModelHooks` (hooks, spans, `call_timeout`, a stored prompt pinned per run).
  `h.wrap` says once when a `create_agent` or Deep Agents graph is wrapped without it.
- `trellis.docker_sandbox()`: the run's sandbox (the lifecycle of `sandbox()`: made at the first
  command, journaled, paused with the run, deleted at its end, reaped) as a Deep Agents backend
  — `ReAct(backend=docker_sandbox())` or `create_deep_agent(backend=...)`; `execute` governed.
- `ReAct(subagents=)` takes Deep Agents' `SubAgent` and `CompiledSubAgent` dicts (a `ReAct` graph
  as the `runnable`) beside wrapped agents and `a2a(url)`: each `task` call a child run; a
  declarative sub-agent gets the loop's guards and its model name routed, and a tool it names in
  `interrupt_on` asks a person (its declared risk, as the catalog says).
- On a backend outside the graph's state (a disk, a store, a sandbox) Deep Agents' file tools
  are governed and published as any tool (`middleware.OUTSIDE_STATE`).
- `RunCheckpointer` keeps a LangGraph `DeltaChannel`'s history (its last snapshot and the writes
  since, replayed in the order they were applied) beside the latest checkpoint, so a Deep
  Agents graph's `messages` and `files` come back whole on a resume anywhere.
- `FitWindow` (in `middleware()`, so `ReAct`'s too): a run never fails because a request does
  not fit the window. Over it, the request is made to fit step by step, only as far as needed —
  the optional guidance, the tools narrowed (the used, the hinted, the relevant kept), their
  descriptions compacted, older results cleared, older turns, and last the memory context's
  lowest-ranked items (never a rule, the standing instructions or the learned plan) — each step
  said on the run (`context_fit`); a request that fits is sent unchanged. A request the
  model's server still refuses as too large (its tokenizer counts more than the estimate) is
  fitted again by the server's count and sent once more; the model's tokens per counted token
  are learned from what its replies say their requests were, so a request that fits by the
  model's own count is sent as it is, and a run's narrowed tools stay the same call after call
  while they fit. Only a user message
  that alone cannot fit fails: `ContextTooLarge` (`CONTEXT_TOO_LARGE`) naming the window and the
  size.
- With tool hints, each call is also offered the tools the memory context names (a learned
  skill's steps), beside the hinted, the used, the memory tools and what `tool_search` found.
- `automatic.ToolSelection`: LangChain's `LLMToolSelectorMiddleware` used only with no tool hints
  and over 20 tools — measured (`benchmark.cost` variant `main+selector`), not a default.
- `LIVE_SHARD=i/n` (`make live-shard`): the live suite in shards packed by the measured
  durations (`tests/live/durations.json`, `make live-durations`), each under a job's limit on a
  CPU model.
- Python 3.13 beside 3.12: CI's gates (lint, types, tests, examples, docs, the matrix, the
  overhead benchmark) and the weekly canary run on both (`python-version: ["3.12", "3.13"]`);
  the 3.13 classifier.
- `benchmark.cost` variants `deep` (`ReAct` on Deep Agents) and `deep-<piece>`, `pieces`,
  `main+guidance`, `main+check`, `main+selector`, `main@16k`; `--suite classes` (ten tasks per
  class) and `--memory`; `TRELLIS_LIVE_VARIANTS` picks the live tool-choice test's variants.

### Changed

- A run's tools are offered in the order first offered (the first call's by name, those offered
  later after them, a tool offered again in its old place), not re-sorted by name each call: the
  set only grows at its end, so a provider's prompt cache (whose prefix the tools open) is broken
  once per growth, not reordered.
- Deep Agents' summarization stands after the harness's middleware that narrow the tools, so
  its budget counts what the model is sent.
- The base was chosen by one Granite batch, each base with `middleware()` and `FitWindow`, ten
  different tasks per class (simple, multi-step, wide, a ~100k-character result, 50 and 100
  tools, 50 tools with memory on): `create_agent` equalled the best on simple tasks and was as
  good or better on every other class — on the large result it completed 10/10 runs where
  `create_deep_agent` completed 5/10 and Deep Agents' pieces on `create_agent` 6/10 —
  [docs/frameworks/react.md](docs/frameworks/react.md#the-base). The guidance and the check are
  off by default: the guidance raised coverage (0.89 to 1.00) but made the model call changes
  on 4 of 16 items that asked for none, the check added a model call per answer for no gain,
  and both broke the context's rule
  ([docs/frameworks/react.md](docs/frameworks/react.md#tool-choice)).

### Fixed
- Saving and resuming runs, for long runs and runs whose worker crashed
  ([docs/runs.md](docs/runs.md#continuing-where-a-run-stopped)):
  - A `create_agent` or `create_deep_agent` graph built with `middleware()` and compiled
    without a checkpointer kept no checkpoint: a resume or a crash ran it again from its input,
    the model asked again for every step, and a write the model planned anew (other arguments)
    ran again — seen with a worker process killed after a write. `h.wrap` now runs it as a copy
    with `RunCheckpointer()`: it continues where it stopped. A checkpointer of its own, or
    `checkpointer=False`, stays the graph's.
  - After a pause or a crash, a checkpointed graph's later call identical to an earlier step's
    (the same tool, the same arguments) replayed the earlier step's record: it was not run, and
    an approval it needed was taken from the earlier call's. The journal now keeps each call's
    record, and each answer a call read, with the step it was made in (`Journal.steps`); an
    attempt continuing from a checkpoint passes over the steps before it.
  - A long run's journal grew with every call: a `ReAct` or `middleware()` run drops a step's
    records once its checkpoint moves past it, and every run's trajectory keeps each output as
    the event stream previews it (2000 characters).
  - A graph with a durable checkpointer of its own, after a crash, started the run's turn again
    on top of the unfinished one (the question twice, a tool call left unanswered): the run's
    checkpoints are marked with its id (`trellis_run_id` metadata) and the next attempt
    continues from the latest.
  - A graph checkpoint in the journal that cannot be read back ends the run `ERROR` with
    `CHECKPOINT_UNREADABLE`, not retried and nothing run again
    (`middleware.CheckpointUnreadable`).
- A tool call a model step repeats — the same tool with the same arguments, in any key order
  (seen live: a small model on `ReAct` emitting `style_stock(style='ZZ999999')` 14 times in one
  message) — ran every time: 14 calls, 14 results back to the model, and for a write 14 side
  effects. It now runs once: each repeat runs nothing (no hooks, governance, approval, budget
  charge or journal entry) and the model reads, under the repeat's own call id, that its result
  is the first call's (`Same call as <id> above ...`); its `TOOL_CALL_RESULT` names that call
  (`same_as`). One owner, `tools.bridge` (`firsts`, `same`), fed by whoever reads the step: the
  LangGraph tool node's calls (`HarnessTools`, and `governed_call` for every tool node: `ReAct`,
  `middleware()`, `create_agent`, Deep Agents, a graph's own `ToolNode`) and an OpenAI Agents
  reply (the harness's `RunHooks`; its tools and the agent's own governed `FunctionTool`s).
  Claude and Kimi run a step's calls themselves over MCP, which carries no call id: unchanged.
  The same call in a later step runs again (`StallGuard`'s `max_repeats`); a step whose only
  run call failed still counts toward the error streak. Matrix row `F25d`.
- The tool-choice scenario's answer checks (`examples/06_scenarios/tool_choice.py`) no longer
  fail a right answer on its wording: `plain_answer` reads "no" from the same `CANNOT` words
  as `says_cannot` ("I don't have the capability to …"), and `says_no_record` also reads
  "does not have data", "doesn't exist" and "no information".

- AG-UI: a resume sent right after its pause could end with `RUN_ERROR` ("the run ended
  without a result"): the paused attempt, still finishing (its end hooks, its records) after
  announcing the pause, found the run's buffer reopened by the resume and said the run ended.
  Each attempt now answers for its own end only, and a stream closes when its attempt returned
  (after `RUN_FINISHED`, once the turn is written to memory and the end hooks ran): the next
  message's context holds the turn, and a resume finds the paused attempt done.
- A governed framework tool call inside a sub-agent whose call id equals its parent's `task`
  call id (ids are unique per conversation only) was let through ungoverned; the marker is now
  the tool's name and the call's id.
- A tenant's first runs were offered the toolbox's alphabetically first tools: the hints were
  asked before the tools just published were indexed, every hint a zero. A worker now publishes
  its agents' tools before its first claim, a toolbox's first hints wait (at most 5 s) until
  the catalog says tool search finds them, and hints whose best confidence is under 0.5 narrow
  nothing (every tool offered, with `tool_search`).
- Under Code Mode the narrowing dropped the meta-tools, cutting a run off from every tool behind
  them. The hints are asked about those tools too, and when one is hinted the meta-tools stay.
- The cost benchmark's `picks` check scored the first store an answer named, so a right
  answer that gave the other store's figures first ("S12 has 3 weeks, S40 0.2: S40 first")
  failed. It scores the store the answer concludes on. Benchmark only.
- A Code Mode script's nested calls were recorded after the run's own calls, numbered by the
  memory service in the order the log was read: a tool the run called after the script came
  before them in a learned procedure. They are now recorded in the order the gateway logged
  them, each at the step of the script that made it (the last one started by then). A script
  calling one tool twice with the same arguments is recorded once, as any call repeated at one
  step is.

## 0.5.0 — one breaking release (unreleased)

One API, each setting in its one place, no deprecated aliases: the environment says where the
services are; `Harness()` connects to them; the builder (`ReAct`, or your framework's own) says
what the agent is; `h.wrap` who it is and how its runs go; `agent.run` this call. Needs
`trellis-memory` 0.5 (the memory service's prompt-form `memory_ids`).

### Breaking: removed, with what replaces it

- `h.wrap(tools=, mcp=, skills=, timeout=)`: tools are the builder's — `ReAct(tools=[...],
  subagents=[...])`, or your framework's own tools, governed as it runs them (a graph adds the
  harness's with `HarnessTools()`; a function target calls `agent.tools.call(tool, ...)`);
  `h.wrap(run_timeout=)`.
- `Harness(governance=, prompts=, skills=, hooks=, judges=)`: hooks and judges are
  `h.wrap(hooks=, judges=)`; governance is the memory service's catalog; stored prompts are the
  gateway's.
- `h.tools`, `h.prompt_messages`, `h.model_headers` (the gateway's headers are sent for every
  routed model call; Claude's automatically), `h.resolve`, `h.built_for`, and `h.key`,
  `h.tenant`, `h.governance`, `h.toolbox`, `h.score` (internal now).
- `agent.as_tool()` (a wrapped agent in `ReAct(subagents=)`), `remote()` (`a2a(url)` is an
  async callable; `RemoteAgent` under it), `RunHandle.cancel` (`agent.cancel(handle.id)`),
  `RunHandle.run_id` (`handle.id`), `handle.result(timeout=)` (`wait=`),
  `agent.schedule(cron, input, on_behalf_of=)` (`schedule(cron, user=, input=)`).
- The skills API (`skills`, `skills_dir`, `Skill`, the gateway's Skills Repository source) and
  the prompt sources (`prompts_dir`, `Prompt`, Langfuse prompts): `stored("name", **values)` and
  `h.prompt(...)` read the gateway's Prompt Repository, the one prompt store.
- Virtual MCP selection (`mcp("slug")`): the key's MCP allow-list, in Bifrost.
- `ReAct(system=, prompt=, prompt_vars=, model_timeout=, output=)`: `system_prompt=` (a string
  or `stored(...)`), `call_timeout=`, `response_format=`; `ReAct(checkpointer=)` is for a graph
  run on its own (`h.wrap` refuses it).
- `tool/mcp/openapi/a2a/sandbox(timeout=)`: `call_timeout=`; `sandbox(provider, spec)`:
  `sandbox(provider, image=, spec=)`, Docker when no provider is given.
- `without=` names `memory_push`, `memory_pull`, `records`, `hints`, `skills`, `planning`,
  `files`, `react_auto`: the six names are `memory`, `tool_search`, `mcp`, `code_mode`,
  `grounding`, `judges`.
- Environment: `PROMPTS_DIR`, `SKILLS_DIR`, `TRELLIS_AGENT_VERSION`,
  `TRELLIS_WORKER_CONCURRENCY`, `SANDBOX`, `SANDBOX_IMAGE`, `TRELLIS_JUDGE_MODEL`,
  `TRELLIS_EVAL_SAMPLE`, `TRELLIS_GROUNDING_SAMPLE`, `TRELLIS_JUDGE_SAMPLE`, `LANGFUSE_HOST`;
  `Settings` has seven fields (`otlp_*` and `langfuse_*` are gone: their own SDKs read their
  variables). A fixed tenth of runs is grounded; each judge's share is `llm_judge(sample=)`.

### Added

- `stored(...)`, `llm_judge` exported from `trellis`; `h.wrap(description=)`;
  `run`/`stream`/`start`/`schedule(budget=)` (a run's own budget, kept with its record);
  `agent.tools.use(*sources)`; `a2a(url)(message, user=, tenant=)` outside a run.
- A Claude in-process MCP server's tool is governed by its annotations (`destructiveHint`:
  asks), as the run's tool set lists it.
- A function target as a sub-agent counts as a write unless its tools are declared.

### Changed

- Memory's window as the conversation itself: where memory owns a thread and the framework
  keeps no store (`ReAct`, a LangGraph graph without a checkpointer), the thread's recent turns
  arrive as LangChain's own messages — `HumanMessage`/`AIMessage` with `tool_calls`/
  `ToolMessage` — after the one memory system message, not as text inside it; an OpenAI agent's
  memory session gives the SDK the same turns as input items, its tool calls and results
  included. Each run's question, tool calls, results
  and answer are written back before the run returns (queued past 5 s or when memory is down),
  so the next turn reads them wherever it runs. `trellis.harness.history` holds the policy and
  the messages (`Said`, `from_window`). Needs the memory service's `window_format="messages"`.
- Redaction masks credentials in traces only. Span attributes still lose secret-named fields,
  bearer tokens, JWTs, `sk-` keys and key-like blobs; e-mail addresses are no longer masked
  (personal data is the domain's to define). The run's event stream (`agent.stream`, AG-UI,
  A2A task updates and pushes), its answer, the memory service's transcript, tool records and
  spool, and the journal now carry values as they are, so memory search and recall see the
  real data.

### Fixed

- OpenAI Agents: the tools of every agent reachable through `handoffs` (recursively, on copies)
  are governed — hooks, the catalog's rules, the journal; a `Handoff` object whose agent is
  hidden is said once. The harness's `RunHooks` are always passed, so a token budget is enforced
  without any hooks.
- Claude Agent SDK: built-in tools are governed by the SDK's own `PreToolUse` hook, so
  `allowed_tools`, `acceptEdits` and `bypassPermissions` no longer bypass governance; your
  `can_use_tool` is asked by that hook.
- History owner: one policy (`trellis.harness.history`) with a registry of RAM-only stores. A
  LangGraph `InMemorySaver`/`MemorySaver` or an OpenAI `SQLiteSession(":memory:")` no longer
  turns memory's window off (warned once); OpenAI `conversation_id`/`previous_response_id`/
  `auto_previous_response_id` count as the framework keeping the thread.
- An `approve_when` rule that cannot be evaluated asks a person (never allows), is logged once
  per rule, and is recorded on the run as an `APPROVAL_RULE_INVALID` warning
  (`ApprovalRuleError`).

### Added

- `Hooks.on_output(item) -> item`: mask what a user is shown. It runs, in order (the harness's
  hooks, then the agent's), on the answer `agent.run`/`agent.resume`/`RunHandle.result` return
  (`OutputKind.ANSWER`) and every event of `agent.stream`, `agent.events` and `serve_chat`'s
  AG-UI stream (`OutputKind.EVENT`); what it returns is sent. It never touches memory, the
  journal, A2A, traces or what the model and tools see. A hook that raises is logged and the
  item is withheld (`WITHHELD`), never sent as it was; with no hook overriding it nothing is
  wrapped.
- Native slots backed by our services (`trellis.harness.bridges`), with no new settings and
  each framework's defaults kept without `MEMORY_URL`: the memory service as a LangGraph/Deep
  Agents `BaseStore` (only when the graph has none; its own is kept, said once), as an OpenAI
  Agents `Session` (only when the run has none), and as a Claude `UserPromptSubmit` context
  hook. Every turn is still recorded to memory by the harness. `without={"memory"}` turns them
  off.
- Durable runs: Claude's session kept in the run's journal as the SDK's `SessionStore`
  (progress saved before each step), so a resume on another worker continues it; the OpenAI
  `RunState` of a pause resumes on any worker.
- Native helpers as child runs (lineage, turns in memory, budget, governance): a Deep Agents
  `task`, an OpenAI `Agent.as_tool` call, a Claude `agents=` subagent.
- P4: LangGraph `context=` (a `context_schema`) and `durability` pass through
  `framework_options`. P7: Claude's usage and cost are read from its `ResultMessage`.

- Learned approval suggestions are accepted automatically when the tool catalog refreshes
  (the memory service's accept endpoint), except for a tool at the highest risk, which waits for
  a person; each acceptance is logged and `trellis doctor` lists the accepted ones.

- `python -m benchmark.thread`: who keeps a conversation's history across runs, the framework's
  own thread or the memory service's window, measured on recall and input tokens per turn.
  Measured on Granite through Bifrost with the memory service: recall 1.00 vs 0.92, 202 vs 214
  tokens a turn — the owners stay as they are (ADR 0003 §6).
- Without Bifrost, model names go to any OpenAI-compatible endpoint the OpenAI SDK's own
  `OPENAI_BASE_URL` / `OPENAI_API_KEY` name (LiteLLM's proxy, Portkey, vLLM, Ollama, OpenAI):
  `ReAct(model="name")` and `llm_judge(model="name")` work there, with the client's own retries.
  Exactly one gateway serves names — Bifrost, else that endpoint, else none (a name is then an
  error naming the three) — and each declares its capabilities (`mcp`, `code_mode`, `cost`,
  `fallbacks`, `prompts`, `skills`; `trellis.harness.gateways`): what the deployment's gateway
  cannot do is off, and `trellis doctor` lists it.
- Approval rules have one place, the tool catalog (`risk`, `approve_when`), documented as such
  (governance.md "One place for approval rules"): hooks are for what a rule cannot say (a
  refusal, a rewrite, outside data, who reviews and where), and the examples that asked by an
  amount in a hook now set the catalog's rule. A framework's own approval gate still works,
  asked once, and the warning at `h.wrap` says its rule belongs in the catalog.
- One `tools=[...]` for everything an agent calls. `mcp(...)` is the entry for every MCP source:
  `mcp("https://host/mcp")` (streamable HTTP, `headers=` for its auth), `mcp(stdio("npx",
  "@mcp/files"))` (a local server the harness starts), or `mcp("finance-tools")` (a Bifrost
  Virtual MCP). A server of the agent's own is reached with the official MCP SDK (the new `mcp`
  extra), one kept connection per server, and its tools get the same `<server>-<tool>` names,
  annotations-to-risk, governance, journal, retries, paging and records as the gateway's. With a
  gateway and no `mcp(...)` entry the agent still has every MCP tool its key allows; once it
  names any, it has exactly those. A server reached both directly and through the gateway is an
  error. A wrapped agent in `tools=[...]` is a sub-agent. The same holds in `h.tools(...)` for
  every framework.
- Every gateway call says whose run it is and joins its trace: Bifrost dimension headers
  (`x-bf-dim-tenant`, `-agent`, `-run`, and a hash of the user, never the id) and the W3C
  `traceparent`, on `ReAct`'s calls, the judge's (`x-bf-dim-purpose: judge`) and
  `h.model_headers()` (read per request). The OpenAI Agents SDK's own trace export is left as
  set, said once.

- A framework's own tools are governed: an OpenAI Agents agent's `FunctionTool`s by `h.wrap`,
  on a copy of the agent; a `create_agent` or Deep Agents graph's tools through
  `h.governance_middleware()` (`ReAct` has it) — decided by risk (the catalog's, else the
  tool's declared `side_effects` or annotations, else `write`), asked when governance asks,
  journaled, timed and traced. The graph's state tools are let through.

- One approval per call: a tool held by the framework's own approval gate
  (`HumanInTheLoopMiddleware`, Deep Agents' `interrupt_on`, an OpenAI Agents `needs_approval`
  tool) and by governance is asked once — governance counts the framework's approval, kept in
  the run's journal; a hook's `Deny` still wins. `h.wrap` logs each tool both gate.

- Budgets, per agent and opt-in (`h.wrap(budget=Budget(max_tokens=, max_cost=, max_tool_calls=))`;
  none given, no cap): counted on the run's journal — so a resume goes on from what was spent
  and a sub-agent's spending counts toward its parent's. At a limit no new tool call starts, a
  `ReAct` gives its best answer with what it has, and the run ends `PARTIAL`, its result's error
  `BUDGET_EXCEEDED`. Dollars are what the gateway says each call cost; a tenant's or a team's
  budget is the gateway's.

- `ReAct(output=)` takes a JSON schema as well as a pydantic model; `ReAct(effort=)` sends a fixed
  `reasoning_effort` with every call of a model name; `ReAct(settings=)` takes the gateway's
  address and key in code. A read tool's retry waits what an error's `Retry-After` says when
  there is time left, else gives up. Cached input tokens are on the `chat` span.

- `ReAct` plans and keeps scratch files on a long task — LangChain's `TodoListMiddleware` and
  Deep Agents' file tools — once the model has made three calls or the request asks for steps,
  on a known window of 32,000 tokens or more; a shorter task is sent what it was before.
  `without=` turns each off: `planning`, `files` ([react.md](docs/frameworks/react.md#the-middleware)).

- `make bench-cost` (`python -m benchmark.cost`): the cost and accuracy of a `ReAct` agent over
  tool catalogues of 10, 50, 100 and 500 tools, against whatever model is configured — input,
  output and cached tokens, model calls, wall time, `tool_coverage` and task success per run,
  dollars from a price table with sources (`benchmark/cost/prices.py`), means and 95%
  intervals per variant as JSON and markdown ([evaluation.md](docs/evaluation.md#cost-benchmark)).

### Fixed

- `handle.result()` waits out agent-runs' request budget (429, its `Retry-After`) and polls
  again, instead of failing the wait.
- Every piece of the harness's own client-side state is bounded, so a long-lived process
  serving many tenants, tools and threads does not grow: governance and toolboxes per tenant,
  the catalog rules kept fresh and the published-once set (4,096 each), prompts and skills
  kept, an in-memory checkpointer's threads outside a run (10,000), the `h.tools` builds
  awaiting a wrap, and the names a once-only warning remembers (256) — each the most recently
  used, the rest read, sent or said again. The write spool stops at 64 MB (a write given up
  past it is lost, said once) so a long outage cannot fill the disk.
- A long-lived process without `RUNS_URL` no longer grows with every run: `LocalRuns` kept
  every finished run forever (about 4 kB each; the 30-minute load check grew 130 MB over 38,758
  runs). It now keeps the last 1,000 finished runs for an hour each, with their artifacts
  (`LocalRuns(keep_finished=, keep_finished_seconds=)`); paused, queued and running runs are
  always kept. agent-runs (`RUNS_URL`) stays the durable store for production.
- A `ReAct` run's files — a large result saved by `FilesystemMiddleware`, a summarized history
  — were lost on a resume (Deep Agents keeps them in a `DeltaChannel`, which needs every
  earlier checkpoint, and the run keeps only the latest): they are now in a channel the
  journal keeps whole.

### Changed

- Deprecated, working for one release with a warning naming the replacement:
  `h.wrap(mcp=[...])` and `h.tools(mcp=[...])` (`mcp("name")` in `tools=[...]`; `mcp=[]` is
  `without={"mcp"}`) and `agent.as_tool()` (the agent itself in `tools=[...]`; a sub-agent's
  risk, when its tools do not say it, is set in the tool catalog).
- `make bench-load` measures the production path too (`--queued MINUTES`): runs queued in
  agent-runs, claimed by worker processes, with the memory service on or as the key registry
  only, each process's resident memory slope reported (the harness workers, the memory API
  and worker, agent-runs, its ticker).
- The deprecated `TRELLIS_GROUNDING_SAMPLE` and `TRELLIS_JUDGE_SAMPLE` (and the matching
  `Settings` fields) are read as `TRELLIS_EVAL_SAMPLE` taking the larger of the two, so setting
  one to 0 no longer turns the other off; turn one part off with `without={"grounding"}` or
  `without={"judges"}`.
- The cost benchmark records each model call's seconds (p50 and p95 per cell) and the CPU
  seconds per run of its own process and of each `--watch name=pid` one (the model server, the
  gateway), with their peak memory. `make bench-gate` checks a report against the stored
  baseline (non-inferiority: success within 0.15, input tokens within 10% on the runs both did), run by
  `.github/workflows/bench.yml` where a gateway is configured; `make bench-load` measures many
  runs at once on one and two worker processes and checks for a memory leak.
- The retry loops (read-only tool retries, background memory writes, A2A push
  notifications) run on `tenacity`, now a direct dependency; the attempts, waits and
  `Retry-After` handling are unchanged.
- The judge asks the gateway's judge alias `trellis-judge` (routed by the Bifrost admin) unless a
  judge names its model; it never falls back to the judged agent's model. An alias the gateway
  does not route turns the judges off, said once. Bifrost's semantic cache is not used for
  judges.

- `without=` has fewer names: `memory`, `tool_search` (the tool hints and memory's `tool_search`
  tool), `mcp`, `code_mode`, `skills`, `judges`, `grounding`, `planning`, `files`, and the
  umbrella `react_auto` (`planning` and `files`). `memory` now also turns the narrowing off.
  `memory_push`, `memory_pull`, `records` and `hints` still work for a release, with a warning.

- Configuration: each setting in one layer. The environment holds endpoints and keys
  (`TRELLIS_JUDGE_VIRTUAL_KEY` kept: evaluation's own budget), one `TRELLIS_EVAL_SAMPLE` for
  grounding and judges, `TRELLIS_SPOOL_DIR` (default: the XDG state folder, except in a
  container or serverless runtime, said once) and `SANDBOX`; the tools' own variables are read
  under their own names — the OpenTelemetry SDK's exporter reads `OTEL_EXPORTER_OTLP_*` itself
  (`..._TRACES_ENDPOINT` honoured), `service.name` is only a default under `OTEL_SERVICE_NAME`
  (fixed: it overrode it), the agents' version is `OTEL_RESOURCE_ATTRIBUTES`' `service.version`,
  Langfuse is `LANGFUSE_BASE_URL` and its keys (scores no longer read from OTLP headers), and the
  Docker daemon is found as docker-py finds it (`DOCKER_HOST`, the docker context, the socket).
  Deprecated, read for one release with a warning naming the replacement: `PROMPTS_DIR`,
  `SKILLS_DIR`, `TRELLIS_AGENT_VERSION`, `TRELLIS_WORKER_CONCURRENCY`, `SANDBOX_IMAGE`,
  `TRELLIS_JUDGE_MODEL`, `TRELLIS_GROUNDING_SAMPLE`, `TRELLIS_JUDGE_SAMPLE`, `LANGFUSE_HOST`.
  A startup log line names what the harness is connected to, and `trellis doctor` prints every
  setting with its source, checks each service and key, the spool and the Docker daemon, and
  suggests what to set. Each prompt and skill source in use is logged.

- One owner per concern (the architecture review, ADR 0003): model retries, fallbacks and prompt
  caching are the gateway's — `ReAct`'s client makes one attempt, where it made three (set the
  provider's `network_config.max_retries` in Bifrost); a model's window is `context_window=`, else
  its chat model's LangChain profile — when neither says, clearing old tool results is off (it
  assumed 128k before), said once; a run's dollars are the gateway's cost.

- A function tool's description is its docstring without the sections (`Args:`, `Returns:`,
  `Raises:`...), every other paragraph kept (was: the first paragraph only), and each parameter
  is described by the docstring's `Args:` or `:param x:` entry unless its annotation says.
- The Code Mode meta-tools and `read_skill_file` describe every parameter.

- The memory context is always asked for with the run's own tools, so an agent with any number
  of tools gets the skills it learned; the tool hints still come from five tools (now the
  memory service's threshold), and `without={"hints"}` keeps the learned skills while offering
  every tool.
- The framework extras pin the minor range they were tested with: `langgraph>=1.2,<1.3`,
  `langchain>=1.4,<1.5`, `langchain-core>=1.6,<1.7`, `langchain-openai>=1.6,<1.7`,
  `deepagents>=0.7.19,<0.8`, `openai-agents>=0.22.3,<0.23`, `claude-agent-sdk>=0.2.160,<0.3`,
  `a2a-sdk>=1.1,<1.2` ([ADR 0001](docs/adr/0001-version-policy.md)).
- `trellis-contracts>=0.6.1,<0.7` (schedules carry their run options from 0.6.1).
- The documentation: a "Start here" README, `docs/api.md`, `docs/architecture.md` (the five
  repositories, then the harness inside; was `ARCHITECTURE.md`), `docs/flows.md` (sequence
  diagrams), `docs/configuration.md` (every setting with its default and an example),
  `docs/troubleshooting.md`, `docs/versioning.md`, `docs/adr/`. `docs/blocks/contracts.md` is
  merged into `docs/blocks/mixing.md`.
- The examples are numbered, simple to complex (`examples/01_start` ... `06_scenarios`), every
  one runs offline on a scripted model, memory service and gateway, and `make examples` runs
  them in parallel. Run one with `python -m examples.<group>.<name>`.

### Added

- Tool choice. `ReAct(tool_guidance=True)` (`ToolGuidance`) adds how to choose among tools to
  every call's instructions — every part of a request addressed, the most specific tool over a
  general one, current figures from tools rather than memory, a change made by calling its
  tool and never claimed without it — naming the run's tools that change data;
  `ReAct(answer_check=True)` (`AnswerCheck`) checks the draft answer against the request once
  before it is final (one more model call; the draft is not streamed), so a skipped part or a
  change only claimed in text makes the model call the tools still needed, and a run narrowed
  by tool hints is offered every tool from the check on; when every tool result is empty or not
  found (or memory is `INSUFFICIENT`) the check asks for a plain "no record"; and the first
  change of a run is checked against the rules in the instructions and memory context before
  it runs or is sent for approval. `ReAct(capabilities={...})` tells the model what it can and
  cannot do beyond its tools, for a plain yes or no. All LangChain middleware, opt-in.
- `trellis.harness.tools.lint.lint(specs)`: what makes a tool set hard to choose among (missing
  or short descriptions, undescribed parameters, names the OpenAI API refuses, look-alike
  names and descriptions, 20+ or 128+ tools at once); the toolbox logs each finding as a
  warning when its tools change.
- `tool_coverage()`: an evaluator scoring each item by the share of its `needed_tools` (the
  item's metadata) the run called, naming the missing ones and any `avoid_tools` called; it also
  scores a run that paused for approval, the call it paused on counting as made.
- `examples/06_scenarios/tool_choice.py` and `tests/live/test_live_tool_choice.py`: a tool set
  reproducing the four typical tool-choice failures, measured with and without the switches.

- Langfuse is set up with its own three names alone: with `LANGFUSE_PUBLIC_KEY` and
  `LANGFUSE_SECRET_KEY` set (at `LANGFUSE_HOST`, else Langfuse Cloud) and
  `OTEL_EXPORTER_OTLP_ENDPOINT` unset, `Settings.from_env()` derives the OTLP export as
  Langfuse's SDK does — `<host>/api/public/otel`, `Authorization: Basic base64(pk:sk)`,
  `x-langfuse-ingestion-version: 4` — so traces, scores, datasets and prompts reach one project
  from one set of credentials. A set `OTEL_EXPORTER_OTLP_ENDPOINT` still wins (a collector keeps
  working), a header in `OTEL_EXPORTER_OTLP_HEADERS` wins over the derived one, and the explicit
  `OTEL_*` form for Langfuse works as before.
- `h.model_headers(prompt=)` is pinned per run, as `ReAct(prompt=)` is: every run of the
  harness pins each stored prompt handed out at its start (journaled, so a resume keeps it; a
  `prompt` event; `trellis.prompt.*` on the run's agent span), and the headers — a mapping read
  at each request — select the version the run executing pinned (outside a run, the one
  resolved when they were made). An OpenAI client (`AsyncOpenAI(default_headers=...)`, the
  OpenAI Agents SDK) reads them per request; a LangChain chat model, which copies its headers,
  selects the run's version through `ModelHooks()`; the Claude Code CLI's
  `ANTHROPIC_CUSTOM_HEADERS` get it as the CLI starts. A prompt a run cannot pin is a
  `prompt_unavailable` warning. With `prompt=` it returns that `Mapping[str, str]`, not a `dict`
  ([gateway.md](docs/gateway.md#prompts)).
- `serve_chat`: `POST {path}/runs/{run_id}/cancel` stops a chat run (the run's own user only),
  as A2A's `tasks/cancel` and `agent.cancel` do.
- From the memory service, with no harness code: `memory_search` with `kinds: ["message"]`
  finds what was said in this conversation and in the same user's earlier ones
  ([memory.md](docs/memory.md#pull)), and every run is offered the skills its agent learned
  from its successful runs, across all of the agent's users, in its memory context
  ([skills.md](docs/skills.md#learned-skills)). The feature matrix's memory-pull cells send
  message searches through every adapter and way; live tests cover both end to end against the
  running service.

- A warning, once per framework, when the installed version is outside the tested range
  (`trellis.harness.compat`).
- `LocalRuns.schedules.fire(schedule_id, at=None)`: fire a schedule now, as agent-runs'
  `schedules.fire` does.
- `make docs-check` (links, anchors, snippets against the real API) and `make examples-live`.
- A weekly canary workflow: the latest framework releases, unpinned, through `make test` and
  `make matrix`; it never blocks a pull request.
- Large results on OpenAI Agents and Claude, automatically, as `ReAct` and Deep Agents already
  had them: a harness tool's result over 80,000 characters is kept in the run's journal (across
  a pause, on any worker), the model reads Deep Agents' head-and-tail preview naming
  `/large_tool_results/<id>` and pages the rest with `read_file` — offered once there is
  something to read on OpenAI Agents, listed on the `trellis` server from the start on Claude
  ([tools.md](docs/tools.md#large-results)). Deep Agents is not needed. Closes matrix gap G8
  (F26); Way 2 is n.a. by design (your code gets the whole result).
- Tool hints narrow a `create_agent` or Deep Agents graph's model calls, automatically: its
  tools are bound when it is built, so the harness runs a copy of it whose model calls go
  through one more `awrap_model_call` handler, offering only the tools the run offers — the
  hinted ones, the memory tools, those already used, what a `tool_search` found — and leaving
  out a part turned off after the graph was built (`without=`), as `ModelHooks` does. Your
  graph object is unchanged; its own tools (Deep Agents' `ls`, `task`, ...) are always offered.
  A hand-written `StateGraph` binds its model's tools in its own code and is not narrowed
  ([tools.md](docs/tools.md#tool-hints-what-the-model-is-offered)). Closes matrix gap G12
  (F28).

## 0.4.0 — 2026-09-30 and since

One distribution with extras (`langgraph`, `deepagents`, `react`, `openai-agents`,
`claude-agent-sdk`, `agui`, `a2a`, `otel`); the earlier harness, its integrations and Temporal
are gone. Since the 0.4.0 version was set:

### Added

- `ReAct(...)` is LangChain's `create_agent` with Deep Agents' context middleware and the
  harness's (`trellis.harness.middleware`: `HarnessTools`, `ModelHooks`, `StepLimit`,
  `StallGuard`, `ReadTools`, `read_result`, `RunCheckpointer`), usable in any `create_agent` or
  Deep Agents graph.
- `framework_options=`: the framework's own run options, on `h.wrap`, `run`, `stream`, `start`
  and `schedule`; schedules take every per-run option `start` takes.
- Trajectory evaluators: `called(...)`, `tool_sequence(...)`, `EvalCase.trajectory`.
- Prompt and skill sources: code, `PROMPTS_DIR` / `SKILLS_DIR`, Langfuse and the gateway, one
  name, pinned per run.
- People in the loop: labelled options with several picks, forms (`form=`, `ui_schema=`), your
  own screens (`component=`, `props=`), comments, `remember="run"`, a graph's `interrupt()`
  with fields; `trellis.testing.Reviewer`.
- Run events in agent-runs' event log (any replica streams any run), queue order (`priority`,
  `concurrency_key`), admission (`429`), JSON logs and metrics.
- Sub-agents (`agent.as_tool()`), sandboxes (`sandbox()`), hooks (`Hooks`, `Deny`, `Ask`,
  `Rewrite`), the run time limit and deadline, cancel, the agent's version.

### Removed

- `tool(approval=fn)`: an approval rule in code is a `before_tool` hook.
- `tool(external=True)` and `resume(result=)`: a result from outside is an `ask` in the tool.
- Notifiers (Slack, SMTP): agent-runs' `run.paused` webhook tells people.
- `h.serve_inbox` and its page: an inbox is `h.inbox` plus `agent.resume`.
- The harness's own ReAct loop: `ReAct` is a `create_agent` factory.

### Fixed

- The bugs the feature matrix found (BUG-2 to BUG-10): cut-short tool calls end on the event
  stream, A2A `tasks/cancel` stops the run, JSON text is redacted as what it holds,
  `without={"mcp"}` does not ask the gateway, the LangChain middleware offers only the run's
  tools, a worker's stop out of working time is told in time, and others.
- Tool calls whose arguments the model could not produce as JSON are an error the model reads
  (OpenAI Agents, LangChain).
- Claude Agent SDK: a session resumed after a person answered about a tool call is told which
  call (`mcp__trellis__<tool>`, or the built-in's name) to make again. It was told to repeat
  "your last tool call" if it had "no result yet", but the session holds that call's result as
  "Waiting for a person's approval.": the live model took it for a failure and called other
  tools until the CLI's turn limit. A pause that names no call (an `ask`) keeps the old wording;
  after a deny the session is told the call will not run.
- Grounding (`grounding()`, the sampled check on a run) is no verdict and no score against a
  context that held no evidence, as the memory service records none: it was 0.0 on the trace,
  every claim "unsupported" against nothing, one the run's own tools returned too.

## 0.3.0 — 2026-09-28

The harness core: run events, one interrupt mechanism, MCP and memory tools, AG-UI.

## 0.2.0 — 2026-09-28

Renamed to `trellis-harness`: the package is `trellis.harness`.

## 0.1.0 — 2026-09-16

The first harness: memory, tools and approvals around an agent you built.
