# Skills: from your stores, given where each framework takes them; and what the agent learned

Two kinds of skill reach an agent. The ones you write — Agent Skills (`SKILL.md` and its files)
kept in a folder, the gateway's repository, Langfuse or a store of your own, edited at any
time, per tenant, workspace, user and agent — come from **skill sources** (`trellis.skills`),
given to each agent where its framework takes them. The ones the agent learns on its own come
with its memory context, with nothing to configure.

## Give them to the agent

```python
from trellis import ReAct, skills

src = skills.combine(skills.directory("skills"), skills.bifrost(), my_store)
reviewer = h.wrap(ReAct("You review SQL.", model, skills=src), id="reviewer")
```

Each framework takes them in its own setup; the harness finds them there when it wraps the
agent:

| Framework | Where the skills go |
|---|---|
| `ReAct` | `ReAct(..., skills=src)` |
| `create_agent` with the harness's middleware | `create_agent(model, tools, middleware=middleware(skills=src))` |
| Deep Agents | `create_deep_agent(model, **deep_agent(backend, skills=src))` |
| a graph that binds its tools (built by hand; `create_agent` or `create_deep_agent` without the harness's middleware) | `tools=[*yours, *await h.harness_tools(), *skills.tools(src)]` |
| OpenAI Agents SDK, `Agent` | `Agent(..., tools=[*yours, *skills.function_tools(src)])` |
| OpenAI Agents SDK, `SandboxAgent` | `SandboxAgent(..., capabilities=[*Capabilities.default(), skills.openai(src)])` |
| Claude Agent SDK | `ClaudeAgentOptions(..., plugins=[skills.claude(src)])` |
| Kimi Code | `kimi(..., skills=src)` (an `ACPAgent(..., skills=src)` too) |
| a function | `@skills.given(src)` on `async def work(input, agent)` |

An agent takes one set: build the source once (`skills.combine(...)` makes one of several) and
give that object; two different sets on one agent are refused at `h.wrap`. An agent given none
is told none, whatever another agent of the harness carries — nor, in an OpenAI team, what an
agent it hands off to or runs as a tool carries: each agent of the team that carries skills is
offered the skill tools, told the listing and loads from its own set, and each may carry a
different one. Two different sources of one label in a team are refused at `h.wrap` (a resumed
run finds its skills by the label), and a command is refused where two agents' skills of one
name would share a folder in the sandbox. Each run is told the skills of its
scope, loads the one a task needs and reads its body and files. `Harness(skills=)` and
`h.wrap(skills=)` are removed: either raises a `TypeError` naming the place for each framework.

## Sources

| Source | What it is |
|---|---|
| `skills.directory(path, *, level="platform")` | `<name>/SKILL.md` folders on this machine (front matter `name`, `description`; optionally `version`, else the folder's content digest; an allow-list `tenants:` / `users:`), read at each run |
| `skills.bifrost(admin=None)` | the gateway's skills repository (`bifrost_sdk.admin.skills`): platform-wide; any published version loads, its files only of the served one (the gateway serves no other); the allow-list in a skill's extra front matter |
| `skills.langfuse(client=None, *, tag="skill", label="production")` | Langfuse prompts tagged `tag`, the version labelled `label` (checked again every 5 minutes, the last read standing while Langfuse is down): the text the body, `config.description` (else its first line) the description; no files |
| your store | the `SkillSource` protocol: `label`, `async list(scope) -> [SkillInfo]`, `async load(name, version, scope) -> SkillDoc`, `async read_file(name, version, path, scope) -> str`, and optionally `async changed_since(scope, cursor) -> bool` (a cheap check that spares a listing) |
| `skills.combine(*sources)` | several as one |

`SkillInfo(name, description, version, updated_at=None, level="platform", enabled=True)` is one
skill of a scope: `level` is where it is kept (`platform`, `tenant`, `workspace`, `user`,
`agent`), and a `version` names one text the store can serve again (`load` and `read_file`
raise a `LookupError` for a version, or a file, it no longer has). `Scope(tenant, workspace,
user, agent)` is whose. `SkillDoc(body, files)` is one version: its body (no front matter) and
its files' relative paths.

## Many skills

A run is told its skills by name, a line each with what the skill is for, up to 100,000
characters (`skills.LISTING_CHARS`: what Claude Code's listing is raised to where the harness
gives it skills; Deep Agents and Kimi Code list every one). Past that (thousands, across
levels), the last line names every other one, by name only, as Claude Code keeps every skill's
name. The listing never follows the words of the run's request: a request in another language,
or put in other words, shares none with the skill it needs, so the model reads the listing and
picks for itself, and finds the rest with `list_skills(query)` in its own words, with no other
model choosing for it. It is the same listing call after call, so a prompt cache keeps it.
`list_skills` takes `query` (the ones it is about first, with what each is for), `pattern` (a
regular expression, Python's syntax in any case, searched in each skill's name and what it is
for, as Claude's tool search has a regex variant beside its BM25 one: `^supplier-`,
`refund|return`; at most 200 characters, stopped past half a second) and `page`;
`load_skill` reads any of the run's skills. The names add to each request, about 16
characters a skill: some 4,000 characters for 300 skills, 16,000 for 1,000, 90,000 for 5,000.

Claude Code and Kimi Code list every skill their own way, however many: the harness writes
each one into Claude's plugin or Kimi's skills folder and adds nothing beside them (no cut, no
ranking, no `list_skills` or `load_skill`), so a run is what the CLI alone does with that many.
Claude Code (2.1.325) keeps its listing within a budget: `SLASH_COMMAND_TOOL_CHAR_BUDGET`
characters, else its `skillListingBudgetFraction` setting of the model's context window,
counted in characters (1% by default: 30,000 for Haiku 5.5, measured: a budget of 30,000 gives
the very same listing). Past it, it lists the last skills of its alphabetical order by name
only; claude.ai raises the budget with a flag of its own, up to 100,000 characters. At the
default, at 300 skills on Haiku, 96 of 310 lost their descriptions
(63 with the same skills in Claude Code's own skills folder, no harness: the plugin's
`trellis:` prefix takes part of the budget), and a run read the skill a question needed far
less often: 48 of 73 cases passed, against 70 with the harness's ranked part and `load_skill`
(one round each). So for an agent the harness gives skills, the harness sets the variable to
claude.ai's 100,000: with the 340 skills of a skills case at 300 others, every one keeps its
description (a listing of some 44,000 characters, against 35,000 with 133 names only at the
default). It is a ceiling, so a short listing sends no
more. A team's own budget stays: the variable in the options' `env` or the process's
environment, or `skillListingBudgetFraction` in the options' `settings`. A fraction in a
settings file Claude Code reads itself (the project's, the user's) does not, as the variable
outranks it; give it in the options' `settings` instead. Kimi Code lists every
one with what it is for (at most 250 characters of a description, and a skill's `when_to_use`
whole: the harness writes the rest of a longer description there, so Kimi's model reads all of
it, as Claude Code's and Deep Agents' read a description of up to 1,024 characters), some 211,000 characters at 2,000 and 428,000 (about 110,000 tokens)
at 5,000, and scored as with the harness's split at 300 (52 and 54 of 57 cases). Either loads
any of them with its `Skill` tool, the last one too. A Deep Agent built with `deep_agent(skills=src)`
lists every one too: its route serves each skill, Deep Agents' skills middleware lists each
with what it is for (no cut, no ranking), and it reads one at `/skills/<name>/SKILL.md` with
its own `read_file`, given no skill tool of the harness's. At 300 skills on Haiku (50 cases,
two rounds) it passed 42 and 45, against 46 and 46 with the harness's ranked listing in front
of it (a reworded question's skill was never opened with every skill listed, and was in all
four ranked runs): that is Deep Agents' own result, and the ranking stays `ReAct`'s. An OpenAI
`SandboxAgent`'s `Skills` list the listing's subset, and its run is told the others' names
and gets the two tools for them.

With 5,000 skills in one source a run's listing, ranked, takes about 40 ms (an in-process
store); a source with `changed_since` is listed again only when something changed, and
`skills.directory` answers it from its files' times (a folder of 5,000 read once, then about
0.1 s a run to look at their times).

## What each framework does with them

Information, not setup: the harness does this with the source the agent carries.

| Framework | How a run gets its skills |
|---|---|
| Claude Agent SDK | a local plugin (`trellis:<name>`) the harness writes with the run's skills before each query; Claude Code lists them and loads one with its `Skill` tool, every skill however many (options that name the skills Claude may use name the run's too; options without `Skill` that carry `skills.claude(src)` are refused at `h.wrap`: [claude-agent-sdk.md](frameworks/claude-agent-sdk.md)). A turn of a conversation gets it in a folder named by its skills, kept while the conversation's process started with it lives (a turn with the same skills is served by that process, and its background work outlives the turn; edited skills start a new process); a run with no `thread` in a folder of the run's own (the same path for each query of a run), removed after it |
| Kimi Code | Kimi's own skills folder (`$KIMI_CODE_HOME/skills`), written before each attempt beside Kimi's own skills, in a home of the skills a conversation's turn pinned (kept while the conversation's process that reads it lives) or, for a run with no `thread`, of the run's own; Kimi lists them, every one however many, and loads one with its `Skill` tool |
| OpenAI Agents SDK, `SandboxAgent` | the SDK's `Skills` capability (`skills.openai(src)`), kept where it is among the agent's: listed in its instructions, a skill copied into the sandbox by its `load_skill`, each run reading its pinned skills (a `SandboxAgent` with a `Skills` capability of its own keeps it as it is) |
| Deep Agents built with `deep_agent(skills=src)` | Deep Agents' own skills middleware: `create_deep_agent(model, **deep_agent(skills=src))` (or `deep_agent(sandbox(), skills=src)`) gives the graph a `/skills/` route that serves the calling run's skills, listed in its system prompt, each `SKILL.md` read with `read_file`, its general-purpose `task` helper given them as Deep Agents gives them; `deep_agent()` with no skills gives an empty route, which Deep Agents' own prompt says has no skills yet. A Deep Agent whose skills middleware reads only skills of its own (Deep Agents' `skills=[...]` without `deep_agent()`) and is bound `skills.tools(src)` is refused at `h.wrap`, the error saying how to have both: `given = deep_agent(your_backend, skills=src)`, then `create_deep_agent(model, backend=given["backend"], skills=[*given["skills"], "/your/skills/"])` |
| `ReAct(skills=)`, `create_agent` with `middleware(skills=)`, a plain OpenAI `Agent` with `skills.function_tools(src)` | `list_skills` and `load_skill(name, path=None)`, harness tools (governed, journaled, recorded), and the listing after the agent's instructions, before the day, on every model call — where Deep Agents, Claude Code and the OpenAI SDK's `Skills` capability put theirs (the same call after call, whatever the question: every skill by name up to 100,000 characters, the rest by name only). Never with the question: the rest of the run's context (memory's, where the turn stands in the conversation) goes in the user's message, marked off before it, and the listing is not part of it; `ReAct`'s helpers have the two tools too |
| a function (`@skills.given(src)`) | the two tools, and the listing at the end of the run's context (`agent.context`): your code places it |
| a graph that binds its tools as it is built (a hand-built graph; `create_agent` or `create_deep_agent` without the harness's middleware) | the two tools where it binds them (`skills.tools(src)`), reading the calling run's, each offered once. A hand-built graph, whose tools are fixed when it is built, that carries skills some other way (a `deep_agent(skills=)` route among its file tools) but binds neither tool is refused at `h.wrap` (its model would be told to call a tool it does not have) |

The listing reads:

```text
## Skills
Each skill below is this team's written procedure for one kind of task. Its steps and output rules differ from what you would do without it, even for a quick question. When the user's request is about a listed skill's subject, in any words, call load_skill(name) before your other tools and follow it.
- sql-review: Reviews SQL.
- tone: How we write.
```

**A `load_skill` of your own around the harness's.** An application that wraps `load_skill`
in a tool of its own keeps the listing: the harness finds its skills behind either tool,
through a decorator's `__wrapped__`, a `partial`, or what the wrapper's closure holds. A
`load_skill` with nothing of the harness's behind it is not the harness's to list (the
`trellis.skills` log says `skills.not_told`).

**Never lost unsaid.** Where the skills reach the model through the two tools (the last three
rows above), a run that would start with neither — the agent's `sources` replaced after
`h.wrap` — fails with `ConfigurationError`, naming the agent and the cause, before the model is
asked. Tools added with `agent.tools.use(...)` go beside them. A framework with a skills slot of
its own does not depend on them.

A framework's own native skills that you set up in the library yourself (`create_deep_agent(
skills=[...])` on your own backend, `ClaudeAgentOptions(skills=[...])` over the CLI's folders,
a `SandboxAgent`'s `Skills(from_=LocalDir(...))`) are the framework's; the harness does not
read or change them.

## Per run

* **Scope.** A run's scope is its own — `tenant`, the workspace, `user`, the agent's id — passed
  to every source.
* **Which one a name means.** The most specific level wins — agent over user over workspace
  over tenant over the platform-wide sources — then the source given first; a winner that is
  disabled hides the name.
* **Pinned.** At the run's first use the versions are pinned and kept in its journal (the
  stored prompts' pin, `repository.journaled`): a resumed run — after a pause, a crash, on
  another worker — uses the versions it saw; an edit applies from the next run, never mid-run.
  A run says them: a `skills` event with the versions, the `trellis.skills` span attribute.
* **Fails soft.** A skill deleted (or a version its store no longer serves) is an error the
  model reads, said as a `skills_unavailable` warning; the run goes on. A source that is down
  stands at its last listing of the scope (said once, the same warning); one never read lists
  nothing.
* **Text is data.** A description is one line of at most 1,024 characters, a body at most
  32,000, a file at most 256 KiB (cut, saying so); a name is the Agent Skills spec's (lowercase
  letters, digits, single hyphens, at most 64) — any other is skipped; a file path that climbs
  out of its skill is never listed. Scripts run only where the engine runs commands (its
  sandbox).
* **Scripts and references run where its commands do.** A skill's `scripts/`, `references/` and
  data files are its files: `load_skill(name, path)` reads one, and a script runs in the shell
  the run's commands run in, reading the files beside it:
  - the harness's sandbox (`ReAct`'s shell, `ReAct(backend=sandbox())`, a Deep Agent built with
    `deep_agent(skills=src)` or `deep_agent(sandbox(), skills=src)`, `sandbox_exec` of a graph or a plain OpenAI
    `Agent`): each skill the model read (`load_skill`, Deep Agents' `read_file` of one of its
    files), or a command names by its folder, is written there at `/skills/<name>/`, each file
    whole (a model reads at most 256 KiB of one; a script reads all of it), once per attempt,
    before the command runs. That is the path Deep Agents' listing names, and `load_skill` adds
    `For a command, these files are in /skills/<name>/.` where the run's commands run there. A
    Deep Agent's `execute` says `For a command, a skill's files are in /skills/<name>/: run its
    scripts by that path.`, and Deep Agents' list of the paths its shell cannot reach is sent
    without `/skills/` (the graph's state, `/`, stays listed: it is out of reach). On a
    folder of this machine with no isolation (`sandbox.local`) the path is the run's hidden
    `.skills/`, read in the command's text as `/outputs` is ([sandbox.md](sandbox.md)); the
    isolation layer binds it, Docker writes it at that path;
  - Claude Code and Kimi Code: their own skills folder on this machine, the path their `Skill`
    tool gives, each file whole there too. A sandboxed Kimi (`kimi(sandbox=sandbox())`) runs its commands in the run's
    sandbox: a skill a command names by that path is written there first, at that path, where
    the sandbox does not see this machine's folder (a container);
  - the OpenAI SDK's `SandboxAgent`: the SDK's own `load_skill` copies the skill into its
    sandbox (`.agents/<name>` in its workspace) and answers that path, saying that the skill's
    `/skills/<name>/` paths are there; where the run's commands run in the harness's sandbox
    instead (`sandbox_exec`: a `sandbox()` among its tools), it answers `/skills/<name>`, where
    that sandbox holds it.

  Each file is written as its bytes: a binary file (an image, a font, a spreadsheet template a
  script reads) arrives as it is in the skill's folder, line ends too. A source that holds such
  files serves them with `read_bytes(name, version, path, scope)` (the folder source and the
  gateway's do); one without it gives its `read_file` text. A file that starts with a `#!` line
  is made runnable where it is written, so `scripts/run.sh` runs by its path as in the skill's
  own folder (a source keeps no file modes). What a model reads of a file (`load_skill(name,
  path)`) stays its text.

**Example.** [`examples/05_features/skill_sources.py`](../examples/05_features/skill_sources.py): a
folder and a store of the team's own, combined, given to `ReAct` (`ReAct(skills=)`) and to a
function (`@skills.given`), read by both. Tests: `tests/unit/test_skills.py`, `tests/integration/test_skills.py`,
`tests/integration/test_skills_given_once.py` and, for scripts and references in each
framework's shell, `tests/integration/test_skill_files_in_sandbox.py` (in Docker:
`tests/live/test_live_skill_files.py`). Skills laid out as Claude's are (references in folders
of their own, examples, templates, a helper package, a shell entry point, a binary asset) whose
scripts fit a regression and k-means clusters (scikit-learn), draw charts (matplotlib) and count
keywords (nltk), run by every framework on the shell, the isolation layer and Docker, their
charts fetched over AG-UI: `tests/live/test_live_skill_usecases.py`.

## Learned skills

An agent also learns skills of its own, with nothing to configure: the memory service mines
the tool calls of its successful runs, across all of its users, and every later run of that
agent finds what it learned in its memory context, in full and matched to the task:

```text
## Learned skills for this task
- refund-an-order: find_order -> refund (worked 95% of 40 runs)
  - if refund on AlreadyRefunded: stop and tell the user
- adds to your skill refund-policy: find_order -> refund (worked 100% of 12 runs)
```

Nothing is published or loaded: the harness pushes the context before every run (any
adapter, Way 1 or ReAct; Way 2 and no-harness code get it from the same `context()` call). A
learned skill never replaces one of yours: when its runs opened your skill (`load_skill`, which
the harness records like any call), it is shown as what they added to it, and your `SKILL.md` is
never edited. Another user of the agent is offered a learned skill once two users produced it,
another agent never. An administrator sees and dismisses them with the memory service's
`GET /v1/skills` and `POST /v1/skills/{id}/dismiss`
([learned skills](https://github.com/amitmohapatra/agent-memory-service/blob/main/docs/api/skills.md)).
