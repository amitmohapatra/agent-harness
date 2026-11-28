# Skills: from your stores, in each framework's own slot; and what the agent learned

Two kinds of skill reach an agent. The ones you write — Agent Skills (`SKILL.md` and its files)
kept in a folder, the gateway's repository, Langfuse or a store of your own, edited at any
time, per tenant, workspace, user and agent — come from **skill sources** (`trellis.skills`),
which feed each framework's *own* skills mechanism. The ones the agent learns on its own come
with its memory context, with nothing to configure.

## Skill sources

```python
from trellis import Harness, ReAct, skills

src = skills.combine(skills.directory("skills"), skills.bifrost(), my_store)
h = Harness()
agent = h.wrap(ReAct("You review SQL.", model, skills=src), id="reviewer")
```

| Source | What it is |
|---|---|
| `skills.directory(path, *, level="platform")` | `<name>/SKILL.md` folders on this machine (front matter `name`, `description`; optionally `version`, else the folder's content digest; an allow-list `tenants:` / `users:`), read at each run |
| `skills.bifrost(admin=None)` | the gateway's skills repository (`bifrost_sdk.admin.skills`): platform-wide; any published version loads, its files only of the served one (the gateway serves no other); the allow-list in a skill's extra front matter |
| `skills.langfuse(client=None, *, tag="skill", label="production")` | Langfuse prompts tagged `tag`, the version labelled `label` (checked again every 5 minutes, the last read standing while Langfuse is down): the text the body, `config.description` (else its first line) the description; no files |
| your store | the `SkillSource` protocol: `label`, `async list(scope) -> [SkillInfo]`, `async load(name, version, scope) -> SkillDoc`, `async read_file(name, version, path, scope) -> str`, and optionally `async changed_since(scope, cursor) -> bool` (a cheap check that spares a listing) |
| `skills.combine(*sources)` | several as one |

### Give the source once

```python
h = Harness(skills=src)                       # every agent it wraps, unless it names its own
agent = h.wrap(target, id="reviewer", skills=src)   # this agent, whatever the framework
```

With the source given on `h.wrap` (or on the `Harness`), every adapter is told the skills of
the run's scope, loads the one a task needs and reads its body and files, with nothing set up
in the framework: the harness puts the skills in the framework's own slot where it can fill
one at run time — Claude's plugin, Kimi's skills folder, an OpenAI `SandboxAgent`'s `Skills`
(`Adapter.give_skills`) — and everywhere else (`ReAct`, `create_agent` with or without
`middleware()`, a Deep Agent, a plain OpenAI `Agent`, a function) gives the run `list_skills`
and `load_skill` and the listing with its context (below). A graph whose tools are fixed when
it is built binds them from `h.harness_tools()`, which has them when the `Harness` was given a
source and reads the calling run's skills. A graph with fixed tools that binds neither skill
tool is refused at `h.wrap(..., skills=)` (`ConfigurationError`: its model would be told to
call `load_skill` without having it — give the skills on the `Harness` and bind
`h.harness_tools()`, or bind `src.tools()`); given the harness's source, it is given no skills,
and the log says why. A slot you fill yourself (`ReAct(skills=)`,
`src.claude()`, ...) stays as it is: give the source in one place, not both.

### Many skills

The listing a run is told is at most 8,000 characters of lines. When every skill fits it is
by name; when they do not (hundreds, across levels), the ones the run's request is about come
first — ranked by BM25 over each skill's name and description, in-word character trigrams so
another form of a word still matches, with no word lists or language rules — and the last line
says how many more `list_skills(query)` finds. `list_skills` takes `query` (the ones it is
about first) and `page`. A framework's slot holding the skills given once lists the same
subset, and its run gets `list_skills` and `load_skill` for the rest, told how many more there
are. Of 301 skills, the one a question was about used to be left out whenever its name sorted
late (114 shown, by name); it is now the first line.

`SkillInfo(name, description, version, updated_at=None, level="platform", enabled=True)` is one
skill of a scope: `level` is where it is kept (`platform`, `tenant`, `workspace`, `user`,
`agent`), and a `version` names one text the store can serve again (`load` and `read_file`
raise a `LookupError` for a version, or a file, it no longer has). `Scope(tenant, workspace,
user, agent)` is whose. `SkillDoc(body, files)` is one version: its body (no front matter) and
its files' relative paths.

## Where it goes, per engine

Each framework reads the skills through its own skills slot; only an engine with none gets
the harness's two tools.

| Engine | Where | Its own mechanism (in the tested versions) |
|---|---|---|
| `ReAct` | `ReAct(skills=src)` | Deep Agents' `SkillsMiddleware`: the skills a `/skills/` route of the graph's backend (`CompositeBackend`), listed in the system prompt, each `SKILL.md` read with `read_file` (a call of the run: recorded, a read, never asked); its general-purpose helper (`task`) has them too, as Deep Agents gives its own |
| Deep Agents (your graph) | `create_deep_agent(model, **src.deep_agent())`; with a sandbox, `**deep_agent(sandbox(), src)` | the same, in its one `backend=`: the sandbox the composite's default, the skills its `/skills/` route |
| Claude Agent SDK | `ClaudeAgentOptions(**src.claude())` | a local plugin (`plugins=`, `skills="all"`): the harness writes the run's skills into a folder of the run's own before each query and removes it after (the same path for each query of a run: a session resumed after a pause finds a skill's files where it was shown them); the CLI finds them as `trellis:<name>` |
| Kimi Code | `kimi(**src.kimi())` | Kimi's own skills folder (`$KIMI_CODE_HOME/skills`): the harness writes the run's skills there, in a home of the run's own, before each attempt; Kimi lists them and loads one with its `Skill` tool ([frameworks/kimi.md](frameworks/kimi.md#native-or-ours-sandbox-skills-hooks)) |
| OpenAI Agents SDK, `SandboxAgent` | `capabilities=[Shell(), src.openai()]` ([below](#the-openai-agents-sdks-sandboxagent)) | the SDK's `Skills` capability, lazily loaded: listed in its instructions, copied into the sandbox by its `load_skill` |
| OpenAI `Agent`, LangGraph, a function | `src.tools()` (`agent.tools.use(...)`) | none: `list_skills` and `load_skill(name, path=None)`, harness tools (governed, journaled, recorded); a run that starts with them is told its skills with its context (below) |

The Claude Agent SDK's `skills=` only filters what its CLI found on disk: the plugin is how
skills reach it.

**Where there is no slot, the run is told its skills.** A framework's own slot puts each
skill's name and description in the model's instructions, so a task a skill covers finds it.
The two tools alone do not: a model has to think of calling `list_skills` first (measured on
`benchmark.cost.skills`, Haiku: 13 of 30 chats on a `create_agent` graph, against 30 of 30 on
`ReAct`). So a run whose tools include the harness's `load_skill` gets the same listing with
its context, after its memory context:

```text
## Skills
Instructions kept for kinds of task, by name. Before you work on a task one of them covers, read it with load_skill(name) and follow it.
- sql-review: Reviews SQL.
- tone: How we write.
```

The skills are the run's own (its scope, pinned), a line each, at most 8,000 characters of
them (then `- and N more: list_skills(query) finds them`, [many skills](#many-skills)); both tools stay offered where the
run's tools are narrowed. A function that adds the tools in its own code
(`agent.tools.use(src.tools())`) reads the listing with `list_skills`, as before.

**A `load_skill` of your own around the harness's.** An application that wraps `load_skill`
in a tool of its own (to log the load, to add a line of its own) keeps the listing: the
harness finds its skills behind either tool, through a decorator's `__wrapped__`, a
`partial`, or what the wrapper's closure holds. The listing used to go missing without a word
for such a run, which leaves the model to think of `list_skills` by itself (the 13 of 30
above). A `load_skill` with nothing of the harness's behind it is not the harness's to list:
the run is told nothing, and the `trellis.skills` log says so (`skills.not_told`).

**The tools a skill names.** Where a run's tools are narrowed for the request (the tool
hints, a memory context), the narrowing was chosen before any skill was read: a skill whose
steps say "call `fetch_consent_message`, then `create_allocation`" told the model to call
tools it was not offered. Loading a skill with the harness's `load_skill` now offers the
run's tools its text names, from the next model call. Nothing is added where the tools are
not narrowed, and a name the run does not have is never offered.

### The OpenAI Agents SDK's `SandboxAgent`

The OpenAI Agents SDK has a skills slot only on a `SandboxAgent`; a plain `Agent` has none.
The SDK runs a `SandboxAgent` only with a sandbox in its `RunConfig`, given to `h.wrap` as
`framework_options`:

```python
from agents import RunConfig
from agents.sandbox import SandboxAgent, SandboxRunConfig
from agents.sandbox.capabilities import Shell
from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

box = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
agent = h.wrap(
    SandboxAgent(
        name="reviewer",
        instructions="You review SQL.",
        model=model,
        capabilities=[Shell(), src.openai()],
    ),
    id="reviewer",
    framework_options={"run_config": box},
)
```

`Shell()` runs the commands that read a loaded skill's files. `load_skill` and the shell's
tools are governed like your own function tools: say their risk in the catalog. The SDK's
default capabilities (`Capabilities.default()`: `Filesystem`, `Shell`, `Compaction`) work only
on OpenAI's Responses API: `Filesystem`'s `apply_patch` is a hosted tool and `Compaction` a
Responses parameter. A model name the harness routes through Bifrost keeps them where the
gateway serves the Responses API for it; a model it serves on chat completions only is refused
them before the run's first model call
([openai-agents.md](frameworks/openai-agents.md)), and an `OpenAIChatCompletionsModel` of your
own refuses them itself (`UserError: Hosted tools are not supported with the ChatCompletions
API`).

## Per run

* **Scope.** A run's scope is its own — `tenant`, the workspace, `user`, the agent's id — passed
  to every source. Code that is not wrapped gives one (`src.deep_agent(scope=)`,
  `src.tools(scope=)`, `src.openai(scope=)`, `await src.claude_dir(path, scope=)` for a Claude
  SDK you run yourself), else the default tenant's.
* **Which one a name means.** The most specific level wins — agent over user over workspace
  over tenant over the platform-wide sources — then the source given first; a winner that is
  disabled hides the name. The listing is sorted by name (a cache-stable prompt).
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

## Native or ours

A framework's own skills configuration stays as it is — `create_deep_agent(skills=["/skills/"])`
on your own backend, `ClaudeAgentOptions(skills=[...])` over the CLI's folders, a
`SandboxAgent`'s `Skills(from_=LocalDir(...))`. `ReAct(skills=)` takes Deep Agents' own source
paths too. A skill source is for skills kept in a store, edited while agents run, and different
per tenant and user. Every call a skill leads to is a call of the run — governed, journaled,
recorded — whichever framework made it.

**Example.** [`examples/05_features/skill_sources.py`](../examples/05_features/skill_sources.py): a
folder and a store of the team's own, combined, read by `ReAct` and by a function. Tests:
`tests/unit/test_skills.py` (the sources, merging, caps, a source down, many skills) and
`tests/integration/test_skills.py` (every engine's slot, a resume after an edit, a deleted
skill, two tenants and two users).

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
