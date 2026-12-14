# Handoff: how each adapter uses a sandbox, and how its libraries get there

Written on 2026-12-14, after a live comparison of nine adapters on a real small model. It
replaces the earlier text of this file (the plan for one shared Docker container for many
tenants), which is in this file's history at commit `bdf4666`.

Each statement says how it is known:

- **live**: seen in a run of the comparison (13 and 14 December 2026);
- **code**: read in the source or the documents of this repository, not run in the comparison;
- **not built**: nothing in the repository does it. Section 4 says what to build.

The full reference is [sandbox.md](../../sandbox.md). This file is the short answer to two
questions: *where do my agent's commands run*, and *how do I give it my Python packages*.

## 1. The rule

Where a framework has its own sandbox, shell or file tools, the harness uses those and adds
none of its own beside them. The harness's `sandbox()` is for a framework that has none. On
every adapter the harness owns the boundary: which files reach the user (`outputs/`), kept
results, runs and governance.

Three modes are asked of every adapter:

| Mode | What it means |
|---|---|
| **No sandbox** | Commands run on the machine the service runs on, as the service's user, with no wall. |
| **Sandbox** | Commands run in a Docker container on that machine, or in the framework's own sandbox. |
| **Remote sandbox** | Commands run on another machine: a Docker daemon elsewhere, or a hosted provider. |

## 2. Each adapter, in each mode

All examples assume:

```python
from trellis import Harness, sandbox
from trellis.harness.sandbox import DockerSandbox, SandboxSpec

h = Harness()
```

### 2.1 `ReAct`

| Mode | How | Known |
|---|---|---|
| No sandbox | Nothing to write: `ReAct` has a shell (Deep Agents' `execute`) in a folder of the run's own on this machine. | live |
| Sandbox | `backend=sandbox()`: the tenant's shared container when a Docker daemon answers; `sandbox(DockerSandbox())` for a container of the run's own. | live in the file-delivery cases only |
| Remote | `sandbox(DockerSandbox(host="tcp://..."))`: a Docker daemon on another machine. | code |

```python
from trellis import ReAct

plain = h.wrap(ReAct(system_prompt="You analyse data.", model=model), id="analyst")

boxed = h.wrap(
    ReAct(system_prompt="You analyse data.", model=model, backend=sandbox(DockerSandbox())),
    id="analyst-boxed",
)

far = sandbox(DockerSandbox(host="tcp://sandboxes.internal:2376"))
remote = h.wrap(
    ReAct(system_prompt="You analyse data.", model=model, backend=far), id="analyst-remote"
)
```

No shell at all: `h.wrap(..., without=["code"])`.

### 2.2 A Deep Agents graph of your own

| Mode | How | Known |
|---|---|---|
| No sandbox | Your graph as it is. With a backend that runs no command, the harness turns Deep Agents' `execute` on in the run's folder on this machine. | live |
| Sandbox | `create_deep_agent(model, **sandbox().deep_agent())` | live in the file-delivery cases only |
| Remote | The same with `sandbox(DockerSandbox(host="tcp://..."))`, or Deep Agents' own remote backend, used as it is. | code |

```python
from deepagents import create_deep_agent

box = sandbox(DockerSandbox())
graph = create_deep_agent(model, **box.deep_agent())
agent = h.wrap(graph, id="researcher")
```

### 2.3 A LangGraph graph, a plain function

They have no shell of their own, so the harness gives its `sandbox_exec`.

| Mode | How | Known |
|---|---|---|
| No sandbox | Nothing to write: `sandbox_exec` is offered, and runs in the run's folder on this machine. | live |
| Sandbox | The three tools of a sandbox of yours, added in the run: `sandbox().tools()`. | live in the file-delivery cases only |
| Remote | The same with `sandbox(DockerSandbox(host="tcp://..."))`. | code |

```python
from trellis import Runtime

box = sandbox(DockerSandbox(), spec=SandboxSpec(cpu=1, memory=512))


async def analyse(input: dict, agent: Runtime) -> str:
    await agent.tools.use(box.tools())  # sandbox_exec, sandbox_read, sandbox_write
    done = await agent.tools.call("sandbox_exec", command="python3 -c 'print(6 * 7)'")
    return done["stdout"]


worker = h.wrap(analyse, id="worker")
```

A LangGraph node does the same through the current run:
`await trellis.current().tools.use(box.tools())`.

**Not built:** a way for the deployment to say "the default shell of every graph is a Docker
sandbox" without code in the graph (section 4, item 1).

### 2.4 OpenAI Agents SDK

| Mode | How | Known |
|---|---|---|
| No sandbox | A plain `Agent`: the SDK's own shell tool where the model takes it, else `sandbox_exec`, in the run's folder on this machine. | live |
| Sandbox | The SDK's own: a `SandboxAgent` with a Docker client, given as `framework_options`. The harness adds no sandbox beside it. | live |
| Remote | The SDK's own hosted sandbox clients, given the same way. | code |

```python
import docker
from agents import RunConfig
from agents.sandbox import SandboxAgent, SandboxRunConfig
from agents.sandbox.sandboxes.docker import DockerSandboxClient, DockerSandboxClientOptions

client = DockerSandboxClient(docker.from_env())
options = DockerSandboxClientOptions(image="python:3.12-slim")
box = RunConfig(sandbox=SandboxRunConfig(client=client, options=options))
agent = h.wrap(
    SandboxAgent(name="analyst", instructions="You analyse data."),
    id="analyst-openai",
    framework_options={"run_config": box},
)
```

The model's shell there is the SDK's `exec_command`. A large tool result the harness keeps is
**not** a file in the SDK's sandbox: the model reads it with the harness's `read_file` and
`query_result`, which are offered once a result is kept (live).

### 2.5 Claude Code (Claude Agent SDK)

Claude Code runs on the machine the service runs on. Its `Bash` and file tools work in a folder
of its conversation's own there.

| Mode | How | Known |
|---|---|---|
| No sandbox | `ClaudeAgentOptions` as they are. | live |
| Sandbox | Claude Code's own: `SandboxSettings`, which confines `Bash` on the same machine (Linux needs bubblewrap and socat). The harness's `sandbox()` is not used. | code; not run in the comparison |
| Remote | **Not built.** The CLI runs where the service runs. Section 4, item 3. | not built |

```python
from claude_agent_sdk import ClaudeAgentOptions, SandboxSettings

plain = h.wrap(ClaudeAgentOptions(system_prompt="You analyse data."), id="claude")

confined = ClaudeAgentOptions(
    system_prompt="You analyse data.",
    sandbox=SandboxSettings(enabled=True, allowUnsandboxedCommands=False),
)
boxed = h.wrap(confined, id="claude-boxed")
```

`TRELLIS_HOST_EXECUTION=deny` refuses a Claude Code whose commands are not confined, at
`h.wrap`.

### 2.6 Kimi Code

Kimi Code 2.8.1 has no sandbox of its own, so this is the one CLI that takes the harness's.

| Mode | How | Known |
|---|---|---|
| No sandbox | `kimi(...)`: its shell runs on this machine, in its conversation's folder. | live |
| Sandbox | `kimi(sandbox=sandbox())`: its shell and its file writes go to the run's sandbox. Its reads still look on this machine. | code; not run in the comparison |
| Remote | The same with `sandbox(DockerSandbox(host="tcp://..."))`. | code |

```python
from trellis import kimi

plain = h.wrap(kimi(model="anthropic/claude-sonnet-4-5"), id="kimi")
boxed = h.wrap(
    kimi(model="anthropic/claude-sonnet-4-5", sandbox=sandbox(DockerSandbox())), id="kimi-boxed"
)
```

### 2.7 What "no sandbox" gives and does not give

The run's own folder on this machine is a working folder with an `outputs/`, not a wall. Live: a
command's `find /` listed other runs' files under the machine's temporary folder. Use it for
development and for a single trusted user. A container per run (`sandbox(DockerSandbox())`)
and the tenant's shared container (`sandbox()` with a Docker daemon) isolate: that is from the
code and the repository's own tests. The comparison ran a Docker sandbox of the harness's only
in its file-delivery cases, and never two users against each other.

### 2.8 Files for the user, in every mode

A file a command writes directly in `outputs/` of its working folder is given to the user when
the run succeeds, and served over AG-UI. Live on all nine arms of the comparison: a CSV, a
workbook, a PDF and a chart, fetched with the same bytes. The files were made by a script the
test supplies. A PDF the model writes by itself is not tested: the default image has no PDF
library, which is the subject of section 3.

## 3. Giving the agent its Python packages

Where the packages must be depends only on where the commands run.

| Where commands run | Which adapters | Where packages are read from | How you provide them today |
|---|---|---|---|
| This machine (no sandbox) | every adapter in its "no sandbox" mode; Claude Code always | the machine's own Python, the one first on the service's `PATH` | install on the machine |
| A Docker sandbox of the harness's | `ReAct`, Deep Agents, LangGraph, functions, Kimi Code | the image | build an image with them, name it in code |
| The framework's own sandbox | OpenAI `SandboxAgent` | that sandbox's image | build an image, name it in the SDK's options |
| A hosted provider | none is built | the provider's template | not built |

### 3.1 On this machine: Claude Code, and every "no sandbox" mode

The agent runs `python3` as the service's user, so it sees what that Python has. Nothing in the
harness installs anything. From a requirements file, or from wheels with no index:

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install --no-index --find-links /srv/wheels -r requirements.txt
```

Install into the Python the service's `PATH` finds first. Live: a chart could not be written
until Pillow was installed for that interpreter, though another Python on the machine had it.

Claude Code with `SandboxSettings` runs on the same machine and reads the same packages.

### 3.2 In a Docker sandbox of the harness's

A sandbox has no network by default, so nothing can be installed during a run. Build the
packages into an image, then name the image:

```dockerfile
FROM python:3.12-slim
COPY requirements.txt /tmp/requirements.txt
COPY wheels/ /opt/wheels/
RUN pip install --no-cache-dir --no-index --find-links /opt/wheels -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt
```

```bash
docker build -t acme/analyst-sandbox:1 .
```

```python
box = sandbox(image="acme/analyst-sandbox:1")
```

With a package index in place of a wheel folder, see
[sandbox.md](../../sandbox.md#the-image-build-in-the-libraries-the-agent-needs). The model is
told the image's Python version and packages before it writes code (code).

**Not built:** giving the harness a requirements file or a wheel folder by path and letting it
prepare the image; an environment setting for the image; installing an approved wheel during a
run. Section 4, item 2.

### 3.3 In an OpenAI `SandboxAgent`'s sandbox

The image is the SDK's to name: `DockerSandboxClientOptions(image="acme/analyst-sandbox:1")`,
built as in 3.2 (live with `python:3.12-slim`).

## 4. What to build

In the order it matters. Each item says what exists, what is missing, and where to start. The
setting names are proposals.

### Item 1. One place where a deployment chooses the sandbox

**Today.** The sandbox is chosen in code, agent by agent (`sandbox(...)`). The shell the harness
gives by itself is always the run's folder on this machine. No environment setting names a
provider, an image or a remote daemon, except Docker's own `DOCKER_HOST`.

**Build.** Settings read by `Settings.from_env`, overridden by code:

| Setting | Meaning |
|---|---|
| `TRELLIS_SANDBOX` | `none` (this machine), `docker`, or `shared` (one container per tenant): what the default shell and a bare `sandbox()` use |
| `TRELLIS_SANDBOX_HOST` | the Docker daemon for a remote sandbox, where `DOCKER_HOST` is not wanted |
| `TRELLIS_SANDBOX_IMAGE` | the image, where code names none |

Start at `default_sandbox` and `default_provider` in `src/trellis/harness/sandbox/__init__.py`,
and at `Harness.__init__`, which already refuses a wrong setting with a `ConfigurationError`.
Adding a setting needs the edits `tests/unit/test_settings.py` and `tests/unit/test_docs.py`
check: `settings.py`, `.env.example`, `docs/configuration.md`, `CHANGELOG.md`.

**Done when** a LangGraph graph and an OpenAI `Agent`, unchanged, run their commands in a Docker
container because the deployment said so, and a comparison arm proves it live.

### Item 2. Packages from a requirements file or a wheel folder, by path

**Today.** Only a ready-made image (3.2).

**Build.**

1. `TRELLIS_SANDBOX_REQUIREMENTS` (a file) and `TRELLIS_SANDBOX_WHEELS` (a folder), and the same
   in code: `sandbox(requirements=..., wheels=...)`. A ready-made image wins over both.
2. The harness prepares the image itself, once per content of those files: a container from the
   base image, the files copied in, `pip install` (with `--no-index --find-links` when wheels
   are given), then a commit to a tag made from a hash of the base image, the requirements
   file's bytes and each wheel's name and size. No `docker build`, nothing mounted. An index URL
   with a password is given to that one command only, never kept in the image.
3. With wheels, the image carries them and a `pip.conf` pointing at them, so a run can
   `pip install <name>` an approved package with no network, into its own home.
4. A changed file gives new runs a new image without a restart; running ones finish in the old.
5. The same two paths for the machine itself, so one requirements file serves every mode: a
   documented command, or a check at start-up that says which packages the machine's Python
   lacks, for Claude Code and the "no sandbox" modes. The harness does not install on the host
   by itself.

Start at `DockerSandbox.create` and `_pulled` in `src/trellis/harness/sandbox/docker.py` for the
Engine API calls, and at `SandboxSource.card` for what the model is told. The earlier text of
this file (commit `bdf4666`, part P) has the build steps, the tests and the traps in full.

**Done when** a run in a container with no network imports a package that came from a wheel
folder named by path, and the model was told it is there.

### Item 3. Claude Code somewhere other than the service's machine

**Today.** Its commands run where the CLI runs, and the CLI runs where the service runs. Its
own `SandboxSettings` confines `Bash` there and adds no environment.

**Build, one of two.**

- **Decide its own sandbox is the answer:** add a comparison arm for `SandboxSettings`, prove
  files and kept results work under it, and document it as the Claude mode. Small.
- **Run the CLI inside a sandbox of the harness's:** start `claude` in the container, carry its
  stream out, and place the harness's kept results and files there. A design was written
  during the comparison; it is not in this repository. Large.

**Done when** the owner has chosen, and the chosen mode has run the comparison's file-delivery
and kept-result cases.

### Item 4. A remote sandbox proved live

**Today.** `DockerSandbox(host=...)` reaches a daemon elsewhere (code). The comparison's
"remote" arms use a stand-in on the same machine. No hosted provider (E2B, Daytona, Modal) is
built; [sandbox.md](../../sandbox.md#other-providers-e2b-daytona-modal) maps each to the
provider interface.

**Build.** A live arm against a real remote Docker daemon, then one hosted provider behind
`SandboxProvider` (`src/trellis/harness/sandbox/base.py`).

### Item 5. Tenants and users kept apart in the containers

Deferred by the owner on 2026-12-13. Until then a deployment that needs a wall between users
uses a container per run. The plan (one shared container, a uid and a private folder per run,
the twelve isolation rules, cleanup of idle containers and of what crashed runs leave) is the
earlier text of this file, commit `bdf4666`, parts A and B. None of it is built.

### Item 6. Smaller gaps found live

- A failed run's `outputs/` are dropped, and the user is not told.
- Kimi Code is not told when a file it wrote will not be given to the user (a sub-folder of
  `outputs/`, or over 50 MiB): it gives the harness no hook after a tool call.
- `telemetry.SHELLS`, the harness's list of the frameworks' shells, does not name the
  `SandboxAgent`'s `exec_command`.
- A working folder lasts one turn on the framework adapters and a whole conversation on Claude
  Code and Kimi Code.
- Kept files never expire.

## 5. What the comparison did not test

- Claude Code with `SandboxSettings`.
- Kimi Code with `sandbox=`.
- A Docker sandbox of the harness's outside the file-delivery cases.
- A real remote daemon or a hosted provider.
- A PDF or any file whose library is not in the default image.
- Isolation between two tenants or two users.
