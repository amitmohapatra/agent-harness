# Sandboxes: where the model runs code

A sandbox is where a run's commands run, away from the service: by default a **workspace of
the run's own, with a uid of its own, in its tenant's shared container** ([the shared
sandbox](#the-shared-sandbox-one-per-tenant-isolated-per-run)), made at the run's first command
and deleted when the run ends; or a container (or a hosted microVM) of the run's own, from a
provider you give. One entry, `sandbox()`, given where each engine takes it — one
sandbox behind every way:

| Engine | Where `sandbox()` goes |
|---|---|
| `ReAct` | `ReAct(backend=sandbox())`: Deep Agents' `execute` runs a command there, and its file tools (`ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, `grep`) work on its files |
| Deep Agents (your own graph) | `create_deep_agent(model, **sandbox().deep_agent())`: the same, as its `backend=` |
| plain function, LangGraph | `sandbox().tools()`: three tools — run a shell command, read a file, write a file — `await agent.tools.use(sandbox().tools())` |
| OpenAI Agents SDK, Claude Agent SDK | their own sandbox, used as it is ([below](#native-sandboxes-theirs-or-ours)): the harness adds no shell or file tool beside a framework's own (`sandbox.code_for`) |
| Kimi Code | `kimi(sandbox=sandbox())`: Kimi's `Bash` and file writes go to the run's sandbox through ACP's terminal and file capabilities. Its reads are **not** isolated: Kimi's `Read` finds a file on the host first (and reads text that is not UTF-8 there), its `Glob`, `Grep` and `ReadMediaFile` read the host ([frameworks/kimi.md](frameworks/kimi.md#native-or-ours-sandbox-skills-hooks)) |

Every call is a harness tool call, so it is governed, journaled, recorded, redacted and bounded
like any other. You choose only where sandboxes come from (Docker, or a provider object) and, if
you like, what each is made of; the rest is automatic.

```python
from trellis import Harness, ReAct, sandbox

h = Harness()  # sandbox(): Docker, the daemon DOCKER_HOST names
agent = h.wrap(
    ReAct(system_prompt="You analyse data.", model=model, backend=sandbox()), id="analyst"
)
result = await agent.run("How many units did we sell?", user="ada")
```

| You write | Automatic |
|---|---|
| `ReAct(backend=sandbox())`, `create_deep_agent(**sandbox().deep_agent())`, or a function target's `agent.tools.use(sandbox().tools())` | one sandbox per run: made at its first call, named and labelled after the run, recorded in its journal before any call uses it, attached again after a pause or a crash, snapshotted and paused while a person answers, deleted at the end; orphans reaped |
| optionally `sandbox(provider, image=, spec=SandboxSpec(...), call_timeout=)` | the provider (else Docker, or the run's own folder where no daemon answers), the image, CPU, memory, network and starting files (else the provider's image, its limits, no network), the most one call may take (else 120 s) |

## A shell by default

Every agent the harness wraps has a shell with nothing to write, as Claude Code and Kimi Code
have their own:

| Agent | Its shell by default |
|---|---|
| Claude Code, Kimi Code | their own, as they are |
| `ReAct` (with no backend given; lean, or on Deep Agents through another capability) | Deep Agents' own `execute`, its command run by Deep Agents' own `LocalShellBackend` in the run's working folder (`CodeBackend`: its files stay the graph's state, but for the working folder's paths — `/outputs/`, a relative `outputs/`, and the folder's whole path — which its file tools read and write in that folder, as its commands do: `CodeBackend.routed`; a path in another run's folder is refused, saying where to write). On Windows, by that folder's `sh` instead: Deep Agents' shell there is `cmd.exe`, while the model is told `sh -c` and the folder is read with `sh` (`backend.LIBRARY_SHELL`) |
| a Deep Agents graph of your own (`create_deep_agent(...)`, with `middleware()` or without), `ReAct(backend=...)` with a backend that runs no command | Deep Agents' own `execute` too: at `h.wrap` its files backend becomes Deep Agents' own `CompositeBackend` — its files where they were, `execute` in the run's working folder. Not with permissions over its files: Deep Agents allows no shell beside them, and none is given |
| LangGraph `create_agent(..., middleware=middleware())` | `sandbox_exec`, offered per model call (LangChain's own `ShellToolMiddleware` is used when you add it; the harness cannot add it for you: LangChain refuses two) |
| a graph built by hand | `sandbox_exec` among `h.harness_tools()`, bound when it is built |
| OpenAI Agents SDK | the SDK's own `ShellTool`, where the run's model takes the SDK's hosted tools (an OpenAI model on the Responses API); `sandbox_exec`, a function tool of the run, on every other model (the SDK refuses its hosted tools for a chat completions model) and on a model that refused the shell |
| a function target | `agent.tools.call("sandbox_exec", command=...)` |

The harness's shell runs where Claude Code's and Kimi Code's do: **on this machine, as the
service's own user, with no isolation** — in a working folder made for the run under the
system's temporary folder at its first command, and removed with the run (a run that never
calls it makes none). A command's `HOME` is that folder and its `TMPDIR` the folder's `.tmp`,
so `cd ~` or `~/report.html` stays in the run's folder, never the service's home; Python's
user packages (`PYTHONUSERBASE`), the caches (`XDG_CACHE_HOME`) and git's identity
(`GIT_CONFIG_GLOBAL`) still point at the service's own, unless its environment names its own.
Only these two are changed: a script that builds an absolute path elsewhere is not confined.
`sandbox()` given to an agent is the isolated one where a Docker daemon answers. The tool is one command, described in a few words (`sandbox.CODE`: 93 tokens for
`sandbox_exec` with its schema, 139 for ReAct's `execute`). The files a command writes in
`outputs/` are given to the user, and the run's kept results are files it reads there, as in
any sandbox of the harness's — a result a Deep Agents graph saved in its state
(`/large_tool_results/<id>`) too, placed before any call that runs code or reads a file there
(`execute`, `sandbox_exec`, `sandbox_read`). A Deep Agents backend of your own gets none: the
model is not told a kept result is in its sandbox there ([tools.md](tools.md#large-results)).
Each command is
the run's own call — governed, journaled and recorded, never a person's approval
([governance.md](governance.md)).

None is given:

* `without=["code"]` on `h.wrap` (every run) or on a run — the agent's own switch, as Claude
  Code's `disallowed_tools` is its shell's;
* where the deployment says `TRELLIS_HOST_EXECUTION=deny`;
* where this machine has no POSIX shell (`sh` on `PATH`: Windows, unless Git for Windows'
  `usr\bin` is on it): the harness reads the run's folder with `sh` commands, so none is
  given, said once as a warning (`sandbox.NO_POSIX_SHELL`). Agents with a shell of their
  own (Claude Code, Kimi Code, a `sandbox()` with a Docker daemon) keep it;
* to an agent that brings its own: a Deep Agents backend that runs commands (a
  `LocalShellBackend`, a sandbox), LangChain's `shell`, an OpenAI `SandboxAgent`, code
  interpreter or shell tool, a `sandbox()` among its tools, or one a function adds
  (`agent.tools.use`, which replaces the default's tool of the same name).

## What

As a backend (`backend=sandbox()`, `sandbox().deep_agent()`), Deep Agents' `BaseSandbox` builds every file tool on three
operations the run's sandbox does — a command, a file written, a file read — and `execute` is a
command: governed as a write, announced as the harness's own `sandbox_exec` is (the file tools
that change files are writes that ask, as on any real backend, the others read; the catalog may
say more), its output read by the model. The harness runs the graph
asynchronously: the backend has no synchronous operations.

As tools (`sandbox().tools()`), all three taking and returning text:

| Tool | Arguments | Returns | Side effects |
|---|---|---|---|
| `sandbox_exec` | `command` | `{"exit_code", "stdout", "stderr"}` — `sh -c` in the sandbox's working directory; a non-zero exit is a result, not an error | `write` |
| `sandbox_read` | `path` (relative to the working directory, or absolute) | the file, as text (UTF-8, invalid bytes replaced); at most 256 KiB (`READ_BYTES`): a larger file is read in parts with a command | `read` |
| `sandbox_write` | `path`, `content` | `"wrote N bytes to <path>"`; its directories are made | `write`, idempotent (the same content at the same path has one effect) |

Behind them, `trellis.harness.sandbox` is a provider-neutral interface
([`base.py`](../src/trellis/harness/sandbox/base.py)): a `SandboxProvider` (`create(ref, spec)`,
`attach(ref)`, `delete(ref)`, `labelled(labels)`) and the `Sandbox` it gives (`exec(command,
*, timeout, env)`, `read(path)`, `write(path, data)`), with optional capabilities a provider
has or not (`SupportsPause`, `SupportsSnapshot`). `DockerSandbox` is the provider this
repository ships: containers of a Docker daemon, through its Engine API.

## When

* The model should compute rather than guess: analyse a file, run a calculation, transform data,
  try code and read the error.
* Code the model writes must not run on your host, and must not reach the network.
* Several steps work on the same files, across a pause for a person and a worker's crash.

Not for calling an API or a service: that is a tool (`@tool`, `openapi`, an MCP server), which
governance sees by name and arguments. A sandbox command is opaque text; govern it by what it
can reach (no network) and, when needed, approve it ([governance](#automatic)).

## Where

Way 1: `ReAct(backend=sandbox())` (or a `create_deep_agent(**sandbox().deep_agent())` of your
own), and a function target's `agent.tools.call(sandbox().tools(), ...)` (or
`agent.tools.use(sandbox().tools())`). `ReAct(tools=[sandbox()])` is refused, naming the backend,
and so is a bare `sandbox()` given as a tool (`agent.tools.use(sandbox())`), naming `.tools()`.
A framework's own agent uses its own sandbox (below). Every
mode: `run`, `stream`, `start` + workers, a resume in another
process, `serve_chat`, `serve_a2a`, `h.evaluate` — a resume elsewhere reaches the same sandbox
when its provider is reachable from there (a hosted provider; for Docker, the same daemon).
Way 2: the provider is a block of its own ([below](#way-2-without-a-harness)).

## How

```python
from trellis import sandbox
from trellis.harness.sandbox import DockerSandbox, SandboxSpec

# the image (else the provider's own), at most 1 core and
# 512 MiB, no network (the default; "open", or the hosts it may reach where the provider can
# enforce that), and a file written before its first command
spec = SandboxSpec(
    image="python:3.12-slim", cpu=1, memory=512, network="none", files={"sales.csv": csv_text}
)
box = sandbox(DockerSandbox(), spec=spec, call_timeout=300)
# ReAct(..., backend=box) · create_deep_agent(..., **box.deep_agent()) · agent.tools.use(box.tools())
```

| Name | |
|---|---|
| `sandbox(provider=None, *, image=None, spec=None, call_timeout=120)` | the run's sandbox (`SandboxSource`): `ReAct(backend=)` takes it as it is; `.deep_agent()` is `create_deep_agent`'s `{"backend": ...}`; `.tools()` the three tools, a tool source (the same object every time). `provider`: where sandboxes come from (else `DockerSandbox(image)`); `image`: what each is made of (else the spec's, else the provider's); `spec`: the rest of what each is made of; `call_timeout`: the most one call may take, in seconds (`REMOTE_TIMEOUT_SECONDS`, the one default of a remote tool) |
| `SandboxSpec(image=None, cpu=None, memory=None, network="none", files={})` | frozen; `cpu` and `memory` over 0 |
| `DockerSandbox(image=None, *, host=None, socket=None)` | the Docker provider: `image` for a spec that names none (else `python:3.12-slim`); the daemon at `host` (`unix:///path` or `tcp://host:port`) or `socket`, else where docker-py would find it: `DOCKER_HOST`, else the current docker context's endpoint, else `/var/run/docker.sock` |
| `await reap(provider, runs, *, tenant)` | deletes the tenant's sandboxes whose runs have ended (and returns them): what runs it automatically does by hand, for a cron |
| `SandboxRef(provider, id, labels, snapshot)` | which sandbox, as a run's journal keeps it: never a secret or a host path |

Nothing is configured in the environment: `sandbox()` is Docker (the daemon `DOCKER_HOST`
names, Docker's own variable) — the tenant's shared container (`SharedDockerSandbox`, below);
`sandbox(DockerSandbox())` a container of each run's own — and `sandbox(image=)` its image.

## The shared sandbox: one per tenant, isolated per run

Commands run in a **shared** sandbox, not a container per user: one container per tenant
(`SharedDockerSandbox`, `sandbox()`'s default), and inside it the harness enforces the user and
run boundaries itself, through one isolation layer
([`isolation.py`](../src/trellis/harness/sandbox/isolation.py)) — the same layer commands on the
host itself go through ([`isolated_run`](#commands-on-the-host-the-same-boundaries)). A `sandbox()`
given no provider works in the tenant's shared container when the Docker daemon answers. Else
it works in the isolation layer the deployment installed (`trellis.harness.host.install`), while
that layer can isolate. Else it works in the run's own folder on this machine, with no
isolation, as the harness's own shell does: the log says so once, and the model is never told
it has no network (nothing confines it; neither the card nor a missing module's hint says so,
whatever `SandboxSpec.network` says). The isolation layer is never
chosen by itself. Where this machine has no POSIX `sh`, there is no shell: each command is
refused with the reason (`NoShell`). `TRELLIS_HOST_EXECUTION=deny` refuses the run's own folder
at the call, as it refuses the isolation layer. The model sees the same command tool either
way.

**One container per tenant, never shared across tenants.** Its name is a digest of the tenant
and of what it is made of (image, network, CPU, memory: `trellis-pool-<digest>`), and it is
labelled with the tenant (`trellis.pool`). Two tenants never get the same container, so
nothing one tenant's code does — a kernel-level trick, a file left in a shared folder, a
process — reaches another's; the per-run boundaries below are the second wall, inside one
tenant. The container stays for the tenant's next run (no start-up per run); its CPU and memory
(`SandboxSpec(cpu=, memory=)`) are the tenant's together. Each tenant also gets a range of uids
of its own (a digest of the tenant), so no two tenants' runs share a uid on the machine.

**Inside it, each run:**

| Boundary | How |
|---|---|
| a workspace of its own | `/workspaces/t-<tenant digest>/trellis-<run id>`, mode 0700, owned by the run's uid; the tenant's folder 0711 (no listing) |
| an OS identity of its own | an unprivileged uid per run, from the tenant's range, made on demand and freed at the run's end (no `/etc/passwd` entry: a number) |
| cannot read, list or write another run's workspace | its owner and mode; `cat`, `ls` and a write into another workspace fail (`Permission denied`) |
| cannot see or signal another run's processes | each command runs in a process namespace of its own with a `/proc` of its own (`ps` shows its own processes only), as another uid (`kill` fails) |
| cannot read the service's files | the layer's registry (`/workspaces/.trellis`: uids, labels, pid files) is root's alone (0700); every filesystem but the workspace is read-only to the command; on the host, the service's working folder, its home, `/root` and `/home` are covered (`hidden=`) |
| no secret | a command's environment is `PATH`, `HOME` and `TMPDIR` (in its workspace), `LANG`, `USER` and what its caller passes (Kimi's terminal `env`, Way 2's `env=`) — never the service's (`env -i`); the container never receives the service's environment, keys or credentials |
| network | the container's: none unless the spec opens it (`SandboxSpec(network="open")`); a list of hosts is refused (Docker cannot enforce one) |
| limits | per command (`Limits`, below); a runaway command is stopped and its result says which limit (`limit`, and a `hint`); other runs go on |
| `/tmp`, `/var/tmp`, `/dev/shm` | the workspace's own `.tmp` (nothing left behind in a shared folder) |
| nothing outlives its command | a command's process namespace goes with it: a background process (`cmd &`) ends when the command does |

**Limits** (`Limits`, given to the provider: `SharedDockerSandbox(limits=Limits(...))`,
`HostSandbox(limits=...)`, or per call to `isolated_run`):

| Setting | Default | What it bounds |
|---|---|---|
| `cpu_seconds` | 120 | CPU time of each process (`limit: "cpu"`, exit 152) |
| `memory_mib` | 2048 | address space of each process (`limit: "memory"`: `MemoryError`, `Cannot allocate memory`) |
| `processes` | 256 | processes of the run's uid at once, every command of the run together (`limit: "processes"`) |
| `file_mib` | 1024 | the largest file a command writes (`limit: "file"`, exit 153) |
| `open_files` | 1024 | files one process has open (`limit: "files"`) |
| `workspace_mib` | 2048 | disk the run's workspace takes, every file of the run's together, measured after each of the model's commands (`limit: "disk"`): see below |
| wall-clock | the call's timeout | `sandbox(call_timeout=)` (120 s) and what is left of the run's time: past it the command is killed with everything it started |

The tenant's container: at most 4096 processes (`POOL_PIDS`), the spec's CPU and memory. A
process the kernel kills for memory is the largest of the tenant's (each command's
`oom_score_adj` is 1000): the runaway one, not the layer.

**The run's disk budget** (`workspace_mib`, the provider's limits — a call's own do not raise
it). After each of the model's commands (`sandbox_exec`, `ReAct`'s and a Deep Agent's
`execute`, Kimi Code's `Bash` in the run's sandbox) the layer measures the workspace (`du`, at
most 30 s). Past the budget the command fails: its exit code non-zero (its own when it failed
itself), its output ends with how much the run's files take, its `limit` is `"disk"` and its
hint tells the model to delete what it no longer needs. Each later command fails the same way
until the files fit; none is refused before it runs, so the one that deletes them goes on. A
workspace that could not be measured (`du` failed or took too long: said in the log) is never
taken for one past its budget. The harness's own commands in the workspace are not measured.
**One command can go past the budget while it runs** (up to `file_mib` a file, until its CPU
time ends): give the workspaces' root a volume of its own of a fixed size, so a runaway
command fills that volume, not the service's disk (a command that
fails on that full volume, `No space left on device`, is said as the disk's limit too: `limit`
`"disk"` and its hint) (on Kubernetes, a volume of its own at
`/var/lib/trellis/workspaces`, not the container's writable layer).

**Clean-up, right after each run.** When a run ends — success, error, time out, cancel, a run
taken over after its worker crashed — what must outlive it is kept first, as without the
shared sandbox: each file in `outputs/` is delivered to the user (the file store) when the run
succeeds, and the results its conversation carries stay in the run's journal (`tools.results`),
written into the next turn's fresh workspace at the path the model was told. Then its
processes are killed, its workspace deleted and its uid freed. A run taken over after a crash
kills what the dead attempt left running when it attaches (the same workspace, the same uid).
**The reaper** removes the workspaces (and processes) of runs that ended without it — a
process that died — when a process first makes a sandbox for a tenant, then at most every 10
minutes (`REAP_SECONDS`), and by hand: `reap(provider, runs, tenant=)`. A tenant's container
that stopped (a daemon's restart) is passed over, said in the log: its ended runs' workspaces
are reaped once the tenant's next run starts it again. A tenant that never returns leaves them
in that container's own filesystem, nothing mounted from the host: removing the container
(`docker rm -v`) removes them all.

**Audit.** Every command is recorded: the run's stream gets a `sandbox_command` event (`user`,
`tenant`, `run`, `sandbox`, `uid`, `command`, `exit_code`, `duration_ms`, `limit`), the log
`trellis.sandbox.audit` the same as one JSON line, and the command's result (journaled with the
call) its `duration_ms` and `limit`. No new store.

**What the container holds.** The layer's own root commands need to switch uid, make the
command's namespaces and mounts, own and remove a run's files and kill its processes, so the
container keeps `SYS_ADMIN`, `SETUID`, `SETGID`, `SETPCAP`, `CHOWN`, `DAC_OVERRIDE`, `FOWNER`
and `KILL` of its capabilities (every other dropped, no new privileges). A run's command has
none (`setpriv --inh-caps=-all --bounding-set=-all --no-new-privs`). It needs util-linux
(`unshare`, `setpriv`, `prlimit`) in the image (Debian's and Ubuntu's have it; Alpine's does
not). Docker's default seccomp profile lets a process with `SYS_ADMIN` among the container's
capabilities make a user namespace: a run's command can make one of its own (it gains nothing
over another run's files or processes, but it is kernel surface) — for code nobody reviewed,
run the daemon with gVisor (`runsc`).

**The shared sandbox's AppArmor profile.** Each command gets a mount namespace and mounts of
its own (`unshare --mount-proc`, the workspace bound, every other filesystem made read-only).
Docker's default AppArmor profile (`docker-default`, on Ubuntu and Debian hosts such as
GitHub's runners) denies `mount` even with `SYS_ADMIN`, so there every command would fail with
`unshare: cannot change root filesystem propagation: Permission denied`. The provider probes
each tenant container once, when a process first uses it (the same `unshare`, mounts and
`setpriv` a command needs, with nothing of a run's): a container that cannot launch a command
refuses the run at its creation (`ConfigurationError`, quoting the error and the remedy)
instead of every command failing later. The profile is the deployment's explicit choice,
`SharedDockerSandbox(apparmor=...)` (default: the daemon's own):

* `apparmor="unconfined"` — the tenant's container runs without AppArmor. The trade-off: the
  layer's own root commands (and anything that gained root in the container) are no longer
  held back by the profile's rules on `mount`, `/proc` and `/sys`; a run's command still has no
  capability and no new privileges (`setpriv`), its own uid, read-only filesystems but its
  workspace and the seccomp profile. Use it where the container's root is trusted to the
  harness alone.
* the name of a profile of the deployment's own, loaded on every Docker host
  (`apparmor_parser -r`): `docker-default` plus `mount` and `umount`, which keeps the rest of
  AppArmor's confinement.

Hosts without AppArmor (Docker Desktop, SELinux hosts whose policy allows the mounts) need
neither; the probe says so by passing. `tests/live/test_live_shared_sandbox.py` proves a host:
`pytest -m live tests/live/test_live_shared_sandbox.py`.

**Not kept from a container of its own:** a pause or snapshot (a workspace lost with its
container is `SandboxLost`), and a background process across commands.

### Commands on the host: the same boundaries

Commands on the server itself go through the same layer (allowed by default;
`TRELLIS_HOST_EXECUTION=deny` switches them off: [governance.md](governance.md#commands-on-the-host)):
`HostSandbox` and its one entry point — the default one, or the deployment's own, installed at
start with `trellis.harness.host.install(HostSandbox(...))` (refused when `cannot_isolate()`
says why) —

```python
from trellis.harness.sandbox import HostSandbox, Limits, isolated_end, isolated_run

result = await isolated_run(tenant, user, run_id, "python3 report.py", Limits(cpu_seconds=30))
# result.exit_code, .stdout, .stderr, .duration_ms, .limit
await isolated_end(run_id)  # outside a harness run; inside one, the run's end does it
```

The host's workspaces are under `HostSandbox(root=)` (`/var/lib/trellis/workspaces`): a base
folder and a uid range per tenant, a workspace (0700) and uid per run, the same limits, an
environment of its own, the network off (a network namespace of its own; `HostSandbox(network=
"open")` is the administrator's to give), the service's working folder, home, `/root` and
`/home` covered (`hidden=`), clean-up at the run's end and the reaper, the same audit. It needs
root: the service itself, or a helper that runs a command as root (`HostSandbox(helper=("sudo",
"-n"))`). **Without it, host execution refuses to start** (`cannot_isolate()` says why;
`isolated_run` raises `ConfigurationError`), never running a command as the service's own user.
A run's folders bound at a path of the root's (`/large_tool_results`, `/outputs`, `/skills`,
`/files`, the folder Kimi Code works in) are there for its commands alone: a path the machine has
no folder at is made in the command's own mount namespace, never on the machine. A service in a
container of its own needs `SYS_ADMIN`, an AppArmor profile that allows mounts, and `SYS_CHROOT`
(Docker gives it by default); Docker's default seccomp profile is enough. Earlier versions made
such folders, empty, on the machine itself and left them: delete those you did not make.

### Where the harness cannot enforce it

| Adapter | Commands through the layer |
|---|---|
| `ReAct(backend=sandbox())`, `create_deep_agent(**sandbox().deep_agent())` | yes (`execute` and the file tools) |
| a function or LangGraph agent with `sandbox().tools()`, any framework given those tools | yes |
| Kimi Code, `kimi(sandbox=sandbox())` | its `Bash` and file writes: yes (its working folder is the sandbox's working directory); its own reads are not isolated (they look on the host) |
| Claude Agent SDK's own `Bash` (its `SandboxSettings`) | no: the CLI's own sandbox on the machine it runs on |
| OpenAI Agents SDK's `SandboxAgent` and its clients | no: the SDK's own sandbox (Docker, Unix-local, hosted); give it a hosted or Docker client |
| Deep Agents with a backend of its own (`LocalShellBackend`) | no: the library's own shell on the host, run as it is (announced and recorded); `TRELLIS_HOST_EXECUTION=deny` switches it off; `sandbox()` isolates it |
| LangChain's host `ShellToolMiddleware` | no: the library's own shell on the host, run as it is; `TRELLIS_HOST_EXECUTION=deny` switches it off; `DockerExecutionPolicy` isolates it |
| Claude Code's and an unsandboxed Kimi's own shell on the host | no: they run as the service's user, as today (announced and recorded); `TRELLIS_HOST_EXECUTION=deny` switches them off; a sandbox (Claude's own, `kimi(sandbox=sandbox())`) isolates them |

## The image: build in the libraries the agent needs

A sandbox has no network by default, so nothing is installed while a run is going. The
libraries the agent's code needs are built into the image beforehand, from your package index
(a Nexus or JFrog proxy of PyPI), by the names pip and uv read: `PIP_INDEX_URL`, `UV_INDEX_URL`.

```dockerfile
FROM python:3.12-slim
# A URL without credentials can be a build argument. A URL with credentials goes in a build
# secret, since build arguments stay in the image's history.
ARG PIP_INDEX_URL
ARG UV_INDEX_URL
COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=secret,id=PIP_INDEX_URL,env=PIP_INDEX_URL \
    pip install --no-cache-dir --disable-pip-version-check -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt
```

```bash
docker build --secret id=PIP_INDEX_URL,env=PIP_INDEX_URL -t acme/analyst-sandbox:1 .
```

Then name the image in code: `sandbox(image="acme/analyst-sandbox:1")`.

**The environment card.** The model is told what the image holds before it writes code: the
sandbox's command tool (`sandbox_exec`, or Deep Agents' `execute` under `ReAct(backend=sandbox())`)
is described with the image's Python version and installed distributions, and with no network
(a provider that confines it: not the run's own folder on this machine), that nothing else can
be installed. For example:

```text
Its environment: Python 3.12.16; installed: et_xmlfile 2.0.0, openpyxl 3.1.5. It has no network: nothing else can be installed.
```

The card is read once per process, in a sandbox made only for it and deleted at once (about half a
second on Docker). It names at most 80 distributions and counts the rest. An image without Python
is said to have none. When the card cannot be read (no daemon), the tool keeps its plain
description, and a warning is logged. A missing module that a command still imports is
explained by its hint (see [On failure](#on-failure)).

## Files for the user: `outputs/`

A run whose commands run in a sandbox of the harness's is told, once, after its instructions
(whichever shell it has; never in a tool's description, which a fitted window cuts to its first
sentence: `sandbox.worked_in`; a graph built by hand binding the harness's shell, whose
instructions the harness never adds to, in the run's note before the question), that the
files it writes directly in `outputs/` (in the working directory) are given to the user, and that the folder is deleted when the turn ends. When the run succeeds, each file in `outputs/` is kept
in the file store — one in a folder inside it too, named by its path's parts joined by `-`
(`outputs/reports/summary.html` is `reports-summary.html`), so nothing written there is left
behind for its folder — (`TRELLIS_FILES_URL`, [configuration.md](configuration.md)) before the sandbox
is deleted; so is each file beside it that the answer names (below). The file is named in the run's journal and announced with the `file` event, whose
`url` is where `serve_chat` serves it to the run's user — a picture shown where it is, any other
file a download ([surfaces.md](surfaces.md)). The shell the harness gives by itself (a folder on
this machine, no sandbox) keeps its `outputs/` the same way. A file the store cannot
take is left behind and reported in a warning: a name (or a part of its path) that is not one
safe path part (`..`, a hidden or unsafe name), a second path that would have the same name, or
a file over 50 MiB. A run that fails keeps none. A store that does not answer (or refuses the file) fails the run
`ERROR` with `OutputsNotKept` (retryable): a queued run that agent-runs runs again keeps its
sandbox, and the next attempt keeps the file; a run no worker runs again (a direct
`agent.run`) tries the store's write of each file again, 3 tries in all with a short backoff,
then fails with `OUTPUTS_NOT_KEPT` and loses the file with its sandbox: its sandbox is not
held for a later delivery. A sandbox lost before its files are read is a warning, the run ending as it would; any other
error in keeping a run's files ends it `ERROR`, never leaves it unfinished. A sub-agent's are kept for the run its user watches
([subagents.md](subagents.md#files-for-the-user)). The sandbox is the run's, whichever attempt worked in
it: a file written before the run paused for a person is kept when the run succeeds, though the
attempt that ends it ran nothing there.

`/outputs`, named from the root, is the same kept folder. A framework that names every file from
the root (Deep Agents', whose kept results are at `/large_tool_results`) writes the user's file at
`/outputs/chart.svg`: each provider makes that path the working directory's `outputs/` for a
command, and a path a file tool is given (`write_file`, `sandbox_write`, `sandbox_read`) is read
the same way.

- Docker: before each command, a link from `/outputs` to `/workspace/outputs`, unless the image
  has its own `/outputs`. That one is left as it is: a command that writes there is told no file
  is in the kept folder, while a file tool's `/outputs` path still goes to the kept folder. An
  image whose user cannot write at `/` gets no link, and a command naming `/outputs` fails with
  its own error.
- Host execution (the isolation layer): bound over the run's own `outputs/`, as kept results are
  at `/large_tool_results`. Each run sees its own folder.
- A local folder with no isolation (`sandbox.local`): a `/outputs` path in the command's text,
  where it starts a path (`cd /outputs`, `savefig('/outputs/a.png')`, not `"$PWD"/outputs`), and
  the path Deep Agents' file tools are given, are read as the run's folder's `outputs/`. Only
  the text is read: a path the command builds (`os.getcwd() + "/outputs"` is the folder's anyway),
  or one in a script the model wrote and then runs (`python3 plot.py` whose code names
  `/outputs`), is the machine's own `/outputs`, which every run shares.

`/skills`, named from the root, holds the skills the run's model read, each at
`/skills/<name>/` as the skill has its files ([skills.md](skills.md)): written by the harness
before a command or a file read, so a skill's script runs by the path Deep Agents' listing and
`load_skill` name. Docker writes it at that path; the isolation layer binds it over the run's
hidden `.skills/`; a local folder with no isolation reads a `/skills` path in the command's text
as that folder, as it reads `/outputs`. It is never the user's: the kept folder is `outputs/`.

`/files`, named from the root, holds the files the chat's earlier runs kept for its user (an
earlier turn's chart, workbook or PDF), each at `/files/<run>/<name>`: the path the run is told
of it as it starts ([tools.md](tools.md#files-kept-for-the-user-read-back)). A later turn works in a new
sandbox, and `read_file` reads text only, so the harness writes each file there, as it is,
before a command runs or a file is read (`SandboxSource.with_files`, beside the kept results):
fetched from the file store once per attempt, only when the run's model runs a command or reads
a file there — a run with no shell fetches nothing. Only this user's files of this chat, the
ones the run was told of (the 20 newest), each at most 64 MiB and together at most a quarter
of the workspace's disk budget (`workspace_mib`); the note says of a larger one that it is not
there (`read_file` reads it). They are copies: a change to one changes nothing kept, and the
note tells the model to write a changed file in `outputs/`, where it is the user's as a new file
of the run; the earlier one is never written. They go with the sandbox as the run ends. Docker
writes them at that path; the isolation layer (host and the shared container) binds it over the
run's hidden `.files/`, made by the first one written; a local folder with no isolation reads a
`/files` path in the command's text as that folder, as it reads `/outputs`.

Claude Code and Kimi Code working in a folder of this machine find them in that folder, at
`<cwd>/.files/<run>/<name>`, where they are told: written as the turn starts (a read of their
own asks nobody), each once, open to its owner alone (0600), and removed as the run ends however it ends, as their kept results'
`.results/` copies are (a developer's own files there stay; an empty `.files/` stays); the note
names no `read_file` for a file placed there, only for one that is not. A CLI in
a sandbox finds them at `/files/<run>/<name>` there. The OpenAI Agents SDK's `SandboxAgent`
working in a sandbox of the SDK's own (its `Shell` capability) is not given them: its run reads
them with `read_file`, or works with the harness's `sandbox_exec`.

Where a file stands is known at once, with the call that wrote it, before the answer says it
was saved:

- A command that names an `outputs` folder is told what the kept folder holds and where it is
  ("In /workspace/outputs/ for the user: report.csv (85731 bytes)." or "No file is in
  /workspace/outputs/ yet: write the user's files there."). Another
  `outputs` (`/mnt/outputs/`, `~/outputs/`) is not the kept one.
- A file written by its path (`write_file`, `sandbox_write`) is told the same when it is
  in the kept folder; elsewhere in the working directory, that the answer must name it ("Not in
  /workspace/outputs/, so given to the user only if your answer names it: plot.py."); outside
  it, that it is not the user's ("Not in /workspace/outputs/, so not given to the user:
  /mnt/outputs/chart.svg.").
- A command that left a new file anywhere under the working directory but in the kept folder
  (`chart.png`, `reports/summary.html`) is told so, once per file ("Not in /workspace/outputs/,
  so given to the user only if your answer names it: chart.png.").
- A command that names a path outside the working directory, from the root or the home
  folder, that is a file changed within the longest a command takes (one it may have
  written: `echo ... > /tmp/sales-report.html`), is told so, once per file, as the command
  named it ("Not in /workspace/outputs/, so not given to the user: /tmp/sales-report.html.").
  Nothing it does not name is looked at; a file it only reads that nothing changed lately, a
  folder, a path that is no file, and `/outputs`, `/skills`, `/files` and
  `/large_tool_results` (the run's own) are not named. A command that names no such path
  (`ls`, a calculation) is told nothing.
- A file in the kept folder past 50 MiB is told so, once ("Past the 50 MiB a file may
  be, so not given to the user: big.bin."), and is not among the files listed as the user's.
  A file the sandbox started with is not named, nor one already told of when it was written
  by its path.

It costs one listing in the sandbox after each command of the model's (and one before its
first), one more after a command that names a path outside the working directory, and one
after a file written into the kept folder.

**The run's data, the query and the sandbox.** A tool result too large to show whole is kept
by the run, as without a sandbox: the model is shown a preview with the result's file path and,
for rows, the table `query_result` reads them from, so a count, a sum, a filter, a ranking or a
join is one exact query. The sandbox gets the same file at that path before the next command.
A query's own result of more than one row is kept the same way and is a CSV file in the
sandbox, named in the query's answer: what code makes of it (a chart, a formatted workbook, a
script) starts from that file. Both tools' descriptions say which does what; the model chooses.
The same question gives the same figure with or without a sandbox.

Claude Code and Kimi Code work in a folder of their own on this machine (their `cwd`; given
none, their conversation's own: one per tenant, user and thread, among the runs' folders
(`LocalFolders`, under the system's temporary folder), labelled with the conversation's latest
run and when its turn began, and reaped once that run has ended and the conversation has been
idle 7 days (`IDLE_DAYS`, the days Claude Code keeps a transcript here) — never between the
turns of a live conversation, whose files outside `outputs/` its next turn works on; a turn
after that makes it again at the same path, in a new process that resumes the same session.
Nothing deletes a conversation's folder sooner: the harness has no call that deletes a
conversation. The folder has the runs' folders' disk budget (`Limits.workspace_mib`, 2,048 MiB):
measured as each turn ends, past it the turn fails with `DISK_BUDGET` and the folder is
cleared (the CLI's own commands are not measured as they run). Never this process's working directory, which every user's runs shared) — their
own shells, unsandboxed, as the service's user, unless the deployment says
`TRELLIS_HOST_EXECUTION=deny` ([governance.md](governance.md#commands-on-the-host)). Its
`outputs/` is the user's the same way (`sandbox.delivered`, one implementation): Claude is told
so after its system prompt, Kimi in a block before its prompt — "Files you write directly in
outputs/ of your working folder are given to the user. Write a file the user names, or gives a
path or folder for, exactly there (a bare name is in your working folder); use outputs/ for a
file you make to give the user that they named no place for." — the rule every shell is told
(`sandbox.GIVEN`); after a call of its own that left a file past 50 MiB in `outputs/`, or a
file beside `outputs/` — in the folder it works in (its conversation's, or a `cwd` of yours),
any file the turn made or changed there since it began (one look at the folder as the turn
begins and after each call, hidden folders left out, at most 5,000 files; runs that share a
`cwd` share what is seen there); anywhere,
the file its `Write`, `Edit` or `MultiEdit` wrote — Claude is told which and why, once each,
in its `PostToolUse` hook's context (`sandbox.folder_said`: Claude Code's own channel, its
tools as they are). Kimi Code's calls pass no seam the harness can answer after, so it is not
told: the run's end gives the file its answer names (below). A file the user names (`hello.txt`: the working
folder) is written where they said, as the SDK's own `Write` does without the harness, and is
not named; when the run succeeds each file
in that `outputs/`, at any depth, is kept, announced and served as above, then removed from the folder
(so a later run does not give it again); the rest of the folder is left alone. Runs that share a
working folder (a `cwd` you give, a sub-agent's given its parent's) share its `outputs/`, and
each file there reaches the user of exactly one of them, also when they end together: a run
moves a file out before it keeps it (one step of the file system's, so of two runs, in one
process or two, one has it), and one that is not kept goes back where it was. Which run: the
one whose calls name the file, while it is at work there in the same process (a run that ends
first leaves it to it); one no run's calls name, or several's do, the first to end. A sandboxed
Kimi run writes in its sandbox instead, and is told the same: the folder it works in is its
sandbox's working directory (a workspace of the isolation layer's takes that path; in another
sandbox, a plain `DockerSandbox` among them, the path is a link to the directory its commands
start in; a sandbox that cannot make it, a read-only root or a provider with no POSIX shell,
stops the run with a `ConfigurationError` naming the provider), whose `outputs/` is given to
the user when the run succeeds, whichever of Kimi's tools wrote it. Kimi's own `Read` finds a file on this machine before it reads it from the
sandbox (text that is not UTF-8 it reads on this machine), so it does not find one only the
sandbox has (Kimi's model reads it with `Bash`).

An OpenAI `SandboxAgent` works in a sandbox the SDK makes itself (its client's: Docker,
Unix-local, hosted), and its `outputs/` (in the run config's `cwd`, else the workspace's root),
at any depth, is the user's the same way. After each command of its `Shell` capability's
(`exec_command`, `write_stdin`) the harness reads the sandbox as it reads one of its own and
adds the same note to the command's result: a file left beside `outputs/`, or written by a path
the command names outside the workspace (`/tmp/report.html`). Its `Shell` capability's instructions end with "Files you write
directly in outputs/ of your working folder are given to the user.", as a library's shell is told. The SDK deletes
the sandbox it made for a run when the run ends or pauses (keeping its workspace in a snapshot
to resume from), so the files are read just before, at the session's pre-stop hook (the SDK's
own seam, where its `Memory` flushes); they are kept only when the run succeeds, once, with
what was written after a pause. A sandbox session the app keeps for its conversation
(`SandboxRunConfig(session=...)`, given per run) outlives the run: its `outputs/` are read when
the run succeeds and taken from it, so the next run does not give them again. A file past the
size kept, or one the sandbox cannot read, is left, said in a warning; the SDK still stops its
sandbox.

**A file the answer names reaches the user by itself.** When the run succeeds, each file it wrote
beside `outputs/`, in the place it works in, that its answer names is kept, announced and served
as a file of `outputs/` is (`sandbox.delivered`, one implementation for every adapter: its name
from its path, `reports/q3.html` as `reports-q3.html`; at most 50 MiB) — as a copy: the file stays
where it is.

- **What names a file.** The file's own name, whole and in any case (`q3.html`; not `3.html`, not
  `my-q3.html`), or the name of the folder it is directly in ("the reports folder"). At most 20
  files a place, those named by their own name first; the rest are said in the warning below. A
  file the answer does not name (a script the model wrote for itself) stays where it is, and
  nothing is said of it.
- **Which places.** The run's sandbox or folder, whichever provider's (Docker, the shared
  container, a service of yours); the folder Claude Code or Kimi Code works in; the sandbox the
  OpenAI Agents SDK makes for a `SandboxAgent`; the files of a Deep Agents graph's own state
  (`/reports/q3.html` on its default backend, which no command sees). Whichever tool of the
  framework's own wrote it, a sandboxed Kimi's `Bash` too, before a pause or after it.
- **Only what the run wrote.** In a sandbox, all but what it held before the run's first write
  there (`Journal.held`; a file its spec put there counts once its text is no longer the
  spec's; one its image or manifest put there never does). In a CLI's folder, what changed since
  the turn began — and in a `cwd` of yours, which other runs may write in meanwhile, only a file
  a call of this run's names too: a script that makes up its file's name there is warned of,
  not given. (Two runs that write one name at once in a folder they share share that file, as
  they share its `outputs/`.)
- **Never** a link, a file reached through one, a hidden folder's, one outside that place
  (`/tmp/x.html`, `~/Desktop/x.html`), or one on a disk or a store of yours a Deep Agents
  backend writes to.

What is not given is not silent. One past the size, with an unsafe name, or whose name another
file of the run's has with another text is left with a warning that says why (a copy of a file
already given is given once). Any other file the run wrote that the answer names is named in a
`sandbox` warning on the stream and in the run's log, "Written outside outputs/, so not given to
the user: /tmp/report.html.", so a chat shows it as written but not delivered. What no seam
sees is not known: a file a command of Claude Code's or Kimi Code's own `Bash` writes outside the
folder it works in; one a command builds the outside path of, never writing it out; past the
first 5,000 files of a folder. A `SandboxAgent` run that pauses for a question of the harness's
(not an approval) starts again in an empty sandbox: what it wrote before is gone, and said.

**A file the user names without a place is theirs too.** "Save it as `report.md`" is written
in the working folder, and the user of a chat cannot reach that folder — nor can the
conversation's next turn on another server, and a sandboxed run's folder goes with its
sandbox. So each file the framework's own file tools (`Write`, `Edit`, Claude's `MultiEdit`)
write directly in the folder it works in is kept in the file store as well: announced,
served, and told to the conversation's later turns, which read it back with `read_file`
([tools.md](tools.md#files-kept-for-the-user-read-back)).

- **A copy, in whichever store there is.** The file stays where the user said. It is kept in
  the bucket `TRELLIS_FILES_URL` names, or in this machine's store when it names none.
- **Once.** However often the run writes the file, it is kept and announced once: when the
  run succeeds. A run that pauses for a person keeps what it named so far before it pauses,
  by the server that has the file — the server that resumes it may be another — and does not
  keep it again at its end unless it was written again. A sandboxed run's file stays in its
  sandbox across a pause and is kept before the sandbox is deleted.
- **Only what the run's own calls wrote, as they left it.** Never what else the folder holds
  — a file that was there before, another run's — and not a file in a folder below. A folder
  on this machine may be one runs share, so the file is kept only if it still is what this
  run's call wrote: one another run wrote over since, or a link put in its place, is not
  given as this run's (a warning). A file a shell command makes for the user goes in
  `outputs/`, as above.
- **`outputs/` wins.** When `outputs/` holds a file of the same name, that one is kept, and
  the file beside it is not: one file, announced once.

## Automatic

**Its life is the run's.**

* **Made** at the run's first sandbox call — one, however many calls come at once — named
  `trellis-<run id>` (a run id no provider takes as a name: its digest) and labelled with the
  run, its tenant and its agent (`trellis.run_id`, `trellis.tenant`, `trellis.agent_id`).
  `create` adopts a sandbox of that name, so the attempt after a crash between making and
  recording it works in the same one.
* **Recorded** in the run's journal (`Journal.sandbox`) and saved as its progress as soon as it
  exists, before any call uses it. A sub-agent's run has its own.
* **Attached** by every later attempt — after a pause, after a crash, on another worker — never
  replaced blindly: one that is gone is made again from the snapshot of the run's last pause
  while no call has changed it since; otherwise every call says it is lost.
* **Snapshotted, then paused** when the run pauses for a person, as far as the provider can
  (Docker: a commit of its filesystem, its processes frozen); the snapshot is named in the
  journal saved with the pause; the first call that changes the sandbox after the resume
  forgets it.
* **Deleted** when the run ends, whichever way (success, error, time out, cancel — a queued or
  paused run cancelled included), with its snapshots and the anonymous volumes its image
  declares (Docker: `VOLUME`). A queued run that failed with an error
  agent-runs runs it again after keeps it: its next attempt goes on in it.
* **Reaped**: a process deletes, in the background, a tenant's sandboxes whose runs have ended
  — what a process that died before deleting its own left — when it first makes a sandbox for
  that tenant, then at most every 10 minutes (`REAP_SECONDS`).

The run's stream says so: a `sandbox` custom event with `action` `created`, `attached`,
`restored` or `paused` and the sandbox's name; a `warning` with code `sandbox` when it could
not be paused.

**Every call is a tool call** ([tools.md](tools.md#every-call)):

* *governed* — `sandbox_exec` and `sandbox_write` write (announced: `tool_notice`),
  `sandbox_read` reads; the catalog overrides it like any tool's: `risk: irreversible` on
  `sandbox_exec` asks a person before every command, an `approve_when` on its `command`
  argument before some ([governance.md](governance.md));
* *journaled* — a resumed run reads every command's recorded output and runs nothing again;
* *recorded* — the arguments and the output on the run's stream and in the memory service's
  tool records, as they are; the command's span masks credentials, and an `on_output` hook
  masks what a user sees ([hooks.md](hooks.md#mask-what-the-ui-sees));
* *bounded* — at most the source's `timeout` and what is left of the run's time; a command past
  it is **killed, with everything it started** (its process group), and the model reads
  `"sandbox_exec timed out after 120s; it may or may not have taken effect: check before
  calling it again"` ([unknown outcomes](reliability.md#unknown-outcomes));
* *retried* — a read after an error that may pass (the daemon unreachable), within its time; a
  write too (it is idempotent); a command never.

| What happened | What the next call finds |
|---|---|
| the run paused for a person, and is answered | the same sandbox, resumed |
| the worker died after the sandbox was made, before it was recorded | the same sandbox, adopted by name |
| the worker died while a command ran | the command's effect is unknown (`"sandbox_exec was interrupted by a crash; …"`); it is not run again |
| the worker died between calls | the same sandbox, attached; the calls made replay from the journal |
| the sandbox is gone, and nothing changed it since the run's last pause | the sandbox made again from that pause's snapshot |
| the sandbox is gone otherwise (or the deployment's provider changed) | `"<tool> failed: the sandbox trellis-… is gone"` on every call: the model, or a person, decides |

**Docker.** A container named after the run, kept alive doing nothing between commands, made
of the spec's image (pulled when the daemon lacks it); no network (`--network none`) unless the
spec says `open`; every capability dropped, no new privileges, at most 512 processes, the
spec's CPU and memory as its limits, an init process that reaps what a killed command leaves.
A command runs as `sh -c` in `/workspace`; its output is kept to its last 256 KiB per stream
(the rest cut, and said). A snapshot is a commit (`trellis-snapshot:<name>`, labelled with the
sandbox it was taken of: the filesystem, not the processes or memory); a pause is Docker's.

## Way 2: without a harness

The provider is a block of its own: make a sandbox, and govern its commands like any tool of
yours ([blocks/governance.md](blocks/governance.md)) — you own its life (delete it when your
run ends) and its replay (your framework's checkpoint).

```python
from trellis.harness.governance import Governance, governed
from trellis.harness.sandbox import DockerSandbox, SandboxRef, SandboxSpec

provider = DockerSandbox()
box = await provider.create(SandboxRef(provider="docker", id=f"mine-{run_id}"), SandboxSpec())


async def sandbox_exec(command: str) -> dict:
    return (await box.exec(command, timeout=60, env={"PIP_INDEX_URL": index})).model_dump()


run_code = governed(sandbox_exec, Governance.from_env(), side_effects="write", on_ask=ask_a_person)
...
await provider.delete(box.ref)
```

`env=` is per command (a short-lived credential goes there, never into the spec: a spec and a
ref travel in checkpoints and snapshots).

## On failure

* A command that fails says, beside its output, what the sandbox knows about why that the output
  does not (`hint`: a field of `sandbox_exec`'s result, the last line of `execute`'s output):
  killed (exit 137) or Python's `MemoryError` — the sandbox's memory limit it went past; Python's
  `ModuleNotFoundError` — whether the module can be installed there (no network, where the provider confines it: it
  cannot). Any
  other failure has no hint: its output says all there is.
* No Docker daemon reachable (`sandbox()` without a provider): the commands run in the run's
  own folder on this machine, with no isolation, said once in the log. Under
  `TRELLIS_HOST_EXECUTION=deny` each call is an error the model reads, saying so.
* A spec the provider cannot enforce — a list of hosts for Docker — is refused when the sandbox
  is made (`ConfigurationError`, the model reads it), never weakened.
* An image that cannot be pulled, a daemon that refuses: the call's error (`"Docker answered
  500: …"`; an error of the daemon itself may pass, and a read is retried).
* The sandbox lost (deleted, expired, on a daemon this worker cannot reach): `SandboxLost`, the
  call's error, on every call of the run — never a blank replacement.
* A snapshot or pause that fails: a warning; the run pauses all the same. A delete that fails:
  logged; the reaper deletes the sandbox later.
* A file larger than 256 KiB, or not a file: the read's error, saying how to read it in parts.

## Native sandboxes: theirs or ours

Prefer the framework's own sandbox on the OpenAI Agents SDK, Deep Agents and the Claude Agent
SDK: its tools are the ones the framework's model is built to use, and the harness adds no
shell or file tool of its own beside them. `sandbox()` is for `ReAct`, plain-function and
LangGraph agents, which have none, as their backend or tools. A framework's own tools
do not pass the harness's bridge: no catalog, journal, timeout, record or lifecycle of the
harness's, except where the framework asks permission or gives a seam for its tools (below:
an OpenAI `SandboxAgent`'s capability tools are governed there).

| Framework | Its own (in the installed package) | Under `h.wrap` |
|---|---|---|
| Deep Agents | a backend behind its file tools and `execute` (`create_deep_agent(backend=)`): `execute` runs commands when the backend implements `SandboxBackendProtocol` — `BaseSandbox` (`deepagents/backends/sandbox.py`: a subclass implements `execute` and `upload_files`), `LangSmithSandbox`, and `LocalShellBackend` (`deepagents/backends/local_shell.py`: the host's shell, with no isolation: refused at `h.wrap`, naming `sandbox()`) | the graph runs as it is; gate `execute` with `interrupt_on`, which the harness turns into an approval ([frameworks/deepagents.md](frameworks/deepagents.md)) |
| OpenAI Agents SDK | `SandboxAgent` (`agents/sandbox`) with capabilities `Filesystem`, `Shell` and `Compaction` by default, `Skills` and `Memory` on request; a session from `RunConfig(sandbox=SandboxRunConfig(client=...))`: `DockerSandboxClient`, `UnixLocalSandboxClient` (`agents/sandbox/sandboxes`: no OS isolation on Linux; `TRELLIS_HOST_EXECUTION=deny` refuses it at `h.wrap`), and hosted clients under `agents.extensions.sandbox` (E2B, Modal, Daytona, Runloop, Vercel, Blaxel, Cloudflare) | the SDK refuses a `SandboxAgent` without a `RunConfig(sandbox=...)` (`UserError`): give it as `framework_options={"run_config": ...}` (below), or run it with `Runner.run` yourself and plug the blocks in ([blocks/openai-agents.md](blocks/openai-agents.md)). Its capabilities' tools (`exec_command`, `write_stdin`, `view_image`, `apply_patch`, `load_skill`) are governed and recorded like the agent's own function tools; a live `SandboxRunConfig(session=...)` on `h.wrap` (one sandbox for every user) is refused: give it per run, one per conversation |
| Claude Agent SDK | the CLI's `Bash` and file tools (`ClaudeAgentOptions(tools=[...])`), confined by `ClaudeAgentOptions(sandbox=SandboxSettings(enabled=True, allowUnsandboxedCommands=False))` on the machine the CLI runs on (macOS and Linux; a `network` setting of its own; on Linux it needs bubblewrap and socat: without them those options have the CLI refuse to start, the run's error naming what is missing — the harness says Claude Code's `failIfUnavailable` for them unless you do, where the CLI's default runs every command unsandboxed, warning only on its stderr); unconfined, it runs as the service's user, unless `TRELLIS_HOST_EXECUTION=deny` refuses it | every built-in call goes through the harness's `PreToolUse` hook (hooks, governance by risk), then Claude Code's own check; what it asks about, the harness's `can_use_tool` answers (a read runs, any other asks a person) ([frameworks/claude-agent-sdk.md](frameworks/claude-agent-sdk.md)). With the sandbox on, a sandboxed `Bash` command runs unasked, announced and recorded — the CLI approves it itself (`autoAllowBashIfSandboxed`, true by default), and when it asks, the harness lets it through: a command in the sandbox is the deployment's, not the user's to answer ([governance.md](governance.md#who-decides-what)). A sandboxed command's connection to a host outside the sandbox's `network.allowedDomains` (`SandboxNetworkAccess`) is the network out: refused until the tool catalog allows it |

**Claude Code's sandbox on Ubuntu 24.04 and later.** Bubblewrap and socat are not always
enough: Ubuntu's AppArmor restricts unprivileged user namespaces
(`kernel.apparmor_restrict_unprivileged_userns=1`). Where it stops bubblewrap itself, the CLI
says `Ubuntu's AppArmor restriction on user namespaces stops bubblewrap here`, and a command
may fail with `bwrap: setting up uid map: Permission denied`. Where bubblewrap may make its
namespace but its children are denied capabilities (as Ubuntu's `bwrap-userns-restrict` AppArmor
profile does: its `unpriv_bwrap` profile denies every capability), the second user namespace
the CLI's seccomp helper makes inside it fails, and a sandboxed command ends with
`apply-seccomp: write /proc/self/setgroups (nested userns is capability-restricted; caller must
provide CAP_SYS_ADMIN): Permission denied`. Claude Code's
[sandboxing page](https://code.claude.com/docs/en/sandboxing) gives two ways to lift the
restriction: an AppArmor profile that lets `/usr/bin/bwrap` make user namespaces unconfined,
or `sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0` (for every program on the
machine, until it reboots). The sysctl alone does not lift a profile that denies bwrap's
children their capabilities. The harness's CI, until a user namespace can be made inside
bwrap's, loads that profile, then sets the sysctl, then unloads `bwrap-userns-restrict`, and
fails before the tests run when none was enough (`.github/actions/setup/action.yml`).

Use one: a framework's own sandbox for its own tools. Tools of `sandbox()` bound beside them
by hand would work in a second sandbox that shares no file with the first.

The frameworks' own shells on this machine — Claude Code's and Kimi Code's, Deep Agents'
`LocalShellBackend`, the `UnixLocalSandboxClient`, LangChain's `ShellToolMiddleware` on the
host — run as they do, without the harness's isolation; `TRELLIS_HOST_EXECUTION=deny` switches them off ([governance.md](governance.md#commands-on-the-host)).

A framework's own sandbox runs under `h.wrap` too: its configuration is the framework's run
options. An OpenAI `SandboxAgent` needs `RunConfig(sandbox=...)` on `Runner.run`, so give it as
`framework_options` on `h.wrap` — an object, kept in code and built again in every process
([openai-agents.md](frameworks/openai-agents.md#using-an-existing-openai-agents-project)):

```python
from agents import RunConfig
from agents.sandbox import SandboxAgent, SandboxRunConfig
from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

# on this machine with no isolation (TRELLIS_HOST_EXECUTION=deny refuses it): a Docker or a
# hosted client isolates it
box = RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient()))
agent = h.wrap(
    SandboxAgent(name="analyst", instructions="..."),
    id="analyst",
    framework_options={"run_config": box},
)
```

Claude's `sandbox=SandboxSettings(...)` is a `ClaudeAgentOptions` field: on the options you
wrap, or a run's own `framework_options={"sandbox": ...}`.

## Other providers: E2B, Daytona, Modal

*A design note: none of these providers is built.* Only Docker is implemented here: a hosted provider's client is a new dependency and needs an
account key, so none ships with this repository. One plugs in by implementing the interface —
nothing in the harness changes:

| Provider method | E2B | Daytona | Modal |
|---|---|---|---|
| `name` | `"e2b"` | `"daytona"` | `"modal"` |
| `create(ref, spec)`: idempotent by `ref.id` | `Sandbox.create(template, metadata=ref.labels, …)` after `list` with the run's metadata finds none | `create` with `ref.id` as name and the labels, or the existing one | `Sandbox.create(name=ref.id, …)` and `set_tags(ref.labels)` after `from_name` finds none |
| from `ref.snapshot` | `create` from the snapshot's id | `create` from the snapshot | `create(image=snapshot)` |
| `attach(ref)`: resume a paused one, `SandboxLost` when gone | `Sandbox.connect(id)` (it resumes a paused one) | `start` a stopped one | `from_name` |
| `delete(ref)`: and its snapshots | `kill`, then delete the snapshots | `delete` | `terminate` |
| `labelled(labels)` | `list` filtered by metadata | `list` by labels | `list(tags=…)` |
| `exec(command, timeout=, env=)` | `commands.run(cmd, timeout=, envs=)`; `commands.kill(pid)` when cancelled | `process.exec(cmd, timeout=, env=)` | `exec("sh", "-c", cmd, timeout=, env=)` |
| `read` / `write` | `files.read` / `files.write` | `fs.download_file` / `fs.upload_file` | `filesystem.read_bytes` / `write_bytes` |
| `SupportsPause` | `pause()` | `stop()` | — |
| `SupportsSnapshot` | `create_snapshot()` | experimental | `snapshot_filesystem()` |
| `network` hosts | `network={"allow_out": [...]}` | CIDRs only: refuse hosts | `outbound_domain_allowlist` |

Its `SandboxRef` holds the sandbox's id and the labels only; the key stays in the provider
object (from its own environment variable). [`examples/05_features/sandbox.py`](../examples/05_features/sandbox.py) has a provider of its own (a
temporary directory, with no isolation) that shows the whole interface working.

## Limits

* One sandbox per run (a workspace in the shared container, by default): a thread's next run
  gets a new one.
* Docker: one daemon — a run resumed by a worker that reaches another daemon finds its sandbox
  lost; a shared kernel — for code nobody reviewed, run the daemon with gVisor (`runsc`) or use
  a microVM provider; no list of reachable hosts; a snapshot keeps the filesystem, not the
  processes.
* The reaper runs where sandboxes are made (and by hand: `reap`); a sandbox whose run the store
  does not know — runs kept in a process that is gone, without `RUNS_URL` — is left alone.
  A paused sub-agent's run cancelled with its parent, or a paused run ended by agent-runs'
  ticker, has its sandbox reaped rather than deleted at once.
* Files are text to the tools (`sandbox_read`, `sandbox_write`); binary data moves with a
  command (`base64`).

## Run it

* [`examples/05_features/sandbox.py`](../examples/05_features/sandbox.py) — a `ReAct` analyst writing and running a
  script in its sandbox (Docker with `DOCKER_HOST`, else a provider of the example's own),
  then the provider governed without a harness (Way 2).
* Tests: `tests/integration/test_sandbox.py` (every adapter, calls at once, a pause, a lost
  sandbox, crashes, a timeout, governance, redaction, every ending, the reaper),
  `tests/unit/test_docker_sandbox.py` (the Engine API calls), and against the real daemon
  `tests/live/test_live_sandbox.py` and `tests/live/test_live_sandbox_data.py` (a data image,
  [`tests/live/sandbox-data`](../tests/live/sandbox-data/Dockerfile): code over a kept 50k-row
  result, an Excel workbook and a PNG chart, a missing module, two users at once).
