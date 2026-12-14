# Handoff: the Docker sandbox for many tenants

> **Changed on 2026-12-09, after this was written.** The host isolation layer is back to what
> `main` had before: the default shell is a plain folder of the run's own (`LocalFolders`), and
> the start-up trial, the refusal to start, the per-workspace maker locks, the orphan sweep
> (`ORPHANS`, `first_sweep`, `orphaned`), `tests/support/workspace_maker.py` and ADR 0010 were
> removed. Where a task below names one of these, it no longer exists: build that part for the
> Docker providers from scratch, or ask the owner first. The Docker sandbox, the per-run disk
> budget and `/outputs` in every provider are unchanged.

> **Status on 2026-12-14** is in section 0: which sandbox each framework uses today, what a live
> comparison of nine adapters showed, which tasks of section 7 exist, and what remains. Read it
> before section 7.

**One shared container by default, packages from a requirements file or wheel folder, cleanup, and files kept for later turns.**

## 0. Status on 2026-12-14

Each line says how it is known: **code** (read in the source), **live** (seen in a run on a real
small model, 2026-12-13 and 14), or **not tested**.

### The rule

Where a framework has its own sandbox, shell or file tools, the harness uses those and adds
none of its own beside them. `sandbox()` is for a framework that has none. The harness always
owns the boundary: which files reach the user (`outputs/`), kept results, runs, governance.
([sandbox.md](../../sandbox.md#native-sandboxes-theirs-or-ours) has the full table.)

### Which sandbox each framework uses

| Agent | Where its commands run | Whose shell | Known how |
|---|---|---|---|
| `ReAct` with no backend | the harness's sandbox (the run's own folder by default) | Deep Agents' `execute`, on the backend the harness gives it | live |
| `ReAct(backend=sandbox())` | that sandbox | Deep Agents' `execute` | live |
| A `create_deep_agent` graph of your own | the backend you gave; with one that runs no command, the harness turns `execute` on in its sandbox | Deep Agents' `execute` | live |
| A LangGraph graph, a plain function | the harness's sandbox | the harness's `sandbox_exec` (they have no shell) | live |
| OpenAI Agents SDK agent | the harness's sandbox | the SDK's own shell tool where the agent has one, else `sandbox_exec` | live |
| OpenAI `SandboxAgent` | the SDK's own sandbox (`RunConfig(sandbox=...)`: Docker or local) | the SDK's `exec_command` | live, Docker client |
| Claude Code | the machine the CLI runs on, in its conversation's folder | its own `Bash` and file tools | live |
| Claude Code with `SandboxSettings` | the same machine, `Bash` confined by the CLI | its own | code; **not tested** live |
| Kimi Code | the machine the CLI runs on | its own | live |
| Kimi Code, `kimi(sandbox=sandbox())` | shell and file writes in that sandbox; its reads look on the host | its own, routed over ACP | code; **not tested** live |

What was seen live on every one of the nine arms tested: a CSV, a workbook, a PDF and a chart
written to `outputs/` by a command were given to the user and fetched over AG-UI with the
same bytes; the next turn was told where they are kept. The files were made by a script the
test supplies: a PDF the model writes by itself is **not tested** (the default image has no
PDF library).

### What a sandbox does and does not give, today

- **The run's own folder (`LocalFolders`, the default with no Docker daemon) isolates nothing.**
  Live: a command's `find /` listed other runs' files under the machine's `/tmp`. It gives a
  working folder and `outputs/`, no wall.
- **A Docker container per run, and the shared container per tenant, isolate.** Code and the
  tests of section 4; **not tested** in the live comparison.
- **Claude Code and Kimi Code inherit the machine.** Whatever is installed there, they can run;
  `TRELLIS_HOST_EXECUTION=deny` refuses them at `h.wrap` unless their commands are confined.
  A Claude Code that must run in Docker or on another machine needs the CLI itself to run
  there: a design was written during the comparison (the CLI started inside the sandbox, its
  stream carried out); it is not in this repository and nothing of it is built.
- **Tenant and user isolation of the container sandboxes (walls W1 to W12) is deferred** by the
  owner (2026-12-13): section 7 part A is not started.

### What the comparison changed in the sandbox code

All on `main` or in the pull request that carries this note:

- One rule says which files the user is given, said once after the instructions, in no tool
  description; a file that will not be given (a sub-folder of `outputs/`, over 50 MiB) is said
  to the model (not to Kimi Code: it gives the harness no hook after a call).
- On a Deep Agents graph working in the harness's folder, `/outputs/` and the folder's own path
  are routes to that folder (`CodeBackend.routed`), so a file `write_file` makes is there for
  the next command; Deep Agents still keeps its own large results in the graph's state.
- A kept result and this chat's kept files are files in Claude Code's and Kimi Code's folder,
  and they are told to open them with their own tools; `read_file` on those two is described
  only for what their tools cannot open (an earlier run, other chats' files, a workbook as
  rows, a file that could not be placed).
- The harness keeps a tool result over 50,000 characters on Claude Code, the size at which the
  CLI (2.1.325) would save it to a file of its own that no harness reader opens.

### Section 7, task by task

Checked by searching the source for each task's names on 2026-12-14.

| Part | State |
|---|---|
| A (shared container, per-tenant share, caps) | not started: no `TRELLIS_SANDBOX_CONTAINERS`, no `UID_RANGE` |
| B (idle pools, sweeps, orphaned workspaces) | not started: no `sweep_pools` |
| P (image from a requirements file, wheels, installs in a run, private registry) | not started: no `TRELLIS_SANDBOX_IMAGE`, no `TRELLIS_SANDBOX_REQUIREMENTS` |
| F1 (earlier kept files in a later turn's sandbox) | built: `SandboxSource.with_files`, and the copies in a CLI's folder |
| F2 (kept files expire) | not started: no `TRELLIS_FILES_KEEP_DAYS` |
| Q (real-Docker tests in CI, a disk budget for a container per run) | not started |

### What remains, in the order it matters

1. **Isolation between tenants and users** (part A, then B): the owner's later decision. Until
   then a deployment that needs a wall uses a container per run (`sandbox(DockerSandbox())`).
2. **Libraries** (part P): today the only way is an image with them built in
   (`sandbox(image=...)`); the model is told the image's packages.
3. **Claude Code in a sandbox of the harness's**: write that design down here and build it, or decide that Claude
   Code's own `SandboxSettings` is the answer and add a comparison arm for it.
4. **A real remote sandbox** (E2B, Daytona, Modal, a provider of yours): the comparison's
   "remote" arms use a local-folder stand-in.
5. **Smaller gaps found live:** a failed run's `outputs/` are dropped and the user is not told;
   Kimi Code is not told when a file it wrote will not be given; `telemetry.SHELLS` does not
   list the `SandboxAgent`'s `exec_command`; a working folder lasts one turn on the framework
   arms and a conversation on the CLIs.

You are building new sandbox behaviour in the harness (Python package `trellis.harness`). This document is everything you need. Read sections 1 to 6 fully before you write code. Then build the tasks in section 7 one at a time, in the order given.

- **Facts** about existing code were checked against commit `c2bbd066` on 2026-12-08. `main` contains that commit. Line numbers drift. If a line does not match, search for the name.
- **New names** (settings, functions, constants) are proposals. Keep them unless one collides with an existing name.
- **Nothing in section 7 is built yet, and nothing in it has been run.** Where a step says "check that this works", the check is part of the task.
- Paths are short: `H` = `src/trellis/harness`, `S` = `src/trellis/harness/sandbox`, `T` = `tests`.

---

## 1. The goal

An agent's commands and files run inside a Docker container on the same machine as the harness. Many tenants and users share that machine. The finished work must give the owner these six things:

1. **One container by default.** All tenants and users run inside one long-lived container, kept apart inside it. A deployment can choose one container per tenant instead.
2. **No mixing.** A run can never read, change or see another run's files or processes, whichever tenant or user it belongs to.
3. **Packages without internet.** The deployment names a requirements file, a wheel folder or a ready-made image in the environment. The harness prepares the image. A run's container has no network.
4. **Packages added while running.** Editing the requirements file or adding a wheel takes effect without a restart. An agent can also install an approved package during its own run.
5. **Cleanup.** When a run ends, its files in the container are removed. Leftovers from crashes, idle containers and old images are removed too.
6. **Data kept for later.** Files a run makes for the user are saved to the configured store (GCS, S3, Azure or disk). A later turn of the same chat finds them again inside its sandbox.

## 2. The owner's decisions (fixed, do not reopen)

| # | Decision |
|---|---|
| D1 | The default is **one shared container for the whole deployment**, with tenants and users separated inside. One container per tenant is an option. One container per run stays available in code (`sandbox(DockerSandbox())`). |
| D2 | Packages are installed **when the image is prepared, never from the internet during a run**. A run's container keeps `network="none"`. |
| D3 | The **environment gives the deployment's default** (image, requirements file, wheel folder, container mode). **Code overrides it** (`sandbox(image=...)`). Order: code, then environment, then the built-in default image. |
| D4 | If both a ready-made image and a requirements file are set in the environment, **the image wins** and the log says so. |
| D5 | The harness **never picks up the application's own `requirements.txt`**. The sandbox's file is named explicitly. |
| D6 | **Nothing native is blocked.** Where a machine cannot do something, prefer a clear warning in the log. Refuse only for a wrong configuration (a missing file, an image that cannot be prepared, an image setting with no Docker daemon). |
| D7 | With a sandbox, deployments set `TRELLIS_HOST_EXECUTION=deny`. Without one, `allow`. What `deny` does today (`H/host.py`, `S/__init__.py:840-850`): `sandbox()` will not fall back to this machine's isolation layer, so it needs a Docker daemon or a provider given in code; and Claude Code is refused at `h.wrap` unless its own sandbox confines every command. |
| D8 | **No memory-service work. No change to `agent-contracts`. No paid model runs.** Tests use the scripted model and fakes only. |

## 3. Words used in this document

- **Pool**: a long-lived container that many runs share. Today its name is `trellis-pool-<digest>`.
- **Shared pool**: a pool that holds every tenant (new in this work). **Tenant pool**: a pool that holds one tenant (today's behaviour).
- **Layer**: the isolation layer, `S/isolation.py`. It gives each run its own system user (uid) and private folder inside a pool or on the host.
- **Workspace**: one run's private folder inside a pool, mode 0700, owned by the run's uid.
- **Registry**: the layer's own bookkeeping folder in a pool, `<root>/.trellis` (uids, labels, claims). Root's alone.
- **Card**: the short text that tells the model which Python version and packages the sandbox has.
- **Reaper**: the code that removes what ended runs left behind (`reap`, `S/__init__.py:1174`).
- **Kept file**: a file saved to the file store for the user. Files a run writes directly in `outputs/` are kept when the run succeeds.
- **Maker**: the harness process that made a workspace (ADR 0010).
- **Wall**: one of the isolation rules in section 5. Every task must leave every wall standing.

## 4. What already exists

Read these before you build. Each row is working code.

| Capability | Where | Proving test |
|---|---|---|
| `sandbox()` gives a `SandboxSource`. With no provider it uses a pool when Docker answers, else the host layer the deployment installed, else the run's own folder with no isolation. | `S/__init__.py:621` `sandbox`, `:640` `default_provider`, `:382` `provider_for` | `T/integration/test_shared_sandbox.py:254` |
| One pool **per tenant** (plus image, network, CPU, memory). | `S/shared.py:139` `pool_of`, `:157` `create` | `test_shared_sandbox.py:63` |
| The layer keeps tenants apart inside one root: a base folder and a block of 1,000 uids per tenant, claimed in the registry, never two tenants the same block. It keeps runs apart: a uid and a 0700 workspace per run, a process and mount namespace per command, every filesystem read-only except the workspace. | `S/isolation.py:1-40` (module docstring), `:495` `Isolation.open(tenant, name, labels, *, maker="")`, `:186-233` `OPEN` (the script that claims a tenant's block and a run's uid) | `T/integration/test_isolation.py:108`, `:121`, `:139`, `:203` |
| Limits per command: 120 s CPU, 2,048 MiB of address space per process, 256 processes per run, 1,024 MiB per file, 2,048 MiB of disk per workspace. | `S/isolation.py:373` `Limits`; the disk check is `base.within_budget` (`S/base.py:315`) calling `Workspace.over_budget` | `test_isolation.py:253`, `:1001` |
| A command's environment holds only `PATH`, `HOME`, `TMPDIR`, `LANG`, `USER` and what the caller passes. Never the service's environment. | `S/isolation.py:562` `launch`, `:361` (`env -i`) | `test_isolation.py` |
| Network is off by default. | `S/base.py:95` `SandboxSpec` (`network = "none"`) | `test_isolation.py:182` |
| **A gap to know.** Inside a pool, every command shares the container's one network namespace (its loopback and abstract sockets), because the pool's layer is built with `network="open"`. On every layer, commands also share System V IPC. Each command has only a process and a mount namespace of its own. Today this crosses users of one tenant. A1 closes it for shared pools. | `S/isolation.py:629-631` (`staged`), `S/shared.py:146-155`, `:219` | none |
| No host folder, named volume or Docker socket is mounted into a container. Only the anonymous volumes an image itself declares, removed with the container. | `S/docker.py:197` `_config`, `:156` `delete` | read the code: nothing sets `Binds` or `Mounts` |
| A pool's CPU and memory (`SandboxSpec(cpu=, memory=)`) are for **everything in the pool together**. With none set, the pool has no cap. When the kernel must kill for memory, each command is marked to go first (`oom_score_adj` 1000). | `S/docker.py:197-203`, `S/isolation.py:357`, `docs/sandbox.md` ("The tenant's container") | none |
| A run's end (success, failure, timeout, cancel) deletes its workspace, after its `outputs/` files are delivered. | `S/__init__.py:1145` `ended`, `:912` `delivered`; call sites `H/pipeline.py:383`, `:1240`, `:1457`, `:1464` | `test_shared_sandbox.py:113` |
| The reaper removes sandboxes of runs the run store marks final. For Docker it looks only at the tenant of the run that triggers it. The host layer also sweeps every tenant once per process, and removes workspaces whose maker is proven dead. | `S/__init__.py:1174` `reap`, `:466` `_reaping`; `S/isolation.py:969` `first_sweep`, `:962` `orphaned`, `:284` `ORPHANS` | `T/integration/test_sandbox.py:584` |
| Kept files go to `<tenant>/<user>/<conversation>/<run>/<name>` in the file store, each with a record (`saved_at`, the run, how it was made). Only that user can fetch them. | `H/files.py:166` `FileStore`, `H/runtime.py:1059` `save_file` | `T/integration/test_users_apart.py:110`, `T/integration/test_files.py` |
| A later run is told about earlier kept files and reads them with host-side tools at `/files/<run>/<name>`. | `H/tools/stored.py:35` `PREFIX`, `:138` `kept`, `:174` `note` | `T/integration/test_stored_files.py` |
| Kept tool results of earlier turns are written into the next turn's fresh sandbox. | `S/__init__.py:427` `with_results` | `test_shared_sandbox.py:230` |
| The image is pulled automatically when missing. No registry login is sent. | `S/docker.py:395` `_pulled` (called only from `DockerSandbox.create` on a 404) | none for login |
| The card is probed once per source in a throwaway container of its own. | `S/__init__.py:331` `card`, `:344` `_probed`, `:158` `PROBE`, `:1090` `card_of` | existing card tests |
| A snapshot and pause for a per-run container. Its snapshot image is deleted with the container. Pools have neither. | `S/docker.py:184` `pause`, `:190` `snapshot`, `:156` `delete`; `S/__init__.py:1115` `paused` | `T/support/sandbox.py` `PausingSandboxes` tests |

**What does not exist yet** (this is your work):

- one shared pool for all tenants;
- any way for the environment to configure a sandbox (today `sandbox()` reads no settings);
- any limit per tenant inside a pool;
- removal of idle pools;
- a sweep of every tenant's leftovers for Docker, and removal of workspaces no run store knows;
- image preparation from a requirements file;
- installs during a run;
- registry login;
- restoring kept files into a later sandbox;
- retention for kept files.

## 5. The walls (security rules that must always hold)

Every task must keep all of these true. Each new mode needs a test for each wall it touches. A change that breaks a wall is wrong even if every other test passes.

| Wall | Rule | How it is tested |
|---|---|---|
| W1 | A run's command cannot read, list or write another run's workspace. This holds for any two runs: same user, different users, different tenants. | From run A, `cat`, `ls` and a write into run B's workspace each fail with `Permission denied`. |
| W2 | A run's command cannot see or signal another run's processes. | From run A, `ps` shows only its own processes, and `kill` of B's pid fails. |
| W3 | Two tenants never get the same uid or base folder in a pool. In tenant mode they also never share a container. | Create runs for two tenants and compare uids, folders and container names. |
| W4 | No secret reaches a command or an image: not the service's environment, not `PIP_INDEX_URL` (it can hold a password), not registry credentials. | Run `env` inside a command and check the list. Check a prepared image's config, and the requests that made it, for the secret's value. |
| W5 | Network is off unless the spec opens it. | A command that connects to any address fails. |
| W6 | Nothing from the machine is mounted into a container. No bind, no named volume, no Docker socket. | The create request's `HostConfig` has no `Binds` and no `Mounts`. |
| W7 | Every filesystem except the workspace is read-only to a command. One run can never change the packages another run sees. | Run A installs a package. Run B's `import` of it fails. A write into the wheel folder fails. |
| W8 | A kept file is served and restored only for its own tenant, user and conversation. | Another user's request gets 404. Another conversation's sandbox does not contain the file. |
| W9 | Cleanup deletes only on proof. Never a live run's workspace, never a paused run's snapshot, never another process's work in progress. | Each cleanup test has a "nothing else was removed" assertion. |
| W10 | A runaway command is stopped by its limit and the other runs go on. | Existing limit tests, repeated in shared mode with two tenants. |
| W11 | Every command is in the audit log with tenant and run. | The `trellis.sandbox.audit` logger gets one record per command. |
| W12 | In a shared pool, no command can reach another run's command: not over loopback, not over an abstract socket, not over System V IPC. | Run A listens on `127.0.0.1` and on an abstract socket, and makes a world-readable System V segment. Run B, started while A runs, can reach none of them. |

## 6. How to work in this repo

**Base.** Build on `main`. It contains commit `c2bbd066`, which holds ADR 0010 and the pools this work extends. If `git merge-base --is-ancestor c2bbd066 origin/main` fails for you, stop and ask the owner.

**One task, one commit.** Write the failing test first, see it fail, then write the code. Use the repo's commit style (see `git log --oneline`), for example `feat(sandbox): one pool for every tenant by default`.

**Checks to run before each commit** (all must pass):

| Command | What it checks |
|---|---|
| `make lint` | ruff check and format |
| `make typecheck` | pyright, 0 errors |
| `make test` | unit and integration tests, **100% line and branch coverage** of `trellis.harness` |
| `make docs-check` | doc links, anchors and code snippets |
| `.venv/bin/python -m pytest -q -m live tests/live/<file>` | one live file against real Docker (not part of `make test`) |

On a small machine, run the shards instead of `make test`: `make test-shard SHARD=1/6` through `6/6`, then `make coverage-gate`.

**Things that will trip you:**

- **Size budgets.** The code was at or just under several of these when this was written. Keep new functions small, put imports at module top, and put new code in new modules (`S/image.py`, `S/sweep.py`). Never raise a number.
  - `T/unit/test_complexity_budget.py`: `MAX_COMPLEXITY = 34`, `MAX_FUNCTION_LINES = 198`, `MAX_OVER_15 = 62`, `MAX_MEAN_COMPLEXITY = 4.125`.
  - `T/unit/test_import_budget.py`: `MAX_MUTUAL_PAIRS = 8`, `MAX_IMPORTS_IN_FUNCTIONS = 140`.
  - `T/unit/test_duplication_budget.py`: `MAX_DUPLICATE_BLOCKS = 34`.
- **100% coverage** means every new branch needs a test.
- **Adding an environment setting needs edits in several places.** Section 8 lists them, with one trap.
- **Tests that use the real layer need root.** `root_helper()` (`T/support/isolation.py:20`) skips them without root or password-less `sudo`. A skipped test proves nothing, so run them as root.
- **Tests never reach a real external host** and never use a real model. Use `ScriptedChatModel` (`T/support/chat_model.py:36`) and the fakes below.
- **Never weaken, skip or delete an existing test to get green.** If a test's expectation is now wrong because of a decision in section 2, rewrite it to the new behaviour and say so in the commit message.
- **Never print a whole environment, a process list with arguments, or git config.** They can hold keys.
- **The scripts in `S/isolation.py` (`OPEN`, `ATTACH`, `RELEASE`, `ORPHANS`, `STAGE`) are the walls.** Add new scripts beside them. Leave these five as they are.

**Test helpers you will use:**

| Helper | Where | What it gives, and its traps |
|---|---|---|
| `LocalEngine` | `T/support/local_engine.py:37` | A fake Docker Engine API whose `exec` runs commands for real as root **on this machine**. Routes: container create, list, inspect, start, delete, archive PUT, exec; `GET /images/json` (always empty). Traps: every "container" is this one machine with one root, so two pools share one registry; it ignores `HostConfig`; it only runs execs made as `User: "0:0"` (the layer's), so `Container.exec` fails against it; any other route raises `AssertionError`; no `Created` field. |
| `FakeDocker` | `T/support/docker.py:41` | A scripted fake (commands are scripted, not run). Routes: container create, list, inspect, start, pause, unpause, delete, archive PUT and GET, exec, pull, images list by label, image delete, commit. Traps: `_commit` asserts the repo is `trellis-snapshot`; `_has` matches only `key=value` label filters, never a bare key; `_start_exec` assumes the per-run command layout; no image inspect; it keeps no request headers; no `Created` field. |
| `FakeSandboxes`, `PausingSandboxes` | `T/support/sandbox.py:54`, `:128` | In-memory providers. |
| Fixtures `helper`, `root`, `engine`, `provider` | `T/integration/test_shared_sandbox.py:36-54` | The standard setup for a pool against `LocalEngine`. Copy this pattern. |
| `harness`, `memory_harness` | `T/conftest.py:263`, `:275` | A harness for tests. |
| `arm(agent, tools)` | `T/support/arm.py:46` | Gives an agent tools in a test. |
| `tests/support/workspace_maker.py` | `main` at `:14` | A helper process that makes a workspace and then lives or dies: for maker tests. |
| `memory://` and the classes `SigningMemory`, `KeylessMemory` | `T/integration/test_files.py:32`, `:46` | In-memory file stores. |

Extend a fake by **adding** to it. Never change what existing tests rely on.

Live files: `T/live/test_live_shared_sandbox.py` (pools on real Docker), `T/live/test_live_sandbox.py` (a container per run), `T/live/test_live_sandbox_arms.py` (adapters).

Test names are full English sentences, as in the existing files: `test_two_tenants_never_share_a_container_and_a_tenants_runs_share_its_own`. Tests are plain `async def` (pytest runs them automatically).

---

## 7. The tasks, in build order

Eighteen tasks in five parts. Each has: **Why**, **Read first**, **Build**, **Tests**, **Done when**. Finish one before starting the next.

### Part A: container modes

#### A1. Shared mode in the provider

**Why.** Decision D1. This task adds the mode to `SharedDockerSandbox` behind a keyword. The default stays as today until A2, so existing tests stay green.

**What changes for safety.** Today a separate container is the first wall between tenants and the layer is the second. In a shared pool the layer is the only wall between tenants. So this task also closes the layer's known gap (W12) before the mode can become the default.

**Read first.** `S/shared.py` (all of it). `S/isolation.py:186-233` (`OPEN`: one registry gives each tenant its own block). `S/isolation.py:789` `HostSandbox`, which already holds many tenants in one root: it is your model.

**Uid ranges (decided).** Process limits are counted per uid across the machine, so no two pools may use the same uids.

- Used today: tenant pools and the host layer use `1_000_000_000` to `2_000_000_000` (`UID_BASE`, `TENANTS`, `TENANT_UIDS`, `S/isolation.py:87-89`; the host layer's trial uid is `2_000_000_000`).
- Shared pools use the span below it: `200_000_000` up to `1_000_000_000`. That is 8 ranges of 100,000 tenants each, all under 2^31.

**Build.**

1. Constants in `S/shared.py`:
   `UID_RANGE: Final = "trellis.uid_range"`, `SHARED: Final = "*"`, `SHARED_UID_BASE: Final = 200_000_000`, `SHARED_TENANTS: Final = 100_000`, `SHARED_RANGES: Final = 8`, `SHARED_PIDS: Final = 32_768`.
2. `SharedDockerSandbox.__init__` takes `containers: Literal["shared", "tenant"] = "tenant"`.
3. `pool_of(tenant, spec)`: in shared mode, when `spec.network == "none"`, the name is `trellis-shared-<stable_id of image, network, cpu, memory>` (no tenant) and the labels are `{POOL: SHARED}`. Otherwise it is unchanged.
4. A shared pool is a shared pool **because its container has the `UID_RANGE` label**, never because of the current mode. Getting its range, each time a workspace is created (no cache):
   1. `GET /containers/<name>/json`. On 200, read `Config.Labels[UID_RANGE]`, use it, and go on to the existing `self.pools.create` call (it also starts a stopped pool).
   2. On 404, list every container that has the `UID_RANGE` label (`all=true`, a bare-key label filter, as `_present` builds at `S/shared.py:224`). Start at `int(stable_id(name), 16) % SHARED_RANGES` and take the first number no container holds, going up and wrapping round.
   3. If all 8 are held, first delete every shared pool that holds no workspace, however young (the layer's `listed()`, filtered on `POOL_OF`), and look once more. Eight quick edits of a requirements file must not fail users' runs. If all 8 are still held, raise `ConfigurationError` saying at most 8 shared sandbox containers fit on one machine.
   4. Create the pool through `self.pools.create` with labels `{POOL: SHARED, UID_RANGE: "<n>"}`.
   5. Inspect again and use the label the container really has. Another process may have made it first with another number.
   6. If a second container now holds the same number, log a warning naming both. Delete nothing. (Two processes made two different shared pools in the same instant. The ADR records this.)
5. `isolation(pool)`: when `UID_RANGE` is in `pool.labels`, build the layer with `tenants=SHARED_TENANTS` and `uid_base=SHARED_UID_BASE + n * SHARED_TENANTS * TENANT_UIDS`. Otherwise unchanged.
6. `create`: keep the call `layer.open(tenant, ref.id, labels)`. The layer's registry gives each tenant its own block. In a shared pool, add `UID_RANGE` to the workspace's labels next to `POOL_OF`.
7. `_pool(ref)`: when the workspace's labels have `UID_RANGE`, rebuild the pool ref with `{POOL: SHARED, UID_RANGE: ...}`. Otherwise unchanged. So a workspace made in one mode is attached and deleted correctly after the mode changes.
8. `labelled(labels)`: list every container that has the `POOL` label. When a tenant is asked for, keep the containers whose `POOL` is that tenant **or** that have `UID_RANGE`. Copy `UID_RANGE` into the pool ref. The workspace filter (`{**labels, POOL_OF: pool.id}`) stays and does the real filtering.
9. `_Pools._config` (`S/shared.py:72`): `PidsLimit` is `SHARED_PIDS` when the ref has `UID_RANGE`.
10. **A network namespace per command (W12).** For a shared pool, build the layer (`isolation`) and each workspace (`_box`) with `network="none"`, not `"open"`. `Isolation.staged` then adds `--net`, as the host layer does today.
    - **Check that this works** on real Docker: `unshare --net` inside the pool container.
    - What this costs: a command in a shared pool has no usable loopback (`127.0.0.1` is down in a new network namespace), as on the host layer today. Say so in `docs/sandbox.md`. Section 10 lists it for the owner.
11. **An IPC namespace per command (W12).** Add `--ipc` to the `unshare` line in `Isolation.staged` (`S/isolation.py:631`), for every layer. This is the one change to how a command is started. Run the whole host-layer suite (`T/integration/test_isolation.py`) after it.

**Tests** (`T/integration/test_shared_sandbox.py`, `LocalEngine`, `SharedDockerSandbox(root=root, containers="shared")`):

- `test_a_command_cannot_reach_another_tenants_listener_over_loopback_or_an_abstract_socket` (W12)
- `test_a_command_cannot_read_another_runs_system_v_segment` (W12; also once on the host layer)
- `test_with_every_range_held_an_empty_shared_container_makes_room_and_the_run_goes_on`

- `test_in_shared_mode_every_tenant_works_in_one_container_each_run_in_a_workspace_of_its_own`
- `test_two_tenants_in_one_container_never_get_the_same_uid_or_folder` (W3)
- `test_a_run_of_one_tenant_cannot_read_list_or_write_another_tenants_workspace_in_the_same_container` (W1)
- `test_a_run_cannot_see_or_signal_another_tenants_processes_in_the_same_container` (W2)
- `test_one_tenants_runaway_command_is_stopped_and_another_tenants_command_runs` (W10)
- `test_two_shared_containers_and_a_tenants_own_never_share_a_uid`
- `test_a_ninth_shared_container_is_refused_when_all_eight_hold_a_workspace_and_the_error_says_why`
- `test_a_workspace_made_in_one_mode_is_attached_and_deleted_by_a_provider_in_the_other`
- `test_a_tenants_listing_holds_its_own_workspaces_only_and_a_listing_of_all_holds_every_tenants`
- Run the existing boundary tests for W4, W5, W7 and W11 in shared mode too (parametrize over the mode).

**Done when.** All of the above pass, and every existing test in `test_shared_sandbox.py` still passes unchanged.

#### A2. The setting, and shared as the default

**Why.** D1 and D3. Today `sandbox()` reads no settings. This task gives a `SandboxSource` the deployment's settings and makes shared the default.

**Read first.** `S/__init__.py:263-420` (`SandboxSource`), `:636-660` (`default_provider`), `:846` (`_host_denied`, which shows how settings are reached from a run: `runtime.agent.harness.settings`).

**Build.**

1. Add the setting `TRELLIS_SANDBOX_CONTAINERS` (section 8).
2. `SandboxSource` gets `settings: Settings | None = None`. The first line of `_opened(runtime)` sets it from `runtime.agent.harness.settings`. A small method `deployment()` returns `self.settings or Settings.from_env()`. (The card can be probed before any run exists. Then the environment is all there is.)
3. `default_provider(image=None, containers="shared")` passes `containers` to `SharedDockerSandbox`.
4. `provider_for()`: a provider the caller gave is used as given. Otherwise the default provider is chosen for `self.deployment().sandbox_containers`, remembered together with that mode, and chosen again only if the mode differs from the remembered one.
5. Tests that assert "one container per tenant" as the default now run in mode `tenant`, and gain a twin for the default. This includes `test_shared_sandbox.py:254` and `T/live/test_live_shared_sandbox.py` (its docstring says two tenants get containers of their own). Say so in the commit message.

**Tests.**

- `test_with_no_setting_a_sandbox_works_in_the_shared_container`
- `test_the_tenant_setting_gives_each_tenant_a_container_of_its_own`
- `test_a_harness_given_its_own_settings_decides_the_mode_whatever_the_environment_says`
- `test_a_provider_given_in_code_is_used_as_given`
- Live, in `T/live/test_live_shared_sandbox.py`: two tenants on real Docker in one container, W1, W2 and W12 hold, and exactly one pool container exists.

**Done when.** All pass, and `T/unit/test_settings.py` and `T/unit/test_docs.py` pass with the new setting.

#### A3. An opened network never crosses tenants

**Why.** With `network="open"` a pool is on Docker's bridge network and its commands share one network. In a shared pool, tenants could reach each other's local ports.

**Build.** Nothing new in code if A1 step 3 is right: a spec with `network="open"` gets a tenant pool in either mode. Add the test and the documentation: runs of the same tenant still share that network.

**Tests.** `test_an_open_network_gives_a_tenant_a_container_of_its_own_even_in_shared_mode`.

**Done when.** The test passes and `docs/sandbox.md` states the limit.

#### A4. A fair share of commands per tenant

**Why.** In one pool, one tenant's heavy jobs can crowd out every tenant.

**Build.** In `SharedDockerSandbox`, limit how many commands one tenant runs at the same time in this process: `TENANT_COMMANDS: Final = 8`. Keep one `asyncio.Semaphore` per tenant. The workspace the provider returns (`_box`, `S/shared.py:219`) takes the tenant's semaphore around `exec`. A command over the limit waits. It is never refused. The wait counts toward the call's timeout. Say in the docstring what this does not do: it is per harness process, and it does not divide memory between tenants.

**Tests.** `test_a_tenants_command_past_its_share_waits_while_another_tenants_runs_at_once` (inject a small limit), `test_a_command_that_waits_past_its_timeout_times_out`.

**Done when.** Both pass.

#### A5. A memory and CPU cap for the pool, from the environment

**Why.** One container for everyone is only safe for the machine if it has a cap. Today a pool has none unless code passes `SandboxSpec(memory=, cpu=)`.

**Build.**

1. Add the settings `TRELLIS_SANDBOX_MEMORY_MIB` and `TRELLIS_SANDBOX_CPUS` (section 8).
2. Add `async def made_of(self, runtime: Runtime | None = None) -> SandboxSpec` to `SandboxSource`: the spec a new sandbox is made from. It is the code's spec, completed from `self.deployment()`. In this task it fills `memory` and `cpu` when the spec has none **and** the provider is a `SharedDockerSandbox`. (P1 extends it with the image.)
3. Use it wherever a sandbox is created: `_opened` (`S/__init__.py:404`, passing the runtime) and `_probed` (`:344`, passing none).
4. Document in `docs/sandbox.md`: the cap is for everything in the pool together. Past it, the kernel kills the largest process in the pool, which is normally the runaway one. A share of memory per tenant is not enforced (section 12).

**Tests.** `test_the_environments_memory_and_cpu_cap_the_pool`, `test_a_spec_in_code_wins_over_the_environments_cap`, `test_with_no_cap_set_the_pool_has_none`, `test_the_cap_is_not_given_to_a_container_of_a_runs_own`. Assert on the create request's `HostConfig` (`Memory`, `NanoCpus`). Extend a fake to keep the request if it does not.

**Done when.** All pass.

### Part B: cleanup

#### B1. Idle pools are removed

**Why.** Nothing deletes a pool today. A pool made for an old image, an old cap or the other mode stays forever and holds a uid range.

**Build.**

1. `POOL_IDLE_SECONDS: Final = 3600.0` in `S/shared.py`.
2. `async def sweep_pools(self) -> list[str]` on `SharedDockerSandbox`. For each container with the `POOL` label (build each pool's ref as `labelled` does, with its `UID_RANGE`):
   - **Busy** means the layer's `listed()` (`S/isolation.py:528`) has a workspace whose `POOL_OF` is this pool's name. (Filter on `POOL_OF`, as `labelled` does.)
   - **Idle for** is the age of the registry's workspace folder, read in one root command through the layer's runner (`Isolation.used`, `S/isolation.py:545`, shows the pattern): the container's `date +%s` minus `stat -c %Y <root>/.trellis/ws`. That folder's time changes whenever a workspace is made or removed, so this is true across processes.
   - A pool with no registry yet has never held a workspace. Count its idle time from when this process first saw it (monotonic clock, injectable).
3. Delete a pool when it is not busy and idle for at least `POOL_IDLE_SECONDS`. Check busy again as the last step before the delete call.
4. Call the sweep from the background work that `_reaping` submits (`S/__init__.py:476-481`), after `reap`, when the provider has `sweep_pools`.
5. In `create`, when `layer.open` raises `SandboxLost` because the pool was removed between the two calls, make the pool again and retry once.
6. State the remaining gap in the docstring: a run that opens a workspace in the instant between the last check and the delete loses that workspace, and its next command fails with "the sandbox is gone".

**Tests.** `test_a_container_idle_for_the_set_time_is_removed`, `test_a_container_with_a_workspace_is_kept_however_old`, `test_a_container_used_within_the_set_time_is_kept`, `test_a_run_whose_container_was_just_removed_gets_a_new_one`. For age, set the folder's time back (through the root helper) instead of waiting.

**Done when.** All pass with no real waiting.

#### B2. Every tenant's leftovers are swept once per process

**Why.** For Docker the reaper looks only at the tenant of the run that triggers it. After a restart, another tenant's leftovers wait until that tenant runs again. Probe containers and snapshot images of a crashed process are never looked at.

There is **no startup hook** to use: `Harness.__aenter__` (`H/harness.py:535`) is a bare `return self`, agents are wrapped after it, and the worker never enters the harness. So the sweep runs at the first sandbox a process opens.

**Build.**

1. Give `SharedDockerSandbox` and `DockerSandbox` a `first_sweep()` like `HostSandbox.first_sweep` (`S/isolation.py:969-974`). In `_reaping` (`S/__init__.py:466`), replace the `isinstance(provider, HostSandbox)` test with "the provider has `first_sweep`". The first reap of a process then calls `reap(provider, runs, tenant=None)`, which already covers every tenant (`test_shared_sandbox.py:87` shows `labelled({})` listing them all).
2. In the same first sweep, put the rest in a new module `S/sweep.py`:
   - **Probe containers.** List containers with the `PROBE_LABEL` label (bare-key filter). Delete those whose `Created` is more than `PROBE_STALE_SECONDS: Final = 600.0` old. A probe lives under a minute (`PROBE_SECONDS`).
   - **Snapshot images.** List images with the `SNAPSHOT` label (`"trellis.snapshot_of"`). Each carries `trellis.run_id` and `trellis.tenant` (`S/docker.py:190-195`). Delete an image only when the run store marks that run final. An unknown or unfinished run's snapshot stays: a paused run needs it.
3. End the sweep with one log line: how many were removed, and how many sandboxes no store knows were left.

**Tests.**

- `test_the_first_sandbox_of_a_process_removes_what_ended_runs_of_every_tenant_left_and_nothing_else` (`LocalEngine`)
- `test_later_reaps_look_at_the_runs_own_tenant_only`
- `test_a_stale_probe_container_is_removed_and_a_fresh_one_kept` (`FakeDocker`, extended with `Created` and bare-key filters)
- `test_a_paused_runs_snapshot_is_kept_and_an_ended_runs_is_removed` (W9)

**Done when.** All pass, and a sweep with nothing to remove makes one listing call per kind (containers, probes, images).

#### B3. A workspace no store knows is removed once its maker is proven dead

**Why.** Without a runs service, the run store lives in the harness process. After a crash no store knows the runs that were in flight, so their workspaces stay in the pool forever and the pool never goes idle. The host layer solves this with proof (ADR 0010, decision 3): each process holds a lock for its life, and a free lock proves the process dead.

That proof does not carry into a pool as it is. The host layer's lock file lives under the layer's root (`S/isolation.py:976-995`, `:1046`), and a pool's root is inside the container, where the harness cannot hold a lock.

**The design (decided).** The harness holds its lock on its own machine. The sweep tests the lock on its own machine. The removal happens in the container, and only if the workspace still names the same maker.

**This is the hardest task in part B. Do it last in part B.**

**Read first.** `docs/adr/0010-host-shell-isolated-or-refused.md` (decision 3). `S/isolation.py:263-312` (`LIST`, `ORPHANS`), `:95-97` (`MAKERS`, `MAKER`), `:962-995` (`orphaned`, `maker`), `:1031-1082` (`_Held`, `_hold`, `_forget_makers`).

**Build.**

1. **Hold a lock.** `SharedDockerSandbox` gets `async def maker(self) -> str`, modelled on `HostSandbox.maker`. The folder is `makers=` (a new keyword), default `/var/tmp/trellis-makers-<the service's uid>`, made 0700. Reuse `_hold` for the lock (its first argument is only a cache key). The maker's name has today's form, `<uid>/<32 hex>`.
   - Trust the folder only when it is a real directory (not a link) owned by the service's uid with no access for others. Otherwise hold nothing.
   - Where nothing can be held (no `fcntl`, no such folder, not trusted), return `""` and log once, as the host layer does. Such workspaces are never taken for orphans.
2. **Record it.** `create` passes `maker=await self.maker()` to `layer.open`. `attach` passes it to `layer.attach`. Both parameters exist already.
3. **Two new scripts in `S/isolation.py`**, beside the existing ones, each with a method on `Isolation`:
   - `MAKERS_OF` and `makers_of() -> dict[str, str]`: every workspace's name and maker. Model it on `LIST`.
   - `RELEASE_IF` and `release_if(name, maker) -> bool`: release the workspace exactly as `ORPHANS` does (same `.claim` lock, same steps), but instead of testing a lock file, compare the workspace's `maker` file with the name given. If it differs, do nothing. This closes the race with a process that attached the workspace a moment ago.
4. **Prove and remove.** `SharedDockerSandbox.orphaned(refs)`, with the same meaning as `HostSandbox.orphaned`. For each ref, in its pool (`_pool(ref)`):
   - read its maker with `makers_of`; none: leave it;
   - the maker's uid is not the service's uid: leave it;
   - open the maker's file in the trusted folder; no such file: leave it (the process may be on another machine, or the folder was replaced);
   - try the lock without waiting (`fcntl.flock`, `LOCK_EX | LOCK_NB`); held: the maker lives, leave it;
   - free: the maker is dead. Call `release_if(name, maker)`.
   Never delete a maker's file.
5. In `reap` (`S/__init__.py:1196`), replace `isinstance(provider, HostSandbox)` with "the provider has `orphaned`".
6. A per-run `DockerSandbox` container that no store knows is left alone: a container's labels cannot follow a new maker.

**Tests** (`LocalEngine` runs on this machine, so the locks are real; use `tests/support/workspace_maker.py` or a twin of it for the pool provider):

- `test_a_workspace_no_store_knows_is_removed_once_the_process_that_made_it_is_dead`
- `test_a_live_processes_workspace_is_never_removed` (W9)
- `test_a_workspace_attached_by_a_live_process_after_its_maker_died_is_kept` (W9)
- `test_a_workspace_whose_makers_file_is_not_on_this_machine_is_left_and_the_log_counts_it`
- `test_a_folder_that_is_not_the_services_own_holds_no_maker`
- `test_a_workspace_with_no_maker_is_left`

**Done when.** All pass, `ORPHANS`, `OPEN` and `ATTACH` are unchanged, and the existing host-layer orphan tests pass unchanged. If you cannot meet this without changing one of those three scripts, stop and ask.

### Part P: images and packages

#### P1. Settings, and one place that decides the image

**Build.**

1. Add the settings `TRELLIS_SANDBOX_IMAGE`, `TRELLIS_SANDBOX_REQUIREMENTS` and `TRELLIS_SANDBOX_WHEELS` (section 8).
2. Create `S/image.py` with a frozen dataclass `Image(base: str, requirements: Path, wheels: Path | None)` and one function `chosen(spec, settings, packages=None) -> str | Image` that applies D3 and D4:
   - `spec.image` set in code: that name;
   - else `packages` (an `Image` given in code, step 3): that;
   - else `settings.sandbox_image`: that name, and log once if a requirements file or wheel folder is also set;
   - else `settings.sandbox_requirements`: an `Image` on `DEFAULT_IMAGE`, with the wheel folder if set;
   - else `DEFAULT_IMAGE`.
3. `sandbox(requirements=..., wheels=...)` keywords build the same `Image` in code and keep it on the `SandboxSource`.
4. Validate in `Harness.__init__` (it already raises `ConfigurationError` for settings, `H/harness.py:174-182`). Each message names the variable:
   - the requirements file does not exist;
   - the wheel folder does not exist;
   - a wheel folder is set with neither a requirements file nor an image.
5. Extend `made_of()` (A5): when the provider is a `DockerSandbox` or `SharedDockerSandbox` and the spec names no image, the image is `chosen(...)`. An `Image` is turned into a name by `ready()` (P2). For any other provider given in code, the image settings do not apply: log that once.
6. When an image setting is set and the default provider is not Docker (no daemon answers, `docker_answers()` at `S/__init__.py:854`), raise `ConfigurationError` naming the variable and saying it needs a Docker daemon. The isolation layer on this machine cannot provide packages.
7. Warn once in the log for each requirement line without an exact version (`==`). Do not refuse.

**Tests** (`T/unit/test_sandbox_image.py`): one test per rule above, plus `test_code_wins_over_the_environment_and_the_environment_over_the_default`.

**Done when.** All pass, and `T/unit/test_settings.py` and `T/unit/test_docs.py` pass with the new settings.

#### P2. Prepare the image from a requirements file

**Why.** Decision D2.

**How (decided).** Do **not** use `docker build`. Do **not** go through `DockerSandbox.create` or `Container.exec`: the first hides a 409 and the second writes its own folders into the container. Speak to the Engine API directly, in `S/image.py`, with the provider's client (`DockerSandbox._client`, `S/docker.py:220`):

| Step | Engine API call | Existing code to copy from |
|---|---|---|
| Is the image there? | `GET /images/<name>/json` (200 or 404) | none |
| Make the builder | `POST /containers/create?name=<n>`, then `POST /containers/<n>/start` | `S/docker.py:127-150` |
| Pull a missing base | 404 on create, then `_pulled`, then create again | `S/docker.py:136-144` |
| Copy files in | `PUT /containers/<n>/archive?path=/` with a tar body | `_put`, `S/docker.py:323-340` |
| Run a command as root | `POST /containers/<n>/exec` then start, with an `Env` list | `DockerRunner.run`, `S/shared.py:79-109` |
| Save the image | `POST /commit?container=<n>&repo=trellis-sandbox&tag=<hash>`, body `{"Labels": {...}}` | `snapshot`, `S/docker.py:190-195` |
| Remove the builder | `DELETE /containers/<n>?force=true&v=true` | `S/docker.py:156-162` |

**Build.** `async def ready(image: Image, docker: DockerSandbox) -> str`:

1. **The tag.** `trellis-sandbox:<first 16 hex of sha256>` over the base image name, the requirements file's bytes, and each wheel file's name and size in sorted order.
2. If the image exists, return its name.
3. **The lock.** Create the builder container named `trellis-build-<hash>` with labels `{"trellis.build": "<hash>"}`, the idle entrypoint (`IDLE`, `S/docker.py:66`) and `Init: True`. Network: `none` when a wheel folder is given, `bridge` otherwise (it must reach the package index).
   - 409 means another process is building. Poll every 2 seconds: when the image exists, return it; when the builder is gone, start over.
   - A builder older than `BUILD_SECONDS: Final = 1800` is stale: delete it and start over.
   - Inside one process, hold an `asyncio.Lock` per tag.
4. **Copy in** the requirements file to `/tmp/requirements.txt`. With a wheel folder, copy every wheel to `/opt/trellis/wheels/`. Never hold the wheel folder in memory: write the tar to a temporary file and send it as a stream.
5. **Install**, as root:
   - with wheels: `pip install --no-cache-dir --disable-pip-version-check --no-index --find-links /opt/trellis/wheels -r /tmp/requirements.txt`;
   - without: `pip install --no-cache-dir --disable-pip-version-check -r /tmp/requirements.txt`. Pass `PIP_INDEX_URL`, `PIP_EXTRA_INDEX_URL`, `PIP_TRUSTED_HOST` and `UV_INDEX_URL` from the harness's own environment, where set, **as this exec's `Env` only**. They must not be in the container's config or the commit request (W4).
6. **With wheels, write `/etc/pip.conf`** so that every later `pip install` in this image uses the folder and nothing else:
   ```ini
   [global]
   no-index = true
   find-links = /opt/trellis/wheels
   no-cache-dir = true
   disable-pip-version-check = true
   ```
7. Remove `/tmp/requirements.txt`. Commit to the tag with the label `trellis.image=<hash>`.
8. Delete the builder, also when a step fails.
9. If pip fails, raise `ConfigurationError` with the last lines of pip's output, so the missing or unfitting package is named.

**When it runs.** From `made_of()` before the first container that needs it. Also from `Harness.__aenter__` when the settings name an image or a requirements file **and** a Docker daemon answers, so a service that enters the harness fails at startup on a bad file. With no daemon, `__aenter__` does nothing: the first sandbox reports it (P1 step 6). (The worker never enters the harness. The first sandbox covers that too.)

**Old images.** Give each prepared image a second label, `trellis.image_of=<digest of the base name and the requirements file's path>`. After a successful preparation, list the images with the same `trellis.image_of`. Keep the newest two. Delete the rest with `DELETE /images/<id>` without `force`, and ignore 409 (a container still uses it).

**Stale builders.** Add to the first sweep (B2): builder containers (label `trellis.build`) older than `BUILD_SECONDS` are deleted.

**Tests.**

- Extend the fakes with image inspect, a commit to another repo, `Created`, and kept requests, as needed.
- `test_the_same_file_gives_the_same_image_and_is_prepared_once`
- `test_a_changed_requirement_or_wheel_gives_another_image`
- `test_two_processes_starting_together_prepare_the_image_once`
- `test_a_stale_builder_is_removed_and_the_image_prepared_again`
- `test_a_package_that_cannot_be_installed_is_refused_and_named`
- `test_the_index_url_is_in_no_container_config_and_no_commit` (W4)
- `test_the_builder_has_no_network_when_wheels_are_given`
- `test_images_no_container_uses_are_removed_and_the_newest_two_of_each_requirements_file_kept`
- `test_entering_the_harness_prepares_the_image_and_does_nothing_when_no_daemon_answers`
- `test_a_stale_builder_container_is_removed_by_the_first_sweep`
- Live (`T/live/test_live_sandbox_images.py`): prepare from a wheel folder with **no network**, then `python -c "import demo_pkg"` succeeds in a run.
  - Make the wheel by hand in `T/support/wheels.py`: a zip named `demo_pkg-1.0-py3-none-any.whl` containing `demo_pkg/__init__.py`, `demo_pkg-1.0.dist-info/METADATA` (`Metadata-Version: 2.1`, `Name: demo_pkg`, `Version: 1.0`), `demo_pkg-1.0.dist-info/WHEEL` (`Wheel-Version: 1.0`, `Generator: trellis-tests`, `Root-Is-Purelib: true`, `Tag: py3-none-any`) and an empty `demo_pkg-1.0.dist-info/RECORD`.
  - Use no package from the internet.

**Done when.** All pass, and the card of a sandbox on the prepared image lists `demo_pkg 1.0`.

#### P3. A changed requirements file takes effect without a restart

**Build.**

1. Each time `made_of()` runs, recompute the tag. Cache it by the files' modification times and sizes (the requirements file, and each wheel's name, size and time), so unchanged files cost one directory listing.
2. Keep, in `S/image.py`, the last ready tag per requirements file for this process.
3. If the tag changed and its image is not ready:
   - with a last ready tag and a run at hand (`made_of(runtime)`): start **one** background preparation for the new tag through `harness.writes.submit` (the pattern at `S/__init__.py:476-481`) and keep using the last ready image. New sandboxes use the new image once it is ready.
   - with no last ready tag, or no run at hand: wait for the preparation.
4. A failed background preparation is logged with pip's output, and the last ready image stays in use. It must not fail users' runs. Try again only when the files change again.
5. The old pool is removed by B1 once its last workspace ends. Runs in it finish there.
6. The card is cached once per source today (`self._card`, `S/__init__.py:328`). Cache it per image name instead, so the model is told about the new packages.

**Tests.** `test_an_edited_requirements_file_gives_new_runs_the_new_image_and_running_ones_finish_in_the_old`, `test_a_wheel_added_to_the_folder_gives_new_runs_a_new_image`, `test_a_failed_background_preparation_keeps_the_last_image_and_logs_why`, `test_the_card_follows_the_image`.

**Done when.** All pass with no harness restart inside the tests.

#### P4. An agent installs approved packages during its run

**Why.** The agent decides it needs a package, installs it, and runs its program, with no internet.

**How it works (after P2).** A prepared image with wheels carries them at `/opt/trellis/wheels` and a `/etc/pip.conf` that points pip there. So `pip install <name>` works in any command with no network, no mount and no extra environment. In a pool the command is not root and only its workspace is writable, so pip installs into the run's own home (`$HOME/.local`). That is private to the run and goes with the workspace. It counts toward the run's disk budget.

**Build.**

1. **Check that this works** in a live test before anything else: a non-root uid with no passwd entry, `HOME` in the workspace, pip falling back to a user install, and Python then importing the package.
2. Extend the probe (`PROBE`, `S/__init__.py:158`) to report whether `/opt/trellis/wheels` exists and how many wheels it holds. Extend `card_of` (`:1090`): when it exists, the card says more packages can be installed with `pip install <name>` from that folder and nothing else can be.
3. A ready-made image (`TRELLIS_SANDBOX_IMAGE`) gets the same by carrying the same folder and the same `/etc/pip.conf`. Document the two Dockerfile lines in `docs/sandbox.md`.
4. A new wheel dropped into the deployment's folder reaches new runs through P3.

**Tests.**

- `test_the_card_says_what_can_be_installed_when_the_image_holds_wheels`
- `test_the_card_says_nothing_can_be_installed_when_it_holds_none`
- Live, in the file from P2, with `network="none"`:
  - `test_a_run_installs_an_approved_package_and_runs_code_that_imports_it`
  - `test_a_package_outside_the_approved_folder_cannot_be_installed`
  - `test_one_runs_installed_package_is_not_there_for_another_run` (W7)
  - `test_the_approved_folder_is_read_only_to_a_command` (W7)

**Done when.** All pass on real Docker in a pool, and the first two live tests also pass in a container of the run's own.

#### P5. A private registry

**Build.**

1. In `_pulled` (`S/docker.py:395`), send the `X-Registry-Auth` header when Docker's own config file has a login for the image's registry. The file is `$DOCKER_CONFIG/config.json`, else `~/.docker/config.json`. Read `auths[<registry>].auth`, which is base64 of `user:password`.
2. The header value is base64url of the JSON `{"username": ..., "password": ..., "serveraddress": ...}`.
3. The registry is the image name's first part when it contains a dot or a colon, or is `localhost`. Otherwise it is Docker Hub (`https://index.docker.io/v1/`).
4. If the config uses a credential helper (`credsStore` or `credHelpers`), do not call it. Log once that the image must be pulled onto the machine beforehand.
5. Never log or raise the credential (W4).
6. For `TRELLIS_SANDBOX_IMAGE`, `ready()` checks the image is there and pulls it if not. A failure raises `ConfigurationError` naming the variable.

**Tests** (`FakeDocker`, extended to keep request headers): `test_a_pull_from_a_registry_with_a_saved_login_sends_it`, `test_a_pull_with_no_saved_login_sends_none`, `test_the_login_is_in_no_log_and_no_error`, `test_a_wrong_image_name_is_refused_and_names_the_setting`.

**Done when.** All pass.

### Part F: files kept for later

#### F1. Earlier kept files are in a later turn's sandbox

**Why.** Today a later turn can read earlier files only with host-side tools. The agent's own code in the sandbox cannot open them.

**Read first.** `S/__init__.py:427` `with_results` (your model) and its four call sites (`S/__init__.py:496`, `:578`; `S/backend.py:109`, `:279`). `H/tools/stored.py:138` `kept` (it already lists this conversation's files, newest first). `S/isolation.py:677-680` (how `/large_tool_results` is aliased into a workspace).

**Build.**

1. In `Workspace.__init__`, add the alias `"/files": f"{home}/.files"` beside the two there. A container of the run's own needs none: files are written at absolute paths.
2. Add `with_files(runtime, box)` next to `with_results`, called from the same four places. It writes this **conversation's** kept files into the box at the path the model already knows: `/files/<run>/<name>`. Use `stored.kept(runtime, everywhere=False, ...)` for the list.
3. Only the same tenant, user and conversation (W8). Newest first, until `RESTORE_MAX_BYTES: Final = 256 * 1024 * 1024` is reached. Files past the cap, and files listed as deleted, are left out. They stay readable through `read_file`.
4. List the kept files and write them once per attempt, as `with_results` does, not on every command. On a bucket the listing is a remote call.
5. These are copies. A change to one is not saved back. Only `outputs/` is delivered.
6. Extend the note the run is told (`stored.note`, `:174`): the files are also inside the sandbox at the same paths.

**Tests.** `test_the_next_turns_code_opens_a_file_an_earlier_turn_made`, `test_another_conversations_and_another_users_files_are_not_in_the_sandbox` (W8), `test_files_past_the_cap_are_left_out_and_still_read_by_read_file`, `test_a_changed_copy_is_not_saved_back`.

**Done when.** All pass in `test_shared_sandbox.py` and once on real Docker.

#### F2. Kept files can expire

**Why.** Kept files stay forever today.

**Build.**

1. Add the setting `TRELLIS_FILES_KEEP_DAYS` (section 8). Unset means keep forever, which is today's behaviour.
2. Add `FileStore.forget(folder, name)`: the file **and** its record both go. (`FileStore.remove`, `H/files.py:273`, leaves the record, which holds the tool calls that made the file.)
3. When the setting is set, a sweep walks the store (`FileStore.folders`: tenant, user, conversation, run) and forgets each file whose record's `saved_at` is older than that many days. A file with no record is judged by the time the store says it was written (`written`, used at `H/files.py:224-243`).
4. There is no startup hook. Start the sweep in the background (`harness.writes.submit`) the first time a process saves a file (`Runtime.save_file`, `H/runtime.py:1059`), and then at most once a day.
5. Add `FileStore.forget_all(folder)` for a whole conversation or user, and document it. No public operation deletes a conversation today. (`delete_thread` at `H/middleware.py:5070` is LangGraph's checkpointer method, not that.)
6. In the docs, recommend a bucket lifecycle rule for cloud stores as the first choice.

**Tests.** `test_with_no_setting_nothing_is_removed`, `test_files_older_than_the_set_days_and_their_records_are_removed_and_newer_kept`, `test_forgetting_a_conversation_removes_its_files_and_no_other_users`, `test_the_sweep_runs_at_most_once_a_day`.

**Done when.** All pass on `memory://`.

### Part Q: proof and documents

#### Q1. Real-Docker tests in CI

**Build.** Add one job to `.github/workflows/ci.yml` that runs, as root, the live files that need Docker and no model: `tests/live/test_live_shared_sandbox.py`, `tests/live/test_live_sandbox.py`, `tests/live/test_live_sandbox_arms.py`, `tests/live/test_live_sandbox_images.py`. Model it on the `examples` job, which already runs as root. Tell the owner before this merges: it adds CI minutes.

**Done when.** The job is green on a pull request.

#### Q2. A disk budget for a container of the run's own

**Why.** `DockerSandbox` (one container per run) has no disk limit.

**Build.** The hook exists: `base.within_budget` (`S/base.py:315`) calls `box.over_budget()` after each of the model's commands. Add `Container.over_budget()`, modelled on `Workspace.over_budget` (`S/isolation.py:726-738`), measuring `/workspace` with `du -skx`. Give `DockerSandbox` a `limits: Limits | None = None` keyword for `workspace_mib`. Do not measure inside `Container.exec`: that would also charge the harness's own commands.

**Tests.** `test_a_container_of_the_runs_own_past_its_disk_budget_fails_the_command_with_the_limit_said`.

**Done when.** The test passes.

#### Q3. Documents

Do this as part of each task, and check it all at the end:

- `docs/sandbox.md`:
  - the opening and the section at line 165 (the shared sandbox) describe both modes and the cap;
  - the section at line 317 (the image) describes the three ways in section 9;
  - `## Limits` at line 687 lists what stays outside.
- `docs/configuration.md`: table rows at lines 129-148.
- `.env.example` and `CHANGELOG.md`.
- **ADR `docs/adr/0012-…md`**, with a new row in the table of `docs/adr/README.md`. Record:
  - one shared pool by default, and the uid ranges;
  - in a shared pool the layer is the only wall between tenants (the docs call a separate container the first wall), so each command gets a network and an IPC namespace of its own;
  - the race of two shared pools made in the same instant;
  - the image default moves from "the code" to "the environment, overridden by code";
  - images are prepared by a container and a commit, not `docker build`, with the wheels inside and nothing mounted;
  - the maker proof for pools (B3) and where it cannot be made.
- Stale text to fix:
  - `S/__init__.py:37-38` and `:630-631`, and `S/docker.py:115`, say the default provider is `DockerSandbox`;
  - `H/settings.py:12` says "the thirteen above";
  - `H/settings.py:18-19` lists the sandbox image under "the code".

**Done when.** `make docs-check` passes and each item above is ticked.

---

## 8. The environment settings (the one place they are defined)

| Variable | `Settings` field | Values | Default | Meaning |
|---|---|---|---|---|
| `TRELLIS_SANDBOX_CONTAINERS` | `sandbox_containers` | `shared`, `tenant` | `shared` | One pool for every tenant, or one pool per tenant. |
| `TRELLIS_SANDBOX_MEMORY_MIB` | `sandbox_memory_mib` | a whole number above 0 | unset | Memory for everything in a pool together. Unset: no cap. |
| `TRELLIS_SANDBOX_CPUS` | `sandbox_cpus` | a number above 0 | unset | CPU cores for everything in a pool together. Unset: no cap. |
| `TRELLIS_SANDBOX_IMAGE` | `sandbox_image` | an image name | unset | A ready-made image. Wins over the next two. |
| `TRELLIS_SANDBOX_REQUIREMENTS` | `sandbox_requirements` | a file path | unset | The harness prepares an image with these packages. |
| `TRELLIS_SANDBOX_WHEELS` | `sandbox_wheels` | a folder path | unset | Wheel files. Used to prepare the image with no network, and carried in it for installs during a run. |
| `TRELLIS_FILES_KEEP_DAYS` | `files_keep_days` | a whole number above 0 | unset | Kept files older than this are removed. Unset keeps them forever. |

These are read under their own names and are **not** `Settings` fields (the repo's rule: a tool's own variables are never mirrored): `PIP_INDEX_URL`, `PIP_EXTRA_INDEX_URL`, `PIP_TRUSTED_HOST`, `UV_INDEX_URL`, `DOCKER_HOST`, `DOCKER_CONFIG`.

**To add one setting, edit all of these:**

1. `H/settings.py`: the `VARIABLES` dict (line 69), a `Settings` field with a `#:` comment (class at line 98), and the module docstring. `Settings.from_env` needs no edit.
2. `.env.example`: a comment line and `NAME=`.
3. `T/unit/test_settings.py`: `test_every_variable_is_read_from_the_environment` (line 19) and `test_env_example_documents_exactly_what_is_read` (line 180).
4. `docs/configuration.md`: the table at lines 129-148 (`T/unit/test_docs.py:51` checks it).
5. `CHANGELOG.md`.
6. The prose that explains the behaviour: `docs/sandbox.md`.

Optional: `docs/api.md` `## Settings` (line 561). Its list is already behind and no test checks it. If you touch it, add the fields it is missing too.

**Trap.** `test_env_example_documents_exactly_what_is_read` requires every double-quoted UPPER_CASE string in `H/settings.py` to appear in `.env.example`. So never write `"PIP_INDEX_URL"`, `"DOCKER_CONFIG"` or the like in `H/settings.py`. Read them in `S/image.py` and `S/docker.py`.

## 9. How a deployment uses the finished work

**What the machine needs.** A Docker daemon the harness can reach (`DOCKER_HOST`, else the local socket).

- **A virtual machine or server with Docker:** nothing else.
- **The harness itself in a container:** give it the daemon's socket or address. Sandbox containers are then siblings of the harness's container. Nothing is mounted between them: the wheel folder and requirements file are read from the harness's own filesystem and sent through the API.
- **Kubernetes:** a node usually has no Docker daemon. Give the pod one (for example a Docker-in-Docker sidecar and `DOCKER_HOST=tcp://localhost:2375`). With `TRELLIS_HOST_EXECUTION=deny` and no daemon, `sandbox()` refuses. With `allow` and no daemon, `sandbox()` uses the isolation layer the deployment installed in the harness's own pod (root and `SYS_ADMIN`): the same walls, but the packages are the pod image's and the image settings are refused. With no layer installed, it runs in the run's own folder in the pod, with no isolation.

**Three ways to give the sandbox its packages. A deployment picks one.**

```bash
TRELLIS_HOST_EXECUTION=deny   # with a sandbox: nothing of the harness's runs on the machine itself

# Way 1: a requirements file and a package index the machine can reach
TRELLIS_SANDBOX_REQUIREMENTS=/app/sandbox/requirements.txt
PIP_INDEX_URL=https://nexus.example.com/repository/pypi/simple

# Way 2: fully offline, from a folder of wheel files
TRELLIS_SANDBOX_REQUIREMENTS=/app/sandbox/requirements.txt
TRELLIS_SANDBOX_WHEELS=/app/sandbox/wheels

# Way 3: an image prepared beforehand (for example by CI)
TRELLIS_SANDBOX_IMAGE=registry.example.com/analyst-sandbox:1
```

**Container mode and cap.**

```bash
TRELLIS_SANDBOX_CONTAINERS=shared   # default: one container, every tenant inside
TRELLIS_SANDBOX_CONTAINERS=tenant   # one container per tenant
TRELLIS_SANDBOX_MEMORY_MIB=16384    # for everything in a container together
TRELLIS_SANDBOX_CPUS=8
```

**In code, nothing extra is needed.** The same object goes where each engine takes it, as today (`docs/sandbox.md`, the table at the top):

```python
# the imports of create_deep_agent, kimi, DockerSandbox and the model are left out
from trellis import Harness, ReAct, sandbox

h = Harness()
box = sandbox()  # after this work: the deployment's settings decide the container and the image

react = h.wrap(ReAct(system_prompt="You analyse data.", model=model, backend=box), id="analyst")
deep = h.wrap(create_deep_agent(model, **box.deep_agent()), id="deep")
kimi_agent = h.wrap(kimi(sandbox=box), id="kimi")


async def my_agent(input, agent):  # a plain function or a LangGraph node
    await agent.tools.use(box.tools())
    ...


other = h.wrap(my_agent, id="other")

box = sandbox(image="registry.example.com/special:2")  # code overrides the environment
box = sandbox(DockerSandbox())  # a container of the run's own
```

The OpenAI Agents SDK and the Claude Agent SDK use their own sandbox (`docs/sandbox.md:592`). That is unchanged by this work.

The wheel folder comes from a connected machine or CI job:

```bash
pip download -r requirements.txt -d wheels/ \
  --platform manylinux2014_x86_64 --python-version 3.12 --only-binary=:all:
```

**Adding packages while running.**

- For every new run: edit the requirements file or add a wheel to the folder. No restart (P3).
- For one run: the agent runs `pip install <name>` from the approved folder (P4).

## 10. Design-only items: write a note, do not build

For each, write a short design note in `docs/research/handoff/` and stop. The owner decides.

| Item | Why it waits | What the note must answer |
|---|---|---|
| **A paused run never expires.** A run waiting for an answer keeps its workspace or snapshot forever. Only runs a schedule fired have a 24-hour limit (`H/runtime.py:109` `UNANSWERED`). | It changes what users see, and agent-runs may be involved. | How long, whether the user is told, and whether agent-runs needs a change. |
| **Leftovers B3 cannot prove.** The harness's own filesystem was replaced (its container restarted), or the daemon is on another machine. Those workspaces stay. | ADR 0010 says orphans go only on proof. An age limit is not proof. | Whether to add an age limit as a setting, and how long. |
| **No loopback inside a command in a shared pool.** After A1 each command has its own network namespace, where `127.0.0.1` is down. Tools that talk to themselves over local TCP (a notebook kernel, a local cluster, a browser driver) fail there. The host layer is the same today. | Bringing loopback up means a change to `STAGE`, and the default image has no `ip` tool. | Whether to bring loopback up in each command's namespace, and how. |
| **The same network wall in tenant pools.** Today runs of one tenant share the pool's loopback, so one user's command can reach another user's listener. | It would take loopback away from tenant pools that have it today. | Whether tenant pools get a network namespace per command too. |
| **Uploaded files do not reach the sandbox.** AG-UI accepts only memory document ids (`H/agui/events.py:165`). | It changes the input contract. | The input shape, size limits, where the file is stored, and reuse of F1 to place it in the sandbox. |
| **Working data outside `outputs/`** (a downloaded dataset, a trained model) is lost when the run ends. A failed run keeps nothing. | The owner has not decided whether it should survive. | The options: keep as is, a per-conversation folder, or a snapshot per conversation, with disk cost for each. |
| **Claude Code and Kimi Code inside the container.** Claude's own Bash and Kimi's own file reads stay on the machine (`docs/sandbox.md:592`, `H/adapters/acp.py:2537`). | Large. It needs the CLI installed in the image and network to the model. | How the process is started in the container, how sessions and config persist, and what changes for issue #328. |

## 11. Final check for the whole work

Tick every line before you report done.

- [ ] `make lint`, `make typecheck`, `make test` (100% coverage) and `make docs-check` pass.
- [ ] Every live sandbox file passes on real Docker, run as root, with no skip.
- [ ] Each wall W1 to W11 has a passing test in **shared** mode and in **tenant** mode. W12 has one in shared mode, on `LocalEngine` and on real Docker.
- [ ] With two tenants and three users running at once, one container exists, and no run reads another's files or sees its processes.
- [ ] With `TRELLIS_SANDBOX_REQUIREMENTS` and `TRELLIS_SANDBOX_WHEELS` set and no network, a run imports a package from the file.
- [ ] An edit to the requirements file reaches new runs with no restart.
- [ ] An agent installs an approved package during a run, and another run does not have it.
- [ ] No container made by the harness has a bind or a mount.
- [ ] A prepared image, the requests that made it, and a command's environment hold no index URL and no registry login.
- [ ] After a run ends, its workspace is gone and its `outputs/` files are in the file store.
- [ ] After a simulated crash and restart, everything provably ended or orphaned is gone, and nothing else.
- [ ] A later turn's code opens an earlier turn's kept file inside the sandbox.
- [ ] The size budgets were not raised and no existing test was weakened.
- [ ] `OPEN`, `ATTACH`, `RELEASE`, `ORPHANS` and `STAGE` are unchanged. The only change to how a command starts is `--ipc` (A1 step 11).
- [ ] ADR 0012, `docs/sandbox.md`, `docs/configuration.md`, `.env.example` and `CHANGELOG.md` are updated.

## 12. Outside this work

- Issue #328: Claude's and Kimi's commands when **no** sandbox is used. Separate and already in the backlog.
- A share of memory per tenant inside a pool. The cap is for the pool as a whole. Per-tenant memory needs a control group per tenant.
- A quota of kept files per user or tenant. F2 gives retention by age only.
- Limiting an opened network to chosen hosts. Docker cannot do it, and it needs an egress proxy. So installs during a run from a package index are not built. Only the wheel folder is.
- A container of the run's own (`DockerSandbox`) runs commands as the image's user, usually root, inside that one container. That is unchanged.
- OpenAI's own `SandboxAgent` sandbox, and the E2B, Daytona and Modal providers.
- The memory service, `agent-contracts`, and any run that uses a real model.

## 13. When to stop and ask the owner

- `main` does not contain commit `c2bbd066`.
- A wall in section 5 cannot be kept with the design given here.
- A task needs a change to `agent-contracts`, the memory service or agent-runs.
- A task seems to need a change to `OPEN`, `ATTACH`, `RELEASE`, `ORPHANS` or `STAGE`.
- A size budget cannot be met without raising its number.
- An existing test fails and the decisions in section 2 do not explain why.
- A "check that this works" step shows that it does not.
