# 0010. The harness's own shell runs isolated on the host, or the agent is refused

**Status:** Accepted (2026-12-08, the owner's decision)

## Context

An agent with no shell of its own (`ReAct`, a Deep Agent, a function, a graph given
`harness_tools()`) got the harness's: `sandbox_exec`, `ReAct`'s `execute`. With no sandbox
given it ran in a plain folder of the run's on the service's machine, as the service's own
user, so it read whatever the service can read, with its environment and network. The layer
that separates runs on the host (`HostSandbox`: a uid, a 0700 workspace, namespaces, hidden
paths, limits, no secret, no network) was there but used only when a deployment asked for it.
The deployment runs on Kubernetes, where the harness's pod may run as root with `SYS_ADMIN`.
A crash or a restart also left the workspaces of runs kept in the process's own memory, which
no store knows afterwards, and a run's disk was bounded file by file, not as a whole.

## Decision

1. **No new setting.** `TRELLIS_HOST_EXECUTION=allow` (the default) gives the harness's shell
   through this machine's isolation layer, once a trial command really ran the way commands
   run (as a uid no run gets). `deny` keeps commands on the host off.
2. **Refuse rather than fall back.** Where the machine cannot isolate a command (not Linux, not
   root and no helper, root without `SYS_ADMIN`, a trial that failed), an agent that would get
   the harness's shell is refused at `h.wrap` (and `harness_tools()` is), with the reason and
   the fixes. Nothing falls back to the plain folder. A laptop without root or Docker gives the
   agent a `sandbox()`, turns its shell off (`without=["code"]`), or runs as root.
3. **Orphans only on proof.** A workspace whose run no store knows is removed only once the
   process that made it (or last found it) is proven dead: the `flock` that process held on
   its own file for its life is free. Never while it lives; never where nothing proves it. The
   workspaces' root is node-local, since a lock proves nothing across machines.
4. **A disk budget per run** (`Limits.workspace_mib`, 2048 MiB), measured after each of the
   model's commands: past it the command fails and the model is told to delete files; none is
   refused before it runs. The during-command case is the workspaces' own sized volume.

## Consequences

- Every non-root, macOS or Windows machine refuses a ReAct, function, LangGraph, Deep Agents
  or OpenAI agent that would get the harness's shell, until it is given a sandbox, `without=
  ["code"]`, `deny`, or root. CI runs the examples as root.
- Claude Code's and Kimi Code's own shells, an agent that brings its own sandbox, and a sandbox
  given as the default are unchanged.
- Each command the model runs on the layer costs one more root command (`du`) and each reap
  one more (`ORPHANS`).
- Workspaces made before makers were recorded are never taken for orphans.
