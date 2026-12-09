# 0011. Claude Code's and Kimi Code's file tools read the run's folders only: checked, not isolated

**Status:** Accepted (2026-12-08, the owner's decision: interim rules, proved by tests)

## Context

Claude Code and Kimi Code read files in their own process, as the service's user. Nothing of
the harness's isolation layer ([sandbox.md](../sandbox.md#commands-on-the-host-the-same-boundaries)) stands between
their file tools and the disk: on a shared worker one run's agent could read another tenant's
files, or the service's own. Claude Code (2.1.325, bundled with the SDK floor 0.2.182) asks
about a `Read` outside its working directories, and the harness answered it as it answers any
read: yes. Kimi Code (2.8.1) ran `Read` unasked; `Glob`, `Grep` and `ReadMediaFile` were
already asked and checked. The isolation that settles it, the harness in a container per
tenant, is the deployment's and not here yet.

## Decision

1. **The run's folders.** Claude: its `cwd` (none given: the service's working folder),
   `add_dirs`, the run's skill folders, its Claude Code folder (`CLAUDE_CONFIG_DIR`), the
   kept results (`/large_tool_results`) and its session's own folder in Claude Code's temporary
   folder (`claude-<uid>/<cwd>/<session>`: a background command's output, which Claude Code
   tells its model to `Read`). Kimi: its working folder, `reads`, its skills and its
   session's own folder. What the framework itself keeps for the run and tells its model to
   read is the run's own: refusing it would break the framework, not protect anything. A path is resolved before it is judged: a `..` or a link that leads
   out is out.
2. **Two layers for Claude, each enough alone.** The harness's `PreToolUse` hook refuses
   `Read`, `Glob`, `Grep`, `LSP`, `NotebookRead` and a `Workflow`'s `scriptPath` outside the
   run's folders (a sub-agent's calls pass the same hook; a `Glob` pattern whose reach is not
   read from it, a `..` after a wildcard or a brace group holding a `/`, is refused), and
   Claude Code is told to refuse them itself (`permissions.blockReadsOutsideWorkingDirectories`,
   the run's other folders as `blockReadsExemptPaths`), unless the team's `permissions` name
   either. The hook refuses before any permission mode or allow rule of the team's is read.
   Claude Code refuses a `Workflow` script outside its working directories itself, before the
   hook.
3. **Kimi asks about `Read` too**, and a read outside is refused when it asks: the main
   agent's and a sub-agent's, in the foreground or the background. A background sub-agent's
   `FetchURL` and `WebSearch` are the catalog's as the main agent's are.
4. **A sandbox fences commands' reads by default.** Claude Code's sandbox reads anywhere; an
   enabled one, on Linux, gets `filesystem.denyRead: ["/"]` and an `allowRead` of the run's
   folders and the machine's software (`/usr`, `/bin`, `/sbin`, `/lib*`, `/etc`, `/dev`; not
   `/opt`, where a service may keep its own), unless the team's `filesystem` names reads of
   its own. Not on macOS, where the system folders a command needs were not tested.
5. **Commands on the host are not fenced** (the owner's decision for now). A `Bash` or
   `Monitor` command on the host reads what the service's user reads, a path it writes out or
   builds alike; it is decided as any command that does more than read is.
   `TRELLIS_HOST_EXECUTION=deny` turns it off; an enabled sandbox fences the commands it runs.
   One that lets commands out (`allowUnsandboxedCommands` not `false`) runs a command asking
   `dangerouslyDisableSandbox` on the host, unfenced: `false` keeps every command in.
6. **A run working in `/`** has every file in its folder: its file tools read anywhere. The
   harness logs a warning once rather than refuse to start it.

## Consequences

- An agent that reads a folder beside its own needs it in `add_dirs` (Claude) or `reads`
  (Kimi), or its read is refused.
- A sandboxed Claude command does not find a program installed outside the machine's software
  folders (a virtualenv elsewhere, a tool in a home folder) until the team names it in
  `allowRead`.
- Each Kimi `Read` costs one permission round trip.
- `/etc` is readable by a sandboxed command: a service running as root lets it read
  `/etc/shadow` and any secret kept under `/etc`.
- The team's Claude `settings` reach the CLI with two `permissions` keys more, and an enabled
  sandbox with a `filesystem` read fence: the native-unchanged test lists them.
- Reads are checked, not isolated: a read the frameworks make some other way (a command on the
  host, a tool this list does not name) is not caught. A deployment that must isolate reads
  runs the harness in a container per tenant; this ADR is superseded when that is the default.
