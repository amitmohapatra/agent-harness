# Writing a file outside the run's folder: what each adapter does, and a generic fix

Checkout: /home/user/ui-mem at bddc290e (read-only). Shelved branch: /home/user/ui-fixw, 17671190..c678e074.
Probes: model-free only (the fake Claude CLI, planned models, real `kimi acp` with a planned endpoint). There is no Docker daemon and no bwrap on this machine, so the sandbox cells below come from the code, not from a run.
Probe scripts and output: `probe_outside.py`, `probe_openai.py`, `probe_sbw.py`, `probe.jsonl` in this folder. Every probe used `Settings(host_execution="allow")` unless it says otherwise. The target file was always an absolute path in the scratchpad, outside the run's folder.

Tags: **[P]** seen in a probe · **[T]** seen in an existing test I ran (passed) · **[C]** read from code · **[?]** unknown or unverified.

## 1. Behaviour matrix

### Writing inside the run's folder, or in its outputs/ folder (columns a and b)

On every arm a write here **runs without asking and is announced**. A file in outputs/ is delivered to the user.

- **Claude and Kimi.** The harness answers the framework's own permission question with "allow" (`Shell.keeps`):
  - `src/trellis/harness/governance/shell.py:637-643`
  - `adapters/claude.py:2246`
  - `adapters/acp.py:2966`
  - Tests that show it **[T]**: `test_a_file_written_in_claudes_working_folder_is_not_the_users_question` and `test_a_write_in_the_folder_kimi_works_in_is_never_the_users_question`.
- **Harness tools** (`sandbox_exec`, `sandbox_write`). They are marked `confined`, so `Decision.unasked()` turns "write asks" into "announced" **[C]**:
  - `tools/bridge.py:1214-1215`
  - `governance/decision.py:184-190`

### Writing outside the run's folder (column c)

Each row is one route by which the model can write. The decision column says where the outcome is decided:
- **GP:** the shared decision point, `bridge.permitted` → `bridge._decided` → `Governance.check` (`tools/bridge.py:335`, `:1180`).
- **FA:** the adapter's answer when the framework asks its own permission question.
- **SB:** the sandbox boundary.

| Arm | Route | Host allowed, no sandbox | Sandboxed (Docker / isolation layer) | Decided by |
|---|---|---|---|---|
| claude_agent_sdk | `Write` / `Edit`, default permission mode | **Paused; a person is asked.** The harness raises the question (`bridge.asked`), in Claude Code's own prompt words ("Approve Write? Claude Code asks…"). No file written **[P][T]** | The same: Claude's sandbox covers `Bash` only, and Write/Edit still run on the host (Claude Code docs) **[?]** | GP announces it, then FA asks a person (`claude.py:2256-2259`) |
| claude_agent_sdk | `Write`, `acceptEdits` | The fake CLI lets it run without asking **[P]**. Real CLI: per its docs it asks outside the working dirs, so a person would be asked **[?]** | the same | Claude Code's mode, then FA |
| claude_agent_sdk | `Write`, `bypassPermissions` / `allowed_tools=["Write"]` | **Runs silently (announced).** Claude Code never asks, so FA is never reached **[C]** (`test_claude.py:960`) | the same | GP only (announces) |
| claude_agent_sdk | `Bash` (`echo > /outside`) | **Runs silently, announced; the file is written** **[P]**. `name in CLAUDE_SHELLS` → allow (`claude.py:2245`) | Claude sandbox (bwrap) blocks writes outside cwd by default **[?]** (not enforced by the fake CLI **[P]**) | FA allows; SB |
| kimi | `Write` | **Paused; a person is asked** **[P][T]** | The write goes through ACP `fs/write_text_file` into the harness sandbox (`acp.py:2431`). The person is still asked first **[C]** | FA (`acp.py:2966-2973`). Kimi has no pre-call hook: governance sees a call only when Kimi asks |
| kimi | `Bash` | **Runs silently, announced; the file is written** **[P]** | runs in the sandbox's terminal **[C]** | FA allows (`spec.name in SHELLS`); SB |
| function, langgraph, middleware, graph | `sandbox_exec` (given by default) | **Runs silently, announced; the file is written** **[P]** | Docker: per-run uid, 0700 workspace, read-only filesystem otherwise (`sandbox/shared.py:1-15`) **[C]** | GP announces (confined); SB |
| function, langgraph (with `sandbox().tools()`) | `sandbox_write` with an absolute path | **Runs silently; the file is written on the host.** The model reads "Not in …" **[P]**. `LocalFolders._where` keeps an absolute path as it is (`sandbox/local.py:219-222`) | inside the container **[C]** | GP announces (confined) |
| same | the same, `host_execution=deny` | **Refused**: "commands on this machine are switched off" **[P]** | runs in Docker | SB / host switch |
| react, react-deep, deepagents | `execute` | **Runs silently, announced; the file is written** **[P]** | Deep Agents sandbox backend **[C]** | GP announces; SB |
| react, react-deep, deepagents | `write_file` with an absolute path | **Not written to disk.** It goes to the graph's state (scratch), and the model reads "This file is in this run's own scratch space" **[P]**. On a disk backend it is governed as a declared write (`middleware.py:271-283`) **[C]** | the same | hooked_only / GP |
| openai-sandbox | `exec_command` (SDK `Shell`, UnixLocal client) | **Runs silently, announced; the file is written** **[P]** | a Docker client isolates it **[C]** | GP announces; SB |
| openai_agents | (none) | This arm has no shell and no file tool ("Tool … not found") **[P]** | n/a | n/a |

With a catalog rule for the tool, `bridge._catalog_decides` gives the catalog the last word (`bridge.py:489-496`). An `approve_when` only sees the call's arguments (`trellis/memory/approval.py`: no "outside the folder" fact), so a rule **cannot express "outside the folder" today**. `irreversible` on `Bash` or `Write` asks at every call.

## 2. Where each decision is taken

- **Shared decision point.** `bridge.permitted` → `_decided` → `Governance.check`. It decides by risk and the catalog only. It knows nothing about paths.
- **A second, per-adapter decision point** in the "framework asks" callback, holding two copies of one allow-list:
  - Claude: `claude.py:2237-2249` (`CLAUDE_SHELLS`, `shell.keeps`, `CLAUDE_NETWORK`, read, `read_only`, plus `CLAUDE_ASKS` and the harness tools).
  - Kimi: `acp.py:2966-2968` (`SHELLS`, `KIMI_NETWORK`, `keeps`, read, `read_only`).
  - The "outside the folder → ask a person" outcome exists **only here**.
- **Sandbox boundary.** Shells, when they are sandboxed. With no isolating provider, nothing confines them (`sandbox/local.py:1-20`).

## 3. The inconsistencies

1. **Same CLI, different tool.** Claude `Write` outside the folder asks a person; Claude `Bash` writing the same path runs. The same holds for Kimi.
   - This is **created by harness code**: the allow-lists above.
   - Claude Code natively asks about *both* in default mode. The harness answers "yes" itself for Bash and for in-folder writes, and passes only the outside-folder write to a person. Docs: `docs/governance.md:33-36` ("the one rule").
2. **Same tool, different setting.** Claude `Write` outside the folder asks in default mode but runs silently under `bypassPermissions` or `allowed_tools`, because the rule sits where Claude Code asks, not at the pre-call hook.
   - The **placement of the rule** is the harness's. The choice of when Claude Code asks is Claude's.
3. **Same intent, different adapter.** Claude and Kimi file tools ask. `sandbox_write` on the local folder writes outside silently. Every shell writes outside silently on the host. Deep Agents' `write_file` never reaches the disk.
   - All harness choices, except Deep Agents' state backend (framework-native).
4. **Sandbox gap on Claude.** With a Claude sandbox, or `host_execution=deny`, Claude's `Write`/`Edit` still run on the host. A person can still approve a host write outside the folder.
   - This is framework-native (Claude's sandbox covers Bash only). The harness only relays it.
5. **Two copies of one rule** (Claude and Kimi), and a call decided twice on Claude (`PreToolUse` and then `can_use_tool`). This breaks the design rule "decided exactly once".

## 4. The shelved branch (15 commits)

- **Mechanism:**
  1. `bridge.asked` gained `outside=` (`bridge.py` +55).
  2. When it is set, and the catalog has no administrator word on the tool, the write is refused at once with `OUTSIDE_FOLDER` / `OutsideFolder` instead of asking.
  3. Only `claude._asked` and `acp._permitted` pass `outside=` (for `EDITORS`, with `NotebookEdit` added).
  4. Bash is unchanged.
  5. Docs and the changelog moved "outside the folder" from "the user's" to "the administrator's".
- **Generic or Claude-specific?** The helper is shared in the bridge, but **it is reached only from the two CLI adapters' "framework asks" callbacks**:
  - It does not apply to `sandbox_write`, disk-backed `write_file`, or OpenAI tools.
  - It never fires when Claude does not ask (`bypassPermissions`, `allowed_tools`).
  - It kept the Bash/Write split (allow vs refuse, instead of allow vs ask).
  - So it was a two-adapter patch at the second decision point, not a generic rule.
- **Why 15 commits.** One source commit plus one small refactor. The rest updated tests and the bench in 24 files that encoded "outside asks" (`test_claude`, `test_kimi`, `test_acp`, `test_who_decides`, matrix, …), plus docs. That is expectation churn from changing a documented rule, not 15 behaviours.

## 5. Options

**A. Leave as is and document it.**
- Keeps today's behaviour, which matches Kimi and Claude.
- Leaves inconsistencies 1-5.
- Not "Claude's native way" either: the harness already answers Claude's question.

**B. One shared rule at the decision point.**
- `Governance.check` (via `bridge.permitted`) gets one computed fact, "this call writes a host path outside the run's folder", for every tool that names a path:
  - Claude/Kimi `EDITORS` (`file_of`)
  - `sandbox_write` on a non-isolating provider
  - Deep Agents `write_file`/`edit_file` on a disk backend
- One policy decides it: the catalog first, else one setting with a default.
- Shells are bounded by the sandbox and are never asked.
- Code touched: `governance/shell.py` (fact), `bridge.permitted` (pass the fact), `claude._asked` / `acp._permitted` (delete their copies and relay the shared verdict).
- Claude decides in `PreToolUse`, so every permission mode gets the same answer.
- Claude's own question is still answered by the harness, as today. Nothing native is switched off.
- Risk: a new rule for `sandbox_write` on the local folder (today silent).

**C. Sandbox only.**
- True today for shells with Docker or the isolation layer.
- Not true for:
  - Claude `Write`/`Edit` (host, always; Claude's sandbox is Bash-only, per its docs **[?]**). The harness asks a person today.
  - Kimi's reads (`READS_NOT_ISOLATED`).
  - The local-folder fallback (unisolated, said once).
- C alone cannot close the Claude file-tool hole without B or a Claude-native mechanism. Claude has no "deny every path outside cwd" rule: deny beats allow.

**D. B, tied to the owner's stated direction (recommended).**
- The fact is "a host write outside the run's folder". Its default follows `host_execution`:
  - `allow` → ask (today's Claude/Kimi behaviour; nothing changes for the user there).
  - `deny` → refused, because a run's user cannot approve host effects. This mirrors `REFUSED` in `host.py`.
- Inside a sandbox the fact is false, so there is no question.
- `sandbox_write` on the local folder gets the same rule. Simpler still: a path outside the folder is refused, because the tool promises "a file in your sandbox".
- The two allow-list copies become one function, used by both adapters. This is part of the same fix, because the outside-folder rule lives inside them.

## 6. Recommendation

D. It keeps the owner's constraints:
- No approval for bash.
- Claude and Kimi behave alike.
- Claude's own question is relayed, not replaced.

It also makes the answer depend on intent and boundary, not on the tool or the permission mode, and it decides each call once at the shared point.

Do not revive the shelved branch.

Tests, written to fail first:
1. `tests/integration/test_outside_writes_every_arm.py`, parametrized over `ARMS` × each arm's path-naming file tool × `host_execution` (allow, deny). The same outcome for the same intent:
   - allow → paused (asked), file absent.
   - deny → refused, file absent, the model reads why.
   - Fails today for `sandbox_write` on the local folder **[P]** and for Claude under `bypassPermissions`/`allowed_tools` and `acceptEdits` (fake CLI) **[P]**.
2. `test_claude_permission_modes_decide_alike`: `Write` outside the folder under `default`/`acceptEdits`/`bypassPermissions` gives the same outcome. Fails today.
3. A unit table test: one shared function gives Claude's `can_use_tool` and Kimi's `_permitted` the same verdict for each row (shell, read, inside, outside, network). It guards the de-duplication.
4. Shell rows stay "runs, announced, never asked" under `allow` (bounded only by the sandbox). Under `deny`, unsandboxed shells are refused at `h.wrap` (existing behaviour, kept).
