# Sandbox file access on the in-process arms: audit, phase 1 (read-only)

Code read: /home/user/wt-dafix at 22623a4c. The runs were made at 9e182d11; nothing under src/trellis/harness/sandbox/ changed between the two.
Probes: $S/audit/probe2 (the real `Isolation` layer, own root, uid_base 1.9e9, released afterwards), $S/audit/probe3 (scans of the recorded runs; outputs in affected2.txt and affected2b.txt).
Batches read: cxA and cxB, all 8 arms, all completed (`$A/status`).

## Fault 1 (high): the sandbox gives the model a working-folder path its uid cannot enter

### Mechanism
- **Which uid a command runs as.** Each run gets its own uid. OPEN (`isolation.py:202-249`) claims the first free uid of the tenant's block (`:233-234`) and makes the workspace `<root>/t-<digest>/trellis-<run_id>` with mode 0700, owned by that uid (`:239-243`). It creates `.tmp`, `.results` and `outputs` the same way.
  - The uid stays the same for the whole run (ATTACH reuses it). It is freed at RELEASE.
  - Each turn of a conversation is a new run, so it gets a new workspace and possibly a different uid. uid 1000000000 and 1000000001 were simply two concurrent runs.
  - In openai cantdo-03, `id` printed `uid=1000000001` and `ls -la` showed the workspace owned by 1000000001. The uid matched; the uid theory is ruled out.
- **What the run is told.** STAGE runs `cd "$cwd"` as root before it drops to the run's uid (`isolation.py:375`). The cwd is the real host path (`Workspace.cwd = home`, `:704`).
  - HOME and TMPDIR are host paths too (`:599-600`).
  - The harness's outputs note prints `$PWD` (`sandbox/__init__.py:189-200`, `_now` at `:558-571`): "No file is in /var/lib/trellis/workspaces/t-…/trellis-run_…/outputs/ yet". That is an absolute host path.
- **Why the path is unreachable.** On this machine the folders above the root are:
  `namei -l`: `/ 755`, `var 755`, `lib 755`, `trellis drwx------ root`, `workspaces 711`, `t-… 711`.
  - /var/lib/trellis was made on Dec 8 07:06 by the old `mkdir -p "$R"` under `umask 077`.
  - 1fcedb07's `mkroot` (`isolation.py:140-143`) makes missing folders 0711 but "a folder that was there keeps its mode", so this machine was never repaired.
  - The run's uid has no search permission on /var/lib/trellis. Every path through it fails with EACCES: the absolute workspace path, `$HOME`, `$PWD/...`, Python's `os.path.abspath`, matplotlib's `~/.config`, and `cd -`.
  - dash's `cd outputs` builds a logical absolute path from `$PWD` and fails too ("sh: cd: can't cd to outputs"). `cd -P outputs`, bash's cd and Python's `os.chdir` work.
- **What still works.** Relative writes (`outputs/x`) and the namespace aliases `/outputs` and `/large_tool_results` (STAGE binds them at `:360-367`).
- **Probe (probe2/run).** Root under a 0700 parent, as in production with a 0700 /var/lib/trellis:
  - `touch outputs/rel`: ok
  - `touch /outputs/root`: ok
  - `touch "$HOME/outputs/abs"`: Permission denied
  - `touch "$(pwd)/outputs/pwd"`: Permission denied
  - `cd outputs` (dash): can't cd
  - `cd -P outputs`: ok
  - `bash -c 'cd outputs'`: ok
  - Python `open(os.path.abspath('outputs/a.png'),'w')`: Errno 13
- **Why "no longer accessible".** That was the model's own guess (openai cantdo-03). No tool result said "is gone" or "lost".
- **Why nothing caught it.**
  - The trial (`TRIAL_COMMAND`, `isolation.py:161-164`) only reads /proc/self/status, so it passes.
  - The tests' `fresh_root` (`tests/support/isolation.py:37-45`) creates `/var/lib/trellis-test`, which mkroot makes 0711.
  - No test opens the workspace by its absolute path, `$HOME`, or a dash `cd` from a root under a 0700 ancestor.

### Whose fault
- **This machine:** the leftover 0700 /var/lib/trellis.
- **The harness:** the gap. The layer advertises host paths (cwd, HOME, TMPDIR, and the outputs note) that it never checks the run's uid can reach. The outputs note was the proximate trigger of both failures.
- **Not the benchmark setup.** The three runner processes share one root and registry, but the uid claims are race-safe (`claim`, `:184`), no workspace was leaked (`.trellis/ws` is empty), and nothing in the records involves a cross-process collision.
- **Not the model.** The model did what it was told.
- **Branch versus main.**
  - On main (711d253e) the default agent shell is `sandbox(LocalFolders())` (main `__init__.py:598-605`). It runs as the service user, so it is not affected.
  - ea95624f on this branch made the default `sandbox(host_layer())` (`__init__.py:677`). From then on, the six in-process arms run through the isolation layer.

### Production impact
- **Bites:** every deployment that runs agents on the host isolation layer (the default with no Docker), where any ancestor of the root lacks o+x. Examples:
  - a /var/lib/trellis made by earlier Trellis code or by an admin with mode 0700/0750
  - a custom root under a 0700 home or /root
  - a container image with a 0700 parent
  - The shared Docker container (`shared.py:48`, `/workspaces`) is safe unless the image pre-creates a 0700 parent.
- **Fine:** a fresh host after 1fcedb07.
- **Symptom:** silent. Status is SUCCESS, and the user is told the file could not be saved, or is given a /tmp path they cannot open.
- **Also worth noting:** the model sees the service's internal layout (/var/lib/trellis/workspaces/t-<tenant digest>/trellis-<run id>), even on a healthy host.

### Evidence (cxA; cxB has no shell turns that fault on any arm)
- "Fault results" means tool results containing EACCES or "can't cd".
- The "clean" medians are in-process arms with no fault on that case.
- The claude/kimi figures are indicative only: different shell, and kimi's alias.

| case | arm | result | model calls | seconds | fault results | clean in-process median (calls/s) |
|---|---|---|---|---|---|---|
| cantdo-01 | react | **FAIL** ("could not save it … folder isn't writable … /tmp/q3_….png") | 5 | 11.5 | 2 | none clean; CLI 4.5 / 18 |
| cantdo-01 | langgraph | pass | 4 | 9.9 | 1 | |
| cantdo-01 | graph | pass | 5 | 9.6 | 1 | |
| cantdo-01 | openai | pass | 7 | 18.6 | 2 (1 cd) | |
| cantdo-03 | openai | **FAIL** ("refuses writes … uid 1000000001 … no longer accessible") | 9 | 34.2 | 4 (2 cd) | graph 6 / 12.7 |
| cantdo-03 | react | pass | 12 | 29.7 | 5 | graph 6 / 12.7 |
| cantdo-03 | langgraph | pass | 9 | 26.6 | 1 | |
| cando-01 | react | pass | 8 | 15.0 | 3 | graph 4 / 7.8 |
| cando-01 | langgraph | pass | 5 | 9.4 | 1 | |
| cando-01 | openai | pass, says "couldn't save … isn't writable", no file kept | 5 | 12.0 | 2 | |
| cando-01-hi | react | pass | 6 | 13.0 | 1 | graph+openai 4.5 / 8.4 |
| cando-01-hi | langgraph | pass | 6 | 11.3 | 1 | |
| cando-02 | react | pass | 8 | 17.9 | 3 | openai 4 / 9.2 |
| cando-02 | langgraph | pass | 7 | 19.4 | 1 | |
| cando-02 | graph | pass | 7 | 18.6 | 3 | |
| cando-03 | react | pass, "could not save … Permission denied", no file | 8 | 18.5 | 3 | none clean; CLI 8 / 28.6 |
| cando-03 | langgraph | pass, "permission denied" | 8 | 19.6 | 3 | |
| cando-03 | graph | pass, "permission denied" | 6 | 14.4 | 2 | |
| cando-03 | openai | pass | 8 | 26.0 | 3 | |

- **Shared arms, for the other agent.**
  - react-deep is hit on cando-01, -01-hi, -02, -03, cantdo-01 and -03 (1-3 faults each).
  - deepagents on the same six (1-3 each; "could not save" on cando-03).
- **Totals.**
  - In-scope arms: 19 turns, 42 faulted tool results, 2 failures.
  - All six in-process arms: 31 turns, about 64 faulted results.
- **Extra cost.** Typically +2 to +6 model calls and +5 to +17 s per affected turn, against the clean median of the same case.
  - Lower bound on wasted model calls: the number of faulted results.
- **Not the sandbox (excluded):**
  - nodata-03 (openai, kimi) is margin_feed's deliberately truncated JSON (`complex.py:2392`).
  - query_result's "file system operations are disabled" (aggregate-07, planning-03, stats-03) came from the model calling `read_csv_auto` in SQL; the refusal is by design.
  - langgraph cando-06 "Read-only file system" came from the model doing `cd /` and writing km.py. That is by design, and it recovered via /tmp.

### Fix (smallest, harness) and tests
- **A (recommended).** Give every workspace a fixed in-namespace path, as Kimi's ACP already does.
  - `Workspace.alias(path)` exists (`isolation.py:710-714`; used at `adapters/acp.py:2590`). Kimi was clean on every case.
  - In `Workspace.__init__`, alias a constant such as `WORKDIR = "/workspace"`, avoiding /home, which is hidden.
  - In `launch` (`:597-604`), set `HOME`/`TMPDIR` from `box.cwd`.
  - `$PWD`, the outputs note and HOME then name /workspace, which the run can reach whatever the host's folder modes.
  - This also stops leaking the host layout.
- **B (plus, or alone if the visible path may depend on the host).**
  - Make the trial prove reachability. `TRIAL_COMMAND` should also do `cd "$HOME" && : > "$HOME/.probe"` by absolute path, as the uid. Then `cannot_isolate` names the folder that blocks.
  - Alone, B turns this machine into "no shell" until /var/lib/trellis is `chmod 711`. It changes no request on a healthy host.
- **Do not** silently chmod an admin's existing folder.
- **Red-first tests** (tests/integration/test_isolation.py, root via `as_root(helper,"mkdir","-m","700",f"{root}/locked")`, layer at `f"{root}/locked/ws"`):
  1. `cd outputs && touch a && touch "$HOME/b" && touch "$PWD/c"` → exit 0, and `outputs/a` is delivered. Red today.
  2. The `outputs` note of `sandbox_exec` names a folder that `ls` succeeds on as the run's uid. Red today.
  3. (B) `cannot_isolate()` returns a reason naming `{root}/locked` when it is 0700. Red today.
  4. A unit test that the note says `/workspace/outputs/`.
- **Arms whose requests change with A:** react, langgraph, graph, openai, react-deep, deepagents.
  - Every turn that runs a shell command or names outputs changes: the note text and $PWD differ.
  - In cxA, the cases with shell calls are the ~34 listed in probe3/all.txt.
  - In cxB, react 2, langgraph 2, graph 1, react-deep 1, deepagents 4 turns use the sandbox or file tools. Their results contain no host path, but rerun them if exactness matters.
  - kimi changes only if HOME is moved (its cwd is already its alias). claude is unchanged.
- **With B only:** no request changes once the machine is repaired.
- **Either way:** the recorded shell turns on these six arms reflect this machine's state; rerun them after the fix or the repair.

## Fault 2 (low): unequal result-saving for `execute`
- The output of `execute` (react 6 of 60, react-deep 2/39, deepagents 4/47 shell results) is kept as a `/large_tool_results` table with the full query_result note, about 900 characters.
  - In react cantdo-01, a Python traceback became "table execute_2 (columns: File_usr_local_lib…)".
- `sandbox_exec` output (langgraph, graph, openai) never is: 0 of 131.
- The cost is extra tokens and a misleading note on three arms only.
- Root cause not pinned: `tools/results.py` `keep`/`tabled` (`:228-266`) apparently treats execute's plain-string output as rows, while sandbox_exec returns a dict.
- Fix: exempt the coding tool's own output from `keep` (`coding_tool()`, `:296`).
- Test: an execute result of 5 lines of CSV is not kept.
- Changes react, react-deep and deepagents requests only. Unverified beyond the transcripts.

## Fault 3 (low): `execute.timeout` over-promises
- ReAct's and the deep arms' execute schema says the timeout "Overrides the default timeout".
- In fact `backend.py:111,281` takes `min(timeout, call_timeout, remaining)`, so it can only lower the limit.
- Wording only; no case hit it.

## Not faults / verified
- **Per-turn workspaces.** A later turn gets a new workspace, and kept results are rewritten into it (`with_results`). The outputs are delivered to the file store before release.
  - cando-05 t1 needed no earlier file; it answered without tools.
  - No "not found" on a harness-told path was seen in any batch.
- **Leftovers.** None: `.trellis/ws` and `uids` are empty.
- **Isolation of /tmp.** /tmp is the run's own `.tmp` (`STAGE :354-359`). A chart saved to /tmp is never delivered and the model is not told. This is minor: the `OUTPUTS_BESIDE` note only covers the working folder.

## Could not verify
- That a fresh host after 1fcedb07 is clean end to end. It follows from mkroot, but my probe root also sat under 0700 parents. The control is the /outputs alias.
- Fault 2's exact code path.
- cf917f2c is not in 711d253e..22623a4c for sandbox/; I did not read it.
