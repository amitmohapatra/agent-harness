# Splitting `without={"results"}` into `read_file` and `query_result`: design and feasibility

Checkout: /home/user/ui-wr at 479646ce (read-only). No repository file was changed. Paths below
are under `src/trellis/harness/` unless they say otherwise. Every cell says where it comes from:
**[probe]** is a model-free run I made for this study, **[test]** is an existing test I ran
green, and **[code]** means I read it in the code and did not run it.

Probes (scratch only): `split/probe/test_probe_split.py` (every arm with the layer on: what is
kept, what is offered, what the stub names, and whether a `read_file` of the kept path is
answered; results in `probe.jsonl`) and `split/probe/test_probe_own.py` (the real `kimi acp` on a
planned endpoint: its own `Read` and `Bash` of the kept file; the OpenAI SDK's `exec_command`;
results in `probe_own.jsonl`). I also ran these existing suites, all green:
test_without_results (unit and integration), test_cli_own_read, test_cli_told_paths and
test_kept_result_requests (139 passed).

## Headline

1. **Most of what the owner asks for is already on main, through the adapters' capabilities and
   with no name.**
   - Claude Code and Kimi Code: a kept result is a file at `<cwd>/.results/<id>`. Its stub is
     `OWN_STUB`, "Open that file with your own file tools" (tools/results.py:155-159, 717). This
     holds for a sandboxed Kimi too, where the file is at that path inside the sandbox.
   - Deep Agents and ReAct on Deep Agents' files: Deep Agents saves the result itself, and its
     own `read_file` reads it. The harness offers no second `read_file`.
   - What the harness's `read_file` still does on Claude and Kimi is the rest of its job, which
     their `Read` cannot do: earlier runs' addresses (`/runs/...`), the `/files` listing and
     other chats' files, a workbook read as rows, and the fallback when the `.results` file
     could not be written. Its description says so (`READ_FILE_OWN_DESCRIPTION`,
     results.py:90-94), and docs/research/native-features.md D1 records it.
2. **`read_file` is more than the reader of a large result.** It is also the only reader of
   earlier runs (`past_runs.readable`, tools/past_runs.py:201-204), which `list_runs`, the chat
   history note (chats.py:109, 338) and own_runs.py:235/473/495/596 depend on. It is also the
   only reader of the user's files in other chats (tools/stored.py:199-232, 300-317).
   - **This is already a side effect on main:** `without={"results"}` makes
     `stored.readers()` empty (stored.py:239-241), so that run also loses earlier-run addresses
     and the files listing. Nothing tells the owner this.
3. **Recommendation:** a simpler design than four rows.
   - Keep `results` (= row 4, "keep nothing").
   - Add one name, `query_result` (= row 3).
   - Leave `read_file` automatic by capability, with no name.
   - A `read_file` name would do nothing by default on the arms that have their own reader. On
     the arms that have none, it would have to be refused.

## Q1. Where a kept result lives today (layer on), per arm

| arm | where it is kept | what the stub says | reader the model uses | framework's own reader reads it today? |
|---|---|---|---|---|
| function | nothing kept: its code reads the result whole [probe kept=0] | — | — | n/a (no model) |
| react (lean) | the journal [probe kept=1]. With a harness sandbox it is also written at `/large_tool_results/<id>` there (sandbox/__init__.py:464-476) | `STUB`, names `read_file` [probe] | Deep Agents' `read_file` *tool* (`KEPT_BY_RUN`, middleware.py:555-558), but the harness answers kept paths in `_kept_read` (middleware.py:1233-1270). The page is the harness's format ("8991  S08989…") [probe] | partly: the framework's tool, the harness's answer |
| react-deep, deepagents | Deep Agents' graph state `files` at `/large_tool_results/<call id>`, **not the journal** [probe kept=0; test UNKEPT] | Deep Agents' own stub [probe]. The harness adds the table note via `_stubs_tabled` on react-deep (not seen on deepagents in my probe) | Deep Agents' own `read_file` ("@@ lines 8991-9001 of 9001 @@") [probe]. The harness offers no second one (the `present` filter, middleware.py:1466-1486). `query_result` is offered over the state files | **yes** |
| langgraph, middleware | the journal [probe] | `STUB` (`read_file`) | the harness's `read_file` and `query_result` [probe] | no reader of its own |
| graph (built by hand) | nothing kept and nothing bound: the model reads 9,000 rows whole even with the layer on [probe]. With `h.harness_tools()` bound, it has the harness's readers | — | — | no |
| openai_agents | the journal [probe] | `STUB` | the harness's `read_file` and `query_result` (FunctionTools enabled once a result is kept, convert/openai_agents.py:547-564) | no |
| openai-sandbox | the journal, plus the SDK sandbox's workspace `.results/<name>` (adapters/openai_agents.py:855-871), told in `KEPT_FILES` (763-767, 836) | `STUB` (`read_file`) | the harness's readers; `exec_command` also opens it: `tail -n 1 .results/<id>` returned the last row [probe] | only through its shell |
| claude_agent_sdk | the journal, plus `<cwd>/.results/<id>` (`results_folder`, adapters/claude.py:705, 1799-1802; `query.on_disk` tools/query.py:470-489), removed at run end (`let_go` 492-512) | `OWN_STUB`, the `.results` path, no `read_file` [probe; test_cli_own_read] | its own `Read`/`Bash`/`Grep` [test_cli_told_paths, with and without a harness sandbox]. The harness's `read_file` is offered as `OWN_READER` for the rest | **yes** |
| kimi | as Claude: `<cwd>/.results/<id>`, or at that path in its sandbox (adapters/acp.py:940-947, 2800-2810) | `OWN_STUB` [probe] | real `kimi acp` `Read` of `.results/<id>` pages it ("Next Read: line_offset 5992") [probe]; `Bash tail` gives the last row [probe] | **yes** |

More detail:
- **The Claude limit.** `MAX_MCP_OUTPUT_TOKENS` is raised to 60,000 (claude.py:352-358) "so the
  harness keeps a large result first". A result of 50,000 to 80,000 characters is kept but read
  whole, with no stub (claude.py:2450-2455).
- **Which reader the stub names.** `query.read_by` (query.py:445-449) swaps `read_file` for
  "your own file tools" whenever the told path is under `/.results/`.
- **Which `read_file` is offered.**
  - `OWN_READER` is chosen by `opens_own()` = `Adapter.workdir(...) is not None`
    (results.py:894-899). That is true for Claude and for host Kimi.
  - A sandboxed Kimi returns `None` (acp.py:1259-1263). It gets the plain `read_file`
    description, while its stub still names its own tools [test_cli_own_read]. That is an
    inconsistency.
- **After a resume on another machine.** Claude and Kimi rewrite every kept result from the
  journal before each of their own calls, via `all_on_disk`. The calls are at claude.py:1989-1990
  and acp.py:1985, 2330 and 2806. This is covered by
  `test_a_path_an_earlier_turn_was_told_is_read_in_a_later_turn_working_elsewhere` [test]. A
  paused-then-resumed run on a *new* Harness was **not probed**; that cell is [code].
- **A crash leaves files behind.** /home/user/ui-wr/.results/ still holds a 91 KB kept result
  dated Dec 20 07:33 (not mine). `let_go` did not run, presumably because the process was
  killed. A crash leaves a kept result, which can be user data, in the developer's folder.

## Q2. If the harness's `read_file` is not offered but the result is still kept

| arm | can its own reader open the kept result? | basis |
|---|---|---|
| claude, host | yes: `Read`, `Bash` and `Grep` at `<cwd>/.results/<id>` | [test] test_cli_told_paths Read/Bash-stub; [probe] the stub names it |
| claude, harness sandbox | yes: `Read` on the host file; `sandbox_exec` in the box | [test] Read-double/local |
| claude, its own `sandbox` option | `Read` is not sandboxed by Claude Code, as far as I know; `Bash` may be | **unknown** (the real CLI was not run) |
| claude, resume elsewhere | yes: the file is made again from the journal before each own call | [code] claude.py:1989; [test] later turn elsewhere |
| kimi, host | yes: real `kimi acp` `Read` and `Bash` | [probe] |
| kimi, sandboxed | yes: `Read` at the told path in the box | [test] with the scripted ACP agent only (`test_a_sandboxed_kimi_pages_the_told_file_with_its_own_read`) |
| deepagents, react-deep | yes: Deep Agents' `read_file`, but the harness did not keep the result: Deep Agents did | [probe] |
| react (lean) | **no**: the result is not in the graph's state or backend. Deep Agents' `read_file` reads a kept path only because the harness intercepts it (`_kept_read`) | [code] middleware.py:1233-1270 |
| openai-sandbox | only through `exec_command` (`cat`, `tail`) on `.results/<name>`; the SDK has no file-read tool (its tools are `exec_command`, `write_stdin`, `apply_patch`, `view_image`) | [probe]; [code] agents/sandbox/capabilities/tools |
| `execute` / `sandbox_exec` with a harness sandbox | the file is at `/large_tool_results/<id>` in the box | [code] sandbox/__init__.py:464-476; [test] Claude `sandbox_exec` |
| langgraph, middleware, openai_agents, graph, function | **no reader at all** | [probe] |

**What breaks in every own-reader cell if `read_file` simply vanishes:**
- The fallback when `.results` cannot be written: the stub reverts to `STUB` and names `read_file`
  (test_cli_own_read `test_a_result_that_cannot_be_a_file_is_still_read_with_read_file`).
- `/runs/...` addresses and the earlier-question note (chats.py:109).
- The `/files` listing, other chats' files, and files too large to place (`NOT_PLACED`,
  stored.py:68).
- A workbook read as rows.

**`without={"read_file"}` on an arm with no reader of its own** (langgraph, middleware,
openai_agents, graph, function, and react, which only has the framework's tool name):
- Keeping the result while offering no reader leaves the model a preview of 10 lines of 9,000,
  which is exactly a silent loss.
- Ignoring the name silently disobeys the setting.
- **The only choice consistent with "nothing is lost silently"** is to refuse it with
  `ConfigurationError`, naming the framework and saying it has no reader of its own.
  - Per agent, refuse at `h.wrap`.
  - Per run, refuse at `run`/`start`, before anything is recorded.
- openai-sandbox needs an explicit decision: is a shell a "reader"? If yes, its stub must name
  `.results/<name>` and `exec_command`, not `read_file`.

## Q3. Does `query_result` depend on `read_file`?

**At run time, no.**
- `query.query` finds a result through `kept_path`, `saved` and `told_path` (query.py:426-467).
  It accepts a `.results` path [test: `…still_read_by_the_harnesss_readers[query_result-claude/kimi/kimi-boxed]`].
- The UI routes (agui/__init__.py:485-525) use `shown.kept` and `shown.whole`
  (tools/shown.py:187-217). These go through `cut_refs` and the trail, never `results.used`. They
  serve a run without `results` [test `test_the_results_routes_serve_a_run_without_results_by_its_call`].
- tools/bound.py does not name either reader.

**They are coupled in how they are offered and in what the model is told:**
- **Offering:** `results.readers()` returns fixed pairs (`READERS`, `SAVING`, `CODING`, `NONE`,
  results.py:843-891). `_OFFERED` maps by tuple identity (middleware.py:1521). One `kept()`
  gates both (results.py:433-450). `stored.readers` returns both (stored.py:235-246). The bound
  LangChain readers carry `converted.FEATURE: "results"` (middleware.py:1507).
- **Text:**
  - `STUB` names `read_file` and `QUERY` names `query_result`; both appear in one stub.
  - `PRIVATE` / `PRIVATE_SAVING` say "for read_file and query_result" (results.py:118-130).
  - `KEPT_SAID` / `READ_SAID` (middleware.py:1530-1548).
  - `HELD_NAMED`: "a table query_result computes over and read_file pages" (middleware.py:3963).
  - FitWindow's cut: "the rest: read_file(...)" (middleware.py:5283).
  - The `CLEARED` placeholder (react.py:92-93) and the rows check in `ReadTools`
    (middleware.py:3737).
  - `NOT_ROWS` / `MARKED`: "Read it with read_file" (query.py:376).
  - `KEPT_FILES` names both (openai_agents.py:763-767).
  - past_runs.py:97.
  - `tabled()` keeps a table read whole only for `query_result` (results.py:267-299).
  - In a run with no code, `query_result`'s `save_as` is the harness's way to hand the user a
    file (`PRIVATE_SAVING`; the `cantdo-03` reason).

**What each row of the proposed table needs (else it breaks):**

| row | what changes |
|---|---|
| nothing | — (today) |
| `read_file` only | Own-reader arms: drop `OWN_READER`, decide the cannot-write fallback (fail typed, or pass the result whole), and accept losing `/runs`, `/files` and workbook-rows reading. No-reader arms: refuse. All `read_file` text above made conditional (FitWindow's cut, `CLEARED`, `HELD_NAMED`, `NOT_ROWS`). |
| `query_result` only | `tabled()` must keep nothing. `QUERY`/`TABLED` leave every stub, including Deep Agents' via `_stubs_tabled`. `KEPT_SAID` reworded. `PRIVATE`, `HELD_NAMED` and `KEPT_FILES` name `read_file` only. A call is refused through `decided` per name. Exact compute over `/files` workbooks and past results (`msg_…`) goes too, and so does `save_as` in no-code runs. |
| both | today's `results`: green |

## Q4. The smallest honest change

- **No rule that refuses tool names.** I found none in features.py at 479646ce. It says only
  "any other is refused", and `tool_search` is already both a tool and a `without` name. Names
  map to parts (`COVERS`, features.py:85-97).
- **No dependents of `results`.** I grepped agent-harness (local checkout 0710bfc4),
  agent-runs, agent-contracts, agent-memory-service and bifrost-sdk, plus examples/ and
  benchmark/ in ui-wr. No use of `without=… "results"` appears outside the 747b6b82 / 479646ce
  files themselves.
- **One compatibility trap.** `run_without` silently drops parts it does not know
  (features.py:118-122). A run paused with the part `results` and resumed after a rename would
  run *with* the layer. Main has had it for about a day, so the trap is real but small. Keep
  `results` as a part (or map it).

**Option A, the owner's (two names; `results` removed, or kept as both):**
- Source:
  - features.py (+15)
  - results.py: per-name `used`, `readers`, `tabled`, stub text, `decided`, `kept` (~60)
  - middleware.py: FEATURE per reader, `_OFFERED` filter, `_kept_said`, `_saved`,
    `ThisTurnsResults`, FitWindow and `HELD_NAMED` text (~35)
  - react.py `CLEARED` (~5)
  - stored.py (~5)
  - query.py `NOT_ROWS` (~3)
  - openai_agents.py `KEPT_FILES` (~5)
  - claude.py (2)
  - agent.py plus adapters/base.py and each adapter: the capability check and its refusal (~40)
- Docs: configuration.md (table, "eleven" becomes "twelve"), frameworks/capabilities.md,
  CHANGELOG, the features docstring.
- Tests: unit/test_without_results.py, integration/test_without_results.py (parametrize by
  name, ~+150), integration/test_selection.py (the names string), unit/test_every_arm_tables.py.
- About 170 source lines and about 250 test lines.

**Option B, recommended:**
- Keep `results`. Add `query_result` (a name and a part).
- Source: features.py (+4), results.py (~30), middleware.py (~15), stored.py (~3),
  openai_agents.py (~3), react.py (0).
- Docs as above. Tests: one every-arm parametrized test plus the name tests.
- About 60-80 source lines and about 150 test lines.
- No change to `read_file`, because the capability already covers it. If the owner wants
  `OWN_READER` gone on Claude and Kimi, that is a separate, generic change. It needs `/runs` and
  `/files` placed as files in the CLI folder (as `.files/` already is), or their loss accepted
  and named.

## Q5. The default by capability

Adapters already declare in one place each:
- `asks(target)`: a question tool of the framework's own (adapters/base.py:358-362).
- `code(target, options)` → `own` / `default` / `none`, and `give_shell` (base.py:410-424).
- `lists_every_skill` (base.py:262-266).
- `workdir(target, options)` (base.py:398-402).
- `fixed_tools` / `binds`.
- The ACP `Profile` (`results=`, `builtins=`, acp.py:430-450).

"Reads a kept result itself" is implicit today in three places:
- `Runtime.results_folder` being set (Claude and Kimi, host and sandboxed).
- `opens_own()` via `workdir` (Claude and host Kimi only).
- On LangGraph, the name `read_file` being already present (Deep Agents).

**One generic declaration** would be `Adapter.reads_kept(target, options) -> bool`: "its own file
tools open a kept result where the harness places it". `results.readers()`, `read_by` and
`stored._opened` would read it instead of `workdir` and the name check.

| arm | default reader | change for a deployment that upgrades |
|---|---|---|
| claude | own (`Read`) | none for kept results. If `OWN_READER` is dropped: earlier runs, `/files` and workbook rows go |
| kimi (host / sandboxed) | own | the sandboxed run stops getting the plain `read_file` description (today it is offered) |
| deepagents, react-deep | own (Deep Agents') | none |
| react (lean) | Deep Agents' tool, answered by the harness | none, unless the result is written into the graph's files (a new mechanism) |
| openai-sandbox | decision: shell or not | if shell: the stub names `exec_command` and `.results/`; `read_file` is no longer offered |
| langgraph, middleware, openai_agents, graph, function | the harness's `read_file` | none |

## Q6. Risks and recommendation

**The four-row semantics is sound only with the refusal in Q2.** Even then, the `read_file` name
is nearly redundant with the capability:
- On own-reader arms it changes only the leftover uses (earlier runs and files of other chats),
  and it removes those quietly.
- On every other arm it must be refused.

**The real-model data does not separate `read_file` from `query_result`.** Every cell had both
toggled together. Where the layer costs more (deepagents 0.018 vs 0.011, react, kimi), the
harness adds `query_result` and the table note on top of the framework's own save. Where it saves
money (langgraph 0.009 vs 0.040, middleware 0.004 vs 0.014, openai_agents 0.009 vs 0.072), no
reader of the framework's own exists.

**Unverified:** whether the 5,000-row table was past 80,000 characters. If it was under, most
arms took the `tabled` path (read whole plus `query_result`), and `read_file` was never
exercised.

**Recommendation:** Option B.
- `results` stays: keep nothing, which is today's behaviour.
- New `query_result`: keep and read back with the arm's reader, offer no query. Measure it.
- `read_file` stays automatic by capability.
- Separately, tell the owner that `without={"results"}` already removes reading earlier runs
  and other chats' files, and decide whether that is intended.

**Every-arm tests (failing first):**
1. `without={"query_result"}` on all 11 arms:
   - the large result is kept where it is kept today and read back to the last row with the
     stub's named reader;
   - `query_result` is neither offered nor named (stub, table note, `KEPT_SAID`, `PRIVATE`);
   - a call of it is refused with `ToolNotFoundError`, decided once;
   - a table read whole gets no note.
2. The stub names exactly one reader the arm offers, and that reader reaches the last row (the
   shape of my probe), on every arm, both with a harness sandbox and without one.
3. With Option A only: `without={"read_file"}` raises `ConfigurationError` on langgraph,
   middleware, openai_agents, graph, function and react. On claude, kimi, deepagents and
   react-deep, no harness `read_file` is offered, and the effect on `/runs` and `/files` is
   asserted.
4. Claude and Kimi: pause, then resume on a new Harness in another folder; the own `Read` of
   `.results/<id>` returns the last row.
5. Compatibility: a record with the part `results` keeps meaning "keep nothing" after the change.

**Real-model checks (Haiku, 3 runs each):**
- Per arm, the 5,000-row exact task under nothing vs `without={"query_result"}`: cost and
  correctness.
- The same with a table over 80,000 characters, so the stub path runs.
- Claude and Kimi, a result over 80,000 characters: count `Read` vs `read_file` calls (expect
  `Read` only).
- Sandboxed Kimi, the same.
- React, a result over 80,000 characters: Deep Agents' `read_file` pages it correctly.
- Claude, "what was my first question?" in a long chat, with `read_file` offered vs not.
