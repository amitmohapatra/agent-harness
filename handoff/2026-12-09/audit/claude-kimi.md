# Claude / Kimi adapter audit — Phase 1 (read-only)

Code read: `/home/user/wt-dafix` @ 22623a4c. Runs: 9e182d11, Haiku 5.5, memory off, `--max-steps 12`.
Completed batches used (from `$A/status`): **cxA all 8 arms; cxB all 8 arms** (kimi, openai and
deepagents cxB finished 02:48–02:54, after this audit began). Probe scripts: `$S/audit/compare.py`,
`claude_tools.py`, `claude_paths.py`, `timing.py`; comparison output `$S/audit/compare.txt`.

## What record of the CLIs' own tool calls exists

* **Claude:** full Claude Code transcripts survive, one per turn (cxA: 77 sessions; cxB: 43, some
  holding several prompts) at
  `$A/run/complex-claude-<b>/xdg-data/trellis/claude/u_*/projects/*/<session>.jsonl`. They hold every
  Bash/Read/Write/ToolSearch call and result, with timestamps. Large results the CLI persisted itself
  are in `…/<session>/tool-results/toolu_*.json`.
* **Kimi:** none. The harness deletes each session folder at its end (`acp.py:521-529`,
  `removed()`), so `sessions/wd_cwd_*` are empty. What is left: `run.jsonl` `native` (tool *names*
  only), `reads` (harness reader calls with arguments), `kimi-usage.jsonl` (one record per model
  request: time and tokens, from `kimi_watch.py`), and per-user `logs/kimi-code.log` (start-up lines
  only). `file-history/wd_cwd_*` (3 files) are only session indexes (94 bytes each).
  `run.requests.jsonl.gz` is empty (39 bytes) for both CLI arms. **Kimi's own Bash commands and their
  results cannot be verified.** The kept files carry a sidecar listing the harness calls only.

---

## Faults, ranked by impact

### F1 — A saved result names a path that does not exist for the CLI's own shell (harness)

**Evidence (claude, cxA `cando-05` turn 0, transcript `u_715f…/d345c283…jsonl`):**
`sales_rows` returned 1,077 rows inline (37,243 chars), ending with the harness note:
> These 1077 rows are also saved at /large_tool_results/3dfef0510845d8feee424d0b. … call query_result(file_path="/large_tool_results/3dfef…") … The path is this run's own working copy, for read_file and query_result …

Claude's next call, 4 s later:
> `Bash: ls -la /large_tool_results/3dfef0510845d8feee424d0b …; wc -l …; head -3 …`
> → `Exit code 1 | ls: cannot access '/large_tool_results/3dfef0510845d8feee424d0b': No such file or directory`
> SAY: "The sales file the query saved isn't on this filesystem, so I'll write the CSV directly from the 1,077 rows returned by `sales_rows`."

Then a single `Write` of the whole 36,470-byte CSV, which the model typed out: 02:01:09 → 02:02:15, **66 s of
output generation**. The turn took 82.8 s; react took 8.2 s by running
`cp /large_tool_results/3dfef… outputs/S14_sales_2026.csv` in its sandbox. Kimi took 84.6 s and used
`Bash, Write, query_result`. Its kept file is **byte-identical** (`cmp`) to Claude's model-typed
file. React's `cp` copy is 36,469 bytes: it has no trailing newline. The only harness reader call in
Kimi's turn was a check, `query_result(... /large_tool_results/3dfef… SELECT count(*) …)`. So Kimi
too wrote the CSV with `Write` from the model's own output, and did not copy the file. Whether its
`Bash` first tried the path is unverified: no Kimi transcript is left.

`cando-04` (k-means over 2,000 SKUs). Claude was given the Deep Agents stub ("saved in the filesystem at
this path: /large_tool_results/765d9…") and ran k-means as **SQL through `query_result`**: three
single-iteration queries, then a 300-step recursive CTE, then a fixed-point query (8 model calls,
27.9 s). Kimi's `reads` show only `query_result` calls (10 model calls, 27.8 s, "after roughly 300
iterations"). React and openai each ran one Python command over the file (4 or 3 calls, about 6.5 s).
Neither CLI pulled the rows through the model; both computed by SQL because no file existed for code.
`cando-06` (Claude): 12 model calls, the limit. They were one failed recursive query plus 8
single-iteration `query_result` k-means steps; react used 3 calls. This is **F1 plus the model's
choice**: Kimi did the same 40-store case in 3 calls with `Bash`, and the data was small enough to
type into a command.

**What they are told (exact):** the inline note `TABLED` + `QUERY` + `PRIVATE`
(`tools/results.py:56, 96-104`). For a result over the cut, the Deep Agents `STUB`
(`results.py:126`) says the result "was saved in the filesystem at this path". **Neither CLI is ever
given the `CODE` sentence** ("The whole result is also the file … in your sandbox"): there are
0 hits for "in your sandbox" in all 120 Claude transcripts. `coding_tool()` (`results.py:293-304`)
returns a tool only for `sandbox_exec` or Deep Agents' `execute`, never for Claude's `Bash` or Kimi's
`Bash`. Even so, "saved in the filesystem at this path" is literally false for a CLI with a real
filesystem, and the model naturally tries it.

**Root cause:** `results.keep()` stores the text only in the journal
(`results.py:276`, `runtime.replay.journal.results[path] = text`). The path becomes a real file
only inside a harness sandbox, in two ways:
* `SandboxSource.with_results` (`sandbox/__init__.py:427-439`), called before `sandbox_exec`/`execute`
  (`__init__.py:494-497, 576-579`, `sandbox/backend.py:109,279`);
* the path aliasing in `isolation.py:695` (`RESULTS_PATH → {home}/.results`) and in `local.py:103-124`
  (`Folder.placed`).

The CLI adapters get neither. They only add the virtual prefix to the shell's allowed reads:
`claude.py:2251-2259` (docstring: "where a kept result is read (`results.PREFIX`: the name the model
is told, **which it also tries in its shell**)") and `acp.py:1254`. That prefix is also passed to Claude
Code as `blockReadsExemptPaths` (`claude.py:1876-1886`). So the harness knows the model tries this
path, and permits it, but nothing ever writes the file there. `with_results` has no caller in `acp.py`,
so even Kimi given `sandbox=sandbox()` (`Sandboxed`, `acp.py:2537-2596`: `box()` only
`opened()`) would not find the file (code reading, not run).

**Right wiring:** when a result is kept in a run whose agent has its own shell (`Adapter.workdir`
is not None, or a Kimi `Sandboxed` box), write it as a real file the CLI can open.
* Location: a run-private folder such as `<run home>/large_tool_results/<id>`, mode 0700, under the
  per-user Claude config folder or Kimi `RunHome`, never `/` and never shared. Add the folder to
  `Shell.reads` and `READ_EXEMPT` instead of the virtual prefix.
* Sandboxed Kimi: call `with_results` from the `terminal/*` and `fs/*` handlers.
* Tell the model the real path: the note says "also the file <real path>, for your Bash", so
  `coding_tool()` returns `Bash` for these adapters.
* Alternatively, rewrite `/large_tool_results/` in Bash commands and Read paths in Claude's
  PreToolUse hook (`updatedInput`), as `Folder.placed` does. Kimi's ACP permission request cannot
  rewrite a command, so the real-path option is the uniform one.

The file must follow the journal, as `with_results` does. Write it again at the start of each
attempt and on each `keep()`, including the results of the conversation's earlier turns that
`query.load(runtime)` loads by reference. A resume on another worker (a fresh folder) must recreate
it.

**Red-first tests (unit, no CLI):**
1. Under a fake runtime with the Claude adapter, `results.tabled()` on a 10-row CSV leaves a file at
   the path the note names, with bytes equal to the journal text, readable by a subprocess
   `wc -l <path>` run in the options' `cwd`.
2. The note names the CLI's shell (`Bash`) when the file exists.
3. The same for `convert.mcp` (Kimi) with `most=50_000` and a 60 KB result, where the stub path
   exists on disk.
4. Kimi `Sandboxed`: a terminal command `cat /large_tool_results/<id>` after `keep()` returns the
   text (local provider).
5. Isolation: two runs for different users get different folders, and run B cannot read run A's
   file.
6. Resume: a second attempt with an empty folder and the same journal recreates every kept file,
   including an earlier turn's result held by reference.

Optionally, add a scripted-CLI cell (`freeconv.fake_claude`) whose script runs `wc -l <stub path>` and
asserts exit 0.

**Production:** yes. Any Claude or Kimi deployment whose tools return more than 5 table rows
(`TABLE_ROWS`) or a large result is affected. **Arms that change:** claude, kimi only. The
in-process arms already have the file.

### F2 — The CLI's own output file is taken out of its folder, and the copy it is pointed to is virtual (harness)

**Evidence (claude cxA `cando-05` turn 1, new chat, transcript `4a26fc5b…`):**
`ls -la && ls -la outputs` shows `outputs` empty. The file Claude wrote in turn 0 was moved out by
`delivered()`. `read_file("/files")` names `/files/conv_db58…/run_0a26…/s14_sales_2026.csv`. Then:
> `Bash: f=/files/conv_db58…/s14_sales_2026.csv; ls -la "$f"; wc -l "$f"` → `No such file or directory`

Claude paged the file through `read_file` (3 pages) and answered:
> **535 lines** … "I counted these by hand … because the file isn't on my local disk and I could only page through it"

The expected answer is 539, so it **FAILED**, in 52.0 s with 6 calls. React answered 539 in 4.5 s with
`query_result` (not a command; `calls=[]`, `native=['query_result']`). Kimi also used
`query_result` (`reads`), and was correct in 7.8 s.

**Root cause:**
* `sandbox/__init__.py:963-985` (`_folder_outputs`) keeps each file in `<cwd>/outputs` and
  **unlinks** it (`moved`).
* `tools/stored.py:5-6, 35` names kept files only at the virtual `/files/…`, which no shell can open.
* For a file from another chat, the agent is told only `ELSEWHERE` (`stored.py:49-51`), and
  `read_file`'s paging hint names only `read_file`. `NOTE`'s line "query_result … queries one"
  (`stored.py:42-48`) is given for files of *this* chat only.

The bytes do exist on this machine (`xdg-data/trellis/files/default/<user>/…`), but the CLI is not
told where.

**Smallest fix:**
* (a) Materialise a stored file into the same run-private folder as F1 when the run reads it, and name
  that real path in `read_file`'s answer for adapters with their own shell.
* (b) Always say `query_result` works on `/files/…` paths (`ELSEWHERE` and the page hint).

**Tests:**
* Reading `/files/<run>/<name>` in a Claude-adapter run yields a header line naming an existing local
  path whose bytes match the store.
* `ELSEWHERE` and the page footer mention `query_result`.

**Production:** yes (follow-up questions about a delivered file). **Arms:** claude, kimi. Part (b)
changes the text every arm sees, so rerun all arms for (b).

### F3 — Claude Code persists 50–80K-char results itself, so the harness's note and `query_result` are lost (harness)

**Evidence:** four results in cxA were replaced by the CLI with
> `<persisted-output> Output too large (52.8KB). Full output saved to: …/tool-results/toolu_….json`

These were 52.8 KB (`cantdo-02`, `cando-03`), 67.8 KB (`aggregate-03`) and 82.7 KB (`aggregate-08`). The
largest result left inline was 37,243 chars. In `aggregate-03` Claude then called
`query_result(file_path=<the CLI's tool-results path>)`, got
> `Error: File '…' not found: it is not a result this conversation keeps`

and re-fetched the data with two `sales_summary` calls (6 calls against react's 4). In `cantdo-02` Claude parsed the JSON wrapper and found the harness note
"inside the data" (line 1530), and said it ignored it. Note that **where the file was real,
Claude's natural way worked**: `cantdo-02` and `cando-03` ran Python over the CLI's own persisted file
and were correct. That is the behaviour F1 should give it.

**Root cause:** `claude.py:388-394` claims that raising `MAX_MCP_OUTPUT_TOKENS` to 60,000 lets "the
harness keep a large result first (over `results.MAX_CHARS`, 80,000 characters)". Claude Code 2.1.325
persists at a lower size threshold. Measured raw text: 37,243 chars stayed inline, and the
smallest persisted result was **52,447 chars** (51,673 of rows plus a 774-char harness note). The
"82.7KB" file is 72,624 chars, inflated by JSON escaping, so it was under the 80,000 cut. The
threshold sits between 37,243 and 52,447 chars, consistent with 50,000 (Kimi's own value); the
constant itself is unverified.
`convert/claude.py:158` calls `results.readable(outcome.output, tool.name)` with the default
`most=MAX_CHARS` (80,000). Kimi has the correct pattern: `Profile.results=KIMI_RESULT_CHARS=50_000`
(`acp.py:823, 845`) feeds `convert/mcp.py:80,138`.

**Fix:** a `CLAUDE_RESULT_CHARS` passed as `most` in `convert/claude.py:158`, and correct the
comment. Set it so that rows plus note (up to about 800 chars) stay under 50,000, i.e. about 49,000,
mirroring `KIMI_RESULT_CHARS`.

**Tests:**
* A 45K-char CSV result through the Claude converter returns the harness stub (path + `query_result`
  note), not the raw text.
* A 30K-char result stays inline with its note.

**Production:** yes. **Arms:** claude only.

### F4 — Limits stricter for the CLIs than for the in-process arms (harness + benchmark setup)

* **Model calls.** React and the LangChain arms: `step_limit(12)` gives 12 tool-calling model calls
  **plus one forced answering call** (`middleware.py:2952-2967`, `AnswerAtLimit`). Claude:
  `max_turns=12` (`complex.py:4744`); Kimi: `KIMI_LOOP_MAX_STEPS_PER_TURN=12` (`complex.py:4829`).
  At either CLI's limit the harness takes **whatever the model last said** as the answer, and makes
  no answering call unless nothing was said (`claude.py:776-800, 657`; `acp.py:1762-1780`). Claude
  narrates between calls ("Iteration 1 moved the centres … Next iteration:"), so a capped turn would
  return that narration as the answer.
* **ToolSearch eats a turn.** Claude spends one of its 12 turns on `ToolSearch` in 74/77 cxA
  sessions (see F5). `cando-06` claude used exactly 12 of 12 (no limit was recorded). **No CLI turn hit
  a limit** in cxA or cxB, so this is latent.
* **Fix:** give the CLIs `max_turns`/steps = N+1, or run the same answering call (`_closing`)
  whenever the cap is hit, not only when nothing was said. Test: a scripted Claude stand-in that
  narrates and then hits `error_max_turns` must still get the closing call.
* **Arms:** claude, kimi. **No recorded turn would change** (none hit the limit), so no rerun is
  needed for results. Note: openai's `max_turns=12` has the same no-forced-answer semantics as
  Claude's; `graph` uses `recursion_limit` 25.

### F5 — Claude: one extra model call per turn for ToolSearch (harness choice; CLI behaviour)

`convert/claude.py:14-20` leaves the harness's MCP server without `alwaysLoad`, so Claude Code defers
its tools behind `ToolSearch`. There were 81 ToolSearch calls in 77 cxA sessions, and 126 rounds in cxA+cxB at
**1.37 s mean** each. This accounts for most of Claude's extra model calls (cxA 4.30 against react's 3.56;
cxB 2.88 against 2.29) and most of cxB's +1.45 s/turn. It is the CLI's natural behaviour, and the harness's
stated reason is "nothing of Claude Code's is taken away".

**Option:** mark the harness server `alwaysLoad` when its tools are few (≤ ~20).
* Test: the options built by `_options` carry `alwaysLoad` on `mcp_servers["trellis"]`.
* Trade-off: a larger prompt; unmeasured.
* **Arms:** claude only. This is a judgement call, not a fault.

### F7 — Kimi starts a new process every turn; Claude keeps one per conversation (harness)

* **Evidence:** 81 Kimi process starts for 81 cxA turns, and 76 for 76 cxB turns (count of "minidb
  query-store opening" in the per-user logs). The turn start to the first model reply takes
  **4.06 / 3.60 s** against react's first call at 1.38 s; the tail is 0.43 s. In cxB, Kimi has the
  same model calls as react (2.30 against 2.29) and is +2.96 s/turn slower; about 2.6 s of that is
  this. Claude cxB ran 76 turns in 43 sessions, up to 8 prompts in one, because its live session
  serves a conversation's later turns.
* **Root cause:** `bridges/acp_live.py:7-15`. Kimi's process is kept for the next turn "only while
  work in its background is under way", and any other turn ends it. `bridges/claude_live.py:55-70`
  keeps "one process per conversation" for Claude. Every Kimi turn therefore pays process spawn,
  ACP initialise, the MCP connect of the harness server and a cold prompt cache (about 29K input
  tokens per request).
* **Fix:** keep the ACP process for the conversation between turns, as for Claude, with the same
  idle and option rules (`live.IDLE_SECONDS`, the options shape). Exceptions stay as now: sandboxed
  runs, runs given skills, sessions held elsewhere.
* **Tests:** with a scripted ACP agent, two turns of one conversation start one process; a third
  turn with different options starts a new one; an idle close after `IDLE_SECONDS`.
* **Production:** yes, every multi-turn Kimi conversation.
* **Arms:** kimi only. Single-turn cases keep their start-up cost.

### F6 — Benchmark setup: CLI arms are unconfined and share one working folder across users (benchmark setup; production risk)

* `complex.py:4745` (`cwd=work_folder("claude")`) and `:4774-4779` give **one `cwd` for every case
  and user** of the run. No `sandbox=` is passed to either CLI (`complex.py:4742-4748, 4831`), so
  `_confined` (`claude.py:1850-1873`) does nothing and Bash runs **as root on the host**.
* Evidence:
  * In `cando-05` turn 1 (user `…cando-05`), `find . -iname '*.csv'` listed `./work/west_sep_2026_sales.csv`,
    written by `cando-03` (another user).
  * Claude's Bash wrote outside its run folder: `/tmp/xlsx_build/build.py`,
    `/tmp/claude-0/make_top20.py`, and **`$S/analysis/pstdev_units.py`** (in this
    session's scratchpad, 01:59). I left all of these in place.
* The in-process arms get the harness sandbox (per-run uid, `isolation.py`); the CLIs "run commands
  with their own shell" (`sandbox/__init__.py:820-826`). The brief's premise ("inside its own sandbox …
  per-person uid") **is not what ran**.
* Harness side:
  * `_folder_outputs` (`__init__.py:963-985`) takes *every* file in a shared `cwd/outputs`, so two
    users' concurrent runs could swap files. The benchmark runs cases one at a time, so this was not
    observed.
  * Nothing gives a CLI a per-user or per-run `cwd`. The harness warns only for `cwd=/`
    (`claude.py:2260-2273`).
* **Fix:**
  * Benchmark: a per-case `cwd` (and Claude's `sandbox={"enabled":True,…}` / Kimi `sandbox=sandbox()`
    if the owner wants parity).
  * Harness: a per-run working folder under the team's `cwd` for CLI adapters.
* **Arms:** claude, kimi.

---

## Item 2 — files the user must receive

The harness tells the CLIs `DELIVERS_HERE` (`sandbox/__init__.py:230-235`): "Files you write in
outputs/ of your working directory are given to the user …". This is appended to Claude's system
prompt (`claude.py:1915-1935`) and is the first prompt block for Kimi (`acp.py:1811-1818`). Both
can write there (cwd is theirs), and `delivered()` keeps the files. **Every file case in cxA kept a
file for both CLI arms:**

| Case | Claude | Kimi |
|---|---|---|
| `cando-01` | xlsx 5315 | xlsx 5315 |
| `cando-01-hi` | xlsx | xlsx |
| `cando-02` | svg | svg |
| `cando-03` | .py | .py + csv |
| `cando-05` | csv 36470 | csv 36470 |
| `cantdo-01` | svg | svg |
| `cantdo-03` | xlsx | xlsx |

No CLI file was lost. Claude and Kimi have **0 turns with harness warnings** in cxA or cxB, so no
"file not kept" warning was raised. cxB has no file cases: 0 turns with files on either CLI. Two
notes:
* The files are moved out afterwards (F2).
* Files written outside `outputs/` (`work/…`, `/tmp/…`) are correctly not delivered, but they persist
  and are visible to the next user (F6).

Not in scope, but seen: **react** lost `cantdo-01` ("That folder isn't writable from here") and
`cando-03`'s script (outputs "became unwritable partway through"). That is an in-process sandbox
issue worth its own look.

## Item 3 — settings applied to the CLIs

* **Claude:**
  * Limits: `max_turns=12`; `CLAUDE_CODE_MAX_OUTPUT_TOKENS` = the reply limit.
  * Settings: `setting_sources=[]`; `MAX_MCP_OUTPUT_TOKENS=60000` (F3); a per-user
    `CLAUDE_CONFIG_DIR`; auto memory off; `crossSessionInbound: refuse`; `cleanupPeriodDays 7`;
    `blockReadsOutsideWorkingDirectories: true` with `blockReadsExemptPaths=[/large_tool_results (does
    not exist), config dir]` (`claude.py:1876-1886`).
  * Tools switched off: `CronCreate/Delete/List, ScheduleWakeup, RemoteTrigger`; agent-team tools;
    `AskUserQuestion` when unattended (`claude.py:1965-1975`).
  * `can_use_tool`: shell allowed where the deployment allows host execution; writes inside cwd
    allowed (`claude.py:2283-2345`).
  * Sandbox: none in the benchmark. Host execution is **allowed by default** (`host.py:1-20`,
    `TRELLIS_HOST_EXECUTION`): Claude's and Kimi's own shells run on this machine as the service
    user "unless the agent is given a sandbox".
  * Prompt additions: `DELIVERS_HERE`, plus the per-turn harness context (`pushed_context`: "## This
    conversation …", the files note `ELSEWHERE`/`NOTE`, the date). Claude gets these through its
    context hook; Kimi as a text block before the user's words (`acp.py:1805-1818`).
* **Kimi:**
  * Limits and models: `KIMI_LOOP_MAX_STEPS_PER_TURN=12`; output 16000; window 200000; thinking
    effort medium.
  * Config: `[tools] disabled = Cron*`; `[mcp] toolTimeoutMs = 2147483647` (harness tools are bounded
    by the run's own timeout); `permission.rules` "ask" for Skill, FetchURL, WebSearch, Read, Glob,
    Grep, ReadMediaFile, Bash, … (`acp.py:711-756`), answered by harness governance.
  * The system prompt is the suite's text written to `cwd/AGENTS.md` (`complex.py:4806`). Sandbox:
    none.
* **Timeouts:** the whole process is limited by `TMO` 6 h (`run_complex.sh`). Claude has
  `SETTLE_SECONDS=30` (only for a paused query). Kimi has `CONNECT_SECONDS`, `USAGE_SECONDS` and
  `CANCEL_SECONDS`. Commands and tools are bounded by `runtime.remaining()`. None of these was hit.
* **False or stricter for a CLI:**
  * The STUB's "saved in the filesystem" (F1).
  * `blockReadsExemptPaths` naming a path that never exists (F1).
  * The `claude.py:388-394` claim about `MAX_MCP_OUTPUT_TOKENS` (F3).
  * The step limit without a forced answer (F4).
  * The absence of a sandbox where in-process arms have one (F6).
* Nothing switches off a CLI's natural code path *by rule*; the CLIs are blocked by missing files
  (F1/F2).

## Item 4 — where the extra seconds go

| | react | claude | kimi |
|---|---|---|---|
| cxA mean / median s | 6.39 / 5.09 | 10.17 / 7.39 | 10.90 / 8.87 |
| cxB mean / median s | 3.39 / 2.80 | 4.84 / 4.31 | 6.35 / 5.56 |
| model calls per turn, cxA / cxB | 3.56 / 2.29 | 4.30 / 2.88 | 3.33 / 2.30 |

* **Claude (cxA transcripts, 77 of 81 turns matched):**
  * Start of turn to prompt logged by the CLI (process start): **0.55 s**.
  * Tool round trips through the bridge: **0.28 s/turn** in total.
  * Tail after the last record: about 0.
  * So the harness overhead is about 0.8 s/turn, and the rest is model time.
  * The extra model time comes from ToolSearch (1.37 s × about 1 per turn, F5) and from F1:
    `cando-05` alone, 82.8 + 52.0 s against 8.2 + 4.5 s, adds 1.5 s to the cxA mean.
  * First-call prompt: 12.9K tokens against react's 5.9K.
  * cxB per-session timing is not reported, because multi-prompt sessions broke the matching.
* **Kimi (`kimi-usage.jsonl`, 81/81 and 76/76 turns; usage records equal model_calls):**
  * Turn start → first model reply: **4.06 s (cxA) / 3.60 s (cxB)**, against react's first call
    at 1.38 s. Of this, **1.9 s** passes before Kimi logs its first line, which is process spawn plus
    harness preparation (`RunHome`, the config overlay). The split between harness and CLI boot is
    unverified. A further 2.1 s passes until the first reply: ACP init, MCP connect, and a first call
    of about 29K input tokens (Kimi's own prompt).
  * Tail after the last reply: **0.43 s**.
  * About 2.5–3 s/turn is fixed start-up and teardown with a new Kimi process per turn (81 process
    starts for 81 turns). This explains about 90% of cxB's +2.96 s gap.
  * The rest of cxA's gap is F1: `cando-05` 84.6 s and `cando-04` 27.8 s.

## Item 5 — CLI turns failed where react passed, or with +3 model calls, or ≥3× react's seconds (cxA + cxB)

| batch | case/turn | arm | flag | class |
|---|---|---|---|---|
| A | cando-05 t0 | claude | 82.8 s vs 8.2 (×10) | **F1** (rows re-typed through Write) |
| A | cando-05 t0 | kimi | 84.6 s (×10) | **F1** (inferred; no transcript) |
| A | cando-05 t1 | claude | **FAIL** 535≠539, ×11.5 | **F2** (+ the model chose a hand count over `query_result`) |
| A | cando-04 t0 | claude / kimi | +4/+6 calls, ×4.1 | **F1** (SQL k-means loop instead of one command) |
| A | cando-06 t0 | claude | +9 calls, ×4.4, 12/12 turns | **F1 + model's choice** (Kimi: 3 calls with Bash), F4 latent |
| A | cantdo-02 t0 | claude | +4 calls | **F3** (CLI-persisted 52.8 KB; parsed its JSON wrapper) |
| A | aggregate-03 t0 | claude | (+2 calls) | **F3** (`query_result` refused the CLI's path) |
| A | conflict-02, whatif-02, multihop-05-hing t0 | claude | +3 calls | F5 ToolSearch + model's choice (separate `query_result` arithmetic calls) |
| B | explain-04 t0, hist-merge-01 t1 | claude | +3 calls | same: F5 + model's choice |
| A | cando-02 t0 | claude | **FAIL** (missing exact revenue) | CLI's own behaviour plus model: first call `Skill {"skill":"dataviz"}` (Claude Code's bundled skill), then answered £1,123,572, rounded; scorer strict on pennies |
| B | hist-trend-02 t1 | claude | **FAIL** | model's choice: refused ("I can't see that earlier chat") in 1 call. React's turn carries the LangChain-only `figures` re-ask (`middleware.py:3136`, warnings: react 6, langgraph 7, claude/kimi/openai 0), a guard the CLIs do not get. Kimi passed. |
| A | aggregate-01-es, multihop-03, formula-05; B explain-01 | claude | ≥3× s, small turns | F5 (ToolSearch, +1.3 s) on about 2 s turns |
| A/B | 16 kimi turns (**F7**) (A: aggregate-01-es, aggregate-05, ambiguity-01 t1, edge-01, multihop-02, nodata-01; B: conversation-05/07/08, explain-01/06, freshness-01 t0/t1, freshness-04 t0/t1, hist-long-01) | kimi | ≥3× s, similar calls | CLI start-up per turn (about 2.5–3 s, item 4); freshness-01 t1 also the model's choice (5 `warehouse_scan` calls) |
| A | nodata-03 t0 | kimi | +3 calls | model's choice (extra `sales_summary`/`margin_feed` checks) |
| B | histx-01 t1 | kimi / claude | +3, both failed | memory-off case; react failed too (model/case) |

Turns where both CLI and react failed (`freshness-01-hing`, `nodata-04`, `explain-05/07/08`,
`hist-*`, `histx-01`) are not CLI-specific.

## Could not verify

* Kimi's own Bash/Write commands and the results it saw: the harness deletes the session logs
  (`acp.py:521-529`). The F1 claim for Kimi rests on code reading (`convert/mcp.py`, `acp.py:1254`),
  the identical re-typed file, timing, and `reads`.
* Claude Code's exact persist constant and the setting behind it: bounded empirically (37,243 chars
  inline, 52,447 chars persisted). I did not grep the CLI bundle.
* Why Kimi said "I have no Python runner here" in `cantdo-02` (it had Bash, and used it in other
  cases). It scored correct, and no transcript is left.
* Kimi start-up split between harness preparation and node boot.
* The "Kimi with `sandbox=` has no results file" claim (code reading only).
* The concurrent-run outputs swap (F6) was not observed: cases ran one at a time.
* Nothing was run against the real CLIs. No tests were run; the tests listed above are proposals.
