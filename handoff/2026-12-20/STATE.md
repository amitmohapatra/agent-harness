# Update 2026-12-21, 18:10 UTC

- Main is `f6d2ec5c` (graph outputs fix), 22/22 green on GitHub. The repo is PUBLIC again (matrix back to ~63 min; the matrix split in ci-split-matrix is not needed, patch kept).
- OWNER, 18:08 UTC: "Don't worry about the budget, go ahead and use Haiku." The 145 USD limit no longer stops Haiku runs; keep reporting spend (today so far about 10 USD). Haiku only.
- Owner's final rules: (1) the framework's own way for reading/searching/computing over data wherever it has one, the harness's `read_file`/`query_result` ONLY where there is none, no `without` name (remove `results`), every text says the native way; (2) no silent loss of anything; everything built keeps working; (3) robustness first: every path a model is told must exist where its shell runs, with no sandbox, Docker sandbox, remote sandbox; (4) run ALL existing tests and ALL Haiku stages on the consolidated code before merging, then keep testing main.
- In flight: /home/user/ui-files `fix-undelivered-files` (agent: files in outputs/ subfolders delivered, model told via each framework's own channel, end-of-run warning); /home/user/ui-qr `query-result-switch` (agent: one per-run data folder `.trellis/<run>/...`, tool removal on native arms, capabilities kept natively; base c5ec6738); /home/user/ui-agents `claude-agent-tools` 8020990b (ready, needs stage 3).
- Haiku stages (handoff/haiku): done on main: 1, 1b, 2, 2b(part), 6, 7 (skills: all 10 arms pass; one harness defect: SandboxAgent told `/large_tool_results/<id>` but file is at `.results/<id>`). Running: 8. Built, not run: 9 (schedules), 3 (agent tools, two-user), 5 (complex report), 4 (regression A+B), 7b (skill sources x sandbox modes), 10 (compaction; being built). Rig fixes made today: Kimi tools given twice (fixed), UI check wrong for kept text results (fixed), isolation deleted trellis-typed cache (fixed).
- Known harness items found by the stages, not yet fixed: silent file loss on framework-own writers (in ui-files); SandboxAgent wrong told path and small results not on disk for scripts (in ui-qr); two tools named sandbox_exec when a graph binds both sandbox().tools() and harness_tools(); `/tables` on a kept text result answers 404 "no result"; write-outside-folder generic rule (analysis done, owner has not said go); a run-level can_use_tool allow discarded vs docs.
- Not run by anything: tests/live, tests/features, tests/scenarios (need the real run service and memory service; memory service is OFF by the owner's standing word; offered a CI job, no answer yet).

# State on 2026-12-21, 13:00 UTC (for the next session)

READ THIS BLOCK FIRST; the older text below is history.

- agent-harness main is `479646ce` (the `results` switch, pushed today on top of the memory fix `bddc290e`).
- GitHub Actions is BLOCKED by billing since 12:37 UTC ("recent account payments have failed or your spending limit needs to be increased"): coverage and gates jobs of main's run 50797685716 never started; the 16 jobs that ran passed. Owner asked: make the repo public or raise the spending limit. No answer yet. Do not push triggers until resolved.
- Paid Haiku checks run in Actions via `.github/workflows/haiku.yml` on this branch (secret ANTHROPIC_API_KEY set by the owner); `handoff/haiku/trigger.txt` picks the stage (`stage: 1|1b|2|2b|3|4|5`, optional `args:` line). It is parked at `stage: none`. The haiku workflow tests main `bddc290e` + the patches in this folder; the `without-results` patches are now on main, so before the next stage point MAIN_SHA at the new main and drop that patch step.
- Haiku results today (real model): stage 1 Claude HTML skill 30/30; stage 1b HTML on every arm: all deliver except the hand-built graph (no outputs note: harness gap) and function (no tools, by design); stage 2 5,000-row table 66/66 exact, results on and off; stage 2b 0.3 MB JSON: on 40/44, off 33/44 (off halves accuracy and costs 20-50x on langgraph, middleware, openai_agents, openai-sandbox; no difference on claude, kimi, deepagents, react). Stage 2b parts 2-3 and most of the report case did not run (cap). Stages 3, 4, 5 not run. Spend today about 5 USD (about 122-125 of 145 in all).
- Local branches not on main: `ci-split-matrix` (/home/user/ui-ci 4061f59d on 479646ce; patch here; one half passed locally) — the fix for the slow GitHub matrix; `claude-agent-tools` (patch here, on bddc290e; needs stage 3 incl. a two-tenant check); `fix-graph-outputs-note` (/home/user/ui-graph, agent working); `query-result-switch` (/home/user/ui-qr, agent working: owner decided `results` leaves `without`, only `query_result` stays; framework's own reader wherever it has one).
- Owner decisions pending: GitHub billing/public; harness `read_file` on Claude/Kimi for stored items (earlier runs, user files) keep or remove; the generic write-outside-folder rule (analysis in write-outside-folder.md, recommended, not started); a run-level can_use_tool allow (docs say it stands, code discards it).
- Reports saved here: claude-adapter-audit.md, write-outside-folder.md, read-file-query-result.md.

# State on 2026-12-21 (for the next session)

Update 21 December 06:30 UTC: patches for `without-results` (479646ce) and `claude-agent-tools` (465f00ff) are now against main `bddc290e`; both passed the full local CI, neither is pushed. GitHub run 50719813399 on `bddc290e`: 20 jobs green; matrix 3.12 finished with 3 cells timed out, matrix 3.13 cancelled at the 120-minute limit; each part took 1h49-1h56 against 1h00-1h05 on 16 December (same tests), no runner lost. Owner asked: split the matrix into smaller jobs, make the repo public, or larger runners. No answer yet.

agent-harness main is `bddc290e` since 21 December (the memory fix, one commit on `02226cf7`; local CI all passed, GitHub run 50719813399 started). Each folder beside this file holds one local branch as patches
against that main: apply with `git am handoff/2026-12-20/<branch>/*.patch` on a branch cut from
`02226cf7`.

## On main since 16 December

| Commit | Change |
|---|---|
| `d713666c` | Skills note reworded (A/B winner, 176/180 against 164/180). |
| `e202b35d` | Asking bench: a correct question asked in the reply counts as correct. |
| `7c0557bb` | `schedule_task` says what a vague ask is. |
| `17671190` | Typecheck: 4 GB heap for the type checker (runner image change). |
| `02226cf7` | Run overhead: the closing task starts at once; a journal default without a factory. |
| `bddc290e` | Memory: per-run state kept on its object, not in three weak-keyed tables that never freed a run. |

GitHub CI on `02226cf7` when this was written: 20 jobs passed, 0 failed, the two matrix jobs
still running. The timing benchmark (`checks (Python 3.12)`), red since `17671190`, passes.

## Local branches (patches here)

| Branch | State | Owner's word |
|---|---|---|
| `without-results` | Finished by the agent, 2 commits on `02226cf7`; its shards and coverage gate passed (its figures). My full CI running. | Build it: `without={"results"}` gives the framework's native handling, no `read_file`/`query_result`, no UI piece. Test every adapter with and without. |
| `claude-agent-tools` | 1 commit on `02226cf7`. Lint, typecheck, docs pass; shards not all run; full CI not run. | Enable `SendMessage`, `ListAgents`, `TeamCreate`, `TeamDelete` on Claude. |
| `fix-claude-write-policy` | 15 commits on `17671190`. Local CI passed except one matrix part killed by memory. | NOT to go to main: keep Claude's and Kimi's current behaviour (the user is asked). Shelved. |

## Paid runs (Haiku)

Blocked since the week of 14 December: a Console API key is refused inside a cloud session
(HTTP 403 "Access restricted by network policy"). The documented fixes: run outside the session
(own machine, CI), or the claude.ai setting "Allow API keys and sign-ins from any organization",
then about 15 minutes and a new session. The key file in the old container is invalid (401).
A new key goes in the environment's settings as `ANTHROPIC_API_KEY`, never in chat.

Waiting on a working key: the regression check on main against r10, every adapter with and
without `results`, the four Claude tools on the real CLI, experiment Q1 (query_result withheld).
Spend so far about 117-120 of 145 USD.

## Open with the owner

* The schedule confirmation of `1e74ee59` (asks about details the user stated when the model
  marks them inferred): recommended to keep; no answer yet.
* The `ask_user` override for Claude and Kimi has no public entry point: remove it or leave it.
* Run overhead is still about 1.6-1.7 times the 28 November baseline from features; the gate is
  tight. Re-measuring the baseline is the owner's decision.

## Not verified

* How a real model behaves without `read_file` and `query_result`.
* The real Claude CLI with the four tools enabled (what `ListAgents` shows on a shared worker,
  a background sub-agent resumed by `SendMessage`).

## Added 21 December

* `fix-matrix-memory` (1 commit on `02226cf7`, patch here): three process-wide weak-keyed tables
  (`middleware._STEPS`, `openai_agents._LEFT`, `convert/claude._SERVED`) held a value that reaches
  its own key, so every attempt of a run with a harness tool's approval stayed alive for good: a
  leak in production too (agent's measurement: one Runtime kept per run, 166 kB per run traced).
  The fix keeps that state on the object (`bounded.Attached`). Agent's checks: 3 shards pass,
  matrix shard 4 peak 1.84 GB down to 1.02 GB. My full local CI running; to be pushed if clean.
* Main `02226cf7` on GitHub: 20 jobs green; both matrix jobs lost their runner twice (shutdown
  signal after 78-94 minutes, no test output). Likely memory on the smaller runner of a private
  repo (not proven). No further re-run.
* `without-results` (7a1c192f) and `claude-agent-tools` (b66fd7b4): full local CI clean (the
  matrix parts killed for memory pass alone). Held off main until the matrix problem is settled.
