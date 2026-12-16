# Hand-off, 16 Dec 2026 — large tool results / UI work on Trellis

State when this was written (17:40 UTC): agent-harness main = 5009c96c. Everything finished is on main.
This folder keeps what would otherwise be lost with the session's container: the findings, the test
scripts, and the unfinished fix branches. Nothing here is loaded by the product or its tests.

## On main (821adfd8..5009c96c, 15 commits)
One freshness note per request; openai-sandbox skill path; readers offered from a later turn's first
request (test); a click's result replayed once; a field of any size no longer ends a run; a run resumed
after an approval binds its table by name (and a replayed result is not kept twice); a reader's
unexpected error fails the call, not the run; query_result named only where offered (4 goldens changed);
a schedule update keeps every field; a hand-built graph that binds list_runs is told so (2 test
expectations that pinned the fault changed); openai-sandbox load_skill named by its real argument; an
assumed schedule detail is always confirmed; Kimi/ACP working folder is the sandbox's folder by
construction (files no longer lost silently).
GitHub CI at the time of writing: 20 of 22 checks green on 5009c96c, the two matrix jobs still running.
One performance check on b70042ee failed once and passed on its single re-run; a local old-vs-new
comparison showed no slowdown.

## Not on main — unfinished fix branches (bundles/)
Restore with: git fetch handoff/2026-12-16/bundles/<name>.bundle <name>:<name>
- fix-claude-loading-figures (head 415aeb74):
  - b364f367 Claude tool loading — DONE by its own tests (179 passed in the files it touched); typecheck
    and a full unit/contract run on the final state NOT done. Rule: a tool the agent's toolbox lists is
    left to Claude Code's tool search; tools the harness adds itself stay loaded. Evidence: A/B E1 below.
    Before merging: run experiment N1 (control on data questions) and the full suites.
  - 415aeb74 figures check on every adapter — PARTIAL. New cross-adapter test passes (43 cases: react,
    react-deep, middleware, openai, openai-sandbox, claude, kimi); hand-built graph and a Deep Agent
    without middleware() left out as a typed gap. STILL FAILING: the bench SandboxAgent skills test and
    the [team] case of tests/contract/test_native_claude.py. Do not merge as is.
- fix-graph-context (head 7df6e165) — DO NOT MERGE AS IS: full tests/unit gave 549 failed (stand-in
  runtimes without an agent hit the new has_tool). Done with their own tests: date line, schedule facts
  and outputs note from the tools a graph binds; "history above" reworded; a graph run that takes no
  answer is told not to call ask_user and the refusal no longer says "nobody is here". Untouched: picker
  tools wording, closing answer at the step limit, freshness marks on graph.
- fix-conflicts-guard (head ebeaa513) — PARTIAL, do not merge without running the suites: fixed C27
  (telemetry.SHELLS lists exec_command, PowerShell, REPL so save_as is not offered beside a framework
  shell; one expectation changed in test_query_export.py) and C47 (click-turn text no longer says "on
  view"); new tests/integration/test_request_texts.py runs six guards on 10 arms x 4 scenarios with
  strict xfails tagged by conflict id. The guard file was NOT rerun after its last edit; tests/unit,
  tests/contract, goldens, ruff, typecheck, budgets NOT run. Triage of all open conflicts:
  verdicts/conflicts-triage.md.

## What the paid experiments showed (real Haiku)
- E1, Claude, 20 reworded skill cases x3 per variant, "right skill opened before the first data tool and
  passed": all tools up front (main today) 30/60; the team's data tools deferred 46/60; deferred plus a
  team-written MCP server instruction 55/60. Control (29 ordinary skill cases) held. The up-front loading
  came from commits 54d08c3d and 05dc6336.
- E2, skills note wording on react, langgraph, openai, 60 runs per arm per variant: today 164/180,
  candidate 176/180 (+6.7 points, p 0.0025). Pre-set criterion was +10: not met, wording kept.
- Captures: Kimi opens skills (53/60 on the same cases). Asking 4 cases x3: Claude 2/12 with its own
  question tool, 3/12 with the harness ask_user; Kimi 0/12 and 4/12. By an "asked and recommended
  correctly in any channel" measure those runs score 36/36: the model asks in reply text. Schedules 3
  cases x3: Claude 9/9, Kimi 8/9.
- Running when this was written, results not read: E3 (asking rule in ask_user's description), E6
  (outputs rule in sandbox_exec's description), N1 (does deferring Claude's tools cost data questions).
  Prepared, not run: N2-N5 (scripts/ab/README2.md).

## Findings (verdicts/)
REGISTER.md is the running log. r10-all-failures-frameworks.md and r10-all-failures-cli.md: a verdict for
every failing row of the regression cycle. skills-, asking-, reasoning-root-cause.md: what the model was
given and did. instruction-conflicts.md: 48 conflicting instructions across adapters, 39 open.
cli-native-channels.md: how Claude Code and Kimi natively take instructions (sourced).
instruction-design-research.md: sourced findings, a proposed design, the A/B plan.
t9b-full-verified.md, t10-probe-verified.md, t3-*.md: the UI grids and probes.

## Open, not started
Hand-built graph run context (finish the branch); figures check (finish the branch); the 39 open
conflicts and the guard tests; Claude prompt via preset+append and Kimi SYSTEM.md (not established that
SYSTEM.md works under kimi acp: experiment N5); Claude Write-vs-Bash approval rule; one rule for a vague
schedule request; whether a correct question asked in reply text counts; about 45 benchmark checks that
reject right answers and at least one that passes wrong ones; the remote test double shares the host
disk (hides file-delivery faults for CLI arms); paid regression slice and UI grids on the new main
(not run since the fixes); Langfuse end-to-end check (parked by the owner); MCP Apps scope.
