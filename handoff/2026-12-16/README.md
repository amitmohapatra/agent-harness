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

## Update 21:30 UTC — main and the owner's decisions
main = f356c792, GitHub CI 22 of 22 green. It adds the Claude tool-loading fix (b364f367: the team's
tools are left to Claude Code's tool search, the harness's own stay loaded) on top of the 15 commits.
Two timing checks failed on first attempt and passed on the single re-run (performance test on Python
3.12; test_result_routes::test_the_loop_goes_on_while_an_outline_and_a_page_are_read on 3.13) — open,
unexplained. N1 (Claude, 52 data questions): tools up front 147/147, deferred 129/131, about one more
model call per turn (3.05 vs 4.04), +12% cost per turn; runs short of the planned 156 a side.

Owner's decisions (16 Dec, in his words summarised; confirm item 2 before building):
1. A correct clarifying question asked in reply text is correct. The asking checks should accept it,
   reported separately from "asked through the question tool".
2. Claude's own Write outside its folder: the owner leans to the strict side for an enterprise product —
   keep the approval on Write, and the user should also see what Bash writes. NOT yet confirmed as a
   rule; note that a Bash write cannot be recognised reliably from the command text, so the strict rule
   needs the sandbox boundary (or an approval on shell commands that write outside the folder), not a
   text check.
3. A vague schedule request: the model should ask (offer choices). The asking note's "act and say the
   assumption" must not apply to schedule requests; make the two texts say one thing.
4. The skill-note wording that gained 6.7 points (E2: 164/180 -> 176/180, control held): take it, but
   test that it causes no regression before it goes to main (goldens will change: list them; rerun the
   skills suite and the pick-none control on the arms that use the harness note).

## Update 17 Dec 00:25 UTC
main = e202b35d: adds the skill-note wording (d713666c; E2: 164/180 -> 176/180, control held) and the
asking scorer accepting a correct question in reply text (e202b35d; channel recorded per row).
Not on main:
- schedule-vague-ask.bundle (d4c966da): schedule_task says what a vague ask is (4 goldens). Local suites
  pass (6389). HELD: the paid schedules suite on this commit (r11) shows 8 rows that passed in r10 and
  fail now (react skill, why-quiet-reported; claude skill, extend-march; kimi zone-said,
  cannot-competitor, why-quiet-reported, extend-march) against 10 that went fail -> pass. Suspect: the
  earlier commit 1e74ee59 (assumed schedule details always confirmed) asking users to confirm what they
  said. Under investigation: verdicts file r11-schedule-flips.md when written; repeats not yet run.
- fix-claude-write-policy.bundle: an own-tool write outside the run's folder is refused by policy with a
  typed message (Claude and Kimi), no question to the end user; about 90 existing tests still to be moved
  to "approval comes from a catalog rule". Finding: with no sandbox in its options (the default) Claude
  Code's own Bash can write anywhere the service's user can; only TRELLIS_HOST_EXECUTION=deny stops it.
  Owner to decide: refuse the unconfined shell by default (policy allows it explicitly) or keep the default.
