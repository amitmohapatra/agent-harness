# The whole real-model plan, in trigger order

Each row is one push of `handoff/haiku/trigger.txt` (a line `stage: N`, and the `args:` line
shown, if any). To run the set on code that is not yet on main, add `--code <name>` to every
args line: `<name>` is a folder of `handoff/2026-12-20/` holding `*.patch`; run.sh applies them on
`MAIN_SHA` in a worktree of its own and every record says `code: <name>`. Stage 3 and stage 8's
S3 run on the claude-agent-tools patch regardless (that is what they test).

Haiku only. The caps are runaway guards (about 3 times the estimate; `--cap N` replaces one, at
most 60), not budgets. The cost and time figures are estimates from earlier paid runs (stage 7:
$0.008 and about 25 s a run; r10's own cost for stage 4's part B); a prompt over 100k tokens is
charged 5 times, which is where stage 2b's small size and stage 10's M6/M1R spend.

| # | trigger | args | what | runs | est. USD | est. minutes | cap |
|---|---|---|---|---|---|---|---|
| 1 | `stage: 1` | | the file to the user, results on/off | 10 + 5/5 per variant | 0.6 | 20 | 6 |
| 2 | `stage: 1b` | | HTML file, every arm, P and S (a delivery class) | 5 | 1.1 | 40 | 6 |
| 3 | `stage: 2` | | every arm, one large result | 3 | 0.7 | 20 | 6 |
| 4 | `stage: 2b` | `--sizes medium` | 0.3 MB, every arm x 5 questions (the HTML report too) x results on/off | 2 | 4 | 100 | 40 |
| 5 | `stage: 2b` | `--sizes small` | 0.5 MB, the same (over 100k tokens with results off: 5x) | 2 | 22 | 110 | 40 |
| 6 | `stage: 2b` | `--sizes large` | 2 MB, the same; a context overflow is its own outcome | 2 | 2 | 110 | 40 |
| 7 | `stage: 3` | | two users on one worker (claude-agent-tools) | 3 | 0.3 | 10 | 4 |
| 8 | `stage: 4` | | part A (20 cases) + part B share 1/6 | 1 | 3.2 | 150 | 20 |
| 9-13 | `stage: 4` | `--parts B --b-part K/6` (K = 2..6) | part B shares: every complex case r10 ran (321 cases, 2,698 arm-cases), r10 verdict beside, TEST faults marked | 1 | 2.3 each | 120 each | 20 |
| 14 | `stage: 5` | | the QBR report from two large JSONs | 3 | 1.3 | 45 | 15 |
| 15 | `stage: 6` | | path robustness, every arm x W1-W6, R1 (a delivery class) | 5 rounds | 3.3 | 165 | 12 |
| 16 | `stage: 7` | | skills end to end, K1-K8 | 3 | 2.0 | 75 | 12 |
| 17 | `stage: 7b` | | every skill source x every place commands run | 3 | 3.3 | 110 | 15 |
| 18 | `stage: 8` | | questions, skill choice, sub-agents, planning, artifacts; S3 | 3 | 4 | 100 | 20 |
| 19 | `stage: 9` | | schedules: creating cases 5 runs, date cases 3 | 5 / 3 | 2.4 | 100 | 6 |
| 20 | `stage: 10` | `--cases M1,M2,M3,M4,M5` | context management at small limits | 3 | 3 | 200 | 36 |
| 21 | `stage: 10` | `--cases M6,M1R` | the real window: M6 overflow where nothing manages it; M1 where something does | 1 | 9 | 120 | 36 |

Whole plan: about **74 USD** and about **35 hours** of jobs (one at a time: the workflow runs one
paid job at a time; each job is limited to 350 minutes). Order: cheap and broad first (1 to 3),
then the long ones; 2b and 4 split so a failure in one share loses nothing of the others.

Reading the results: each job's artifact `haiku-stage-<N>` holds the records (`*.jsonl`), the
tables (`*.md`, also on the job's summary page) and the Details of every run that did not fully
pass. A table cell is `n/N`: of N runs, n passed.
