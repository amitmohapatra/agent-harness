# Paid Haiku checks (GitHub Actions)

`.github/workflows/haiku.yml` runs one stage per push to this branch that touches
`handoff/haiku/`. The stage is the `stage:` line of `trigger.txt`:

| trigger.txt | what | code | cap |
|---|---|---|---|
| `stage: 1` | HTML file from a skill, Claude adapter, real CLI: variants A and B x10, then x5 results on + x5 `without={"results"}` | main | 1 USD (both parts) |
| `stage: 1b` | an HTML file for the user on every arm (11): case P (figures in the message, no skill) and case S (skill variant A), x5, with what each arm has to write files | main, or `--code graph-fix` | 2 USD |
| `stage: 2` | every arm (11), a 5,000-row table, results on and off, x3 | main | 4 USD |
| `stage: 2b` | every arm, a nested JSON result of 0.3 MB (every arm), 0.5 and 2 MB (claude, react), 4 questions and an HTML report, results on and off | main | 4 USD |
| `stage: 3` | Claude Code's SendMessage / ListAgents on the real CLI, and two users on one worker | main + claude-agent-tools | 1 USD |
| `stage: 4` | 20 cases a arm that passed in r10, once each, compared per case | main | 4 USD |
| `stage: 5` | every arm, a templated business review (KPIs, two tables, a 12-bar trend, findings) from two big JSON results (0.29 + 0.15 MB), results on and off, x2 | main | 3 USD |
| `stage: 6` | path robustness: the file, or a truthful word, never a silent loss (W1-W6 writes, R1 read-back across a restart), every arm, round by round on main then on the graph fix | main and main + fix-graph-outputs-note | 3 USD |

An optional second line `args: ...` adds flags to the stage script (only letters, digits,
`-_,=. ` and spaces; never `--cap` or `--out`), e.g. `args: --arms graph,react --runs 3`.
`--code main` or `--code graph-fix` (stages 1b and 6) picks the checkout. Main is 479646ce; the
patches in `handoff/2026-12-20/claude-agent-tools` and `fix-graph-outputs-note` are applied on it.
Every results-off run goes through `lib.results_mode`, the one place to change when the harness
decides results by its own rule.

Each stage writes its table to the job log and the job summary, and uploads `build/haiku/`
(per-run JSONL records, the table) as the artifact `haiku-stage-<n>`; the job log also gets a
Details block for every run that did not fully pass, and the JSONL itself (collapsed) when it
is under 300 KB. The model is
`claude-haiku-5-5` only. Spend is priced with `benchmark/cost/prices.py` (Anthropic's page as
read 2026-10-21 / 2026-12-06, not re-read); a run is not started once spent plus the estimated
run reaches the cap.

Model-free rehearsal, from a checkout of the stage's code (no key, no network):

    DRY=1 PY=<venv>/bin/python bash handoff/haiku/run.sh <stage> <main> <agent-tools> <graph-fix> <out>

`stage4_select.py` is how `stage4_cases.json` was chosen from r10's `rep-final/questions.jsonl`
(a file of the earlier rounds, not in this repository); `fake_endpoint.py` stands in for the
model in stage 4's rehearsal.
