# Paid Haiku checks (GitHub Actions)

`.github/workflows/haiku.yml` runs one stage per push to this branch that touches
`handoff/haiku/`. The stage is the `stage:` line of `trigger.txt`:

| trigger.txt | what | code | cap |
|---|---|---|---|
| `stage: 1` | HTML file from a skill, Claude adapter, real CLI: variants A and B x10 on main, then x5 results on + x5 `without={"results"}` on the without-results code | main; main + without-results | 1 USD (both parts) |
| `stage: 1b` | an HTML file for the user on every arm (11): case P (figures in the message, no skill) and case S (skill variant A), x5, with what each arm has to write files | main | 2 USD |
| `stage: 2` | every arm (11), a 5,000-row table, results on and off, x3 | main + without-results | 4 USD |
| `stage: 2b` | every arm, a nested JSON result of 0.5 MB and 2 MB, 4 questions, results on and off, x2 | main + without-results | 4 USD |
| `stage: 3` | Claude Code's SendMessage / ListAgents on the real CLI | main + claude-agent-tools | 1 USD |
| `stage: 4` | 20 cases a arm that passed in r10, once each, compared per case | main | 4 USD |
| `stage: 5` | every arm, a templated business review (KPIs, two tables, a 12-bar trend, findings) from two big JSON results (0.29 + 0.15 MB), results on and off, x2 | main + without-results | 3 USD |

An optional second line `args: ...` adds flags to the stage script (only letters, digits,
`-_,=. ` and spaces; never `--cap` or `--out`), e.g. `args: --arms graph,react --runs 3`.

Each stage writes its table to the job log and the job summary, and uploads `build/haiku/`
(per-run JSONL records, the table) as the artifact `haiku-stage-<n>`; the job log also gets a
Details block for every run that did not fully pass, and the JSONL itself (collapsed) when it
is under 300 KB. The model is
`claude-haiku-5-5` only. Spend is priced with `benchmark/cost/prices.py` (Anthropic's page as
read 2026-10-21 / 2026-12-06, not re-read); a run is not started once spent plus the estimated
run reaches the cap.

Model-free rehearsal, from a checkout of the stage's code (no key, no network):

    DRY=1 PY=<venv>/bin/python bash handoff/haiku/run.sh <stage> <main> <without-results> <agent-tools> <out>

`stage4_select.py` is how `stage4_cases.json` was chosen from r10's `rep-final/questions.jsonl`
(a file of the earlier rounds, not in this repository); `fake_endpoint.py` stands in for the
model in stage 4's rehearsal.
