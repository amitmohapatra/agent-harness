# Paid Haiku checks (GitHub Actions)

`.github/workflows/haiku.yml` runs one stage per push to this branch that touches
`handoff/haiku/`. The stage is the `stage:` line of `trigger.txt`:

| trigger.txt | what | code | cap |
|---|---|---|---|
| `stage: 1` | HTML file from a skill, Claude adapter, real CLI: variants A and B x10, then x5 results on + x5 `without={"results"}` | main | 1 USD (both parts) |
| `stage: 1b` | an HTML file for the user on every arm (11): case P (figures in the message, no skill) and case S (skill variant A), x5, with what each arm has to write files | main | 2 USD |
| `stage: 2` | every arm (11), a 5,000-row table, results on and off, x3 | main | 4 USD |
| `stage: 2b` | every arm, a nested JSON result of 0.3 MB (every arm), 0.5 and 2 MB (claude, react), 4 questions and an HTML report, results on and off | main | 4 USD |
| `stage: 3` | Claude Code's SendMessage / ListAgents on the real CLI, and two users on one worker | main + claude-agent-tools | 1 USD |
| `stage: 4` | part A: 20 cases a arm that passed in r10; part B: 20 complex cases (whatif, long multi-step, data, multihop...); once each, compared with r10 per case, r10 TEST faults not counted | main | 6 USD |
| `stage: 5` | every arm, a templated business review (KPIs, two tables, a 12-bar trend, findings) from two big JSON results (0.29 + 0.15 MB), results on and off, x2 | main | 3 USD |
| `stage: 6` | path robustness: the file, or a truthful word, never a silent loss (W1-W6 writes, R1 read-back across a restart), every arm, round by round (earlier records name main or graph-fix) | main | 3 USD |
| `stage: 7` | skills end to end (skills7/core: four skill folders with scripts, references, examples, a template): K1-K8, each arm given skills as a deployment does, checked as a UI reads them | main | 5 USD |
| `stage: 7b` | stage 7's skill from every source (disk, Bifrost double, a bucket store, Langfuse text, combine with a clash) in every place commands run (host, Docker with host commands denied, the remote-sandbox double, without code, Claude's own sandbox off); leftovers on the host | main | 3 USD |
| `stage: 10` | long conversations: who manages the context on each arm (framework own vs harness), limits made small by each one's setting (LangChain profile window, Claude Code auto-compact window and share, Kimi max context); M1 fact recall, M2 skill rule and notes, M3 kept result, M4 file across, M5 answered question | main | 2 USD |
| `stage: 8` | questions and skill choice (Q1-Q6, an EMEA skill that conflicts), sub-agents and handoffs each arm's own way (S1-S3, H1), planning (P1), artifacts HTML/CSV/Excel/PDF/PNG downloaded through the harness (A1-A6) | main; S3 on main + claude-agent-tools | 5 USD |
| `stage: 9` | schedules: one-off and recurring in two zones, a vague ask, a condition, list/move/cancel, a schedule fired (as the tests fire one) that makes the skill's file, the date | main | 2 USD |

An optional second line `args: ...` adds flags to the stage script (only letters, digits,
`-_,=. ` and spaces; never `--cap` or `--out`), e.g. `args: --arms graph,react --runs 3`.
Main is f6d2ec5c (it holds the graph fix; `--code main` is the one code); the patches in
`handoff/2026-12-20/claude-agent-tools` are applied on it for stage 3 and stage 8's S3.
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

    DRY=1 PY=<venv>/bin/python bash handoff/haiku/run.sh <stage> <main> <agent-tools> <out>

`stage4_select.py` is how `stage4_cases.json` was chosen from r10's `rep-final/questions.jsonl`
(a file of the earlier rounds, not in this repository); `fake_endpoint.py` stands in for the
model in stage 4's rehearsal.
