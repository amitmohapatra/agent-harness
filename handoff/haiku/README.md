# Paid Haiku checks (GitHub Actions)

`.github/workflows/haiku.yml` runs one stage per push to this branch that touches
`handoff/haiku/`. `trigger.txt` lists jobs: lines `stage: <id>`, each with an optional
`args:` line after it, and an optional first line `parallel: N` (at most 10); one push runs
them all as a job matrix (`matrix.py` checks the file; a last job prints one index of every
job). `PLAN.md` has the three waves:

| trigger.txt | what | code | cap |
|---|---|---|---|
| `stage: 1` | HTML file from a skill, Claude adapter, real CLI: variants A and B x10, then x5 results on + x5 `without={"results"}` | main | 6 USD (runaway guard) |
| `stage: 1b` | an HTML file for the user on every arm (11): case P (figures in the message, no skill) and case S (skill variant A), x5, with what each arm has to write files | main | 6 USD (runaway guard) |
| `stage: 2` | every arm (11), a 5,000-row table, results on and off, x3 | main | 6 USD (runaway guard) |
| `stage: 2b` | every arm x 0.3, 0.5 and 2 MB nested JSON (one size at a time) x 4 questions and an HTML report x results on and off, x2; a context overflow is its own outcome | main | 40 USD (runaway guard) |
| `stage: 3` | Claude Code's SendMessage / ListAgents on the real CLI, and two users on one worker | main + claude-agent-tools | 4 USD (runaway guard) |
| `stage: 4` | part A: 20 cases a arm that passed in r10; part B: every complex case r10 ran (321 cases, 2,698 arm-cases; `--b-part Kof6` shares, `--b sample` for the 20-case sample); once each, compared with r10 per case, r10 TEST faults not counted | main | 20 USD (runaway guard) |
| `stage: 5` | every arm, a templated business review (KPIs, two tables, a 12-bar trend, findings) from two big JSON results (0.29 + 0.15 MB), results on and off, x2 | main | 15 USD (runaway guard) |
| `stage: 6` | path robustness: the file, or a truthful word, never a silent loss (W1-W6 writes, R1 read-back across a restart), every arm, 5 rounds of one run | main | 12 USD (runaway guard) |
| `stage: 7` | skills end to end (skills7/core: four skill folders with scripts, references, examples, a template): K1-K8, each arm given skills as a deployment does, checked as a UI reads them | main | 12 USD (runaway guard) |
| `stage: 7b` | stage 7's skill from every source (disk, Bifrost double, a bucket store, Langfuse text, combine with a clash) in every place commands run (host, Docker with host commands denied, the remote-sandbox double, without code, Claude's own sandbox off); leftovers on the host | main | 15 USD (runaway guard) |
| `stage: 10` | long conversations: who manages the context on each arm (framework own vs harness), limits made small by each one's setting (LangChain profile window, Claude Code auto-compact window and share, Kimi max context); M1 fact recall, M2 skill rule and notes, M3 kept result, M4 file across, M5 answered question; M6, M6T, M6L the real 1,000,000-token window passed by one message, by a turn's tool results, and a long chat, where nothing manages it (what the user gets), M1R recall at each managed arm's real window | main | 36 USD (runaway guard) |
| `stage: 11` | four of the harness's own behaviours, once each, read from the run's events and requests: X1 a real call of `apply_patch`, not given, is answered (OpenAI `SandboxAgent`); X2 a chat past its window says the turns left out (OpenAI); X3 Kimi's own compaction is said; X4 Deep Agents' summary on `ReAct(backend=)`, the question ahead of it and no turn dropped; `--cases X1` for one | main | 0.3 USD (runaway guard) |
| `stage: 8` | questions and skill choice (Q1-Q6, an EMEA skill that conflicts), sub-agents and handoffs each arm's own way (S1-S3, H1), planning (P1), artifacts HTML/CSV/Excel/PDF/PNG downloaded through the harness (A1-A6) | main; S3 on main + claude-agent-tools | 20 USD (runaway guard) |
| `stage: 9` | schedules: one-off and recurring in two zones, a vague ask, a condition, list/move/cancel, a schedule fired (as the tests fire one) that makes the skill's file, the date | main | 6 USD (runaway guard) |

An optional second line `args: ...` adds flags to the stage script (only letters, digits,
`-_,=. ` and spaces; never `--out`), e.g. `args: --arms graph,react --runs 3`. `--cap N` (at
most 60) replaces the stage's runaway guard. Stage 6 takes `--rounds N`, stages 2b, 5 and 8
`--max-turns N` (the OpenAI arms; 60, or 0 for the SDK's own 10), stage 4 `--at-r10`. `--code <name>` runs the stage on main with the
patches of `handoff/2026-12-20/<name>/` applied (a folder that holds `*.patch`; each record says
`code`). Main is 06cb23ca, which holds the `consolidated` and `claude-agent-tools` patches already:
run it with no `--code`. On a main without it, claude-agent-tools is applied for stage 3 and stage
8's S3 (or `--code`'s own tree is used, when it holds that change).
Runs default to 3 a cell (5 for the delivery and path classes: 1b, 6, and stage 9's creating
cases); tables say n/N. `PLAN.md` is the whole plan in trigger order, with args, cost and time.
Every results-off run goes through `lib.results_mode`, the one place to change when the harness
decides results by its own rule.

Each stage writes its table to the job log and the job summary, and uploads `build/haiku/`
(per-run JSONL records, the table) as the artifact `haiku-stage-<n>`; the job log also gets a
Details block for every run that did not fully pass, and the JSONL itself (collapsed) when it
is under 300 KB. The model is
`claude-haiku-5-5` only. Spend is priced with `benchmark/cost/prices.py` (Anthropic's page as
read 2026-10-21 / 2026-12-06, not re-read); a run is not started once spent plus the estimated
run reaches the cap.

A run the model API refuses for billing (credit or spend limit) is VOID: in the records file and
the Details, in no table and no pass count (the index shows it apart); the stage starts no other
run, and `run.sh` stops the job with exit 75.
S1/S3: after the user's turn the rig holds the chat's thread stream open, as a UI does, until an
.html file comes, nothing works for the chat any more, or 900 s; each record's `followed` says which.

Model-free rehearsal, from a checkout of the stage's code (no key, no network):

    DRY=1 PY=<venv>/bin/python bash handoff/haiku/run.sh <stage> <main> <agent-tools> <out>

`stage4_select.py` is how `stage4_cases.json` was chosen from r10's `rep-final/questions.jsonl`
(a file of the earlier rounds, not in this repository); `fake_endpoint.py` stands in for the
model in stage 4's rehearsal.
