# Apple-to-apple comparison: hand-over

The paid comparison of the nine adapters has **not been run**. This folder is what the next
agent needs to run it: the plan (`PLAN.txt`), the launchers (`bin/`), the rules, the state of
`main`, and the open items. It lives on branch `claude/amazing-meitner-22ul02` only; it is not
part of `main`.

## What to measure

- Repository `amitmohapatra/agent-harness`, branch `main`. Take the commit `main` is at when you
  start and pin it as `EXPECT_SHA`. At hand-over `main` was at the commit named in the last
  section ("State of main").
- Nine arms, all alike: `react`, `react-deep`, `langgraph` (middleware), `graph`, `deepagents`,
  `openai`, `openai-sandbox` (SandboxAgent, needs Docker), `claude`, `kimi` (Kimi Code 2.8.1 only).
- Model: Haiku `claude-haiku-5-5` only. Memory off only (`without=["memory"]`; the runs service
  keeps `MEMORY_URL` set).

## Set up

The launchers were moved here from a scratch folder and their machine paths replaced by
settings. They compile (`python -m py_compile`) and pass `bash -n`, but **have never been run
from this location**: run the free smoke (PLAN.txt, section SMOKE) first.

| Setting | Meaning | Default |
|---|---|---|
| `A2A_HOME` | this folder (holds `bin/`, gets `out/`, `waves.txt`) | required |
| `CHECKOUT` | the agent-harness checkout to measure | required |
| `A2A_KEYFILE` | file holding the Anthropic key, mode 600 | required |
| `A2A_SCRATCH` | scratch folder for run roots | required |
| `A2A_PY` | Python of the checkout's venv | `$CHECKOUT/.venv/bin/python` |
| `A2A_KIMI_BIN` | the Kimi 2.8.1 binary | `/home/user/kimi281/bin/kimi` |
| `A2A_KIMI_PATH` | folder put first on PATH for Kimi | `/home/user/kimibin` |
| `A2A_DISK` | mount checked for free space | `/home/user` |

Then follow PLAN.txt from "0 SET UP": `EXPECT_SHA`, `LIMIT`, PATH without the real `claude`
CLI's node folder for free runs, and a file `$A2A_HOME/STOP` holds every paid launcher until it
is removed.

## Rules (the owner's, unchanged)

- Spend: the owner approved 50 USD in total; 2.6003 USD is already spent (round 1, on another
  machine). The ledger here starts at zero, so set `LIMIT=45.4` to keep the total under 48.
  No model but Haiku. No spend beyond that without the owner's word.
- The key goes in `A2A_KEYFILE` only. Never print it, log it or commit it. Redact
  `sk-ant-…` and `mk_…` in anything shown. Never print a whole environment or process arguments.
- At most 3 runner processes at once; never `claude` beside `kimi` (`wave.sh` refuses both).
- Every run folder name starts with `r2-`; a folder from another commit is never resumed.
- Never run `complex.py --scripted --adapter claude` (it would start the real CLI unpaid).
- Kimi: one at a time under `flock <A2A_KIMI_PATH>/.lock`, `KIMI_DISABLE_TELEMETRY=1
  KIMI_CODE_NO_AUTO_UPDATE=1`; no Kimi process left behind after a run.
- Memory service is parked: no memory code or config change. No agent-contracts change and no
  agent-runs change without the owner. PR 169 is not to be revived.
- A harness source change is named to the owner (what and why) before it goes to `main`. No
  merge on partial CI, no weakened test, no library patched, no forced push.
- Fixes are generic, never per case. After a fix: the targeted tests, then the comparison on the
  fixed commit (a new `r2-` name), so every arm is measured on the same code.

## What the comparison must cover

PLAN.txt lists the suites, categories, caps and order. The owner's requirements on top:

1. Every category on every arm: CA, CB, CC, CD, CE, native features, HITL (approve, ask,
   handoff, `hitl_end`), governance and layers, schedules, skills and `skill_tables`,
   deliverables (files and images downloadable at the UI layer), thread recall, run history.
2. Sandbox as a category: memory off without a sandbox, with the default sandbox, and with a
   custom/remote sandbox (PLAN.txt, SANDBOX).
3. Six real-model questions per arm (PLAN.txt, "Owner additions 2026-12-12"):
   the right tool among 40 with memory off; "compare with the previous run of this skill";
   "what did I ask two questions ago"; a plain question with no fitting skill;
   "why did you answer that?"; a typed against an untyped handoff.
4. Run history any-to-any: compare any two runs of a skill, schedule or tool result; first and
   previous question; which tools were used.
5. The owner's main concern: **did the model have all the context it needed**, not whether it
   then chose well. For every failed test decide harness fault or model fault, with evidence.

## The report

One row per test: arm, category, case, pass or fail, cause (harness or model), tokens in,
tokens out, latency, cost. Then per arm and per category totals (`bin/report.py`,
`bin/accept.py`, `bin/blockers.py`). Say what was verified and what was not. If the scorer is
found wrong, fix it and rescore everything; no wrong score stays in the report.

## What was verified before hand-over (free, scripted models)

- CI on `main`: checks, examples, tests (6 shards on Python 3.12 and 3.13), coverage, gates.
- Suites CI does not run, on f85fd806: bench 2 passed; live with Docker and local services 63
  passed; custom/remote sandbox 43 passed on all nine arms; scenarios 395 of 407 passed;
  features 192 of 193 passed; scripted long chats with memory off 241/241 on react, react-deep,
  deepagents, openai, openai-session and 60/60 on kimi.
- Scripted smoke on eight arms at 306fdc53: every category passes except the items below.
- Not verified: anything on a real model; the smoke on `claude`; Docker groups of the smoke.

## Open items

Found by the scenario suite (CI does not run it):

1. **Lost reply after a run's end is written. FIXED in the pipeline, not re-run on the stack.**
   Seen in `test_s08_schedules…fires_into_its_thread[openai_agents-fire]`. Once the end is
   written the run holds no lease, the worker's next heartbeat is refused and the claim loop
   cancelled what follows the end (transcript, outcome, hooks). Now that part is finished, for
   10 s at most (`pipeline._to_its_end`). Re-run the scenario on the service stack to confirm.
   Left open: a cancel that lands while the end write is in flight but already committed.
2. **CANCELLED reported where TIMEOUT is stored. FIXED in the pipeline, not re-run on the
   stack.** Seen in `test_s06_failure…ends_timeout[kimi]`. The run is now read back when the
   cancelled ending is refused, and TIMEOUT is returned when stored
   (`pipeline._timed_out_elsewhere`). Left open, owner decisions: the stream's final event,
   transcript and metrics still say CANCELLED; a run the store ended with ERROR is still
   reported CANCELLED (`tests/integration/test_kept_stops.py:107,126` require it).
3. **Queued memory writes dropped at close while the circuit is open. NOT fixed** (seen under
   load in `test_s04_approvals::test_one_question_per_call_under_concurrency`, 8 arms). The
   trigger was the memory service's 5 s deadline on a 4-CPU machine. Memory work is parked and
   the breaker is not to be changed: owner decision.

Test or environment, not the harness:

4. INV-9 counts the local sandbox's root `$TMPDIR/trellis-runs` as a leftover (first sandbox
   test in a fresh TMPDIR).
5. `test_mem_beliefs` MEM-04b expects one belief across conversations; the memory service now
   keeps beliefs per conversation.
6. `test_s14…stress_many_chats_on_three_servers` needs a larger machine (already documented).
7. `tests/scenarios/serve.py` crashes instead of skipping when `kimi` is not on PATH.

Scripted smoke and benchmark:

8. The scripted pass can hide a failed gold call. A check exists on local branch
   `gap-gold-check` (not pushed; it turns 14 unit tests red and needs rework). Cases it would
   flag: cando-01/-hi/-05 and layers-output on coding arms; native-shell `execute` refused on
   langgraph, graph, openai, openai-sandbox, kimi; carry-03/04 and advflow-04 on deepagents
   (`write_todos` not offered); bf3-past-02#1 and histx-03#1 (`memory_forget`); Kimi
   native-files, -plan, -plan-mode, -subagent; openai-sandbox native-handoff and -agent-tool;
   advscen-01/02/03 query errors.
9. histx-01#2 and histx-03#2 golds assume memory on; `test_bench_complex.py:382` pins the
   owner's earlier rule. Owner decision.
10. Framework step limits end adv_resource on graph (2 of 4) and openai (1 of 4); there is no
    per-arm accepted end. Owner decision.
11. react-deep long-flow-02 fails after Deep Agents summarises the chat.
12. Smaller: graph's first-message note uses only the toolbox; custom capability tools of a
    SandboxAgent are not listable before a run; `write_stdin` on a backend without a pty;
    shared uids across two isolation roots; `memory_search` wording overlaps `list_runs`;
    retention default unverified; Kimi live isolation needs a TMPDIR Kimi can read.

## Decisions taken on the owner's behalf

- The hour is told in the instructions (and the note for Claude and Kimi), not in the
  `schedule_task` description, so a tool definition never changes inside a session.
- SandboxAgent capability tools are listed through a stand-in session; `apply_patch` counts as
  a write.
- After a streamed sandbox run the adapter waits up to 30 s for the SDK's sandbox cleanup.
- The replay note carries a failed call's error text and the address of a cut result, and tells
  a run with `list_runs` how to read turns the note dropped (about 21 to 27 tokens per failed
  step or cut turn).
- Kimi is excluded from the bad-argument case; the restart case uses the durable checkpointer.
- Host isolation is off by default; isolation applies only where Docker is present.

## Parked by the owner (next round)

Stored model reasoning; refactoring; audit of unused code, docs and Swagger; allow-and-record
defaults; agent teams and Kimi swarm; Kimi process pooling; HostSandbox removal.

## Other hand-overs in the repository (read them too)

- `docs/research/handoff/SANDBOX-HANDOFF.md`: the Docker sandbox for many tenants. **This is a
  build job, not a check: nothing in its section 7 is built yet** (no `TRELLIS_SANDBOX_*`
  setting exists in `src`). It has its own fixed decisions (section 2), walls (section 5),
  final check (section 11) and stop rules (section 13); its note of 2026-12-09 says which
  parts no longer exist. No paid model run belongs to that job.
- `docs/agents/handoff.md`: where the platform stands and the phase-wise plan.
- `docs/research/handoff/REMAINING.md` (updated 2026-11-15, older than this round: check an
  item against `main` before acting on it) and `TEST_PLAN.md`.

## How to run the suites CI does not run

- Scenarios: `scripts/scenarios/stack.sh start`, then `stack.sh test` (needs PostgreSQL 16,
  redis, the memory-service and agent-runs checkouts). 407 tests; last result 395 passed.
- Features: the same script with its own `SCEN_HOME`, `SCEN_DB_MEM`, `SCEN_DB_RUNS`,
  `SCEN_TENANT=feat` and ports; the tests also need `FEAT_RUNS_LAUNCH`, `FEAT_RUNS_URL_2`,
  `FEAT_KEY_ALICE`, `FEAT_PLATFORM_KEY`. 193 tests; last result 192 passed.
- Run Kimi tests in a second pass with the Kimi binary on PATH, one at a time under the lock.

## State of main

See the commit message of the commit that added this folder: it names the `main` commit and
its CI result at hand-over.
