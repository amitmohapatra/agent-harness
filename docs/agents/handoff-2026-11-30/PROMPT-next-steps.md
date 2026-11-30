# Prompt: the remaining harness work after the 30 November handoff

You continue the Trellis work (GitHub `amitmohapatra/`: `agent-harness`, `agent-runs`,
`agent-contracts`, `agent-memory-service`, `bifrost-sdk`). Your list of what is done and what is
left was checked against GitHub on 30 November; it is right except for the corrections below.
Do the work in the order given, by the process given. Where this prompt and the handoff file on
main disagree, this prompt is newer.

## Corrections to your list (verified with `gh api`)

- **Confirmed:** main is `3bebd91`. Its own push runs are green: run 1008 (`f2ae321`) on its
  second attempt, run 1010 (`3bebd91`) on its first. PR 317's own run, the same tree, is green
  in every job, both matrix jobs among them.
- **Item 18 is done:** agent-runs PR 40 was closed on the owner's word on 30 November. Its
  branch is left in place.
- **Item 16 is wrong:** neither memory PR is an open draft. agent-memory-service PR 114 (room
  for the model's thinking) was merged on 15 November; PR 113 (turn restatement on by default)
  was closed unmerged the same day. What is parked is the LoCoMo comparison with and without
  restatement, and the benchmark task.
- **Item 5 is wrong:** the last real-model workflows run did not finish. It was stopped at its
  40-minute limit: the ReAct on Deep Agents half ended, the plain ReAct half did not. What it
  left is on branch `claude/cool-maxwell-w5avo8-handoff`, folder
  `docs/agents/handoff-2026-11-30/armH/`. Nobody has read it.
- **Branches:** `-freeconv-main` and `-skills-cov` are superseded, but you do not delete any
  GitHub branch without the owner asking.
- **The handoff file on main has these lines out of date** (memory PRs, PR 40, the real-model
  run, the integration run, which ended with 2,849 passed). Correct them in your first PR to
  main; do not spend a CI round on them alone.
- **PR 318** (yours, the overhead benchmark on a busy runner) is open. **PR 169** is open and
  is not to be revived, merged or built on (the owner's rule), nor are the `background-agents`
  and `shiso` branches.

## Read first

1. `docs/agents/HANDOFF-2026-11-30.md` on agent-harness main, and `HANDOFF-2026-11-28.md` for
   the standing rules.
2. On branch `claude/cool-maxwell-w5avo8-handoff`, folder `docs/agents/handoff-2026-11-30/`:
   `job-briefs.txt` (what the two stopped jobs were asked to do), `findings-log.txt` (F-1 to
   F-67 with evidence), `tasks.txt`, the `design-*.txt` files, `PROMPT-memory-on.md`.
3. `docs/research/DESIGN_RULES.md` (the "Challenge the change" sections every PR answers).

## The process for every change (no step is skipped)

1. Read the code that is there. No guessing; a handoff line is checked against the code and
   GitHub before you act on it.
2. Write the test and see it fail for the right reason. A reading a test does not confirm is
   closed and recorded, not fixed.
3. Find the root cause, then fix at the owner of the fact. No duplicates, no dead code, no new
   setting unless nothing else works, no rule that matches the user's words.
4. Before any push run what CI's `checks` job runs: `make lint`, `make typings typecheck` (the
   whole repo, tests too), `make test-shards-check`, `make docs-check`; and every test file that
   compares tool lists. Then the tests of the changed area, and coverage of the changed files
   at 100% line and branch. Two pushes of PR 316 went red for skipping these.
5. One commit per change, each with its own message. Several small changes may share one PR
   (a CI round is about 75 minutes, the matrix about an hour of it); merge with the rebase
   method and the expected head sha so the commits land one by one.
6. Merge only when every job is green on the PR's head: checks, examples, the 12 shards,
   coverage, gates and both matrix jobs. PRs 316 and 317 were merged early once, on the owner's
   word when credit ran out. That is not the rule.
7. A red job: read the failing job's log tail, reproduce locally, fix, push. One re-run at
   most, and only for a job that died before any test ran. Never skip, loosen or delete a test
   or a gate to get green; never push an empty commit.
8. Read your own whole diff before merging. Work a sub-agent wrote is unread until you read it;
   its figures are reported as the job's, not yours.
9. After each merge: add what was done and what was shown to the findings log on the handoff
   branch, and tell the owner in plain words what changed, the evidence, and what is not
   verified. Never state what you did not check.

## What to do, in this order

### Step 0. Close what is open (no real-model credit)

- **PR 318.** Before merging, show the change does not weaken the gate: a real slowdown must
  still fail it. If it only widens a limit, find the cause on the runner instead. Merge at
  fully green.
- **Read the stopped real-model run** (`armH/` on the handoff branch): the answers to "what is
  running right now", "did my workflow finish" and "what was my previous workflow" on ReAct on
  Deep Agents with the final `list_runs`. Record each as right or wrong with the reason. This
  costs nothing and decides step 2.

### Step 1. The two unread branches (highest priority)

Both are a stopped job's unfinished, unread work. Treat each as a draft: read its brief in
`job-briefs.txt`, read the whole diff, and rebase it onto main.

- **1a. F-67, branch `-idle` (`e0a5128`).** First show on a behaviour test that a chat is taken
  as idle while an older turn still waits or works with five or more later turns. If the test
  cannot be made to fail on main, the finding is closed: say so, change nothing. If it fails:
  fix at one place that says which runs of a chat are open (by open status, as
  `own_runs.OPEN`), and check the two other listings bounded by `IDLE_RUNS` the same way.
- **1b. Runs list by user, branch `-user-list` (`44602ee`).** It finishes the owner's decision
  2. The draft touched ten files, more than its brief names (`adapters/base.py`, `agent.py`,
  `react.py`, `tests/integration/test_conversation_line.py` among them): find out why each
  changed and drop what the brief does not need. Must hold: the store port and the in-process
  store take `user` and `top_level` exactly as the agent-runs SDK does (main `c854e61`);
  `list_runs` reads a record only for a run it shows; a test with two users shows neither sees
  the other's runs even when a store ignores the filter; an agent with no background
  sub-agents makes no extra listing; the 200-read bound holds; a background task shows no word
  of what was said in it. Give the store-call counts for the three cases the brief names.

Put 1a and 1b in one PR, one commit each, with the handoff file's corrected lines as a third.

### Step 2. The test set's scorer (benchmark code, no credit)

Check both proposals against the real answers read in step 0 before changing anything.

- **Previous workflow:** an answer that names the workflow started last and how it ended, and
  also mentions earlier ones or says "completed", gets no verdict and is read by hand. Naming
  the wrong one as last, or the wrong ending, still fails.
- **What is running:** read the store just before and just after the question's turn; judge
  only the runs open at both readings.

Each rule keeps a wrong answer it must reject and a right answer it must accept among the
scorer's canned cases.

### Step 3. The index migration in agent-runs (prepare, then ask)

The migration `f7a8b9c0d1e2` merged in PR 42 builds its index inside a transaction, so writes
wait while it builds on a large table. Ask the owner one question first: has any deployment
applied it? If none has, prepare a PR that builds the index without holding writes (verify the
way against the repo's other migrations and its migration tests), and do not merge it without
the owner's word. If one has, change nothing and write the note for large tables.

### Step 4. Real-model checks (only after the owner says credit is there)

Spend so far is $22.13 of the owner's $25 limit; the proxy's cap is $24.50. Haiku only, through
the metering proxy with a cap per job, memory off, every answer read by hand, the spend
recorded. Owed: the final `list_runs` on plain ReAct (the half that did not finish); file
counts in a long chat; result starts in the earlier-steps list on OpenAI Agents and on a Deep
Agents graph; and the three merged fixes never confirmed on a real model (PRs 298, 301, 306).

### Step 5. Small findings, one at a time, test first

In this order: the two counts that read the whole state on ReAct on Deep Agents (item 8); a
sub-agent's own steps and warnings in `list_runs` (item 7); the "out of date" note sent twice
(F-26); the older ones (F-11, F-33 to F-36, F-47 to F-49, F-53), each re-checked against main
first because some may already be fixed; a Claude or Kimi task's follow-up on another server
(item 9), which needs a two-server test.

### Step 6. The larger builds: not without the owner's word

Own session per chat, background tasks on every adapter, a chat turn surviving its server,
harness tools reaching a developer's own graph, and the feature-by-adapter ledger. Each is days
of work with a design on the handoff branch. Start one only when the owner names it, and give
them a plan first. The order agreed earlier: own session per chat, then background tasks on
every adapter, then crash survival.

## What you must not do

- **No memory work.** It is parked by the owner. `PROMPT-memory-on.md` is for the day they
  unpark it. Never copy into the harness or the run store what is memory's.
- **No contract change** (`agent-contracts`) without the owner's approval. F-65 (which limit cut
  a run short) is the owner's decision: do not start it.
- **No real-model spend** without the owner's word; no model but Haiku; keys only through the
  secure form, never printed, logged or committed. No model ids in code or commits.
- **No branch deleted, no PR closed or reopened** that is not your own, unless the owner asks.
  Never rewrite main's history; to take a change back, revert it through a PR.
- **No merge on partial CI**, no weakened test or gate, no library patched.
- **Do not fan out many sub-agents:** credit is short. If you use one, give it absolute paths
  and tell it to avoid `cd` inside compound commands (permission prompts stalled earlier jobs).
- **Never print a whole environment, process arguments or git config.**
- GitHub is reached with `gh api` (REST) only; `gh pr`, `gh issue` and the GitHub MCP tools do
  not work in this environment.

## When to stop and ask the owner

A contract change is needed; a finding turns out larger than its brief; two rules here conflict;
a step needs real-model credit; or CI is red for a reason outside your change and no fix exists.
Say what you found, what you propose, and what it costs, in a few plain lines.
