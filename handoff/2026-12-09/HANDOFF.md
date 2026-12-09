# Handoff, 2026-12-09

Work saved when the session's remaining usage ran low. This branch is a side
branch for safekeeping; nothing in this folder is meant for `main`.

## Where things are

| What | Where | State |
|---|---|---|
| Code headed for `main` | PR #327, branch `claude/amazing-meitner-22ul02` | Head `22623a4c` was green in CI. It must not go to `main` alone: it makes host isolation the default shell (commit `ea95624f`). The owner decided to revert that part to how `main` has it. |
| Deep Agents wiring fixes | `claude/amazing-meitner-22ul02-wip-deep-fix` | One finished commit (saved large results readable from the shell) plus one WIP commit (files under `/outputs/`, notes, told-path tests). Unreviewed. |
| Claude and Kimi fixes | `claude/amazing-meitner-22ul02-wip-cli-fix` | One WIP commit (saved results and kept files as real files on the CLI's disk). Unfinished, unreviewed. |
| Scorer fixes | `claude/amazing-meitner-22ul02-wip-bench-fix` | One WIP commit, just started (tests for P1 to P4). |
| Audit reports, round tools, recorded results | this folder | Complete for batches A and B. |

## Owner's decisions (2026-12-09)

1. Host isolation: "Revert and make similar like main." Not the default, no new
   option, no new fallback chain. The container sandbox and "host execution
   denied" stay as they are on the PR branch. `main`'s own host fallback (used
   only when a sandbox is asked for and no Docker runs) stays as `main` has it.
2. The harness must not be the blocker on any adapter; permissions are handled
   internally; no step for an operator.
3. Kimi keeps one process per conversation (required), with an idle expiry
   like Claude's bridge. A fix that only works inside the sandbox is acceptable.
4. Scores: nothing wrong may stand; every score is recalculated in one pass
   for all adapters. Six scoring rules were put to the owner and are not yet
   answered (see `audit/scoring.md`, "Decisions").

## What the audits found (read these first)

- `audit/sandbox-files.md`: the file-save refusals. Cause: the isolation
  layer, made the default on the PR branch, hands the model a workspace path
  under a folder the run's user cannot enter.
- `audit/react-deep.md`: on the Deep Agents arms a large tool result is saved
  where the shell cannot read it; file tools and the shell are two file
  areas; one of our notes misleads the model.
- `audit/claude-kimi.md`: saved results and kept files are not real files on
  the CLI's disk; Claude Code saves 50k to 80k results before our cut; the step
  cap ends differently; Kimi restarts every turn (about 2.6 s per turn); the
  benchmark ran both CLIs unconfined in one shared folder.
- `audit/scoring.md`: recorded scores reproduce exactly (1,208 turns). Of 74
  fails: 14 scorer bugs, 13 case-versus-rubric conflicts, 5 right, 42 need
  the owner's rule. Two wrong passes. `audit/rescore/` holds the rescoring
  script and a patched scorer copy with fixes P1 to P7.

## The paid comparison

- Held by a stop file after complex batches A and B at `9e182d11`
  (Haiku, memory off, 8 adapters). Spent 2.60 USD of the 48 USD limit.
- A and B are evidence only, not the final table: every adapter was hit by
  at least one harness fault or scoring fault.
- `round/report/` has the per-question table (input, output, score, cost,
  latency) and the blocker scan (`blockers.md`): 89 refused-path errors over
  33 turns in batch A, only 3 of them marked failed.
- `round/bin/` has the launchers, the acceptance gate with the blocker scan,
  the ledger and the report builder. The request dumps (`run.requests.jsonl.gz`)
  were left out for size; they were on the session's disk only.

## Next steps, in order

1. Finish the revert of host isolation to `main`'s state on the PR branch,
   CI all green, fast-forward `main`.
2. Finish and review the three fix branches, each with tests that fail first,
   and a test for every path the model is told.
3. Finish the scorer fixes and close the recording gaps so any run can be
   rescored from its own folder.
4. Get the owner's six scoring rules.
5. Rerun the whole comparison on all 8 adapters at one fixed commit, rescore
   in one pass, and publish the report under `benchmark/cost/results/`.

## Reminders owed to the owner

- Rotate the Haiku API key used for this round.
- This session's machine had leftovers of no lasting value (`/notes.txt`,
  `/groupB.log`, `/var/lib/trellis` with owner-only access).
