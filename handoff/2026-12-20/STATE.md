# State on 2026-12-20 (for the next session)

agent-harness main is `02226cf7`. Each folder beside this file holds one local branch as patches
against that main: apply with `git am handoff/2026-12-20/<branch>/*.patch` on a branch cut from
`02226cf7`.

## On main since 16 December

| Commit | Change |
|---|---|
| `d713666c` | Skills note reworded (A/B winner, 176/180 against 164/180). |
| `e202b35d` | Asking bench: a correct question asked in the reply counts as correct. |
| `7c0557bb` | `schedule_task` says what a vague ask is. |
| `17671190` | Typecheck: 4 GB heap for the type checker (runner image change). |
| `02226cf7` | Run overhead: the closing task starts at once; a journal default without a factory. |

GitHub CI on `02226cf7` when this was written: 20 jobs passed, 0 failed, the two matrix jobs
still running. The timing benchmark (`checks (Python 3.12)`), red since `17671190`, passes.

## Local branches (patches here)

| Branch | State | Owner's word |
|---|---|---|
| `without-results` | Finished by the agent, 2 commits on `02226cf7`; its shards and coverage gate passed (its figures). My full CI running. | Build it: `without={"results"}` gives the framework's native handling, no `read_file`/`query_result`, no UI piece. Test every adapter with and without. |
| `claude-agent-tools` | 1 commit on `02226cf7`. Lint, typecheck, docs pass; shards not all run; full CI not run. | Enable `SendMessage`, `ListAgents`, `TeamCreate`, `TeamDelete` on Claude. |
| `fix-claude-write-policy` | 15 commits on `17671190`. Local CI passed except one matrix part killed by memory. | NOT to go to main: keep Claude's and Kimi's current behaviour (the user is asked). Shelved. |

## Paid runs (Haiku)

Blocked since the week of 14 December: a Console API key is refused inside a cloud session
(HTTP 403 "Access restricted by network policy"). The documented fixes: run outside the session
(own machine, CI), or the claude.ai setting "Allow API keys and sign-ins from any organization",
then about 15 minutes and a new session. The key file in the old container is invalid (401).
A new key goes in the environment's settings as `ANTHROPIC_API_KEY`, never in chat.

Waiting on a working key: the regression check on main against r10, every adapter with and
without `results`, the four Claude tools on the real CLI, experiment Q1 (query_result withheld).
Spend so far about 117-120 of 145 USD.

## Open with the owner

* The schedule confirmation of `1e74ee59` (asks about details the user stated when the model
  marks them inferred): recommended to keep; no answer yet.
* The `ask_user` override for Claude and Kimi has no public entry point: remove it or leave it.
* Run overhead is still about 1.6-1.7 times the 28 November baseline from features; the gate is
  tight. Re-measuring the baseline is the owner's decision.

## Not verified

* How a real model behaves without `read_file` and `query_result`.
* The real Claude CLI with the four tools enabled (what `ListAgents` shows on a shared worker,
  a background sub-agent resumed by `SendMessage`).
