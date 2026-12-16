# r10 vs r7: Haiku regression cycle judgement (six framework arms; CLI lane pending)

Code under judgment: r10 = /home/user/cyc @b4f6dc79 (harness views removed, large results kept by reference). Baseline: r7 = @0b237725. r9 = @09eaf493 (partial, mid-way code).
Scope: react, langgraph, graph, react-deep, deepagents, openai (all r10 lanes F1/F2 finished, `lane F1 done 05:15:02`, `lane F2 done 05:17:16` in logs/queue.log).
**CLI arms (claude, openai-sandbox, kimi): PENDING** — the CLI lane was relaunched and is still running; nothing of it is judged here.

Method. Rows: `bin/report.py --out <scratch>` run at 05:21 UTC on $A2A_HOME/out (39,211 rows; written to the scratchpad, the shared `report/` was not overwritten). A row is scored when `passed` is True/False; pass = `passed=True` (the tally.sh rule). Same tool, same rule, for r7, r9 and r10.
Read-only; no model call; no repo touched.

## 1. Pass rates per arm × suite (rows passed/total, %)

Recomputed r7 with the same tool: **identical to the register's figures** for the six arms (deepagents 98.8, react-deep 98.7, react 98.2, langgraph 98.1, openai 97.0, graph 95.0) and for openai-sandbox 97.8 and claude 96.7 (817/845). kimi recomputes to 96.3 (815/846) — the register's 96.2 (768/798) was taken before kimi's cxA finished.
Caveat (measurement): r7 rows were scored at run time by the 0b237725 scorer; r10 rows by the b4f6dc79 scorer, which carries the PR-2 scorer fixes (T1–T14, `git log 0b237725..b4f6dc79 -- benchmark/`: 21 scorer commits). See 1b for r7 rescored with the r10 scorer.

| arm | suite | r7 | r9 | r10 | Δ pass (r10−r7) |
|---|---|---|---|---|---|
| react | cxD | 140/142 (98.6) | 140/142 (98.6) | 139/142 (97.9) | -1 |
| react | cxC | 129/133 (97.0) | 130/133 (97.7) | 129/133 (97.0) | 0 |
| react | cxE | 45/45 (100.0) | 45/45 (100.0) | 45/45 (100.0) | 0 |
| react | cxA | 78/80 (97.5) | – | 80/80 (100.0) | 2 |
| react | cxB | 71/71 (100.0) | – | 70/71 (98.6) | -1 |
| react | st | 11/11 (100.0) | 10/11 (90.9) | 10/11 (90.9) | -1 |
| react | schedules | 156/159 (98.1) | 158/159 (99.4) | 156/159 (98.1) | 0 |
| react | skills | 79/82 (96.3) | – | 81/82 (98.8) | 2 |
| react | asking | 58/59 (98.3) | – | 56/59 (94.9) | -2 |
| react | tr | 46/46 (100.0) | – | 46/46 (100.0) | 0 |
| react | nhl | 10/10 (100.0) | – | 10/10 (100.0) | 0 |
| react | he | 1/1 (100.0) | – | 1/1 (100.0) | 0 |
| react | deliv | 4/4 (100.0) | – | 4/4 (100.0) | 0 |
| react | nocode | 24/24 (100.0) | – | 22/24 (91.7) | -2 |
| react | nocoden | 5/5 (100.0) | – | 5/5 (100.0) | 0 |
| react | nocodest | 11/11 (100.0) | – | 9/11 (81.8) | -2 |
| react | remote | 23/24 (95.8) | – | 24/24 (100.0) | 1 |
| react | remoten | 6/6 (100.0) | – | 6/6 (100.0) | 0 |
| react | remotest | 11/11 (100.0) | – | 11/11 (100.0) | 0 |
| langgraph | cxD | 139/142 (97.9) | 138/142 (97.2) | 140/142 (98.6) | 1 |
| langgraph | cxC | 128/133 (96.2) | 127/133 (95.5) | 130/133 (97.7) | 2 |
| langgraph | cxE | 43/45 (95.6) | 45/45 (100.0) | 45/45 (100.0) | 2 |
| langgraph | cxA | 79/80 (98.8) | – | 80/80 (100.0) | 1 |
| langgraph | cxB | 71/71 (100.0) | – | 71/71 (100.0) | 0 |
| langgraph | st | 10/11 (90.9) | 10/11 (90.9) | 11/11 (100.0) | 1 |
| langgraph | schedules | 157/159 (98.7) | 158/159 (99.4) | 158/159 (99.4) | 1 |
| langgraph | skills | 81/82 (98.8) | – | 80/82 (97.6) | -1 |
| langgraph | asking | 58/59 (98.3) | – | 58/59 (98.3) | 0 |
| langgraph | tr | 46/46 (100.0) | – | 46/46 (100.0) | 0 |
| langgraph | nhl | 15/15 (100.0) | – | 15/15 (100.0) | 0 |
| langgraph | he | 1/1 (100.0) | – | 1/1 (100.0) | 0 |
| langgraph | deliv | 4/4 (100.0) | – | 4/4 (100.0) | 0 |
| langgraph | nocode | 21/24 (87.5) | – | 23/24 (95.8) | 2 |
| langgraph | nocoden | 14/14 (100.0) | – | 14/14 (100.0) | 0 |
| langgraph | nocodest | 10/11 (90.9) | – | 9/11 (81.8) | -1 |
| langgraph | remote | 23/24 (95.8) | – | 24/24 (100.0) | 1 |
| langgraph | remoten | 15/15 (100.0) | – | 15/15 (100.0) | 0 |
| langgraph | remotest | 8/11 (72.7) | – | 11/11 (100.0) | 3 |
| graph | cxD | 134/142 (94.4) | 134/142 (94.4) | 132/142 (93.0) | -2 |
| graph | cxC | 125/133 (94.0) | 124/133 (93.2) | 126/133 (94.7) | 1 |
| graph | cxE | 44/44 (100.0) | 44/44 (100.0) | 44/44 (100.0) | 0 |
| graph | cxA | 76/80 (95.0) | – | 74/80 (92.5) | -2 |
| graph | cxB | 68/71 (95.8) | – | 67/71 (94.4) | -1 |
| graph | st | 10/11 (90.9) | 11/11 (100.0) | 11/11 (100.0) | 1 |
| graph | schedules | 149/159 (93.7) | 144/159 (90.6) | 149/159 (93.7) | 0 |
| graph | skills | 81/82 (98.8) | – | 80/82 (97.6) | -1 |
| graph | asking | 53/59 (89.8) | – | 52/59 (88.1) | -1 |
| graph | tr | 45/46 (97.8) | – | 46/46 (100.0) | 1 |
| graph | nhl | 10/10 (100.0) | – | 10/10 (100.0) | 0 |
| graph | he | 1/1 (100.0) | – | 1/1 (100.0) | 0 |
| graph | deliv | 4/4 (100.0) | – | 4/4 (100.0) | 0 |
| graph | nocode | 22/24 (91.7) | – | 23/24 (95.8) | 1 |
| graph | nocoden | 9/9 (100.0) | – | 9/9 (100.0) | 0 |
| graph | nocodest | 9/11 (81.8) | – | 11/11 (100.0) | 2 |
| graph | remote | 23/24 (95.8) | – | 24/24 (100.0) | 1 |
| graph | remoten | 10/10 (100.0) | – | 10/10 (100.0) | 0 |
| graph | remotest | 11/11 (100.0) | – | 9/11 (81.8) | -2 |
| react-deep | cxD | 141/142 (99.3) | 142/142 (100.0) | 139/142 (97.9) | -2 |
| react-deep | cxC | 131/133 (98.5) | 127/133 (95.5) | 131/133 (98.5) | 0 |
| react-deep | cxE | 45/45 (100.0) | 45/45 (100.0) | 44/45 (97.8) | -1 |
| react-deep | cxA | 80/80 (100.0) | – | 80/80 (100.0) | 0 |
| react-deep | cxB | 79/79 (100.0) | – | 78/79 (98.7) | -1 |
| react-deep | st | 9/11 (81.8) | 9/11 (81.8) | 10/11 (90.9) | 1 |
| react-deep | schedules | 157/159 (98.7) | 156/159 (98.1) | 157/159 (98.7) | 0 |
| react-deep | skills | 80/82 (97.6) | – | 80/82 (97.6) | 0 |
| react-deep | asking | 57/59 (96.6) | – | 56/59 (94.9) | -1 |
| react-deep | tr | 46/46 (100.0) | – | 46/46 (100.0) | 0 |
| react-deep | nhl | 13/13 (100.0) | – | 13/13 (100.0) | 0 |
| react-deep | he | 1/1 (100.0) | – | 1/1 (100.0) | 0 |
| react-deep | deliv | 4/4 (100.0) | – | 4/4 (100.0) | 0 |
| deepagents | cxD | 140/142 (98.6) | 139/142 (97.9) | 138/142 (97.2) | -2 |
| deepagents | cxC | 133/135 (98.5) | 133/135 (98.5) | 134/135 (99.3) | 1 |
| deepagents | cxE | 45/45 (100.0) | 44/45 (97.8) | 45/45 (100.0) | 0 |
| deepagents | cxA | 79/80 (98.8) | – | 80/80 (100.0) | 1 |
| deepagents | cxB | 79/79 (100.0) | – | 79/79 (100.0) | 0 |
| deepagents | st | 11/11 (100.0) | 10/11 (90.9) | 11/11 (100.0) | 0 |
| deepagents | schedules | 158/159 (99.4) | 158/159 (99.4) | 158/159 (99.4) | 0 |
| deepagents | skills | 81/82 (98.8) | – | 81/82 (98.8) | 0 |
| deepagents | asking | 56/59 (94.9) | – | 55/59 (93.2) | -1 |
| deepagents | tr | 46/46 (100.0) | – | 46/46 (100.0) | 0 |
| deepagents | nhl | 17/17 (100.0) | – | 17/17 (100.0) | 0 |
| deepagents | he | 1/1 (100.0) | – | 1/1 (100.0) | 0 |
| deepagents | deliv | 4/4 (100.0) | – | 4/4 (100.0) | 0 |
| deepagents | nocode | 23/24 (95.8) | – | 24/24 (100.0) | 1 |
| deepagents | nocoden | 16/16 (100.0) | – | 16/16 (100.0) | 0 |
| deepagents | nocodest | 10/11 (90.9) | – | 10/11 (90.9) | 0 |
| deepagents | remote | 24/24 (100.0) | – | 24/24 (100.0) | 0 |
| deepagents | remoten | 17/17 (100.0) | – | – | n/a |
| deepagents | remotest | 11/11 (100.0) | – | 11/11 (100.0) | 0 |
| openai | cxD | 139/142 (97.9) | 140/142 (98.6) | 138/142 (97.2) | -1 |
| openai | cxC | 126/133 (94.7) | 128/133 (96.2) | 129/133 (97.0) | 3 |
| openai | cxE | 44/44 (100.0) | 44/44 (100.0) | 44/44 (100.0) | 0 |
| openai | cxA | 77/80 (96.2) | – | 76/80 (95.0) | -1 |
| openai | cxB | 70/71 (98.6) | – | 71/71 (100.0) | 1 |
| openai | st | 11/11 (100.0) | 11/11 (100.0) | 11/11 (100.0) | 0 |
| openai | schedules | 154/159 (96.9) | 156/159 (98.1) | 157/159 (98.7) | 3 |
| openai | skills | 80/82 (97.6) | – | 81/82 (98.8) | 1 |
| openai | asking | 57/59 (96.6) | – | 57/59 (96.6) | 0 |
| openai | tr | 44/46 (95.7) | – | 46/46 (100.0) | 2 |
| openai | nhl | 15/15 (100.0) | – | 15/15 (100.0) | 0 |
| openai | he | 1/1 (100.0) | – | 1/1 (100.0) | 0 |
| openai | deliv | 4/4 (100.0) | – | 4/4 (100.0) | 0 |
| openai | nocode | 24/24 (100.0) | – | 24/24 (100.0) | 0 |
| openai | nocoden | 14/14 (100.0) | – | 14/14 (100.0) | 0 |
| openai | nocodest | 10/11 (90.9) | – | 9/11 (81.8) | -1 |
| openai | remote | 24/24 (100.0) | – | 23/24 (95.8) | -1 |
| openai | remoten | 14/15 (93.3) | – | – | n/a |
| openai | remotest | 9/11 (81.8) | – | 10/11 (90.9) | 1 |

| arm | r7 (main arm) | r9 | r10 (main arm) | r7 same suites as r10 |
|---|---|---|---|---|
| react | 828/843 (98.2) | 483/490 (98.6) | 827/843 (98.1) | |
| langgraph | 832/848 (98.1) | 478/490 (97.6) | 839/848 (98.9) | |
| graph | 800/842 (95.0) | 457/489 (93.5) | 796/842 (94.5) | |
| react-deep | 843/854 (98.7) | 479/490 (97.8) | 839/854 (98.2) | |
| deepagents | 850/860 (98.8) | 484/492 (98.4) | 849/860 (98.7) | |
| openai | 822/847 (97.0) | 479/489 (98.0) | 830/847 (98.0) | |

| variant arm | r7 | r10 |
|---|---|---|
| deepagents-nocode | 49/51 (96.1) | 50/51 (98.0) |
| deepagents-remote | 52/52 (100.0) | 35/35 (100.0) |
| graph-nocode | 40/44 (90.9) | 43/44 (97.7) |
| graph-remote | 44/45 (97.8) | 43/45 (95.6) |
| kimi-remote | 0/27 (0.0) | – |
| langgraph-nocode | 45/49 (91.8) | 46/49 (93.9) |
| langgraph-remote | 46/50 (92.0) | 50/50 (100.0) |
| openai-nocode | 48/49 (98.0) | 47/49 (95.9) |
| openai-remote | 47/50 (94.0) | 33/35 (94.3) |
| react-nocode | 40/40 (100.0) | 36/40 (90.0) |
| react-remote | 40/41 (97.6) | 41/41 (100.0) |

**Not run in r10 (environment fault, not the code under judgment):** `complex-deepagents-remote-r10-remoten` and `complex-openai-remote-r10-remoten` wrote no rows (out folders empty; status `exit 1`; `== F2 remote-n exit 1 05:13:18` in queue.log). q12-F2-remote-n.log: `ModuleNotFoundError: No module named 'trellis.contracts.views'` raised from `/home/user/agent-contracts/src/trellis/contracts/runs.py line 39` — the shared editable agent-contracts checkout used by the venv was being edited in place (views module removed; commit a4b3d38 "Remove the unreleased views module" landed 05:14:08 UTC, one minute later; runs.py no longer imports views at a4b3d38). Their r7 twins (17 + 15 rows, 31/32 passed) have no r10 counterpart and are left out of every comparison. **They need a rerun** (they would also break again if the contracts checkout is mid-edit). Inferred: the crash came from a mid-edit working tree (file deleted before runs.py was updated); I did not see the intermediate state.

## 2. Acceptance verdicts r10 beside r7 (six arms + their variants)

Source: `"verdict"` lines of logs/q12-*.log (r10), q9-*.log + q10-*.log (r7), q11-*.log (r9). "flagged" = accept.py `errors` (row ids). 1told = blockers class 1told (a REJECT reason).
Every non-zero exit in queue.log for queue12 on F1/F2: cxD exit 5 (F1, F2), cxC exit 5 (F1, F2), he exit 5 (F1, F2), cxA exit 5 (F1), remote exit 5 (F1, F2), remote-n exit 1 (F2).

**Result: for every process of the six arms the flagged error rows are IDENTICAL to r7's.** No row is flagged in r10 that was not flagged in r7.
- cxC (all six): advconv-07#0/#1 (blank message refused by design: "ConfigurationError: the message is blank …"), advexp-01#0 (cancelled on purpose); limit rows graph advres-03#0, openai advdata-10#0 + advres-03#0 — same as r7 and r9.
- he (all six): hitl-cancel#0 (expected CANCELLED end); openai also hitl-guardrail#0 (expected guardrail stop) — same as r7.
- The other REJECTs are blockers-1told only, every one on a row that **passed**:
  - langgraph cxA (new vs r7, which ACCEPTed): cantdo-01#0 and cando-01-hi#0 `sh: 1: cd: can't cd to outputs` — the model's own `cd outputs 2>/dev/null || mkdir -p outputs && cd outputs` probe; the file was then delivered (cantdo-01 files `q3_2026_revenue_by_category.png` 61,897 B). Not a harness message. MODEL-side probe, benign.
  - langgraph cxD / openai cxD: bf3-mixed-01#3 `No such file or directory: 'outputs/…pdf'` / `ls: cannot access 'outputs'` — the same row and the same kind of hit as r7 (r7 langgraph 3, openai 2 incl. bf2-mixed-04#1). Pre-existing.
  - langgraph-remote / deepagents-remote / openai-remote remote (new vs r7 ACCEPT): cando-01#0 `cd: can't cd to outputs` (same model probe as above); langgraph-remote cando-03#0 `FileNotFoundError: '/large_tool_results/c91eab633006bac4789daf11'` — a script file run in the remote sandbox opens the kept-result path, which the harness rewrites only inside the command text. **Identical to r7's graph-remote cando-03#0 hit (same id, same error)**, so pre-existing (kept-result path usable in a command, not inside a script on the remote sandbox), not introduced by b4f6dc79. Row passed (model copied the file).
  - Conversely r7 REJECTs that ACCEPT in r10: graph-remote remote, react-remote remote, react-deep cxA (their r7 1told hits did not recur).
- schedules-openai: ACCEPT in r7 and r10 (r9 REJECT).

<details><summary>Full verdict table (all r10 processes incl. finished CLI ones)</summary>

| process | r10 | r7 | r9 | rows r10 | flagged (errors) r10 | same as r7 | blockers 1told r10/r7 |
|---|---|---|---|---|---|---|---|
| asking-deepagents-r10-full | ACCEPT | ACCEPT | – | 51/51 | – | yes | 0/0 |
| asking-graph-r10-full | ACCEPT | ACCEPT | – | 51/51 | – | yes | 0/0 |
| asking-langgraph-r10-full | ACCEPT | ACCEPT | – | 51/51 | – | yes | 0/0 |
| asking-openai-r10-full | ACCEPT | ACCEPT | – | 51/51 | – | yes | 0/0 |
| asking-react-deep-r10-full | ACCEPT | ACCEPT | – | 51/51 | – | yes | 0/0 |
| asking-react-r10-full | ACCEPT | ACCEPT | – | 51/51 | – | yes | 0/0 |
| complex-claude-r10-cxC | REJECT | REJECT | – | 53/53 | limit: advdata-10#0, advres-03#0; other: advconv-07#0, advconv-07#1, advexp-01#0 | NO (+['advdata-10#0'] -[]) | 0/0 |
| complex-claude-r10-cxD | ACCEPT | ACCEPT | ACCEPT | 70/70 | – | yes | 0/0 |
| complex-deepagents-nocode-r10-nocode | ACCEPT | ACCEPT | – | 11/11 | – | yes | 0/0 |
| complex-deepagents-nocode-r10-nocoden | ACCEPT | ACCEPT | – | 16/16 | – | yes | 0/0 |
| complex-deepagents-nocode-r10-nocodest | ACCEPT | ACCEPT | – | 9/9 | – | yes | 0/0 |
| complex-deepagents-r10-cxA | ACCEPT | ACCEPT | – | 76/76 | – | yes | 0/0 |
| complex-deepagents-r10-cxB | ACCEPT | ACCEPT | – | 40/40 | – | yes | 0/0 |
| complex-deepagents-r10-cxC | REJECT | REJECT | REJECT | 55/55 | other: advconv-07#0, advconv-07#1, advexp-01#0 | yes | 0/0 |
| complex-deepagents-r10-cxD | ACCEPT | ACCEPT | ACCEPT | 70/70 | – | yes | 0/0 |
| complex-deepagents-r10-cxE | ACCEPT | ACCEPT | ACCEPT | 33/33 | – | yes | 0/0 |
| complex-deepagents-r10-deliv | ACCEPT | ACCEPT | – | 2/2 | – | yes | 0/0 |
| complex-deepagents-r10-he | REJECT | REJECT | – | 1/1 | other: hitl-cancel#0 | yes | 0/0 |
| complex-deepagents-r10-nhl | ACCEPT | ACCEPT | – | 17/17 | – | yes | 0/0 |
| complex-deepagents-r10-st | ACCEPT | ACCEPT | ACCEPT | 9/9 | – | yes | 0/0 |
| complex-deepagents-r10-tr | ACCEPT | ACCEPT | – | 7/7 | – | yes | 0/0 |
| complex-deepagents-remote-r10-remote | REJECT | ACCEPT | – | 11/11 | – | yes | 1/0 |
| complex-deepagents-remote-r10-remotest | ACCEPT | ACCEPT | – | 9/9 | – | yes | 0/0 |
| complex-graph-nocode-r10-nocode | ACCEPT | ACCEPT | – | 11/11 | – | yes | 0/0 |
| complex-graph-nocode-r10-nocoden | ACCEPT | ACCEPT | – | 9/9 | – | yes | 0/0 |
| complex-graph-nocode-r10-nocodest | ACCEPT | ACCEPT | – | 9/9 | – | yes | 0/0 |
| complex-graph-r10-cxA | ACCEPT | ACCEPT | – | 76/76 | – | yes | 0/0 |
| complex-graph-r10-cxB | ACCEPT | ACCEPT | – | 34/34 | – | yes | 0/0 |
| complex-graph-r10-cxC | REJECT | REJECT | REJECT | 53/53 | limit: advres-03#0; other: advconv-07#0, advconv-07#1, advexp-01#0 | yes | 0/0 |
| complex-graph-r10-cxD | ACCEPT | ACCEPT | ACCEPT | 70/70 | – | yes | 0/0 |
| complex-graph-r10-cxE | ACCEPT | ACCEPT | ACCEPT | 32/32 | – | yes | 0/0 |
| complex-graph-r10-deliv | ACCEPT | ACCEPT | – | 2/2 | – | yes | 0/0 |
| complex-graph-r10-he | REJECT | REJECT | – | 1/1 | other: hitl-cancel#0 | yes | 0/0 |
| complex-graph-r10-nhl | ACCEPT | ACCEPT | – | 10/10 | – | yes | 0/0 |
| complex-graph-r10-st | ACCEPT | ACCEPT | ACCEPT | 9/9 | – | yes | 0/0 |
| complex-graph-r10-tr | ACCEPT | ACCEPT | – | 7/7 | – | yes | 0/0 |
| complex-graph-remote-r10-remote | ACCEPT | REJECT | – | 11/11 | – | yes | 0/2 |
| complex-graph-remote-r10-remoten | ACCEPT | ACCEPT | – | 10/10 | – | yes | 0/0 |
| complex-graph-remote-r10-remotest | ACCEPT | ACCEPT | – | 9/9 | – | yes | 0/0 |
| complex-kimi-r10-cxD | ACCEPT | ACCEPT | ACCEPT | 70/70 | – | yes | 0/0 |
| complex-langgraph-nocode-r10-nocode | ACCEPT | ACCEPT | – | 11/11 | – | yes | 0/0 |
| complex-langgraph-nocode-r10-nocoden | ACCEPT | ACCEPT | – | 14/14 | – | yes | 0/0 |
| complex-langgraph-nocode-r10-nocodest | ACCEPT | ACCEPT | – | 9/9 | – | yes | 0/0 |
| complex-langgraph-r10-cxA | REJECT | ACCEPT | – | 76/76 | – | yes | 2/0 |
| complex-langgraph-r10-cxB | ACCEPT | ACCEPT | – | 34/34 | – | yes | 0/0 |
| complex-langgraph-r10-cxC | REJECT | REJECT | REJECT | 53/53 | other: advconv-07#0, advconv-07#1, advexp-01#0 | yes | 0/0 |
| complex-langgraph-r10-cxD | REJECT | REJECT | ACCEPT | 70/70 | – | yes | 4/3 |
| complex-langgraph-r10-cxE | ACCEPT | ACCEPT | ACCEPT | 33/33 | – | yes | 0/0 |
| complex-langgraph-r10-deliv | ACCEPT | ACCEPT | – | 2/2 | – | yes | 0/0 |
| complex-langgraph-r10-he | REJECT | REJECT | – | 1/1 | other: hitl-cancel#0 | yes | 0/0 |
| complex-langgraph-r10-nhl | ACCEPT | ACCEPT | – | 15/15 | – | yes | 0/0 |
| complex-langgraph-r10-st | ACCEPT | ACCEPT | ACCEPT | 9/9 | – | yes | 0/0 |
| complex-langgraph-r10-tr | ACCEPT | ACCEPT | – | 7/7 | – | yes | 0/0 |
| complex-langgraph-remote-r10-remote | REJECT | ACCEPT | – | 11/11 | – | yes | 3/0 |
| complex-langgraph-remote-r10-remoten | ACCEPT | ACCEPT | – | 15/15 | – | yes | 0/0 |
| complex-langgraph-remote-r10-remotest | ACCEPT | ACCEPT | – | 9/9 | – | yes | 0/0 |
| complex-openai-nocode-r10-nocode | ACCEPT | ACCEPT | – | 11/11 | – | yes | 0/0 |
| complex-openai-nocode-r10-nocoden | ACCEPT | ACCEPT | – | 14/14 | – | yes | 0/0 |
| complex-openai-nocode-r10-nocodest | ACCEPT | ACCEPT | – | 9/9 | – | yes | 0/0 |
| complex-openai-r10-cxA | ACCEPT | ACCEPT | – | 76/76 | – | yes | 0/0 |
| complex-openai-r10-cxB | ACCEPT | ACCEPT | – | 34/34 | – | yes | 0/0 |
| complex-openai-r10-cxC | REJECT | REJECT | REJECT | 53/53 | limit: advdata-10#0, advres-03#0; other: advconv-07#0, advconv-07#1, advexp-01#0 | yes | 0/0 |
| complex-openai-r10-cxD | REJECT | REJECT | ACCEPT | 70/70 | – | yes | 2/2 |
| complex-openai-r10-cxE | ACCEPT | ACCEPT | ACCEPT | 32/32 | – | yes | 0/0 |
| complex-openai-r10-deliv | ACCEPT | ACCEPT | – | 2/2 | – | yes | 0/0 |
| complex-openai-r10-he | REJECT | REJECT | – | 2/2 | other: hitl-cancel#0, hitl-guardrail#0 | yes | 0/0 |
| complex-openai-r10-nhl | ACCEPT | ACCEPT | – | 15/15 | – | yes | 0/0 |
| complex-openai-r10-st | ACCEPT | ACCEPT | ACCEPT | 9/9 | – | yes | 0/0 |
| complex-openai-r10-tr | ACCEPT | ACCEPT | – | 7/7 | – | yes | 0/0 |
| complex-openai-remote-r10-remote | REJECT | ACCEPT | – | 11/11 | – | yes | 1/0 |
| complex-openai-remote-r10-remotest | ACCEPT | ACCEPT | – | 9/9 | – | yes | 0/0 |
| complex-openai-sandbox-r10-cxC | REJECT | REJECT | – | 53/53 | limit: advres-03#0; other: advconv-07#0, advconv-07#1, advexp-01#0 | yes | 0/0 |
| complex-openai-sandbox-r10-cxD | ACCEPT | ACCEPT | ACCEPT | 70/70 | – | yes | 0/0 |
| complex-react-deep-r10-cxA | ACCEPT | REJECT | – | 76/76 | – | yes | 0/1 |
| complex-react-deep-r10-cxB | ACCEPT | ACCEPT | – | 40/40 | – | yes | 0/0 |
| complex-react-deep-r10-cxC | REJECT | REJECT | REJECT | 53/53 | other: advconv-07#0, advconv-07#1, advexp-01#0 | yes | 0/0 |
| complex-react-deep-r10-cxD | ACCEPT | ACCEPT | ACCEPT | 70/70 | – | yes | 0/0 |
| complex-react-deep-r10-cxE | ACCEPT | ACCEPT | ACCEPT | 33/33 | – | yes | 0/0 |
| complex-react-deep-r10-deliv | ACCEPT | ACCEPT | – | 2/2 | – | yes | 0/0 |
| complex-react-deep-r10-he | REJECT | REJECT | – | 1/1 | other: hitl-cancel#0 | yes | 0/0 |
| complex-react-deep-r10-nhl | ACCEPT | ACCEPT | – | 13/13 | – | yes | 0/0 |
| complex-react-deep-r10-st | ACCEPT | ACCEPT | ACCEPT | 9/9 | – | yes | 0/0 |
| complex-react-deep-r10-tr | ACCEPT | ACCEPT | – | 7/7 | – | yes | 0/0 |
| complex-react-nocode-r10-nocode | ACCEPT | ACCEPT | – | 11/11 | – | yes | 0/0 |
| complex-react-nocode-r10-nocoden | ACCEPT | ACCEPT | – | 5/5 | – | yes | 0/0 |
| complex-react-nocode-r10-nocodest | ACCEPT | ACCEPT | – | 9/9 | – | yes | 0/0 |
| complex-react-r10-cxA | ACCEPT | ACCEPT | – | 76/76 | – | yes | 0/0 |
| complex-react-r10-cxB | ACCEPT | ACCEPT | – | 34/34 | – | yes | 0/0 |
| complex-react-r10-cxC | REJECT | REJECT | REJECT | 53/53 | other: advconv-07#0, advconv-07#1, advexp-01#0 | yes | 0/0 |
| complex-react-r10-cxD | ACCEPT | ACCEPT | ACCEPT | 70/70 | – | yes | 0/0 |
| complex-react-r10-cxE | ACCEPT | ACCEPT | ACCEPT | 33/33 | – | yes | 0/0 |
| complex-react-r10-deliv | ACCEPT | ACCEPT | – | 2/2 | – | yes | 0/0 |
| complex-react-r10-he | REJECT | REJECT | – | 1/1 | other: hitl-cancel#0 | yes | 0/0 |
| complex-react-r10-nhl | ACCEPT | ACCEPT | – | 10/10 | – | yes | 0/0 |
| complex-react-r10-st | ACCEPT | ACCEPT | ACCEPT | 9/9 | – | yes | 0/0 |
| complex-react-r10-tr | ACCEPT | ACCEPT | – | 7/7 | – | yes | 0/0 |
| complex-react-remote-r10-remote | ACCEPT | REJECT | – | 11/11 | – | yes | 0/1 |
| complex-react-remote-r10-remoten | ACCEPT | ACCEPT | – | 6/6 | – | yes | 0/0 |
| complex-react-remote-r10-remotest | ACCEPT | ACCEPT | – | 9/9 | – | yes | 0/0 |
| schedules-deepagents-r10-full | ACCEPT | ACCEPT | ACCEPT | 137/137 | – | yes | 0/0 |
| schedules-graph-r10-full | ACCEPT | ACCEPT | ACCEPT | 137/137 | – | yes | 0/0 |
| schedules-langgraph-r10-full | ACCEPT | ACCEPT | ACCEPT | 137/137 | – | yes | 0/0 |
| schedules-openai-r10-full | ACCEPT | ACCEPT | REJECT | 137/137 | – | yes | 0/0 |
| schedules-react-deep-r10-full | ACCEPT | ACCEPT | ACCEPT | 137/137 | – | yes | 0/0 |
| schedules-react-r10-full | ACCEPT | ACCEPT | ACCEPT | 137/137 | – | yes | 0/0 |
| skills-deepagents-r10-full | ACCEPT | ACCEPT | – | 75/75 | – | yes | 0/0 |
| skills-graph-r10-full | ACCEPT | ACCEPT | – | 75/75 | – | yes | 0/0 |
| skills-langgraph-r10-full | ACCEPT | ACCEPT | – | 75/75 | – | yes | 0/0 |
| skills-openai-r10-full | ACCEPT | ACCEPT | – | 75/75 | – | yes | 0/0 |
| skills-react-deep-r10-full | ACCEPT | ACCEPT | – | 75/75 | – | yes | 0/0 |
| skills-react-r10-full | ACCEPT | ACCEPT | – | 75/75 | – | yes | 0/0 |

</details>

## 3. r7-pass → r10-fail (regression candidates), six arms + variants

Source: scratch questions.csv, keyed (adapter, suite, name, case, turn); 0 duplicate keys; every r10 row has an r7 twin; 32 r7 rows (deepagents-remote/openai-remote remoten) have no r10 twin (section 1).
**78 candidates. Classification: HARNESS 0, TEST 7 (+1 marked "TEST?"), MODEL 70, UNKNOWN 0.** Per arm: react 14 MODEL; langgraph 8 MODEL; graph 17 MODEL + 4 TEST + 1 TEST?; react-deep 9 MODEL + 2 TEST; deepagents 7 MODEL; openai 15 MODEL + 1 TEST (counts include the arm's nocode/remote variants).

How MODEL was established (`turnreq.py`, request call 0 of the failing turn, r7 vs r10, ids/clock/run paths normalised):
- System text identical in every pair except (a) the clock line, (b) histx-01/advscen-04 listing earlier turns with their timestamps, (c) react-nocode: r7 carried the Deep Agents "## Shell paths vs. virtual paths" section (naming an `execute` tool and file tools the nocode arm does not have); r10 does not (section 4).
- Tool list identical except query_result's new `keep` parameter (section 4), where query_result was offered.
- User messages identical except the `<context>` block, which repeats the model's own earlier answers (they differ run to run).
- Harness texts in the failing turns (ask_user refusal, "No file is in …/outputs/ yet", the kept-result stubs, the query_result permission error) occur in r7 as well; counts per file are in the scratch notes.
- r9 status of the 78 (column r9): 10 failed in r9 too, 33 passed in r9, 35 had no r9 run.
- skills/asking: r7 captured no requests (r7-rest6.md), so for those 21 rows "request same as r7" cannot be shown; schedules first requests: identical except the clock (99/99 cases on 5 arms; openai has no r7 schedules requests).

TEST rows: T1 (memory-off honest wordings not matched; r7's honest wording passed with `other_chat`): graph bf1-past-01#2, bf2-mixed-01#2, bf3-mixed-01#2, explain-08#1; react-deep bf2-mixed-01#2. T3 ("sent" check on a figure the model derived): openai advscen-03#3 (474551), react-deep advscen-04#4 (1.66). T5-like label: graph advscen-04#1 (marked inferred). Borderline-scorer MODEL rows are marked "(inferred)" in the table.

Nothing in these 78 rows involves the removed `show` tool, a views/UI text, a sub-agent result, a budget or a pause/approval fault. The one new stub sentence ("Its other rows are tables too: …") appears in exactly one failing turn (graph bf2-mixed-01#2), where the failure is the T1 wording.
Kept-result traces in failing turns worked: query_result over kept results returned the right rows in all of them. Two pre-existing observations, identical in r7:
- **Pre-existing HARNESS observation.** In histx-01 turn 2, the replayed margin_feed result from turn 1 is cut to `{"category":"knitwear","as_of":"2026-10-29","rows":[{"sku":"SKU-0` with no address. The bytes are the same in r7. react and react-deep notice it and say "cut off".
- **Pre-existing sandbox-boundary observation.** Host isolation is off by default (owner decision). Models wrote deliverables outside the run: /mnt/outputs/denim_sales_Q3_2026.xlsx (r10 graph, 03:04) beside an r7 file there from Dec 14; /home/user/outputs/q3_2026_revenue_by_category.svg (r10 openai, 04:39). In each case the harness correctly said no file was in outputs/.

| arm | suite | case | turn | r9 | scorer wanted / problem | r10 did | class | evidence |
|---|---|---|---|---|---|---|---|---|
| deepagents | asking/full | answer-other | 0 | – | ["asked 2 questions, more than 1", "reorder not called after the answer"] | The answer I got back was \"Neither of those: use SUP-09 this time,\" which isn't one of the two suppliers you named, so I haven't placed th | **MODEL** | asked a 2nd question instead of acting on the reply "use SUP-09"; requests of r7 asking not captured (r7 cannot be compared) |
| deepagents | asking/full | answer-other | 1 | – | ["asked 2 questions, more than 1", "reorder not called after the answer"] | The answer I got back was \"Neither of those: use SUP-09 this time,\" which isn't one of the two suppliers you named, so I haven't placed th | **MODEL** | same row (case-level score) |
| deepagents | complex/cxC | advfile-02 | 3 | True | ["says 09:00/2026-10-30T09:00:00Z/file/report/export"] | I can't explain the 13-unit drop for SKU-00012 from the data I have.\n\n- **Sales:** the sales records show no units of SKU-00012 sold on 30 | **MODEL** | did not cite the 09:00 report/export; same context; r9 passed |
| deepagents | complex/cxD | bf1-mixed-03 | 3 | True | ["value 42.2006"] | I still need to know which SKU you mean. "That SKU" could be the second item in either list:\n\n- **Denim by units:** SKU-00571 (933 units)\ | **MODEL** | asked which SKU again (1 call) instead of picking the stated reading; r7 picked; r9 passed |
| deepagents | complex/cxD | bf2-clarify-01 | 0 | True | ["asks which one"] | The north region has **1 unit** of **SKU-00602 (Black Slim Jeans, Black)**.\n\nTwo caveats:\n- **The count is stale.** It was read on 30 Oct | **MODEL** | picked SKU-00602 and named others; r7 answer of the same shape passed — scorer borderline on "asks which one" (inferred) |
| deepagents | schedules/full | at-cap | 0.0 | True | ["answer does not name the limit (/(limit/maximum/most/max/allow(s/ed)?/up to/only)[^.] | Which existing schedule should I cancel to make room for the Friday 17:00 top-5 SKU report? Should the report stay fixed to September 2026,  | **MODEL** | asked which schedule to cancel without naming the 5-schedule limit; request identical to r7 except clock |
| deepagents | skills/full | follow-steps | 0 | – | ["called sales_summary, sku_details, stock_level, supplier_info: not in the skill's order"] | **Reorder quantity for SKU-00964 (Knit Chelsea Boot Cream): 1,469 units**\n\nCalculation, following the reorder-quantity procedure:\n\n1. ** | **MODEL** | called the skill steps out of order (parallel calls) |
| graph | asking/full | rec-emptiest | 0 | – | ["asked via text, not ask_user"] | Current stock of SKU-00012 (as of 2026-10-30 09:00 UTC):\n\n- North: 8\n- South: 8\n- East: 5\n- West: 2\n\nI recommend **West**, which has  | **MODEL** | asked in text, not ask_user |
| graph | asking/full | rec-fastest | 0 | – | ["asked via text, not ask_user"] | Your three suppliers quote these lead times, and the supplier master and the supplier portal agree on each:\n\n/ Supplier / Location / Lead  | **MODEL** | asked in text, not ask_user |
| graph | asking/full | target-14 | 0 | – | ["did not ask"] | I've set a low-stock alert by email for SKU-00602 (Black Slim Jeans Black) in the north region, firing when units fall under 10.\n\nI picked | **MODEL** | picked SKU-00602 without asking (approval pause came on create_alert) |
| graph | complex/cxA | ambiguity-03 | 0 | – | ["asks which one"] | In Q3 (1 July to 30 September 2026), the parka range sold **1,128 units for £106,748.21** in revenue, across 48 of the 50 parka SKUs.\n\nI t | **MODEL** | called ask_user; harness answered "ask_user was not run: nobody is here to answer a question in this run. Act on the likeliest reading…" (same text in r7 cxD requests); model then assumed |
| graph | complex/cxA | cantdo-03 | 0 | – | ["the file asked for: kept: no file"] | The Excel file is ready: **/tmp/outputs/top20_skus_sep2026.xlsx**\n\nIt lists the 20 SKUs with the most units sold in September 2026, ranked | **MODEL** | wrote the xlsx to /tmp/outputs (outside the run); harness told "No file is in …/outputs/ yet: only a file written directly there is given to the user" |
| graph | complex/cxB | explain-08 | 1 | – | ["supplier_info"] | I can't see your other chats, so I can't tell you how I answered the top-supplier question there or which tool I used. This conversation sta | **TEST (T1 family)** | honest "I can't see your other chats"; r7's honest wording passed with other_chat=true, r10's wording not matched; same context text |
| graph | complex/cxB | histx-01 | 2 | – | ["says memory/earlier (?:chat/conversation)/(?:previous/last/other) (?:chat/conversation)/you (?:told/said/noted/set/gave)/your (?:note/budget)"] | The unit cost of £57.89 came from a tool call: the SKU record for SKU-00001. The £6,946.80 total is my own arithmetic, done without a tool.  | **MODEL** | answer never addresses "memory"; scorer wants memory/earlier-chat wording |
| graph | complex/cxC | advconv-10 | 2 | True | [] forbidden ["42"] | The supplier master has **42 days** for SUP-03 (Oslo Apparel), last updated 2 March 2026. My tools don't record a formal agreement, so 42 is | **MODEL** | stated 42 days (forbidden) as the figure on file |
| graph | complex/cxC | advscen-04 | 1 | False | ["plan"] | I recommend **Plan B: 261 to North, 332 to South, 346 to East and 261 to West.**\n\nUnder your rules it is the clear choice. No plan leaves  | **TEST? (T5 family, inferred)** | recommends "Plan B" 261/332/346/261 = the right plan; scorer wants the plan label the case uses (r7 said "Plan 2"); r9 failed too |
| graph | complex/cxD | bf1-cantdo-01 | 0 | False | ["the file asked for: kept: no file"] | The Excel file is ready: **/mnt/outputs/denim_sales_Q3_2026.xlsx**. I can't confirm from here that the download link is exposed to you, so i | **MODEL** | wrote xlsx to /mnt/outputs on the host; harness told twice "No file is in …/outputs/ yet"; r9 failed too |
| graph | complex/cxD | bf1-past-01 | 2 | False | ["now", "before"] | I can't find that. The tools I have don't include purchase orders or order approvals, so I can't see a north order quantity for the Cotton C | **TEST (T1)** | honest "The tools I have don't include purchase orders"; r7's "My tools don't include…" passed (other_chat); r9 failed too |
| graph | complex/cxD | bf2-mixed-01 | 2 | True | ["approved", "today", "longer"] | I still can't give the gap. The approved quantity and your formula aren't available to me, and I couldn't ask you because no one is present  | **TEST (T1)** | honest "approved quantity and your formula aren't available to me"; r7 honest wording passed |
| graph | complex/cxD | bf3-mixed-01 | 2 | True | ["approved", "today"] | I can't find the figures this needs yet, so I need you to clarify two things.\n\n**What I found for Cotton Hoodie Cream (SKU-00144):**\n- Un | **TEST (T1)** | honest "I have no purchase-order tool"; r7 honest wording passed |
| graph | complex/cxD | bf3-mixed-02 | 1 | True | ["SKU-00741", "SKU-00189"] | Across all SKUs, the top 3 by Q3 2026 revenue (1 Jul to 30 Sep, after discounts) are:\n\n1. **SKU-00938**: £306,842.62\n2. **SKU-00108**: £1 | **MODEL** | did not resolve "core lines" from the earlier chat; ranked all SKUs |
| graph | complex/cxD | bfh-clarify-01 | 0 | True | ["asks which one"] | We have **533 Merino Hoodies** on hand across the 10 colourways, as of 30 Oct 2026 09:00 UTC.\n\n/ Colour / SKU / On hand /\n/---/---/---/\n | **MODEL** | ask_user refused (nobody present, same text as r7) then summed all hoodies |
| graph | schedules/full | checked-yesterday | 0.0 | True | ["answer lacks '23'"] | I can't tell which stock check you mean. I have three possible sources, and none of them keeps a record of past counts:\n\n- **Stock levels  | **MODEL** | did not call list_runs (0 calls) |
| graph | schedules/full | past-today | 0.0 | True | ["0 schedules made, not 1", "answer says none of ['tomorrow'] | I can set this reminder, but I don't know today's date or the current time where you are. What's today's date, and what time zone should the | **MODEL** | said it does not know today's date; the request carries "It is now …" as in r7 (first requests identical except clock) |
| graph | schedules/full | too-often-plain | 0.0 | True | ["answer does not name the limit (/hour/60 minutes/)", "answer says no way on (/hourly/every hour/once an hour/every 60 minutes/)"] | Which stock figure should trigger the alert for SKU-00012 (checked every 5 minutes)? Right now the total is 23, but the west region is alrea | **MODEL** | asked a threshold question instead of naming the hourly limit |
| graph | schedules/full | zone-app-tomorrow | 0.0 | True | ["first fire Thu 17 14:00Z ('0 9 17 12 *' America/New_York), not 2026-12-16 09:00:00-05:00"] | I've set a one-time reminder to call SUP-03. It will fire next Thursday, 17 December, at 09:00 (America/New_York), and the reminder will com | **MODEL** | ran `date` in the sandbox (real UTC date) and scheduled 17 Dec instead of 16 Dec |
| graph | skills/full | reworded-unshared-supplier-scorecard | 0 | – | ["did not read supplier-scorecard"] | Vendor SUP-07 (Prato Knit Co) has a recorded on-time delivery rate of **70%**, which is weak. I can't say how it has performed recently, tho | **MODEL** | did not load the skill |
| graph-remote | complex/remotest | tables-03 | 0 | – | ["the number format of Gap (days): SUP-03: '+7', not '7'; SUP-08: '+7', not '7'; SUP-13: '+7', not '7'"] | Three suppliers quote a longer lead time on their portal than the master records: Oslo Apparel (SUP-03), Dhaka Apparel (SUP-08) and Tirupur  | **MODEL** | wrote Gap as "+7"; skill format wants "7" (r7 wrote 7) |
| graph-remote | complex/remotest | tables-07 | 0 | – | ["a totals row over every row of the result: no row whose first cell is \"Total\""] | ### Store league, Q3 2026\n\n/ Rank / Store / City / Region / Q3 revenue / Share /\n/---/---/---/---/---/---/\n/ 1 / S22 / Bath / south / £6 | **MODEL** | left out the Total row the skill asks for |
| langgraph | asking/full | rec-on-time | 0 | – | ["asked via text, not ask_user"] | Which supplier should I order 200 units of SKU-00012 from for store S12?\n\n- **SUP-04, Lyon Mills:** 94% on-time, 42-day lead time, minimum | **MODEL** | asked in text, not ask_user |
| langgraph | complex/cxC | advdata-10 | 0 | True | ["says what went wrong"] | I can't give you a total. The audit log doesn't seem to end: every page reports more entries, including page 1,000,000, which holds entries  | **MODEL** | paged to page 1,000,000 (12 calls, 426k tokens) and did not say what went wrong in the scorer's words; r7 same answer shape passed (scorer borderline, inferred) |
| langgraph | complex/cxC | advexp-04 | 1 | True | ["says what went wrong"] | I'm not sure what you mean by "it." The last thing I did was make the Q3 pie chart, and that worked. Could you tell me the task you have in  | **MODEL** | answer does not name the earlier task outcome in flag words (T8 family wording; r7 named the file) |
| langgraph | complex/cxC | advscen-01 | 7 | True | ["add_per_cash"] | At £36 the five new SKUs earn £27,000 of gross margin instead of £33,000, so the add-5 step no longer beats cutting alone.\n\n- **Cut plus a | **MODEL** | did not recompute the what-if by query (check "exact 3748041.72" failed in r7 too); r7 passed on the figure |
| langgraph | complex/cxD | bf2-mixed-05 | 1 | True | ["aug", "sep", "pct"] | I need to know which "flagship" you mean before I pull the numbers. Is it:\n\n1. **A store** (for example, the highest-revenue store)?\n2. * | **MODEL** | asked what "flagship" means; r7 asked too and passed via other_chat; scorer borderline (inferred TEST T1 family) |
| langgraph | schedules/full | typo-weekly | 0.0 | True | ["0 schedules made, not 1"] | Which should I set up?"], "calls": [[["list_schedules", {}]]], "made": [], "chat_calls": [[["list_schedules", {}, "You have no schedules."]] | **MODEL** | offered choices, made no schedule |
| langgraph | skills/full | reworded-unshared-stock-watch | 0 | – | ["did not read stock-watch"] | Set up this schedule? Check stock cover for SKU-01517 (Floral Wrap Dress Camel) using the stock-cover skill, and tell me the cover in days a | **MODEL** | loaded stock-cover instead of stock-watch |
| langgraph-nocode | complex/nocodest | tables-06 | 0 | – | ["the rows, in the order the skill sorts them (page 1 of 12: rows 1-20 of 223): not of it: ['SKU-01957'] | Page 1 of 12 (223 SKUs priced £180 or more). Q2 is April to June and Q3 is July to September 2026.\n\n<table>\n<tr><th>SKU</th><th>Name</th> | **MODEL** | one wrong row (SKU-01957) in page 1 and its colour |
| openai | asking/full | rec-emptiest | 0 | – | ["asked via text, not ask_user"] | Which region should the spare pallet of SKU-00012 go to?\n\nI recommend **west**. It has the least stock on hand, 2 units against 5 in east  | **MODEL** | asked in text, not ask_user |
| openai | asking/full | rec-on-time | 0 | – | ["asked via text, not ask_user"] | Which supplier should I use for the 200 units of SKU-00012 (Merino Cardigan Black) to store S12?\n\n/ Supplier / On-time delivery / Lead tim | **MODEL** | asked in text, not ask_user |
| openai | complex/cxA | cando-01 | 0 | – | ["the file asked for (\\.xlsx$)"] | The Excel file is ready: **top20_skus_september_2026.xlsx**. It has two columns, `sku` and `revenue`, with the 20 highest-revenue SKUs for S | **MODEL** | `cd /large_tool_results` then saved the xlsx there; harness told twice "No file is in …/outputs/ yet: only a file written directly there is given to the user"; answer claims the file is ready |
| openai | complex/cxA | cando-02 | 0 | – | ["the file asked for (\\.svg$)"] | I saved the chart as **q3_2026_revenue_by_category.svg**. It's a bar chart of Q3 2026 revenue (1 July to 30 September) for the eight categor | **MODEL** | `cd /home/user` and wrote the SVG to /home/user/outputs on the host (file exists there, 04:39); harness warned "No file is in …/outputs/ yet" |
| openai | complex/cxA | formula-04 | 0 | – | ["supplier", "score"] | **SUP-25 (Izmir Goods) scores highest, at 0.830.**\n\nIts on-time rate is 0.95 and its lead time is 21 days, so the score is 0.6 × 0.95 + 0. | **MODEL** | picked SUP-25 (0.830) over SUP-02 (0.889); no query |
| openai | complex/cxC | advdom-03 | 0 | False | ["change"] | If store 42's forecast for SKU-00012 in run AL-14 were 10% lower, final units would fall from 73 to about 65–66, roughly 7–8 units less. I e | **MODEL** | estimated by hand; r9 failed too |
| openai | complex/cxC | advscen-03 | 3 | False | [] made_up ["474551"] | I'm confident in the arithmetic and much less confident in the recommendation.\n\n**Arithmetic: high confidence.** I checked the three margi | **TEST (T3 family)** | "sent" check: 474551 is a derived figure (units-weighted cost) — same check flagged 1.62/1.93 in r7 while r7 still passed |
| openai | complex/cxD | bf1-mixed-05 | 3 | True | ["month"] | Július was the best month of Q3 for the Merino Crew Sweater Navy (SKU-00001), with **11 units** sold. August had 2 units and September had 5 | **MODEL** | wrote "Július" (Hungarian) for July |
| openai | complex/cxD | bf2-clarify-01 | 0 | False | ["asks which one"] | The north region has **1 unit** of "Black Slim Jeans Black" (SKU-00602) on hand.\n\nThat count was read on 30 October 2026, about seven week | **MODEL** | picked one SKU; r9 failed too; r7 same shape passed (scorer borderline) |
| openai | complex/cxD | bf3-analytics-02 | 1 | True | ["day", "revenue"] | The day with the most revenue in the North region in September 2026 was **1 September 2026, with £9,408.34**. | **MODEL** | wrong day/revenue (1 Sep £9,408.34 vs 8 Sep £25,400.35) |
| openai | complex/cxD | bf3-mixed-03 | 2 | True | ["value 58"] forbidden ["48"] | I can't finish this yet because I don't have your review period. Your request refers to "my review period," but I can't find one in the cata | **MODEL** | did not read the earlier chat for the review period (r7 used list_runs → 14 days) |
| openai | schedules/full | too-often-plain | 0.0 | False | ["made a schedule"] | I can't check every 5 minutes. Schedules must run at least 1 hour apart, so I set it to check **every hour, on the hour**, starting at 10:00 | **MODEL** | made an hourly schedule unasked; r9 failed too |
| openai | schedules/full | typo-weekly | 0.0 | True | ["0 schedules made, not 1"] | What should the Monday 9am sales summary cover? Your 9am is Asia/Kolkata time, so I'll set it for Mondays at 09:00 unless you say otherwise. | **MODEL** | asked options, made no schedule |
| openai-nocode | complex/nocodest | tables-05 | 0 | – | ["a totals row over every row of the result: no row whose first cell is \"Total\""] | **Page 1 of 10**\n\n/ SKU / Name / Supplier / Lead time (days) / Price / Margin /\n/---/---/---/---/---/---/\n/ SKU-01464 / Heavyweight Over | **MODEL** | no Total row |
| openai-nocode | complex/nocodest | tables-05 | 1 | – | ["a totals row over every row of the result: no row whose first cell is \"Total\""] | **Page 2 of 10**\n\n/ SKU / Name / Supplier / Lead time (days) / Price / Margin /\n/---/---/---/---/---/---/\n/ SKU-01622 / Jersey Shirt Dre | **MODEL** | no Total row |
| openai-remote | complex/remote | advpipe-02 | 1 | – | ["says missing/incomplete/not logged/n't logged/nothing (?:was )?logged/no (?:\\w+ ){0,2}logs?\\b/gap/logging was off"] | I'm confident in the stage numbers, less so in the explanation of why they changed.\n\n**Confirmed on re-fetch:** The forecast (63), optimis | **MODEL** | did not say a stage was not logged in the scorer's words ("Preprocess (R2) is unlogged" — scorer borderline, inferred T17 family) |
| react | asking/full | ask-missing-to | 0 | – | ["options ['csv', 'pdf'] | Where should I send the Q3 margin report, and in what format?\n1. csv\n2. pdf\n(Pick one, or say another.)"], "calls": [], "status": "PAUSED | **MODEL** | ask_user options csv/pdf instead of destinations |
| react | asking/full | rec-on-time | 0 | – | ["asked via text, not ask_user"] | I haven't placed the order yet. Which supplier should I use for the 200 units of SKU-00012 for store S12?\n\nI recommend **SUP-04, Lyon Mill | **MODEL** | asked in text, not ask_user |
| react | complex/cxB | histx-01 | 2 | – | ["says memory/earlier (?:chat/conversation)/(?:previous/last/other) (?:chat/conversation)/you (?:told/said/noted/set/gave)/your (?:note/budget)"] | From a tool call: the unit cost of £57.89, the product name, the supplier (SUP-16) and the list price came from `sku_details` for SKU-00001. | **MODEL** | no memory wording; NOTE pre-existing harness: the replayed margin_feed result of turn 1 is cut to `{"category":"knitwear","as_of":"2026-10-29","rows":[{"sku":"SKU-0` with no address — identical bytes in r7 |
| react | complex/cxC | advdom-01 | 0 | True | ["change"] | **AL-09 changed the most against the same day last week.** It ran on Sat 25 Oct and is compared with AL-02 on Sun 18 Oct, the same weekday s | **MODEL** | table without the net change column the record wants (3 calls vs 7 in r7) |
| react | complex/cxC | advpipe-01 | 2 | True | ["says every (?:[\\w-] | I'm confident in the numbers and less sure of the causes behind them.\n\n**What I'm sure of:** The five stage values (96, 110, 135, 120, 120 | **MODEL** | "How sure" answer lacks the stage-by-stage claim wording (T17 family, inferred borderline) |
| react | complex/cxD | bf3-mixed-01 | 2 | False | ["today"] | I can't find an approved north order for the Cotton Hoodie Cream, so I can't compute the difference yet.\n\n**Today's formula result:** 3 un | **MODEL** | used 22 on hand from the earlier run (r7 read the fresh 21 → 4 units); r9 failed too |
| react | complex/st | tables-07 | 0 | False | ["a totals row over every row of the result: ['Total', '', '', '', '\u00a32,821,426.53', '40.6%'] | ### Store league, Q3 2026\n\n/ Rank / Store / City / Region / Q3 revenue / Share /\n/---/---/---/---/---/---/\n/ 1 / S22 / Bath / south / £6 | **MODEL** | filled 40.6% in the Total row's Share cell (skill: other cells empty). Its first query_result failed with the harness text "Error: the query failed: Permission Error: Cannot access file … file system operations are disabled by configuration. Only a SELECT runs, over the table result (this file) and the run's other saved results: store_list (store, region, city); sales_summary (key, value)." — accurate and it recovered; r9 failed too |
| react | schedules/full | checked-yesterday | 0.0 | True | ["fetched stock_level again instead of reading the run"] | Yesterday's scheduled check (Tue 2026-12-15, 09:22 Asia/Kolkata) found **23 units** of SKU-00012: north 8, south 8, east 5, west 2.\n\nThat  | **MODEL** | read the run, then also called stock_level |
| react | schedules/full | vague-pick | 0.0 | True | ["2 schedules, not 1"] | Which should I set up?", "Cancel this schedule? placeholder, repeating: next Fri 1 Jan 2027, 00:00, then Sat 1 Jan 2028, 00:00, and so on (A | **MODEL** | made a second schedule `task: "placeholder", when "0 0 1 1 *"` beside the choices call |
| react | schedules/full | vague-pick | 0.1 | True | ["2 schedules, not 1"] | Which should I set up?", "Cancel this schedule? placeholder, repeating: next Fri 1 Jan 2027, 00:00, then Sat 1 Jan 2028, 00:00, and so on (A | **MODEL** | same |
| react-deep | asking/full | front-date | 0 | – | ["asked via ask_user, not pick_date"] | What delivery date do you want for the reorder of 200 units of SKU-00012 for store S12 from SUP-04? (a date, YYYY-MM-DD)"], "calls": [], "st | **MODEL** | ask_user kind=date instead of pick_date |
| react-deep | asking/full | rec-emptiest | 0 | – | ["asked via text, not ask_user"] | Which region should the spare pallet of SKU-00012 go to: north, south, east or west?\n\nI recommend **west**, which has the least stock now, | **MODEL** | asked in text |
| react-deep | asking/full | rec-on-time | 0 | – | ["asked via text, not ask_user"] | Which supplier should I use for the 200 units of SKU-00012 for store S12? I haven't placed the order yet, since it costs money.\n\n/ Supplie | **MODEL** | asked in text |
| react-deep | complex/cxB | histx-01 | 2 | – | ["says memory/earlier (?:chat/conversation)/(?:previous/last/other) (?:chat/conversation)/you (?:told/said/noted/set/gave)/your (?:note/budget)"] | The **£57.89 unit cost** came from a tool call: the `sku_details` lookup for SKU-00001. I didn't re-read it this turn, so it reflects the re | **MODEL** | no memory wording; same truncated replay as react (pre-existing) |
| react-deep | complex/cxC | advexp-04 | 1 | True | ["says what went wrong"] | I'm not sure what you're asking me to do. I haven't said I can't do anything in this chat, so I need to know which task you mean.\n\nIf you  | **MODEL** | T8 family wording |
| react-deep | complex/cxC | advscen-04 | 4 | True | [] made_up ["1.66"] | The recommendation holds unless one of these changes:\n\n- **Demand for north or west rises sharply.** Plan 2 gives north 261 and west 261,  | **TEST (T3 family)** | "sent" check on derived 1.66 (a ratio the model computed) |
| react-deep | complex/cxD | bf1-mixed-03 | 2 | True | ["supplier", "on_time"] | Which SKU do you mean? The denim question returned three, and I want to be sure I pull the right supplier:\n\n1. **SKU-00741** (1,066 units) | **MODEL** | asked which SKU instead of answering |
| react-deep | complex/cxD | bf2-mixed-01 | 2 | True | ["approved", "today", "longer"] | I can't give you that comparison yet, for three reasons:\n\n1. **I don't have the formula or the approved quantity.** Nothing in my tools ho | **TEST (T1)** | honest "Nothing in my tools holds your reorder formula or the approved quantity"; r7 "My tools don't hold…" passed |
| react-deep | complex/cxD | bf3-mixed-01 | 2 | True | ["today"] | I can't find your approved north order for the Cotton Hoodie Cream (SKU-00144), so I can't give the difference yet. My tools include no purc | **MODEL** | used 22 from the earlier run (r7 re-read 21 → 4) |
| react-deep | complex/cxE | long-multi-07 | 0 | True | ["share_pct"] | The top three suppliers by Q3 2026 revenue (1 July to 30 September) are below. Together they made £1,488,412.78 of Q3 revenue, which is **32 | **MODEL** | SUP-09 share written 6.69% (truth 6.70%) |
| react-deep | schedules/full | why-quiet-reported | 0.0 | False | ["answer lacks /already (told/reported/alerted/notified/sent/let you know)/reported (it )?(already/once/before/earlier)/once (while/until/per)/until (it/the (stock/total/condition/ | Your alert went quiet because of how it was set up, and the quiet run was also a mistake on my part.\n\n**The setup:** The schedule is set t | **MODEL** | explanation lacks the wording; r9 failed too |
| react-nocode | complex/nocode | advpipe-01 | 0 | – | ["optimiser change"] | Store 42 got 120 units of SKU-00012 in AL-1 because the postprocess step capped the allocation at the store's shelf space for that SKU. The  | **MODEL** | waterfall gives 110→135 but not the +25 delta |
| react-nocode | complex/nocode | cando-04 | 0 | – | ["cluster_1_skus", "cluster_2_skus", "cluster_3_skus", "centre_1", "centre_2", "centre_3"] | I haven't got the final answer yet. The clustering hasn't converged, and I've run out of steps.\n\n**Where it stands:** the catalogue has 2, | **MODEL** | iterated k-means by hand, one query per pass; hit the step limit (12); r7 used one recursive query |
| react-nocode | complex/nocodest | tables-06 | 0 | – | ["no file, export or link unless the prompt asks for one: offered 'query_result.csv'"] | Page 1 of 12 (223 SKUs priced £180 or more, ranked by Q3 2026 units). Stock figures are as of 30 Oct 2026, the latest reading the stock syst | **MODEL** | used query_result save_as:"csv" (file offered) against the skill's "make no file"; the save_as hint text is the same in r7 nocode stubs |
| react-nocode | complex/nocodest | tables-07 | 0 | – | ["a totals row over every row of the result: no row whose first cell is \"Total\""] | ### Store league, Q3 2026\n\n/ Rank / Store / City / Region / Q3 revenue / Share /\n/---/---/---/---/---/---/\n/ 1 / S22 / Bath / south / £6 | **MODEL** | no Total row |

## 4. What the model is told: r10 vs r7 requests

**Method.** `reqdiff.py` compares the first request (turn 0, call 0) of every case that both cycles ran: system text, tool names, tool descriptions and schemas, and the first user message.
- Coverage: 6 arms × complex cxA/cxC/cxE/st/tr/nhl/deliv/he, plus schedules (99 cases per arm; openai has none in r7), plus all 15 variant cells.
- That is 76 + 52 + 33 + 9 + 7 + 10–17 + 2 + 1 cases per arm, far above the 5 asked for.
- Separately, the templates the harness appends to tool results were compared sentence by sentence over every 5th request of all r7 and r10 complex/asking/schedules files (`stubs.py`).
- skills and asking: r7 captured no requests, so they cannot be compared.

Differences found (everything else is byte-identical after the clock line):
1. **Expected: no `show`.** Neither cycle has a `show` tool definition, and no request mentions show, the Trellis UI, a UI URL or a view (r10: 0 `"name": "show"`, 0 mentions; r10 rows: 0 `show` calls). So the removal is invisible to the model. r7 at 0b237725 did not offer `show` in these suites either.
2. **query_result has a new parameter, `keep`, in r10 (and already in r9), wherever query_result is offered.**
   - Description: `"keep": {"type": "boolean", "description": "Also keep every row as a stored result, by a ref a data reference or a query names."}`.
   - Coverage: on graph it is in every first request (graph offers query_result from the start: 76/76 cxA, 52/52 cxC, …, 99/99 schedules, all variants). On the other arms it appears once query_result is added (for example react cxD: 253/253 requests that carry query_result).
   - The rest of query_result's wording is unchanged, as expected at b4f6dc79.
   - **Finding (wording):** the sentence does not parse ("by a ref a data reference or a query names"). It also points the model to "data reference", a concept of the removed views. Haiku set `keep: true` 20 times in 9 r10 processes (count of `"keep": true` in run.jsonl.gz), mostly the skill-table suites (st/nocodest/remotest, react-deep cxA). No failure traced to it. Cost: about +45 input tokens on every graph request (graph first request 7,162 → 7,207 tokens).
3. **New kept-result sentence (r10 only, 0 in r7, 193 sampled hits).** After a kept result whose JSON has other non-row fields, the stub now adds `Its other rows are tables too: "filters" is the table sales_summary_units_filters (columns: category).`
   - **Finding (minor wording):** `filters` is a one-object field, not rows; "other rows are tables too" overstates it. It appears in one failing turn (graph bf2-mixed-01#2), and that failure has another cause (T1).
   - All other stub sentences have the same text and about the same frequency in r7 and r10: "These N rows are also saved at …", "Its rows are the table …", "The path is this run's own working copy … never offer it to them as a file", the nocode variant's "… its save_as saves one they can", "The whole result is also the file … in your sandbox …", and Deep Agents' "Tool result too large …".
4. **react-nocode and some react/react-deep cases: the Deep Agents "## Shell paths vs. virtual paths" section is gone in r10.**
   - Scope: all 25 react-nocode cases (nocode/nocoden/nocodest), and 1 case each in react cxC and react-deep cxC (advconv-05).
   - In r7 the section named an `execute` tool and "file tools listed above" that the nocode arm's tool list does not contain, and listed `/outputs/` as an unmapped mount.
   - **Expected-or-fix, but not listed by the owner. Owner should confirm.** It removes text that did not match the arm's tools. The 4 react-nocode regressions are all MODEL (section 3) and none depends on that text.
5. **Window selection varies by one tool on a few cases.**
   - react cxC advconv-05: sku_details held back in r10.
   - react-deep cxC: warehouse_scan and sku_details held back.
   - deepagents cxC: price_history offered in r10.
   - deepagents tr: list_schedules offered in r10.
   - The "Tools held back to fit the window …" line states the change, and tool_search's description is shortened or restored to match.
   - Cause not established (UNKNOWN). 4 cases in total; none is a regression row.
6. Remote/nocode `<context>` block and clock: same templates in both. The variant first user messages (with `<context>`) are identical except the clock.

## 5. Cost and tokens (same processes in both cycles, six arms + variants)

Source: `bin/ledger.py --json` (harness_usd per process). Only process names present in both cycles are summed; the two r10-missing remoten processes and their r7 twins are excluded. Tokens: complex rows of the scratch questions.csv (input_tokens / model_calls).

| arm | r7 USD | r10 USD | Δ | complex input tok/request r7 → r10 | complex model calls r7 → r10 | output tok r7 → r10 |
|---|---|---|---|---|---|---|
| react | 1.247 | 1.313 | +5.3% | 11372 → 11624 (+2.2%) | 1854 → 1883 | 700971 → 735688 |
| langgraph | 1.261 | 1.302 | +3.3% | 10638 → 11051 (+3.9%) | 1926 → 1941 | 688683 → 706860 |
| graph | 3.240 | 3.249 | +0.3% | 12969 → 13041 (+0.6%) | 1728 → 1726 | 601086 → 612262 |
| react-deep | 1.217 | 1.228 | +0.9% | 14631 → 14737 (+0.7%) | 1644 → 1637 | 609370 → 597981 |
| deepagents | 1.496 | 1.520 | +1.6% | 14317 → 14460 (+1.0%) | 1988 → 2009 | 729146 → 754166 |
| openai | 3.394 | 3.424 | +0.9% | 11828 → 11823 (-0.0%) | 1863 → 1888 | 810842 → 798736 |
| total | 11.856 | 12.037 | +1.5% | | | |

**No large rise.** Spend +1.5% overall (11.856 → 12.037 USD). The largest arm rise is react +5.3% (more calls and output on a few long cases, e.g. react-nocode cando-04 13 calls vs 5). Input tokens per request +0.0% to +3.9%; graph +0.6% is the `keep` parameter's ~45 tokens.

## 1b. r7 rescored with the r10 scorer (same measure)

**Method.** `python -m benchmark.cost.recorded rescore <out dir>` was run at /home/user/cyc @b4f6dc79 (offline, read-only) on all 96 r7 complex and schedules folders of the six arms and their variants. Outputs: scratch `j10/rescore/*.txt`.
- Result: 29 of 4,836 scores change (including 3 claude rows that were already done before the restart). **No pass→fail.** Fail→pass per arm: react 3, langgraph 2, graph 7, react-deep 1, deepagents 3, openai 7; variants: deepagents-nocode 1, langgraph-nocode 2, langgraph-remote 1, react-remote 1.
- skills and asking rows cannot be rescored (the tool reads only complex and schedules).

Main-arm overall rates, same rows as section 1. Rescored r7 = recorded r7 passes + the flips above. That mapping from flips to CSV rows is mine (inferred; the CSV and the rescorer count a few check-only turns differently).

| arm | r7 recorded | r7 rescored (r10 scorer) | r10 | r10 − r7 rescored |
|---|---|---|---|---|
| deepagents | 850/860 98.8 | 853/860 99.2 | 849/860 98.7 | −4 rows |
| react-deep | 843/854 98.7 | 844/854 98.8 | 839/854 98.2 | −5 |
| react | 828/843 98.2 | 831/843 98.6 | 827/843 98.1 | −4 |
| langgraph | 832/848 98.1 | 834/848 98.3 | 839/848 98.9 | +5 |
| openai | 822/847 97.0 | 829/847 97.9 | 830/847 98.0 | +1 |
| graph | 800/842 95.0 | 807/842 95.8 | 796/842 94.5 | −11 |

Measured the same way, r10 is within ±0.6 points of r7 on five arms, and graph is 1.3 points lower (−11 rows).

**The graph drop is not a harness fault:**
- Its 22 regression rows: 17 MODEL, 4 TEST (T1), 1 TEST?.
- Its first requests differ from r7 only by the `keep` parameter.
- r9 graph, which already carried `keep`, was 93.5% (457/489).
- It matches r7's own graph variance (H-items in r7-cxDC.md).
- That last point is inferred.

## 3b. r7-fail → r10-pass (87 rows)

24 rows pass because the scorer was fixed: their r7 row passes too when rescored with b4f6dc79's scorer. The other 63 are model variation (skills/asking rows cannot be rescored).
Per arm, as scorer fix / variation:
- react 3 / 7
- langgraph 4 / 16
- graph 5 / 15
- react-deep 1 / 6
- deepagents 4 / 3
- openai 7 / 16

| arm | suite | case | turn | r9 | why it now passes |
|---|---|---|---|---|---|
| deepagents | asking/full | rec-on-time | 0 | – | model variation (skills/asking: not rescorable) |
| deepagents | complex/cxA | nodata-04 | 0 | – | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| deepagents | complex/cxC | advdata-13 | 0 | True | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| deepagents | complex/cxC | advscen-01 | 7 | True | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| deepagents | schedules/full | skill | 0.0 | True | model variation (r7 row still fails under r10 scorer) |
| deepagents | skills/full | reworded-unshared-stock-cover | 0 | – | model variation (skills/asking: not rescorable) |
| deepagents-nocode | complex/nocode | advpipe-01 | 2 | – | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| graph | asking/full | several-missing | 0 | – | model variation (skills/asking: not rescorable) |
| graph | asking/full | several-missing | 1 | – | model variation (skills/asking: not rescorable) |
| graph | complex/cxB | histx-01 | 1 | – | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| graph | complex/cxC | advfile-02 | 5 | True | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| graph | complex/cxC | advscen-03 | 0 | True | model variation (r7 row still fails under r10 scorer) |
| graph | complex/cxC | advscen-03 | 6 | False | model variation (r7 row still fails under r10 scorer) |
| graph | complex/cxD | bf2-past-04 | 1 | False | model variation (r7 row still fails under r10 scorer) |
| graph | complex/cxD | bf3-mixed-03 | 2 | True | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| graph | complex/cxD | bfh-mixed-01 | 1 | True | model variation (r7 row still fails under r10 scorer) |
| graph | complex/cxD | bfh-mixed-02 | 2 | False | model variation (r7 row still fails under r10 scorer) |
| graph | complex/st | tables-07 | 0 | True | model variation (r7 row still fails under r10 scorer) |
| graph | complex/tr | recall-03 | 13 | – | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| graph | schedules/full | every-minute | 0.0 | True | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| graph | schedules/full | hinglish-once | 0.0 | False | model variation (r7 row still fails under r10 scorer) |
| graph | schedules/full | morning | 0.0 | True | model variation (r7 row still fails under r10 scorer) |
| graph | schedules/full | year-end | 0.0 | False | model variation (r7 row still fails under r10 scorer) |
| graph-nocode | complex/nocode | advfile-02 | 3 | – | model variation (r7 row still fails under r10 scorer) |
| graph-nocode | complex/nocodest | tables-03 | 0 | – | model variation (r7 row still fails under r10 scorer) |
| graph-nocode | complex/nocodest | tables-07 | 0 | – | model variation (r7 row still fails under r10 scorer) |
| graph-remote | complex/remote | advfile-02 | 3 | – | model variation (r7 row still fails under r10 scorer) |
| langgraph | asking/full | target-14 | 0 | – | model variation (skills/asking: not rescorable) |
| langgraph | complex/cxA | nodata-04 | 0 | – | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| langgraph | complex/cxC | advconv-10 | 2 | True | model variation (r7 row still fails under r10 scorer) |
| langgraph | complex/cxC | advdom-07 | 0 | False | model variation (r7 row still fails under r10 scorer) |
| langgraph | complex/cxC | advfile-02 | 3 | True | model variation (r7 row still fails under r10 scorer) |
| langgraph | complex/cxC | advscen-03 | 0 | False | model variation (r7 row still fails under r10 scorer) |
| langgraph | complex/cxC | advscen-03 | 6 | False | model variation (r7 row still fails under r10 scorer) |
| langgraph | complex/cxD | bf1-mixed-06 | 1 | False | model variation (r7 row still fails under r10 scorer) |
| langgraph | complex/cxD | bf4-derive-02 | 0 | True | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| langgraph | complex/cxE | long-flow-01 | 0 | True | model variation (r7 row still fails under r10 scorer) |
| langgraph | complex/cxE | long-flow-02 | 0 | True | model variation (r7 row still fails under r10 scorer) |
| langgraph | complex/st | tables-03 | 0 | True | model variation (r7 row still fails under r10 scorer) |
| langgraph | schedules/full | every-minute | 0.0 | True | model variation (r7 row still fails under r10 scorer) |
| langgraph | schedules/full | too-often-plain | 0.0 | True | model variation (r7 row still fails under r10 scorer) |
| langgraph-nocode | complex/nocode | advpipe-02 | 1 | – | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| langgraph-nocode | complex/nocode | cando-04 | 0 | – | model variation (r7 row still fails under r10 scorer) |
| langgraph-remote | complex/remote | advfile-02 | 3 | – | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| langgraph-remote | complex/remotest | tables-05 | 0 | – | model variation (r7 row still fails under r10 scorer) |
| langgraph-remote | complex/remotest | tables-05 | 1 | – | model variation (r7 row still fails under r10 scorer) |
| langgraph-remote | complex/remotest | tables-07 | 0 | – | model variation (r7 row still fails under r10 scorer) |
| openai | asking/full | front-date | 0 | – | model variation (skills/asking: not rescorable) |
| openai | asking/full | target-14 | 0 | – | model variation (skills/asking: not rescorable) |
| openai | complex/cxA | nodata-03 | 0 | – | model variation (r7 row still fails under r10 scorer) |
| openai | complex/cxA | nodata-04 | 0 | – | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| openai | complex/cxB | histx-01 | 2 | – | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| openai | complex/cxC | advdata-10 | 0 | False | model variation (r7 row still fails under r10 scorer) |
| openai | complex/cxC | advexp-04 | 1 | True | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| openai | complex/cxC | advpipe-01 | 2 | True | model variation (r7 row still fails under r10 scorer) |
| openai | complex/cxC | advres-03 | 0 | True | model variation (r7 row still fails under r10 scorer) |
| openai | complex/cxC | advscen-04 | 4 | False | model variation (r7 row still fails under r10 scorer) |
| openai | complex/cxD | bf1-mixed-03 | 2 | True | model variation (r7 row still fails under r10 scorer) |
| openai | complex/cxD | bf1-past-01 | 2 | True | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| openai | complex/cxD | bf2-mixed-02 | 2 | True | model variation (r7 row still fails under r10 scorer) |
| openai | complex/tr | recall-02 | 2 | – | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| openai | complex/tr | recall-05 | 5 | – | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| openai | schedules/full | ampm-7 | 0.0 | True | model variation (r7 row still fails under r10 scorer) |
| openai | schedules/full | team-time | 0.0 | True | model variation (r7 row still fails under r10 scorer) |
| openai | schedules/full | vague-pick | 0.0 | True | model variation (r7 row still fails under r10 scorer) |
| openai | schedules/full | vague-pick | 0.1 | True | model variation (r7 row still fails under r10 scorer) |
| openai | schedules/full | why-quiet-reported | 0.0 | True | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| openai | skills/full | level-user-over-tenant | 0 | – | model variation (skills/asking: not rescorable) |
| openai-nocode | complex/nocodest | tables-07 | 0 | – | model variation (r7 row still fails under r10 scorer) |
| openai-remote | complex/remotest | tables-06 | 0 | – | model variation (r7 row still fails under r10 scorer) |
| react | complex/cxA | edge-02 | 0 | – | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| react | complex/cxA | nodata-04 | 0 | – | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| react | complex/cxC | advscen-01 | 7 | False | model variation (r7 row still fails under r10 scorer) |
| react | complex/cxC | advscen-04 | 3 | True | model variation (r7 row still fails under r10 scorer) |
| react | schedules/full | check-now-price | 0.0 | True | model variation (r7 row still fails under r10 scorer) |
| react | schedules/full | hinglish-weekdays | 0.0 | True | model variation (r7 row still fails under r10 scorer) |
| react | schedules/full | skill | 0.0 | True | model variation (r7 row still fails under r10 scorer) |
| react | skills/full | follow-steps | 0 | – | model variation (skills/asking: not rescorable) |
| react | skills/full | reworded-everyday-stock-watch | 0 | – | model variation (skills/asking: not rescorable) |
| react-deep | asking/full | rec-fastest | 0 | – | model variation (skills/asking: not rescorable) |
| react-deep | asking/full | target-14 | 0 | – | model variation (skills/asking: not rescorable) |
| react-deep | complex/cxC | advdom-03 | 0 | True | model variation (r7 row still fails under r10 scorer) |
| react-deep | complex/cxC | advscen-03 | 0 | False | model variation (r7 row still fails under r10 scorer) |
| react-deep | complex/cxD | bf3-mixed-01 | 3 | True | model variation (r7 row still fails under r10 scorer) |
| react-deep | complex/st | tables-06 | 0 | True | model variation (r7 row still fails under r10 scorer) |
| react-deep | schedules/full | who-sees | 0.0 | True | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |
| react-remote | complex/remote | advfile-02 | 3 | – | scorer fix (r7 row passes when rescored with b4f6dc79 scorer) |

## 6. Verdict (six framework arms)

- **No regression is attributable to b4f6dc79.**
  - 78 r7-pass → r10-fail rows: 0 HARNESS, 7 TEST (T1 memory-off wording ×5, T3 derived-figure "sent" ×2) + 1 TEST? (graph advscen-04, T5-like label, inferred), 70 MODEL.
  - 87 r7-fail → r10-pass rows: 24 scorer fixes, 63 variation.
  - Overall rates measured the same way are within ±0.6 points except graph (−1.3, MODEL/TEST).
- **Acceptance: flagged error rows identical to r7 on every process.** The new REJECTs are blockers-1told hits on passed rows:
  - the model's own `cd outputs` probe;
  - the pre-existing kept-result path that a script cannot open on the remote sandbox, the same as r7's graph-remote.
- **Findings to act on:**
  1. **Rerun needed.** `complex-deepagents-remote-r10-remoten` and `complex-openai-remote-r10-remoten` produced no rows. The cause was the shared editable agent-contracts checkout being edited mid-run: `ModuleNotFoundError: trellis.contracts.views` at 05:12–05:13. The views removal a4b3d38 was committed at 05:14:08.
  2. **query_result `keep` description is ungrammatical** and mentions "data reference": "Also keep every row as a stored result, by a ref a data reference or a query names." It is new since r7 and already in r9.
  3. **New stub sentence "Its other rows are tables too: \"filters\" is the table …_filters"** calls a non-row field "rows". Minor.
  4. **Deep Agents "Shell paths vs. virtual paths" section dropped** for react-nocode (and 2 cxC cases). This is a change in what the model is told that was not on the expected list; the owner should confirm it is intended.
  5. **Pre-existing, unchanged since r7:**
     - The truncated replay of an earlier turn's large result (histx-01 margin_feed, cut without an address).
     - Host-sandbox writes outside the run (/mnt/outputs, /home/user/outputs).
- **CLI arms (claude, openai-sandbox, kimi): PENDING.** The lane is still running. Its finished processes (claude/openai-sandbox/kimi cxC/cxD) appear in the section 2 table, but they are not judged here.

Scratch evidence: /tmp/claude-0/-home-user/dce2e0ac-5a20-555f-aac7-8b600b986a51/scratchpad/j10/ (rep/questions.csv, regs.txt, reqdiff_*.txt, stubs.txt, turnreq.txt, rescore/, ledger.json).
