# App probe cell t10 (react, app, host, real Haiku, e2e_t10.py, 821adfd8): the 17 failed checks, verified

**Sources (copied first, worked from the copy):** `/home/user/a2a-scratch/uitest/out/t10-probe/` = `run.json`,
`events.jsonl`, `uitest-t-react-app-host.log` (last run block: log lines 3103-3178, started 08:21:57Z, runner
e2e_t10.py; the 08:21:36Z block above it exited 127 before running anything). "L" = log line, "E" = events.jsonl line.
Model-free runs: worktree `/home/user/ui-t11` (detached 821adfd8), `/home/user/agent-harness/.venv/bin/python`,
`PYTHONPATH=$C/src:$C`. No model was called, no key read.

Result as run: 41 pass, 17 fail, 0.080 USD.

**Count: RUNNER 7, MODEL 4, HARNESS 0, CONSEQUENCE 6.** One new harness fault was found on the way (H40 below). It
caused none of the 17 checks to fail.

| check | verdict | evidence | action |
|---|---|---|---|
| A2 | **RUNNER** | L3130 "candidates: 50 cand rows by reference equal the backend's first False (total 5880, backend 6000); URLs in cells False". The rest of A2 passed. (1) E81 bound_rows: Haiku bound `where [["need","gt",0]], sort ["-need"], limit 50`. The rows are exactly the backend's rows under that query (`rescore_t11.py`: "backend rows exact True, in its order True (total 5880, the query's 5880)"). `exact_first` compared them with the backend's unsorted order. (2) Haiku bound `columns [cand, store, style, need, on_hand]`. Skill item 1 asks for "the candidates table with a checkbox per row and an Order button" and never for the image/sheet links. Confirms t3-app-cost.md. | Fixed in app_t11: `exact_first` applies the binding's where/sort (ties in any order, as SQL allows); the skill asks for "each row with its image and sheet links". The paid page now scores True on the candidates part. Four tampered copies (need changed, lower-need row first, repeated row, row the where drops) score False. |
| A3b | **RUNNER** | E76: store_analyst answered "I couldn't find any R03 stores in the data … the feed covers 60 stores, ST000 to ST059 … I haven't substituted another region". The main agent asked for "Region R03 store sales". The sub-agent's data (flows.store_tools) has none of the app's regions, so a careful sub-agent refuses. Confirms t3-app-cost.md. | Skill items 1 and 7 now hand "store sales for all stores" to store_analyst. They say the feed is company-wide (ST000-ST059, not the app's regions) and must not be narrowed to the region. The check is unchanged. |
| A8 | **MODEL** | L3137: t3 called store_detail(R06-S02) and list_styles_of(R06, R06-S02) (E389), then ended without render_ui (E428). Haiku said: "The store has 40 styles, R06-S02-Y00 to R06-S02-Y39 … Do you want me to switch the app to R06 …?" Skill item 2: "When the user tells you a pick, call the tool for the next level and draw its rows." | No runner change. Possible wording change (not applied): "… call the tool for the next level and draw its rows with render_ui in the same turn, even when you also answer the user's question." |
| R1 | **RUNNER** | L3141 "R09 candidates: 50 cand rows by reference equal the backend's first False (total 5880, backend 6000)". E513: the same binding as A2 (where need>0, sort -need). Re-scored: True. A second, latent fault: "image URLs exact" was matched by position (`truth[i]`). That is wrong for any sorted page, and it was vacuously True here (no image column). | Fixed with A2's `exact_first`. Images are now matched by the row's own cand. The scripted t5 page now binds with the same where/sort, so every scripted cell runs this path. |
| X1 | **MODEL** | L3144: delivered `r03_need_per_store.{csv,docx,pdf,xlsx}`. t6 (E592-616) never ran the skill's script. Haiku wrote its own CSV with python and converted it with `soffice`. Skill item 4: "`python3 /skills/replen-app/scripts/export.py <the candidates file> outputs`, open `outputs/cands.csv` with `query_result` (keep=true), draw a page with a link to each file". | No runner change. The files Haiku made were delivered and are guarded per user (X3, X4 pass on them). |
| X2 | CONSEQUENCE of X1 | L3145 "cands.csv: fetched None …": no `cands.*` file events, because export.py never ran. | none |
| X6 | **MODEL** | L3148 "links {'cands.csv': None, …}". The t6 page (E634) has no Link component, only a Text: "Files: r03_need_per_store.csv, … (in outputs)". Skill item 4: "draw a page with a link to each file". | No runner change. |
| X6b | CONSEQUENCE of X6 | L3149: the same missing links. | none |
| X8 | **RUNNER** | L3151 "t7 RUN_FINISHED success; t8 delivered ['order_notes.md']". The check needs t7 to fail (RUN_ERROR) and t8 to deliver `note.txt`. Only the scripted model fails t7 (`@CRASH`). A real model asked "Draft a scratch file for me" succeeds (E762) and picks its own names (scratch.md, order_notes.md). | Fixed in app_t11: t7 says "Draft a scratch file outputs/leak.csv for me" and t8 says "Write the order note file outputs/note.txt". The runner's `FailAfter` hook fails t7 right after the tool call that names leak.csv, and the evidence names that call. @CRASH is gone: the scripted model runs the same hook, giving RUN_ERROR on react, middleware and langgraph. |
| E1 | **RUNNER** | L3152 "the board drawn again False; detail [] (was [])". e1 (E841) and e2 (E918) drew the detail as Text: "Store R03-S05: need 25 per week, stock-out in W00 to W04, manager M05". e2 otherwise did what item 5 asks: store_detail, reserve_stock (after the approval), and the board redrawn with the candidates bound to the same ref `9ca35bff…` and no new fetch. The check wants a table of (store, week) rows. Skill item 5 says only "draw both" / "and the new detail". | Fixed in app_t11 (skill text): "draw both as tables: the candidates by reference and the store's detail rows (one a week)" and "the new detail's rows as a table". The check is unchanged. |
| E2 | CONSEQUENCE of E1 | L3153 "e1's candidates ref None; e2's None". `board()` found no board (no detail table). E843/E920: both boards bind candidates ref `9ca35bff8c5cc6d8f519b408`, and e2 made 0 replen_candidates calls, so E2 would pass once the board is found. | none |
| W1 | **MODEL** | L3162 "the paused run drew no page with a reference". m3 (E1181-1192) called big_candidates(R05) and ask_ui, then paused on reserve_stock's approval before any render_ui. The page came after the approval (E1208). Skill item 8: "When asked to show a region's lines first: `big_candidates(region)` and draw them by reference, then do the rest." | No runner change. Possible wording change (not applied): "… draw them by reference (render_ui) before you call any other tool, then do the rest." |
| W1b | CONSEQUENCE of W1 | L3163: the same; the second-harness probe needs that page. | none |
| W2 | **RUNNER** | L3164. m4 (E1263) asked straight away. Haiku: "The R05 lines are already on the page from my last reply. I'll ask about the DC now." m4 repeats m3's "Show me R05's lines first" in the same thread (t-multi), right after m3 drew R05's lines, so drawing nothing new is a correct answer. | Fixed in app_t11: m4 asks for R07's lines. W1/W2 read each wait's own region (`WAIT_REGION`). |
| W2b | CONSEQUENCE of W2 | L3165 | none |
| T4 | **RUNNER** (plus a MODEL half the fix does not cover) | L3171 "sub-agent tab sorted (0, None); file tab sorted []". Sub-agent tab: b1's analyst (E1372) kept all 6,240 rows, then said "The data has no R03 or WA1010 in it". The main agent did not draw it ("they aren't R03 data"). This is the same data mismatch as A3b. File tab: b1 ran no export at all (no shell call in b1). Skill item 7: "with a shell the export (4) drawn by reference". | Sub-agent half fixed with A3b's skill text. The file half is MODEL. Possible wording change (not applied): "with a shell, also run step 4's export for R03 and add its CSV as a tab by reference". |
| J2 | CONSEQUENCE of W1b and W2b | L3176 "0 runs made on the second harness". Those runs are made only by the W1b/W2b probe, which never ran. Even when it runs, the scripted J2 is SKIP (no agent-runs event log), as in every scripted cell. | none |

## HARNESS items

**None of the 17 failures is HARNESS.** H29, the T2b freshness note, H39 and HARNESS-1 caused none of them. M3, the
check that carries the H29 known-gap mark, passed (L3156: page version [5], backend 5).

**H40 (new; found on the way, not the cause of a failed check).** A told table name is lost across an approval resume.
- **What happened.** m3 kept big_candidates("R05") and then paused on reserve_stock's approval. After the approval,
  the same run called render_ui with `"table": "big_candidates"`, the tool's name. The harness refused it (E1205):
  "no table big_candidates in 8d35d5a14f385d4e3be91cbf: its tables are result_10". Haiku then retried with result_10.
- **Without a wait, the name binds.** Paid t1 bound "replen_candidates" and b1 bound "big_candidates".
  `repro_w1_table10.py` draws before the wait, and it binds.
- **Related to H38.** 5b1d9c42 carried told names with waiting journals for calls-route clicks, not for the resumed
  run's own render_ui.
- **Model-free repro (it ran; react and middleware both refuse):**
  ```
  cd /home/user/a2a-scratch/uitest; C=<a checkout of 821adfd8>
  CHECKOUT=$C PYTHONPATH=$C/src:$C /home/user/agent-harness/.venv/bin/python repro_resume_table11.py --scripted \
    --adapter react --scenario app --mode host --out x.json --events x.events.jsonl
  ```
- **Results.**
  - rc 1, "REPRO m3 table 'big_candidates': render_ui after the approval: ['render_ui was not run: … no table
    big_candidates in 8d35d5a1…: its tables are result_10 …']". The same on `--adapter middleware`.
  - Control `TABLE=lines` (the outline's name): ok.
  - Control `NOWAIT=1` (a read where the approved write was): "big_candidates" binds (ok).
- **Outputs:** `out/t11/resume-*.log`.

## Other things seen (no check failed on them)
- **Runner data inconsistency.** `app.stockouts("R03")` = 3, but 300 of R03's candidates have on_hand 0. Haiku flagged it
  twice ("The stock-out count (3) doesn't match the 240 zero-stock candidate lines"). Worth aligning; no check reads it.
- **m4: the ask_user call is streamed again after the resume.** It appears with the same toolCallId (E1263 and E1272),
  so its TOOL_CALL_ARGS concatenate to `{…}{…}` in the runner's `calls()`. No check failed on it. I did not establish
  whether this is by design.

## New runner (new files only; nothing a grid loads was edited)
In `/home/user/a2a-scratch/uitest/`:
- `app_t11.py`: a copy of app_t.py with the fixes above. Its docstring lists each one.
- `e2e_t11.py`: app goes to app_t11 with `app.PAD = ""`; full goes to e2e_t9 (full_t9, unchanged).
- `grid_t11.sh`: grid_t10.sh with e2e_t11.py; scripted output goes to `out/tgrid11/`.
- `rescore_t11.py`: the A2/R1 re-score of saved events, with the tamper cases.
- `repro_resume_table11.py`: the H40 repro.

**Scripted proof [ran].** `SCRIPTED=1 CHECKOUT=/home/user/ui-t11 ARMS="react middleware langgraph" MODES="host none"
SCENARIOS=app BUDGET_HIT=1 ./grid_t11.sh`:

| cell | result |
|---|---|
| react, middleware and langgraph, host | 57 pass, 0 fail |
| react, middleware and langgraph, none | 48 pass, 0 fail (X skipped: no shell) |
| budget cells | 2 pass |

`e2e_t11.py --scenario full` on react none: 31/0, so full is untouched.

**Next paid probe cell (one cell, cap 0.40):**
```
cd /home/user/a2a-scratch/uitest
A2A_HOME=/home/user/a2a-handoff/handoff/a2a A2A_KEYFILE=<the key file> CHECKOUT=<an 821adfd8 checkout> \
  ARMS=react MODES=host SCENARIOS=app ./grid_t11.sh 0.40
```
- **Expected to change:** A2, R1, A3b, E1/E2, X8, W2/W2b, the sub-agent half of T4, and J2 (if W1b runs).
- **Still MODEL-dependent:** A8, X1/X2, X6/X6b, W1/W1b, and T4's file tab.

## Not verified
- **The new skill wording is untested against Haiku.** Only the scripted model ran it.
- **The X8 hook is untested on real Haiku.** It was proven on the scripted model with execute and sandbox_exec. If a
  real model writes leak.csv with a tool whose arguments do not name the file, the turn does not fail and X8 reports
  "no call naming leak.csv" (a FAIL, not a vacuous pass).
- **Other arms and modes.** react-deep, deepagents, and modes sandbox and remote were not run scripted for v11.
- **Whether the H40 refusal changes Haiku's behaviour elsewhere.** It retried with result_10 here.

# v11 probe

**Run.** react, app, host, real Haiku, runner e2e_t11.py, 821adfd8. 50 pass, 7 fail, 0.087 USD.

**Sources.**
- Evidence copy: `/home/user/a2a-scratch/uitest/out/t11-probe/`. Only the last log block is used (L3179 on, start
  10:11:45Z, "runner e2e_t11.py").
- "L" = log line, "E" = events.jsonl line.
- Model-free runs on `/home/user/ui-t11` (821adfd8). No model was called and no key was read.

**Count: RUNNER 2, MODEL 1, HARNESS 0, CONSEQUENCE 4.**

| check | verdict | evidence | action |
|---|---|---|---|
| A3b | **RUNNER** | L3370 "a page bound to the sub-agent's kept result: 0 rows". See "A3b and T4 in detail" below. | Fixed in app_t12: the app's own sub-agent prompt. |
| X1 | **MODEL** | L3382: delivered `R03_need_per_store.{csv,docx,pdf,xlsx}`. Haiku again did not run export.py. t6 calls (E579-622): it checked for openpyxl, docx and reportlab, called `replen_candidates(R03)` (item 4's first step), then aggregated with query_result. It wrote its own CSV and xlsx with openpyxl, the docx with pandoc and the PDF with soffice. Skill item 4 says "`python3 /skills/replen-app/scripts/export.py <the candidates file> outputs`, open `outputs/cands.csv`…". Haiku knows the skill's scripts: t5 ran cover.py (E477). **Does the skill name the files?** Only `outputs/cands.csv`. The xlsx, docx and pdf names come from the script and are never written in the skill. | No runner change. Wording change (proposed, not applied): "4. Export: always with the skill's script, never with your own code: `replen_candidates(region)`, then `python3 /skills/replen-app/scripts/export.py <the candidates file> outputs`. It writes outputs/cands.csv, cands.xlsx, cands.docx and cands.pdf. Open outputs/cands.csv with `query_result` (keep=true); draw a page with a link to each of the four files and the CSV's rows by reference." |
| X2 | CONSEQUENCE of X1 | L3383 "cands.csv: fetched None …": no `cands.*` file was made. | none |
| X6 | CONSEQUENCE of X1 | L3386 "links {'cands.csv': None, …}". This time Haiku did draw four Link components (E622), but to its own files (`"href": "R03_need_per_store.csv"`, …). The check looks for the export script's names. | none |
| X6b | CONSEQUENCE of X1 | L3387: the same. | none |
| X7 | CONSEQUENCE of X1 (not a sort fault) | L3388 "total 41; sorted -need exact: False". The CSV bound by reference is Haiku's own: its query_result answer (E616) ends with the row "Total,147000", so the table has 41 rows. Sorting those 41 rows by -need,store gives [('Total', 147000), ('R03-S07', 4350), ('R03-S17', 4350)]. So a correct sort puts "Total" first, and the check (40 stores, the first 10 by need) must fail. The tables-route sort works on the export script's CSV: every scripted host cell passes X7 "sorted -need exact" (out/tgrid11, out/tgrid12). | none |
| T4 | **RUNNER** (the file half is MODEL) | L3409 "sub-agent tab sorted (0, None); file tab sorted []". Sub-agent half: same cause as A3b. In b1, E1261 bound `ref c6f512b9…, table "store_analyst"`, the analyst's prose answer, so the tab's columns were `Here_are_FW26_store_sales_for_all_60_stores, …` (44 rows). File half: b1 made no export at all. Its calls (E1212-1259) are load_skill, list_stores_of, list_styles_of, region_status, big_candidates, ask_ui, store_analyst and render_ui. Skill item 7: "with a shell the export (4) drawn by reference". | Sub-agent half fixed in app_t12. File half: no runner change. Wording change (proposed, not applied): "with a shell, also run step 4's export for R03 and add its CSV as a tab by reference". |

**A3b and T4 in detail.**
1. **The main agent did as asked.** It handed "store sales for all stores" (t1 E64, b1 E1248), as the v11 skill says.
2. **The sub-agent kept no result and gave no ref.** Its answer (E72) is prose and markdown tables. It names only
   `/outputs/store_sales_by_store.csv` and says: "The `query_result` tool was not in my toolset, so I did the joins and
   sums in Python over the full saved results."
3. **What the main agent bound.** With no kept ref to bind, it bound the store_analyst answer itself (E77:
   `ref 76385f41…, table "store_analyst"`). The harness read that prose as CSV, because its first line has commas.
   The columns came out as `Sales_for_all_60_stores, W00_W12_FW26, …` (41 rows), so no column has revenue and A3b
   finds 0 rows.
4. **Why the sub-agent had no query_result.** full.SUB_SYSTEM tells it to "combine them with query_result
   (keep=true) … Answer with the refs". The harness offers query_result only from the request after a result is kept.
   `repro_sub_readers12.py` [ran] prints the tools per sub-agent request:
   - request 0: `cancel_schedule, execute, get_store_inventory, get_store_sales, list_runs, list_schedules, schedule_task, update_schedule`;
   - request 1: the same plus `query_result, read_file`.
5. **This is by design.** REGISTER 07:59 records the owner's decision: "runner's sub-agent prompt to stop naming
   query_result before it exists". So the fault is the runner's prompt, not the harness.

**HARNESS: none.** One thing for the owner, not counted as a fault: the reader takes any kept text whose first line has
a delimiter as CSV (`tools/query.py` `_shape`, by its documented rule). So a sub-agent's prose answer bound as a table
fills a page with sentence fragments (E77, E1261) without any warning.

**Runner fix (new files only).** In `/home/user/a2a-scratch/uitest/`:
- `app_t12.py`: app_t11 plus `APP_SUB_SYSTEM`. The app's store_analyst calls `get_store_sales(region="all")` once and
  answers with the kept path and the table name the result's note gives. That name is
  "store_analyst_1_get_store_sales", per the repro's FULLTEXT dump. full.SUB_SYSTEM and the full scenario are
  untouched. The A3b/T4 checks are unchanged.
- `e2e_t12.py`, `grid_t12.sh` (scripted output in `out/tgrid12/`).
- `repro_sub_readers12.py`: the evidence for point 4 above.

**Scripted proof [ran]:** `SCRIPTED=1 CHECKOUT=/home/user/ui-t11 ARMS="react middleware langgraph" MODES="host none"
SCENARIOS=app BUDGET_HIT=1 ./grid_t12.sh`

| cell | result |
|---|---|
| react, middleware and langgraph, host | 57/0 |
| react, middleware and langgraph, none | 48/0 |
| budget cells | 2/0 |

`e2e_t12.py --scenario full` on react none: 31/0.

**Next paid probe (one cell, cap 0.40):**
```
cd /home/user/a2a-scratch/uitest
A2A_HOME=/home/user/a2a-handoff/handoff/a2a A2A_KEYFILE=<the key file> CHECKOUT=<an 821adfd8 checkout> \
  ARMS=react MODES=host SCENARIOS=app ./grid_t12.sh 0.40
```
If the wording changes above stay unapplied, expect X1, X2, X6, X6b and X7, and T4's file half, to fail again: Haiku has
now written its own export files twice.

**Not verified.**
- **The new sub-agent prompt is untested on Haiku.** The scripted sub-agent ignores its system prompt, so the scripted
  grid proves only that nothing else broke.
- **Whether paid Haiku would bind the sub-agent's ref** once it gets one.
- **Whether query_result was offered in the paid sub-agent's later requests.** The paid run saved none of its requests.
  The model-free repro shows it is offered from request 1.

**Wording applied (later, at the coordinator's request; app_t12.py edited in place, no check changed).** Items 4
(X1), 2 (A8) and 8 (W1) of the skill now read:
- "4. Export: always with the skill's own script, never with your own code: `replen_candidates(region)`, then
  `python3 /skills/replen-app/scripts/export.py <the candidates file> outputs`. It writes outputs/cands.csv,
  outputs/cands.xlsx, outputs/cands.docx and outputs/cands.pdf. Open `outputs/cands.csv` with `query_result`
  (keep=true), draw a page with a link to each of the four files and the CSV's rows by reference."
- "2. … call the tool for the next level and draw its rows with `render_ui` in the same turn, even when you also answer
  the user's question."
- "8. … `big_candidates(region)` and draw them by reference with `render_ui` before you call any other tool, then do the
  rest."

Item 7 (T4's file tab) is not changed.

**Scripted proof again [ran]** (`grid_t12.sh`): react, middleware and langgraph pass 57/0 on host and 48/0 on none;
the budget cells pass 2/0.

# v12 probe

**Run.** react, app, host, real Haiku, runner e2e_t12.py, 821adfd8. 54 pass, 3 fail, 0.077 USD.

**Sources.**
- Evidence copy: `/home/user/a2a-scratch/uitest/out/t12-probe/`. Only the last log block is used (L3417 on, start 10:25:55Z).
- X1, X2, X6, X6b, X7 and A3b now pass.

| check | verdict | evidence | action |
|---|---|---|---|
| W2 | **RUNNER** (the skill wording did not require the question tool) | Log: "paused on None". Everything else on that line is right: the bound ref, tables page exact, click 200, 20 rows exact. In m4 Haiku called big_candidates(R07), ask_ui and render_ui (the page bound by reference), then ended with `RUN_FINISHED success`. It made no ask_user call and there was no interrupt. It asked in its reply instead: "Which DC should go first for R07? … Tell me the DC you want to start with". **So the run never paused; the runner did not miss a pause.** The user's words "ask me which DC goes first" are met by a text question, and the skill never said to ask with `ask_user`. The t10 run's m4 did use ask_user, so Haiku varies here. | Wording, in app_t12.py in place. New skill item 9: "When the user asks you to ask them something, ask with `ask_user` (the turn waits for the answer), not in your reply's text." No check changed. |
| W2b | CONSEQUENCE of W2 | The same line on the second harness. | none |
| T4 | **MODEL** (the file half; the sub-agent half is right) | Log: "sub-agent tab sorted ['ST007', 'ST015']; file tab sorted []". **Sub-agent half:** b1 bound the analyst's kept result `a6ccbecbf879bb5dcbc3476a`, table `store_analyst_1_get_store_sales`, no columns (the analyst answered with exactly that path and table). The model-free repro `repro_t4sub12.py` [ran] binds the same ref and table in the same shape. Its sort gives the same ['ST007', 'ST015'], and it passes A3b and both halves of T4. So that half was right. **File half:** b1's calls are load_skill, list_styles_of, ask_ui, big_candidates, region_status, list_stores_of, store_analyst and render_ui, with no shell and no export. Skill item 7: "with a shell the export (4) drawn by reference". | Wording, in app_t12.py in place. Item 7 now reads: "…with a shell, also run step 4's export for R03 with the skill's script and add outputs/cands.csv as a tab by reference." No check changed. |

**HARNESS: none.**

**Scripted proof again [ran]** (`grid_t12.sh`): react, middleware and langgraph pass 57/0 on host and 48/0 on none; the
budget cells pass 2/0.

**Not verified.**
- **Haiku with the two new wordings.** The scripted model ignores the skill text.
- **The sub-agent tab's other parts on the paid run.** The paging pair and the ST000 filter results are not in the
  saved evidence (the runner keeps them in memory). They pass in the model-free repro on the same ref and table.
