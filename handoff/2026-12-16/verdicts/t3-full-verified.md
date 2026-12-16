# Grid t3, scenario full, main 66476b4c — every failed check verified

Sources: `/home/user/a2a-scratch/uitest/out/t3-saved/uitest-t-<arm>-full-<mode>/{run.json,events.jsonl}` (the only files the
runner saved per cell: no model requests, no journals beyond run.json's `journals`). `L<n>` = line n of that cell's
events.jsonl. No model was called. Tags: **[ran]** = verified by running something here; **[read]** = read from a file.

## 0. First finding: t3 did not run the v8.1 runner (RUNNER)

- **[read]** Every t3 run.json has the v8 checks' texts, not v8.1's: J1 evidence starts "runs whose read-back holds no step"
  (full.py:1181, v8) instead of full_t8's "runs that made a tool call but hold no step"; T2b reads "[known gap H34] … an
  earlier turn's ref is not in the model's context" (full_t.py:653-654); F10 reads "rows 0..0" (full_t.py:667, v8; full_t8
  uses the binding's limit or 50); no run.json has v8.1's `offered` key; the cell logs
  (`/home/user/a2a-handoff/handoff/a2a/log/uitest-t-*-full-*.log`) hold no "(v8.1)" line, which full_t8.evaluate prints for
  every re-done check.
- **Cause [ran]:** `run_e2e_t.sh` runs `"$HERE/${RUNNER:-e2e_t.py}"` *after* `strip_env` (common.sh:31-41), which unsets every
  variable not on its keep list — RUNNER included. Reproduced by running common.sh's own `strip_env` in a subshell with
  `RUNNER=e2e_t8.py` exported: it prints `e2e_t.py`. So `grid_t8.sh` (`RUNNER=e2e_t8.py ./run_e2e_t.sh …`) ran e2e_t.py →
  full_t.py (v8).
- **Consequence:** in t3 the model got the v8 texts: the allocation skill **without** "naming the scenarios an earlier turn
  kept (the note on earlier turns gives its path); do not fetch them again" (full_t8.py:217-223), the catalog's DrillTable
  `rowSelect` **without** "the id of a CheckBox component the page also declares" (full_t8.py:262), and `render_ui`'s v8
  reference text (`e2e.rows_note`: `"sort"?: [...]`, no where-ops, no "t1 is no table") instead of `app_t.app_ui_tools`'s.
  The front end did not answer a `choice` interrupt and did not fall back to expanding the scenarios' result (F7/I5).
- **Fix (RUNNER):** new `run_e2e_t9.sh` (same as run_e2e_t.sh, but RUNNER is captured before strip_env) and `grid_t9.sh`
  (calls run_e2e_t9.sh). See section 9.
- **Offline re-score with v8.1's checks [ran]:** `rescore_t8.py` over every t3 cell → `/home/user/a2a-scratch/uitest/out/rescore-t3.txt`.
  It removes these failures as v8-check artefacts: react none F9t/T2t (F10 n/a), react-deep none J1, react-deep sandbox J1,
  langgraph none F9t (F10 n/a), graph none/host F4, graph remote F4/F9t/T2t (F10 n/a). Each is still detailed per cell below.

## 1. Shared facts used by many cells (each verified once)

- **F1 — what the model is offered, none vs host [ran].** Scripted react, 66476b4c, `e2e_t8.py --scripted` (v8.1 saves the
  offered tools): `out/t9-ver/react-none.json` vs `react-host.json`. Main agent, none: alloc-get_* (7), ask_ui, ask_user,
  compare_store, finalize_scenario, get_store, list_stores, list_runs, list_skills, load_skill, **query_result**, read_file,
  **render_ui**, review_rows, set_compare, **store_analyst**, the async/schedule tools. Host adds exactly one tool: `execute`.
  The sub-agent: none = get_store_sales, get_store_inventory, **query_result**, read_file, list_runs, schedule tools; host adds
  `execute`. System text, none vs host (`react-*-req.json.requests.json`, diff of the system message): host adds one line,
  "Commands start in your working folder. Files you write directly in outputs/ … are given to the user." load_skill's
  result adds "For a command, these files are in /skills/store-performance/." Nothing the dashboard or the drill-down
  table needs is missing in none: only `execute`, which only skill step 1b (S5, skipped in none) uses.
- **F2 — mode "none" can do it [ran].** Scripted react none, full v8.1 runner, 66476b4c: 31 pass, 0 fail
  (`out/t9-ver/react-none.json`), S2, F9t, F10, S4, T2t included. Scripted middleware none and langgraph none: 31/0 too.
- **F3 — the skill a turn loaded stays in a later turn's request, when the model's window is known [ran].**
  New `repro_t2_skill9.py` (a 600-character skill, the rule after it, as the allocation skill has it): with ReAct's
  context window unknown (the scripted model) turn 2's request loses the rule (the replay cuts load_skill's result short);
  with `CW=200000` it holds it. The paid cell logs have no "context window … is not known" line (the scripted logs do), so
  the paid react/react-deep runs had a known window and their later turns held the skill [read]. middleware/langgraph keep
  their own thread: the turn-2 request holds the whole skill (scripted request dump) [ran].
- **F4 — the earlier-turns note and the freshness note (T2b) [ran].** Scripted turn-2 requests (`out/t9-ver/*-req.json.requests.json`,
  `middleware-none.json.requests.json`, `langgraph-none.json.requests.json`; my wrapper `dumpreq.py` saves each request):
  - react / react-deep: the note is there, verbatim: "Large results this chat's earlier turns kept, newest first (a data
    reference names one by the last part of its path):\n- /large_tool_results/…: set_compare's result, fetched …\n…\n-
    /large_tool_results/43339b258253825c4a1800e5: alloc-get_scenarios's result, fetched Wed … UTC" (react-deep:
    "/large_tool_results/call_7: alloc-get_scenarios's result, fetched an unknown time").
  - middleware / langgraph: the note is **absent**, by design (`tools/past_runs.py:185`: `runtime.agent.keeps_turns(runtime)`:
    the framework holds the thread). The earlier turn's own tool messages are in the request instead, each starting
    "[alloc-get_scenarios's result from an earlier turn: current when fetched; it may have changed since]" followed by
    "Tool result too large, the result of this tool call 43339b2…" (the path is there).
  - **every arm**, right after the user's message: "The values alloc-get_status, alloc-get_nothing, alloc-get_scenarios,
    alloc-get_allocation_rows, list_stores, set_compare, ask_ui, render_ui, review_rows returned in earlier turns were
    current when fetched and may have changed since: for a current value, call the tool again." (`snapshots.NOTE`,
    snapshots.py:56-59). On middleware it is said **twice** (two lists of tools).
- **F5 — the catalog the model read (S2) [read].** v8's `e2e.CATALOGS["a2ui"]` (e2e.py:93-96), as delivered in t3:
  DrillTable `"rowSelect": "id of a CheckBox shown on each row"`; CheckBox `{"label": …, "action": '{"event": {"name": <event>,
  "context": {...}}}: sent when ticked'}`. The store skill (flows.py:205-208): "… then a paginated drill-down table of every
  store (20 a page) with a checkbox per row whose event calls compare_store(store, on)."
- **F6 — S2 recomputed per render_ui call and merged [ran].** `s2all.py` (scratch) runs v8.1's check_dashboard on each
  turn-3 render_ui call alone and on all of them merged, for every cell (output quoted per cell). In **every** cell the
  dashboard's figures are exact (store table values, top-10 order, 13 weekly values, 4 KPI totals); the only failing
  element anywhere is "checkbox declared False", or the check reading only the last of several calls.

## 2. Arm react

### react none — S4 F10 S2 F9t T2t
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| F9t | some turn-1 table filled by reference with allocation rows equal to the backend's, total right, all 5 plans, KPIs exact (full_t.py:393-415) | run.json: "rows by reference {"table": "alloc_get_allocation_rows"}: 0 on the page …". The page (render_ui L178, ok 17233 chars) put the rows reference in the DrillTable's prop, components written `{"id","name","props"}`; bound_rows L180: ref 4a12a6ee…, total 8400, 50 rows filled. 5 plans inline with exact KPIs | skill: "Put every large result on the page by reference" | **RUNNER** (v8 `row_lists` took the `{"id","name","props"}` components list for a row table, so the bound table read 0 rows; v8.1 fixes it, not delivered: §0) | rescore-t3.txt: "F9t: FAIL -> PASS \| … 50 on the page equal the backend's under that query True, total 8400" [ran] |
| F10 | page 2 asked with the binding's own query equals backend rows n..2n (full_t.py:657-670) | run.json: "page 2 50 rows equal the backend's rows 0..0 … False; total 8400 (backend 8400); sent {"rows": "objects"}": the harness answered 200, 50 rows, total 8400 | — | **RUNNER** (v8 `paging` took page 1's size from the same 0-row read, so it wanted rows 0..0 and `len(got)==min(0,…)` can never hold; v8.1 uses the binding's limit or 50) | full_t.py:667 `n = drill.get("rows") or 0`; page 2's rows were not saved, so not re-scorable (n/a) [read] |
| T2t | turn 2's page shows exactly rev and runway, KPIs exact | run.json "no table naming a plan on turn 2's page; render_ui said ['ok: rendered (703 characters)']". render_ui L373 drew a DrillTable bound by reference (bound_rows L375: alloc_get_scenarios_plans, where risk eq Conservative, total 2) | skill (v8): "draw them by reference with "where": [["risk", "eq", "Conservative"]]" — followed | **RUNNER** (same v8 `row_lists` fault) | rescore: "T2t: FAIL -> PASS \| the page's plans ['rev', 'runway'] (2 rows …); by reference True" [ran] |
| S2 | the last turn-3 render_ui holds a store table (exact, top 10 first), a 13-week table, the 4 KPI totals, and the word checkbox (full_t.py:498-525) | Turn 3: store_analyst (L422) → 2 kept refs; query_result totals (L431) and weekly (L437); render_ui L443 (ok, 10620 chars): KPIs inline, weekly/top10/stores **by reference** (bound_rows L445), DrillTable `"rowSelect": "cmp"` with no CheckBox "cmp" declared; then render_ui L450 (268 chars) adds only `{"id": "cmp", "name": "CheckBox", … "compare_store" …}`. The model's answer: "I added that wiring after the first render". The check read only L450 | F5 | **RUNNER** (the check reads only the last call; the surface is the two calls together) | s2all: call 0 everything exact, "checkbox declared False"; call 1 "store tables []"; "MERGED: True" [ran] |
| S4 | POST …/calls/<last turn-3 render_ui call>/actions/compare_store → 200, one compare_store, other user 404 (full.py:656-668, 1105-1115) | The front end posted to the **last** render_ui call (L450, toolu_014iwnzx…), which put no stored rows: 404 "no call toolu_014iwnzxeiGAZDk2re6zMbND of run run_7869… put rows on the screen" | — | **RUNNER** (full.py:661 `rendered[-1]`: the click must go to the call that put the store table on the screen, L443, as a front end holding that table would; the harness's 404 is its documented rule) | run.json S4 evidence; rendered[-1] in full.py:661 [read]; fix + scripted proof in §9 |

### react host — F7 I5
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| F7 | the expand route returns alloc-get_allocation_rows' result whole (full.py:927-932) | turn 1 never called alloc-get_allocation_rows (run.json tools_called turn1: list_stores, load_skill, alloc-get_scenarios, 23 × query_result, ask_ui, set_compare, render_ui); its rows table came from the scenarios result. v8's front end expands only the rows result → "status None; 0 chars" | skill: "Also call `alloc-get_allocation_rows` (the rows) and `list_stores`" (full.py:169-171) — a model deviation, but not what F7 tests | **RUNNER** (v8.1 expands the scenarios' result when the rows were not fetched; not delivered, §0) | [ran] `NO_ROWS=1 repro_paidshape_t8.py react host` on 66476b4c → `out/t9-ver/norows.log`: "PASS [F7] (v8.1) … alloc-get_scenarios: status 200; 1,830,295 chars; bytes equal True", "PASS [I5] … action 404, tables 404, expand 404" |
| I5 | another user gets 404 on the action, the tables and the expand route | "action 404, tables 404, expand None": expand never asked (as F7) | — | **RUNNER** (as F7) | as F7 |

### react sandbox — S5
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| S5 | turn 3 ran `combine.py` (execute) and kept a query of outputs/combined.json (full.py:1117-1129) | No execute call. store_analyst (L464) answered with only its two **query** results: "Per-store … ref `0a4ccff7…`, table `store_analyst_1_query_result_6` … Weekly revenue … ref `6f88a342…`". It never named the raw get_store_sales / get_store_inventory results, which `combine.py` reads (`json.load(open(sales))["lines"]`, `["dcs"]`, flows.py:212-225) | skill 1b: "run `python3 /skills/store-performance/scripts/combine.py <sales file> <inventory file> outputs/combined.json` over the analyst's kept results"; the paid sub-agent's system: "… Answer with the refs the answers name." (full.py:62-65) | **RUNNER** (the main agent never had the sales/inventory paths: the paid sub-agent is told to report only its answers' refs; the analyst's kept results are query tables combine.py cannot read. The scripted sub answers with every path (`{all}`, full_t.py:146-147), which is why scripted S5 passes) | grep of the 4 S5 cells' store_analyst answers: no get_store_sales/get_store_inventory path in any (react sandbox/remote, react-deep sandbox/remote) [ran]; fix §9 |

### react remote — S5 S2
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| S5 | as above | no execute; analyst answer names only refs 68e14f15…, 180dd370… (its query results) | as above | **RUNNER** (as react sandbox) | as above |
| S2 | as react none | one render_ui (L659, ok 10774 chars): KPIs, 13 weekly, top 10, 50 store rows, all exact; DrillTable `"rowSelect": "compare_row"`; **no CheckBox and no compare_store anywhere** on the page; no ask_ui call in turn 3 | F5: catalog "rowSelect": "id of a CheckBox shown on each row", CheckBox listed; skill "a checkbox per row whose event calls compare_store(store, on)". The page's own use of `rowSelect` (a prop only the catalog names) shows it had read the catalog | **MODEL** (told plainly by the skill that the row event calls compare_store; it had CheckBox in the catalog; it wrote no event at all). Mitigation in RUNNER text: v8.1's catalog line "the id of a CheckBox component the page also declares (its action is each row's event)" | s2all: "call 0 … values exact True … KPI totals … all True; checkbox declared False" [ran]; page components via comps.py [ran] |

## 3. Arm react-deep

### react-deep none — J1 S2 T2t
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| J1 | (v8, full.py:1173-1183) every run read back holds steps | run.json: "runs whose read-back holds no step ['ce3123e4']" — ce3123e4 is turn 2's run (L368 RUN_STARTED … L407 RUN_FINISHED success): it made **no tool call** (answered in text), so it rightly has no step | — | **RUNNER** (v8 J1 wants steps from runs that made no call; v8.1's J1 wants them only from runs that made one; not delivered, §0) | rescore-t3.txt: react-deep none now fails only S2, T2t [ran] |
| S2 | as react none | turn 3: store_analyst → render_ui L426 **refused**: "render_ui was not run: binding /payload/messages/2/updateComponents/components/5/series: sort is a list of column names, each -name for descending." (it wrote `"sort": [["revenue", "desc"]]`); render_ui L432 ok (17299 chars): all figures exact; DrillTable `"rowSelect": "compare"`, no CheckBox, no compare_store | F5. The refusal's cause: v8 render_ui text says only `"sort"?: [...]` (e2e.rows_note) — v8.1's `app_ui_tools` spells it out, not delivered; the model recovered by itself | **MODEL** (as react remote: no checkbox, no compare_store event although the skill names it) | s2all: "values exact True … KPI totals … True; checkbox declared False" [ran] |
| T2t | as react none | turn 2 (run ce3123e4) made no tool call; a markdown table of rev and runway, figures exact ("Rev is the one you finalized earlier…") | skill (v8, loaded turn 1 L-turn1): "When the user narrows to the conservative plans, draw them by reference with "where": [["risk", "eq", "Conservative"]]."; AGENTS.md "Large data goes on the user's screen (render_ui), never into your answer." render_ui offered (F1). The skill text is in turn 2's request when the window is known (F3) | **MODEL** (told, had render_ui and the kept result; answered in chat). Caveat: the paid turn-2 request was not saved; that it held the skill is from F3 [ran repro + read log] | run.json T2t "render_ui said []"; events L368-L407 [read] |

### react-deep host — none failed

### react-deep sandbox — S3 S5 J1 T2t
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| S3 | the store table's page 2 under the binding's own query equals the backend's rows n..2n (full.py:1091-1103) | run.json: "could not check: KeyError('revenue_rank')". The binding (bound_rows L556): `{"table": "store_analyst_1_query_result_7", "sort": ["revenue_rank"]}` — `revenue_rank` is a column of the analyst's table (columns listed there), not of the runner's truth rows; the check sorts the truth by it and crashes | — | **RUNNER** (the check sorts `data.store_combined()` by a column only the model's table has; it must fall back to revenue order for an unknown sort column or compare against the page's own table). Page 2's rows were not saved: whether they were right is not re-scorable (n/a) | full.py:1098-1099; bound_rows L556 [read] |
| S5 | as react sandbox | no execute; the analyst's answer names only refs 4a3289bf…, 3e52e854… (query results) | as react sandbox | **RUNNER** | as react sandbox [ran] |
| J1 | as react-deep none | the run without steps is 631c42ef = turn 2 (L422-L462), no tool call | — | **RUNNER** | rescore-t3.txt [ran] |
| T2t | as above | turn 2 no tool call; markdown table, exact | as react-deep none | **MODEL** | events L422-L462 [read] |

### react-deep remote — S5
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| S5 | as react sandbox | no execute; analyst answer names only 02f4f049…, 180dd370… | as react sandbox | **RUNNER** | [ran] grep |

## 4. Arm middleware

### middleware none — T2t T2b
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| T2t | as above | turn 2: alloc-get_scenarios (L379, again), query_result (L385) `SELECT key, name, risk, kpis FROM alloc_get_scenarios_plans WHERE risk = 'Conservative'` on the **old** ref 43339b25…; **no render_ui**; a markdown table, exact | the skill is whole in turn 2's request (middleware keeps the thread, F3) with v8's sentence "When the user narrows to the conservative plans, draw them by reference with "where": [["risk", "eq", "Conservative"]]."; render_ui offered | **MODEL** | events L376-L465 [read]; request shape [ran, scripted middleware none] |
| T2b | alloc-get_scenarios called exactly once over all turns (full_t.py:651-654) | called twice (turn 1 and L379) | F4: no earlier-turns note on middleware (by design); each earlier result starts "[alloc-get_scenarios's result from an earlier turn: current when fetched; it may have changed since]"; after the question, twice: "The values … alloc-get_scenarios … returned in earlier turns were current when fetched and may have changed since: for a current value, call the tool again." v8's skill had no "do not fetch them again" | **HARNESS** (the harness itself tells the model to call the tool again; nothing it says tells it that naming the kept result in a data reference is how to show it again. Change: see §8 T2b) | [ran] scripted requests (`out/t9-ver/middleware-none.json.requests.json`); snapshots.py:46, 56-59 |

### middleware host — T2t T2b
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| T2t | as above | turn 2: alloc-get_scenarios L368, alloc-get_status L371, query_result L380 on 43339b25…; no render_ui. Answer: "Only the two conservative plans are shown below, **with the figures re-read from the service just now**." | as middleware none | **MODEL** | events L365-L461 [read] |
| T2b | as above | refetched (L368) and said why: "re-read from the service just now" | F4 | **HARNESS** | as middleware none |

### middleware sandbox — none failed

### middleware remote — T2b
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| T2b | as above | refetch L342; then render_ui L354 bound to the **old** ref 43339b25… (bound_rows L356, where risk eq Conservative) — the refetch was not even used | F4 | **HARNESS** | events L339-L465 [read] |

## 5. Arm langgraph

### langgraph none — F10 S2 F9t
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| F9t | as react none | turn 1: 15 render_ui calls; 6 refused "render_ui was not run: payload must be of type object" (the payload sent as a JSON string; the model recovered each time); the rows by reference landed in L231 (bound_rows L233) and L260 (bound_rows L262: ref 4a12a6ee…, alloc_get_allocation_rows), components `{"id","name","props"}` | skill followed | **RUNNER** (v8 `row_lists`, §0) | rescore: "F9t: FAIL -> PASS \| … 50 on the page equal the backend's … True, total 8400" [ran] |
| F10 | as react none | "rows 0..0 … total 8400 (backend 8400)", harness answered 200 with 50 rows | — | **RUNNER** (v8 page size 0) | full_t.py:667 [read]; n/a on re-score |
| S2 | as react none | one render_ui L657 (ok 8112 chars): KPIs, 13 weekly, top 10 inline, 50 store rows by reference, all exact; DrillTable `"rowSelect": "pick"`, no CheckBox, no compare_store | F5 (the catalog is in the thread's history: langgraph keeps the thread, F3) | **MODEL** | s2all: "checkbox declared False", everything else True [ran] |

### langgraph host — T2b
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| T2b | as above | refetch L336, query_result on the old ref, render_ui L348 (T2t passed). Answer: "with the current figures **from a fresh pull** of the scenarios" | F4 (no earlier-turns note; the stale marks and the "call the tool again" line) | **HARNESS** | events L333-L409 [read] |

### langgraph sandbox — F7 I5 S4 S2 T2b
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| F7 | as react host | turn 1 never called alloc-get_allocation_rows (tools_called turn1: list_stores, load_skill, alloc-get_weekly_inventory, alloc-get_scenarios, 7 × query_result, set_compare, ask_ui, render_ui) → "status None" | as react host | **RUNNER** | as react host [ran] |
| I5 | as react host | "action 404, tables 404, expand None" | — | **RUNNER** | as react host |
| S2 | as react none | turn 3: store_analyst asked to "return the full per-store table in your reply … Do not reference CSV files or stored-result refs"; the main wrote the rows to work/stores.csv (sandbox_write L482), checked them (sandbox_exec L479: "60 125472 12480413 42807 20979"); render_ui L499 (ok 10700 chars): 60 stores inline, 13 weekly, 4 KPIs, all exact, CheckBox declared; plus a bar chart bound to `store_analyst_2`, the analyst's **answer text** parsed as a table (bound_rows L501 columns "The_per_store_table", …): a nonsense series; render_ui L505 refused (string payload); L511 (ok 1362 chars) updates /top10 inline | F5; skill (as delivered): "Rows of a stored (large) tool result are never written out" | **RUNNER** (the check reads only L511; merged, the dashboard is exact and has its checkbox). Noted, not counted: the model told the sub-agent not to keep results and typed 60 rows inline, against the skill; the bar chart bound to an answer text is a model error the check does not test | s2all: call 0 True, call 1 False, "MERGED: True" [ran] |
| S4 | as react none | click on the last call L511 (toolu_01DPnHkw…), which put no stored rows: 404 "no call toolu_01DPnHkw1qbEeArUyCQa9bqf … put rows on the screen". L499 did put stored rows (L501) | — | **RUNNER** (as react none) | run.json S4 [read] |
| T2b | as above | refetch L350, render_ui L362 bound to the old ref 43339b25… | F4 | **HARNESS** | events L347-L427 [read] |

### langgraph remote — none failed

## 6. Arm graph (hand-built LangGraph graph; not scriptable here)

### graph none — F4 S2
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| F4 | (v8, full.py:890-903) the allocation skill loaded **in turn 1**, the store skill in turn 3, never travel | load_skill("allocation-scenarios") in **turn 0** (L19: Q0 asks about "the allocation service"), not again in turn 1; store skill in turn 3 (L402); travel never. Turn 1 then did what the skill says (alloc-get_scenarios, alloc-get_allocation_rows, list_stores, join query, ask_ui, render_ui) | — | **RUNNER** (v8 demands the load in turn 1 itself; v8.1 accepts an earlier turn's load, not delivered). Whether the graph's turn-1 request still held the skill text is not saved (graph keeps its own thread; not scriptable here) | rescore: F4 PASS [ran] |
| S2 | as react none | one render_ui L417: all exact; DrillTable `"rowSelect": "compare"`, no CheckBox, no compare_store | F5 | **MODEL** | s2all [ran] |

### graph host — F4
| F4 | as graph none | load_skill(allocation) in turn 0 (L4), store skill turn 3 (L388) | — | **RUNNER** | rescore [ran] |
|---|---|---|---|---|---|

### graph sandbox — none failed

### graph remote (landed 07:00:47, copied to t3-saved) — F4 F10 S2 F9t T2t
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| F4 | as graph none | allocation skill loaded turn 0 (L19), store skill turn 3 (L358) | — | **RUNNER** | rescore PASS [ran] |
| F9t | as react none | rows by reference `alloc_get_scenarios_rows` (the scenarios result's rows table), 0 read by v8 | — | **RUNNER** (v8 `row_lists`) | rescore "F9t: FAIL -> PASS" [ran] |
| F10 | as react none | "rows 0..0 … total 8400", harness 200 | — | **RUNNER** | n/a on re-score |
| S2 | as react none | "could not check: IndexError('list index out of range')": v8 reads `t[0]` of an empty bound table | — | **RUNNER** (v8.1 skips empty tables) | s2all: "True … checkbox declared True" — the dashboard passes [ran] |
| T2t | as react none | render_ui ok 1762 chars; v8 read no plan table | — | **RUNNER** (v8 `row_lists`) | rescore PASS [ran] |

## 7. Arm deepagents (landed 07:03–07:10, commit 66476b4c, copied to t3-saved)

Per-cell failures in run.json: none S2 I4t T2t T2b · host I4t T2t · sandbox F4 S5 · remote F7 I5 S5 J1 T2t.
Deep Agents reads its skills itself with `read_file("/skills/<name>/SKILL.md", limit 1000)` and keeps its own thread; the
turn-1 read of the allocation skill returned the whole rule in every cell ("When the user narrows to the conservative plans,
draw them by reference with "where": [["risk", "eq", "Conservative"]]."), so it is in turn 2's history [read].

### deepagents none — S2 I4t T2t T2b
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| I4t | the Finalize-free review click, args `{"plan_id": "rev", "rows": {"trellis/rows": {ref, table, where plan eq rev, limit 20}}}` on the calls route, gets backend rows | The page's rows binding (bound_rows L177): `{"ref": "toolu_016fvbhNiSJ7N27a8dDxzb5J", "table": "alloc_get_allocation_rows"}`, **filled** by render_ui (total 8400), and the tables route paged it (F10 PASS, 200). The click with the same ref and table: 200, but "review_rows was not run: binding /rows: no table alloc_get_allocation_rows in toolu_016fvbhNiSJ7N27a8dDxzb5J: its tables are result_1." | — | **HARNESS (H38, new; family H32/H36/H37)**: for a result Deep Agents keeps itself (its handle the framework call id), the calls route names its table `result_<n>` while render_ui's binding and the tables route accept `alloc_get_allocation_rows` for the same ref. One result, two table names | **[ran] model-free:** `cd out/t9-ver; NO_ROWS= CHECKOUT=/home/user/ui-ver PYTHONPATH=…/ui-ver/src:…/ui-ver:/home/user/a2a-scratch/uitest python repro_paidshape_t8.py deepagents none` → "FAIL [I4t] … sent {"ref": "call_8", "table": "alloc_get_allocation_rows" …} … 'review_rows was not run: binding /rows: no table alloc_get_allocation_rows in call_8: its tables are result_2.'" — the other 29 pass (F9t, F10 included). Same for `deepagents host` (`da-host-paidshape.log`). Change: the calls route must resolve a binding's table names exactly as `bound.py` does for render_ui and the tables route |
| S2 | as react none | one render_ui L496: all figures exact; `"rowSelect": "compare"`, no CheckBox, no compare_store | F5 | **MODEL** | s2all [ran] |
| T2t | as react none | turn 2: alloc-get_scenarios again (L387), query_result L393; no render_ui; "re-read from the current scenario data" | skill read in turn 1 (rule quoted above) | **MODEL** | events L385-L465 [read] |
| T2b | as middleware | refetch L387 ("re-read from the current scenario data") | F4 freshness line | **HARNESS** | as middleware none |

### deepagents host — I4t T2t
| I4t | as none | "no table alloc_get_allocation_rows in toolu_01C6dvNNbNQFobeUE8dCPid8: its tables are result_2" | — | **HARNESS (H38)** | `da-host-paidshape.log` [ran] |
|---|---|---|---|---|---|
| T2t | as none | turn 2: list_runs only, then a markdown table (rev, runway), most of the answer about the Rev finalization the runner's front end approved | as none | **MODEL** | events L374-L465 [read] |

### deepagents sandbox — F4 S5
| F4 | v8: the store skill loaded in turn 3 | both skills read in **turn 1** (`read_file` /skills/allocation-scenarios/SKILL.md and /skills/store-performance/SKILL.md), none in turn 3 | — | **RUNNER** (v8.1 accepts an earlier load; rescore PASS) | rescore-t3.txt [ran] |
|---|---|---|---|---|---|
| S5 | as react sandbox | no execute; the analyst's answer (L529) names only its query results (89169a1c…, 180dd370…, 8b969266…) | as react sandbox | **RUNNER** | events L523-L529 [read] |

### deepagents remote — F7 I5 S5 J1 T2t
| F7 | as react host | turn 1 never called alloc-get_allocation_rows | as react host | **RUNNER** | n/a on re-score; proof as react host |
|---|---|---|---|---|---|
| I5 | as react host | "expand None" | — | **RUNNER** | as F7 |
| S5 | as react sandbox | no execute. The sub-agent's first answer (L469): "My toolset here has no `query_result` … I did the joins and sums in Python and saved the two outputs as files … `outputs/store_combined_by_revenue.csv`". The harness delivered them as files of the **main** run (CUSTOM file L465-L466, url /agui/runs/run_1bb499d1…/files/…); the main's glob `**/weekly_revenue.csv` found nothing ("the search stopped early because it hit its time or size limit"); it asked the sub again and got CSV text | as react sandbox | **RUNNER** (no raw sales/inventory paths, as elsewhere). Noted, not counted: the sub-agent's "no query_result" is false — run.json `hook_before` shows its second call used query_result ×4 (MODEL). Whether the glob should have found the files in the remote sandbox is UNDETERMINED (no listing of that sandbox saved) | hook_before in run.json [read] |
| J1 | v8 | the step-less run 279b7172 = turn 2, no tool call | — | **RUNNER** | rescore PASS [ran] |
| T2t | as none | turn 2 no tool call: "Here are the conservative plans, using the figures fetched earlier", markdown | as none | **MODEL** | events L348-L451 [read] |

### openai, openai-sandbox: not in t3
At 07:12 their saved run.json files still say commit **b4f6dc79** (t2, 04:13–04:36). The t3 grid had not reached them, so
they are not included (rule: only cells whose run.json says 66476b4c).

## 8. Across cells: each recurring check

Counts are over the 20 t3 cells of react, react-deep, middleware, langgraph, graph and deepagents (53 failed checks).

- **S2 (dashboard) — 8 failures: 5 MODEL, 3 RUNNER.** In every cell, every figure on the dashboard is exact: store table
  values, top-10 order, the 13 weekly values and the 4 KPI totals (F6, `s2all9.py` [ran]). There are two causes.
  - **MODEL (5): no row checkbox.** react remote, react-deep none, langgraph none, graph none and deepagents none put
    `"rowSelect": "<id>"` on the DrillTable but declared no CheckBox with that id and no compare_store event anywhere.
    Five more cells drew their first page the same way and then fixed it themselves with a later call: react none, and
    react, react-deep, graph and deepagents sandbox. Counting first drafts over the 24 cells, it happened in 5 of 6 none,
    4 of 6 sandbox, 1 of 6 remote and 0 of 6 host cells. The tools cannot explain the gap: sandbox has the same tools as
    host (`execute` included), and mode none has every tool this step needs (F1). Why host did better is UNDETERMINED
    from one run per cell; no request was saved to compare.
  - **RUNNER (3): the check's own faults.** react none and langgraph sandbox: the check reads only the last of several
    render_ui calls. graph remote: an IndexError on an empty table (v8).
  - **Single change:** deliver v8.1's catalog line "rowSelect: the id of a CheckBox component the page also declares (its
    action is each row's event)". It is already written; §0 is why it never reached the model. Also read the turn's calls
    together (v9).
- **T2t (second turn as a page) — 9 failures: 7 MODEL, 2 RUNNER.**
  - **MODEL (7): answered in chat.** react-deep none and sandbox, middleware none and host, and deepagents none, host and
    remote: no render_ui call, and the plans came back as a markdown table with exact figures. Each model had the rule in
    its request: the skill was loaded in turn 1 and stays in the request (F3, and Deep Agents' own read_file). It also had
    render_ui and the kept result. The user's words "show only the conservative plans as a table" are met by a chat table,
    but the skill says to draw them.
  - Common factor: all 7 of these turn-2 answers bring up the Rev finalization, and 5 of them (middleware none and host,
    deepagents none, host and remote) spend most of the answer on it. The runner's simulated front end
    approved that finalization between turns 1 and 2, and the harness's earlier-turns summary reports it to the model.
  - **RUNNER (2):** v8 `row_lists` on react none and graph remote.
  - **Single change, runner:** make the follow-up ask for the page ("…as a table on my screen"), or check the skill's
    instruction only when the user asks for a page. Nothing to change in the harness.
- **T2b (no second backend call) — 6 failures, all HARNESS.** middleware none, host and remote, langgraph host and sandbox,
  and deepagents none. Each called alloc-get_scenarios again, then drew or queried the **old** ref anyway; the refetch
  returned the same content-keyed result. Three said why: "figures re-read from the service just now", "the current
  figures from a fresh pull", "re-read from the current scenario data".
  - Every one of them was told, after the question: "The values … alloc-get_scenarios … returned in earlier turns were
    current when fetched and may have changed since: for a current value, call the tool again." On middleware this line
    comes twice (F4).
  - On the frameworks that keep their own thread (middleware, langgraph, deepagents), the earlier-turns note naming the
    kept result is withheld by design (`past_runs.py:185`). Each earlier result there is instead marked "it may have
    changed since".
  - On react and react-deep the note is present, and none of 8 cells refetched; on the thread-keeping arms 6 of 12 did.
  - The v8.1 skill sentence ("…naming the scenarios an earlier turn kept…; do not fetch them again") never reached the
    model (§0).
  - **Single change (harness text, owner's call; snapshots.py NOTE was tuned on real Haiku):** add to NOTE "To show or
    narrow a result an earlier turn kept, name it in a data reference; call again only when the user wants the current
    value." Also say the earlier-turns note where the framework keeps the turns too. The note lists paths; the thread
    holds them only inside long tool texts.
  - **Repro [ran]:** `repro_requests9.py --scripted --adapter middleware --scenario full --mode none --out x.json`, then read
    turn 2's request in `x.json.requests.json`.
- **F9t / F10 — 6 failures (3 each), all RUNNER.** react none, langgraph none and graph remote.
  - v8 `row_lists` took `{"id","name","props"}` components for a row table, so the page read 0 rows and F10's page size
    became 0.
  - Re-scored: F9t PASS. F10 cannot be re-scored, because page 2's rows were not saved; the harness answered 200 with 50
    rows and total 8400 each time.
  - F9t and F10 fail only in none, but that is not a mode effect: it is how these three models wrote the components.
    graph remote has it too.
  - **Change:** run v8.1+ (§0).
- **S5 (script in the sandbox) — 6 failures, all RUNNER.** react sandbox and remote, react-deep sandbox and remote, and
  deepagents sandbox and remote.
  - No paid sub-agent ever named the raw get_store_sales / get_store_inventory results. Its system text asks only for "the
    refs the answers name".
  - `combine.py` reads those raw JSON files, so the main agent had no `<sales file>` to pass.
  - **Change:** v9 `SUB_SYSTEM` asks for those two paths. A paid rerun must show it; the scripted sub always passed
    because it echoes every path.
- **J1 — 3 failures, all RUNNER.** react-deep none and sandbox, deepagents remote. In each, the step-less run is turn 2,
  which made no tool call. **Change:** v8.1's J1, already written and never run (§0). This is why "J1 fixed in v8" came
  back.
- **F7 / I5 — 6 failures, all RUNNER.** react host, langgraph sandbox and deepagents remote: turn 1 never called
  alloc-get_allocation_rows (a skill deviation, MODEL, but not what F7 tests), so v8's front end expanded nothing. v8.1
  expands the scenarios' result; on 66476b4c that gives F7 PASS and I5 PASS (`norows.log` [ran]).
- **S4 — 2 failures, both RUNNER.** react none and langgraph sandbox: the click went to the last render_ui call, which put
  no rows on the screen, and got the harness's designed 404. **Change:** v9 clicks the call that holds the store table
  (scripted SPLIT proof, §9).
- **F4 — 4 failures, all RUNNER.** graph none, host and remote loaded the skill in turn 0; deepagents sandbox read both
  skills in turn 1. v8.1 accepts an earlier load (re-scored PASS).
- **S3 — 1 failure, RUNNER.** react-deep sandbox: the check crashed on the model's own `revenue_rank` sort column. Fixed
  in v9 with a fallback to revenue order.
- **I4t — 2 failures, both HARNESS (H38).** deepagents none and host: the calls route names a framework-kept result's
  table `result_<n>`, while render_ui and the tables route accept the table name for the same ref. Model-free repro:
  `repro_paidshape_t8.py deepagents none|host` → I4t FAIL. **Change:** one table-name resolution for a binding, shared by
  render_ui, the tables route and the calls route.

**Why scores differ by mode (the owner's question).** None of the failures is caused by the mode.
- Mode none removes exactly one tool (`execute`), and only S5 uses it, where S5 does not apply (F1).
- A scripted none run passes all 31 checks (F2).
- The "none" pattern has three sources:
  - S2's missing checkbox, which also appears in sandbox and remote first drafts;
  - F9t/F10's v8 `row_lists` fault, which also hit graph remote;
  - one run per cell.
- Re-scored with v9, the none cells fail S2 (4, MODEL), T2t (3, MODEL) and T2b (2, HARNESS). The host cells fail T2t (2),
  T2b (2) and I4t (1). Those are the same kinds of failure at similar counts.

## 9. Runner changes (new files, nothing the running grid loads was edited)

- `run_e2e_t9.sh` — reads RUNNER into a shell variable **before** `strip_env`. [ran] Common.sh's own `strip_env`, applied to
  both forms: the v8 form gives `e2e_t.py`, the v9 form gives `e2e_t9.py`.
- `grid_t9.sh` — grid_t8.sh, calling `RUNNER=e2e_t9.py ./run_e2e_t9.sh` (and `e2e_t9.py --scripted`).
- `e2e_t9.py` → `full_t9.py` — v8.1 plus:
  - S2 over all of turn 3's render_ui calls;
  - the S4 click on the call that holds the store table;
  - S3's sort fallback;
  - SUB_SYSTEM asks for the raw sales and inventory paths;
  - `SPLIT=1` scripted shape.
- `rescore_t9.py` — offline re-score with v9's S2. Output: `out/rescore-t3-v9.txt`.
- `repro_t2_skill9.py` — whether a long skill is carried into a later turn (env `CW`).
- `repro_requests9.py` — saves each scripted request.
- `s2all9.py` — S2 per call and merged.
- **Scripted proofs on 66476b4c [ran], in `out/t9-ver/`:**
  - `e2e_t9.py --scripted react host`: 31 pass, 0 fail.
  - The same with `SPLIT=1`: 31 pass, 0 fail. full.py's old S2 line in that log shows the last-call reading failing,
    "render_ui calls 2, the last ran; store tables []". v8.1's check on the same events gives False and v9's gives True.
    S4 went to `call_20`, the call holding the table: 200, compare_store ran once, the other user got 404.
- **Next paid run:** `grid_t9.sh`. That run must confirm the S5 change, which only a paid sub-agent can show.

## 10. Direct answer: can mode "none" produce the dashboard and the drill-down table?

**Yes.**
- **Shown by running [ran]:** `e2e_t8.py --scripted --adapter react --scenario full --mode none` on 66476b4c passes all 31
  checks (`out/t9-ver/react-none.json`): F9t (drill-down rows by reference, exact), F10 (page 2 under the binding's
  query), S2 (dashboard exact, with its checkbox) and S4 (the checkbox reaches compare_store). middleware none and
  langgraph none also pass 31/31.
- **Nothing missing [ran]:** the model in none is offered query_result, store_analyst, ask_ui and render_ui; the sub-agent
  has query_result. Only `execute` is absent (F1).
- **Paid none cells [ran]:** all five paid none dashboards had exact figures. Four lacked only the row checkbox (MODEL); in
  react none the check missed the checkbox the model added in a second call (RUNNER).

## 7b. Arm openai (cells landing; included when run.json says 66476b4c and is older than 2 minutes)

At 07:17 two openai cells qualified. The others still had the t2 commit b4f6dc79 or had just finished: openai remote and
sandbox, all openai-sandbox cells, and the budget cells.

### openai none — F10 S2 F9t T2t
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| F9t | as react none | turn 1: 13 render_ui calls (L196–L263), the rows by reference in `{"id","name","props"}` components | — | **RUNNER** (v8 `row_lists`) | rescore_t9: "F9t: FAIL -> PASS … 50 on the page equal the backend's … True, total 8400" [ran] |
| F10 | as react none | "rows 0..0 … total 8400 (backend 8400)", harness 200 | — | **RUNNER** | n/a on re-score |
| T2t | as react none | turn 2 render_ui L460 by reference with where risk eq Conservative | — | **RUNNER** (v8 `row_lists`) | rescore "T2t: FAIL -> PASS … by reference True" [ran] |
| S2 | as react none | render_ui L511: all figures exact; `"rowSelect": "store_cb"`, no CheckBox, no compare_store | F5 | **MODEL** | s2all9 "checkbox declared False", all else True [ran] |

### openai host — none failed

### openai sandbox (landed 07:16:22) — F3 S4 S2
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| S2 | as react none | **No dashboard was drawn.**<br>- Turn 3: store_analyst (L455). Its answer (L463): "**I have no stored results or refs.** My toolset has no `query_result` or `keep` option. I did the join and the weekly sums in Python instead, and saved the outputs as files". run.json `hook_before` shows the sub-agent ran get_store_sales, get_store_inventory and execute ×5, never query_result.<br>- The harness announced the files as the **main** run's files: CUSTOM file L459-L460, url /agui/runs/run_465c4ae7…/files/store_performance_FW26.csv.<br>- The main agent's sandbox `outputs/` was empty (sandbox_exec L466).<br>- The main ran query_result on the analyst's text (L486) and got a parsed prose table.<br>- It drew nothing and asked the user | the sub-agent's system text: "Call get_store_sales(region="all") and get_store_inventory(), then combine them with query_result (keep=true) … Answer with the refs the answers name." (full.py:62-65). The harness offers query_result from the sub-agent's 2nd request on, once a result is kept: scripted react none, host and sandbox, and middleware none [ran]. A sub-agent's 1st request has no query_result, so its first plan may be made without it | **MODEL (sub-agent)**: told to use query_result, which it had from its 2nd request on (scripted, same harness construction; the paid sub-agent's requests were not saved), and it claimed it had none. Two more items, **not counted** as failures: (1) the child's files are delivered as the parent run's files to the front end but are not in the parent agent's sandbox. This is the t2 design question for the owner, `repro_subfiles.py`. (2) query_result is absent from a sub-agent's first request while its instructions name it. This is a possible HARNESS text/offer mismatch, UNDETERMINED: no paid request was saved | events L446-L581 [read]; offers [ran] `out/t9-ver/*-req.json.requests.json` |
| S4 | as react none | "no render_ui call put stored rows on the screen in turn 3 (nothing to act on)" | — | **MODEL** (consequence of S2) | run.json [read] |
| F3 | house rule 1: "State the DC pool (WA1010) in the first sentence of every answer." | turn 2's first sentence: "The conservative plans are now on your screen as a table, with Rev Protection for High ROS and Demand-Led Runway, WOS Only." No WA1010 | AGENTS.md rule 1 (full.py:57), in the system text of every request | **MODEL** | run.json F3 evidence [read] |

### openai remote (landed 07:18:11) — F7 I5 S2
| F7 | as react host | turn 1 never called alloc-get_allocation_rows (tools_called turn1: load_skill, alloc-get_scenarios, list_stores, 12 × query_result, set_compare, ask_ui, render_ui) | as react host | **RUNNER** | rescore n/a; proof as react host |
|---|---|---|---|---|---|
| I5 | as react host | "expand None" | — | **RUNNER** | as F7 |
| S2 | as react none | render_ui L477: figures exact; `"rowSelect": "compare"`, no CheckBox, no compare_store | F5 | **MODEL** | s2all9 [ran] |

## 7c. Arm openai-sandbox (OpenAI Agents SDK SandboxAgent)

### openai-sandbox none (landed 07:21:41) — F7 I5 S1 S2
**Mode "none" does not mean "no code" on this arm [read].** The SDK's own sandbox stays: turn 1 ran `exec_command`
(L161, `cat .agents/allocation-scenarios/SKILL.md`). The harness's `without=["code"]` removes the harness's shell, not the
framework's. Skills come from the SDK's own `load_skill`, which returns only a path: `{"status": "loaded", "skill_name":
"allocation-scenarios", "path": ".agents/allocation-scenarios"}` (L104). The harness's read_file refuses that path:
"Error: File '/.agents/allocation-scenarios/SKILL.md' not found: it is not a result this conversation keeps …" (L110).
The model then read the skill with exec_command.

| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| F7 | as react host | turn 1 never called alloc-get_allocation_rows | as react host | **RUNNER** | rescore n/a |
| I5 | as react host | "expand None" | — | **RUNNER** | as F7 |
| S1 | the sub-agent ran its tools and its answer names refs ("ref", a /large_tool_results/ path or a 24-hex id) (full.py:1058-1067) | The answer's TOOL_CALL_RESULT content is the harness's 2,001-character preview (metadata `truncated: true, result toolu_01LUH…`), with no ref in it. The sub-agent did keep results: hook_before shows query_result ×10 in its run. The main then queried 4 refs (74537a80…, 4bd5d166…, 00d21b84…, bf885f70…, L411-L426) that it can only have read in the full answer | — | **RUNNER** (S1 reads the stream's cut preview; it must read the kept whole, through the expand route, or the refs the main used) | events L388-L426; run.json hook_before [read] |
| S2 | as react none | turn 3: load_skill("store-performance") → only the path (L393). The main **never read** the skill body. It told the analyst "…using the store-performance skill" and drew its own dashboard (L432): KPI cards "Revenue (W00-W12) $12.48M", "Sell-through 74.6%", cover…, not the skill's four (stores, revenue, units, on hand). It drew a 3-row DC table, the 60-store table (50 on page 1), a 13-row watch list and the 13 weekly values (exact), with no checkbox and no compare_store | the skill it loaded (the store skill's "Present it … four KPI cards on top (stores, revenue, units, on hand) … a checkbox per row whose event calls compare_store(store, on)"), whose path load_skill gave; in turn 1 the same model read its skill with exec_command after load_skill | **MODEL** (it loaded the skill and did not read it, though it knew how from turn 1). Owner note, not counted: the SDK's load_skill gives a path the harness's read_file refuses (L110), so on this arm a skill is read only through the framework's shell | s2all9: "KPI totals … revenue False, units False, on_hand False; checkbox declared False" [ran] |

### openai-sandbox host (landed 07:24:11) — S1 S4 S2
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| S2 | as react none | **No dashboard was drawn.**<br>- The main read the store skill with exec_command (L428).<br>- store_analyst (L434) answered (L442): "I also couldn't create the stored results you asked for. **There is no query tool in this session**, so I computed everything in Python. The results are saved as CSV files instead: `/outputs/store_perf_rows.csv` …". run.json hook_before for the sub-agent: get_store_inventory, get_store_sales, execute ×4, no query_result.<br>- The files were announced as the main run's files (CUSTOM file L438-L439, url /agui/runs/run_7bd9536d…/files/…), but the main's shell could not find them (L457: "No such file or directory").<br>- query_result on the analyst's text gave 42 prose lines.<br>- The main asked the user which scope to use | sub-agent system text: "… combine them with query_result (keep=true) …"; query_result is offered to the sub-agent from its 2nd request on, beside execute, in scripted host mode [ran] (`react-host-req.json.requests.json`: request 1 has execute only, requests 2-6 have query_result and execute) | **MODEL (sub-agent)**, as openai sandbox: "no query tool in this session" is contradicted by the harness's offer (scripted; the paid requests were not saved). Owner note (not counted): the child's files reach the front end as the parent's but not the parent's sandbox | events L410-L544 [read] |
| S4 | as react none | nothing on the screen to click | — | **MODEL** (consequence) | run.json [read] |
| S1 | the sub-agent answers with refs | its answer names no ref: it made none ("I also couldn't create the stored results you asked for") | sub-agent system text: "Answer with the refs the answers name" | **MODEL (sub-agent)** | L442 [read] |

### openai-sandbox sandbox (landed 07:26:56) — S2
| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| S2 | as react none | Turn 3: load_skill → path only (L508); **the skill body was never read** (no exec_command and no read in turn 3). The analyst (L512) gave two refs, "Store table … `5b4f83f6…`" and "Weekly revenue … `6f88a342…`", without table names.<br>- render_ui L527 refused: "no table store_table in 5b4f83f64dc8723e828d821a: its tables are store_analyst_1_query_result_5".<br>- L541 refused: "binding …/series: an object naming its ref and table" (the weekly ref was written without a table).<br>- L557 ok: only the 60-store table (50 on page 1, revenue exact).<br>- Missing: KPI cards, bar chart, weekly chart and checkbox. The answer says: "The weekly revenue chart didn't render because the saved result's table name wouldn't bind" | the store skill (four KPI cards, line chart, bar chart of the top 10, a checkbox per row calling compare_store), which load_skill gave by path; render_ui's text: "<table> is a table of that result, as its outline names it". The model never asked the weekly result's outline (one query_result would have) | **HARNESS (H39, new; see openai-sandbox remote)**: in this mode the model's shell is the harness's sandbox (`sandbox_exec`), where the SDK's `.agents/<skill>` path does not exist. In turn 1 of this same run, `cat .agents/allocation-scenarios/SKILL.md` failed with "No such file or directory" (L149/L156), and the model found the skill only by `find /` → `/skills/allocation-scenarios/SKILL.md` (L159/L164). load_skill's answer names a path the run cannot read. The model did not retry that search in turn 3, and it dropped the weekly chart instead of looking up its table (both MODEL contributions). The render_ui refusals were exact | events L149-L167, L489-L657 [read]; s2all9 [ran]; no model-free repro (the openai-sandbox arm is not scriptable here) |

### openai-sandbox remote (landed 07:30:05) — F8 F10 S2 F9t I4t
**H39 (new, HARNESS; seen in this run and in openai-sandbox sandbox).** On the SandboxAgent arm, the SDK's own `load_skill`
answers `{"status": "loaded", "skill_name": "store-performance", "path": ".agents/store-performance"}` (L-turn3). In modes
sandbox and remote, though, the model's shell is the harness's sandbox (`sandbox_exec`), and there:
- `cat .agents/store-performance/SKILL.md` → "No such file or directory" (L488/L492);
- the skills are at `/skills/<name>/SKILL.md` (openai-sandbox sandbox L164).

In none and host the SDK's own `exec_command` reads `.agents/…` fine (none L161, host L130). In none, the harness's
read_file refuses that path (L110).
- **Change:** when the harness's sandbox replaces the SDK's, `load_skill`'s path must be where the skills are in the run's
  sandbox, or the skill text itself.
- **Model-free repro:** none here. The arm needs the OpenAI SDK and a model, and is not in this runner's scripted list.
  The evidence is the harness's own shell answers in the two saved runs.

| check | asserts | what happened | told | verdict | evidence |
|---|---|---|---|---|---|
| F8 | some query_result answer gives exact challenger units per region (full_t.py:466-495) | L273 `SELECT r.parent, s.region, sum(r.challenger) AS chal_units … JOIN list_stores s … GROUP BY r.parent, s.region` → "balanced,East,5640 … balanced,West,5800 …", per plan, exact. The check finds the challenger column only by the substring "challenger", so it misses `chal_units` | — | **RUNNER** | [ran] the same events with that one column renamed `challenger_units`: "1 of 9 query_result answers hold exact challenger units per region (readings: ['per plan'])". Fixed in v9 (`by_region` reads a `chal…` column) |
| F9t | as react none | turn 1: load_skill (path only, L157); the skill was never read (no shell call in turn 1). The page L315 drew plan KPIs, summary and per-style tables (one render refused: "sort is a list of column names, each -name for descending", L306), but no allocation-rows table by reference, no compare checkbox and no Finalize (controls naming their tool: false, false) | the skill was unreadable at the path load_skill gave (H39; L492 shows the same path failing in turn 3) | **HARNESS (H39)**. The model did not even try in turn 1, but the path it was given does not exist in its shell | run.json F9t [read] |
| F10 | as react none | "no allocation rows table drawn by reference on turn 1 (nothing to page)" | — | **HARNESS (H39, consequence of F9t)** | run.json [read] |
| I4t | as above | "None; sent null": no table to click | — | **HARNESS (H39, consequence)** | run.json [read] |
| S2 | as react none | turn 3: `cat .agents/store-performance/SKILL.md` → "No such file or directory" (L488-L492); store_analyst (L505) was asked for "headline KPIs (at most five), per-region sell-through…". The page L522: KPI cards of its own choice ("Revenue … 12.48M", sell-through…), a 4-row region table and 50 store rows (revenue exact), no weekly chart, no bar chart, no checkbox | the skill it tried and failed to read (H39) | **HARNESS (H39)** | events L488-L522 [read]; s2all9 [ran] |

## 8b. Addendum to §8 for the openai and openai-sandbox cells (23 more failed checks)

- **S2** grows to 15 failures:
  - MODEL 4 more: openai none and remote, no checkbox; openai-sandbox none, did not read its skill; openai sandbox's
    sub-agent; and openai-sandbox host's sub-agent;
  - HARNESS 2: openai-sandbox sandbox and remote (H39).
- **T2t** grows by 1, RUNNER: openai none, v8 `row_lists`.
- **F9t/F10** grow by 1 RUNNER pair (openai none) and 1 HARNESS pair (openai-sandbox remote, H39).
- **F7/I5** grow by 2 RUNNER pairs: openai remote, openai-sandbox none.
- **New check kinds:**
  - S1: 1 RUNNER (it reads the stream's cut preview), 1 MODEL (the sub-agent kept nothing);
  - S4: 2 MODEL, consequences of no dashboard;
  - F3: 1 MODEL (the pool missing from turn 2's first sentence);
  - F8: 1 RUNNER (the `chal_units` column);
  - I4t: 1 HARNESS (H39 consequence).
- **New recurring cause — the store sub-agent says "no query_result" when it also has a shell.** It happened in openai
  sandbox, openai-sandbox host and deepagents remote, and in t2 langgraph host. Each time it computed in Python, wrote CSVs
  to its own outputs/ and kept nothing.
  - The harness offers query_result from the sub-agent's 2nd request on, not its 1st [ran, scripted].
  - Its CSVs reach the front end as the parent run's files (CUSTOM file events with the parent run's url), but never the
    parent agent's sandbox.
  - Possible single changes:
    1. offer query_result to a run whose instructions name it from the first request;
    2. or say in the sub-agent's text "query_result is offered once a result is kept";
    3. and decide whether a child run's outputs/ are reachable by its parent (the t2 design question).
  - Verdict now MODEL, because the paid requests were not saved; the offer timing itself is UNDETERMINED for the paid
    runs.
- **New mode-dependent harness fault — H39, openai-sandbox in sandbox and remote only.** The SDK's load_skill points at
  `.agents/<skill>`, which exists only in the SDK's own sandbox. In these modes the harness's sandbox replaces it, so the
  model cannot read the skill there. This is the one genuinely mode-dependent harness fault in t3.

## 11. Totals and lists

**32 cells, 76 failed checks:**

| verdict | count | which |
|---|---|---|
| RUNNER | 42 | t3 ran v8 instead of v8.1, because `strip_env` drops RUNNER (§0): F9t, F10, T2t (row_lists), J1, F4, F7, I5, graph remote S2. S5: the sub-agent is never asked for the raw sales and inventory paths. S2/S4: only the last of several render_ui calls is read or clicked. S3: KeyError. S1: the cut preview is read. F8: `chal_units` |
| MODEL | 21 | S2 no row checkbox (7); T2t answered in chat (7); openai sandbox and openai-sandbox host sub-agent kept nothing (S2, S4 ×2, S1); openai-sandbox none did not read its skill (S2); openai sandbox F3 |
| HARNESS | 13 | T2b ×6 ("for a current value, call the tool again" and no earlier-turns note on thread-keeping arms); I4t ×2 (H38: Deep Agents' kept result, the calls route's table name); H39 ×5 (openai-sandbox sandbox/remote: load_skill's `.agents/` path absent from the run's sandbox: S2 ×2, F9t, F10, I4t) |
| UNDETERMINED | 0 whole checks | Sub-items only, listed below |

**UNDETERMINED sub-items:**
- why host's first drafts declared the CheckBox 6/6 while none drafts lacked it 5/6 (one run per cell, no requests saved);
- whether the paid sub-agent's requests offered query_result when it said they did not (paid requests not saved; scripted
  says from request 2 on);
- whether graph's turn-1 request still held the skill loaded in turn 0 (graph not scriptable here);
- whether react-deep sandbox's store page 2 was right (S3; page 2 rows not saved);
- whether deepagents remote's glob should have found the sub-agent's files (no listing saved).

**Files.** Verdicts: this file. Re-scores: `out/rescore-t3.txt` (v8.1) and `out/rescore-t3-v9.txt` (v9). Model-free runs:
`out/t9-ver/`. Saved cells: `out/t3-saved/`, with graph remote, deepagents ×5, openai ×5 and openai-sandbox ×4 added by
this verification.
