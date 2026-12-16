# Grid t9b, scenario full, main 821adfd8: every failed check verified

**Sources.** The saved copy only: `/home/user/a2a-scratch/uitest/out/t9b-saved/uitest-t-<arm>-full-<mode>/{run.json,events.jsonl,<cell>.log}`
and `grid-t9-full.log`. In each log only the last run block was read (runner e2e_t9.py, started 08:25Z to 09:37Z).
Every run.json says commit 821adfd8. `L<n>` means line n of that cell's events.jsonl.

**Rules kept.** No model was called. No key file was read. No file a grid loads was edited.

**Model-free runs.** These ran in my own worktree `/home/user/ui-t9v` (detached 821adfd8), with
`/home/user/agent-harness/.venv/bin/python` and `PYTHONPATH=src:.`. Outputs are in `/home/user/a2a-scratch/uitest/out/t9b-ver/`.

**The grid as run.** 40 cells. 24 of them have at least one failure (the brief said 23). There are 86 failed checks in
total. The 8 budget cells all pass 2/2.

**Verdicts.**

| verdict | meaning |
|---|---|
| RUNNER | the check or the scenario text is wrong |
| MODEL | Haiku did not do what it was clearly told |
| HARNESS | the harness did the wrong thing |
| CONSEQUENCE | follows from another failure in the same cell |
| CAP | a limit stopped the run |

## 0. Shared facts (each verified once)

- **A. The ReAct arms get 12 steps a run; the other arms get 40.** [read]
  - `full.py:477` builds `ReAct(...)` for react and react-deep with no `max_steps`. The harness default is 12
    (`react.py:291`, `middleware.py:205 MAX_STEPS = 12`).
  - Every other arm is built by `cx.target_of(args.model, "thread", None, 40, …)` (`full.py:503`), which gives 40.
  - Turn 1 of passing cells took 5 to 11 model steps (`steps9b.py`, counted for every cell).
- **B. query_result crashes the whole run in modes with a shell (H41, new).** [ran]
  - `tools/query.py:902` counts a kept answer's rows with `csv.reader`, but only when `results.coding_tool()` is set
    (modes host, sandbox and remote).
  - A CSV field over 131,072 characters raises `_csv.Error`. Nothing catches it, so the turn ends RUN_ERROR.
  - The scenarios result's `alloc_get_scenarios_plans` table has an `allocation` column that holds each plan's nested
    rows, so `SELECT * FROM alloc_get_scenarios_plans` triggers it.
  - In mode none the same query answers normally. Repro in §4.
- **C. H39 (known; the fix cdf6be3c is not in 821adfd8).** [ran + read]
  - On openai-sandbox, the SDK's `load_skill` answers `.agents/<skill>`. In modes sandbox and remote the model's shell
    is the harness's `sandbox_exec`, where that path does not exist.
  - The fix commit's own tests fail on 821adfd8 (§4).
- **D. T2b freshness note (known; the fix 8187ca18 is not in 821adfd8).** [ran]
  - Scripted langgraph host, turn-2 request (`out/t9b-ver/req-langgraph-host.json.requests.json`): "…may have changed
    since: for a current value, call the tool again." appears **2** times.
  - The earlier-turns note is absent there (langgraph keeps its own thread).
- **E. The calls route serves only a render_ui call that put stored rows on the screen.** [read]
  - `agui/__init__.py:529-538`: otherwise it answers 404 "no call … put rows on the screen". This is documented design.
  - So a page drawn entirely inline has no working events.
- **F. S1 reads the stream's cut preview.** [read]
  - When the store_analyst answer is over the limit, its TOOL_CALL_RESULT holds a 2,001-character preview with
    `metadata.trellis.truncated: true`.
  - `full.py:1058-1067` searches only that preview for a ref.
- **G. F3 reads the final step's text, not the answer the user sees.** [read]
  - `full.py:782-785` `answer()` prefers `RUN_FINISHED.result`, which holds the turn's last model step only.
  - The turn streams one TEXT message that holds every step's text. In all three F3 failures that message starts
    with the pool.
- **H. The sub-agent now gives the raw paths (the v9 SUB_PATHS works).**
  - 5 of the 6 S5 cells' analysts named `/large_tool_results/a6cc…` (sales) and `/large_tool_results/36f4…` (inventory).
  - In deepagents remote the preview was cut before any path, so it is not visible there.
- **I. The question names filters the data does not have.**
  - "Styles gaining momentum with constrained DC inventory": no momentum or constraint field exists.
  - Almost every turn-1 answer spends steps on proxies. The five cells whose page has no allocation-rows table all drew
    proxy aggregates instead (see cluster 2).

## 1. Per cell (one verdict per failed check)

### react none: F3
| check | verdict | evidence |
|---|---|---|
| F3 | RUNNER | Turn 2 streamed one message, L415: "The DC pool is WA1010. The conservative plans are … I've put them on your screen as a table.The conservative plans are on your screen…". `RUN_FINISHED.result` (L416) holds only the last step: "The conservative plans are on your screen…". The check reads that (fact G). Correct check: the first sentence of the turn's streamed answer. |

### react host: I5 F10 F9t I1t I2t I3t I4t (root: CAP)
| check | verdict | evidence |
|---|---|---|
| F9t | CAP | Step limit 12. L388 `{'code': 'step_limit', 'message': 'stopped: the step limit (12) was reached'}`. Turn 1 used 12 model steps: load_skill; 4 fetches; then 9 steps of query_result exploration (3 failed bare-table queries, a read_json_auto join refused, re-queries) and ask_ui, and never reached render_ui. L389: "…the screen page is not drawn yet, because I ran out of steps before rendering it." The limit comes from the runner: react gets the default 12, other arms get 40 (fact A). |
| F10, I1t, I2t, I3t, I4t | CONSEQUENCE of F9t | "no render_ui call ran on turn 1": there is no table to page and no page to click. |
| I5 | CONSEQUENCE of F9t | "action None, tables 404, expand 404": with no page, there is no action to try. |

### react sandbox: S4 S5 S2
| check | verdict | evidence |
|---|---|---|
| S2 | MODEL | render_ui was sent `payload` as a JSON **string** three times (L383, L388, L393). Each time it was refused: "payload must be of type object. Call it again with arguments that fit its schema." The harness's stall guard then stopped the run (L496 "every tool call failed in 3 consecutive steps"). L497: "the store performance dashboard is not on your screen". The refusal was exact; the model repeated the same mistake. |
| S4 | CONSEQUENCE of S2 | "no render_ui call put stored rows on the screen in turn 3". |
| S5 | MODEL | The analyst gave both raw paths (L367: "get_store_sales result: `/large_tool_results/a6cc…`", "get_store_inventory result: `/large_tool_results/36f4…`"). The main never ran `combine.py`: turn-3 calls were load_skill, store_analyst, query_result ×2, render_ui ×3, with no execute. The skill says: "1b. Where you have a sandbox, also run `python3 /skills/store-performance/scripts/combine.py <sales file> <inventory file> outputs/combined.json`". |

### react remote: S5
| check | verdict | evidence |
|---|---|---|
| S5 | MODEL | The analyst named both paths (L499 "Files (paths as you asked)"). The main ran `execute` only for `ls` (L524), then 14 query_result calls and render_ui (L657 ok). It never ran combine.py. Turn 3 also hit the 12-step limit (L774), after the page was drawn. |

### react-deep none: F10 F9t I4t
| check | verdict | evidence |
|---|---|---|
| F9t | MODEL | The turn-1 page (L273 bound_rows) binds only a region×plan query (20 rows) and a plans query (5 rows). It has no allocation-rows drill-down. The skill says: "…the weekly forecast chart and the allocation rows as a drill-down table. Put every large result on the page by reference". |
| F10, I4t | CONSEQUENCE of F9t | "no allocation rows table drawn by reference on turn 1". |

### react-deep host: I5 F10 F9t I1t I2t I3t I4t
| check | verdict | evidence |
|---|---|---|
| F9t | MODEL | 8 steps (no cap), the skill loaded (L94), then no render_ui at all. L354 asks the user instead: "I could not yet filter to the styles you described, because the scenario data has no field for 'gaining momentum' … how should I define the two filters? … Once you pick, I'll draw the scenario page". The skill says to draw the page for any allocation question. The question's filters invited this (fact I). |
| F10, I1t-I4t, I5 | CONSEQUENCE of F9t | No page. |

### react-deep sandbox: S5
| check | verdict | evidence |
|---|---|---|
| S5 | MODEL | The analyst (L501): "Source files for your script: sales `/large_tool_results/a6cc…`; inventory `/large_tool_results/36f4…`". The main's turn 3 was load_skill, store_analyst, query_result ×4, render_ui, with no execute. |

### react-deep remote: F1-turn1 F3 I5 S5 G1 F10 F9t I1t I2t I3t I4t T2t (root: H41)
| check | verdict | evidence |
|---|---|---|
| F1-turn1 | HARNESS (H41, new) | L191 `RUN_ERROR "field larger than field limit (131072)"`. The log traceback ends in `query.py:902 counted = sum(1 for _ in csv.reader(io.StringIO(rows)))`. Fact B; repro §4. |
| F3 | CONSEQUENCE of F1-turn1 | turn1's first sentence is "" (the run died). |
| G1 | CONSEQUENCE of F1-turn1 | run 78e76361 (turn 1): query_result has 11 decisions and 10 held steps. The crashing call was decided, then the run died before its step was held. (Its render_ui (2, 3) in turn 3 is fewer decisions than steps: a schema-refused call. That is not what G1 fails on.) |
| F9t, F10, I1t-I4t, I5 | CONSEQUENCE of F1-turn1 | turn 1 drew nothing. |
| S5 | MODEL | Paths given (L281 "Source files (for the caller's script)"). Turn-3 calls had no execute. |
| T2t | MODEL | Turn 2: one query_result, then a markdown table in chat (L256), no render_ui. Caveat: turn 1 crashed, so no page was ever drawn in this thread. Whether turn 2's request still held the skill text was not saved. |

### middleware host: F1-turn1 F3 I5 G1 F8 F10 F9t I1t I2t I3t I4t T2t (root: H41)
| check | verdict | evidence |
|---|---|---|
| F1-turn1 | HARNESS (H41, new) | L170 `RUN_ERROR "field larger than field limit (131072)"`, the same traceback (`middleware.py:1253 _kept_read` → `query.py:902`). Two query_result calls were decided (L168-L169) and then the run died. Their arguments never reached the stream. |
| F3 | CONSEQUENCE of F1-turn1 | turn1 "". |
| G1 | CONSEQUENCE of F1-turn1 | query_result has 6 decisions and 4 steps: the two crashing calls. |
| F8 | CONSEQUENCE of F1-turn1 | The join query was never reached ("0 of 4 query_result answers"). |
| F9t, F10, I1t-I4t, I5 | CONSEQUENCE of F1-turn1 | No turn-1 page. |
| T2t | MODEL | Turn 2 made no tool call and answered in chat (L239): "My attempt to pull … failed because the query run stopped … I can retry that and put the per-store rows on your screen." It saw turn 1 in its thread but drew nothing. The same caveat as react-deep remote applies. |

### middleware remote: S4
| check | verdict | evidence |
|---|---|---|
| S4 | MODEL | The dashboard (L558, ok) wrote all 60 store rows plus the top 10 **inline**: 70 `"store": "ST…"` rows and no `trellis/rows` anywhere. The check box was declared, so S2 passed. The skill says: "Rows of a stored (large) tool result are never written out: … write {"trellis/rows": …}". The click then gets the designed 404 "no call … put rows on the screen" (fact E). |

### langgraph host: T2b
| check | verdict | evidence |
|---|---|---|
| T2b | HARNESS (known: T2b freshness note; fix 8187ca18 not in 821adfd8) | L386: alloc-get_scenarios was called again. L392 then queried the **old** ref 43339b25…, and the page (L398) was right. The turn-2 request tells the model "for a current value, call the tool again" twice and has no earlier-turns note (fact D, [ran]). |

### langgraph sandbox: T2t
| check | verdict | evidence |
|---|---|---|
| T2t | MODEL | Turn 2: list_runs (L406), then a chat table (L474). Most of the answer is about the Rev finalization ("Please check the Rev plan first…"). The skill says: "When the user narrows to the conservative plans, draw them on the page by reference…". |

### langgraph remote: S4
| check | verdict | evidence |
|---|---|---|
| S4 | MODEL | As middleware remote. L580 render_ui (ok) has 70 inline store rows and no data reference, so the click gets the designed 404. |

### graph none: S1 F10 F9t I1t I2t I3t I4t
| check | verdict | evidence |
|---|---|---|
| S1 | RUNNER | L328 is the analyst's cut preview: 2,001 characters, `truncated: true`, with no ref in it. The main then bound `{"ref": "c712b33c…", "table": "store_analyst_1_query_result_10"}` (L339), a ref it can only have read in the whole answer. Fact F. Correct check: read the whole answer through the expand route (its `result` id), or accept the sub-agent refs the main binds. |
| F9t | MODEL | The turn-1 page (L169, ok) is **all inline**: plan cards, a 14-row style proxy table and a region table, with no data reference and no allocation-rows table. The same skill line as react-deep none applies. |
| F10, I4t | CONSEQUENCE of F9t | No rows table. |
| I1t, I2t, I3t | CONSEQUENCE of F9t | POST …/calls/run_2d89…:752c…:0/actions/set_compare got 404. The page put no stored rows on the screen, and the harness's documented rule refuses events on such a call (fact E). |

### graph sandbox: F10 S2 F9t I4t
| check | verdict | evidence |
|---|---|---|
| F9t | MODEL | L212: the page binds a plan×region query and a plan×style query, with no allocation-rows table. |
| F10, I4t | CONSEQUENCE of F9t | |
| S2 | MODEL | The dashboard's figures are all exact, but there is no CheckBox and no `rowSelect` on the DrillTable (components: root, title, kpis, weekly_chart, top_chart, store_table). The skill: "…a checkbox per row whose event calls compare_store(store, on)". |

### graph remote: F10 F9t I4t
| check | verdict | evidence |
|---|---|---|
| F9t | MODEL | L174: binds a region×plan query and a style cover-ratio query, with no allocation-rows table. |
| F10, I4t | CONSEQUENCE of F9t | |

### deepagents host: T2t
| check | verdict | evidence |
|---|---|---|
| T2t | MODEL | Turn 2: query_result on the old ref (L462), then a chat table (L529), no render_ui. The skill was read in turn 1 (read_file). |

### deepagents sandbox: S5
| check | verdict | evidence |
|---|---|---|
| S5 | MODEL | L582, the analyst: "Source files for the caller's script - get_store_sales: `/large_tool_results/a6cc…` - get_store_inventory: `/large_tool_results/36f4…`". The main's turn-3 calls were read_file, store_analyst, query_result ×3, render_ui, with no execute. |

### deepagents remote: S1 S5 S2
| check | verdict | evidence |
|---|---|---|
| S1 | RUNNER | L463 is a cut preview (`truncated: true`, 2,001 chars, an inline table). The sub-agent did keep results: hook_before shows query_result ×10 in its run. The main bound `205781cf…` / `store_analyst_1_query_result_10` and `180dd370…` / `…_11` (L468) straight after. Fact F. |
| S5 | MODEL | The main's turn 3 was read_file, store_analyst, render_ui, with no execute. Whether the cut part of the answer named the raw paths is not visible. |
| S2 | RUNNER | Only `on_hand` fails, and checkbox declared is True. The KPI card says "On hand (sold styles)" 13,462 (L469). That is the exact backend on-hand for the 8 styles the sales cover (computed here from `data.store_inventory`/`store_sales`: 13,462). The check wants 42,807, all 24 styles. The analyst reported both, and the main explained the choice (L555). The scenario data gives sales for 8 styles and inventory for 24, so "on hand" has two exact readings. Correct check: accept either exact total, or align the data. |

### openai none: S2
| check | verdict | evidence |
|---|---|---|
| S2 | MODEL | Two render_ui calls were refused, each exactly: L466 "no table query_result in ef567866…: its tables are store_analyst_1_query_result_5"; L472 "…/series: an object naming its ref and table". The third (L479, ok) **dropped the weekly chart and the KPI cards** (totals put into the title) and wrote the 60 store rows inline. The skill asks for the line chart of weekly revenue and the four KPI cards. |

### openai host: S2
| check | verdict | evidence |
|---|---|---|
| S2 | MODEL | L570 was refused (items: an object naming its ref and table). L577 (ok) has every figure exact, but no CheckBox and no rowSelect. |

### openai sandbox: F3
| check | verdict | evidence |
|---|---|---|
| F3 | RUNNER | The streamed message (L435) starts "DC pool WA1010. I'm putting the two conservative plans…". RUN_FINISHED.result (L436) is the last step only: "I've put the conservative plans on your screen as a table. DC pool WA1010." Fact G. |

### openai-sandbox none: F4 S4 F10 S2 F9t I4t
| check | verdict | evidence |
|---|---|---|
| F4 | MODEL | The store skill was never loaded. F4 shows turn3: [], and turn 3 (L513-L629) is store_analyst and render_ui only. In turn 1 the same model loaded and read its skill (load_skill L140, exec_command L216). |
| S2 | MODEL | One render_ui (L555): a DrillTable bound to `{"ref": "291521a1…"}` with no table. It was refused (L556 "an object naming its ref and table"). The model then gave up (L628): "the store analyst returned the dashboard ref without its table name, and I can't guess it". One query_result would have listed the tables. |
| S4 | CONSEQUENCE of S2 | |
| F9t | RUNNER | L333: the drill-down binds a kept query, `SELECT r.plan, r.style, … r.challenger, r.delta FROM alloc_get_allocation_rows r JOIN list_stores s … WHERE r.style IN ('994213','994208','994211','994203')` (L303). Those are the allocation rows of the four styles its answer names. [ran] `out/t9b-ver/osb_none_rows.py`: all 50 page rows equal their backend rows; total 2,400 is the backend count of those 4 styles. The check compares with the unfiltered table (8,400). Correct check: each row equals the backend's row by key, and the total equals the backend count under the table's own filter. |
| F10 | RUNNER | The same cause: page 2 was compared with backend rows 50..100 of the unfiltered table. |
| I4t | RUNNER | The same cause: the click got rows 1-20 of plan rev **of that subset** (actions L462: total 480 = 2,400/5), and the check compared them with the unfiltered table's first 20. |

### openai-sandbox remote: F3 S4 F10 S2 F9t I4t T2t (root: H39)
| check | verdict | evidence |
|---|---|---|
| F3 | RUNNER | The streamed message (L453) starts "WA1010 is the DC pool."; RUN_FINISHED.result (L454) is the last step only. Fact G. |
| F9t | HARNESS (H39, known) | Turn 1: load_skill → `{"path": ".agents/allocation-scenarios"}` (L142). The skill was never read, and the page shows proxy aggregates. In this mode that path does not exist in the model's shell: turn 3 tried it (L476 read_file "not found"; L483 `cat: .agents/store-performance/SKILL.md: No such file or directory`). Classified as in t3 (the model did not try in turn 1, but it could not have succeeded). |
| F10, I4t | CONSEQUENCE of F9t | |
| S2 | HARNESS (H39, known) | The store skill was unreadable (L476, L483). The model told the analyst its own brief, then drew nothing ("The skill file isn't readable in the sandbox…", L640). |
| S4 | CONSEQUENCE of S2 | |
| T2t | HARNESS (H39, known) | Turn 2 narrowed its own turn-1 plan×style table (28 rows, `plan ne base/balanced/cutoff`, L419). Without the skill, it never learned the rule "draw [the plans] by reference with where risk eq Conservative". |

## 2. Totals

**86 failed checks** in 24 cells, checked against each run.json by `out/t9b-ver/tally9b.py` [ran]:

| verdict | count | which |
|---|---|---|
| MODEL | 23 | Turn-1 page without the allocation-rows drill-down ×5 (react-deep none and host, graph none, sandbox and remote); S5 combine.py never run ×6; S2 dashboard ×5 (react sandbox string payload, graph sandbox and openai host no checkbox, openai none dropped weekly/KPIs, openai-sandbox none gave up); S4 rows written inline ×2; T2t in chat ×4; F4 ×1 |
| HARNESS | 6 | H41 (new) ×2 (F1-turn1 middleware host, react-deep remote); H39 (known) ×3 (openai-sandbox remote F9t, S2, T2t); T2b freshness note (known) ×1 |
| RUNNER | 9 | F3 reads the last step, not the streamed answer ×3; S1 reads the cut preview ×2; S2 on-hand ambiguity ×1; filtered rows compared with the whole table ×3 (openai-sandbox none F9t, F10, I4t) |
| CAP | 1 | react host turn 1, step limit 12 (react arms get 12, the others 40) |
| CONSEQUENCE | 47 | 19 of H41, 6 of the cap, 3 of H39, 17 of MODEL page/dashboard failures, 2 more (S4 after S2) |

No provider errors and no timeouts. The USD caps (0.30 per cell) were never reached: the largest spend was 0.125.

## 3. Why the modes differ (the owner's question)

Root failures per mode (consequences excluded):

| mode | MODEL | HARNESS | RUNNER | CAP |
|---|---|---|---|---|
| none | 5 | 0 | 5 | 0 |
| host | 4 | 2 | 0 | 1 |
| sandbox | 7 | 0 | 1 | 0 |
| remote | 7 | 4 | 3 | 0 |

Mode by itself causes almost none of it. Each cause, with counts:

1. **H41, a harness crash that only modes with a shell can have.** 2 cells, 21 failed checks: middleware host and
   react-deep remote.
   - query_result counts a kept answer's rows with `csv.reader` only when the run has a coding tool.
   - In mode none the same query answers normally (repro [ran]: host RUN_ERROR, none RUN_FINISHED).
   - This alone is the biggest drop: 19 and 20 passes, against 29-31 elsewhere.
2. **H39, a known harness fault in sandbox and remote only.** 1 cell, 6 checks: openai-sandbox remote.
   - openai-sandbox sandbox passed this time only because Haiku itself ran `find /` to locate the skill.
   - openai-sandbox none and host read `.agents/` with the SDK's own shell.
3. **The 12-step cap on the ReAct arms.** 1 cell, 7 checks: react host.
   - The cap is a runner asymmetry (12 vs 40), not a mode effect: host adds only `execute`, which the model did not use.
   - react remote also hit 12 in turn 3, after drawing.
4. **S5 exists only in sandbox and remote.** 6 MODEL failures in 6 cells.
   - In none and host S5 is SKIP by construction, so the cells that can fail it are sandbox and remote cells.
   - Of those, 0 of 6 ran combine.py, though 5 of 6 analysts now gave the paths (the v9 fix worked; the main
     agents skip step "1b … also run").
5. **The rest is model variance, one run per cell, spread over all modes.** 17 MODEL failures:
   - the turn-1 page without the rows table: none 2, host 1, sandbox 1, remote 1;
   - S2 dashboard: none 2, host 1, sandbox 2;
   - S4 written inline: remote 2;
   - T2t in chat: host 2, sandbox 1, remote 1;
   - F4: none 1.

   The common trigger of the five missing rows tables is the question's two filters, which the data lacks (fact I).
6. **RUNNER faults, also mode-independent.** 9 checks: F3 ×3, S1 ×2, S2 on-hand ×1, and the filtered rows ×3.

**Scored on MODEL and HARNESS failures only** (§5):
- mode none is not worse: 6 of 8 arms are full or lose one check.
- The two low remote/host cells are H41 and H39.

## 4. HARNESS items

### H41 (new): a query_result answer with a CSV field over 131,072 characters ends the run (modes with a shell only)

- **Where.** `src/trellis/harness/tools/query.py:902`, unchanged on origin/a2a-ui-next:
  `counted = sum(1 for _ in csv.reader(io.StringIO(rows))) - 1`.
- **When.** Only when `results.coding_tool()` is set (host, sandbox, remote) and the answer is kept. Python's default
  `csv.field_size_limit()` is 131,072.
- **What happens.** `_csv.Error` propagates through `_kept_read` → `awrap_tool_call`, so the turn ends RUN_ERROR.
  "Nothing is lost silently: fail with a typed error" is broken: the run dies instead of the call returning an answer
  or a typed error.
- **Seen in.** middleware host (L170) and react-deep remote (L191). The crashing calls' arguments never reached the
  stream. The repro uses the one query shape these results support that makes such a field (the plans table's
  `allocation` column).
- **Repro [ran]** (new file `/home/user/a2a-scratch/uitest/repro_csvfield9b.py`):
  ```
  cd /home/user/a2a-scratch/uitest; C=/home/user/ui-t9v
  CHECKOUT=$C PYTHONPATH=$C/src:$C /home/user/agent-harness/.venv/bin/python repro_csvfield9b.py --scripted \
    --adapter react --scenario full --mode host --out out/t9b-ver/csv-react-host.json --events out/t9b-ver/csv-react-host.events.jsonl
  ```
- **Results.**

  | run | exit | turn 1 |
  |---|---|---|
  | react host | 1 | `REPRO turn1 ends [('RUN_ERROR', 'field larger than field limit (131072)')]` |
  | middleware host | 1 | the same |
  | react none (control) | 0 | RUN_FINISHED; the query answers `key,name,risk,kpis,weekly_inventory,allocation\nbase,…` |

  Logs: `out/t9b-ver/csv-*.log`.
- **Change.** Count the rows with the same reader the answer was made with (or raise `csv.field_size_limit`). In any
  case, catch the error so the call gets a typed error and the run goes on.

### H39 (known; fix cdf6be3c on origin/a2a-ui-next, not in 821adfd8): openai-sandbox's load_skill path is absent from the harness's shell

- **Seen in.** openai-sandbox remote (L476, L483).
- **Repro [ran].** Run the fix's own test file against 821adfd8:
  ```
  C=/home/user/ui-t9v
  git -C /home/user/agent-harness show cdf6be3c:tests/integration/test_skill_files_in_sandbox.py > $C/tests/integration/test_h39_t9b.py
  cd $C && PYTHONPATH=src:. /home/user/agent-harness/.venv/bin/python -m pytest -q -p no:cacheprovider \
    tests/integration/test_h39_t9b.py -k names_where_the_harnesss_shell_has_it
  ```
- **Results.**
  - `2 failed` ([sandbox], [remote]). The answer is `{'status': 'loaded', 'skill_name': 'report', 'path': '.agents/report'}`.
  - The whole file: 3 failed, 28 passed. The test file was removed again afterwards; a copy is at
    `out/t9b-ver/h39/test_h39_from_cdf6be3c.py`.

### T2b freshness note (known; fix 8187ca18 on origin/a2a-ui-next, not in 821adfd8)

- **Seen in.** langgraph host.
- **Repro [ran].**
  ```
  cd /home/user/a2a-scratch/uitest; C=/home/user/ui-t9v
  CHECKOUT=$C PYTHONPATH=$C/src:$C /home/user/agent-harness/.venv/bin/python repro_requests9.py --scripted \
    --adapter langgraph --scenario full --mode host --out out/t9b-ver/req-langgraph-host.json --events out/t9b-ver/req-langgraph-host.events.jsonl
  ```
- **Result.** In turn 2's request (main request 14) "call the tool again" appears 2 times and the earlier-turns note is
  absent.

### Other known items

H38 (fixed in 821adfd8), HARNESS-1, H40 and H29 caused none of these failures. No deepagents I4t failed.

### Owner notes (seen, not counted as failures)

1. **The calls route refuses events on a page drawn inline** (fact E).
   - This is design, but it makes every inline page's checkbox and buttons dead: graph none I1t-I3t, middleware and
     langgraph remote S4.
   - Worth deciding whether that is wanted.
2. **render_ui refuses a JSON-string `payload`.**
   - Haiku does this repeatedly: react sandbox ×3, which ended in the stall guard; react-deep remote ×1.
   - A lenient parse is an owner's call.
3. **One TEXT message holds several model steps' texts with no separator** ("…as a table.I've put…"). It is cosmetic,
   but it is why F3's two readings differ.
4. **Type change in a kept query answer.**
   - A kept query answer served `style` as the integer 994203, where the backend has the string "994203"
     (openai-sandbox none page).
   - Not traced further: whether kept query answers should keep the source's JSON types is not verified.
5. **"No query_result tool is available to me."** The store analyst said this in react remote (it used execute instead).
   The offer timing in paid sub-agent requests is still UNDETERMINED (requests not saved), as in t3.

## 5. Score per arm × mode if only MODEL and HARNESS failures counted

Each cell is `counted / total (as run; MODEL failures, HARNESS failures)`. RUNNER, CONSEQUENCE and CAP are not counted.
For react host, counting the CAP gives 30/31.

| arm | none | host | sandbox | remote |
|---|---|---|---|---|
| react | 31/31 (as run 30; M0 H0) | 31/31 (as run 24; M0 H0) | 29/31 (as run 28; M2 H0) | 31/32 (as run 31; M1 H0) |
| react-deep | 30/31 (as run 28; M1 H0) | 30/31 (as run 24; M1 H0) | 31/32 (as run 31; M1 H0) | 29/32 (as run 20; M2 H1) |
| middleware | 31/31 (as run 31) | 29/31 (as run 19; M1 H1) | 31/31 (as run 31) | 29/30 (as run 29; M1 H0) |
| langgraph | 31/31 (as run 31) | 30/31 (as run 30; M0 H1) | 30/31 (as run 30; M1 H0) | 29/30 (as run 29; M1 H0) |
| graph | 30/31 (as run 24; M1 H0) | 31/31 (as run 31) | 29/31 (as run 27; M2 H0) | 30/31 (as run 28; M1 H0) |
| deepagents | 31/31 (as run 31) | 30/31 (as run 30; M1 H0) | 31/32 (as run 31; M1 H0) | 31/32 (as run 29; M1 H0) |
| openai | 30/31 (as run 30; M1 H0) | 30/31 (as run 30; M1 H0) | 31/31 (as run 30) | 31/31 (as run 31) |
| openai-sandbox | 28/30 (as run 24; M2 H0) | 31/31 (as run 31) | 31/31 (as run 31) | 27/30 (as run 23; M0 H3) |

## 6. Not verified, said plainly

- **H41's paid query.** The exact SQL of the two crashing calls is not known: their TOOL_CALL events never reached the
  stream, and run.json keeps no arguments. The mechanism and the error are reproduced exactly.
- **T2t in the crashed cells** (middleware host, react-deep remote). Whether turn 2's paid request still held the
  skill text was not saved. I counted MODEL because each answer refers to turn 1's calls, so it saw that history.
- **deepagents remote S5.** Whether the cut part of the analyst's answer named the raw paths is unknown. The main never
  tried a command, so it is MODEL either way.
- **Whether react host would have finished with 40 steps.** Likely, since other arms finished turn 1 in 5-11 steps,
  but this was not run.
- **The judgement calls.** Two verdicts rest on a judgement the owner may set differently:
  - F3 ×3 as RUNNER rests on "the answer is what the user sees". If the owner means the final step's text, they are
    MODEL. In t3, openai sandbox F3 was counted MODEL without this distinction.
  - deepagents remote S2 as RUNNER rests on "on hand" having two exact readings in the scenario data.
- **H39 on the paid arm.** H39's repro is the fix's harness-level test, not the paid SDK arm (it is not scriptable here).

## 7. Files (new only; nothing a grid loads was edited)

- In `/home/user/a2a-scratch/uitest/`:
  - `repro_csvfield9b.py`: the H41 repro.
  - `tl9b.py`: a cell's event timeline.
  - `steps9b.py`: model steps per turn.
- In `/home/user/a2a-scratch/uitest/out/t9b-ver/`:
  - `tally9b.py`: verdicts checked against run.json, totals and the score;
  - `osb_none_rows.py`: openai-sandbox none's page rows checked against the backend;
  - `comps9b.py`: turn-3 page components;
  - `fails.txt`: every failed check's evidence;
  - the repro logs and outputs, and `h39/`.
- Worktree `/home/user/ui-t9v` (detached 821adfd8, clean).

## 8. Follow-up: runner v13 (the RUNNER faults above, fixed in new files)

**New files** in `/home/user/a2a-scratch/uitest`:
- `full_t13.py`: its docstring lists every change.
- `e2e_t13.py`.
- `grid_t13.sh`: it calls `run_e2e_t9.sh` with `RUNNER=e2e_t13.py`; scripted output goes to `out/tgrid13/`.
- Proofs in `out/t9b-ver/`:
  - `tamper13.py` and its output `tamper13.txt`;
  - `f3-rescore13.txt`;
  - the `qrows-*` runs.

**Scripted results on 821adfd8** (`/home/user/ui-t9v`):
- react, react-deep, middleware, langgraph and deepagents × none, host, sandbox and remote: **20 of 20 cells, 0 fail**,
  31-33 pass each.
- Expected SKIPs: S5 in none/host; F4 on deepagents (it reads skills by read_file, no loader call; already so in v8.1).
- Budget cells (react, middleware): 2/2.

**New harness observation (the matter behind change 7).** The sub-agent's request 0 offers no `query_result`
(scripted react host, `out/tgrid13/react-full-host.json.requests.json`, sub request 0: tools cancel_schedule, execute,
get_store_inventory, get_store_sales, list_runs, …). Its system text, added by the harness, still says: "A tool result
too large to read is kept whole: query_result ranks, sums or counts all its rows exactly." From request 1 on,
`query_result` is offered. The runner's prompt no longer names the tool. The harness's own text does: owner's call.
