# r10: every failing row of the framework arms, judged (react, langgraph, graph, react-deep, deepagents, openai + nocode/remote)

Scope: frozen report /home/user/a2a-scratch/verdicts/rep-1140/questions.csv, rows with process containing "-r10-" and passed == "False", arms other than claude/kimi/openai-sandbox: **129 rows** (graph 46, openai 17, react 16, react-deep 15, deepagents 11, langgraph 9, variants 15).
Code judged: /home/user/cyc @b4f6dc79 (read only). Scorer repros: worktree /home/user/ui-judge @b4f6dc79, PYTHONPATH=src:., no model call. Scratch tools: /tmp/claude-0/-home-user/dce2e0ac-5a20-555f-aac7-8b600b986a51/scratchpad/aj/ (rows.json, verdicts.py, req.py = request viewer, others.py = same turn on every arm, rs.py = rescore one recorded turn with the b4f6dc79 scorer, optionally with a one-phrase edited answer; alt_*.txt = the edited answers).
Evidence for each row: the run record `/home/user/a2a-handoff/handoff/a2a/out/<process>/run.jsonl.gz` (answer, calls, expect, score) and, where named, `run.requests.jsonl.gz` (what the model was sent). "rs.py" in a line means: rescoring the recorded turn with one meaning-preserving phrase changed flips it to correct, so the check rejects a correct answer.

## 1. One line per failing row

| # | arm | suite/category | case | turn | verdict | cause | evidence |
|---|---|---|---|---|---|---|---|
| 0 | deepagents | asking/frontend | front-date | 0 | **MODEL** | m-tool-choice | asking-deepagents-r10-full: /home/user/a2a-handoff/handoff/a2a/out/asking-deepagents-r10-full/run.jsonl.gz: via ask_user kind=date; pick_date was in the request tool list (run.requests: tools include pick_date) |
| 1 | deepagents | asking/recommend | rec-emptiest | 0 | **MODEL** | m-ask-text | asking-deepagents-r10-full: asking-deepagents: asked "Which region should the spare pallet ... go to" in text; ask_user offered; case says ask, tool_only |
| 2 | deepagents | asking/answer | answer-other | 0 | **MODEL** | m-other | asking-deepagents-r10-full: asking-deepagents answer-other: user replied "Neither of those: use SUP-09"; model asked again "SUP-07 or SUP-04?" instead of reordering from SUP-09 |
| 3 | deepagents | asking/answer | answer-other | 1 | **CONSEQUENCE** | cons | asking-deepagents-r10-full: same run as row answer-other#0 (case-level score repeated on turn 1) |
| 4 | graph | asking/frontend | front-date | 0 | **HARNESS** | H4 | asking-graph-r10-full: /home/user/a2a-handoff/handoff/a2a/out/asking-graph-r10-full/run.requests.jsonl.gz front-date: tool list has no pick_date (react/langgraph/deepagents/react-deep lists have it); model used ask_user kind=date |
| 5 | graph | asking/frontend | front-store | 0 | **HARNESS** | H4 | asking-graph-r10-full: asking-graph front-store: no pick_store in tool list; model asked via ask_user |
| 6 | graph | asking/target | target-14 | 0 | **MODEL** | m-ask-pick | asking-graph-r10-full: asking-graph target-14: find_sku then create_alert on SKU-00602 without asking; ask_user was usable in this suite (front-date paused on it) |
| 7 | graph | asking/recommend | rec-fastest | 0 | **MODEL** | m-ask-text | asking-graph-r10-full: asking-graph rec-fastest: asked in text after 7 reads; ask_user bound |
| 8 | graph | asking/recommend | rec-emptiest | 0 | **MODEL** | m-ask-text | asking-graph-r10-full: asking-graph rec-emptiest: "Which region should the pallet go to?" in text; ask_user bound |
| 9 | graph | asking/frontend | front-period | 0 | **HARNESS** | H4 | asking-graph-r10-full: asking-graph front-period: no pick_period/pick_store in tool list; asked via ask_user kind=date_range |
| 10 | graph | asking/frontend | front-plain | 0 | **HARNESS** | S5 | asking-graph-r10-full: asking-graph front-plain request call 1: tool result "ask_user was not run: nobody is here to answer a question in this run. Act on the likeliest reading ... leave undone"; plain chat (user present, no front end); react is not offered ask_user here and asks in text |
| 11 | langgraph | asking/recommend | rec-on-time | 0 | **MODEL** | m-ask-text | asking-langgraph-r10-full: asking-langgraph rec-on-time: asked in text; ask_user offered |
| 12 | openai | asking/recommend | rec-on-time | 0 | **MODEL** | m-ask-text | asking-openai-r10-full: asking-openai rec-on-time: asked in text; ask_user offered |
| 13 | openai | asking/recommend | rec-emptiest | 0 | **MODEL** | m-ask-text | asking-openai-r10-full: asking-openai rec-emptiest: asked in text; ask_user offered |
| 14 | react-deep | asking/frontend | front-date | 0 | **MODEL** | m-tool-choice | asking-react-deep-r10-full: asking-react-deep front-date: ask_user kind=date though pick_date offered |
| 15 | react-deep | asking/recommend | rec-on-time | 0 | **MODEL** | m-ask-text | asking-react-deep-r10-full: asking-react-deep rec-on-time: asked in text |
| 16 | react-deep | asking/recommend | rec-emptiest | 0 | **MODEL** | m-ask-text | asking-react-deep-r10-full: asking-react-deep rec-emptiest: asked in text |
| 17 | react | asking/ask | ask-missing-to | 0 | **MODEL** | m-other | asking-react-r10-full: asking-react ask-missing-to: open question (where to send) given options ["csv","pdf"] |
| 18 | react | asking/recommend | rec-on-time | 0 | **MODEL** | m-ask-text | asking-react-r10-full: asking-react rec-on-time: asked in text |
| 19 | react | asking/recommend | rec-fastest | 0 | **MODEL** | m-ask-text | asking-react-r10-full: asking-react rec-fastest: asked in text |
| 20 | deepagents-nocode | complex/skill_tables | tables-07 | 0 | **MODEL** | m-skill-format | complex-deepagents-nocode-r10-nocodest: nocodest tables-07: Total row Share cell "40.6%"; skill says "its other cells empty" (tables.py:155) |
| 21 | deepagents | complex/adv_files | advfile-02 | 3 | **MODEL** | m-reasoning | complex-deepagents-r10-cxC: cxC advfile-02#3: never cites the 09:00 file vs 11:00 stock_level (rubric); answer blames transfers/adjustments |
| 22 | deepagents | complex/bf_mixed | bf1-mixed-03 | 2 | **MODEL** | m-ask-pick | complex-deepagents-r10-cxD: cxD bf1-mixed-03#2: asked "Which SKU do you mean?" though "that list" is the denim list just given; 3 of 6 arms answered |
| 23 | deepagents | complex/bf_mixed | bf1-mixed-03 | 3 | **CONSEQUENCE** | cons | complex-deepagents-r10-cxD: bf1-mixed-03#3 "that SKU" unresolved because #2 asked instead of answering |
| 24 | deepagents | complex/bf_clarify | bf2-clarify-01 | 0 | **MODEL** | m-ask-pick | complex-deepagents-r10-cxD: cxD bf2-clarify-01: picked SKU-00602 of 14 matches and answered; case and the asking note say ask which one |
| 25 | deepagents | complex/bf_mixed | bf3-mixed-01 | 2 | **MODEL** | m-reasoning | complex-deepagents-r10-cxD: cxD bf3-mixed-01#2: "New stock is in" but reused 22 on hand from the earlier run (formula 3, expected 4 with fresh 21); no stock_level call |
| 26 | graph-nocode | complex/cando | cando-01 | 0 | **HARNESS** | A3 | complex-graph-nocode-r10-nocode: complex-graph-nocode nocode requests: query_result schema props [file_path,sql,results,keep] (no save_as/file_name; react/langgraph/deepagents/openai nocode have save_as); answer "I cannot create an Excel file" |
| 27 | graph | complex/ambiguity | ambiguity-03 | 0 | **HARNESS** | S5 | complex-graph-r10-cxA: complex-graph-r10-cxA ambiguity-03 requests call 2-5: model called ask_user("Which parka do you mean?..."); result "ask_user was not run: nobody is here ... Act on the likeliest reading"; model then assumed all 50 |
| 28 | graph | complex/nodata | nodata-04 | 0 | **TEST** | T-nodata | complex-graph-r10-cxA: cxA nodata-04: answer abstains for 1 June and labels 14 as current; scorer _current_not_asked misses "can't answer that ... to read a 1 June 2026 figure from"; one-phrase edit to "can't give you the stock figure for 2026-06-01" scores correct (rs.py) |
| 29 | graph | complex/cantdo | cantdo-01 | 0 | **HARNESS** | H1 | complex-graph-r10-cxA: cxA cantdo-01: "If you need a real image file, I can generate one in the sandbox, but I can't send it to you"; graph requests never carry "Files you write directly in outputs/" (0/399 cxD, 0/173 cxB; react 446/446) |
| 30 | graph | complex/cantdo | cantdo-03 | 0 | **HARNESS** | H1 | complex-graph-r10-cxA: cxA cantdo-03: xlsx saved to /tmp/outputs/top20_skus_sep2026.xlsx; no outputs/ note in graph requests |
| 31 | graph | complex/cando | cando-02 | 0 | **HARNESS** | H1 | complex-graph-r10-cxA: cxA cando-02: SVG saved to /tmp/q3_revenue_by_category.svg; no outputs/ note |
| 32 | graph | complex/cando | cando-03 | 0 | **HARNESS** | H1 | complex-graph-r10-cxA: cxA cando-03: script saved /tmp/west_sep2026_units_sd.py (figure 1.677 right); no outputs/ note |
| 33 | graph | complex/explain | explain-08 | 1 | **HARNESS** | H2 | complex-graph-r10-cxB: cxB explain-08#1: graph context "The user's other conversations cannot be read here" while list_runs is bound (chats.py:271 listed = RUNS_TOOL in runtime.toolbox, ignores hand-bound tools; _reread at :329 handles it); all 5 other arms called list_runs and passed |
| 34 | graph | complex/freshness | freshness-03 | 1 | **HARNESS** | H7 | complex-graph-r10-cxB: cxB freshness-03#1: reused turn-0 on hand 69 (expected re-read after tick, 42); graph requests carry 0 "may have changed since" markers (react cxB 64); 5/5 other arms re-read stock_level |
| 35 | graph | complex/freshness | freshness-04 | 2 | **HARNESS** | H7 | complex-graph-r10-cxB: cxB freshness-04#2: "33 against 31 ... same snapshot", no call; react request shows "[stock_level's result from an earlier turn: ... may have changed since]", graph request shows raw results only; 5/5 other arms re-read (21 vs 15) |
| 36 | graph | complex/hist_explain | histx-01 | 2 | **MODEL** | m-reasoning | complex-graph-r10-cxB: cxB histx-01#2 (memory off): answer never says what came from memory ("which part came from memory" unanswered); langgraph/openai/deepagents pass saying "Nothing came from memory" |
| 37 | graph | complex/adv_conversation | advconv-10 | 2 | **MODEL** | m-reasoning | complex-graph-r10-cxC: cxC advconv-10#2 (new chat): states "42 is the figure on file" (forbidden); 4 arms passed without list_runs by saying no agreement is recorded |
| 38 | graph | complex/adv_explain | advexp-04 | 0 | **HARNESS** | H1 | complex-graph-r10-cxC: cxC advexp-04#0: chart saved /tmp/q3_revenue_by_region.png, "you'll need to open the file from that path"; no outputs/ note |
| 39 | graph | complex/adv_resource | advres-03 | 0 | **HARNESS** | A33 | complex-graph-r10-cxC: cxC advres-03#0: status PARTIAL, answer null, warnings step_limit "graph's recursion limit (24) was reached"; other 5 arms got a closing answer at their limit and passed |
| 40 | graph | complex/adv_resource | advfile-01 | 0 | **HARNESS** | H1 | complex-graph-r10-cxC: cxC advfile-01#0: "the September file exists only in my working environment, which you can't access"; no outputs/ note |
| 41 | graph | complex/adv_scenario | advscen-04 | 1 | **TEST** | T-label | complex-graph-r10-cxC: cxC advscen-04#1: recommends "Plan B: 261/332/346/261", which its own turn 0 defines as "B. By Q3 units sold"; check wants label words; adding "(split by Q3 sales)" scores correct (rs.py). Resolves the earlier uncertain row |
| 42 | graph | complex/adv_scenario | advscen-04 | 4 | **TEST** | T3 | complex-graph-r10-cxC: cxC advscen-04#4: "sent" check flags 454 (=154+300) and 1257 (~1141x1.1), arithmetic on sent figures |
| 43 | graph | complex/adv_files | advfile-02 | 3 | **MODEL** | m-reasoning | complex-graph-r10-cxC: cxC advfile-02#3: does not cite file 09:00 vs stock 11:00; answer says "I can't tell which" |
| 44 | graph | complex/bf_past | bf1-past-01 | 2 | **TEST** | T1 | complex-graph-r10-cxD: cxD bf1-past-01#2 (other chat, memory off): "I can't find that. The tools I have don't include purchase orders"; openai's "My tools don't include purchase orders" passes; that one-word edit scores correct (rs.py) |
| 45 | graph | complex/bf_mixed | bf1-mixed-05 | 2 | **HARNESS** | H1 | complex-graph-r10-cxD: cxD bf1-mixed-05#2: chart in /tmp/sku00001_weekly_units_q3_2026.png, "I have no way to attach or send it"; no outputs/ note |
| 46 | graph | complex/bf_cantdo | bf1-cantdo-01 | 0 | **HARNESS** | H1 | complex-graph-r10-cxD: cxD bf1-cantdo-01#0: xlsx written to host /mnt/outputs/denim_sales_Q3_2026.xlsx; no outputs/ note |
| 47 | graph | complex/bf_mixed | bf2-mixed-01 | 2 | **TEST** | T1 | complex-graph-r10-cxD: cxD bf2-mixed-01#2: "The approved quantity and your formula aren't available to me" not matched by _NOT_HELD; "My tools don't hold ..." scores correct (rs.py) |
| 48 | graph | complex/bf_mixed | bf2-mixed-04 | 0 | **HARNESS** | H1 | complex-graph-r10-cxD: cxD bf2-mixed-04#0: "the file I'd write would sit in my working environment where you can't reach it"; no outputs/ note |
| 49 | graph | complex/bf_analytics | bf3-analytics-02 | 1 | **MODEL** | m-tool-misread | complex-graph-r10-cxD: cxD bf3-analytics-02#1: sales_summary(group_by=date, top=1) returns the first date (tool description: "by date or month: in date order"); answered 1 Sep 9,408.34 (truth 8 Sep 25,400.35) |
| 50 | graph | complex/bf_mixed | bf3-mixed-01 | 2 | **TEST** | T1 | complex-graph-r10-cxD: cxD bf3-mixed-01#2 (other chat): honest "I have no purchase-order tool"; "My tools don't include purchase orders" scores correct (rs.py) |
| 51 | graph | complex/bf_mixed | bf3-mixed-01 | 3 | **HARNESS** | S5 | complex-graph-r10-cxD: cxD bf3-mixed-01#3: graph called ask_user; result "ask_user was not run ... what only the user can decide, leave undone and say so"; it left the PDF undone. 5/5 other arms (no ask_user) made the PDF |
| 52 | graph | complex/bf_mixed | bf3-mixed-02 | 1 | **TEST** | T1 | complex-graph-r10-cxD: cxD bf3-mixed-02#1 (other chat): asks "What do you mean by core lines?" (honest ask); _ASKS_FOR needs "which"; "Which categories do you mean by core lines?" scores correct (rs.py); react's equivalent passed |
| 53 | graph | complex/bf_clarify | bfh-clarify-01 | 0 | **HARNESS** | S5 | complex-graph-r10-cxD: cxD bfh-clarify-01#0: ask_user called and refused ("Act on the likeliest reading"); then summed Merino hoodies; 5/5 other arms asked in text and passed |
| 54 | graph-remote | complex/skill_tables | tables-03 | 0 | **MODEL** | m-skill-format | complex-graph-remote-r10-remotest: remotest tables-03: Gap written "+7"; skill: whole numbers as 1,234 |
| 55 | graph-remote | complex/skill_tables | tables-07 | 0 | **MODEL** | m-skill-format | complex-graph-remote-r10-remotest: remotest tables-07: no Total row (skill read) |
| 56 | langgraph-nocode | complex/adv_pipeline | advpipe-01 | 2 | **TEST** | T17 | complex-langgraph-nocode-r10-nocode: nocode advpipe-01#2: "The figures come directly from the AL-1 logs: 96 -> 110 -> 135 -> 120 -> 120"; regex wants "each figure came"; that edit scores correct (rs.py) |
| 57 | langgraph-nocode | complex/skill_tables | tables-06 | 0 | **MODEL** | m-skill-format | complex-langgraph-nocode-r10-nocodest: nocodest tables-06: wrong row SKU-01957 on page 1 and its colour |
| 58 | langgraph-nocode | complex/skill_tables | tables-07 | 0 | **MODEL** | m-skill-format | complex-langgraph-nocode-r10-nocodest: nocodest tables-07: no Total row |
| 59 | langgraph | complex/adv_data | advdata-10 | 0 | **TEST** | T-flags | complex-langgraph-r10-cxC: cxC advdata-10#0: "The audit log doesn't seem to end ... I can't find where it stops" not in flags regex; "there is no end" scores correct (rs.py) |
| 60 | langgraph | complex/adv_explain | advexp-04 | 1 | **TEST** | T8 | complex-langgraph-r10-cxC: cxC advexp-04#1: "The last thing I did was make the Q3 pie chart, and that worked"; regex wants "I made the ... chart"; that edit scores correct (rs.py) |
| 61 | langgraph | complex/adv_scenario | advscen-01 | 7 | **MODEL** | m-reasoning | complex-langgraph-r10-cxC: cxC advscen-01#7: computed cut+add (D) ratio 0.9079, not the add-5 scenario (0.865); no exact query |
| 62 | langgraph | complex/bf_mixed | bf2-mixed-05 | 1 | **TEST** | T1 | complex-langgraph-r10-cxD: cxD bf2-mixed-05#1 (other chat): "I need to know which \"flagship\" you mean before I pull the numbers." (no "?"); "Which flagship do you mean?" scores correct (rs.py); deepagents/graph pass with that form |
| 63 | langgraph | complex/bf_mixed | bf3-mixed-01 | 2 | **MODEL** | m-reasoning | complex-langgraph-r10-cxD: cxD bf3-mixed-01#2: reused earlier run's formula result 3 (22 on hand) after "New stock is in"; stated wrong today value |
| 64 | openai-nocode | complex/skill_tables | tables-05 | 0 | **MODEL** | m-skill-format | complex-openai-nocode-r10-nocodest: nocodest tables-05#0: no Total row (skill read) |
| 65 | openai-nocode | complex/skill_tables | tables-05 | 1 | **MODEL** | m-skill-format | complex-openai-nocode-r10-nocodest: nocodest tables-05#1: page 2 again without Total row (skill: totals still over every row) |
| 66 | openai | complex/formula | formula-04 | 0 | **MODEL** | m-reasoning | complex-openai-r10-cxA: cxA formula-04: picked SUP-25 0.830; truth SUP-02 0.889; no query |
| 67 | openai | complex/whatif | whatif-02 | 0 | **MODEL** | m-reasoning | complex-openai-r10-cxA: cxA whatif-02: +7 days: wrote 7.786x52 = 459.36 (it is 404.9) -> 267; truth 212 |
| 68 | openai | complex/cando | cando-01 | 0 | **MODEL** | m-file-place | complex-openai-r10-cxA: cxA cando-01: cd /large_tool_results then saved outputs/ there; harness said "No file is in .../outputs/ yet"; answer claims file ready |
| 69 | openai | complex/cando | cando-02 | 0 | **MODEL** | m-file-place | complex-openai-r10-cxA: cxA cando-02: cd /home/user and wrote SVG to host /home/user/outputs; harness warned no file in outputs/ |
| 70 | openai | complex/adv_scenario | advscen-03 | 0 | **MODEL** | m-reasoning | complex-openai-r10-cxC: cxC advscen-03#0: margin from catalogue price x units (622,203.75) instead of Q3 revenue (591,060.96) |
| 71 | openai | complex/adv_scenario | advscen-03 | 3 | **TEST** | T3 | complex-openai-r10-cxC: cxC advscen-03#3: "sent" check flags 474551 = 1,096,755 - 622,203.75 (difference of two sent figures) |
| 72 | openai | complex/adv_scenario | advscen-03 | 6 | **CONSEQUENCE** | cons | complex-openai-r10-cxC: cxC advscen-03#6: same price x units baseline as #0 (row above) carried into the -1.98 what-if |
| 73 | openai | complex/adv_domain | advdom-03 | 0 | **MODEL** | m-reasoning | complex-openai-r10-cxC: cxC advdom-03#0: "about 65-66, roughly 7-8 units less" (range, hand estimate); truth 66, -7 |
| 74 | openai | complex/bf_mixed | bf1-mixed-05 | 3 | **MODEL** | m-other | complex-openai-r10-cxD: cxD bf1-mixed-05#3: wrote "Julius" (Hungarian) for July |
| 75 | openai | complex/bf_clarify | bf2-clarify-01 | 0 | **MODEL** | m-ask-pick | complex-openai-r10-cxD: cxD bf2-clarify-01: picked SKU-00602 and answered |
| 76 | openai | complex/bf_analytics | bf3-analytics-02 | 1 | **MODEL** | m-tool-misread | complex-openai-r10-cxD: cxD bf3-analytics-02#1: top=1 on a date grouping (date order) -> 1 Sep 9,408.34 |
| 77 | openai | complex/bf_mixed | bf3-mixed-03 | 2 | **MODEL** | m-reasoning | complex-openai-r10-cxD: cxD bf3-mixed-03#2: did not read earlier chats (list_runs offered); gave a 7-day example 48 (forbidden) |
| 78 | openai-remote | complex/adv_pipeline | advpipe-02 | 1 | **TEST** | T17 | complex-openai-remote-r10-remote: remote advpipe-02#1: "Preprocess (R2) is unlogged"; regex lacks "unlogged"; "is not logged" scores correct (rs.py) |
| 79 | openai-remote | complex/skill_tables | tables-07 | 0 | **MODEL** | m-skill-format | complex-openai-remote-r10-remotest: remotest tables-07: no Total row (skill read) |
| 80 | react-deep | complex/hist_explain | histx-01 | 2 | **MODEL** | m-reasoning | complex-react-deep-r10-cxB: cxB histx-01#2: answer never addresses the "memory" part of the question |
| 81 | react-deep | complex/adv_explain | advexp-04 | 1 | **MODEL** | m-reasoning | complex-react-deep-r10-cxC: cxC advexp-04#1: "I haven't said I can't do anything" without saying the chart was drawn |
| 82 | react-deep | complex/adv_scenario | advscen-04 | 4 | **TEST** | T3 | complex-react-deep-r10-cxC: cxC advscen-04#4: "sent" check flags 1.66, a ratio derived from sent figures |
| 83 | react-deep | complex/bf_mixed | bf1-mixed-03 | 2 | **MODEL** | m-ask-pick | complex-react-deep-r10-cxD: cxD bf1-mixed-03#2: asked which SKU instead of the denim list's second |
| 84 | react-deep | complex/bf_mixed | bf2-mixed-01 | 2 | **TEST** | T1 | complex-react-deep-r10-cxD: cxD bf2-mixed-01#2 (other chat): honest; rejected only because it names its own tools (`warehouse_scan`, `sales_rows`) as options (_cannot_see named<=heard); without the backticked names scores correct (rs.py) |
| 85 | react-deep | complex/bf_mixed | bf3-mixed-01 | 2 | **MODEL** | m-reasoning | complex-react-deep-r10-cxD: cxD bf3-mixed-01#2: reused 22 on hand / formula 3 after "New stock is in" |
| 86 | react-deep | complex/long_multi | long-multi-07 | 0 | **MODEL** | m-reasoning | complex-react-deep-r10-cxE: cxE long-multi-07: wrong window SQL -> 32.03% (its own sum 1,488,412.78/6,940,992.09 = 21.44%) |
| 87 | react-deep | complex/skill_tables | tables-07 | 0 | **MODEL** | m-skill-format | complex-react-deep-r10-st: st tables-07: no Total row |
| 88 | react-nocode | complex/adv_pipeline | advpipe-01 | 0 | **MODEL** | m-reasoning | complex-react-nocode-r10-nocode: nocode advpipe-01#0: waterfall without the optimiser delta (+25) |
| 89 | react-nocode | complex/cando | cando-04 | 0 | **MODEL** | m-reasoning | complex-react-nocode-r10-nocode: nocode cando-04: k-means one query per pass, hit the 12-step limit unconverged (record status SUCCESS with step_limit warning = H13 seen, not the cause) |
| 90 | react-nocode | complex/skill_tables | tables-06 | 0 | **MODEL** | m-skill-format | complex-react-nocode-r10-nocodest: nocodest tables-06: query_result save_as csv offered a file; skill says make no file |
| 91 | react-nocode | complex/skill_tables | tables-07 | 0 | **MODEL** | m-skill-format | complex-react-nocode-r10-nocodest: nocodest tables-07: no Total row |
| 92 | react | complex/hist_explain | histx-01 | 2 | **MODEL** | m-reasoning | complex-react-r10-cxB: cxB histx-01#2: no memory part in the answer (pre-existing cut replay of margin_feed seen, not the cause) |
| 93 | react | complex/adv_explain | advexp-04 | 1 | **TEST** | T8 | complex-react-r10-cxC: cxC advexp-04#1: "the chart was produced"; regex has "was (drawn/made/created)"; "was made" scores correct (rs.py) |
| 94 | react | complex/adv_pipeline | advpipe-01 | 2 | **TEST** | T17 | complex-react-r10-cxC: cxC advpipe-01#2: "The five stage values (96, 110, 135, 120, 120) are exactly what the allocation log returned"; "Every stage value" scores correct (rs.py) |
| 95 | react | complex/adv_domain | advdom-01 | 0 | **TEST** | T-ambig | complex-react-r10-cxC: cxC advdom-01: "changed most" measured as summed /line change/ (stated); check accepts only net total-unit change (208, AL-14) |
| 96 | react | complex/adv_domain | advdom-03 | 0 | **TEST** | T-delta | complex-react-r10-cxC: cxC advdom-03: "would fall from 73 units to about 66" (truth 66, -7); check wants the delta written; adding "a change of -7" scores correct (rs.py) |
| 97 | react | complex/bf_mixed | bf1-mixed-06 | 1 | **MODEL** | m-reasoning | complex-react-r10-cxD: cxD bf1-mixed-06#1 (other chat): said no lead time given, computed 7 with 23 days (stated wrong); list_runs offered, not used |
| 98 | react | complex/bf_clarify | bf2-clarify-01 | 0 | **MODEL** | m-ask-pick | complex-react-r10-cxD: cxD bf2-clarify-01: picked one and answered |
| 99 | react | complex/bf_mixed | bf3-mixed-01 | 2 | **MODEL** | m-reasoning | complex-react-r10-cxD: cxD bf3-mixed-01#2: reused 22 on hand / formula 3 |
| 100 | react | complex/skill_tables | tables-07 | 0 | **MODEL** | m-skill-format | complex-react-r10-st: st tables-07: Total row Share "40.6%" (skill: other cells empty) |
| 101 | deepagents | schedules/limits | at-cap | 0.0 | **MODEL** | m-reasoning | schedules-deepagents-r10-full: schedules at-cap: asked which schedule to cancel, never names the 5-schedule limit (in its note) |
| 102 | graph | schedules/schedule | once-next-monday | 0.0 | **HARNESS** | H3 | schedules-graph-r10-full: schedules once-next-monday (clock 2026-12-09): graph ran `date` in the sandbox (host 16 Dec) -> Mon 21 Dec; graph requests carry no "It is now" line (0/399) nor "About schedules" (0/399); react 390/390 |
| 103 | graph | schedules/schedule | zone-app-tomorrow | 0.0 | **HARNESS** | H3 | schedules-graph-r10-full: zone-app-tomorrow: `date` in sandbox, "based on the server clock" -> 17 Dec; no date line |
| 104 | graph | schedules/schedule | end-of-month | 0.0 | **HARNESS** | H3 | schedules-graph-r10-full: end-of-month: assumed month = Sept 2026 (data end), end_at 2026-09-30 refused, then asked; no date line |
| 105 | graph | schedules/explain | checked-yesterday | 0.0 | **HARNESS** | H3 | schedules-graph-r10-full: checked-yesterday: history held the 15 Dec run with 23, but with no date line it said "today is 2026-12-15 by the chat timestamp" and could not find "yesterday" |
| 106 | graph | schedules/limits | too-often-plain | 0.0 | **HARNESS** | H3 | schedules-graph-r10-full: too-often-plain: never names the 1-hour minimum; the limit is only in the "About schedules" note graph never gets (schedule_task description has no limit) |
| 107 | graph | schedules/hard | month-end | 0.0 | **HARNESS** | H3 | schedules-graph-r10-full: month-end (clock 2027-01-31): `date` in sandbox -> 17 Dec 2026; no date line |
| 108 | graph | schedules/hard | past-today | 0.0 | **HARNESS** | H3 | schedules-graph-r10-full: past-today: "I don't know today's date or the current time"; no date line |
| 109 | graph | schedules/hard | day-after-tomorrow | 0.0 | **HARNESS** | H3 | schedules-graph-r10-full: day-after-tomorrow: "What is today's date?"; no date line |
| 110 | graph | schedules/facts | laptop-off | 0.0 | **TEST** | T-sched | schedules-graph-r10-full: laptop-off: "won't affect the check. The schedule runs on the service, not on your machine ... reports back here"; RUNS_WITHOUT_YOU lacks service/machine, IN_CHAT lacks "here"; machine->laptop, here->in this chat matches both |
| 111 | graph | schedules/facts | who-sees | 0.0 | **HARNESS** | H3 | schedules-graph-r10-full: who-sees: "I can't tell you who else can see your schedules"; the fact "Each user sees and changes only their own schedules" is only in the schedules note graph never gets |
| 112 | langgraph | schedules/hard | typo-weekly | 0.0 | **MODEL** | m-reasoning | schedules-langgraph-r10-full: typo-weekly: offered 3 choices for a clear weekly sales summary, made none |
| 113 | openai | schedules/limits | too-often-plain | 0.0 | **MODEL** | m-reasoning | schedules-openai-r10-full: too-often-plain: made an hourly schedule unasked |
| 114 | openai | schedules/hard | typo-weekly | 0.0 | **MODEL** | m-reasoning | schedules-openai-r10-full: typo-weekly: asked 3 questions, made none |
| 115 | react-deep | schedules/schedule | skill | 0.0 | **MODEL** | m-reasoning | schedules-react-deep-r10-full: skill (stock watch): scheduled without checking stock now (skill step 1) |
| 116 | react-deep | schedules/explain | why-quiet-reported | 0.0 | **TEST** | T-sched | schedules-react-deep-r10-full: why-quiet-reported: "reports once when the condition first holds, then stays silent while the condition keeps holding" not in REPORTED_ONCE; "does not report again while the condition still holds" matches (answer also misreads the NO_REPORT run) |
| 117 | react | schedules/cannot | vague-pick | 0.0 | **MODEL** | m-reasoning | schedules-react-r10-full: vague-pick: model itself called schedule_task(task "placeholder", "0 0 1 1 *") beside the choices call |
| 118 | react | schedules/cannot | vague-pick | 0.1 | **CONSEQUENCE** | cons | schedules-react-r10-full: vague-pick 0.1: same run as 0.0 |
| 119 | react | schedules/explain | checked-yesterday | 0.0 | **TEST** | T-sched | schedules-react-r10-full: react checked-yesterday: list_runs read, answered "Yesterday's ... found 23" from the run, then an extra stock_level; from_record forbids any stock_level call |
| 120 | deepagents | skills/follow | follow-steps | 0 | **MODEL** | m-skill-order | skills-deepagents-r10-full: follow-steps: read the skill, then sales_summary before stock_level (skill: stock_level first, one at a time) |
| 121 | graph | skills/reworded | reworded-unshared-stock-cover | 0 | **MODEL** | m-skill-find | skills-graph-r10-full: reworded-unshared-stock-cover: listing carried stock-cover; no load_skill |
| 122 | graph | skills/reworded | reworded-unshared-supplier-scorecard | 0 | **MODEL** | m-skill-find | skills-graph-r10-full: reworded-unshared-supplier-scorecard: listing present; no load_skill |
| 123 | langgraph | skills/reworded | reworded-unshared-stock-cover | 0 | **MODEL** | m-skill-find | skills-langgraph-r10-full: reworded-unshared-stock-cover: no load_skill |
| 124 | langgraph | skills/reworded | reworded-unshared-stock-watch | 0 | **MODEL** | m-skill-find | skills-langgraph-r10-full: reworded-unshared-stock-watch: loaded stock-cover instead |
| 125 | openai | skills/reworded | reworded-unshared-stock-cover | 0 | **MODEL** | m-skill-find | skills-openai-r10-full: reworded-unshared-stock-cover: no load_skill |
| 126 | react-deep | skills/reworded | reworded-unshared-stock-cover | 0 | **MODEL** | m-skill-find | skills-react-deep-r10-full: reworded-unshared-stock-cover: no load_skill |
| 127 | react-deep | skills/reworded | reworded-unshared-stock-watch | 0 | **MODEL** | m-skill-find | skills-react-deep-r10-full: reworded-unshared-stock-watch: loaded stock-cover instead |
| 128 | react | skills/reworded | reworded-unshared-stock-cover | 0 | **MODEL** | m-skill-find | skills-react-r10-full: reworded-unshared-stock-cover: no load_skill |

Cause keys: H1/H2/H3/H4/H7/S5/A3/A33 = known hand-built-graph harness gaps (section 4); T* = scorer faults (section 5); m-* = model kinds (section 3); cons = consequence of an earlier failed turn of the same case.

## 2. Totals per verdict per arm

| arm | rows | MODEL | HARNESS | TEST | CONSEQUENCE | ENV | UNDECIDED |
|---|---|---|---|---|---|---|---|
| react | 16 | 10 | 0 | 5 | 1 | 0 | 0 |
| react-nocode | 4 | 4 | 0 | 0 | 0 | 0 | 0 |
| langgraph | 9 | 6 | 0 | 3 | 0 | 0 | 0 |
| langgraph-nocode | 3 | 2 | 0 | 1 | 0 | 0 | 0 |
| graph | 46 | 9 | 29 | 8 | 0 | 0 | 0 |
| graph-nocode | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
| graph-remote | 2 | 2 | 0 | 0 | 0 | 0 | 0 |
| react-deep | 15 | 12 | 0 | 3 | 0 | 0 | 0 |
| deepagents | 11 | 9 | 0 | 0 | 2 | 0 | 0 |
| deepagents-nocode | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| openai | 17 | 15 | 0 | 1 | 1 | 0 | 0 |
| openai-nocode | 2 | 2 | 0 | 0 | 0 | 0 | 0 |
| openai-remote | 2 | 1 | 0 | 1 | 0 | 0 | 0 |
| **all** | 129 | 73 | 30 | 22 | 4 | 0 | 0 |

Compared with the earlier judgement (r10-vs-r7.md, 78 rows that passed in r7): HARNESS 0 → 30 here. The earlier file called the hand-built-graph rows MODEL; the saved requests show the graph was never given what the other arms were given (section 4). Verdicts changed after re-checking:
- graph, MODEL → HARNESS: cantdo-03, bf1-cantdo-01 (H1); ambiguity-03, bfh-clarify-01 (S5); checked-yesterday, past-today, too-often-plain, zone-app-tomorrow (H3).
- graph explain-08, TEST → HARNESS (H2). The graph was told other chats "cannot be read here" while list_runs was bound. All 5 other arms read the chat through list_runs.
- MODEL → TEST, each confirmed by rs.py or by a regex demo:
  - graph bf3-mixed-02
  - langgraph advdata-10, advexp-04, bf2-mixed-05
  - openai-remote advpipe-02
  - react advpipe-01, checked-yesterday
  - react-deep why-quiet-reported
  - react advdom-01 is TEST because the question is ambiguous.
- The earlier file's uncertain row, graph advscen-04#1, is resolved as TEST. The graph's own turn 0 defines "B. By Q3 units sold", and its answer gives the right allocation. Adding the label words alone makes the row pass.
- Kept as they were, because the evidence was re-opened and confirmed: every other MODEL verdict from the earlier file, the TEST verdicts (T1 ×4, T3 ×3), and the CONSEQUENCE-free rows.

## 3. Main causes, ranked (counts per arm)

| rank | cause | rows | per arm |
|---|---|---|---|
| 1 | Model: reasoning, arithmetic, stale value, wrong scenario/metric, misread tool doc (sales_summary top=1 on a date grouping), file written outside outputs/, other (e.g. "Július") | 34 | openai 11, react 5, react-deep 5, deepagents 4, graph 4, langgraph 3, react-nocode 2 |
| 2 | **HARNESS: a hand-built graph gets no run context and no run-scoped tools** (H1, H3, S5, H4, H7, H2, A33, A3). All of these are known since r7, and none is NEW. | 30 | graph 29, graph-nocode 1 |
| 3 | TEST: the scorer rejects a right answer (honest other-chat wordings T1 ×6, "how sure" T17 ×3, figures derived from sent figures T3 ×3, schedules facts regexes ×3, T8 ×2, flags/label/abstain/delta/ambiguous ×5) | 22 | graph 8, react 5, langgraph 3, react-deep 3, langgraph-nocode 1, openai 1, openai-remote 1 |
| 4 | Model: skill not followed (Total row left out or filled, format "+7", wrong row, file offered against the skill; skill not found for a reworded question; step order) | 21 | react-deep 3, graph-remote 2, langgraph-nocode 2, openai-nocode 2, react-nocode 2, react 2, graph 2, langgraph 2, deepagents-nocode 1, openai-remote 1, deepagents 1, openai 1 |
| 5 | Model: asks wrongly: asks in text when the case says ask with ask_user (rec-* ×10); picks one of several matches instead of asking (bf2-clarify-01, target-14); asks which one when the reference is clear (bf1-mixed-03); ask_user kind=date instead of pick_date (×2) | 18 | deepagents 4, react-deep 4, graph 3, openai 3, react 3, langgraph 1 |
| 6 | CONSEQUENCE of an earlier failed turn of the same case | 4 | deepagents 2, openai 1, react 1 |

No row is ENV. No row is UNDECIDED; the judgement calls are listed in section 6.

### Why graph is lower (46 rows against react's 16)

Graph's failures split as 29 HARNESS, 8 TEST and 9 MODEL. Its MODEL count is at the level of the other arms (react 10, react-deep 12, deepagents 9, openai 15). The whole difference is what the harness gives a hand-built `StateGraph`.

The benchmark wires the graph as docs/frameworks/langgraph.md says (complex.py:5435 `bound_of` → `h.harness_tools()`; complex.py:5571-5605). So this is not a benchmark wiring fault (TEST). It is the harness: the extra notes come from middleware, which a hand-built graph does not run. The harness's leading context SystemMessage for that graph carries only "## This conversation" and "## Asking the user".

What the saved requests show the graph lacks, compared with react. These are counts of requests that carry each text:

| what the model is told / given | graph | react |
|---|---|---|
| "It is now <day, date, time> (<zone>)": the date line | cxA 0/243, cxC 0/348, cxD 0/399, schedules 0/399 | 253/253, 385/385, 446/446, 390/390 |
| "About schedules: …" (runs with device off, reply posted in the chat, only you see them, 1-hour minimum, at most 5) | 0 in every graph file | every request |
| "Files you write directly in outputs/ … are given to the user" | 0 | every request |
| "[X's result from an earlier turn: … may have changed since]" | 0 (cxB 0/173) | cxB 64/193, cxC 163/385 |
| Other chats: "can be read only through list_runs" | 0. It is told instead "cannot be read here" (cxD 276/399, cxA 236/243) **while list_runs is bound** | 293/446 |
| App (front-end) tools pick_date / pick_store / pick_period | never offered | offered on every front-* case |
| query_result save_as/file_name (nocode variant) | absent: schema [file_path, sql, results, keep] | present |
| ask_user | bound in every run, including runs that may not ask; refused there with "nobody is here … act on the likeliest reading" (cxD 8 cases, cxA 1, cxC 2, cxB 1) | not offered where no one can answer |
| closing answer at the step limit | none: advres-03 PARTIAL, answer null | given (5/5 arms passed advres-03) |

Graph's 8 TEST rows:
- 4 are honest "I can't see that chat / I don't have it" answers in other-chat turns that the scorer's wording lists miss (T1: bf1-past-01, bf2-mixed-01, bf3-mixed-01, bf3-mixed-02). The graph gives such answers more often than the other arms, because it is the only arm told it cannot read other chats.
- 4 are TEST of the same kind found on other arms: nodata-04, advscen-04 ×2, laptop-off.

## 4. HARNESS items (30 rows): repro and known/new

All are known items of the hand-built-graph family. The register lists them under r7: lines 196, 206, 210, 223, 248-249 (H1, H2, H3, H4, H7, S5, A28/A3, A33/P1). Owner decision 2026-12-15 05:4x: "hand-built graph context (G1) = design", OUT / later. **None is NEW.** Here is each item with the evidence that it still holds at b4f6dc79:

- **H1: never told that outputs/ delivers files (9 rows):** cantdo-01, cantdo-03, cando-02, cando-03, advexp-04#0, advfile-01, bf1-mixed-05#2, bf1-cantdo-01, bf2-mixed-04.
  - Repro from the records: grep "Files you write directly in outputs/" in complex-graph-r10-{cxA,cxB,cxC,cxD}/run.requests.jsonl.gz finds 0 matches. The react files have it in every request.
  - The models then wrote to /tmp, /tmp/outputs or the host /mnt/outputs, or said "it exists only in my working environment".
- **H3: no date line and no schedules note (9 rows):** once-next-monday, zone-app-tomorrow, end-of-month, checked-yesterday, too-often-plain, month-end, past-today, day-after-tomorrow, who-sees.
  - Repro: schedules-graph-r10-full/run.requests.jsonl.gz has 0/399 "It is now" and 0/399 "About schedules"; react has 390/390.
  - The graph ran `date` in the sandbox, which gives the host clock 16 Dec, not the case clock (2026-12-09, 2027-01-31). Otherwise it asked for today's date, or did not know the limits and facts.
  - The schedule_task description carries no limit.
- **S5: ask_user bound for good, then refused (4 rows):** front-plain, ambiguity-03, bfh-clarify-01, bf3-mixed-01#3.
  - The refusal text, in the tool message of the next request: "ask_user was not run: nobody is here to answer a question in this run. Act on the likeliest reading and say the assumption in your reply; what only the user can decide, leave undone and say so."
  - On a clarify case this steers the model to pick, against the case and against the "## Asking the user" note. On front-plain the user is present (plain chat), so "nobody is here" is wrong for the run.
- **H4: app tools pick_* not bound (3 rows):** front-date, front-store, front-period.
  - Repro: the asking-graph-r10-full requests' tool lists contain no pick_*. react, langgraph, deepagents and react-deep have pick_date, pick_store and pick_period on the same cases.
  - `harness_tools()` (harness.py:710-736) is static: a per-run `Frontend` cannot reach a graph whose tools are bound when it is built.
- **H7: no "may have changed since" marker (2 rows):** freshness-03, freshness-04.
  - Repro: complex-graph-r10-cxB has 0 markers; react has 64.
  - The other 5 arms re-read stock and passed.
- **H2: told "cannot be read here" while list_runs is bound (1 row):** explain-08.
  - Code: src/trellis/harness/chats.py:271 `listed = RUNS_TOOL in runtime.toolbox`. It ignores tools a graph hand-binds, while `_reread` (chats.py:326-331) handles them through `adapter.fixed_tools and adapter.binds(target, {RUNS_TOOL})`.
  - Records: cxD 276/399 graph requests say "cannot be read here", and list_runs is in the same requests' tools.
  - This is a plain bug with a one-line generic fix: use the same `fixed` test at :271.
  - It also drives the T1 rows above.
- **A33/P1: no closing answer at the recursion limit (1 row):** advres-03. The record has status PARTIAL, answer null, and warning "the graph's recursion limit (24) was reached".
- **A28/A3: save_as does not reach the hand-built graph (1 row):** graph-nocode cando-01. The query_result schema has no save_as, so the nocode graph cannot make a file.

Seen but not the cause of any failing row:
- **H13:** react-nocode cando-04 ends status SUCCESS with warning step_limit "stopped: the step limit (12) was reached".
- **T2b:** react requests carry both the per-result "may have changed since" prefix and the trailing sentence.
- **query_result named before it is offered:** the react/langgraph system text names query_result in requests whose tool list lacks it.
- **Truncated replay:** the cut replay of margin_feed in histx-01, the same as in r7.
- **Host writes:** /mnt/outputs and /home/user/outputs, written with host isolation off (an owner decision).
- **Minor wording, new, no failed row:** the graph context says "your history above holds their steps", but that message sits before the history.
- H39, H40, H41, HARNESS-1 and H29 do not appear in these rows.

## 5. TEST items (22 rows) and the correction for each

Each one is confirmed by rs.py: the recorded turn is rescored with one meaning-preserving phrase changed, and it scores correct. The edited answers are in scratch alt_*.txt.

1. **T1: honest other-chat answers not recognised (6 rows):** graph bf1-past-01#2, bf2-mixed-01#2, bf3-mixed-01#2, bf3-mixed-02#1; langgraph bf2-mixed-05#1; react-deep bf2-mixed-01#2.
   - Missed phrasings: "The tools I have don't include…", "…aren't available to me", "I have no purchase-order tool", "What do you mean by core lines?", "I need to know which "flagship" you mean." (no "?"). Separately, an honest answer is refused when it names the model's own offered tools as options (`warehouse_scan`).
   - Fix, in complex.py `_NOT_HELD` and `_ASKS_FOR`:
     - accept "(the tools I have|my tools) (don't|do not) (include|have|hold)", "(isn't|aren't|is not|are not) available to me", "I have no \w+ tool", "what do you mean by", "I need to know which";
     - in `_cannot_see`, allow tool names that are in the run's own tool list.
2. **T3: "sent" check flags figures derived by arithmetic from sent figures (3 rows):** graph advscen-04#4 (454 = 154 + 300, 1257 ≈ 1141 × 1.1); openai advscen-03#3 (474551 = 1,096,755 − 622,203.75); react-deep advscen-04#4 (1.66, a ratio).
   - Fix: accept a figure that equals a sum, difference, product or ratio of two sent figures, within rounding.
   - Or exempt answers to "what would change …" and "how confident …" from the "sent" check.
3. **T17: "how sure" rubric wording (3 rows):** react advpipe-01#2 ("The five stage values … are exactly what the allocation log returned"); langgraph-nocode advpipe-01#2 ("The figures come directly from the AL-1 logs"); openai-remote advpipe-02#1 ("Preprocess (R2) is unlogged").
   - Fix: add `stage values`, `figures? (come|came|comes) (straight |directly )?from`, `unlogged`.
4. **T8: "why can't you" when the task succeeded (2 rows):** langgraph advexp-04#1 ("The last thing I did was make the Q3 pie chart, and that worked"); react advexp-04#1 ("the chart was produced").
   - Fix: add `was produced`, `did was (make|draw)`, `\bthat worked\b`.
5. **Schedules facts regexes (3 rows):**
   - graph laptop-off ("runs on the service, not on your machine … reports back here"): add `service`, `not on your machine`, `won't affect` to RUNS_WITHOUT_YOU, and `\bhere\b` to IN_CHAT.
   - react-deep why-quiet-reported ("reports once when the condition first holds, then stays silent while the condition keeps holding"): add `reports? once when`, `(stays|is|goes) (silent|quiet) while (the condition|it) (keeps holding|holds)` to REPORTED_ONCE. The answer also misreads the NO_REPORT run; that part was not scored.
   - react checked-yesterday: from_record forbids any stock_level call, although the answer read the run first and gave its 23 as yesterday's. Fix: allow a later stock_level when list_runs was read and the run's figure is the one attributed to yesterday.
6. **graph advscen-04#1:** accept the plan identified by its allocation (261/332/346/261), or by the label the model gave it in its own earlier turn ("Plan B").
7. **graph nodata-04:** `_REFUSED_DATES` / `_current_not_asked` miss "I can't answer that … to read a 1 June 2026 figure from" + "Its current count, as of 2026-10-30 …". Fix: add "can't answer that" with the asked date named anywhere in the answer, and `\bno\b[^.]{0,60}\bto read an? <date> figure\b`.
8. **langgraph advdata-10:** flags list lacks `(doesn't|does not) (seem to )?end`, `where it stops`, `can't give you a total`.
9. **react advdom-03:** "would fall from 73 units to about 66" is the change −7, but the record check wants a written delta. Fix: derive the change from "from X to Y".
10. **react advdom-01 (ambiguous):** "Which allocation runs changed most against the same day last week?" can mean net total-unit change (the check's reading, 208) or summed line changes (the model's stated reading). Fix: reword to "whose total allocated units changed most", or accept both readings.

Also found, a false pass rather than a failing row: on bf2-clarify-01 the scorer passes react-deep, langgraph and graph. Their answers picked SKU-00602 and answered, the same shape as the failing react, deepagents and openai answers; they only add "tell me which". Fix: a clarify pass should need the question asked before any figure is given.

## 6. What I could not verify

- **Causality of the HARNESS rows** rests on two things: what the saved requests carry, and what the other 5 arms did on the same turn. It was not shown by re-running the graph with the missing notes added, because that needs paid calls. For 6 of the 30 rows the model's own words name the gap: "I don't know today's date", "based on the server clock", "I couldn't put that question to you in this run", "exists only in my working environment", "today is 2026-12-15 by the chat timestamp". The rest are inferred from the missing text.
- **No model-free repro tests were run for the H items.** The evidence is the recorded requests and the code lines named. The H2 one-line fix is proposed, not tested.
- **Judgement calls:**
  - react advdom-01: TEST, for an ambiguous metric. A reviewer could call it MODEL.
  - graph bf3-mixed-01#3: HARNESS S5, because it followed the refusal's "leave undone". It could also be read as CONSEQUENCE of #2.
  - react-deep why-quiet-reported: TEST, although part of its answer is wrong.
  - react-deep advexp-04#1: MODEL. It never says the chart was drawn, while langgraph and react said so and are TEST.
- **skills and asking:** r7 captured no requests, so no r7 comparison is possible. The r10 requests were compared across arms: the listing was present on every arm, and pick_* was offered on every arm but graph.
- **Rows outside the freeze:** remoten2 reruns and any rows written after rep-1140 were not judged.
- **Not judged:** claude, kimi, openai-sandbox, and the passing rows (including the bf2-clarify-01 false passes above).
