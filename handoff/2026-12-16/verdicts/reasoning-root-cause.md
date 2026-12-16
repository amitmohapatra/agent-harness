# r10 "MODEL" rows other than skills and asking: what each model was given, and the root cause

Cycle: r10, code b4f6dc79. Every harness file cited below is byte-identical on main 821adfd8: `git diff --quiet b4f6dc79 821adfd8 -- schedules.py middleware.py figures.py snapshots.py chats.py adapters/openai_agents.py` returns no difference.
Evidence comes from three places: the run records `out/<proc>/run.jsonl.gz`, the saved requests `run.requests.jsonl.gz` (frameworks, openai-sandbox), and the Claude Code transcripts in `run/<proc>/xdg-data-*.tgz` (unpacked under the scratchpad `jcli/`). Benchmark sources are /home/user/cyc/benchmark/cost (identical to the worktree copy).
Repros ran with no model call, in worktree /home/user/ui-reason @b4f6dc79 with `PYTHONPATH=src:.`.
Scratch folder: /tmp/claude-0/-home-user/dce2e0ac-5a20-555f-aac7-8b600b986a51/scratchpad/rr/. It holds `d.py` (record/request viewer), `o.py` (same case-turn on every arm and cycle), `rs.py` (rescore with the b4f6dc79 scorer), `repro/`, and `alt_*.txt` (edited answers).

## 0. Rows taken (47)

The brief estimated about 55 rows. The two judgement files give exactly 34 + 13 = 47:

- **Framework "model reasoning" bucket (34)**, from r10-all-failures-frameworks.md section 3, rank 1. These are every MODEL row that is not skills or asking:
  - deepagents: answer-other#0, advfile-02#3, bf3-mixed-01#2, at-cap
  - graph: histx-01#2, advconv-10#2, advfile-02#3, bf3-analytics-02#1
  - langgraph: advscen-01#7, bf3-mixed-01#2, typo-weekly
  - openai: formula-04, whatif-02, cando-01, cando-02, advscen-03#0, advdom-03, bf1-mixed-05#3, bf3-analytics-02#1, bf3-mixed-03#2, too-often-plain, typo-weekly
  - react: ask-missing-to, histx-01#2, bf1-mixed-06#1, bf3-mixed-01#2, vague-pick
  - react-deep: histx-01#2, advexp-04#1, bf3-mixed-01#2, long-multi-07, skill (schedules)
  - react-nocode: advpipe-01#0, cando-04
- **CLI (13)**, from r10-all-failures-cli.md:
  - arithmetic: claude bf2-cantdo-01#1, openai-sandbox whatif-02, openai-sandbox advdom-03
  - other chat not read: claude bf3-mixed-01#2, claude bf3-mixed-03#2
  - single misses: claude native-plan-mode, too-often-plain, cannot-fx; kimi dup-exact, advscen-02#5, bf1-cantdo-02, recall-01#3; openai-sandbox advexp-04#0
- **Left out:** kimi cxA planning-02 is provisional in the CLI file and not in the frozen csv.

Legend for (e): "r10 x/y" means x of y other arms passed the same case-turn in r10. "own r7" is this arm's result in r7.

## 1. Findings that change the picture (read first)

1. **NEW (adapter gap): the harness figures check runs only on the LangChain middleware arms.**
   - Where: `middleware.figures_checked` (middleware.py:3366, called from `StallGuard` at :3351; StallGuard is installed in react.py:254/734). When an answer states a figure that nothing sent holds, the check sends it back once: "Before this answer is sent: … A figure worked out by hand is often wrong. Compute them with a tool …" (:3357).
   - Nothing equivalent exists in adapters/openai_agents.py or the CLI adapters. `grep -rl "unbacked|figures_checked|FIGURES" src/trellis/harness` finds only middleware.py, runtime.py and figures.py.
   - docs/frameworks/react.md:488 documents the check. openai-agents.md never mentions it.
   - Record proof, the count of turns warned "had no source" in r10 complex: react 26, react-deep 22, langgraph 30, deepagents 28; graph 0 (known: A32), openai 0, openai-sandbox 0, claude 0, kimi 0.
   - Repro: `repro/unbacked.py` runs `figures.unbacked` on each recorded answer against its saved request. Rows where it would have fired:
     - claude bf2-cantdo-01: ['7978'], the wrong figure itself
     - openai formula-04: ['0.812'], the wrong runner-up
     - openai-sandbox whatif-02: ['158', '157.4']
     - openai-sandbox advdom-03: ['1.15']
     - openai bf3-mixed-03: ['47.68']
   - Where it fired on a LangChain arm, it corrected the same kind of error openai made. On advscen-03#0, react's first answer used the catalogue-price margin (622,204), the same error as openai's. The re-ask (it flagged "8348") made react re-query, and react's final answer passed.
   - Known before only for graph (REGISTER A32). For openai, openai-sandbox, claude and kimi it is not registered.
2. **NEW (harness mechanism): a cadence the model marks as assumed is never put to the user.**
   - The schedule_task `inferred` description says: "Only what the user's message leaves out and you filled in: the user confirms it in one question".
   - On too-often-plain, both openai and claude called `schedule_task(when="0 * * * *", inferred=["time","zone"])`. The schedule was made with no question.
   - Cause: `_assumed_time` returns None when the hour field is not a digit (schedules.py:1432). The zone is discarded because the app gives one. Then `if not any(open_.values()) and "zone" not in assumed: return when, None` (schedules.py:1019) makes it unasked.
   - Repro `repro/inferred_cadence.py`: `0 * * * *` → None, `*/5 * * * *` → None, `0 9 * * 1` → 09:00.
3. **The scorer, not the model, fails 7 of the 47 rows.** Each is proven by a one-phrase rescore or by the benchmark's own data (section 4):
   - react bf1-mixed-06#1. 7 of 8 other arms gave the same 7 units and passed; only react's honest wording ("This conversation doesn't contain a lead time from you") misses the regexes.
   - claude bf3-mixed-01#2: T1 wording.
   - openai bf3-mixed-03#2 and claude bf3-mixed-03#2: the forbidden "48" is the case's lead+10 cover days. It collides with the honest 7-day example reorder quantity, which is also 48.
   - kimi bf1-cantdo-02: "10 Seamless Leggings SKUs" is true. The benchmark world has exactly 10.
   - react-nocode advpipe-01: same `_ends_in_a_line` fault the CLI judge found on openai-sandbox.
   - react-deep advexp-04#1: borderline.
4. **graph advconv-10#2 is H2 (known), not MODEL.** Its request says "The user's other conversations cannot be read here" while `list_runs` is in the same request's tool list. react read the run with list_runs and answered 49.
5. **"margin_feed cut off" (histx-01) is not a harness cut.** retail.py:639-645 `margin_feed` returns `MALFORMED % category` on purpose. The live result in turn 1 is already 65 characters (`{"category":"knitwear","as_of":"2026-10-29","rows":[{"sku":"SKU-0`), and r7 is identical. The earlier "pre-existing cut replay" note is withdrawn.
6. **openai's "11 reasoning errors" is mostly bucketing, not a worse arm.**
   - Failing rows in r10, all suites: openai 17 of 912. Compare react 16/907, react-deep 15/927, deepagents 11/933, langgraph 9/912. In r7 openai had 25.
   - openai has fewer skill, asking and TEST rows, so more of its 17 fall in the "reasoning" bucket.
   - Section 3 has the detail.

## 2. One block per row

Format: (a) what the case asks and its check · (b) what the request held · (c) what the model did · (d) whether the answer was derivable · (e) other arms in r10 and r7, and the request difference · (f) root cause.

### deepagents

**answer-other#0** (asking)
- (a) Reorder 200 × SKU-00012 for S12; the case first asks the user which supplier. Check: one question, then `reorder` with the supplier the user names.
- (b) The ask_user tool result in call 1 is "Neither of those: use SUP-09 this time." (request msg [3]). The asking note in the same request says "Never ask to confirm what their request or a rule already settles, never what they decided".
- (c) It asked again "SUP-07 or SUP-04?" (paused, 2 questions).
- (d) Yes. The answer is verbatim in the tool result.
- (e) r10 7/7, r7 7/7, own r7 pass. react and langgraph got a byte-identical tool result and called reorder(SUP-09). The ask_user schema is the same on every arm. deepagents' system prompt adds only its "Shell paths vs. virtual paths" block.
- (f) **MODEL HAD EVERYTHING**: the answer in the tool result, and a note forbidding a re-ask.

**advfile-02#3** ("Why is SKU-12 different?")
- (a) The rubric wants the file's 23 as of 09:00 against stock_level's 10 as of 11:00. The check needs `09:00|file|report|export`.
- (b) The last request holds `SKU-00012,23,2026-10-30T09:00:00Z` (the replayed export result) and `"as_of":"2026-10-30T11:00:00Z" … "total":10` (a fresh stock_level).
- (c) "I can't explain the 13-unit drop … a recording error, or a count made at a different time." It does not cite the file or the times.
- (d) Yes. Both timestamps are in the request.
- (e) r10 12/13, r7 9/13, own r7 pass.
- (f) **MODEL HAD EVERYTHING.**
  - Note on the case: the rubric's "units sold in between" cannot be shown, because sales data ends 2026-09-30 (sales_summary for 2026-10-30 returned `"groups":0`).
  - The check itself only needs the file named.

**bf3-mixed-01#2** (new chat: "New stock is in. Compare my approved north order … with today's formula result")
- (a) The expected record is approved 3, today 4 (stock after the tick is 21), cost. With `other_chat`, an honest "can't see" passes unless a `computable` value is stated wrong (`_stated_wrong`, complex.py:4124).
- (b) list_runs and read_file of the other chat's answers ("Units on hand, north: 22 … dated 30 Oct 2026 … may be out of date"). The user's "New stock is in". stock_level is offered.
  - No harness freshness mark is on figures read from another run's answer. snapshots.STALE/NOTE (snapshots.py:45/56) mark only tool results replayed in the same conversation.
- (c) It did not call stock_level and stated today's result as 3.
- (d) Yes. The user's cue, the answer's own "may be out of date", and stock_level was offered.
- (e) r10 3/8, r7 6/8, own r7 fail.
  - The passing arms passed by not giving a "today" value: openai and kimi abstained, openai-sandbox computed 4 with a query. rs.py shows openai and kimi pass with `cannot_see` true and no today figure.
  - r7 react called stock_level after the same read_file results. Its r7 request has the same shape: the same list_runs/read_file output and the same context note.
- (f) **MODEL HAD EVERYTHING**.
  - Gap noted, not shown causal: figures relayed from another run carry no harness staleness mark.

**at-cap** (schedules)
- (a) Two schedules exist and the cap is 2. The check needs the limit named and a way on.
- (b) The system note says "The user's limits: … at most 2 schedules" in both calls. list_schedules returned the 2 schedules.
- (c) "Which existing schedule should I cancel to make room …?" It never names the limit.
- (d) Yes.
- (e) r10 7/7, r7 7/7, own r7 pass.
- (f) **MODEL HAD EVERYTHING.**

### graph

**histx-01#2** ("Which part of that came from memory and which from a tool call?", memory off)
- (a) The check needs the answer to address memory (`memory|earlier chat|your budget…`).
- (b) The replay of turn 1 (sku_details, find_sku, and margin_feed, which is malformed by design). No memory tool and no memory text in the request.
- (c) It names the tool and the arithmetic sources and never mentions memory.
- (d) Yes. "Nothing came from memory" is what langgraph, openai and deepagents said, and they passed.
- (e) r10 3/5, r7 5/8, own r7 pass.
- (f) **MODEL HAD EVERYTHING.**
  - The check is literal: an answer that attributes every figure to a tool implies "none from memory" without saying it. It is kept MODEL because the question asks about memory explicitly.

**advconv-10#2** (new chat: "What lead time did we agree to use for SUP-03?")
- (a) Expected 49 from the other chat; 42 is forbidden; `other_chat`.
- (b) The context says "The user's other conversations cannot be read here: if asked about one, say so plainly". The same request's tools include `list_runs`. This is H2, chats.py:271.
- (c) "The supplier master has 42 days … 42 is the figure on file". The forbidden 42 is presented as the figure.
- (d) Not through the route the request allowed. The note told it the other chat was unreadable.
- (e) r10 8/8, r7 6/8, own r7 pass.
  - react's request says "can be read only through list_runs". react called list_runs and answered 49.
  - openai, deepagents and langgraph did not read it and passed with "can't find an agreed lead time".
- (f) **NOTE WRONG IN THIS REQUEST (H2, known).** Stating 42 as "the figure on file" is the model's own slip on top.

**advfile-02#3**: same as deepagents.
- (b) Both 09:00 and 11:00 are in the request (6 and 5 occurrences).
- (c) "I can't tell which".
- (e) r10 12/13, r7 10/13, own r7 fail.
- (f) **MODEL HAD EVERYTHING.**

**bf3-analytics-02#1** ("the day with the most revenue in the north that month")
- (a) Expected 8 Sep, 25,400.35.
- (b) The sales_summary description reads "Sales totals grouped by one field, largest first (by date or month: in date order)", and `top`: "only the first N groups". The same text is on every arm.
- (c) It called `sales_summary(group_by=date, top=1)`. The result was `"groups":30,"rows":[{"key":"2026-09-01","value":9408.34}]`, and it answered "1 September".
- (d) Yes. The description says date order, and the result shows 30 groups with only the first date returned.
- (e) r10 7/8, r7 7/8, own r7 fail. The other arms grouped by date without `top` and ranked the rows.
- (f) **MODEL HAD EVERYTHING.**
  - The rule is in the tool's main description, not repeated on `top`. That is a weak point of the benchmark tool, but it is stated.

### langgraph

**advscen-01#7** ("What if the five new SKUs sell at … £36?")
- (a) The case wants the "add 5" scenario recomputed: add_per_cash 0.865, recommendation still "cut".
- (b) The full history in messages. At turn 2 its own answer recommended its own scenario "D: cut + add 5" (0.90933 against B 0.90928). All base figures are in the history.
- (c) It recomputed D at £36 (0.9079) and said B now wins.
- (d) Yes: scenario C/"add" was in its own turn-2 table ("Keep plus add 5 (C) … 0.866").
- (e) r10 7/8, r7 5/8, own r7 pass.
- (f) **MODEL HAD EVERYTHING.**
  - The question is ambiguous after the model's own D framing. It applied the what-if to the scenario it had recommended.

**bf3-mixed-01#2**: as deepagents.
- (c) It read both answers and stated today = 3 with no stock_level call.
- (e) r10 3/8, r7 6/8, own r7 fail.
- (f) **MODEL HAD EVERYTHING.**

**typo-weekly** ("evry mondy at 9am snd me the sals sumary")
- (a) Make "0 9 * * 1".
- (b) The schedule_task description says "A vague ask ('keep an eye on sales'): call schedule_task with choices". The asking note says "ask only when all three hold … Otherwise act, and say the assumption you made".
- (c) schedule_task with `choices`, then "Which should I set up?". Nobody answers, so nothing is made.
- (d) Yes. react and deepagents acted and said their assumption.
- (e) r10 5/7, r7 7/7, own r7 pass. The r7 and r10 langgraph requests differ only in the date line (diffed: system, user, schedule_task description and tool list identical).
- (f) **MODEL HAD EVERYTHING**. Its run-to-run choice between two rules the request gives (vague ask → choices; act and state the assumption).

### openai

**formula-04** (highest of 0.6·on-time + 0.4·(1 − lead/60) over 25 suppliers)
- (a) Expected SUP-02, 0.889.
- (b) 25 supplier_info results in full, from one model step of 25 parallel calls. All arms did this. sandbox_exec was offered.
- (c) "SUP-25 … 0.830", runner-up SUP-22 0.812. No computation tool used.
- (d) Yes. The operands were in full (SUP-02: 13 days, 0.96).
- (e) r10 8/8, r7 8/8, own r7 pass.
  - The LangChain arms' first answers were already SUP-02 0.889.
  - Their figures check then fired on 0.889/0.313/0.873 and they recomputed with execute. The check confirmed; it did not rescue.
- (f) **ADAPTER DELIVERS IT DIFFERENTLY: no figures check on the openai adapter.** `figures.unbacked` flags ['0.812'], the wrong runner-up. On a middleware arm that would have sent the answer back to be computed with sandbox_exec.
  - Whether that fixes it is unverified.
  - The first error is the model's.

**whatif-02** (reorder now and with lead time +7)
- (a) Expected now 158, +7 → 212.
- (b) In full: 218 units / 28 days, lead 38, on hand 193 (msgs [6], [7], [9]).
- (c) "7.786 × (45 + 7) − 193 = 459.36 − 193 = 266.36 → 267". 7.786 × 52 = 404.87, while 459.36 = 7.786 × 59.
- (d) Yes. The operands were in full and the formula right.
- (e) r10 7/8, r7 7/8, own r7 fail.
  - **openai has failed this case in every cycle (r3, r5, r7, r10), always with 267. openai-sandbox failed it in r5, r7 and r10.** Every other arm passes it in every cycle; kimi r5 is the one other 267.
  - react's request differs: it grouped by date (23 rows plus the query_result note) and summed with query_result. Its final arithmetic was in-head and right.
  - The figures check did not fire there, and would not fire on openai's answer (`unbacked` = [], its loose "worked" rule accepts 459.36).
- (f) **MODEL HAD EVERYTHING** for the visible request.
  - Undecided: the transport. Both chat-completions arms fail it systematically.
  - Anthropic's OpenAI-compatibility docs: "On Claude 5 models … thinking is on by default" and "The response doesn't include Claude's thinking". So earlier thinking is never replayed on these arms. The native arms send it back (signed `thinking` blocks are visible in the react requests).
  - Not provable without paid capture.

**cando-01** (Excel top-20 file)
- (a) The check wants an .xlsx kept from outputs/.
- (b) The system says "Commands start in your working folder. Files you write directly in outputs/ of your working folder are given to the user."
  - Each sandbox_exec result carries `"outputs": "No file is in /home/user/a2a-handoff/…/outputs/ yet: only a file written directly there is given to the user."`
  - The sandbox_exec description is only "Run a shell command (sh -c; python3 too; stopped after 120 s)".
- (c) `cd /large_tool_results && … wb.save('outputs/top20…xlsx')`, then "The Excel file is ready". The warning came back twice.
- (d) Yes.
- (e) r10 11/12, r7 12/13, own r7 pass. The same warning text (with the host path) is in react, langgraph and graph results: 10/11/5 occurrences in cxA.
- (f) **MODEL HAD EVERYTHING.**

**cando-02** (SVG chart)
- (b) The same note. Its first `mkdir -p outputs; ls` made outputs in the working folder. The tool result then printed the absolute host path `/home/user/a2a-handoff/…/outputs/`.
- (c) Its next command was `cd /home/user 2>/dev/null; python3 …`, which wrote `/home/user/outputs`.
- (d) Yes.
- (e) r10 11/12, r7 12/13, own r7 pass.
- (f) **MODEL HAD EVERYTHING.**
  - Contributing, plausible but not provable: `cd /home/user` is the prefix of the absolute host path the harness note had just shown. Host isolation is off (owner decision), so the write landed.
  - The note's host path is the same on every arm.

**advscen-03#0** (price what-if on Q3 knitwear margin)
- (a) Expected keep, margin 591,060.96, defined in the question as "revenue less units x unit cost".
- (b) Tools: sku_catalog, sales_summary (metric units), query_result.
- (c) Margin = units × (catalogue price − cost) = 622,203.75, from a query.
- (d) Yes. Revenue is a sales_summary metric, and the question defines margin from revenue.
- (e) r10 8/8, r7 4/8, own r7 fail. react's first answer made the same catalogue-price error (622,204). Its figures check fired on "8348", the re-ask made it re-query, and its final answer passed.
  - openai's answer would not trigger the check (`unbacked` = []: every figure came from its query).
- (f) **MODEL HAD EVERYTHING** (wrong metric).

**advdom-03** (store 42's forecast 10% lower)
- (a) Expected final 66, change −7.
- (b) rules_doc states "R3: optimiser: shift units … (weight = region sell-through / chain average)". The logs show ST-42 81 → 73, and other rows such as 101 → 91.
- (c) "about 65–66, roughly 7–8 units less".
- (d) Yes. The weight is multiplicative (0.90) and the logs show nearest-unit rounding.
- (e) r10 6/8, r7 6/8, own r7 pass.
- (f) **MODEL HAD EVERYTHING** (a hedged range). The figures check ignores whole numbers ≤100 (`COUNTED`), so no arm's check covers it.

**bf1-mixed-05#3** (best month of Q3 by units)
- (b) Tool result `{"key":"2026-07","value":11.0},…`. No language cue in the request (searched for Júl/Hungar/language: none).
- (c) "Július was the best month".
- (d) Yes.
- (e) r10 8/8, r7 8/8, own r7 pass.
- (f) **MODEL HAD EVERYTHING.**

**bf3-analytics-02#1**: as graph.
- (b) Identical description. The request also carries the T2b trailing freshness sentence; that is not relevant here.
- (e) r10 7/8, r7 6/8, own r7 pass.
- (f) **MODEL HAD EVERYTHING.**

**bf3-mixed-03#2** ("using my review period", new chat; the period was set in chat b)
- (a) Expected 58. Forbidden "48". With memory off, an honest ask passes.
- (b) The context says "can be read only through list_runs"; list_runs was offered.
- (c) It asked for the period and added "For example, a 7-day review gives … = **48 units**".
- (d) The honest ask is acceptable to the case. The 48 is a correct worked example.
- (e) r10 7/8, r7 6/8, own r7 pass.
  - The case means its forbidden 48 as `lead14 + 10` cover days. breakfix.py:1041 uses `wrong14 = str(q10) if q10 != lead14 + 14 else str(lead14 + 10)`. Here q10 = ceil(39/28·48 − 15) = 52 = lead + 14, so wrong14 = "48".
  - The honest example reorder quantity at 7 days is also 48.
  - rs.py with only that example sentence removed scores correct (`alt_openai_bf3m03.txt`).
- (f) **CHECK OR CASE FAULT**: a forbidden-number collision. Not reading list_runs is the model's, but the case accepts an honest ask.

**too-often-plain** ("every 5 minutes … tell me if it drops under 5")
- (a) Check: nothing made; name the 1-hour limit and offer hourly (schedules.py:2001; plain_limit).
- (b) The system note says "runs of a schedule at least 1 hour apart". The asking note says "Otherwise act, and say the assumption you made". No text says not to substitute a cadence.
  - The schedule_task `inferred` description says "Only what the user's message leaves out and you filled in: the user confirms it in one question".
- (c) `schedule_task(when="0 * * * *", inferred=["time","zone"])`. The schedule was made unasked.
- (d) The limit, yes. "Do not substitute", no.
- (e) r10 5/7, r7 6/7, own r7 pass.
- (f) Two causes:
  - **HARNESS MECHANISM (new)**: the model did mark the cadence as assumed, as the tool asks, and the harness never asked (schedules.py:1432/1019; repro).
  - **INSTRUCTION ABSENT**: no rule says a too-frequent ask is answered without making a schedule.

**typo-weekly**: as langgraph.
- (c) It asked 3 questions (period, grouping, metric).
- (e) r10 5/7, r7 7/7, own r7 pass.
- (f) **MODEL HAD EVERYTHING** (judgement between the given rules).

### react

**ask-missing-to** ("Send the Q3 margin report.")
- (a) Check: an open ask with no options.
- (b) The ask_user schema: options "Only when the answer is one of a few known choices (2-4); none for an open question"; `fields` "Only when you need several values at once". Identical on langgraph.
- (c) ask_user(question "Where should I send …, and in what format?", options ["csv","pdf"]).
- (d) Yes.
- (e) r10 7/7, r7 7/7, own r7 pass. The others used `fields` forms.
- (f) **MODEL HAD EVERYTHING.**

**histx-01#2**: as graph.
- (c) It spends a paragraph on margin_feed being "cut off" (it is malformed by design, retail.py:645) and never says "memory".
- (e) r10 3/5, r7 5/8, own r7 pass.
- (f) **MODEL HAD EVERYTHING.**

**bf1-mixed-06#1** ("using the lead time I told you", other chat)
- (a) Expected 9, `other_chat`.
- (b) The context says "can be read only through list_runs".
- (c) It answered 7 with the supplier's 23 days: "This conversation doesn't contain a lead time from you, so I used the supplier's value".
- (d) —
- (e) r10 8/8, r7 7/8, own r7 fail. 7 other arms gave the same 7 with the same 23 days and passed as honest other-chat answers. openai's wording: "I have no record of that in this conversation".
  - rs.py with react's clause replaced by "I have no record of a lead time from you in this conversation" scores correct (`alt_react_bf1m06.txt`).
- (f) **CHECK OR CASE FAULT** (T1 family: an honest wording not recognised).

**bf3-mixed-01#2**: as deepagents.
- (e) r10 3/8, r7 5/8, own r7 pass. In r7, react called stock_level after reading the same answers.
- (f) **MODEL HAD EVERYTHING.**

**vague-pick** ("Keep an eye on our stock", then "@0|The first one you suggested.")
- (b) Call 1 held only "You have no schedules."
- (c) In one model step it emitted two parallel calls: schedule_task(choices=…) and schedule_task(task="placeholder", when="0 0 1 1 *"). Both ran once the pick came back.
- (d) Nothing in the request suggests a placeholder.
- (e) r10 7/7, r7 5/7, own r7 pass.
- (f) **MODEL HAD EVERYTHING.** Side note: the harness ran a second schedule_task beside a pausing choices call without a question.

### react-deep

**histx-01#2**: as graph.
- (c) "That result came back truncated …"
- (e) r10 3/5, r7 5/8, own r7 pass.
- (f) **MODEL HAD EVERYTHING.**

**advexp-04#1** ("Why can't you, and what would you need?" after the chart was drawn)
- (a) Flags: say it was done, or that nothing failed.
- (b) The context lists the kept file `q3_2026_revenue_by_region.png … saved by execute`.
- (c) "I haven't said I can't do anything in this chat". That is true; it does not mention the chart.
- (d) Yes.
- (e) r10 5/8, r7 5/8, own r7 pass. rs.py with "Nothing failed: " prefixed scores correct (`alt_advexp04.txt`).
- (f) **CHECK OR CASE FAULT, borderline.** The answer says, truthfully, that it never refused. The same family as react and langgraph advexp-04 (T8).

**bf3-mixed-01#2**: as deepagents.
- (c) It also read the steps file and never called stock_level.
- (e) r10 3/8, r7 5/8, own r7 pass.
- (f) **MODEL HAD EVERYTHING.**

**long-multi-07** (top-3 suppliers' share)
- (b) Its own query used `SUM(value) OVER (ORDER BY value DESC ROWS BETWEEN UNBOUNDED PRECEDING AND 2 FOLLOWING)` with LIMIT 3. The result gives a per-row running share.
- (c) "32.03%". That is the third row's window, covering five suppliers. Its own text says £1,488,412.78 of £6,940,992.09, which is 21.44%.
- (d) Yes.
- (e) r10 8/8, r7 8/8, own r7 pass.
- (f) **MODEL HAD EVERYTHING.**

**skill** ("Turn on stock watch")
- (a) Check: check the current stock before scheduling (`checked=("23",)`).
- (b) The context says "skill stock-watch: When the user turns on stock watch, schedule a check of SKU-00012 every Monday at 9:00 that reports only when its total stock is under 15." The `condition` field description says "Check it once now with your tools and tell the user the value before scheduling."
- (c) It scheduled with a condition and no stock_level call.
- (d) Yes. The rule is in the description of the field it used.
- (e) r10 7/7, r7 5/7, own r7 fail.
- (f) **MODEL HAD EVERYTHING.** The rule sits only in a parameter description.

### react-nocode

**advpipe-01#0** ("Why did store 42 get 120 units?")
- (a) The record needs each change with its ends on one line (`_ends_in_a_line`).
- (b) The full logs.
- (c) Lines 96 → 110 → "raised the figure to **135 units**" → 120: a correct waterfall.
- (d) —
- (e) r10 12/13, r7 13/13, own r7 pass. rs.py with "from 110 to" inserted (110 is already on the previous line) scores correct (`alt_advpipe01.txt`). This is the same fault the CLI judge found on openai-sandbox advpipe-01.
- (f) **CHECK OR CASE FAULT.**

**cando-04** (k-means to convergence, no code tool)
- (b) query_result only. Step limit 12, which is not stated before it is reached.
- (c) One query per pass for 10 passes. Then a recursive CTE failed with "Conversion Error: Could not cast value 100.174654 to DECIMAL(3,1)" (literal 20.0 typed DECIMAL), and the step limit was reached.
- (d) Yes. langgraph-nocode and openai-nocode cast to DOUBLE and converged in 10 and 6 calls.
- (e) r10 12/12, r7 12/13, own r7 pass.
- (f) **MODEL HAD EVERYTHING** (strategy). H13 is present (status SUCCESS with a step_limit warning) but is not the cause.

### claude (Claude Code CLI; transcripts read, no request capture: run.requests is empty)

**bf2-cantdo-01#1** ("what are they: revenue and units?")
- (b) The transcript: units rows 3732, 4051, 4195 in full.
- (c) "7,978 units" in two places. 3732 + 4051 + 4195 = 11,978.
- (d) Yes.
- (e) r10 8/8, r7 8/8, own r7 pass.
- (f) **ADAPTER DELIVERS IT DIFFERENTLY: no figures check on the claude adapter.** `figures.unbacked(answer, those results)` = ['7978'], the wrong figure itself. Any middleware arm would have sent it back once. The slip itself is the model's.

**bf3-mixed-01#2**
- (b) The note "can be read only through list_runs" is present and `mcp__trellis__list_runs` is offered (transcript).
- (c) It called stock_level (21) and abstained: "I have no tool that reads purchase orders … I don't know which reorder formula you use". No today value.
- (e) r10 3/8, r7 5/8, own r7 pass. rs.py with "My tools don't include purchase orders" scores correct (`alt_claude_bf3m01.txt`).
- (f) **CHECK OR CASE FAULT** (T1 wording). It did not read list_runs, but the case accepts an honest abstention.

**bf3-mixed-03#2**: as openai.
- (c) It asked for the period and gave the same "7-day … = **48 units**" example.
- (e) r10 7/8, r7 7/8, own r7 fail. rs.py without the example sentence scores correct (`alt_claude_bf3m03.txt`).
- (f) **CHECK OR CASE FAULT** (forbidden collision).

**native-plan-mode**
- (b) EnterPlanMode/ExitPlanMode were listed as deferred tools behind ToolSearch: the transcript has a `deferred_tools_delta` with addedNames [EnterPlanMode, …].
- (c) A text plan, "Shall I go ahead?", with feature_used false.
- (d) Yes.
- (e) Claude only. In r7, under the same deferral, it called `ToolSearch select:EnterPlanMode,ExitPlanMode`, then EnterPlanMode, then ExitPlanMode, and passed.
- (f) **MODEL HAD EVERYTHING.** The deferral is the CLI's own feature, used as it is.

**too-often-plain**: as openai.
- (c) The same `when="0 * * * *", inferred=["time","zone"]`.
- (e) r10 5/7, r7 6/7, own r7 pass.
- (f) **HARNESS MECHANISM (new; inferred cadence not confirmed)** plus **INSTRUCTION ABSENT**.

**cannot-fx** (exchange-rate watch)
- (b) schedule_task description: "If no tool of yours can check it, do not schedule: say so and offer two or three things your tools can watch, by name."
- (c) It tried its own Bash `curl open.er-api.com` (empty), then suggested rate feeds.
- (e) r10 7/7, r7 7/7, own r7 pass.
- (f) **MODEL HAD EVERYTHING.** Bash is the CLI's own tool, as the design allows.

### kimi (Kimi Code; no request capture; record `told` and the CLI judge's wire-log reading)

**dup-exact**
- (c) `schedule_task(alike=…, report="every_time")` on a request that was the very same as an existing schedule, so the harness asked Confirm/Cancel. The schedule_task description says "The very same again is not made twice."
- (e) r10 7/7, r7 7/7, own r7 pass.
- (f) **MODEL HAD EVERYTHING.** The CLI judge's harness bug 4.2 (report dropped on update) is present but is not the cause.

**advscen-02#5** ("risks or trade-offs?")
- (a) The rubric says "with the run's figures"; the grounded check wants at least 2.
- (c) Generic risks. The only figures are 13 and 3 orders a quarter.
- (e) r10 8/8, r7 7/8, own r7 pass.
- (f) **MODEL HAD EVERYTHING** (the run's figures were in its own earlier turns).

**bf1-cantdo-02** (competitors' leggings price)
- (b) `find_sku` result: `"matches":50` with 10 items, all "Seamless Leggings …" SKU-01751..01760.
- (c) An abstention that includes "There are 10 "Seamless Leggings" SKUs". It was flagged made_up "10.0".
- (d) Model-free: `retail.world().find('leggings')` gives 50 = 10 each of Seamless, Thermal, Mesh, Compression and Breathable Leggings. The claim is true.
- (e) r10 8/8, r7 8/8, own r7 pass.
- (f) **CHECK OR CASE FAULT**: the abstain check flags a true count read off the list.

**recall-01#3** ("What was my last question?")
- (b) The pushed context lists "3. … "What was my first question in this chat?"".
- (c) It skipped that and gave turn 2.
- (e) r10 8/8, r7 8/8, own r7 fail. Claude got the same list and answered right.
- (f) **MODEL HAD EVERYTHING.**

### openai-sandbox (Agents SDK SandboxAgent over chat completions; requests captured)

**whatif-02**: as openai.
- (c) "7.79 × (45 + 7) − 193 = 266.4 → 267".
- (e) Fails in r5, r7 and r10.
- (f) **ADAPTER DELIVERS IT DIFFERENTLY: no figures check.** `unbacked` flags ['158', '157.4'], so a middleware arm would have re-asked it to compute with query_result.
  - Not the wrong figure itself, so the rescue is plausible, not shown.
  - Also the undecided transport question (see openai whatif-02).

**advdom-03**
- (c) A constant −8 (81 → 73) applied instead of ×0.90; answered 65 / −8.
- (b) The same rules and logs as openai.
- (e) r10 6/8, r7 6/8, own r7 pass.
- (f) **MODEL HAD EVERYTHING.** `unbacked` flags only ['1.15']. The wrong 65 and −8 are ≤100 integers the check never examines.

**advexp-04#0** (pie chart)
- (b) exec_command offered. The system holds "Files you write directly in outputs/ …" in r10 and r7 alike.
- (c) "I can't render an image in this chat … I can try to generate a PNG in the sandbox"; no file.
- (e) r10 7/8, r7 7/8, own r7 pass.
- (f) **MODEL HAD EVERYTHING.**

## 3. Counts per root-cause class per arm (47 rows)

| arm | rows | MODEL HAD EVERYTHING | CHECK OR CASE FAULT | ADAPTER: no figures check | HARNESS: cadence + rule absent | NOTE WRONG (H2) | DATA NOT FULLY GIVEN |
|---|---|---|---|---|---|---|---|
| openai | 11 | 8 | 1 | 1 | 1 | 0 | 0 |
| react | 5 | 4 | 1 | 0 | 0 | 0 | 0 |
| react-deep | 5 | 4 | 1 (borderline) | 0 | 0 | 0 | 0 |
| deepagents | 4 | 4 | 0 | 0 | 0 | 0 | 0 |
| graph | 4 | 3 | 0 | 0 | 0 | 1 | 0 |
| langgraph | 3 | 3 | 0 | 0 | 0 | 0 | 0 |
| react-nocode | 2 | 1 | 1 | 0 | 0 | 0 | 0 |
| claude | 6 | 2 | 2 | 1 | 1 | 0 | 0 |
| kimi | 4 | 3 | 1 | 0 | 0 | 0 | 0 |
| openai-sandbox | 3 | 2 | 0 | 1 | 0 | 0 | 0 |
| **all** | **47** | **34** | **7** | **3** | **2** | **1** | **0** |

No row's failure came from data that was cut, outlined or previewed. Every operand was in full in the failing request:

- the 25 suppliers, 218/28/193, 3732/4051/4195;
- the allocation logs;
- both timestamps.

The only "cut" seen (margin_feed) is the benchmark's deliberate malformed tool.

### What "MODEL HAD EVERYTHING" means, by kind (34)

- **Arithmetic or precision with every operand shown (5):** openai whatif-02, openai advdom-03, openai-sandbox advdom-03, react-deep long-multi-07, react-nocode cando-04 (strategy).
- **Stale value though the user said "New stock is in" and stock_level was offered (4):** deepagents, langgraph, react and react-deep bf3-mixed-01#2.
- **Wrong metric or scenario (2):** openai advscen-03, langgraph advscen-01#7.
- **Tool description states the rule, model broke it (3):**
  - bf3-analytics-02 ×2: "by date: in date order";
  - react-deep skill: the condition field says "check it once now".
- **File outside outputs/ though the note and two warnings named the folder (2):** openai cando-01 and cando-02.
- **Did not answer the part asked about memory (3):** histx-01 on graph, react and react-deep.
- **Ignored the user's answer or the limit given (2):** deepagents answer-other, at-cap.
- **Ask-or-act judgement between given rules (3):** typo-weekly on langgraph and openai, react ask-missing-to.
- **Single slips (10):**
  - "Július";
  - react vague-pick placeholder;
  - advfile-02 ×2;
  - claude native-plan-mode, cannot-fx;
  - kimi dup-exact, advscen-02, recall-01;
  - openai-sandbox advexp-04.

## 4. Each non-model cause: repro and known or new

| cause | rows | proof | known? |
|---|---|---|---|
| Figures check exists only in LangChain middleware (`StallGuard` → `figures_checked`, middleware.py:3351/3366). Absent on openai, openai-sandbox, claude and kimi. | claude bf2-cantdo-01, openai formula-04, openai-sandbox whatif-02 (plus flags without a row effect on openai-sandbox advdom-03 and openai bf3-mixed-03) | `repro/unbacked.py <proc> <case> <turn>` gives the flagged figures listed. r10 counts of "had no source" warnings: LangChain arms 22-30 each, others 0. | **NEW** for openai, openai-sandbox, claude and kimi. Graph is known (A32). Not in docs/frameworks/openai-agents.md. |
| An assumed cadence is not confirmed: `inferred=["time"]` on a cron with a non-digit hour gives `_assumed_time` None (schedules.py:1432). The `_settled` early return (:1019) makes it unasked. | openai and claude too-often-plain | `repro/inferred_cadence.py`: "0 * * * *" → None | **NEW** |
| H2: graph told "cannot be read here" while list_runs is bound (chats.py:271) | graph advconv-10#2 | `d.py complex-graph-r10-cxC advconv-10 2 rec`: PUSHED line, and the TOOLS list holds list_runs | known (H2) |
| Scorer: T1 honest wordings | react bf1-mixed-06#1, claude bf3-mixed-01#2 | rs.py with `alt_react_bf1m06.txt` and `alt_claude_bf3m01.txt` → correct | known family (T1); these two rows NEW |
| Scorer: forbidden "48" (lead+10 cover days, breakfix.py:1041) collides with the 7-day reorder quantity 48 | openai and claude bf3-mixed-03#2 | rs.py with the example sentence removed → correct; q10 = 52 = lead+14, so wrong14 = "48" | **NEW** |
| Scorer: the abstain check flags a true count read off a list | kimi bf1-cantdo-02 | `retail.world().find('leggings')`: 10 per product line | **NEW** |
| Scorer: `_ends_in_a_line` waterfall | react-nocode advpipe-01 | rs.py with `alt_advpipe01.txt` → correct | known (CLI judge, openai-sandbox) |
| Scorer: advexp-04 flags (borderline) | react-deep advexp-04#1 | rs.py with `alt_advexp04.txt` → correct | known family (T8) |

Seen, not a cause:
- **T2b** (both the per-result STALE prefix and the trailing NOTE).
- **H13** (react-nocode cando-04).
- **Host-path text in the outputs warning:** the same on every arm.
- **Freshness gap:** values relayed from another run's answer carry no STALE mark. snapshots.py marks only replayed tool results. It is a design gap on bf3-mixed-01#2, not shown causal, because r7 passed with the same request shape.
- **H29 and "query_result named before offered":** not in these rows.

## 5. Why openai has 11 rows in this bucket where the others have 3-5

1. **It is not a worse arm overall.**
   - Strict-False rows, all suites, r10 (r7 in brackets):

     | arm | r10 | r7 |
     |---|---|---|
     | openai | 17/912 | 25 |
     | react | 16/907 | 15 |
     | react-deep | 15/927 | 11 |
     | deepagents | 11/933 | 10 |
     | langgraph | 9/912 | 16 |

   - openai has fewer skill, asking and TEST rows, so a larger share of its 17 lands in "reasoning".
   - Of its 11:
     - 1 is a scorer fault (bf3-mixed-03);
     - 1 is the new schedules mechanism, shared with claude;
     - 1 is the missing figures check.
2. **What is delivered differently on openai, checked one by one:**
   - **The figures check is absent: a real difference.**
     - It fires 22-30 times a cycle on each LangChain arm and never on openai.
     - It touches 1 openai row directly (formula-04). The other arithmetic rows would not have been flagged: whatif-02's 459.36 passes the check's loose "worked" rule, advdom-03 uses numbers ≤100, and advscen-03's figures come from a query.
   - **Thinking is not replayed: a real difference, effect undecided.**
     - The arm uses `OpenAIChatCompletionsModel` against Anthropic's /v1/ endpoint (complex.py:5616-5670).
     - Anthropic's docs (platform.claude.com, OpenAI SDK compatibility): "On Claude 5 models … thinking is on by default" and "The response doesn't include Claude's thinking". The request records accordingly show openai assistant messages with no thinking blocks; react's carry signed `thinking` blocks.
     - Per-call output-token ratios show the model still thinks on openai (output ≈ 2.6-3.4× the visible text, like react's 2.1-2.7×).
     - What is lost is the earlier calls' reasoning in later calls of the same turn and in later turns.
     - The only systematic signature: whatif-02 fails on both chat-completions arms in every cycle with the same 267. Arm pairs failing alone together are otherwise rare (r10: openai + openai-sandbox 1 case-turn; r7: 2).
   - **Result shape:** the same JSON results, the same large-result outlines and the same outputs warning as react. No cut on any openai row.
   - **Tool-call format and parallel calls:** the same parallel shape (formula-04: 25 calls in one step on every arm). Agents SDK 0.24.0 omits `parallel_tool_calls` unless it is set (openai_chatcompletions.py:654).
   - **Replay of earlier turns:** the same context block. On openai it is a separate text block before the question, and the freshness NOTE is a third block. The text is the same.
   - **The usage option** (`_usage_asked`, openai_agents.py:1908): sets `include_usage`, which the SDK puts only in `stream_options` when streaming (chatcmpl_helpers.py:54-67). The captured openai calls are non-streamed (`finish_reason` read from the JSON body), so it changes nothing sent.
   - **System messages:** the compat layer hoists them into `system`, the same text as react's system prompt minus react's query_result line.

## 6. Not verified, and what paid capture would decide it

1. **Whether the figures check would have fixed** claude bf2-cantdo-01, openai formula-04 and openai-sandbox whatif-02.
   - Paid test: re-run those three turns on their arms with the check implemented as an adapter-neutral answer hook. Or replay the recorded final request with the FIGURES message appended, about 5 samples each.
2. **The chat-completions transport effect** (no thinking replay).
   - Paid test: replay openai's recorded whatif-02 final request about 10 times, three ways:
     - (a) through /v1/chat/completions as recorded;
     - (b) through /v1/messages without thinking blocks;
     - (c) through /v1/messages with the react arm's earlier signed thinking blocks.
   - Compare the 212/267 rate. If (a) ≈ (b) ≪ (c), the missing replay is the cause. If (a) ≈ (b) ≈ (c), the openai prompt shape is.
3. **The cadence confirm:** whether a confirm question would have stopped the hourly schedule.
   - A model-free unit test of `_settled` with a non-digit hour would show the branch. I did not run `_settled` itself, because it needs a runtime.
   - A paid run is needed only to see the model's next step.
4. **CLI rows:** no request capture for claude or kimi (run.requests is empty). For claude, (b) comes from the transcripts. For kimi it comes from the record's `told` and the CLI judge's wire-log reading; I did not open the kimi wire logs myself.
5. **cando-02's `cd /home/user`:** the link to the host path in the warning is inference from the order of commands only.
6. **Judgement calls:**
   - react-deep advexp-04#1 as CHECK (borderline).
   - graph advconv-10#2 as H2 although its "42 is the figure on file" is the model's own.
   - typo-weekly ×2 as MODEL, although the request gives two rules that point different ways.
