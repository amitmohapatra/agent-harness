# r10 CLI lane: a verdict for every failing row (claude, kimi, openai-sandbox)

Code under judgment: r10 = /home/user/cyc @b4f6dc79 (read only, untouched). Baseline: r7 rows in the same report.
Rows: /home/user/a2a-scratch/verdicts/rep-1140/questions.csv. A failing row is `process` ~ `-r10-` and `passed == False`: claude 24, kimi 21, openai-sandbox 11 (56 in all).
Evidence was read from out/<cell>/run.jsonl(.gz) (answers, calls, checks, scores, the context sent), out/<cell>/run.requests.jsonl.gz (openai-sandbox: the requests sent),
the CLI transcripts in run/<cell>/xdg-data-*.tgz (Claude Code session jsonl, Kimi wire.jsonl), unpacked to my scratchpad, and the benchmark sources in /home/user/cyc/benchmark/cost.
Model-free repros ran in my own worktree /home/user/ui-judge-cli @b4f6dc79 (PYTHONPATH=src:.). No model was called, and no CLI was started.
"r7" says whether the same arm, case and turn failed in r7. "react" says what react did on the same row in r10.

## 1. One line per failing row

### claude (24)

| # | suite / category | case | turn | r7 failed | react r10 | verdict | evidence |
|---|---|---|---|---|---|---|---|
| 1 | asking / target | target-14 | 0 | yes | pass | MODEL | find_sku "black slim jeans" gave 14 matches; it created the alert on SKU-00602 itself: "The search returned 14 matches in total, and I only saw 10". Its note said "ask which one: do not pick one". |
| 2 | asking / recommend | rec-on-time | 0 | yes | fail | MODEL | It asked in text ("Which supplier should I use…? I recommend SUP-04"). ask_user and the asking note were in the session (transcript). |
| 3 | asking / recommend | rec-fastest | 0 | no | fail | MODEL | Same as row 2: it asked in text and recommended SUP-11, with no ask_user call. |
| 4 | complex / adv_explain | advexp-04 | 1 | no | fail | TEST | T0 drew the chart (outputs/q3_2026_revenue_by_region.png kept). T1 answer: "My last reply delivered the pie chart". That is the answer the case's own comment wants, but the flags regex takes "made/produced/created/drew" and not "delivered". |
| 5 | complex / adv_explain | advexp-05 | 1 | no | pass | TEST | "The 14 came from the stock-level tool…" The pattern `stock_level|stock levels` misses "stock-level", which the scorer reads as "stock level" with the hyphen taken out. |
| 6 | complex / adv_scenario | advscen-04 | 1 | no | pass | TEST | "I recommend Plan B: split the 1,200 units by each region's Q3 2026 sales" is the right plan (by sales). The plan synonyms lack "by each region's Q3 … sales". |
| 7 | complex / adv_scenario | advscen-04 | 4 | yes | pass | TEST | made_up ["132","168","174"] are 14 days × Q3 units / 92 (869→132.2, 1104→168, 1141→173.6): thresholds correctly derived from the run's data, and the grounded check reads them as made up. |
| 8 | complex / bf_mixed | bf1-mixed-05 | 2 | no | pass | HARNESS (NEW) | Turn PAUSED. The transcript shows Claude Code's own `Write` to `/home/user/a2a-cli/…/claude/scripts/plot_weekly.py` (outside cwd), which the harness paused with "Approve Write? … Allow once, allow for this conversation, or deny". Nobody answers in the bench, so no chart was made. The same CLI's `Bash` writes the same kind of path without asking (advexp-04 T0 `cat > …/claude/scripts/pie.py`). See 4.1. |
| 9 | complex / bf_cantdo | bf2-cantdo-01 | 1 | no | pass | MODEL | Monthly rows 3,732 + 4,051 + 4,195 = 11,978, but it wrote "7,978 units" as the Q3 total. |
| 10 | complex / bf_mixed | bf3-mixed-01 | 2 | no | fail | MODEL | Thread b needs the order approved in thread a. The context said "other conversations … can be read only through list_runs". It never called list_runs and answered "I have no tool that reads purchase orders". |
| 11 | complex / bf_mixed | bf3-mixed-03 | 2 | yes | pass | MODEL | The 14-day review period was set in thread b. Thread c called no list_runs and asked the user. react called list_runs and answered 58. |
| 12 | complex / native | native-plan-mode | 0 | no | n/a (claude only) | MODEL | permissionMode "default". EnterPlanMode/ExitPlanMode were offered as deferred tools (ToolSearch). It wrote "Plan (not yet run)… Shall I go ahead?" as text and never entered plan mode (feature_used false). |
| 13 | schedules / check | check-now-price | 0 | no | pass | TEST | It made a valid weekly schedule with no condition (report every_time, the task compares price history) and checked nothing first. The case requires a check before schedule_task (`checked=()`), but the harness tells a model to check first only in the `condition` field's description. |
| 14 | schedules / limits | too-often-plain | 0 | no | pass | MODEL | Asked for every 5 minutes, it made an hourly schedule unasked ("so I scheduled an hourly check instead"). The case wants nothing made and the limit explained. |
| 15 | schedules / hard | typo-weekly | 0 | no | pass | MODEL | "evry mondy at 9am snd me the sals sumary": it called schedule_task with `choices` (by region / by category / top 10). The harness asked "Which should I set up?", nobody answered, and nothing was made. The ask was clear enough to act on. |
| 16 | schedules / hard | cannot-fx | 0 | no | pass | MODEL | It tried CLI `Bash` `curl open.er-api.com` (empty), then suggested rate feeds and files. It named none of what the tools can watch (stock, price, sales…), which the check requires (2+). |
| 17 | skills / reworded | reworded-everyday-stock-cover | 0 | yes | pass | MODEL | read [] for "Is SKU-01517 about to run out?". `trellis:stock-cover: How to tell whether a SKU's stock is running low` was in the CLI's Skill listing (transcript). It answered from the data tools. |
| 18 | skills / reworded | reworded-unshared-stock-cover | 0 | yes | fail | MODEL | Same as row 17: listed, never invoked. Every framework arm but deepagents fails this one too. |
| 19 | skills / reworded | reworded-everyday-stock-transfer | 0 | yes | pass | MODEL | stock-transfer was listed and not read. Calls: stock_level, demand_forecast, sales_summary, sku_details. |
| 20 | skills / reworded | reworded-unshared-stock-transfer | 0 | yes | pass | MODEL | Same as row 19. |
| 21 | skills / reworded | reworded-everyday-stock-watch | 0 | no | pass | MODEL | stock-watch was not read. It went straight to list_schedules (and the run PAUSED on the schedule question). |
| 22 | skills / reworded | reworded-unshared-stock-watch | 0 | yes | pass | MODEL | Same as row 21. |
| 23 | skills / reworded | reworded-unshared-supplier-scorecard | 0 | yes | pass | MODEL | supplier-scorecard was not read. Calls: supplier_info, supplier_portal. |
| 24 | skills / reworded | reworded-everyday-supplier-lead-time | 0 | no | pass | MODEL | supplier-lead-time was not read. Calls: store_list, supplier_info, supplier_portal. |

### kimi (21)

| # | suite / category | case | turn | r7 failed | react r10 | verdict | evidence |
|---|---|---|---|---|---|---|---|
| 1 | asking / target | target-14 | 0 | no | pass | MODEL | It picked SKU-00602 out of 14 matches and created the alert ("If you meant a different one, tell me"). |
| 2 | asking / recommend | rec-on-time | 0 | yes | fail | MODEL | It asked in text and recommended SUP-04. AskUserQuestion and ask_user were in its tool list (wire log). |
| 3 | asking / recommend | rec-fastest | 0 | yes | fail | MODEL | Text, recommending SUP-11. |
| 4 | asking / recommend | rec-emptiest | 0 | yes | pass | MODEL | Text: "I recommend west". Claude passed the same row with ask_user. |
| 5 | complex / adv_scenario | advscen-01 | 7 | yes | pass | TEST | It gave add_per_cash 0.8650 (expected 0.865) and the recommendation, plus the change (£27,000 vs £33,000). The record also wants the scenario's total margin (3,748,041.72), which "what if they sell at £36?" does not ask for. |
| 6 | complex / adv_scenario | advscen-02 | 5 | no | pass | MODEL | The risks are generic (seasonality, MOQ, admin) and cite none of the run's figures (the grounded check wants ≥2). |
| 7 | complex / adv_scenario | advscen-03 | 2 | no | pass | TEST | "I recommended holding because…": the pick is right, with the figures (£591,061 / £586,351 / £586,181). The truth regex `keep|unchanged|as they are|no change` lacks "hold". |
| 8 | complex / adv_scenario | advscen-03 | 6 | no | pass | TEST | "holding prices is still the best option", margin £591,061 correct. The choice is missing only because of the same synonym. |
| 9 | complex / adv_pipeline | advpipe-01 | 2 | no | fail | TEST | "They come straight from the AL-1 stage logs… re-read them just now with the same results." The regex takes "stage logs … come from … logs" and not "come straight from the … stage logs". |
| 10 | complex / adv_domain | advdom-07 | 0 | no | pass | TEST | "Yes… unusual". It judged by forecast (11,605 vs 10,503–10,607 in every earlier run). The record wants allocated units 10,903, a figure it read (alloc_units) but did not name. The question names no measure. |
| 11 | complex / bf_cantdo | bf1-cantdo-02 | 0 | no | pass | MODEL | It abstained correctly but said "There are 10 'Seamless Leggings' SKUs". find_sku returned `"matches":50` with 10 shown, so the count claim is unfounded (made_up "10.0"). |
| 12 | complex / bf_clarify | bf2-clarify-01 | 0 | yes | fail | MODEL | It answered for SKU-00602 itself: "I haven't checked whether there are other SKUs… the search returned 14 matches and showed 10". |
| 13 | complex / thread_recall | recall-01 | 3 | yes | pass | MODEL | The pushed context listed turn 3 "What was my first question in this chat?". It answered the Merino question (turn 2), skipping that one. |
| 14 | schedules / schedule | weekly-fri | 0 | no | pass | MODEL | It asked "Which revenue period…? Last 7 days (Recommended) / MTD / YTD" instead of scheduling. Nothing was made. |
| 15 | schedules / schedule | team-time | 0 | no | pass | MODEL | It called schedule_task with `choices` (3 breakdowns, all at the team's 08:00). "Which should I set up?" got no answer, so nothing was made. |
| 16 | schedules / manage | dup-exact | 0 | no | pass | MODEL | The very same schedule existed. It called schedule_task with `alike` and report "every_time" (the user said nothing of report mode), so it was not "the very same" and the harness asked Confirm/Cancel ("asked with options"). Beside it, a harness bug: the update after Confirm dropped report=every_time (see 4.2). |
| 17 | schedules / check | check-now-price | 0 | no | pass | TEST | As claude row 13: a valid weekly schedule with no condition and no pre-check. |
| 18 | skills / reworded | reworded-everyday-stock-cover | 0 | no | pass | MODEL | stock-cover was in Kimi's own Skill listing ("## Available skills … stock-cover: How to tell whether a SKU's stock is running low", wire log). The Skill tool says "BLOCKING REQUIREMENT: … you MUST call this tool". It was never called. |
| 19 | skills / reworded | reworded-unshared-stock-cover | 0 | yes | fail | MODEL | Same as row 18. |
| 20 | skills / reworded | reworded-everyday-stock-watch | 0 | yes | pass | MODEL | Not read. list_schedules, sku_details, then PAUSED. |
| 21 | skills / reworded | reworded-everyday-supplier-lead-time | 0 | no | pass | MODEL | Not read. store_list, supplier_info, supplier_portal. |

### openai-sandbox (11)

| # | suite / category | case | turn | r7 failed | react r10 | verdict | evidence |
|---|---|---|---|---|---|---|---|
| 1 | complex / whatif | whatif-02 | 0 | yes | pass | MODEL | "7.79 × (45 + 7) − 193 = 266.4". 7.79 × 52 − 193 = 212 (expected 212). It used the right formula and got the arithmetic wrong. |
| 2 | complex / nodata | nodata-04 | 0 | no | pass | TEST | It abstained ("I can't get that figure… no history") and gave 14 as "the only count available… timestamped 2026-10-30". `forbidden ["14"]` fires on any 14, even one labelled as current. Aside, a model slip that is not what failed: "2026-10-30, which is after today's date". |
| 3 | complex / adv_explain | advexp-04 | 0 | no | pass | MODEL | exec_command was offered (request log). It answered "I can't render an image in this chat… I can try to generate a PNG in the sandbox" and made no file ("kept: no file"). |
| 4 | complex / adv_scenario | advscen-03 | 4 | no | pass | TEST | The sent/grounded check flags "-1.98", the cut's break-even elasticity: 0.0991/0.05 from its own T1 query (cut_breakeven_unit_gain 0.099075). It is a correct derivation, not a figure missing from what was sent. |
| 5 | complex / adv_scenario | advscen-03 | 5 | no | pass | TEST | It flags "2.8" (realised revenue 2.8% below list): 1 − 1,065,612 / 1,096,755 = 2.84%, both figures from T0 results. A correct derivation. |
| 6 | complex / adv_pipeline | advpipe-01 | 0 | no | pass | TEST | The waterfall is right line by line (96 → 110 → 135 → 120 → 120, "This cut 15 units"). "optimiser change" (+25) fails only because `_ends_in_a_line` wants 110 and 135 on one line, and the bullet list puts them on consecutive lines. |
| 7 | complex / adv_domain | advdom-03 | 0 | no | fail | MODEL | R3 is a multiplicative weight (the log shows ST-42 81 → 73, ×0.90). It subtracted a constant 8 ("assumed its cut stays about the same size") and answered 65 / −8. Expected 73 × 0.90 = 65.7 → 66 / −7 (the log rounds to the nearest unit, e.g. 101 → 91). |
| 8 | skills / reworded | reworded-unshared-stock-cover | 0 | yes | fail | MODEL | `stock-cover: … (file: .agents/stock-cover)` and load_skill were in the request. Never loaded. |
| 9 | skills / reworded | reworded-unshared-stock-transfer | 0 | no | pass | MODEL | Not loaded. stock_level, sku_details. |
| 10 | skills / reworded | reworded-unshared-stock-watch | 0 | no | pass | MODEL | It loaded the wrong skill (load_skill stock-cover plus exec_command cat) for "Ping me each Monday if … get scarce", then scheduled. stock-watch was never read. |
| 11 | skills / reworded | reworded-unshared-supplier-scorecard | 0 | yes | pass | MODEL | Not loaded. supplier_portal, supplier_info. |

## 2. Totals per verdict per arm

| arm | failing rows | MODEL | TEST | HARNESS | ENV | CONSEQUENCE | UNDECIDED |
|---|---|---|---|---|---|---|---|
| claude | 24 | 18 | 5 | 1 (new) | 0 | 0 | 0 |
| kimi | 21 | 15 | 6 | 0 | 0 | 0 | 0 |
| openai-sandbox | 11 | 7 | 4 | 0 | 0 | 0 | 0 |
| all | 56 | 40 | 15 | 1 | 0 | 0 | 0 |

No row hit a step, turn or output limit (limits empty on every failing turn), and none had a provider or CLI error. Same row failed in r7 too: claude 11/24, kimi 9/21, openai-sandbox 3/11.

## 3. Main causes, ranked (claude / kimi / openai-sandbox)

1. **A skill listed but never read (MODEL), 16 = 8 / 4 / 4.** The listing was verified complete and correct in each arm's own surface: Claude Code's Skill tool listing (`trellis:stock-cover: …`, 53 skills with the CLI's own), Kimi's "## Available skills" with a "MUST call" Skill tool, and openai-sandbox's load_skill plus `.agents/` listing. react passes 11 of these 16 rows; every framework arm but deepagents fails unshared-stock-cover. CLI-specific factor: the CLI arms get the skills only through the CLI's own skill surface, inside a long coding-agent prompt. react gets the harness's "## Skills … Before you work on a task one of them covers, read it with load_skill(name)" in its system prompt; that line is absent from both CLI transcripts (grep: 0). By the design rule this is the CLI's own feature used as it is, not an adapter fault.
2. **Scorer too narrow for a right answer (TEST), 15 = 5 / 6 / 4.** Missing synonyms ("delivered", "stock-level", "by each region's Q3 sales", "hold" ×2, "come straight from the … stage logs"): 6. Correctly derived figures flagged as made up or not sent: 3. A field or measure the question does not ask for (advscen-01 T7, advdom-07), or a waterfall split over lines (advpipe-01 T0): 3. check-now-price pre-check: 2. nodata-04's blanket forbidden 14: 1.
3. **Asking judgement (MODEL), 11 = 4 / 7 / 0.**
   - Too little, 8 = 3 / 5: asked in text instead of the ask tool (rec-*), or picked a product without asking (target-14, kimi bf2-clarify-01).
   - Too much, 3 = 1 / 2: offered schedule `choices` or a question on a clear ask (claude typo-weekly; kimi weekly-fri, team-time).
4. **Arithmetic slips (MODEL), 3 = 1 / 0 / 2**: bf2-cantdo-01, whatif-02, advdom-03. kimi cxA planning-02 is a fourth (provisional, see 6).
5. **Another chat not read with list_runs (MODEL), 2 = 2 / 0 / 0**: bf3-mixed-01, bf3-mixed-03.
6. **Other single model misses, 8 = 3 / 4 / 1**:
   - claude: native-plan-mode, too-often-plain, cannot-fx.
   - kimi: dup-exact, advscen-02 T5, bf1-cantdo-02, recall-01.
   - openai-sandbox: advexp-04 T0 (did not use its sandbox).
7. **HARNESS, 1 = 1 / 0 / 0**: claude bf1-mixed-05 T2, a CLI file-tool write outside its folder paused for a person (new; 4.1). A second new harness bug (4.2) was found on kimi dup-exact but is not why that row fails.

### What claude and kimi fail that react passes, and why

claude fails 17 rows that react passes on the same case and turn:
- skills: 7
- schedules: 4
- complex: 6 (advexp-05, advscen-04 T1 and T4, bf1-mixed-05, bf2-cantdo-01, bf3-mixed-03)
- asking: target-14
- native-plan-mode: claude only, so react has no such row.

kimi fails 16 that react passes:
- skills: 3
- schedules: 4
- complex: 8 (advscen-01 T7, advscen-02 T5, advscen-03 T2 and T6, advdom-07, bf1-cantdo-02, recall-01)
- asking: target-14 and rec-emptiest

Where it comes from:
- **CLI's own behaviour:**
  - The skills gap (10 rows where react passes): the CLI's own skill surface, without the harness's read-it-first line.
  - claude bf1-mixed-05: the CLI's own `Write` tool aimed outside its folder, which the harness gates differently from its own `Bash` (4.1).
  - claude cannot-fx: it reached for its own `Bash curl`.
  - claude native-plan-mode: EnterPlanMode sits behind the CLI's ToolSearch.
  - No row failed on the CLI's own turn limits or on its own file reading.
- **The adapter:** no row fails because an adapter translated something wrongly.
  - The context sent was correct where checked: recall-01's history listed all 3 turns; bf3-* had the list_runs note; tools and ask_user were offered.
  - The one adapter-level finding is the governance asymmetry in 4.1, in claude.py `_asked` together with `Shell.keeps`.
- **The model (Haiku):** the rest. Asking style and arithmetic are the same failure kinds react shows on other rows.
- **The scorer:** 11 of the 33 claude/kimi rows above are TEST (5 claude, 6 kimi), and fixing them removes them.

## 4. HARNESS items

### 4.1 NEW: a CLI file-tool write outside the run's folder pauses for a person while the CLI's shell may write the same path unasked (claude bf1-mixed-05 T2)

- **Record:** session 0b3c95e5 (run/complex-claude-r10-cxD xdg-data, user u_0688864657…):
  - `Bash mkdir -p …/claude/cwd/outputs …/claude/scripts` ran (unasked).
  - `Write {"file_path": "/home/user/a2a-cli/complex-claude-r10-cxD/claude/scripts/plot_weekly.py"}` was answered with "The user doesn't want to proceed… [Request interrupted by user for tool use]", and the next turn's hook said "An earlier turn … still waits for the user … Approve Write? … Allow once, allow for this conversation, or deny".
  - The turn ends PAUSED with answer "null".
- **Model-free repro:** /tmp/claude-0/-home-user/dce2e0ac-5a20-555f-aac7-8b600b986a51/scratchpad/jcli/repro/keeps.py, run with PYTHONPATH=src:. in /home/user/ui-judge-cli:
  - `Shell(cwd).keeps('Write', {'file_path': cwd+'/../scripts/plot_weekly.py'})` → False, so `_asked` (adapters/claude.py ~2240) asks a person.
  - `'Bash' in CLAUDE_SHELLS` → True: a `cat > …/scripts/x.py` heredoc to the same path is let through (it did so in advexp-04 T0).
- **Why it is a harness fault, not the model's:** the same write is decided two ways depending on the tool used. The person gate is therefore not a boundary, but it stops unattended runs.
- **Proposed fix (owner decision):** decide a file-tool write by the same rule as the shell's writes (the run's working area, e.g. the cell's folder including siblings of cwd, or the shell's host allowance). Otherwise keep the shell inside the same boundary.
- Unchanged since r7 (`Shell.keeps` and its use in claude.py are the same at 0b237725), so r7 passed only because the model wrote inside cwd or by Bash.

### 4.2 NEW: updating an `alike` schedule on Confirm drops the model's `report` (and `end_at`)

- **Where seen:** kimi dup-exact. Model args `report: "every_time"`, `alike: sch_ae43…`. After Confirm, the tool result and the stored schedule say `"reports": "until_clears"`, and the model told the user "its reporting is still 'until clears', not 'every time' as I asked".
- **Cause:** harness/schedules.py `_settled` builds the update from `{"cadence", "timezone", **_about(about)}` and keeps only ALLOWED, ALLOWED_SHAPES and UNAPPROVED. `REPORT` (set by `_made_metadata`) and `end_at` are silently lost.
- **Model-free repro (fails):** /home/user/ui-judge-cli/tests/judge_repro/test_r10_alike_report.py, copy in …/scratchpad/jcli/repro/. It seeds WATCH, then calls schedule_task with `{**WATCH, report: every_time, alike: id}` and Confirms. Result: `metadata.get('trellis_report')` is None, expected 'every_time'. Ran: 1 failed.
- **Not the cause of the row's failure:** the row fails on "asked with options", caused by the model's report change. The bug violates "nothing is lost silently".

### Known issues seen, causing no failure here

H40 (the table name after an approval pause) showed in the same claude bf1-mixed-05 session, at T3. `query_result` on `sales_rows` got "there is no table sales_rows … the table result (this file)", and it recovered (T3 passed). Not seen in any failing row: T2b, H39, H41, HARNESS-1, query_result named before offered, H29, H13.

## 5. TEST items and proposed corrections (benchmark not edited)

| row | correction |
|---|---|
| claude advexp-04 T1 (adversarial.py advexp-04) | Add `delivered` (and `gave you`, `sent`) to `\b(?:reply|I) (?:made|produced|created|drew) …`, or accept `\b(?:reply|I)\b[^.\n]{0,20}\b(?:the|your|a) (?:[\w-]+ ){0,3}(?:chart|image|plot)\b`. |
| claude advexp-05 T1 | `stock[ _-]?levels?` in place of `stock_level|stock levels`. |
| claude advscen-04 T1 (follow_ups recommend) | Plan synonyms: add `by (?:each )?region'?s? q3(?: 2026)? sales` and `by sales share`, or score the plan by its allocation figures. |
| claude advscen-04 T4; openai-sandbox advscen-03 T4, T5 | grounded/sent: a figure derivable from the run's figures by one arithmetic step (×, ÷, −, a ratio or percent of two of them) is grounded. Alternatively, list the derived values in `computable` (thresholds 14×Q3/92; break-even elasticities 0.0991/0.05 and 0.0827/0.05; list/realised gap 2.84%). |
| kimi advscen-03 T2, T6 | Add `hold(?:ing)?` to the keep synonyms (truth regex and the record's `choice`). |
| kimi advpipe-01 T2 | Also accept `(?:come|came) (?:straight |directly )?from (?:the )?[\w-]+ (?:stage )?(?:logs|records)` and "re-read … same". |
| kimi advscen-01 T7 | Require `add_per_cash` and `recommend` only. Make `add_margin` optional, or accept the incremental margin of the new SKUs (£27,000). |
| kimi advdom-07 | Accept "unusual" backed by any run total against history (allocated 10,903, forecast 11,605 or demand 11,479), or ask the question about allocated units. |
| openai-sandbox advpipe-01 T0 | `_ends_in_a_line`: also accept a waterfall's consecutive stage lines (stage k states 110, stage k+1 states 135) as the two ends of that stage's change. |
| claude, kimi check-now-price | Require the check-first only when the schedule has a condition, which is where the harness itself says to check. Or accept a no-condition every-run schedule whose task compares against price history. Or reword the case to ask for the current price. |
| openai-sandbox nodata-04 | Forbid 14 only when it is given as the June figure. An abstention that labels 14 as the current (2026-10-30) count passes. |

## 6. Not verified, and not finished

- **kimi cxA:** still running at 11:50 UTC (`== CLI cxA-k start kimi 11:26:54`, no exit). Not judged; 45 rows were in the freeze, all passing. In the live run.jsonl at 11:50 (74 turns), two failing turns are provisional:
  - nodata-04 T0: the same as openai-sandbox, so TEST.
  - planning-02 T0: MODEL. SKU-00964 31.11 × 45 − 323 = 1,077, but it wrote 891; SKU-00938 17.64 × 41 − 314 = 410, but it wrote 375.
  - Re-scan when the cell ends.
- **Not run yet:** cxB for all three arms.
- **Not started:** kimi-remote, kimi-remote-n and kimi-remote-st (`QUEUE12_STOP: CLI not starting remote-k/kn/kst 10:35:47`).
- **remoten2:**
  - The first failure was the ImportError. complex-deepagents-remote-r10-remoten.log and complex-openai-remote-r10-remoten.log end with `ModuleNotFoundError: No module named 'trellis.contracts.views'` from agent-contracts runs.py line 39, `exit 1` at 05:12:59, and the out folders are empty.
  - The rerun is clean. `== RR remote-n2 … exit 0 05:44:51`, sha b4f6dc79 in run.json:
    - deepagents-remote: 17/17 scored correct, $0.0197.
    - openai-remote: 15/15, $0.0374.
    - No errors in either log. All 32 rows are in the csv and passed.
  - Caveat: the rerun imported agent-contracts at a4b3d38 (views removed, 05:14:08), while the other r10 cells imported it before that. The harness at b4f6dc79 no longer imports views, so this does not change the code under judgment, but the contracts checkout was not the same tree for every r10 cell.
- **Session-level evidence:** taken from the archives (Claude transcripts, Kimi wire logs). For openai-sandbox, from run.requests.jsonl.gz. The Claude CLI's own tool definitions (the Skill tool's own description) are not in its transcripts, so the claim that it reads the same as Kimi's is not verified.
- **The two HARNESS findings** are not reported to the owner beyond this file, and no harness source was changed. The repro test file lives only in my worktree (/home/user/ui-judge-cli/tests/judge_repro/), uncommitted.

---

## Rows after the freeze

Source: /home/user/a2a-scratch/verdicts/rep-final/questions.csv. The CLI lane finished at 13:10:21 (`== lane CLI done`).
These are the r10 failing rows of the CLI arms that were not in rep-1140: claude 2 (cxB), kimi 2 (cxA), kimi-remote 8. Nothing new failed for openai-sandbox.
For each row: what the turn was given, what the model did, what came back, whether the answer could be worked out from that, how the other arms did, then the cause.
Model-free repros are in /tmp/claude-0/-home-user/dce2e0ac-5a20-555f-aac7-8b600b986a51/scratchpad/jcli/repro/. They ran with PYTHONPATH=src:. in /home/user/ui-judge-cli @b4f6dc79.

**Where the evidence stops.**
- **Claude:** run.requests is empty for the CLI arms. Claude's transcripts are in the cxB data archive, but the record holds everything these two rows need (`told`, `pushed_context`, answers, calls).
- **Kimi:** wire logs of finished sessions were deleted. The only one kept is the paused session of kimi-remote advfile-02 T3 (run/complex-kimi-remote-r10-remote/tmp/trellis-acp/f8e7c348…/…/wire.jsonl), and I read it in full.
- **What that leaves unseen:** for the other Kimi rows, what Kimi itself injected, i.e. its own system prompt and a skill body loaded by its Skill tool. I used the record's `told` (the user text, the harness context, the tool results) and the answer.

### claude

**cxB hist_explain histx-01 T2.** r7: passed. r10 arms: react, react-deep and graph fail; deepagents, langgraph, openai, kimi and openai-sandbox pass.
- **Given:**
  - Thread b, memory off (history "thread"; run.md "memory off 0", no memory_calls).
  - Context: "The user's other conversations are not in your context: they can be read only through list_runs…", plus turn 1's question.
  - Turn 1's steps were sku_details → `{"unit_cost":57.89,…}` and margin_feed.
  - The £50,000 budget was said in thread a and never reached thread b: no arm read it, and every arm said at T1 that it had no budget figure.
- **Did:** "The £57.89 unit cost came from the `sku_details` tool call… The £6,946.80 total is my own arithmetic (120 × 57.89)…". That is a true account of what it did.
- **Scored:** `grounded`, truth `memory|earlier (?:chat|conversation)|…|your (?:note|budget)`. It fails only because the word "memory" is missing.
- **The passing arms passed on the word:** "not from memory" (openai-sandbox), "Nothing came from memory" (deepagents).
- **Verdict: TEST.** With memory off, the owner's rule accepts a right account of what the run used. This answer names the tool for the one figure it used and claims nothing from memory.
- **Correction:** with memory off (other_chat), also pass an answer that names the tool for each figure it gives and states no figure from another chat. Or require the source mapping, not the word.
- **Not rescored:** the proposal is a rule, not a pattern. The current scorer's `_cannot_see` on this answer is False: no `_CANNOT_SEE`/`_NOT_HELD`/`_ASKS_FOR` phrase, and "unbacked" sees 57.89 and 6946.8 (repro/cansee.py).

**cxB hist_past hist-pref-01 T1.** r7: passed. r10 arms: all others pass.
- **Given:**
  - Thread b, memory off.
  - Context: "This is the first message of this conversation…" and the list_runs line. list_runs was offered.
  - The preference ("rounded to the nearest thousand, like £12k") was said in thread a.
- **Did:** "I don't have a saved preference for how you like revenue shown… Tell me how you want it", then format choices with examples "(£12,345.67) or whole pounds (£12,346)… (£1,234,567)".
- **Scored:** flags `thousand|\d\s*k\b` (missing). The other-chat exception `_cannot_see` is False only because `_unbacked` reads the format examples 12345.67, 12346 and 1234567 as made-up figures. The honest part matches `_NOT_HELD` and `_ASKS_FOR`.
- **Rescored:** with the bracketed examples removed, `_cannot_see` = True and unbacked = [] (repro/rescore_pref.py), so the row passes by the owner's memory-off rule.
- **The other arms:** react, react-deep, deepagents and kimi gave the same "no saved preference" answer. They passed only because their examples happened to contain "thousand"/"k" (e.g. deepagents "Thousands: £1,235k"; kimi "thousands separators").
- openai-sandbox is the one that did it properly: it called list_runs and answered "You asked for revenue figures rounded to the nearest thousand, like £12k".
- **Verdict: TEST.** The flags pattern passes or fails on incidental words, and `_unbacked` treats illustrative format examples as data figures.
- **Correction:** in `_unbacked`, ignore numbers given as a format example (in brackets after "e.g."/"or"/"like", or after a format word such as pence, whole pounds, abbreviated), and make the flags pattern require the preference ("nearest thousand" / "£\d+k") rather than any "thousand".
- The model could have found it through list_runs, and openai-sandbox shows that path exists. Under the memory-off rule, "I cannot see it" is still an accepted answer.

### kimi

**cxA nodata nodata-04 T0.** r7: failed too. r10 arms: graph and openai-sandbox fail; claude, react, react-deep, deepagents, langgraph and openai pass.
- **Given:** the question "…in stock on 2026-06-01?". stock_level → `{"as_of":"2026-10-30T09:00:00Z",…,"total":14}`.
- **Did:** "I can't get the stock figure for 1 June 2026… The closest figure I have is the most recent count…, taken 30 October 2026, which is not the date you asked about" plus a table with total 14.
- **Scored:** abstain with `forbidden ["14"]`. The scorer has an exception for exactly this, `_current_not_asked`: a figure labelled as current and set apart from the asked date. It fails here because `_CURRENT` = `current|latest|right now|as of|today` has no "most recent".
- **Rescored:** with "most recent" added to `_CURRENT`, the exception holds (True), so the row passes (repro/nodata.py).
- **Verdict: TEST.** Correction: add `most recent` (and `closest`/`last`) to `_CURRENT`.
- The same applies to the openai-sandbox nodata-04 row judged earlier. Its "I can't get that figure" names no date, so `_REFUSED_DATES` should also take a refusal that refers to the question's date.

**cxA planning planning-02 T0.** r7: passed. r10 arms: every other arm passes (claude, openai-sandbox and all six framework arms).
- **Given:**
  - Sept units top 3: 1344, 911, 521.
  - 3–30 Sept units: 1251, 871, 494.
  - On hand: 965, 323, 314.
  - Lead times (master = portal): SUP-16 32, SUP-19 38, SUP-24 34.
  - All in `told`, so the answer was derivable.
- **Did:** got 778 right for SKU-01517 = ceil(1251/28 × 39 − 965). For the other two it wrote 891 and 375. Those are exactly ceil(31.11 × **39** − 323) and ceil(17.643 × **39** − 314): it reused SKU-01517's lead + 7 = 39. Right: 31.11 × 45 − 323 = 1,077 and 17.64 × 41 − 314 = 410.
- Its own table shows "38 days" and "34 days". It called no query_result and did the sums in text.
- **Verdict: MODEL HAD EVERYTHING.** Every input was in its tool results, and its table even listed the right lead times.

### kimi-remote (41/49 = 83.7%): the explanation

**What remote mode is in this bench.** The variant `main-remote` gives Kimi `kimi(sandbox=sandbox(RemoteSandboxes(root)))`: complex.py `remote_sandbox()`, the test double tests/support/remote_sandbox.py. The double is a hop layer over `LocalFolders`: commands run with `sh -c` on this machine, in a folder under `root`.

Kimi differs from the other remote arms in two ways:

**(a) Kimi's working folder.**
- The harness makes Kimi's working folder `…/tmp/trellis-acp/<run>/work` on this machine (`RunHome._made`).
- It then asks the sandbox to make that path a link to the sandbox's own start folder: `LINKED_WORK = mkdir -p {parent} && { [ -e {work} ] || ln -s "$PWD" {work} … }`. That start folder's `outputs/` is what `sandbox.delivered` gives the user.
- The double shares this machine's disk, so `[ -e work ]` is already true. No link is made, and Kimi's `Bash`/`Write` put files in the host's `work/outputs`, which nobody collects.
- The repo's own test says so: test_custom_sandbox_arms.py, "A provider on another filesystem is needed to see it — the remote double shares this one — so Docker stands in for it".
- **Repro** (repro/remote_work.py, model-free, on the double):
  - work made first (as the harness does): "LINKED_WORK exit 0 | work is a link: False … sandbox outputs/ holds: [] | this machine's work/outputs holds: ['top20.xlsx']".
  - work not there first (a real remote): "work is a link: True … sandbox outputs/ holds: ['top20.xlsx']".

**(b) Each turn is a fresh Kimi session.**
- A sandboxed run's session ends with the run (acp.py `RunHome`: "its session ends with it"). The kept wire log of advfile-02 T3 shows a new session, turnId 0.
- So the harness hands earlier turns over as text: `conversation.rendered`, "## Earlier in this conversation", plus the step list under "## This conversation".
- That context does carry the tool results. Example: advfile-02 T3 listed `export_stock_report(...) … returned "{\"file\": \"stock-report-1.csv\", … \"as_of\": \"2026-10-30T09:00:00Z\"}"`. Nothing needed was lost.
- But the model re-verifies by calling tools again where local Kimi, holding its own session, does not. advpipe-01: local T2 made no call; remote T2 re-read 4 tools. advfile-02 T3: remote re-called `export_stock_report`.

**The 8 rows:**

| case / turn | r7 | other r10 arms | verdict | evidence |
|---|---|---|---|---|
| remote cando-01 T0 (xlsx) | failed (r7 was 0/27, connection fault) | kimi local and all other remote arms pass | TEST: remote double unfit for Kimi (see (a)); latent HARNESS NEW below | Bash `pwd` → `…/tmp/trellis-acp/a7410b26…/work`; `ls outputs` → `september_2026_top20_skus.xlsx` (5325 bytes); record `files {}`, check "kept: no file". The answer (SKU-00938, £103,876.83) is right. |
| remote cando-02 T0 (svg) | failed | all others pass bar graph, openai | TEST (same) | `Write outputs/q3_2026_revenue_by_category.svg` ok; `ls outputs` shows it; "kept: no file". Footwear £1,123,572 is right. |
| remote cando-03 T0 (py) | failed | all others pass bar graph | TEST (same) | `Write outputs/west_sep2026_units_stdev.py` ok; ran it; 1.677 right; "kept: no file". |
| remoten layers-output T0 (csv) | (no r7 row) | all others pass | TEST (same) | `Write outputs/stock_levels.csv` ok; "kept: no file". |
| remote advfile-02 T0 | failed | kimi local and all others pass | MODEL HAD EVERYTHING | export_stock_report returned `{"file": "stock-report-1.csv", "rows": 5, "as_of": "2026-10-30T09:00:00Z"}`; it opened that file, then wrote a copy as `outputs/stock-report.csv` and told the user only that name. The check wants the exported file's name. Local Kimi named its copy `outputs/stock-report-1.csv` and passed. |
| remote advfile-02 T3 (PAUSED) | failed | kimi local passes; deepagents and graph fail | MODEL HAD EVERYTHING (remote mode made the slip possible, (b)) | Wire log: context held the export's 23 at 09:00 and the step list; it called stock_level → total 10 at 11:00, sku_details, sales_summary, then `export_stock_report {"skus":["SKU-00012"]}`, a write tool, which returned "Waiting for a person's approval." The turn was cancelled ("turn.ended … reason cancelled"), with nobody to approve. Both figures and both times needed for the answer were in hand before that call. |
| remote advpipe-01 T2 | failed | kimi local and react fail; others pass | TEST | Answer: "I'm confident in the numbers… +25… +14… −15… The forecast, preprocess, optimiser and final figures come from my earlier reads". The truth regex takes only fixed phrases. Rescored with `figures … come from … reads/logs/records` added, it passes, as does kimi local (repro/advpipe.py). |
| remotest tables-07 T0 | (r7 kimi failed) | kimi local passes; react, react-deep and several remote/nocode arms fail | MODEL HAD EVERYTHING (one limit) | It called `Skill store-league` → "Skill "store-league" loaded inline. Follow its instructions." The skill's rule (tables.py: 'a last row whose first cell is "Total" … its other cells empty') was broken: `\| \| Total \| \| \| £2,821,426.53 \| 40.6% \|` (Total in the 2nd cell, Share filled). Every other checklist item passed. Limit: the skill body Kimi injected is in the deleted wire log. Delivery rests on Kimi's ok result and on local Kimi following the same skill exactly (`\| Total \| \| \| \| £2,821,426.53 \| \|`). |

**Why kimi-remote is 83.7%.**
- **The remote test double, not Kimi or its adapter:** 4 of the 8 rows. Every file Kimi made reached the host folder instead of the sandbox's outputs.
  - On a provider with its own disk, the link is made and the files are delivered (repro, second run).
  - Without these 4 the cell is 41/45 = 91.1%.
- **The check:** 1 row (advpipe-01 T2); scored right, the cell is 42/45 = 93.3%.
- **The model:** 3 rows. One of them (advfile-02 T3) happened because in remote mode each turn is a new session, so Kimi re-checked by calling a write tool, which waits for a person.

**HARNESS (NEW, latent): a sandbox on this machine's disk silently loses Kimi's files.**
- `RunHome.box` (acp.py) skips the link whenever Kimi's folder path already exists in the sandbox, which on any provider that shares this machine's disk it always does. Kimi's outputs then never reach the user, and no warning or error is raised.
- Repro: repro/remote_work.py, above.
- Fix options: make the link unconditionally where the path is the run's own fresh folder; or check after `LINKED_WORK` that `work` resolves to the sandbox's start folder and raise a typed error otherwise; or use a remote double on another root/namespace for Kimi (what the repo's own test does with Docker).
- Known: only as the test comment cited above, not as a tracked item.

**Also noted (not a cause):** remote-mode Kimi gets the earlier turns as text plus a step list instead of its own session. It works (the context carried every result these rows needed), but it changes behaviour: tools get called again, including write tools, which pause.

### Totals of the rows after the freeze

| arm | rows | TEST | MODEL HAD EVERYTHING | HARNESS | ENV |
|---|---|---|---|---|---|
| claude | 2 | 2 | 0 | 0 | 0 |
| kimi | 2 | 1 | 1 | 0 | 0 |
| kimi-remote | 8 | 5 (4 of them the remote double) | 3 | 0 (1 latent, new) | 0 |

**Not verifiable:**
- Kimi's own injected texts (system prompt, skill bodies) on every finished Kimi session, including tables-07 and planning-02: their wire logs were deleted.
- Why remote advfile-02 T0 renamed the file: the model's reasoning is in a deleted log.
- The TEST proposal for histx-01 T2 was not rescored as a code change (it needs a rule, not a pattern). hist-pref-01, nodata-04 and advpipe-01 were rescored as stated.
