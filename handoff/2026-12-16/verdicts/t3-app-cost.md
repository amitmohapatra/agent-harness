# App scenario, first paid run (main 66476b4c): why every cell hit the 1 USD cap

**Sources.**
- The 18 stopped cells, copied before anything else to `/home/user/a2a-scratch/uitest/out/t3-app-saved/`: react,
  react-deep, middleware and langgraph × none, host, sandbox, remote, plus 3 budget cells. langgraph remote has no files.
- Model-free scripted runs on `/home/user/ui-ver`, updated to origin/main **821adfd8**. Each run saves every request a
  scripted model received (`repro_app_requests10.py`). Outputs are in `/home/user/a2a-scratch/uitest/out/t10-app/`.

No model was called and no key was read.

**Tags.** **[ran]** = verified by running something here. **[read]** = read from a file.

**Two kinds of request.**
- **Scripted requests (CW).** These use `CW=1000000`: every ReAct is given Haiku's real context window (1,000,000 tokens,
  the `claude-haiku-5-5` LangChain profile). The paid run knows that window. Without it, the scripted harness replays
  earlier turns differently, so the CW dumps are the paid-like ones.
- **Tokens.** No tokenizer was reachable from here (the proxy refused tiktoken's file). Token counts are estimates by the
  calibration in §2.

## 1. Where the input tokens go

Request composition [ran]: scripted react host (CW), request 31, the first request of turn t6 in thread `t-app`. The paid
react host cell was capped in turn t6.

| component | characters | ≈ tokens | resent in |
|---|---|---|---|
| **Click-turn answers: each calls-route click's whole tool result, replayed as an assistant message.** 5 of them: list_stores_of R06, list_styles_of R06-S03, list_stores_of R09 after t1; list_stores_of and list_styles_of R09 after t5 | **316,353** | **≈ 310k** ('x' padding) | every later request of t-app (10 from here) |
| Tool results inline below the keep limit: list_styles_of ×2 (t1 and t3, 63.5k each), list_stores_of (63k), list_regions (19.5k) | 209,830 | ≈ 205k | every later request of t-app |
| replen_candidates (kept: stub and preview) ×2 | 23,812 | ≈ 7k | same |
| Other small results and stubs | 40,384 | ≈ 12k | same |
| Tool schemas (ask_ui, render_ui and 30+ tools) | 28,920 | ≈ 8k | every request |
| Earlier-turns note and context block | 6,969 | ≈ 2k | each later turn |
| render_ui arguments, **as the model wrote them**: 12 data references, not the filled rows | 5,645 | ≈ 1.6k | same |
| Assistant text, other arguments, system text, the user's words | ≈ 10,800 | ≈ 3k | same |
| **Total** | **642,782** | **≈ 550k** | |

The same request on **middleware host** [ran] is 309,518 characters. It has no click answers. Its inline 63k results
(list_styles_of ×2, list_stores_of, list_regions) total 210k, and replen_candidates' stub 35.6k.

**Per turn (react host, CW) [ran]** — characters per request:

| turn | characters per request |
|---|---|
| t1 | 28.6k → 211k |
| t2 (after 3 clicks and the 5 notes/order/refresh clicks) | 420k |
| t3 | 426k–490k |
| t4 | 491k |
| t5 | 491k–509k |
| t6 | 643k–660k |

Turns e1, e2, m1–m4 and b1 run in their own threads and stay at 32k–68k, except b1 (t-tabs), which reaches 168k
because it calls list_stores_of and list_styles_of again.

**Answers to the specific questions:**
- **Are render_ui's arguments kept in the conversation as written, or as filled rows?** As written, with the data
  reference [ran]. Every scripted arm (react, react-deep, middleware, langgraph) keeps 1–6k characters of render_ui
  arguments carrying `trellis/rows` references. The filled rows (76,697 characters in the paid react host t1 call; 138,475
  in middleware host) go to the front end only. Paid Haiku wrote 1.6–2k characters of arguments itself (`render_ui` args
  minus the bound pointers' filled data, in every paid page) [read]. **Not a fault.**
- **How many 40–80k results sit below the 80,000-character keep limit and are resent?** Turn t1 fetches list_stores_of
  (63,155), list_styles_of (63,434) and list_regions (19,421). The model's own t3 pick adds list_styles_of (63,438). All
  four stay inline and are resent with every later request of the conversation: 10–50 requests a cell. Each is also
  saved as a file ("The whole result is also the file /large_tool_results/…").
- **What makes them so expensive:** each is 40 rows × `"detail": "x" * 1500` (`app.py:43` `PAD`). Runs of 'x' cost about
  one token per character (§2), so each list is about 60k tokens. One list is more than half of Haiku's 100,000-token
  long-prompt threshold.
- **Kept-result stubs** (replen_candidates, big_candidates, the analyst's) are 11–36k characters with their previews. They
  are ordinary.
- **The earlier-turns note** is 3–7k characters. It is ordinary.

## 2. Is 277k tokens per call consistent? What `calls` counts

**What `calls` counts [read].** All four arms are LangChain-metered (`benchmark/cost/run.py`: `LANGCHAIN_ADAPTERS`
includes react and langgraph; `e2e.CX_ARM` maps middleware to langgraph). `usage.calls` is one per
`on_llm_end`/`on_llm_error`, which is **one per model request**, the sub-agent's included. It counts only inside the
runner's `metered` blocks: every turn and click. Clicks make no model call. `input_tokens` is the provider's reported
prompt tokens per reply, summed. `cached_tokens` is the cache-read part. Cache writes are priced in `usd` but not listed
in run.json's `usage`.

**277k per request is consistent [read].** Haiku 5.5's window is 1,000,000 tokens (`langchain_anthropic` profile,
`max_input_tokens`).

**The numbers agree [ran]:**
- The scripted CW request sequence up to the start of t6 sums to 10.10M characters over 31 requests (react) and 6.47M
  (middleware).
- The paid cells used 8.30M and 4.74M tokens over 30 calls each.
- Counting 'x' runs at 1 character per token and everything else at 3.5, the two arms independently give 0.97 and 1.03
  characters per token for the 'x' runs. This is the calibration used throughout.
- `cost_model10.py` then re-derives 8.36M tokens (react host up to t6; paid 8.30M) and 5.05M (middleware; paid 4.74M).
  For the whole react none run it gives 8.94M (paid react none: 9.00M).
- Its dollar estimate matches the paid cells within about ±25% (1.43 against 1.16 for react host up to t6; 0.82 against
  1.02 for middleware host). It is less accurate on caching: 1.5 against 0.94 for react none whole.

**Why one dollar [read].** `benchmark/cost/prices.py`: claude-haiku-5-5 costs 0.10 USD per million tokens input and 0.01
cached, but past 100,000 prompt tokens each request is priced on the **long card**, five times higher (0.50 and 0.05).
Almost every request after t1's third tool call is past 100k: cost_model counts 26 of 35. Prompt caching works on every
arm (74–88% of input read from the cache), but cached tokens on the long card still cost 0.05/M.

## 3. Verdicts per cause

### HARNESS-1 (new, 66476b4c and 821adfd8): a click turn's answer re-enters the conversation as the tool's whole result (ReAct: react, react-deep)
- **What happens [ran].** `tools/actions.py:turn` makes the clicked call and returns
  `results.readable(outcome.output, …)` as "the turn's answer". When ReAct replays the conversation with its window known,
  each click turn appears as four messages: the user line ("Action list_stores_of on view call_11: …"), the call, the
  tool message (**cut to about 2,000 characters**, with the earlier-turn mark) and an **assistant message holding the
  whole result**.
- **The numbers.** Request 14 of `out/t10-app/react-host-cw.json.requests.json`, messages 29–32: user 71, assistant 4,
  tool **2,096**, assistant **63,159** characters. react-deep is identical.
  - With the padding removed (`react-host-pad0`) it is still tool 2,091 against assistant 3,159.
  - middleware and langgraph do not show it: click turns are not in their thread.
- **Effect here.** 5 clicks put 316,353 characters (≈ 310k tokens) into every later t-app request: **49%** of request 31.
  The model never said that text and never asked for it.
- **Change.** A click turn's answer in the conversation should be the tool message's own form (its stub, or a short
  "list_stores_of ok"), never the output a second time.
- **Repro, model-free:**
  `CW=1000000 STYLE=1 CHECKOUT=/home/user/ui-ver PYTHONPATH=$CHECKOUT/src:$CHECKOUT
  /home/user/agent-harness/.venv/bin/python /home/user/a2a-scratch/uitest/repro_app_requests10.py --scripted --adapter
  react --scenario app --mode host --out x.json --events x.events.jsonl`, then read request 14's messages 29–32 in
  `x.json.requests.json` (or `req_sizes10.py x.json.requests.json`: the "asst" column jumps from 0 to 193,935 at request
  14).

### HARNESS-2 (fixed on main): the W1/W2 click refused for a table name render_ui accepted
- **What happened [read].** In react none and langgraph none, W1, W1b and W2 failed with "review_lines was not run: binding
  /lines: no table big_candidates in 8d35d5a1…: its tables are result_9". render_ui had filled that very binding and the
  tables route had paged it.
- **Repro [ran]:** new `repro_w1_table10.py` (the page binds `"table": "big_candidates"`, as Haiku did):
  - on 66476b4c: W1, W1b, W2 and W2b FAIL, the other 44 pass;
  - on 821adfd8: all 48 pass.
- **The fix is 5b1d9c42**, "H38: carry told table names with handed-on and waiting journals". That commit also clears t3
  full's deepagents I4t: `repro_paidshape_t8.py deepagents none` now passes 30/30 [ran].
- **The next paid run must use 821adfd8.**

### By design, but the owner should know
- **Old tool results are cleared only past half the window.** ReAct's `ClearToolUsesEdit` triggers at `CLEAR_AT = 0.5` ×
  window (`react.py:87, 229`): 500,000 tokens on Haiku. Summarization is also window-relative.
- No request here reached either (the largest is ≈ 425k tokens), so nothing was trimmed. Every request past 100k tokens is
  billed 5×.
- A window-relative trigger is right for the context, but cost-blind on a model with a long-prompt card. This is an owner
  decision, not a fault.
- **The keep limit** (`results.MAX_CHARS = 80,000` characters) works as designed: 63k results are inline and also kept as
  files.

### RUNNER-1: the cascade lists are padded with 'x' just under the keep limit
- `app.py:43` sets `PAD = "x" * 1500` on every row of list_regions (12 rows), list_stores_of and list_styles_of (40 rows
  each), giving 19–63k characters each, all under the 80,000 limit.
- 'x' runs tokenize at about one token per character, so these four results alone are ≈ 210k tokens in every later
  request of t-app.
- The app's docstring calls each level "a large kept result". Under today's 80k limit they are neither small nor kept.
- **No check reads the padding.** A2 compares region and store keys, A4 the store and style keys, T1–T3 the store and
  style columns.
- **Proof [ran]:** with `PAD=0` every scripted app cell passes 57/57 (react host and middleware host via
  `repro_app_requests10.py`; react host and langgraph host via the new `e2e_t10.py`).
- **Making them clearly large instead (`PAD=2200`, over 80k) does not help react [ran].** The kept results' stubs and
  previews and the click answers are still 'x'-dense: largest request ≈ 155k tokens, ≈ 0.80 USD. Clearly small is the
  fix.

### RUNNER-2: one 8-turn thread with 13 clicks
- Thread `t-app` carries t1–t8 and every cascade, CRUD and order click, so whatever it holds is resent 30–50 times.
- With the padding gone this costs little (largest request ≈ 55k tokens). Splitting t1–t8 into separate conversations is
  **not** needed, and would break t3 and t4, which refer to earlier turns. Leave it.

**Not a cause:**
- The skill and catalog texts are small: skill 3.3k characters, catalog under 3k.
- Tool schemas are 25–29k characters (≈ 8k tokens) a request. That is ordinary.
- Prompt caching is on in every arm.

## 4. An honest per-cell cost, and the change

**Estimates from `cost_model10.py` [ran]** (whole app scenario, scripted request sequences, CW):

| variant | react host | middleware host |
|---|---|---|
| as run (PAD 1500) | ≈ 16.0M tokens, 47 of 84 requests on the long card, **≈ 2.8 USD** | ≈ 9.3M, **≈ 1.5 USD** |
| **PAD 0 (e2e_t10)** | ≈ 2.1M tokens, largest request 55k, 0 on the long card, **≈ 0.10 USD** | ≈ 1.65M, largest 41k, **≈ 0.08 USD** |
| PAD 2200 (clearly large) | ≈ 5.1M, largest 155k, ≈ 0.80 USD | ≈ 3.6M, ≈ 0.15 USD |

- **The rows are estimates.** The model matches paid tokens within 6% and paid dollars within ±25% on host (worse on
  react none's caching). Haiku makes about as many requests as the script: 55–65 in the paid none cells, 68–84 scripted.
- **Honest per-cell cost with the change: about 0.05–0.15 USD, at most about 0.2.** That allows double the estimate for
  Haiku's longer answers and extra calls.
- **Smallest change that keeps every owner case and every check:** `app.PAD = ""`. This is `e2e_t10.py`; no check is
  touched.
- **HARNESS-1** should still be fixed. With the padding gone it costs only about 3k characters per click, but it repeats
  any click's whole result.

### The next paid app run (exact)

**Checkout:** a checkout of main **821adfd8**. It must not be 66476b4c, which lacks the H38 fix. Make it with
`git -C /home/user/agent-harness worktree add /home/user/app-821 821adfd8`, or use `/home/user/ui-ver`, which is at
821adfd8 now.

**Step 1, a cost probe of one cell** (cap 0.40 USD):
```
cd /home/user/a2a-scratch/uitest
A2A_HOME=/home/user/a2a-handoff/handoff/a2a A2A_KEYFILE=<the key file> CHECKOUT=<the 821adfd8 checkout> \
  ARMS=react MODES=host SCENARIOS=app ./grid_t10.sh 0.40
```
- **Accept if** `out/uitest-t-react-app-host/run.json` shows:
  - `usd` ≤ 0.20;
  - `usage.input_tokens / usage.calls` ≤ 60,000;
  - every `A0-*` check passing (no "spend cap" RUN_ERROR).
- **Check the runner actually used:** the cell's log line should read "runner e2e_t10.py". run_e2e_t9.sh writes it.

**Step 2, then the grid:**
```
A2A_HOME=… A2A_KEYFILE=… CHECKOUT=<821adfd8> ARMS="react react-deep middleware langgraph" \
  MODES="none host sandbox remote" SCENARIOS=app BUDGET_HIT=1 ./grid_t10.sh 0.40
```
- **Size:** 16 cells plus 4 budget cells at about 0.05–0.15 USD each: about 1.5–3 USD in all.
- **Cap per cell: 0.40 USD.** That is 2.5–4× a healthy cell, so a healthy cell never reaches it, and a regression stops at
  0.40 instead of 1.00.

## 5. The four "none" cells (nearly finished under the cap), and what the others ran

**Turns that ran before the cap [read]:**

| cells | ran | capped |
|---|---|---|
| langgraph sandbox | t1–t6 | t7 onward |
| every other host, sandbox and remote cell | t1–t5 | t6, t7, t8, e1, e2, m1–m4, b1 |
| react none, react-deep none, middleware none | everything | — |
| langgraph none | everything but b1 | b1 |

In every capped cell, every check that depends on a capped turn failed with "spend cap $1.0 reached".

**The none cells' failed checks** — brief verdicts, read from run.json and events unless tagged:

| check | cells | verdict | why |
|---|---|---|---|
| W1, W1b, W2 ("no table big_candidates … its tables are result_N") | react none, langgraph none | **HARNESS, fixed on 821adfd8 (5b1d9c42)** | `repro_w1_table10.py` [ran] |
| A2 "URLs in cells False" | all 4 | **RUNNER** | the skill asks for "the candidates table with a checkbox per row and an Order button" and never for the image or file URL columns. Each model bound `columns: [cand, store, style, need, on_hand]`. The check wants URLs the skill never asked for. Add "with each row's image and sheet links" to the skill, or drop the URL clause |
| A2 "candidates first False" | middleware, langgraph none | **RUNNER** | the binding is `"sort": ["-need"]`. `exact_first` compares with the backend's unsorted order; the binding's own query is not applied (unlike full_t's F9t) |
| A2 "regions False" | middleware none | **MODEL** | list_regions was called but not drawn as a dropdown. The skill: "draw one page with region, store and style dropdowns" |
| A3 "OpenAPI store master: no table with id" | all 4 | **MODEL** | list_stores was called in t1 in each cell but not drawn. The skill: "tabs of the weekly inventory, the store master and the styles" |
| A3b, and T4 (sub-agent tab) | react, react-deep none | **RUNNER** | the main agent asked store_analyst for R03, and the sub-agent answered "I could not produce the R03 table because R03 is not in the data. The sales and inventory files cover 60 stores, ST000 to ST059". The app's regions are not in the sub-agent's data, so a careful sub-agent refuses. The scenario's data must match, or the skill must say "store sales (all stores)" |
| A3b, and T4 | middleware, langgraph none | **MODEL** | no store_analyst call in t1. The skill: "Then hand "store sales" to `store_analyst` and draw the rows it kept by reference" |
| R1, and R2 (consequence) | react-deep, middleware, langgraph none | **MODEL** | t5 drew only the cover per store, not the candidates. Skill item 3: "draw the candidates and the cover per store by reference" |
| A8 | react-deep none | **MODEL** | t3 called store_detail and list_styles_of but drew no styles table. Skill item 2: "call the tool for the next level and draw its rows" |
| M3 | react-deep none | **HARNESS, known gap H29**, open as far as these files show | "identical text from two tools: the reference names the earlier"; page version [] while the backend returned 5 |
| W1, W1b, W2, W2b ("the paused run drew no page with a reference") | react-deep, middleware none | **MODEL** | m3 and m4 did not draw R05's lines by reference first. Skill item 8: "When asked to show a region's lines first: `big_candidates(region)` and draw them by reference, then do the rest" |
| J2 | react-deep, middleware none | consequence of W1b | no click reached the second harness |
| E1 | langgraph none | **MODEL** (partly) | e2 called store_detail(R03-S05) and reserve_stock correctly. The redrawn board kept the old R03-S00 detail table, bound to the e1 ref, and added the new one. The skill says "draw the board again: … and the new detail". One of its two renders was refused: "no table store_detail_2 in 8c9996cd…: its tables are result_5" |
| A0-b1, T0–T5 | langgraph none | **cost** | b1 capped at 1.0096 USD |

## Files written by this task (new; nothing a grid loads was edited)

In `/home/user/a2a-scratch/uitest/`:
- `repro_app_requests10.py` — the scripted app run with every request saved; env `CW`, `STYLE`, `PAD`.
- `req_sizes10.py` — characters per request by component.
- `cost_model10.py` — the token and dollar estimate.
- `repro_w1_table10.py` — the W1/W2 table-name repro.
- `e2e_t10.py` and `grid_t10.sh` — the next app run (with `run_e2e_t9.sh`).

Outputs: `out/t10-app/` and `out/t9-ver/h38/`.
