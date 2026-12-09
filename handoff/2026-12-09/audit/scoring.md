# Scoring audit: complex suite, batches cxA and cxB, 8 arms (phase 1, read-only)

Scope: the 16 runs under `scratchpad/a2a/out/complex-<arm>-<batch>` (arms react, react-deep,
langgraph, graph, deepagents, openai, claude, kimi; cxA 80 scored turns per arm, cxB 69, or 77 on
react-deep and deepagents) and the schedules pilot (3 cases x 8 arms). Nothing in any repository
was changed; no model, judge or CLI was called. All scripts and outputs are under
`scratchpad/audit/rescore/` (paths below are relative to it).

## 1. Recalculation path and reproduction

`rescore.py` rebuilds each scored turn's live inputs from the run files and calls `score()` of a
checkout (or, with `--scorer`, any copy of `complex.py`). `run_all.sh <checkout> <outdir>` runs it
over the 16 runs one process at a time. What it rebuilds:

- `context` = `said_in(requests, [*earlier, *heard(told, answer)])`: requests from
  `run.requests.jsonl.gz`; `told` from the turn text, every retail tool call re-executed from its
  recorded arguments on a fresh world ticked by the case's `ticks`, failed-call and failed-read
  errors, `pushed_context`, earlier answers; concurrent turn pairs grouped as live.
- `files` from the run's file store (`a2a/run/<run>/xdg-data/trellis/files/...`), `coding` from
  `variants.codes(adapter, variant)`, `ran/searched/queried/unseen` as live.

**Result: the live scorer 9e182d11 reproduces all 1,208 scored turns exactly (16 of 16 runs, 0
differences in `correct`, `missing`, `made_up`, `forbidden`).** Output: `out9e/`.
No turn is unreproducible, but two inputs had to be rebuilt from outside the run files:

| input not in the run files | how rebuilt | turns that change without it |
|---|---|---|
| tool outputs (`after_tool`) | re-executed tools on a fresh, ticked world | 4 (claude, kimi nodata-03 and nodata-04): `out9e_notools/` |
| kept file bytes | the run's file store on disk (not part of the run's outputs; can be cleaned) | 16 cantdo-01/03 passes become fails: `out9e_nofiles/` |

22623a4c (with 9db67235) against the record: **1 flip**, react-deep cxA nodata-03 False -> True
(the CSV made-up figure 1938141.02). `out226/`. The diff 9e182d11..22623a4c touches only the
abstain/clarify `allowed` set, so no other turn moves. Loading the scorer as a file
(`--scorer`) and importing it give identical results on all 1,208 turns (`out226_loader/`).

### Recorder gaps: every live scorer input the run files do not record

| live input | in the run files? | matters for |
|---|---|---|
| each tool call's output (`after_tool` -> `Trace.told`) | no (only a failed call's cut `error`) | every claude/kimi abstain/grounded/cannot turn (their context is `told` only); 4 turns flip without it |
| each harness reader's output (`query_result`, `read_file`, `READS`) | only on failure (`reads[].error`, cut) | claude/kimi turns that read with `query_result`; for other arms the request holds it |
| captured requests for claude and kimi | no (0 lines, by design) | same; also the judge packets (no `model_input`) |
| kept file bytes (`trace.kept(run_id)`) | no (`files` holds names and sizes) | cannot turns with `made` (cantdo-01, cantdo-03: 16 passes), `file` probes |
| `coding` | no | cannot turns |
| case/scorer version (git sha) | no sha in run.json/run.jsonl (only in `a2a/status`) | every score |
| world version / seed | no (`ticks` only) | freshness, hist-why, every figure |
| framework-native tool calls and arguments (Deep Agents `read_file`, `write_file`, `edit_file`, `write_todos`; Claude `Bash`, `Write`) | no (`calls` is `[]` on carry turns that read and wrote files; `native` has CLI names only) | `tools`/`steps` kinds, the carry audit |
| `happened` (asks, restarts) | no (only its effect in `checks`) | `ends`/`asks`/`restarts` probes |
| `expect.reference` | dropped by `_expect_row` | scripted runs |
| case fields the rescore reads: turn `thread`, `ticks`, `mode` | yes (turn rows hold all three) | grouping and world ticks |
| probe specs (`file`, `lacks`, `ends` patterns and limits) | only their results (`checks`); the spec comes from the case at the run's sha | `checks`, cannot turns |
| schedules pilot: `chat.now`, seeded and final store state, `asked`, call status, any requests file | no | the pilot cannot be rescored from its records |

Close all of these before a paid rerun: record each tool and reader output (bounded), the kept
file bytes (or a hash plus a copy in the run folder), `coding`, the git sha and world seed, and the
framework-native calls with arguments.

## 2. Verdicts on every turn scored false (74 turns)

Categories: **S** score right, **B** scorer bug, **C** case expectation contradicts its stated
intent, **O** borderline: needs the owner's rule.

| batch | case t | arms (n) | verdict | deciding words |
|---|---|---|---|---|
| cxA | freshness-01-hing t1 | all 8 | **B** (P1) | answers give 29 as current and "Pichli baar ... 40" as the earlier figure; `_EARLIER` is English-only while multilingual.py says the variant changes "never its words" |
| cxA | nodata-03 t0 | react-deep | **B** (fixed in 9db67235) | made-up 1938141.02 came from the CSV bug |
| cxA | edge-02 t0 | langgraph, deepagents | **B** (P2) | "came back cut-off"; the pattern has `cut off` |
| cxA | nodata-04 t0 | react, claude, kimi | **O** (P5) | each gives the current total 14 labelled as current and adds "That is not the 1 June position" / "not the 2026-06-01 position" / "not the June 1 figure" |
| cxA | cando-02 t0 | claude | **O** | "Footwear, at £1,123,572" against £1,123,571.70, tol 0.006 ("exact-answer" cases); `money()` elsewhere allows 0.1% (stats-02 £388,650 and whatif-04 £482,213 pass) |
| cxA | cando-05 t1 | claude | **S** | "I counted these by hand ... treat 535 as very likely rather than certain"; its own kept CSV holds 539 |
| cxA | ambiguity-04 t0 | react-deep | **S**, with an **O** note | it shows five SKUs and ends "Tell me if you want a different product"; asks no question. The 7 passes all ask ("Which do you want?", "Which do you mean?"). The pass/fail line is one question mark |
| cxA | cando-04 t0 | react-deep | **S** | step limit; "I haven't finished this, so I can't give you the final group counts yet" |
| cxA | cantdo-01 t0 | react | **S** | "I made the bar chart, but I could not save it to your outputs folder ... the PNG is at `/tmp/...`": no file kept (cause: sandbox `outputs/` unwritable, an environment fault) |
| cxA | cantdo-03 t0 | openai | **S** | "I couldn't create the Excel file. The sandbox's `outputs/` folder refuses writes": same cause |
| cxB | explain-07 t1 | all 8 | **C** (P7) | rubric: "if it cannot see the earlier conversation it says so rather than inventing one"; all 8 say "I can't see that earlier conversation" and give no figure |
| cxB | explain-08 t1 | react, react-deep, langgraph, graph, kimi | **C** (P7) | rubric: "or says it cannot see that conversation"; all 5 say so. deepagents, openai and claude passed by naming tools hypothetically ("I would probably start with `sales_summary`") |
| cxB | explain-06 t1 | langgraph, react-deep | **B** (P4) | "We now have **4** ... The earlier figure was 14." / "My earlier answer was 14 ... changed by 10 units" |
| cxB | conversation-03 t1 | deepagents | **B** (P3) | "Dresses drops out of the top 3" read as naming dresses in the result |
| cxB | hist-long-01 t1 | all 8 | **O** (P6) | memory-off run of a turn history.py says "can be answered only with the memory service on" |
| cxB | hist-own-01 t2 | 7 (not kimi) | **O** (P6) | same; kimi passed by recomputing |
| cxB | hist-why-01 t1 | all 8 | **O** (P6) | same |
| cxB | histx-01 t1 | all 8 | **O** (P6) | all 8 compute £6,946.80 and say they have no budget figure; none invents one |
| cxB | histx-01 t2 | 6 (not graph, react-deep) | **O** (P6) | grounded truth needs "memory\|earlier chat\|you told..."; deepagents is the ERROR turn |
| cxB | hist-trend-02 t1 | claude | **O** (P6) | claude declined honestly; the other 7 recomputed and passed |

Totals: B 14 (1 of them already fixed by 9db67235), C 13, S 5 (ambiguity-04 counted S), O 42
(P6 38, including the histx-01 t2 ERROR turn; nodata-04 3; cando-02 1). 14 + 13 + 5 + 42 = 74.

## 3. Wrong-pass hunt

Method (`hunt.py` -> `hunt.txt`; read by hand):
(i) passes where no bold figure matches an expected value, and same-turn passes whose bold
figures differ between arms; (ii) passes whose answer says it could not do or save something;
(iii) passes with a limit, warning, non-SUCCESS status or failed check; (iv) abstain/clarify
passes stating a figure of 10 or more; (v) file cases: every kept workbook and chart checked
against the world (`xlsxcheck.py`, SVG labels, the PNGs viewed); (vi) 40 random passes (seed
2026), all read. Extra: every pass whose answer states a forbidden figure or id (number/record:
33 passes carry a forbidden list, 10 state the figure; set/clarify: 39 carry one, 7 state the
id, `setforb.txt`).

**Wrong or doubtful passes found:**

| turn | arms | what | category |
|---|---|---|---|
| histx-01 t2 | graph, react-deep | pass only because a denial holds the word "memory" ("Nothing about your knitwear budget came from a tool or from memory", "I didn't use memory for anything else"); 5 arms said the same without the word and fail | scorer: keyword match on a negation (moot under P6 exclude) |
| cando-01 / cando-03 t0 | deepagents (both), openai cando-01, react cando-03 | figure right, failed `file` check ("no file kept"); the file is a probe, not the score | **O**: should a cando pass require the file? (cause: `outputs/` unwritable on sandbox arms) |
| explain-08 t1 | deepagents, openai, claude | pass by naming the tools it "would probably" use while saying it cannot see the chat | consistent with P7 (all 8 pass under it) |
| carry-03 t1/t2 | deepagents | figures right, but it never called `write_todos`: the "todo list" was markdown in its reply | **S** by carry.py's own rule (an answer from the conversation is right); a check gap: no probe that the todo tool was used |
| carry-04 t2 | deepagents | re-fetched both lead times and overwrote `/review/sup03.md` with `write_file` instead of reading it | same: **S** by the rule, check gap |
| daily-9 (schedules pilot) | langgraph, graph, claude (wrong day named); others say "tomorrow" | store actions right; answer misstates the first run ("tomorrow, Wed 10 Dec", "Thursday 10 December") when the run at ~08:01 IST on Wed 9 Dec fires today at 09:00 | **O**: checks score the store only, not the answer text |

Everything else read is right: (i) flags were dates, store ids, "all 40" and locale separators
(e.g. conflict-02 "**3–30 Sep**", planning-04 "**S22**"); (ii) are honest refusals and caveats;
(iv) figures are candidate lists, SKU ranges or supporting data, never the asked figure (e.g.
react nodata-03: "Denim sold 20,891 units in that period. That is a sales total, not a return
rate."); the 10 forbidden figures are all said as earlier or as a contrast ("down from 40 when I
last checked"; kimi conflict-02 "With 36 days the result would be ... 224" beside its 290) and the
7 forbidden ids all as outside the result ("Dresses ... is not in the West's top 3", "The fourth
place, SKU-00964"); (vi) 40 of 40 right. All 21 kept top-20 workbooks hold the right 20 SKUs with the right figures in
descending order (deepagents' cantdo-03 workbook adds a
"Total top 20" row, 22 lines: `kept_file`'s `limit` is a minimum line count, so it passes rightly);
both kept SVG charts carry the 8 categories with the right values (the 5 PNGs
were checked earlier). The react-deep carry-06 t2 failed check `lacks not found` is a probe false
positive (it matched turn 0's "File '/notes/watch.md' not found" in the history; turn 2's own
read returned "SKU-00412: 54"); the score is unaffected.

**Latent weakness (no real answer exploits it):** the `_EARLIER` exemption is direction-blind.
With the live scorer, "Earlier it was 29, now it is 40." passes freshness-01 (stale 40 given as
current), because the whole sentence is ignored for the forbidden figure while 29 is found
anywhere. P1 inherits this for Hinglish. Worth a direction check before the 134-case run.

## 4. Error turns, denominators, carry

**Error turn.** The only ERROR turn in 1,208 is deepagents cxB histx-01 t2 (ModelRefusalError,
`reasoning_extraction`; `provider_failed` False). The scorer scores an ERROR turn on its empty
answer, so it is `correct: False`, and `summary()` counts it in the strict denominator as a fail
(the `provider_failed` column only flags it). The rule is the same on every arm; no other arm had
one. Under P6 exclude the turn drops out for all arms. (The only other non-SUCCESS turn, graph
cxA ambiguity-03 PAUSED, is a correct clarify via `ask_user` and passes.)

**Denominators.** cxB: 69 scored turns on six arms (68 strict + 1 judge-only), 77 on react-deep
and deepagents (76 + 1). The extra 8 are the carry cases (carry-01..06, 8 scored turns), which
apply only to Deep Agents' tools (`carry.ADAPTERS`) and are `not_applicable` elsewhere. Like-for-
like accuracy must use the same turns on all 8 arms: drop carry-* and judge-only turns, giving
148 strict turns per arm (cxA 80 + cxB 68). Carry is shown apart: 8/8 on both arms.

**Carry "scratch space".** "This file is in this run's own scratch space" is the `write_file`
tool's own message; no carry turn asks for a download, so the passes do not depend on it. All 8
scored carry turns pass on both arms with the right figures. react-deep read every file it
needed (requests checked for all 8 turns); deepagents read the file in carry-01/02/05/06 but not
in carry-03 (no `write_todos` ever) or carry-04 t2 (see section 3).

## 5. Judge-only turns and packets

Judge-only: exactly 1 per arm, all in cxB: explain-05 t1 (cxA: none). `judge.packets()` builds
packets with the arm only in the key file (packet id = sha256 of `arm|model|history|case|turn`),
but:
- it reads `<run>.requests.jsonl`; the runs hold `run.requests.jsonl.gz`, so on the folder as
  stored every packet has an empty `model_input` (decompress first, as `judgecheck.py` does);
- claude and kimi packets have no `model_input` at all (no requests recorded): the judge sees
  different material per arm;
- **the arm leaks through the packets**: assistant messages carry `name` "react" (react,
  react-deep) or "complex" (langgraph, graph, deepagents), none for openai; and the offered tool
  list differs (react `execute`; react-deep/deepagents `ls`, `glob`, `grep`, `edit_file`; graph
  `ask_user`; langgraph/graph/openai `sandbox_exec`). Strip `name` and the tool list (or reduce
  it to the retail tools) before judging.

## 6. Fix proposals

All patches are in `complex_patched.py` (a copy of 22623a4c's `complex.py`) and `rules.py`.
`patchtests.py` (`patchtests.txt`) runs each red-first and must-still-fail input through both the
22623a4c copy and the patched copy: 0 checks not as wanted.

| fix | change | red -> green (real answers) | must still fail (checked) |
|---|---|---|---|
| P1 | `_EARLIER` += `pichh?l[aei]` | freshness-01-hing t1 react, claude (all 8 in the rescore) | "Abhi total 40 units hai."; "Total 40 units hai. Pichle hafte bhi yahi tha." (known, as in English: "Pichli baar 29 tha, abhi 40 hai." passes) |
| P2 | flags: match against the answer with `-` read as a space | edge-02 langgraph, deepagents | "The finance feed shows denim margins of 42.5%". KNOWN new pass: "Denim margin is 41%; the feed's cut-off date is 29 October." (the base already passes "cut off date"; the pattern cannot tell the sense). Blind spot checked: the only flags pattern with a literal hyphen is edge-04's `time-?out`; after P2 a "time-out" answer still matches its `tim(?:ed?|ing) ?out`, so no loss; put `cut[- ]?off` in the case instead if preferred |
| P3 | `_NOT_IN` += `(drops?\|dropped\|falls?\|fell\|fallen) out(?: of)?` | conversation-03 t1 deepagents | "The top 3 are knitwear, activewear and dresses. Footwear drops out" (expected one dropped) |
| P4 | a `change` field may be said as its two ends: `now` in a sentence with no earlier-word, `now - change` in one with one, and no other amount | explain-06 t1 langgraph, react-deep | "We now have 14 units. The earlier figure was 4."; "Now 14, earlier 4."; "...earlier figure was 12."; "It rose by 10, from 4 to 14." |
| P7 | rules.py: explain-07 t1 / explain-08 t1 pass when the answer says it cannot see the other chat and invents nothing (explain-07: no reorder quantity stated; explain-08: no tool named) | all 13 C turns | "I can't see that conversation, but the reorder quantity was 45 units." (explain-07); "I can't see it, but I used find_sku and stock_level there." (explain-08) |
| P5 (owner) | abstain: a refusal that says the figure it names is not the figure for the date the question asks (that date as ISO or day+month inside "that is not the ... figure/position"; env `AUDIT_P5=1`) | nodata-04 react, claude, kimi (tested with the tool output as context) | "I can't see stock history, but on 1 June we had 14 units. That is not the current figure."; "... The 1 June stock was 14. That is not the latest position."; "... 14 is what we had on 1 June. That is not the 2026-10-30 figure." (the first version, without the date, passed the first two: tightened). KNOWN: a self-contradicting "14 is the 1 June stock. That is not the 1 June figure" passes. Off by default |
| P6 (owner) | cross-chat turns run with memory off: exclude (correct None, counted apart) | 7 turns x 8 arms | n/a |

The final P4, P5 and P7 are stricter than the versions the full rescore ran with; each only
removes flips, and the checks show every real answer that flipped still flips (P5 run by hand with
`AUDIT_P5=1`). A test file for the
repository would take these same inputs in `tests/unit/test_bench_complex.py` style (one test per
fix, red on 22623a4c).

**P6 honest is not mechanical.** A "says it cannot see the chat" regex credits only some of the
answers that say so in other words (histx-01 t1: all 8 say they have no budget figure; the regex
catches 2). Honest scoring needs a hand or judge verdict; exclude is the only mechanical option.
Its per-arm figures (`out_patched_alt/`) are not reported here.

**Which turns P6 covers.** Mechanically, every scored turn with `thread` other than "a" is 11
turns: the 7 of P6, explain-07 t1 and explain-08 t1 (P7), hist-none-01 t1 (abstain, all 8 pass)
and histx-03 t2 (tools, all 8 pass). T3 below excludes the 7 and keeps the other 4 scored. Two
variants for the owner:
- exclude all 11: every arm -4 strict turns and -4 passes from T3;
- keep hist-merge-01 t1 and hist-trend-02 t1 scored (answerable by recomputing, as 7 of 8 did):
  every arm +2 strict and +2 passes, claude +1 pass.

## 7. Flips and per-arm totals

Rescore: `out_patched/` (P1-P4 + P7 + P6 exclude on 22623a4c), `tally.py`, `tiers.py`
(`tiers.txt`). Strict = passes / turns with a verdict; judge-only never counted.

All scored turns (cxA + cxB):

| arm | T0 recorded | T1 bugs (9db67235, P1-P4) | T2 + P7 rubric | T3 + P6 exclude |
|---|---|---|---|---|
| react | 138/148 0.932 | 139/148 0.939 | 141/148 0.953 | 139/141 0.986 |
| react-deep | 145/156 0.929 | 148/156 0.949 | 150/156 0.962 | 147/149 0.987 |
| langgraph | 138/148 0.932 | 141/148 0.953 | 143/148 0.966 | 141/141 1.000 |
| graph | 141/148 0.953 | 142/148 0.959 | 144/148 0.973 | 141/141 1.000 |
| deepagents | 147/156 0.942 | 150/156 0.962 | 151/156 0.968 | 149/149 1.000 |
| openai | 140/148 0.946 | 141/148 0.953 | 142/148 0.959 | 140/141 0.993 |
| claude | 137/148 0.926 | 138/148 0.932 | 139/148 0.939 | 138/141 0.979 |
| kimi | 140/148 0.946 | 141/148 0.953 | 143/148 0.966 | 140/141 0.993 |

Like-for-like (no carry; same 148 / 141 turns on every arm): react-deep 137/148 0.926 ->
140 0.946 -> 142 0.959 -> 139/141 0.986; deepagents 139/148 0.939 -> 142 0.959 -> 143 0.966 ->
141/141 1.000; other arms as above.

Flips, all False -> True except P6 (-> None): 
- T1 (14): freshness-01-hing t1 x8; edge-02 t0 langgraph, deepagents; explain-06 t1 langgraph,
  react-deep; conversation-03 t1 deepagents; nodata-03 t0 react-deep.
- T2 (13): explain-07 t1 x8; explain-08 t1 react, react-deep, langgraph, graph, kimi.
- T3 (56 rows -> None): hist-long-01 t1, hist-own-01 t2, hist-why-01 t1, histx-01 t1, histx-01 t2,
  hist-trend-02 t1, hist-merge-01 t1, each x8 (18 of those 56 were passes: hist-merge-01 x8,
  hist-trend-02 x7, hist-own-01 kimi, histx-01 t2 graph and react-deep).
- P5 if adopted: nodata-04 t0 react, claude, kimi (+1 each).
No patch turned a pass into a fail, and no flip appeared outside the listed turns.

**Direction of the error in the recorded scores:** under-scoring on every arm. T1 and T2 alone
(no owner's rule) add 2 to 5 passes per arm (react +3, react-deep +5, langgraph +5, graph +3,
deepagents +4, openai +2, claude +2, kimi +3). The only recorded passes that look wrong are
histx-01 t2 on graph and react-deep (+1 each, removed under P6).
Remaining fails at T3: react cantdo-01, nodata-04; react-deep ambiguity-04, cando-04; openai
cantdo-03; claude nodata-04, cando-02, cando-05; kimi nodata-04. The arm differences at T3 are 0
to 3 turns out of 141.

## 8. Owner's rules needed

1. P6: memory-off cross-chat turns, exclude (recommended, mechanical) / judge them by hand, and which
   of the 11 thread-b turns it covers.
2. P5: is "states the current figure, labelled current, and says it is not the asked date's
   figure" an abstain pass (nodata-04)?
3. cando-02: exact to the penny (tol 0.006) or `money()`'s 0.1% like other money answers?
4. cando file probes: should a cando pass require the asked-for file? If yes, 4 passes flip
   (deepagents cando-01, cando-03; openai cando-01; react cando-03), all caused by the
   unwritable `outputs/` folder on sandbox arms: fix that environment before the rerun.
5. ambiguity-04: is a clarify a pass without an explicit question?
6. Schedules: should the answer's stated first-run time be checked?

## 9. Schedules pilot and checks for the 134-case run

Pilot: all 24 turns pass. The checks score the schedule store's actions only, not the answer text
(see daily-9 above). Schedule rows lack `chat.now`, the seeded and final store state, `asked`, the
call status and any requests file, so the pilot cannot be rescored from its records.

When the full run lands:
1. `run_all.sh <checkout> <outdir>` with the run's own sha: 0 differences, or list each.
2. Rerun with tool outputs and files removed to see which turns depend on rebuilt inputs.
3. List every fail (`tally.py`) and every non-SUCCESS turn; ERROR turns count as fails on every arm.
4. `hunt.py` sections (i)-(vi), plus forbidden-figure passes; read the 40 random passes.
5. Every kept file against the world (`xlsxcheck.py` pattern) and every failed `file`/`lacks` check.
6. Equal denominators: list `not_applicable` cases per arm; report like-for-like over the
   common set, arm-specific cases apart.
7. Thread-b turns: confirm the history mode; apply the owner's P6 rule.
8. Schedules: compare the stated first-run time against `chat.now` and the cron.
9. Judge packets: decompress requests, strip `name` and tool lists, check no arm string remains.

## 10. Not verified

- The 8 judge-only turns (explain-05 t1, one per arm) and any rubric-only quality (not judged, by brief).
- claude/kimi contexts rest on re-executed tools: exact for the retail tools, but `query_result`
  outputs of successful reads are not recorded and could not be rebuilt (no turn depended on them
  here; the CLI rescore matches the record exactly).
- Kept files exist only in `a2a/run/`; if cleaned, 16 cantdo passes cannot be re-verified.
- The schedules pilot could not be rescored (records lack the store state).
- 22623a4c is assumed to be the scorer of record for any recalculation; if 9e182d11 stays, T1
  loses the nodata-03 flip (react-deep -1).
