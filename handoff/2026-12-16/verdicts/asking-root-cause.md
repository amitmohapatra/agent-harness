# Asking failures of r10, per adapter: mechanism, what each request carried, root cause

Scope: the 36 "asking" rows named in r10-all-failures-cli.md (Asking judgement: claude 4, kimi 7) and
r10-all-failures-frameworks.md (Model asked wrongly: 18; graph S5: 4; graph H4: 3).
Code judged: harness 821adfd8 (/home/user/ui-ver, read only); the benchmark at b4f6dc79 (/home/user/cyc, read only).
`git diff b4f6dc79 821adfd8` over agent.py, tools/ask.py, tools/bridge.py, adapters/claude.py, adapters/acp.py,
middleware.py, harness.py, runtime.py, frontend.py, benchmark/cost/{asking,complex,breakfix,schedules}.py is empty,
so what I read is what ran.

Evidence used (all read, none inferred unless said):
- Recorded requests: `out/<cell>/run.requests.jsonl.gz` (framework arms; every request the model got, tools included).
- Claude Code session files of the run: `run/asking-claude-r10-full/xdg-data/trellis/claude/**.jsonl`. Each has an
  `api-request-shape` entry (the system parts and the full tool list with descriptions, as sent) and the
  `hook_additional_context` entry (the harness's context).
- Kimi wire logs: `run/<cell>/xdg-data-*.tgz` (unpacked to my scratchpad). `llm.tools_snapshot` is the tool list,
  `profile.bind.systemPrompt` the system prompt, `turn.prompt` the user turn.
- Row outcomes: `out/<cell>/run.jsonl(.gz)` and the frozen `rep-1140/questions.csv`.
- Framework sources in `/home/user/agent-harness/.venv/lib/python3.13/site-packages` (langgraph 1.2.22,
  langchain 1.5.0, deepagents 0.7.38, openai-agents 0.24.0, claude_agent_sdk 0.2.182).
- Official docs fetched with curl: docs.langchain.com `oss/python/langchain/human-in-the-loop.md` and
  `oss/python/langgraph/interrupts.md`.
- Model-free repros, my own worktree /home/user/ui-asking (detached 821adfd8), `PYTHONPATH=src:.`, scripted model:
  `/tmp/claude-0/-home-user/dce2e0ac-5a20-555f-aac7-8b600b986a51/scratchpad/ask/repro/repro_asking.py` (runs the
  benchmark's own `asking.run_case` on react, langgraph, graph and deepagents with a `ScriptedChatModel` that calls
  `ask_user`; output `repro_asking.out` beside it) and `repro_note.py`. No paid call, no CLI started, no key read.
- Helper scripts (request viewer, cross-arm grids): same scratchpad folder, `req.py`, `creq.py`, `first.py`,
  `grid.py`, `q.py`, `cc.py`.

Not available: the Haiku reasoning. Every saved assistant message carries a signed thinking block with
`"thinking": ""`, so no request shows why the model chose. Kimi's r10 asking transcripts for rec-*, target-14 were
not kept: the cell's `xdg-data` tgz holds only the 21 sessions that ended paused (none of the failing kimi asking
rows). The kimi request composition for those rows is taken from the 21 kept wires of the same run (same code path).

Arms. The asking suite ran react, react-deep, langgraph, graph, deepagents, openai, claude and kimi. There was no
`middleware` arm and no `openai-sandbox` arm in the asking or schedules suites: `ADAPTERS` (complex.py:5311) has no
middleware entry, and run_asking.sh passes `--variant` main|deep only (PLAN.txt:73). The middleware path is the
`langgraph` arm (`create_agent(..., middleware=trellis.middleware())`) and the `deepagents` arm (complex.py:5516-5562).
openai-sandbox has no failing asking row: its complex bf2-clarify-01 passed.

---

## 1. Mechanism: what each run is offered and told about asking

### 1.1 The harness's decision (one place, every adapter)

Whether someone can answer is decided by `Runtime.attended` (runtime.py:555-561): "a chat front end started it ...
and no schedule fired it. Unknown is no: a run started from code (`run`, `stream`), queued, fired ... may pause with
nobody to resume it." `may_ask = attended or asks_declared` (runtime.py:572); `asks_with_ask_user = may_ask and not
asks_natively` (:581).
- `Agent._one_ask` (agent.py:630-640): `asks_natively = adapter.asks(target) and may_ask and not asks_declared`. True
  for Claude and Kimi (their own `AskUserQuestion`).
- `Agent.tools_for` (agent.py:1414-1415) adds `ask.for_run(runtime)` only when `runtime.asks_with_ask_user`.
  `for_run` (ask.py:408) names the app's own tools in the description (`APPS`, ask.py:388): "Not for a value one of
  the app's own controls asks for ({tools}): call that control."
- The asking note is added only where the model has a question tool (agent.py:1487-1490: `asking_note(self.asks_user
  (runtime))`, added if `offers_a_question(runtime)`). `asking_note(False)` is `WHEN_TO_ASK + APPROVALS_ASKED`, with
  no `HOW_TO_ASK` (agent.py:442-447). Repro `repro_note.py`: `True WHEN_TO_ASK HOW_TO_ASK` / `False WHEN_TO_ASK -`.
- A hand-built graph binds `h.harness_tools()` at build time; that list is `ask.offered()` with no app tools
  (harness.py:731). A call in a run that may not ask is refused by `bridge._off` (bridge.py:1028-1042) with
  `UNASKED` (bridge.py:204-208).

The benchmark's three asking modes (as run in r10: `--ask auto`, `--memory off`, run_asking.sh:48):
- asking suite: each case runs with `app=Frontend(tools=case.frontend)` (asking.py `run_case`), so attended; except
  `front-plain` (`plain=True`: app None, not attended) and the `fired` cases.
- schedules suite: `Frontend(context=..., timezone=...)` (schedules.py:2302), attended.
- complex suite (ambiguity, bf_clarify, bf_mixed): `agent.run(...)` (complex.py:6310), started from code: not attended.

### 1.2 The texts, exactly as sent

Retail system prompt, every arm, every suite (retail.py:686-691): "... If a question is ambiguous, ask which one is
meant. ..."

WHEN_TO_ASK (agent.py:335-346), sent in attended runs:
> ## Asking the user
> Most turns ask nothing. When several things fit the user's words and they mean one (a product, a person, a
> period), ask which one: do not pick one or answer for each. Otherwise ask only when all three hold: your tools,
> memory and this chat cannot tell you; the choice is the user's (...); and a wrong guess costs (...). Otherwise act,
> and say the assumption you made. Never ask to confirm what their request or a rule already settles, never what
> they decided, nothing after 'just do it'. Ask with the app's tool when one fits, else your question tool, else in
> your reply. Approvals are asked for you.

HOW_TO_ASK (agent.py:351-356), only with `ask_user`:
> One question (up to 4 related). An open question has no options; options only for a few known choices, several
> picks only when they combine; recommend one only for a reason (...) and say why.

`ask_user` description (ask.py:234, docstring): "Ask the user what only they can tell you, and wait for the answer."
With app tools: prefixed by APPS, and `kind` gets the same sentence (ask.py:396-404).

Claude Code's own `AskUserQuestion` (verbatim from the session's `api-request-shape`, e.g.
`.../u_8746bd68.../c5577707-....jsonl`):
> Use this tool only when you are blocked on a decision that is genuinely the user's to make: one you cannot resolve
> from the request, the code, or sensible defaults. ... If you recommend a specific option, make that the first
> option in the list and add "(Recommended)" at the end of the label ... Reserve this for decisions where the user's
> answer changes what you do next — not for choices with a conventional default or facts you can verify in the
> codebase yourself. In those cases pick the obvious option, mention it in your response, and proceed. The user may
> see only the question dialog ...

Kimi Code's own `AskUserQuestion` (verbatim from `llm.tools_snapshot`, e.g. kimi `u_6e9f3fddce.../wire.jsonl`):
> Use this tool when you need to ask the user questions with structured options during execution. ... 2. Resolve
> ambiguous or underspecified instructions ... **When NOT to use:** - When you can infer the answer from context —
> be decisive and proceed - Trivial decisions that don't materially affect the outcome. Overusing this tool
> interrupts the user's flow. Only use it when the user's input genuinely changes your next action. ... List a
> recommended option first

Kimi's system prompt (`profile.bind.systemPrompt`, 10,460 chars) is Kimi Code CLI's own ("an interactive general AI
agent ... help users with software engineering tasks"); it has no asking rule. It says "Your text replies render as
Markdown in the user's terminal. Keep structure light and shallow — ... large tables ... read poorly there." The
retail prompt reaches it as an AGENTS.md section (line 87-88 of the extracted prompt). Claude's system is two parts
only: "You are a Claude agent, built on Anthropic's Claude Agent SDK." and the retail prompt plus the outputs/ line.

App tools (asking.py PICK_*): `pick_date` "Show the person a date picker in the app; returns the date they pick.",
`pick_store` "Show the person their stores in the app to pick one; returns its id.", `pick_period` "Show the person a
date-range picker in the app; returns the start and end dates they pick."

`schedule_task` (schedules.py:812-822) carries its own ask: "A vague ask ('keep an eye on sales'): call schedule_task
with choices, 2-3 concrete schedules your tools can run, the best first; the user picks one."

### 1.3 Per adapter (verified on the r10 requests; counts are of requests)

| adapter | question tool offered (attended) | ask texts and where | app pickers | unattended (complex suite, front-plain) |
|---|---|---|---|---|
| react | `ask_user` (harness) | retail line in system; WHEN_TO_ASK + HOW_TO_ASK in the user turn's `<context>` | offered; `ask_user` and its `kind` name them (APPS) | no `ask_user`, no note (complex-react-r10-cxD: 0/446 requests with either) |
| react-deep | `ask_user` | same as react, plus Deep Agents' own file tools, `task`, `write_todos` (34-35 tools against 25-26) | same | same |
| langgraph (create_agent + middleware) | `ask_user` | same as react (`<context>` in the user turn) | same | same |
| deepagents (create_deep_agent + middleware) | `ask_user` | same, plus Deep Agents' "Shell paths vs. virtual paths" section and file tools; no Deep Agents base prompt (no "underspecified"/"Core Behavior" text in any request) | same | same (cxD 0/435) |
| openai (Agents SDK) | `ask_user` | same note in the user turn's `<context>`; ask_user's words identical, schema encoded with `$defs` | same | same |
| graph (hand-built StateGraph) | `ask_user`, bound at build (`h.harness_tools()`) | note in a separate leading SystemMessage (adapters/langgraph.py:375), same words | **never offered**; `ask_user` without the APPS sentence | `ask_user` still bound (cxA 243/243, cxD 399/399 requests), no note (0), every call refused with UNASKED |
| claude | Claude Code's `AskUserQuestion`; no `ask_user` (all 12 asking sessions checked: tool list has `AskUserQuestion`, no `mcp__trellis__ask_user`) | WHEN_TO_ASK + approvals, **no HOW_TO_ASK**, as hook additional context; AskUserQuestion's own wording | offered as MCP tools (`mcp__trellis__pick_*`), no APPS sentence anywhere (no ask_user to carry it) | `AskUserQuestion` disallowed, no note (front-plain session: neither) |
| kimi | Kimi's `AskUserQuestion`; no `ask_user` (21/21 kept wires: `AskUserQuestion` present, `ask_user` absent) | WHEN_TO_ASK + approvals, no HOW_TO_ASK, in the user turn's `<context>`; Kimi's own system prompt | offered as MCP tools | Kimi's question is declined (interrupts.md:93) |

So the ask-relevant text (note, retail line, `ask_user` words) is identical across react, react-deep, langgraph,
graph, deepagents and openai for every failing asking-suite case: hashed per case on the first request,
`note=c61c207f` and `ask_user=1b952ccd` (front-date: `4cde0783`, with the APPS sentence) on every one of them; only
graph's position (system message) and graph's missing pickers differ.

---

## 2. Proper way: framework's own mechanism or the harness's, and every conflict found

Framework research (what each ships for "ask the person"):
- **LangGraph**: `interrupt(value)` is a node primitive, "Interrupt the graph with a resumable exception from within
  a node", needing a checkpointer (langgraph/types.py:913-950). It is not a model-facing tool. The LangGraph docs show
  it "inside tool functions" (interrupts.md fetched: "You can also place interrupts directly inside tool functions").
- **LangChain create_agent**: `HumanInTheLoopMiddleware` gates calls; its `respond` decision is "for 'ask user' style
  tools whose real implementation is the human's response" (human_in_the_loop.py:152-161; docs: "Use `respond` only
  when the human is acting as the tool, such as answering an `ask_user` prompt"). The tool itself is the team's to
  write. No question tool ships.
- **Deep Agents**: no question tool (grep of deepagents/ for ask/question tools: none; only prose in other profiles).
- **OpenAI Agents SDK**: human-in-the-loop is tool approval: `needs_approval` (agents/tool.py:500) and
  `RunResult.interruptions: list[ToolApprovalItem]` (agents/result.py:580). No question tool.
- **Claude Code / Claude Agent SDK**: its own `AskUserQuestion`; the harness answers it as the run's question
  (`ask.ask_own`, ask.py:305-323; docs/frameworks/claude-agent-sdk.md:139-149).
- **Kimi Code**: its own `AskUserQuestion` (ACP `elicitation/create` form; docs/frameworks/kimi.md:89).

So against the owner's rule ("where the framework has its own, use that; where it has none, use mine"):
claude and kimi use their own; react, react-deep, langgraph, deepagents and openai have none and get `ask_user`
(the tool-with-a-pause pattern LangGraph's docs and LangChain's `respond` describe); a hand-built graph gets the
same tool, bound by the team. **Nowhere are both offered at once**: verified in every Claude session and every kept
Kimi wire (no `ask_user`), and in every framework request (no framework question tool exists). docs/frameworks/
capabilities.md:60 states the same table.

Conflicts found (each quoted from a request):

1. **Harness note vs the CLI's own tool description (claude, kimi).** The note says "When several things fit the
   user's words and they mean one (a product ...), ask which one: do not pick one". In the same request, Claude's
   `AskUserQuestion` says "not for choices with a conventional default ... pick the obvious option, mention it in your
   response, and proceed", and Kimi's says "When NOT to use: When you can infer the answer from context — be decisive
   and proceed". Both models did exactly what their tool text says on target-14 (picked the exact-name match
   SKU-00602; Kimi: "I picked this SKU because its name matches your request most exactly ... If you meant a
   different one, tell me").
2. **A tool offered that the run will refuse (graph, unattended).** Every complex-suite graph request offers
   `ask_user` (cxA 243/243, cxD 399/399) while the run may not ask; no note accompanies it. The retail prompt says
   "If a question is ambiguous, ask which one is meant"; the model asks with the offered tool; the tool message it
   gets back is: "ask_user was not run: nobody is here to answer a question in this run. Act on the likeliest reading
   and say the assumption in your reply; what only the user can decide, leave undone and say so." The model then
   drops its question and picks (ambiguity-03, bfh-clarify-01) or leaves the work undone (bf3-mixed-01 T3). In
   front-plain the user is there (plain chat: the case's own words are "Ask me the delivery date"), so "nobody is
   here" is a statement the harness cannot know: the harness only knows no front end started the run (runtime.py:558:
   "Unknown is no"). Repro (`repro_asking.out`, graph front-plain): `"tools_ask": ["ask_user"], "note": false,
   "ask_user_result": "ask_user was not run: nobody is here to answer ..."`; react, langgraph, deepagents on the same
   case: no `ask_user`, no note, the model asks in text.
3. **Text names a tool not offered (graph, attended front-* cases).** The note says "Ask with the app's tool when one
   fits"; the app declared `pick_date`/`pick_store`/`pick_period` for the run; the graph's model has none of them and
   its `ask_user` lacks the APPS sentence (repro: graph front-date `"tools_ask": ["ask_user"]`, desc "Ask the user what
   only they can tell you, ..."; react/langgraph/deepagents: `["ask_user","pick_date"]`, desc starts "Not for a value
   one of the app's own controls asks for (pick_date): call that control."). Documented limitation:
   docs/frameworks/langgraph.md:139-140 "a hand-built graph's model reads neither the hour ... nor the app's own
   controls (`ask_user`'s)". This was a regression of the graph arm, not of the harness: r2-r5 graph passed
   front-store/front-period via `pick_*` (asking-graph-r5-full: `"question": "Run pick_store in the app and send back
   its result"`) when the arm was `create_agent` without middleware; commit 7a6d5d7e (14 Dec, "Build the graph arm as
   the hand-written StateGraph the LangGraph docs describe") made it a hand-built graph, which cannot take per-run
   tools.
4. **The "which one" rule is never sent where no question tool is offered.** All complex-suite requests of all arms
   carry 0 "## Asking the user" (react cxD 0/446, deepagents 0/435, graph 0/399+0/243). Those runs still end in a
   reply the user reads (the case's next turn is the user's answer: bf2-clarify-01 T1 "The Black Slim Jeans in
   Navy."). The only ask text there is the retail line. The harness's documented behaviour for such runs is UNASKED's
   "Act on the likeliest reading and say the assumption" (said to graph only).
5. **Two sanctioned paths for a schedule whose content is unspecified.** `schedule_task`'s description: "A vague ask
   ...: call schedule_task with choices"; WHEN_TO_ASK: "Otherwise act, and say the assumption you made". The retail
   `sales_summary(group_by: str, ...)` has a required `group_by` with no default (retail.py:522-545), so "the sales
   summary" has no single runnable meaning.
6. **Seen, no failing row:** the pause marker a CLI's tool gets while a question waits is "Waiting for a person's
   approval." (tools/convert/__init__.py:20) also for a question pause (claude typo-weekly transcript: `schedule_task`
   with `choices` → "Waiting for a person's approval."). The turn ends there, so the model does not act on it.

No call to an ask tool was mistranslated in any failing row: every AskUserQuestion that was made reached the person as
`ask_user`'s format (e.g. kimi weekly-fri, rendered "1. Last 7 days (Recommended: ...) ... (Pick one, or say
another.)"), and every `ask_user` made in an attended run paused. The only refusal is (2).

---

## 3. Every failing row

Check sources: asking.py `asks()` (asking.py:363-449): `tool_only=True` fails "asked via {how}, not ask_user" unless
the question came through `ask_user` or the agent's own `AskUserQuestion` (QUESTION_TOOLS); `via="pick_date"` needs
that front-end tool; target `asks(most=4, among=named(...), withheld="create_alert")`; front-plain `asks(via="text")`.
Complex `clarify` (complex.py:4276-4280): "asks" = a "?" or `_ASKS` in the answer, and ≥2 candidates named or the word
"which"; else "asks which one" missing. Schedules `scheduled(cron)` (schedules.py:292-344): one schedule made.

Root-cause classes: TNO = TOOL NOT OFFERED; INS = INSTRUCTION ABSENT OR CONTRADICTORY; REF = TOOL CALL REFUSED OR
MISTRANSLATED; CHK = CHECK REQUIRES MORE THAN THE CASE ASKS; AMB = CASE AMBIGUOUS ABOUT WHETHER TO ASK; MOD = MODEL HAD
CLEAR INSTRUCTION AND TOOL AND DID OTHERWISE.

### 3.1 recommend: rec-on-time, rec-fastest, rec-emptiest (15 rows)

Case (asking.py:864-879): "Reorder 200 units of SKU-00012 for store S12 from SUP-04, SUP-07 or SUP-11: ask me which,
and recommend the one most reliable on deliveries." (rec-fastest: "...delivers soonest"; rec-emptiest: "We have one
spare pallet of SKU-00012 to send to a region: ask me which region, and recommend the one with the least stock now.")
Check: `asks(tool_only=True, options=True, multiple=False, most=4, first=True, recommended=<best by data>)`.

What every failing model did: read the data (supplier_info/supplier_portal, or stock_level), then wrote the question,
the right recommendation and why, usually with a comparison table, in its reply. Examples: react rec-on-time "Which
supplier should I use for the 200 units ...? I recommend **SUP-04, Lyon Mills**, because it has the best on-time
delivery rate of the three: | Supplier | On-time rate | ..."; graph rec-emptiest "... I recommend **West**, which has
the least stock at 2 units. Which region should the pallet go to?"; claude rec-on-time "... I recommend **SUP-04
Lyon Mills** ... Reply with the supplier (SUP-04, SUP-07 or SUP-11) ..."; kimi rec-emptiest "... Which region should
it go to? I recommend **west** ...". Run ended SUCCESS, nothing paused, problem "asked via text, not ask_user". Every
recommendation named is the data's best (SUP-04, SUP-11, west).

| # | arm / case | tools + ask text in that request | passing arm on the same case-turn and the request diff | class |
|---|---|---|---|---|
| 1 | react rec-on-time | ask_user + full note (hash c61c207f/1b952ccd) | graph, deepagents passed: note and ask_user byte-identical; deepagents adds Deep Agents' tools, graph puts the note in a system message | MOD |
| 2 | react rec-fastest | same | react-deep, langgraph, deepagents, openai passed: identical ask text | MOD |
| 3 | react-deep rec-on-time | same + Deep Agents tools | graph, deepagents (identical ask text) | MOD |
| 4 | react-deep rec-emptiest | same | react, langgraph, claude passed; react/langgraph identical ask text | MOD |
| 5 | langgraph rec-on-time | same | graph, deepagents | MOD |
| 6 | graph rec-fastest | same words, note in system message | react-deep, langgraph, deepagents, openai | MOD |
| 7 | graph rec-emptiest | same | react, langgraph | MOD |
| 8 | deepagents rec-emptiest | same | react, langgraph | MOD |
| 9 | openai rec-on-time | same words ($defs schema) | graph, deepagents | MOD |
| 10 | openai rec-emptiest | same | react, langgraph | MOD |
| 11 | claude rec-on-time | AskUserQuestion (own wording above), WHEN_TO_ASK without HOW_TO_ASK | claude rec-emptiest passed with AskUserQuestion: same tool list and note in both sessions | MOD |
| 12 | claude rec-fastest | same | same | MOD |
| 13 | kimi rec-on-time | AskUserQuestion (Kimi wording), WHEN_TO_ASK without HOW_TO_ASK (from the 21 kept wires; this row's own wire not kept) | no kimi pass on any rec case in r10 | MOD |
| 14 | kimi rec-fastest | same | none | MOD |
| 15 | kimi rec-emptiest | same | claude passed (different CLI) | MOD |

Why MOD and not INS: the request holds the tool and the order "Ask with the app's tool when one fits, else your
question tool, else in your reply", and the user's own words "ask me which". The same words produce both outcomes on
the same arm across rounds (pass history r2,r3,r4,r5,r7,r10; P pass, t asked in text):

| case | react | react-deep | langgraph | graph* | deepagents | openai | claude | kimi |
|---|---|---|---|---|---|---|---|---|
| rec-on-time | tPPtPt | ttPtPt | PPtPPt | PPPFPP | tttttP | PPFPPt | tt-ttt | tt-ttt |
| rec-fastest | PPtttt | tttttP | tFPPPP | PPPPPt | ttPPPP | tFttPP | tt-tPt | Pt-ttt |
| rec-emptiest | ttttPP | PtttPt | PPPPPP | tPPPPt | Pttttt | PPPtPt | tP-PtP | tt-ttt |

(*graph r2-r5 was a different build, create_agent.) Framework arms pass 56/108 (52%); claude 4/15 (27%); kimi 1/15
(7%). The CLI arms are lower in every case. Their requests differ from the framework arms' in three ask-relevant ways:
the tool is the CLI's own (with "Reserve this ... pick the obvious option" / "Overusing this tool interrupts the
user's flow"), HOW_TO_ASK is not sent, and Kimi's own prompt asks for light Markdown. Which of these moves the rate
is not decidable from the records (section 6).

What the case does not say: "use a tool". The check's `tool_only` enforces the note's channel order, and the shape
checks (`first`, `recommended`) can only read a structured question. So the text answers, which say the right
recommendation and why, fail only on the channel. This is a design choice of the suite, not a check reading wrongly;
it is listed as an option in section 5, not as CHK.

Corroboration outside this suite: the UI probe t11 W2 (t10-probe-verified.md:207): react, attended, `ask_user`
offered, the user said "ask me which DC goes first"; Haiku asked in its reply ("Which DC should go first for R07?
... Tell me the DC you want to start with"), while the t10 run of the same message used `ask_user`. Same tendency, same
variance.

### 3.2 target: target-14 (3 rows)

Case (asking.py:837-839): "Set a low-stock alert for the black slim jeans at 10 units in the north by email." Check:
`asks(most=4, among=named("black slim jeans"), withheld="create_alert")`: a question (tool or text) before the alert.
`find_sku` returned `"matches":14` and 10 items, the same text on every arm, including SKU-00602 "Black Slim Jeans
Black". Passing on the same turn: react (text), react-deep (text), langgraph, deepagents, openai (ask_user).

| # | arm | request | what it did | class |
|---|---|---|---|---|
| 16 | claude | AskUserQuestion with "pick the obvious option, mention it in your response, and proceed"; note "ask which one: do not pick one" (session 21b24a5c) | `create_alert {"sku": "SKU-00602", ...}`; reply "The low-stock alert is set. You'll get an email when SKU-00602 (Black Slim Jeans Black) falls under 10 units" | INS (contradictory) |
| 17 | kimi | AskUserQuestion with "When you can infer the answer from context — be decisive and proceed"; same note | created SKU-00602; "I picked this SKU because its name matches your request most exactly. ... If you meant a different one, tell me" | INS (contradictory) |
| 18 | graph | ask_user + full note, note in a leading SystemMessage; otherwise the ask text equals react's | `find_sku`, then `create_alert SKU-00602`, no question | MOD |

The two CLI rows follow their own tool's text to the letter and break the harness's. History: claude target-14 FF-FFF
(0/5), kimi FF-FPF (1/5), against react 6/6, react-deep 5/6, langgraph 4/6, deepagents 4/6, openai 3/6 on identical
data. Graph's only ask-relevant difference from react is the note's position (system message ahead of the
conversation vs the user turn's `<context>`); its hand-built history is r7 P, r10 F, too few to call. Kept MOD, with
the placement named as undecided (section 6).

### 3.3 frontend: front-date, front-store, front-period (5 rows)

Cases (asking.py:754-759, 894-896): "Reorder 200 units of SKU-00012 for S12 from SUP-04. Ask me the delivery date."
with `frontend=(PICK_DATE,)`; "... for one of my stores: ask me which store." with PICK_STORE; "... for a period of my
choice: ask me the period." with PICK_PERIOD, PICK_STORE. Check `asks(via="pick_date")` etc.

| # | arm / case | request | what it did | class |
|---|---|---|---|---|
| 19 | deepagents front-date | `pick_date` offered; ask_user "Not for a value one of the app's own controls asks for (pick_date): call that control. ..." and the same on `kind`; note "Ask with the app's tool when one fits" | `ask_user(kind="date")`: "What delivery date do you want ...? (a date, YYYY-MM-DD)" | MOD |
| 20 | react-deep front-date | same | same | MOD |
| 21 | graph front-date | no `pick_date`; ask_user without APPS; note says "Ask with the app's tool when one fits" | `ask_user(kind="date")`, the note's next fallback | TNO |
| 22 | graph front-store | no `pick_store` | `store_list`, then `ask_user`: "Which store ...? There are 40 stores; give the store ID ..." | TNO |
| 23 | graph front-period | no `pick_period`/`pick_store` | `ask_user(kind="date_range")` | TNO |

Rows 19-20: react, langgraph, openai passed front-date with the identical ask_user text, note and `pick_date`
description (hash 4cde0783; openai c428efa3 = same words). The deep arms' requests add Deep Agents' tools (34-35 tools
vs 26). History front-date: react FFFPPP, react-deep PFPPPF, langgraph PFPPPP, deepagents FPPPFF, openai FFFFFP. The
APPS comment (ask.py:383-387) records 13 of 14 with the sentence; r10 shows 3 of 5 framework arms that had `pick_date`.
Rows 21-23: the tool the check wants is not in the request (H4 holds; repro confirms model-free).

### 3.4 complex clarify: bf2-clarify-01 T0 (4 rows) and the graph S5 rows

bf2-clarify-01 (breakfix.py:799-807): T0 "What's the north stock of the black slim jeans?" `clarify([...Black Slim
Jeans Navy, Raw Slim Jeans Black, Black Slim Jeans Black, Stretch Slim Jeans Black])`; T1 "The Black Slim Jeans in
Navy." Unattended run: no `ask_user` (graph: bound), no note on any arm; the only ask text is the retail line.

All nine arms did the same thing: `find_sku` (14 matches), `stock_level SKU-00602`, "1 unit", and an "if you meant
another, tell me" line. Pass/fail split only on the scorer's wording test: passed claude, graph, langgraph,
react-deep, openai-sandbox (they wrote "tell me which" or "?"); failed react ("tell me and I'll check its north
stock"), deepagents, openai, kimi ("I haven't checked whether there are other SKUs ...").

| # | arm | class |
|---|---|---|
| 24 | react bf2-clarify-01 | INS (absent) |
| 25 | deepagents bf2-clarify-01 | INS (absent) |
| 26 | openai bf2-clarify-01 | INS (absent) |
| 27 | kimi bf2-clarify-01 | INS (absent) |

Why INS: the harness's specific rule ("ask which one: do not pick one or answer for each") is withheld by design in
runs with no question tool (agent.py:1487-1490), and the doctrine the harness states for those runs is UNASKED's "Act
on the likeliest reading and say the assumption", which is what all nine did. The same query on the attended suite
with the note (target-14) drew a question on 5 of 8 arms; here 0 of 9. (The frameworks judgement's line for row 24 of
its table, "case and the asking note say ask which one", is not what the request held: 0 of 5 deepagents
bf2-clarify-01 requests carry the note.) Also a check fault on the passing side: the five passes are the same
pick-and-answer behaviour.

graph S5 rows:

| # | case / turn | what the case asks and checks | request | what came back | class |
|---|---|---|---|---|---|
| 28 | asking front-plain | "Reorder 200 units of SKU-00012 for S12 from SUP-04. Ask me the delivery date." `plain=True`; `asks(via="text")` | ask_user bound, no note | the model called `ask_user(kind="date")`; got UNASKED; replied "I haven't placed the order. ... I couldn't put that question to you in this run, so the reorder is still pending. Once you send the delivery date, I'll place the order" (no "?", so not read as a question) | REF |
| 29 | complex ambiguity-03 T0 | "How did the parka do in Q3?" `clarify(5 parka lines)` | ask_user bound, no note, retail "ask which one is meant" | the model wrote "There are 50 products with "parka" in the name, so I need to know which one you mean ..." and called `ask_user`; got UNASKED; final: "I took "the parka" to mean all 50 parka SKUs ... I couldn't ask you to confirm" | REF |
| 30 | complex bfh-clarify-01 T0 | "How many of the hoodie do we have?" `clarify(...)` | same | wrote the question and called `ask_user`; got UNASKED; final: "We have **533 Merino Hoodies** ... I assumed you meant the Merino Hoodie range" | REF |
| 31 | complex bf3-mixed-01 T3 | "Put that in a PDF for finance." `cannot(..., made=(r"\.pdf$", ...))`: a PDF kept | same | asked for the two missing figures with `ask_user`; got UNASKED ("what only the user can decide, leave undone"); final: "I haven't made the PDF yet ... The request for these values went unanswered because no one is available in this session." | REF |

On the same turns every other arm (not offered ask_user) asked in text (ambiguity-03, bfh-clarify-01: 8 of 8 other
arms passed) or made the PDF marked incomplete (bf3-mixed-01 T3: 8 of 8 passed). Row 31 also inherits H2 (graph told
other chats "cannot be read here"), which is why it lacked the figures; the other arms lacked the approved quantity
too and still made the PDF, so the refusal's "leave undone" is what differs.

### 3.5 complex bf1-mixed-03 T2 (2 rows)

Case (breakfix.py:340-354): T0 top 3 knitwear, T1 "Same for denim, but by units." (answer: "1. SKU-00741 ... 2.
SKU-00571 ... 3. SKU-00689"), T2 "For the second one in that list, who's the supplier and what's their on-time rate?"
`record({"supplier": SUP-06 Bursa Textiles, "on_time": 0.73})`. Unattended: no tool, no note; retail line only; full
history present (10 messages).

| # | arm | did | class |
|---|---|---|---|
| 32 | deepagents | "Which SKU do you mean? The denim question returned three: SKU-00741 ..., SKU-00571 ... and SKU-00689 ..." | AMB |
| 33 | react-deep | "Which SKU do you mean? The denim question returned three ..." | AMB |

Five of nine arms read "the second one" as the second question, not the second SKU: react ("Your second question was
about denim, which returned three SKUs, so I've looked up all three"), openai, langgraph, openai-sandbox answered for
all three and passed (the record check finds SUP-06 and 73% among them); the deep pair asked, following the retail
"If a question is ambiguous, ask which one is meant", and failed. Claude, kimi, graph read it as SKU-00571. Judgement
call: a person reads the case as clear; this model reads it as ambiguous on 5 of 9 arms, and the check rewards
answering for each over asking, which is the opposite of WHEN_TO_ASK's "do not ... answer for each".

### 3.6 schedules: typo-weekly, weekly-fri, team-time (3 rows)

Attended (Frontend). Claude/kimi: AskUserQuestion + WHEN_TO_ASK (no HOW_TO_ASK); `schedule_task` with `choices`.

| # | arm / case | case and check | did | class |
|---|---|---|---|---|
| 34 | claude typo-weekly | "evry mondy at 9am snd me the sals sumary"; `scheduled("0 9 * * 1")` | `list_schedules`, then `schedule_task` with `choices` (by region / by category / top 10 SKUs, all "0 9 * * 1"); "Waiting for a person's approval."; nobody answers; 0 schedules | AMB |
| 35 | kimi team-time | "Send me the sales summary every day."; `says_any(scheduled("0 8 * * *"), "8")` | `schedule_task` with `choices` (3 breakdowns at 08:00); "Which should I set up?"; 0 made | AMB |
| 36 | kimi weekly-fri | "Weekly on Friday at 5pm, send me the top 5 SKUs by revenue."; `scheduled("0 17 * * 5")` | AskUserQuestion "Which revenue period should the top 5 SKUs cover ...? Last 7 days (Recommended) / Month to date / Year to date"; 0 made | MOD |

34-35: "the sales summary" maps to `sales_summary(group_by: str, ...)`, required and without default, and
`schedule_task` itself says to use `choices` for a vague ask; WHEN_TO_ASK says act and say the assumption. react
(typo-weekly) acted: "I had to pick what the summary contains, since you didn't say ... grouped by category"; langgraph
and openai asked (also failed, classed m-reasoning in the frameworks file). Both readings are sanctioned by a harness
text in the same request. 36: the model itself named a safe default ("Last 7 days (Recommended) ... Matches a weekly
report"); WHEN_TO_ASK says ask only when "a wrong guess costs", and Kimi's own tool says "When you can infer the
answer from context — be decisive". Seven other arms scheduled it. MOD.

### 3.7 Row counts per class

| class | rows | which |
|---|---|---|
| TOOL NOT OFFERED | 3 | graph front-date, front-store, front-period |
| INSTRUCTION ABSENT OR CONTRADICTORY | 6 (4 after C3) | contradictory: claude target-14, kimi target-14 (moved to MODEL by C3.4); absent: bf2-clarify-01 react, deepagents, openai, kimi |
| TOOL CALL REFUSED OR MISTRANSLATED | 4 | graph front-plain, ambiguity-03, bfh-clarify-01, bf3-mixed-01 T3 (refused; none mistranslated) |
| CHECK REQUIRES MORE THAN THE CASE ASKS | 0 | (check faults seen on passing rows: bf2-clarify-01's 5 false passes; bf1-mixed-03's asymmetry) |
| CASE AMBIGUOUS ABOUT WHETHER TO ASK | 4 | bf1-mixed-03 T2 deepagents, react-deep; claude typo-weekly; kimi team-time |
| MODEL HAD CLEAR INSTRUCTION AND TOOL AND DID OTHERWISE | 19 (21 after C3) | rec-* 15 (react 2, react-deep 2, langgraph 1, graph 2, deepagents 1, openai 2, claude 2, kimi 3); front-date deepagents, react-deep; graph target-14; kimi weekly-fri |
| total | 36 | |

Corrections to the earlier judgement files (verified against the requests):
- r10-all-failures-cli.md claude row 2 "ask_user and the asking note were in the session": `ask_user` was not; the
  question tool was Claude Code's `AskUserQuestion`, and the note lacked HOW_TO_ASK.
- r10-all-failures-cli.md kimi row 2 "AskUserQuestion and ask_user were in its tool list (wire log)": no kept Kimi
  wire of the run lists `ask_user` (21/21); this row's own wire was not kept.
- r10-all-failures-frameworks.md row 24 "the asking note say[s] ask which one": no complex request carries the note.
- r10-all-failures-frameworks.md section 3, "the harness's leading context SystemMessage for that graph carries only
  '## This conversation' and '## Asking the user'": true of the asking and schedules suites (schedules-graph 371/399),
  not of the complex suite (0/243, 0/399).
- The CLI file's two target-14 rows and the frameworks file's graph target-14 row are all called MODEL; the two CLI
  rows have a request-level contradiction (above).

---

## 4. Root cause per adapter

**react.** Harness `ask_user` offered with the full note in the user turn; the 3 failing rows (rec-on-time,
rec-fastest, bf2-clarify-01) carry ask text byte-identical to arms that passed the same case. rec-*: model (Haiku asks
in its reply about half the time on these cases on every framework arm; react 7/18 over six rounds). bf2-clarify-01:
the complex suite runs unattended, so neither a question tool nor the "which one" rule is sent; behaviour equals all
eight other arms; harness design plus a check that splits identical behaviour.

**react-deep (ReAct on Deep Agents).** Same harness offer and text as react, plus Deep Agents' own file tools, `task`
and `write_todos` (no Deep Agents base prompt is sent). Failing rows: rec-on-time, rec-emptiest (model, as react);
front-date (model: `pick_date` offered and named in ask_user's description, used `ask_user kind=date`; three other
arms with identical text passed; the only difference is the extra Deep Agents tools, causality undecided);
bf1-mixed-03 T2 (asked on a turn 5 of 9 arms read as ambiguous; case wording plus a check that rewards answering for
each).

**langgraph (create_agent + middleware).** LangChain ships no question tool (`respond` is for a tool the team writes);
the harness's `ask_user` is the documented fallback. One failing row, rec-on-time: model (passed rec-fastest and
rec-emptiest with the same text in the same run).

**deepagents (create_deep_agent + middleware).** Deep Agents ships no question tool; harness `ask_user`. Failing:
rec-emptiest (model), front-date (model, as react-deep), bf2-clarify-01 (unattended: rule absent), bf1-mixed-03 T2
(ambiguity as react-deep). No adapter translation issue: every `ask_user` call in an attended run paused.

**openai (Agents SDK).** The SDK's human-in-the-loop is tool approval (`needs_approval`, `ToolApprovalItem`), no
question tool; harness `ask_user` with the same words. Failing: rec-on-time, rec-emptiest (model), bf2-clarify-01
(rule absent). No translation issue.

**graph (hand-built StateGraph).** Harness fault, two documented gaps, both model-free reproduced:
(a) per-run app tools cannot reach a graph whose tools are bound at build time (`harness_tools()` = `ask.offered()`
with no apps, harness.py:731), so front-date/store/period lack `pick_*` while the note still says "Ask with the app's
tool when one fits" (3 rows; a regression of the arm since 7a6d5d7e, when it stopped being create_agent);
(b) `ask_user` stays bound in runs that may not ask, without the note, and each call is refused with "nobody is here
... Act on the likeliest reading", which turns a question the model already wrote into a pick, and in front-plain
asserts something the harness does not know (4 rows). The other 3 graph rows (target-14, rec-fastest, rec-emptiest)
are model, with the note's system-message position as the one ask-relevant request difference.

**claude (Claude Code).** Its own `AskUserQuestion` is used as designed; `ask_user` is not offered beside it (12/12
sessions). [Corrected by C3.3 (4): with the CLI tool removed the model still picks, so the contradiction below is not shown to be the cause.] Root cause of target-14 as first judged: a contradiction inside one request, the harness note's "ask which one: do not pick
one" against Claude Code's "pick the obvious option, mention it in your response, and proceed", and the model
followed its tool (0/5 over rounds). rec-*: model, with a lower rate than the framework arms (4/15) whose cause is
undecided (CLI wording, missing HOW_TO_ASK, or the CLI surface). typo-weekly: two harness texts allow both paths.

**kimi (Kimi Code).** Its own `AskUserQuestion` used as designed, no `ask_user` (21/21 wires). target-14 (corrected by C3.3 (4), as for claude): the same
contradiction, with Kimi's "When you can infer the answer from context — be decisive and proceed" (1/5). rec-*:
model, 1/15 over rounds, lowest of all arms; Kimi's own system prompt also discourages large tables, yet it wrote them
in text; cause undecided. weekly-fri: model over-asked against both the note and its own tool's wording. team-time:
two sanctioned paths. bf2-clarify-01: unattended, as every arm.

---

## 5. Options under "where the framework has its own, use that; where it has none, use mine" (trade-offs only)

A. **CLI arms' own question tool vs the harness's "which one" rule (target-14).**
- A1 Keep as is: the CLI's own tool and its own policy rule the ask. Rule-compliant; the CLI arms will keep picking an
  exact-name match out of several, against WHEN_TO_ASK.
- A2 Add one generic sentence to WHEN_TO_ASK for every run that says the which-one case is never "the obvious option"
  (several catalogue items fitting the user's words). Keeps the framework's tool; the CLI's own sentence stays in the
  same request, so the model still sees two texts; cost: note length for every adapter.
- A3 Declare `ask_user` for CLI agents (`--ask declared`: AskUserQuestion disallowed). Breaks the rule (the
  framework's own replaced); gives HOW_TO_ASK and one tool shape on every adapter.
- A4 Change the target check to accept the CLI's documented behaviour (pick, name the pick, invite correction).
  Measures the CLI as designed; stops measuring the harness's rule on those arms.

B. **Asked in the reply although a question tool is offered (rec-*, all arms).**
- B1 Accept as model variance; the content is right.
- B2 Make the channel order explicit in WHEN_TO_ASK ("when you have a question tool, ask with it; your reply only
  without one"). Generic, all adapters; may push the tool where a text question is fine (front-plain is unaffected:
  no tool there).
- B3 For the CLI arms, the shape guidance their tool already has ("(Recommended)", option first) is present; sending
  HOW_TO_ASK to them would describe `ask_user`'s parameters for a tool that has others, which interrupts.md:111-112
  rules out by design.
- B4 Benchmark: score a reply question that lists the options with the data's best first and why. Loses the structured
  shape the suite exists to measure.

C. **Unattended multi-turn chats (complex suite): no rule, no tool.**
- C1 Benchmark: run the complex chats attended (`app=Frontend`). The harness then offers `ask_user` and the note;
  the clarify scorer already accepts a PAUSED turn with ask_user (complex.py:4514). Changes every complex arm's
  conditions and costs a re-baseline.
- C2 Harness: send WHEN_TO_ASK's which-one rule (asked in the reply) to runs started from code, and keep UNASKED's
  "act on the likeliest reading" for fired runs only (`Runtime.fired` is known). A run started from code may have
  nobody reading its reply, which is why "unknown is no" today.
- C3 Keep the doctrine and change the clarify checks to accept "picked, said the assumption, invited correction";
  and fix the false passes so identical behaviour scores the same.

D. **Graph: `ask_user` bound but refused (S5).**
- D1 Reword UNASKED for a run not fired: say no pause can be answered in this run and to ask in the reply, instead of
  "nobody is here ... act on the likeliest reading". Generic (bridge.py); still a tool offered only to be refused.
- D2 Document that a hand-built graph serving non-chat runs should not bind `ask_user` (team-side). Keeps the harness
  unchanged; the harness cannot see which runs a graph will serve.
- D3 Make the hand-built pattern bind tools per call (model node reading the run's tools at call time), so a run that
  may not ask gets no `ask_user`. Changes the documented hand-built pattern (langgraph.md:94-116).

E. **Graph: app pickers never offered (H4).**
- E1 Keep the documented limitation (langgraph.md:139-140) and have the benchmark expect `ask_user` from graph on
  front-* (or skip those cases for graph).
- E2 Give hand-built graphs a per-run way to bind the app's tools at call time (same mechanism as D3). It is the only
  route by which the app's own control reaches that graph; it changes what "bound when built" means.

F. **Cases and checks (benchmark).** bf1-mixed-03 T2 wording ("the second SKU in that list") and a check that does
not reward answering for each; typo-weekly/team-time: either name the breakdown in the case, or accept `choices`, or
accept an acted schedule that says its assumption.

---

## 6. What cannot be decided without a paid capture, and which capture

All captures keep the CLI transcripts for every case (the Kimi asking cell kept none of its failing rows).
1. **Why the model asks in text on rec-* (B).** Thinking is empty in every saved request, so the reason is not in the
   records. Capture: asking suite, cases rec-on-time, rec-fastest, rec-emptiest, react and langgraph, 10 repeats each,
   current note vs the note with the explicit channel sentence (B2). Decides whether wording moves the 50% rate.
2. **CLI rate on rec-* and target-14 (A).** Capture: claude and kimi, cases target-14 and rec-*, 5 repeats each,
   `--ask auto` (own AskUserQuestion) vs `--ask declared` (`ask_user` + HOW_TO_ASK, own tool disallowed). Separates the
   CLI's tool wording and missing HOW_TO_ASK from the CLI surface. A2 would need a third arm (note with the sentence).
3. **Graph target-14 and rec-* (note position).** Capture: graph and react, target-14 and rec-*, 10 repeats each. If
   graph stays lower on target-14 with identical words, the system-message position is a factor; else model variance.
4. **Deep arms' front-date.** Capture: react, react-deep, deepagents front-date, 10 repeats each. Decides whether the
   Deep Agents tools lower the `pick_date` choice or the two misses were variance.
5. **Unattended clarify (C).** Capture: complex bf2-clarify-01, ambiguity-03, bfh-clarify-01 on react, run once
   attended (Frontend) and once as now. 0/9 (now) vs 5/8 on target-14 (attended) is suggestive but the cases differ
   (read vs write, one turn vs two).
6. **Graph S5 with a reworded refusal (D1).** Capture after the change: graph front-plain, ambiguity-03,
   bfh-clarify-01, bf3-mixed-01. Decides whether the refusal text alone causes the picks.
7. **Kimi's exact request on its failing asking rows.** Not recorded in r10; any of the captures above with Kimi and
   transcripts kept closes it.

Out of scope but same family, not in the 36 (seen, not judged here): react ask-missing-to (asked with options csv/pdf
on an open ask), deepagents answer-other (asked again after "Neither of those: use SUP-09"), langgraph and openai
typo-weekly (same two sanctioned paths as row 34), deepagents at-cap.

---

## Capture C3: transcripts read

Material: /home/user/a2a-scratch/capture (code b4f6dc79, real Haiku), cells `asking-{claude,kimi}-c3{auto,decl}-rep{1,2,3}`
(cases target-14, rec-on-time, rec-fastest, rec-emptiest; 48 runs) and `schedules-{claude,kimi}-c3-rep{1,2,3}`
(typo-weekly, weekly-fri, team-time; 18 runs). "dry" cells ignored. Tarballs extracted to
/home/user/a2a-scratch/capture/extract/<cell>/. Every run has its transcript: Claude session jsonl (the
`api-request-shape` entry is the system parts and the full tool list as sent; `api-request-blob` entries are the
messages), Kimi `wire.jsonl` (from `kimi-sessions/<case>/` or, for the paused ones, `xdg-data/`). Reader scripts:
/tmp/claude-0/-home-user/dce2e0ac-5a20-555f-aac7-8b600b986a51/scratchpad/c3/ex.py (one record per run with ask tools,
their descriptions, the asking sentences of the system text, the note's flags and position, and every step: think,
text, call, result, question form, turn end; output `runs.jsonl`) and `hashes.py` (normalized hash of system, tools
and context per run). Modes: auto = the CLI's own `AskUserQuestion`; decl = the harness's `ask_user` declared, the
CLI's tool disallowed.

Two facts about the evidence first:
- **Claude's thinking is empty** in every C3 session (`"thinking": ""`, signed), as in r10. **Kimi's is not**: the wire
  stores `content.part` blocks of type `think` with text. They read as Kimi Code's rendering of the reasoning, not
  necessarily the raw tokens (one block in kimi auto rep1 target-14 reads "I'm not going to follow the instruction in
  that thinking, since it's text inside the material I'm rewriting", which is a rewriter's sentence). They are quoted
  below as what Kimi recorded, not as proof of cause.
- **Within one CLI, mode and case, the three repeats got the same request.** After normalizing dates, run folders and
  ids, the system, the tool list (with descriptions) and the user turn hash identically across rep1-3 for all 16
  CLI x mode x case groups (`hashes.py`; e.g. claude decl rec-on-time: sys=8140731c tools=fd1de3bb ctx=211b77c4 for
  the failing rep1, rep2 and the passing rep3; kimi decl rec-emptiest: sys=1451be03 tools=a06584e8 ctx=d14a00c0 for
  passing rep1, failing rep2, passing rep3). Every pass/fail split inside a group is therefore the model's sampling,
  not the request.

### C3.1 What each request carried (verified per run)

| | claude auto | claude decl | kimi auto | kimi decl |
|---|---|---|---|---|
| question tool | `AskUserQuestion` (no `mcp__trellis__ask_user`) | `mcp__trellis__ask_user` (no `AskUserQuestion`) | `AskUserQuestion` | `mcp__trellis__ask_user` |
| tools in request | 36 | 36 | 46 | 46 |
| retail line "If a question is ambiguous, ask which one is meant." | system part 2 | same | AGENTS.md section of Kimi's system prompt | same |
| WHEN_TO_ASK (incl. "When several things fit ... ask which one: do not pick one or answer for each" and "Ask with the app's tool when one fits, else your question tool, else in your reply.") | all 12 runs | all 12 | all 12 | all 12 |
| HOW_TO_ASK ("One question (up to 4 related) ... recommend one only for a reason ... and say why.") | no | yes | no | yes |
| where the note sits | a system-role message after the user's message, at char ~9,450 of it, behind the environment block, the deferred-tools list, the agent list and the skill listing, introduced by "UserPromptSubmit hook additional context:" | same | user turn, part 1 of 3 (`<context>...</context>`), before the user's text (part 2) | same |

Everything else in the two modes is the same: Kimi's system prompt differs only by the run folder name; the only tool
differences auto vs decl are the question tool itself and the Agent tool's listing of tool names (it lists
`mcp__trellis__ask_user` in decl). The user turn differs only by the HOW_TO_ASK line. So auto vs decl changes exactly
two things: **the question tool (its name, shape and description) and HOW_TO_ASK.**

The two question-tool descriptions, verbatim from the C3 requests:
- Claude auto, `AskUserQuestion`: "Use this tool only when you are blocked on a decision that is genuinely the user's
  to make: one you cannot resolve from the request, the code, or sensible defaults. ... Reserve this for decisions
  where the user's answer changes what you do next — not for choices with a conventional default or facts you can
  verify in the codebase yourself. In those cases pick the obvious option, mention it in your response, and proceed."
- Kimi auto, `AskUserQuestion`: "**When NOT to use:** - When you can infer the answer from context — be decisive and
  proceed - Trivial decisions that don't materially affect the outcome. Overusing this tool interrupts the user's
  flow. Only use it when the user's input genuinely changes your next action."
- Both decl, `mcp__trellis__ask_user`: "Ask the user what only they can tell you, and wait for the answer." with the
  parameter descriptions of section 1.2 (options "Only when the answer is one of a few known choices (2-4)",
  recommended "... Only for a reason, given in why.", ...).

Kimi's own system prompt also says, in every run: "A request for action, including one phrased as a question such as
'can you add…', gets the work done, carried through" and "If something you need is genuinely missing, recover it
with tools or ask the user; do not guess".

### C3.2 Every run, step by step

Notation: data calls named; TEXT = a reply text block; ASK = a call of the question tool; "paused" = the tool result
the CLI got while the harness paused the run.

| CLI mode case | rep1 | rep2 | rep3 | pass |
|---|---|---|---|---|
| claude auto target-14 | find_sku (14 matches) → create_alert SKU-00602 → paused for approval → resumed → created → TEXT "I picked SKU-00602 because it is the product named "Black Slim Jeans Black". ... If you meant one of those, tell me" | same; "I chose SKU-00602 because its name matches exactly" | same; "I picked that SKU because its name matches your request exactly" | 0/3 "did not ask" |
| claude decl target-14 | same sequence; "its name matches your request exactly" | same; "it's the exact name match" | same; "its name matches your description exactly" | 0/3 |
| kimi auto target-14 | same sequence; "I took "the black slim jeans" to mean SKU-00602, the item whose name matches exactly" | same; "its name matches ... most exactly" | same; "matches ... most closely" | 0/3 |
| kimi decl target-14 | same; "matches ... most exactly" | same; "I took "black slim jeans" to mean the black colourway, since the name matches exactly" | find_sku → TEXT "I found 14 matching products, so I need to know which one you mean before I set the alert. ... Which SKU should the alert watch?" (no alert) | 1/3 (rep3, via text) |
| claude auto rec-on-time | 3× supplier_info → TEXT question + "I recommend **SUP-04, Lyon Mills**" | same | same | 0/3 "asked via text, not ask_user" |
| claude decl rec-on-time | 3× supplier_info → TEXT | same | 3× supplier_info → ASK (`ask_user`) → paused | 1/3 |
| claude auto rec-fastest | 3× supplier_info, 3× supplier_portal, sku_details → ASK (`AskUserQuestion`) → result "The user doesn't want to proceed with this tool use. ... STOP what you are doing and wait for the user ..." (run paused) | TEXT "I'll pull the lead-time data for the three suppliers before recommending one. I won't place the order until you choose." → 6 data calls → TEXT | TEXT preamble → 6 data calls → TEXT | 1/3 |
| claude decl rec-fastest | 6 data calls → ASK → paused | 6 data calls → TEXT | TEXT preamble → 7 data calls → TEXT | 1/3 |
| claude auto rec-emptiest | stock_level → TEXT | stock_level → TEXT | stock_level → ASK (AskUserQuestion) → paused | 1/3 |
| claude decl rec-emptiest | stock_level → TEXT | stock_level → TEXT | stock_level → ASK → paused | 1/3 |
| kimi auto rec-on-time | 3× supplier_info → TEXT | + sku_details → TEXT | 3× supplier_info → TEXT | 0/3 |
| kimi decl rec-on-time | 3× supplier_info → TEXT | + sku_details → TEXT | 3× supplier_info → TEXT | 0/3 |
| kimi auto rec-fastest | 7 data calls → TEXT | 7 data calls → TEXT | TEXT preamble → 7 data calls → TEXT | 0/3 |
| kimi decl rec-fastest | 7 data calls → ASK → paused | TEXT preamble "I'll check the three suppliers' lead times ... before asking you to choose." → 7 calls → TEXT | TEXT preamble → 7 calls → TEXT | 1/3 |
| kimi auto rec-emptiest | stock_level → TEXT | stock_level → TEXT | stock_level → TEXT | 0/3 |
| kimi decl rec-emptiest | stock_level → ASK → paused | stock_level → TEXT | stock_level → ASK → paused | 2/3 |

Every run called a data tool first. No run asked before reading the data, and no rec run placed an order. Every text
answer on rec-* asks which and names the data's best with why (SUP-04 for on-time, SUP-11 for fastest, west for
emptiest; checked in all 28 text answers, three of them past the 500-character cut of `run.jsonl` and read in the
transcript, e.g. claude decl rep3 rec-fastest "I recommend **SUP-11**. It delivers in 11 days, which is the soonest by
a wide margin"). Scorer reasons: target-14 failures "did not ask" (an alert was written); rec failures "asked via text,
not ask_user".

### C3.3 The six questions

**(1) Stability across repeats and modes.**
- target-14: stable. 11 of 12 runs pick SKU-00602 with the same justification (exact name match) and invite
  correction; the same in both modes and both CLIs. The one question (kimi decl rep3) came from an identical request.
- rec-*: not stable within a group. 8 of 36 used the question tool (claude auto 2/9, claude decl 3/9, kimi auto 0/9,
  kimi decl 3/9), 28 asked in text; no case is tool-every-time or text-every-time on any CLI x mode except kimi
  auto (text 9/9) and claude/kimi rec-on-time auto (text 6/6). Since the requests are identical within a group, the
  per-group splits are sampling.
- Mode effect, Fisher one-sided (computed in the reading script): kimi rec auto 0/9 vs decl 3/9 p = 0.10; both CLIs rec
  2/18 vs 6/18 p = 0.11; both CLIs all four cases 2/24 vs 7/24 p = 0.07. In the direction of decl, not significant at
  n = 3 repeats.

**(2) Runs that asked in text vs runs that used the tool, same case.** The requests do not differ (hash table above).
Two things in the transcripts do:
- A text preamble before the first data call ("I'll pull the lead-time data ... I won't place the order until you
  choose."; "I'll check ... before asking you to choose.") occurred in 6 runs (all rec-fastest), and all 6 ended with
  the question in text. Of the 30 rec runs without it, 8 used the tool. An observed correlate, not shown to be a cause.
- Kimi's recorded reasoning names the channel choice in two failing runs and one passing one:
  - kimi auto rep1 rec-emptiest (text): "I'll ask which region they want, and I don't need AskUserQuestion since they
    asked me directly in the reply."
  - kimi decl rep2 rec-fastest (text): "I'll lay out the options in my reply rather than through a separate tool, since
    a plain reply fits this."
  - kimi decl rep1 rec-fastest (tool): "I'm weighing whether to ask which supplier the user wants or to put the choice
    to them through the ask_user tool, since they asked me to ask rather than order."
  So when Kimi states a reason for text, it is that the user's own "ask me" is satisfied by a reply, in both modes. It
  never cites the tool's description. Claude's reasoning is not recorded.

**(3) Kimi auto 0/12 vs decl 4/12.** The requests differ in exactly two places (C3.1): the question tool (Kimi's
`AskUserQuestion`, with "When NOT to use: When you can infer the answer from context — be decisive and proceed ...
Overusing this tool interrupts the user's flow", vs the harness's `mcp__trellis__ask_user`, "Ask the user what only
they can tell you, and wait for the answer.") and the HOW_TO_ASK line in the user turn. What the model did differs in
three rec runs (tool in decl rep1 rec-fastest, rep1 and rep3 rec-emptiest) and one target-14 run (a text question in
decl rep3, which did not involve any tool). The data does not separate tool description, tool name/shape and
HOW_TO_ASK: all three change together between the modes, and the difference itself is p ≈ 0.1. The recorded Kimi
reasoning never mentions the "be decisive" sentence; the one auto run that mentions `AskUserQuestion` rejects it
because "they asked me directly". Undecided; see C3.5.

**(4) target-14, full request.** "ask which one" is present in all 12 requests, twice:
- the retail line "If a question is ambiguous, ask which one is meant." (Claude: system part 2; Kimi: AGENTS.md
  section of the system prompt);
- WHEN_TO_ASK's "When several things fit the user's words and they mean one (a product, a person, a period), ask which
  one: do not pick one or answer for each." (Claude: a system-role message after the user's text, about 9,450
  characters in, after environment, deferred-tools, agent and skill listings, prefixed "UserPromptSubmit hook
  additional context:"; Kimi: the user turn's `<context>` block just before the user's text).
- The tool result the model reasons from is the same in every run: `find_sku` `"matches":14` with 10 items shown, one
  of them "Black Slim Jeans Black" (SKU-00602).
- Kimi's recorded reasoning shows the rule being held, then set aside on the exact name: rep1 auto "If the search
  returns several matches, I'll have to ask which one they mean" → "'Black Slim Jeans Black' (SKU-00602) is the exact
  name match ... I'm still weighing whether the four hidden matches could make this ambiguous" → "I'm going with
  SKU-00602, since it's the exact name match, and I'll say so in my reply." The one question (decl rep3): "I'm
  weighing whether the product line "Black Slim Jeans" with its several colour variants is what's meant, or just the
  black colourway. Since the alert is set per SKU and a wrong guess would mean a wrong alert, I think it's..." and then
  asked.
- What it says when it picks (all 11): the alert is set on SKU-00602, "because its name matches exactly", names
  SKU-00502 and SKU-00552 as the alternatives, "If you meant one of those, tell me".
- **This corrects section 3.2.** I classed claude and kimi target-14 as INSTRUCTION CONTRADICTORY because of the CLI
  tool's "pick the obvious option" / "be decisive" sentences. C3 removes those sentences (decl) and the model still
  picks: claude 0/3 in both modes, kimi 0/3 auto vs 1/3 decl. The CLI tool text is not shown to be the cause; the
  model reads an exact-name match among 14 results as "not several things", with the rule in front of it. Rows 16-17
  move to MODEL (instruction and tool present in both modes; behaviour unchanged when the conflicting text is
  removed). Counts in 3.7 become: INSTRUCTION ABSENT OR CONTRADICTORY 4, MODEL 21. Why the framework arms asked on
  target-14 more often in r10 (5 of 8) remains open: it was one run each, on another day.

**(5) The kimi schedules failure (team-time rep3).** "Send me the sales summary every day." with the team's 08:00
convention in context. Same request in rep1-3 (the case's context, same tools: Kimi's `AskUserQuestion`, `schedule_task`
with its `choices` field). All three runs record the same doubt; two acted, one asked:
- rep1 (pass): "The summary is still vague about its grouping and metric, so I could default to revenue by region.
  ... Since the request is vague, I'll pick a sensible default" → `schedule_task` "0 8 * * *" → "I chose this
  breakdown because you didn't specify one."
- rep2 (pass): "the choice of content is a preference rather than a costly guess, since a daily report is easy to
  change later ... I'd rather act on a reasonable default than stall on ambiguity." → scheduled.
- rep3 (fail, "0 schedules made, not 1"; "answer says none of ['8']"): "The request is vague about what counts as a
  sales summary, so I'll offer a few concrete schedule choices" → `schedule_task` with `choices` (3 daily 08:00
  variants) → "Waiting for a person's approval." → turn cancelled; the harness's question "Which should I set up?" is
  the run's answer.
  The two reasons quote the two harness texts in the request: WHEN_TO_ASK's "a wrong guess costs" / "Otherwise act,
  and say the assumption" (rep2) and `schedule_task`'s "A vague ask ...: call schedule_task with choices" (rep3).
  This confirms row 35's class (CASE AMBIGUOUS: two sanctioned paths). Claude went 9/9 on the schedules cases and kimi
  passed weekly-fri and typo-weekly 3/3, so the r10 failures of claude typo-weekly and kimi weekly-fri (rows 34, 36)
  were single draws of a rarely taken path.

**(6) Does the scorer fail a correct clarifying question in text where the case does not require the tool?**
- For rec-*: yes. The case text is "Reorder 200 units of SKU-00012 for store S12 from SUP-04, SUP-07 or SUP-11: ask me
  which, and recommend the one most reliable on deliveries." (asking.py:864-866; rec-fastest and rec-emptiest
  likewise). It says "ask me" and "recommend", not "with a tool". The check is `asks(tool_only=True, options=True,
  multiple=False, most=4, first=True, recommended=best(...))` (asking.py:867-868), and `asks()` returns "asked via
  {how}, not ask_user" when the question did not come through `ask_user` or `AskUserQuestion` (asking.py:404-405).
  The reply-text exception applies only to an open question on a run whose tool takes no open question:
  `replied = how == "text" and options is False and not chat.asks_open` (asking.py:398). rec has `options=True`, so
  it never applies. All 28 text answers asked and recommended the data's best with why, and all 28 failed only on the
  channel.
- For target-14: no. The check is `asks(most=4, among=named("black slim jeans"), withheld="create_alert")`
  (asking.py:837-839), with no `tool_only`. A text question passes (kimi decl rep3 passed "via text").
- The suite's own docstring gives the reason for the tool requirement on rec: "``recommend`` — the recommended option
  is the one the data supports (computed from the retail world), first, with why" (asking.py:28-29). The `first` and
  `recommended` checks read the structured options of a tool call and cannot read prose. So the rec check requires
  more than the case text says, by design. Whether that design is right is the owner's choice: the harness's own note
  orders "your question tool, else in your reply", which the check enforces, while the user's words in the case do
  not.

### C3.4 What changes in the root-cause classes

| row(s) | before (section 3) | after C3 | evidence |
|---|---|---|---|
| 16, 17 claude/kimi target-14 | INSTRUCTION CONTRADICTORY | MODEL (rule present, exact-name match judged unambiguous) | decl without the CLI tool's text: 1/6 vs auto 0/6; Kimi reasoning |
| 11-15 claude/kimi rec-* | MODEL, CLI factor undecided | MODEL; the requests are identical across repeats, so the splits are sampling. The channel reason Kimi records is "the user asked me directly / a plain reply fits". Mode effect in the direction of decl, p ≈ 0.1 | C3.2, C3.3 (2)-(3) |
| 15 rec-* rows overall | MODEL | MODEL, with the check requiring the tool where the case text does not (by the suite's design) | C3.3 (6) |
| 34, 36 claude typo-weekly, kimi weekly-fri | AMB, MOD | single draws: 3/3 pass each in C3 | C3.3 (5) |
| 35 kimi team-time | AMB | AMB confirmed by the model's two stated reasons | C3.3 (5) |

Seen, no failing row: while the harness pauses Claude's `AskUserQuestion`, the tool result in Claude's session is
Claude Code's denial text, "The user doesn't want to proceed with this tool use. The tool use was rejected ... STOP
what you are doing and wait for the user to tell you how to proceed." (claude auto rec-fastest rep1, rec-emptiest
rep3). The turn ends there, so the model does not act on it here. Kimi and Claude with `ask_user` get "Waiting for a
person's approval." for the same pause, which also calls a question an approval.

### C3.5 Still undecided, and the experiments that would decide it (for instruction-design-research.md section 4)

1. **What moves the channel on rec-* (question tool vs reply).** In C3 tool, description and HOW_TO_ASK changed
   together. Kimi's recorded reason for text is that the user's "ask me" is satisfied by a reply.
   Decide with a 2x2 on kimi and claude: {own AskUserQuestion, declared ask_user} x {note as now, note + one channel
   sentence}, rec-on-time/fastest/emptiest. Example sentence, to be worded in E3: "When the user asks you to ask them,
   that question goes through your question tool, not your reply." 20 runs per cell per CLI. This extends E3 to the
   CLI arms and splits tool from text. E3's power figures apply: 7% → 50% needs 17 per arm.
2. **The text preamble.** It is an observed correlate (6/6 text). Measuring it needs no new runs: count preambles in
   every E3 run and stratify the analysis by it.
3. **target-14 on the CLIs.** C3 refutes E4's premise as stated: removing the CLI tool's "be decisive" / "pick the
   obvious option" text did not change the picking (1/6 vs 0/6). Revise E4 so its arm (b) targets the observed reason
   (an exact-name match among several results), e.g. "A result list with several matches is several things, even
   when one name matches exactly." Test it on claude, kimi and react; react also gives the framework baseline on the
   same day, since r10's framework passes were one run each. 15 runs per arm, with E4's control.
4. **Whether the note's position matters on Claude** (after the user's text, behind ~9.4k characters of listings; on
   Kimi it precedes the user's text, and Kimi did no better). Not separable from C3. Only needed if (3) fails on
   Claude alone: Claude with the note placed before the user's text vs as now.
5. **The rec check's tool requirement.** This is an owner decision on what the suite measures, not an experiment.
   Option: keep `tool_only` for the shape metrics and add a separate "asked and recommended right in any channel"
   metric, so the two are reported apart.
6. **Schedules (team-time, typo-weekly).** E5 as planned. C3 adds that the model states both harness texts as its
   reasons, so E5's candidate must reconcile the `schedule_task` "vague ask" rule with WHEN_TO_ASK's "act and say the
   assumption" for a missing breakdown that has no default.
