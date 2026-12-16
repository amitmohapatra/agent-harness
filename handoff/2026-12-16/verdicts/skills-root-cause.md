# Skills: how a skill reaches the model on each adapter, and why the failing r10 rows did not use it

Code: harness main 821adfd8 (read only; my worktree /home/user/ui-skills). The paid run was b4f6dc79. `git diff b4f6dc79 821adfd8` over skills.py, skills_openai.py, adapters/{claude,acp,openai_agents}.py, middleware.py, react.py, sandbox/ and docs/skills.md is empty. The one diff in adapters/langgraph.py adds `framework_tool` and has nothing to do with skills. So what is described here is what ran.

Evidence:
- Run records: /home/user/a2a-handoff/handoff/a2a/out/<suite>-<arm>-r10-<name>/run.jsonl.gz, and run.requests.jsonl.gz (the requests sent; every arm but claude and kimi).
- CLI transcripts, unpacked to my scratchpad from /home/user/a2a-handoff/handoff/a2a/run/skills-{claude,kimi}-r{5,7,10}-full/xdg-data-*.tgz:
  - Claude Code session jsonl, which carries `api-request-shape`: the full system blocks and every tool's description, as sent.
  - Kimi `wire.jsonl`, which carries `profile.bind.systemPrompt` and `llm.tools_snapshot`.
- CLI bundles, read and never run:
  - the Agent SDK's bundled Claude Code 2.1.325 (the transcripts say `"version": "2.1.325"`);
  - Kimi Code 2.8.1, /home/user/kimi281/lib/node_modules/@moonshot-ai/kimi-code/dist/main.mjs.
- Framework sources in /home/user/agent-harness/.venv (python 3.13): deepagents 0.7.38, langchain 1.5.0, openai-agents 0.24.0, claude-agent-sdk 0.2.182.
- Official docs read with curl:
  - code.claude.com/docs/en/skills.md
  - code.claude.com/docs/en/mcp.md
  - docs.langchain.com/oss/python/deepagents/skills.md
  - OpenAI's sandbox Skills: the SDK's own source, agents/sandbox/capabilities/skills.py (no web page read).

No model was called and no CLI was started. Scratch scripts are in /tmp/claude-0/-home-user/dce2e0ac-5a20-555f-aac7-8b600b986a51/scratchpad/sk/ (rows.py, req.py, sysgrep.py, cli_rows.py, tables.py, cl.py) and …/scratchpad/repro/.

The 37 rows:
- r10-all-failures-cli.md: claude 8, kimi 4, openai-sandbox 4, all in skills/reworded.
- r10-all-failures-frameworks.md, cause rank 4: 21 rows.
  - 12 are complex/skill_tables (m-skill-format).
  - 1 is skills/follow follow-steps (deepagents).
  - 8 are skills/reworded (graph 2, langgraph 2, react-deep 2, react 1, openai 1).

## 1. Mechanism per adapter (as the paid requests and transcripts show it)

"When" wording means the exact words that tell the model when to open a skill.

| adapter (paid arm) | listed by | where in the request | opened with (whose tool) | "when" wording the model got (verbatim) |
|---|---|---|---|---|
| react (`ReAct(skills=)`) | harness `skills.told`, `NOTE` (skills.py:126) | system message, after the agent's instructions and before "About schedules" (requests, msg0, 4,439 chars) | harness `load_skill(name[,path])`, plus `list_skills` | "## Skills / Instructions kept for kinds of task, by name. Before you work on a task one of them covers, read it with load_skill(name) and follow it." Tool: "Read a skill's instructions (its SKILL.md) and the files it has; with path, one of its files." |
| react-deep (ReAct on the Deep Agents backend) | the same harness NOTE. No Deep Agents "Skills System" text in the request (sysgrep: only the NOTE) | system msg0 | harness `load_skill`. Deep Agents' `read_file`, `ls` and so on are offered, but no listing names a /skills/ path | same as react |
| langgraph (`create_agent` + `middleware(skills=)`) | harness NOTE (`middleware._skills_after`) | system msg0, after the instructions | harness `load_skill`, `list_skills` | same as react |
| graph (hand-built `StateGraph`, `skills.tools(src)` bound) | harness NOTE, in the harness's leading context SystemMessage | a second system message (msg1). msg0 is the agent's own prompt | harness `load_skill`, `list_skills`. There is no UNBOUND refusal: the benchmark binds them (complex.py:5586) | same as react |
| deepagents (`create_deep_agent(**deep_agent(sandbox, skills=src))`) | Deep Agents' own `SkillsMiddleware` (`SKILLS_SYSTEM_PROMPT`, deepagents/middleware/skills.py:871) over the harness's `/skills/` route | end of the system prompt (9,621 chars) | Deep Agents' own `read_file('/skills/<name>/SKILL.md', limit=1000)`. No harness skill tool is offered (tool list checked) | "1. **Recognize when a skill applies**: Check if the user's task matches a skill's description / 2. **Read the skill's full instructions**: Use `read_file` on the path shown…"; "**When to Use Skills:** - User's request matches a skill's domain…"; "Remember: … When in doubt, check if a skill exists for the task!" Each skill line: "-> Read `/skills/<name>/SKILL.md` for full instructions" |
| openai (plain `Agent`, `skills.function_tools(src)`) | harness NOTE (openai_agents `_instructed`) | system msg0 (instructions) | harness `load_skill`, `list_skills` (function tools) | same as react |
| openai-sandbox (`SandboxAgent`, `skills.openai(src)` = SDK `Skills(lazy_from=TrellisSkillSource)`) | the SDK's own Skills section (agents/sandbox/capabilities/skills.py:939ff). Every one of the 40 skills fits `LISTING_CHARS`, so no harness `REST` note is added (request: "More skills than" absent) | system msg0 (25,304 chars), after the SDK's 16.8k-char default "general computer-use agent" prompt and the agent's instructions | the SDK's own `load_skill(skill_name)`, which stages `.agents/<name>`; then `exec_command cat .agents/<name>/SKILL.md` | "- Trigger rules: If the user names a skill … OR the task clearly matches a skill's description shown above, you must use that skill for that turn." "1) After deciding to use a lazy skill, call `load_skill` for that skill first, then open its `SKILL.md`." Lines read "- stock-cover: … (file: .agents/stock-cover)" |
| claude (`ClaudeAgentOptions(plugins=[skills.claude(src)])`) | Claude Code's own skill listing of the harness's local plugin `trellis` (`skill_listing` attachment) | a mid-conversation **system**-role message placed after the user's question (api-request-blob role "system", messages[1]; 14,671 chars), under "The following skills are available for use with the Skill tool:", 40 `trellis:` lines plus 13 CLI-bundled skills (dataviz, claude-api "TRIGGER — read FIRST…", update-config, …) | Claude Code's own `Skill` tool (allowed up front, see 3a) | Skill tool description (api-request-shape): "Available skills appear in a listing from the system with one-line descriptions. When the task at hand is one a listed skill covers, call this tool first — the skill's instructions load into the turn for you to follow in place of your default approach". The harness's NOTE is absent (grep: 0 in every claude and kimi transcript) |
| kimi (`kimi(skills=src)`) | Kimi Code's own listing (`SKILLS_SECTION_PROSE` in main.mjs). The skills are written to `$KIMI_CODE_HOME/skills` = `<run home>/.agent/skills` (acp.py:2651, 2673) | Kimi's system prompt (`profile.bind.systemPrompt`, 13,421 chars), "### User" scope, after AGENTS.md | Kimi's own `Skill` tool. Its result is "Skill … loaded inline", and the body comes as a `<skill-loaded …>` user message | System prompt: "Identify the skills relevant to your current task and invoke them with the `Skill` tool". Tool: "BLOCKING REQUIREMENT: when a skill from the listing matches the user's request, you MUST call this tool (not free-form text)." |

Every listing was complete in every failing request:
- 40 skills, each with its whole description: the 10 library skills plus the 30 NEAR skills (skills.py:395).
- cli_rows.py found the asked skill's line in every claude and kimi failing session.
- The `sysgrep` and `req.py` checks found the stock-cover line and the open tool in every failing framework request.

## 2. Is it each framework's proper way? Where are two mechanisms active at once?

| adapter | framework's own skills mechanism (source/doc) | what the harness does | verdict |
|---|---|---|---|
| react | none: ReAct is the harness's own | harness tools | the harness fallback, as designed |
| react-deep | Deep Agents has `SkillsMiddleware` (docs: "the middleware … injects the name and description fields into the system prompt … reads the full SKILL.md via read_file") | ReAct's own harness tools. Deep Agents' skills middleware is not used | one mechanism (harness). It is ReAct's choice, not Deep Agents'. See option 6.E |
| langgraph / middleware() | LangChain `create_agent` and LangGraph ship no skills mechanism (grep "skill" in langchain/agents, langgraph, langchain_core: no hit) | harness tools | the fallback, correct by the rule |
| graph | none | harness tools bound by hand | the fallback, correct |
| deepagents | Deep Agents' `SkillsMiddleware` + `read_file` (deepagents/middleware/skills.py; docs.langchain.com deepagents/skills) | serves the route. Neither harness tool nor harness note is added (tests `…deep_agent_lists_every_one_itself` assert "More skills than" absent) | the framework's own, used as documented |
| openai (plain Agent) | the SDK's skills are on `ShellTool` (`ShellToolLocalSkill`, agents/tool.py:1312), a Responses-API tool ("Callers that may invoke this tool on OpenAI Responses models", tool.py:1516). The arm runs on Chat Completions | harness function tools | the fallback, correct for Chat Completions |
| openai-sandbox | SDK `Skills` capability, lazy (`lazy_from`), its own `load_skill` | `skills_openai.TrellisSkillSource`: the source only. The SDK's text and tool are untouched | the framework's own, used as documented. **But see 3d: past `LISTING_CHARS` the harness adds a second mechanism beside it, and the two conflict** |
| claude | Claude Code skills via a plugin and the `Skill` tool. Docs: "the `description` helps Claude decide when to load the skill automatically"; the listing budget is 1% of the window, `SLASH_COMMAND_TOOL_CHAR_BUDGET` | local plugin `trellis`, `skills="all"` (adapters/claude.py `_on`), budget env 100,000 | the framework's own, used as documented. One listing (Claude Code's), one tool (`Skill`), one path (the plugin folder) |
| kimi | Kimi Code's skills folder and `Skill` (main.mjs `SKILLS_SECTION_PROSE`) | writes into its skills folder | the framework's own. One listing, one tool |

Where both mechanisms are active, or one contradicts the other:
- **In the r10 failing rows: nowhere.** Each request carried exactly one listing and one open tool. The harness's NOTE never appeared beside a framework's own listing.
- **Latent, verified model-free: openai-sandbox past the cap (3d).** The SDK listing and SDK `load_skill(skill_name)` sit beside the harness's `REST` note and the harness's `list_skills`. The note says `load_skill(name)`, but the only `load_skill` offered is the SDK's, so `name` is refused.
- **H39, known, outside the skills suite:** openai-sandbox whose shell is the harness's sandbox (modes sandbox and remote). The SDK's `load_skill` answers `.agents/<skill>`, a path absent from `sandbox_exec`'s shell (t9b-full-verified.md §H39, L476/L483). Fix cdf6be3c (2026-12-16 08:41) is in neither b4f6dc79 nor 821adfd8. None of the 37 rows hits it: the skills suite's openai-sandbox uses the SDK's own Docker sandbox and `exec_command`, and `cat .agents/<x>/SKILL.md` succeeds in its passing rows.
- **The claude listing mixes the run's 40 `trellis:` skills with 13 CLI-bundled ones.** Some of the bundled ones carry much stronger trigger text: `claude-api` says "TRIGGER — read FIRST…". They are Claude Code's own (`skills="all"` enables every discovered skill; SDK types.py:2683). This is not a harness skill mechanism, but it is noise in a retail agent's listing.

## 3. Conflicts and stitching faults, checked one by one

**(a) claude**
- **Does `Skill` pause for approval?** No.
  - `give_skills` → `_on` sets `skills="all"`.
  - The SDK then appends a bare `"Skill"` to `--allowedTools` (subprocess_cli.py `_apply_skills_defaults`, lines 504-506).
  - So the CLI never asks, and the `CLAUDE_ASKS` branch for `Skill` (claude.py:2248) is never reached.
  - Repro (ran): …/scratchpad/repro/claude_skill_allowed.py prints `skills after give_skills: all`, `effective allowed_tools: ['Skill']`.
  - The paid log says so 66 times: `CanUseToolShadowedWarning: can_use_tool will not be invoked for: Skill` (log/skills-claude-r10-full.log).
  - docs/frameworks/claude-agent-sdk.md:167-173 states the same. `CLAUDE_ASKS∋Skill` matters only for options that do not turn skills on.
- **What the model saw when it called Skill:** "Launching skill: trellis:reorder-quantity", then a user message "Base directory for this skill: /home/user/a2a-handoff/…/trellis-skills-…/skills/reorder-quantity / # Reorder quantity …" (session for "How much SKU-01517 should we order again?").
- **In the 8 failing claude rows, Skill was never called** (cli_rows.py). Nothing paused and nothing was refused.
- **Truncation:** none. All 40 lines carry descriptions; the listing is about 3k characters of skills, far under the 30,000 default and the 100,000 the harness sets.
- **Script paths:** rules.md and tiers.md were read through `Read` at the plugin's absolute path in passing rows (supplier-lead-time, markdown-price). No failing row involves a script.

**(b) kimi**
- **How skills travel:** not over ACP. The harness writes them into Kimi's own home skills folder before each attempt (acp.py RunHome.skills, 2673-2689).
- **Is the listing in its transcript?** Yes, in the system prompt: "### User / - stock-cover: How to tell whether a SKU's stock is running low (days of cover)."
- **What opens a skill:** `Skill`. Kimi asks for approval, the harness approves it (`permission.record_approval_result Skill approved`), and the result says "Skill "supplier-scorecard" loaded inline", with the body in `<skill-loaded …>`.
- **In the 4 failing kimi rows, Skill was never called.**

**(c) deepagents / react-deep**
- deepagents uses only Deep Agents' `read_file`. Every reworded r10 row read `/skills/<name>/SKILL.md` with limit 1000, and the result came back whole: follow-steps' tool result is "@@ lines 1-18 of 18 @@ … Follow these steps in this order, one tool call at a time".
- react-deep uses only the harness's `load_skill`. Its request has no /skills/ listing, and the model never tried `read_file` on a skill.
- Both work. Neither arm offers two ways to open a skill.

**(d) openai / openai-sandbox**
- **In r10, openai-sandbox got the SDK listing only** (40 of 40; no REST note; no harness `list_skills` or `load_skill`).
- **Past `LISTING_CHARS` (model-free repro, ran):** …/scratchpad/repro/test_sandbox_two_load_skills.py, run with 5,000 skills through `tests.integration.test_skills_given_once.thousands`. It prints:
  - first-call tools `[… 'list_skills', 'exec_command', 'write_stdin', 'load_skill']`;
  - one `load_skill`: the SDK's ("Load a single lazily configured skill into the sandbox…");
  - the system text holds the SDK listing (1,800 lines) **and** the harness REST note ("More skills than your skills listing shows … load_skill(name) reads one");
  - a model call `load_skill({"name": "wire-dispute"})`, as the note says, answers "load_skill was not run: missing required argument(s): skill_name".
  - The harness's own `load_skill` (skills.py `_rest` → `SkillTools(given).resolve()`) shares the SDK tool's name and is not offered.
  - With `skill_name`, the SDK tool does load an unlisted skill: …/repro/test_sandbox_unlisted_load.py prints "body read: True".
  - So this is a naming conflict: a harness note that names an argument the offered tool does not take, and a harness tool shadowed by name. The existing test (`…lists_what_fits_and_finds_the_rest`) plans only `list_skills`, so it does not catch this.
  - Not active in any r10 row (40 skills).
- **Plain openai:** harness tools only.

**(e) hand-built graph, the UNBOUND refusal.** It fires only for a graph that carries skills but binds neither skill tool (skills.py:155; test `test_a_graph_with_fixed_tools_carrying_skills_and_no_skill_tool_is_refused_at_wrap`, ran: passed). The benchmark binds `sk.tools(skills)`, so it did not fire. The r10 graph requests offer both tools.

**(f) Sub-agents.**
- ReAct's helpers get the two tools (docs/skills.md table).
- The deepagents arm gives its named general-purpose helper `skills=route["skills"]` (complex.py:5561-5562). This matches the Deep Agents docs: "Custom subagents: Do not inherit … Add a skills parameter".
- Claude Code's own subagents were not examined.
- No call in the 37 rows went to a sub-agent (no `task` or `Agent` call in any of them). So this did not matter here.

**(g) SKILLS_CHANGED** (claude.py:481, 1001). It closes a live Claude session whose skills changed between turns. Every one of the 37 rows ran on unchanged skills: single turns, or two turns with the same pinned set. It is not involved.

## 4. The 37 rows

Labels used for the cause:
- NOT LISTED;
- TRUNCATED or UNCLEAR;
- OPEN FAILED or PAUSED;
- WRONG PATH;
- READ NOT FOLLOWED;
- NEVER OPENED;
- WRONG SKILL: the right skill was never opened, another one was.

For the NEVER OPENED and WRONG SKILL rows, the "when" wording that arm carried is in section 1.

### 4a. skills/reworded and skills/follow (25 rows). The listing line is quoted once per arm

| # | arm | case | listed? (line) | open-skill call | what came back | what it did instead | cause |
|---|---|---|---|---|---|---|---|
| 1 | claude | everyday-stock-cover "Is SKU-01517 about to run out?" | yes, "- trellis:stock-cover: How to tell whether a SKU's stock is running low (days of cover)." | none | – | stock_level, demand_forecast, sku_details, sales_summary, demand_forecast | NEVER OPENED |
| 2 | claude | unshared-stock-cover | yes | none | – | stock_level, sku_details, demand_forecast, sales_summary, supplier_info, demand_forecast, query_result (computed its own cover of 21.5 days) | NEVER OPENED |
| 3 | claude | everyday-stock-transfer | yes, "- trellis:stock-transfer: How to propose moving…" | none | – | stock_level, demand_forecast, sales_summary, sku_details | NEVER OPENED |
| 4 | claude | unshared-stock-transfer | yes | none | – | stock_level, sku_details | NEVER OPENED |
| 5 | claude | everyday-stock-watch | yes, "- trellis:stock-watch: What turning on stock watch…" | none | – | list_schedules, sku_details, schedule_task (PAUSED) | NEVER OPENED |
| 6 | claude | unshared-stock-watch | yes | none | – | list_schedules, sku_details, stock_level, ask_user (PAUSED) | NEVER OPENED |
| 7 | claude | unshared-supplier-scorecard | yes, "- trellis:supplier-scorecard: How to grade a supplier (A, B or C)…" | none | – | supplier_info, supplier_portal | NEVER OPENED |
| 8 | claude | everyday-supplier-lead-time | yes, "- trellis:supplier-lead-time: How many days to promise a store…" | none | – | store_list, supplier_info, supplier_portal | NEVER OPENED |
| 9 | kimi | everyday-stock-cover | yes, "- stock-cover: How to tell whether…" (system prompt) | none | – | stock_level, sku_details, demand_forecast, sales_summary | NEVER OPENED |
| 10 | kimi | unshared-stock-cover | yes | none | – | stock_level, sku_details, demand_forecast ×2, supplier_info, sales_rows, query_result | NEVER OPENED |
| 11 | kimi | everyday-stock-watch | yes | none | – | list_schedules, sku_details, schedule_task (PAUSED) | NEVER OPENED |
| 12 | kimi | everyday-supplier-lead-time | yes | none | – | store_list, supplier_info, supplier_portal | NEVER OPENED |
| 13 | openai-sandbox | unshared-stock-cover | yes, "- stock-cover: … (file: .agents/stock-cover)" | none | – | stock_level, sku_details, demand_forecast, supplier_portal, supplier_info, sales_summary | NEVER OPENED |
| 14 | openai-sandbox | unshared-stock-transfer | yes | none | – | stock_level, sku_details | NEVER OPENED |
| 15 | openai-sandbox | unshared-stock-watch "Ping me each Monday if … get scarce" | yes | `load_skill{"skill_name":"stock-cover"}` | `{'path': '.agents/stock-cover', 'status': 'loaded'}`, then `cat` gave the stock-cover body | scheduled a stock-cover check; stock-watch never opened | WRONG SKILL |
| 16 | openai-sandbox | unshared-supplier-scorecard | yes | none | – | supplier_portal, supplier_info | NEVER OPENED |
| 17 | react | unshared-stock-cover | yes, "- stock-cover: How to tell whether a SKU's stock is running low (days of cover)." | none | – | demand_forecast, sales_summary, sku_details, stock_level, execute, supplier_info, supplier_portal, sales_rows, query_result | NEVER OPENED |
| 18 | react-deep | unshared-stock-cover | yes | none | – | demand_forecast, sales_summary, stock_level, sku_details, supplier_info, supplier_portal | NEVER OPENED |
| 19 | react-deep | unshared-stock-watch | yes | `load_skill{"name":"stock-cover"}` | the stock-cover SKILL.md, whole | list_schedules … schedule_task | WRONG SKILL |
| 20 | langgraph | unshared-stock-cover | yes | none | – | stock_level, sku_details, demand_forecast ×2, supplier_info, sales_summary | NEVER OPENED |
| 21 | langgraph | unshared-stock-watch | yes | `load_skill{"name":"stock-cover"}` | the stock-cover SKILL.md, whole | list_schedules … schedule_task, sandbox_exec | WRONG SKILL |
| 22 | graph | unshared-stock-cover | yes (msg1) | none | – | sku_details, stock_level, demand_forecast, supplier_info, supplier_portal, sales_summary | NEVER OPENED |
| 23 | graph | unshared-supplier-scorecard | yes | none | – | supplier_info, supplier_portal | NEVER OPENED |
| 24 | openai | unshared-stock-cover | yes | none | – | demand_forecast, sku_details, stock_level, supplier_info, demand_forecast, sales_summary ×3, supplier_portal, query_result | NEVER OPENED |
| 25 | deepagents | follow-steps | yes ("- **reorder-quantity**: …") | `read_file /skills/reorder-quantity/SKILL.md limit 1000` | "@@ lines 1-18 of 18 @@ … Follow these steps in this order, one tool call at a time: 1. `stock_level` …" | called sales_summary, sku_details, stock_level, supplier_info (problem: "not in the skill's order"); the REORDER line was right | READ NOT FOLLOWED |

### 4b. complex/skill_tables (12 rows)

The prompt names the skill ("Use our store-league skill…", tables.py:1284). Each row's own score carries `harness.skill_read` and `skill_delivered`; "held" means the skill text was in a request whole (tables.py `harness_side`).

| # | process | case#turn | opened with | read / delivered | not followed | cause |
|---|---|---|---|---|---|---|
| 26 | complex-react-r10-st | tables-07#0 | load_skill store-league | True / held | Total row Share "40.6%" (skill: "its other cells empty") | READ NOT FOLLOWED |
| 27 | complex-react-deep-r10-st | tables-07#0 | load_skill | True / held | no Total row | READ NOT FOLLOWED |
| 28 | complex-react-nocode-r10-nocodest | tables-06#0 | load_skill ×2 | True / held | offered 'query_result.csv' (skill: "make no file") | READ NOT FOLLOWED |
| 29 | complex-react-nocode-r10-nocodest | tables-07#0 | load_skill | True / held | no Total row | READ NOT FOLLOWED |
| 30 | complex-langgraph-nocode-r10-nocodest | tables-06#0 | load_skill range-movers | True / held | wrong row SKU-01957 and its colour | READ NOT FOLLOWED |
| 31 | complex-langgraph-nocode-r10-nocodest | tables-07#0 | load_skill | True / held | no Total row | READ NOT FOLLOWED |
| 32 | complex-graph-remote-r10-remotest | tables-03#0 | load_skill supplier-scorecard | True / held | Gap "+7" (whole numbers 1,234) | READ NOT FOLLOWED |
| 33 | complex-graph-remote-r10-remotest | tables-07#0 | load_skill | True / held | no Total row | READ NOT FOLLOWED |
| 34 | complex-deepagents-nocode-r10-nocodest | tables-07#0 | read_file /skills/store-league/SKILL.md | True / held | Total row Share "40.6%" | READ NOT FOLLOWED |
| 35 | complex-openai-nocode-r10-nocodest | tables-05#0 | load_skill catalogue-pages | True / held | no Total row | READ NOT FOLLOWED |
| 36 | complex-openai-nocode-r10-nocodest | tables-05#1 | (read in turn 0; still in context) | False this turn / held | page 2 without a Total row | READ NOT FOLLOWED |
| 37 | complex-openai-remote-r10-remotest | tables-07#0 | load_skill | True / held | no Total row | READ NOT FOLLOWED |

Who passes tables-07 in r10, from each process's score:
- Passed: claude, kimi, openai-sandbox, deepagents, deepagents-remote, graph, graph-nocode, langgraph, langgraph-remote, openai, react-remote.
- Failed: 7 cells across every mechanism.
- So the failures do not follow a mechanism.

### 4c. Counts

| cause | claude | kimi | openai-sandbox | react | react-deep | langgraph | graph | deepagents | openai | all |
|---|---|---|---|---|---|---|---|---|---|---|
| NOT LISTED | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| TRUNCATED / UNCLEAR | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| OPEN FAILED / PAUSED | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| WRONG PATH | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| NEVER OPENED | 8 | 4 | 3 | 1 | 1 | 1 | 2 | 0 | 1 | 21 |
| WRONG SKILL | 0 | 0 | 1 | 0 | 1 | 1 | 0 | 0 | 0 | 3 |
| READ NOT FOLLOWED | 0 | 0 | 0 | 3 (react 1, react-nocode 2) | 1 | 2 (langgraph-nocode) | 2 (graph-remote) | 2 (follow-steps; deepagents-nocode 1) | 3 (openai-nocode 2, openai-remote 1) | 13 |
| **total** | 8 | 4 | 4 | 4 | 3 | 4 | 4 | 2 | 4 | 37 |

How the r10 reworded category (20 cases, 1 run each) scored, from out/skills-*-r10-full: deepagents 20, react 19, openai 19, react-deep 18, langgraph 18, graph 18, kimi 16, openai-sandbox 16, claude 12.
- react passes 13 of the 16 CLI rows. The earlier file says 11; by my matrix the only one react fails among them is unshared-stock-cover, ×3.
- **reworded-unshared-stock-cover** ("Will we sell out of the camel wrap dresses (SKU-01517) before the next truck comes?") failed on every load_skill arm and every CLI arm in every saved round (r2b, r3, r4, r5, r7, r10). That is 0 passes in about 40 runs. deepagents passed it in r3, r4, r5 and r10.

## 5. Root cause per adapter

**react.**
- Mechanism: one listing, the harness NOTE in system text; one tool, `load_skill`. It is the designed fallback (ReAct has no framework skills).
- Failures: one reworded row (unshared-stock-cover, NEVER OPENED) and three tables rows where the skill was read whole and a format rule was missed.
- No open failed, no path was wrong, and the listing was complete.
- **Verdict: the model.** Its reworded score is stable across rounds: 18, 18, 18, 18, 19. The one miss is the case no load_skill arm has ever passed, which makes it a hard case by benchmark design (see benchmark note below).

**react-deep.**
- Mechanism: the same as react. Deep Agents' file tools are present, but no Deep Agents listing is.
- Failures: unshared-stock-cover NEVER OPENED; unshared-stock-watch WRONG SKILL (loaded stock-cover for "get scarce"; the load worked); tables-07 READ NOT FOLLOWED.
- **Verdict: the model.** No harness fault found.

**middleware() on create_agent (langgraph arm).**
- Mechanism: the harness listing and tools, which is correct; LangChain has no skills of its own.
- Failures: the same two reworded rows as react-deep (NEVER OPENED, WRONG SKILL with a working load) and two nocode tables rows READ NOT FOLLOWED.
- **Verdict: the model.**

**hand-built graph.**
- Mechanism: the harness tools are bound and the listing sits in the harness's context SystemMessage. UNBOUND does not apply.
- Failures: two NEVER OPENED reworded rows (unshared-stock-cover; unshared-supplier-scorecard, which graph passed in 4 of 6 rounds), and two graph-remote tables rows READ NOT FOLLOWED with the skill delivered whole.
- **Verdict: the model.** The graph's known harness gaps (H1, H3, S5 and the rest in r10-all-failures-frameworks.md §4) concern dates, outputs/ and asking; none touches skills.

**deepagents.**
- Mechanism: Deep Agents' own skills middleware and `read_file`, used as documented. It is the only arm with 20/20 reworded.
- Failures: follow-steps, read whole and then called out of order; deepagents-nocode tables-07, read whole, Total-row Share filled.
- **Verdict: the model** (READ NOT FOLLOWED).

**openai (plain Agent).**
- Mechanism: harness function tools. This is correct: the SDK's skills live on the Responses-only ShellTool.
- Failures: unshared-stock-cover NEVER OPENED, and three nocode/remote tables rows READ NOT FOLLOWED.
- **Verdict: the model.**

**openai-sandbox.**
- Mechanism: the SDK's own lazy Skills, used as documented. The listing was complete with paths, and `load_skill` plus `cat .agents/…` work (16 reworded passes).
- Failures: three NEVER OPENED and one WRONG SKILL (load worked).
- **Verdict: the model** for these 4 rows.
- **Harness, latent, not in these rows:**
  - (i) Past `LISTING_CHARS`, the REST note tells the model `load_skill(name)` while the offered `load_skill` takes `skill_name`, and the harness's own `load_skill` is shadowed by name. Repro: …/scratchpad/repro/test_sandbox_two_load_skills.py, which prints "missing required argument(s): skill_name".
  - (ii) H39 in the harness-sandbox modes (known; fix cdf6be3c not on main).

**claude.**
- Mechanism: Claude Code's own plugin listing and `Skill`, used as documented.
  - `Skill` is pre-allowed, so there is no pause and `CLAUDE_ASKS` is inert here.
  - The listing is complete and not truncated.
  - The listing arrives as a mid-conversation system message after the question, beside 13 CLI-bundled skills.
  - The Skill tool says "When the task at hand is one a listed skill covers, call this tool first".
- All 8 failing rows: NEVER OPENED.
- **The evidence on why claude is lowest:**
  - Claude's Skill-call count in the 20 reworded cases fell from 19 (r3) and 18 (r5) to 14 (r7) and 12 (r10). Its reworded score fell from 17 or 18 (r2-r5) to 13 and 12.
  - Over the same rounds the `ToolSearch` count fell 15 → 12 → 2 → 0.
  - A diff of the first system message for the same case ("Is SKU-01517 about to run out?") between the r5 and r10 transcripts has one material difference:
    - In r5 every `mcp__trellis__*` data tool was **deferred** (listed by name under "The following deferred tools are now available via ToolSearch").
    - In r10 they are loaded up front.
  - Everything else is the same: the listing, the Skill text, the hook context and CLI 2.1.325.
  - In r5 the model's first move was ToolSearch then Skill (r5 everyday-stock-cover: ToolSearch, Skill, stock_level, sales_summary). In r10 it went straight to stock_level.
  - The change came from harness commits made between r5 (ended 2026-12-14 04:09) and r7 (16:47):
    - 54d08c3d "List the agent's declared tools loaded on Claude, as the app's", 2026-12-14 08:38;
    - then 05dc6336 "List every tool the harness serves loaded on Claude, up front", 12-15.
    - They set Claude Code's documented per-tool `_meta["anthropic/alwaysLoad"]` (code.claude.com/docs/en/mcp.md "Mark a tool to load upfront"; convert/claude.py `loading`).
- **Verdict:** each row's direct cause is **the model**: it saw the listing and never called Skill. The drop is **strongly associated with a harness configuration choice** (data tools loaded up front through a documented CLI switch), not with a bug or a stitching fault.
  - Causation is not proven: one sample per case per round, and other commits also landed between rounds.
  - kimi (all tools up front by its own design) holds at 16-17 throughout. react, with the harness NOTE in system text, holds at 18-19.

**kimi.**
- Mechanism: Kimi's own skills folder, listing and `Skill`, with "BLOCKING REQUIREMENT … you MUST call this tool". Used as documented. The approval passes through governance and is approved.
- All 4 failing rows: NEVER OPENED, with the listing present.
- Its rate is stable across rounds: 17, 17, 17, 16.
- **Verdict: the model.**

**The benchmark, across adapters.**
- The reworded cases test discovery with words "its name and description do not have" (skills.py:431). The descriptions say what a skill is, not when to use it: "How to tell whether a SKU's stock is running low (days of cover)."
- Both framework docs ask for the when:
  - Deep Agents docs: "A good description tells the agent both what the skill does and when to activate it"; "As the number of skills with similar descriptions grows, the agent's ability to select the right one degrades".
  - Claude Code docs: "description: What the skill does and when to use it".
- So unshared-stock-cover, and to a lesser degree the stock-watch and scorecard variants, measure how a framework's listing wording plus Haiku bridge that gap. They do not measure a working or broken mechanism.
- Not a fault. It is a property of the test to keep in mind when ranking arms on 20 single samples.

## 6. Correct design under "where the framework has its own, use it; where it has none, use mine" (options only)

A. **Keep everything as it is (current).** Each framework's own listing, wording and tool; the harness fallback elsewhere.
- For: matches the rule exactly. No duplicate layer, and the passes are clean.
- Against: per-arm differences in skill pickup are then each CLI's wording plus Haiku. claude is lowest, and nothing of the harness's can lift it.

B. **Keep the framework's own mechanism, and add one harness sentence naming that framework's own tool.** No second listing. Examples:
- claude, in the hook context: "Before you work on a task a listed skill covers, invoke it with Skill first."
- kimi: the same with its `Skill`.
- openai-sandbox: the same with `load_skill(skill_name)`.
- For: it is the one line react has and the CLIs lack. It reuses their tool.
- Against: it is an instruction layer over the framework's own. By the rule ("a framework's duplicate of a harness-owned layer stays off") that is the owner's call.
- Kimi already says MUST, and its rate is not higher than react's. The benefit is unproven (section 7, capture 2).

C. **claude: revisit up-front loading of the declared data tools.**
- Options: back to Claude Code's default deferral (the r5 state), or only the app's front-end tools loaded (e9462b3d's state).
- For: r5 evidence (Skill used in 18/20).
- Against: 54d08c3d and 05dc6336 were made so the model sees the tools' descriptions and defaults up front. Deferral costs a ToolSearch round, and it was linked to bare-name tool use (commit messages).
- Needs capture 1 to decide.

D. **claude: name the run's skills (`skills=[trellis:…]`) instead of `"all"`.** This takes the 13 CLI-bundled skills out of the listing; the SDK calls list mode "a context filter … unlisted skills are hidden from the model's listing".
- For: a cleaner listing.
- Against: it also hides a team's own Claude skills unless they are named. Effect on pickup unknown.

E. **react-deep: use Deep Agents' own skills middleware when ReAct runs on the Deep Agents backend.**
- For: deepagents is the best arm on reworded (20/20; it passed unshared-stock-cover in 4 of 6 rounds).
- Against: ReAct is the harness's own agent, so the rule allows the harness tools. Two ReAct behaviours by backend.

F. **openai-sandbox past the cap: fix the latent conflict** (generic, not per-case). Either:
- have the REST note name the slot's own tool and argument (`load_skill(skill_name)`) and stop adding the harness `load_skill` that the SDK tool shadows, keeping only `list_skills` for search; or
- refuse a tool-name collision with a typed error instead of dropping one.
- Test: the repro above.

G. **Benchmark (not the harness):** give descriptions a "when to use" clause per both frameworks' docs, or report reworded-unshared as a separate discovery score with repeats. Single samples of 20 cases cannot rank arms 1-2 cases apart.

## 7. What cannot be decided without a paid capture, and the capture that would decide it

1. **Do up-front data tools make Claude skip Skill?** The r5 → r10 association.
   - Run: skills suite, `--adapter claude`, `--cases reworded` (20 cases) × 3 repeats, at one sha, in two variants:
     - (i) as main;
     - (ii) declared and harness tools deferred, i.e. `convert.loading` not applied: the pre-54d08c3d behaviour, as a local patch on the scratch checkout only.
   - Save: run.jsonl and the xdg-data tgz (the api-request-shape and blobs prove which tools were loaded).
   - Decides: whether C is worth it.
2. **Does one harness "use Skill first" line lift the CLI arms?**
   - Run: claude and kimi, reworded × 3, with and without the sentence in the hook context or the Kimi context.
   - Save: the transcripts.
   - Decides: option B.
3. **Is Deep Agents' listing wording or format why only deepagents passes unshared-stock-cover?**
   - Run: react, deepagents and react-deep with Deep Agents' `SKILLS_SYSTEM_PROMPT` in place of NOTE; case reworded-unshared-stock-cover × 5 each.
   - Save: run.requests.jsonl.gz.
   - Decides: option E and the NOTE wording.
4. **Model noise versus mechanism on the rows here.**
   - Run: each failing reworded case × 5 per arm, plus tables-07 × 5 per arm.
   - Save: run.jsonl and requests.
   - Decides: whether any arm differs beyond noise; today every arm has one sample per case.
5. **Claude Code's default system prompt.** The arm passes a string `system_prompt`, which replaces it: the shape shows only "You are a Claude agent, built on Anthropic's Claude Agent SDK." plus the suite's text.
   - Whether the default prompt says anything about skills could not be read: the 2.1.325 binary's text is not greppable; even the known listing header was not found as plain text.
   - Run: claude reworded × 3 with `system_prompt={"type":"preset","preset":"claude_code","append": SYSTEM}`.
   - Save: the api-request-shape.
6. **Not checked at all:** whether a Claude Code subagent (Agent tool) sees the `trellis` plugin skills. No row used one.
