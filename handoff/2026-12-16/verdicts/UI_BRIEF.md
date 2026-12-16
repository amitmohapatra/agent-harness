# Brief: large nested tool results → company UI components in chat (harness + contracts)

Transcribed by the session from the owner's photos of `LARGE_RESULT_UI_AGENT_PROMPT.md` (2026-12-15).
Where a photo cut a line, it is marked [CUT]. The owner's file is the authority; ask for it where [CUT] matters.

The UI service, the chat client's renderer, skill content and the allocation backend are OUT OF SCOPE. Fake them in tests.

## Goal
Any tool result should be displayable in our chat using the company's UI components. That covers results up
to 10 MB of deeply nested JSON, from one or several tools, with or without a skill that describes the screen,
and on all eight engines:

| # | Engine | What it is in the harness |
|---|---|---|
| E1 | ReAct (auto) | `ReAct(...)` alone (src/trellis/harness/react.py): lean, Deep Agents' machinery held back until the run looks like a long task (`automatic.long_task`) |
| E2 | ReAct (Deep Agents) | `ReAct(..., backend=…)`, or with `subagents=`, `memory_files=` or `permissions=`: `create_deep_agent` from the first step, so Deep Agents' `FilesystemMiddleware` stores large results as files |
| E3 | Deep Agents | A team's own `create_deep_agent(..., middleware=middleware(...))` graph |
| E4 | Claude | Claude Agent SDK / CLI (adapters/claude.py) |
| E5 | Kimi | Kimi Code over ACP (adapters/acp.py) |
| E6 | OpenAI | OpenAI Agents SDK `Agent` (adapters/openai_agents.py) |
| E7 | OpenAI SandboxAgent | OpenAI `SandboxAgent` with its capabilities (code, shell, the SDK's `Skills`) |
| E8 | LangGraph | A team's own LangGraph graph: `create_agent(..., middleware=middleware())`, and a custom `StateGraph` |

The JSON never goes through the model's tokens. The harness stores the result, flattens it into tables and
serves it in pages. The model reads a short outline, computes with `query_result`, and calls a `show` tool.
The harness resolves the view's data bindings and sends a render event, and the client fetches table pages
by reference.

## Work in four phases, in order

### Phase 1: Verify the findings below
Each finding is a CLAIM, not a fact. Confirm or refute each one with a failing test or a small repro, not by
reading code alone. Write a table: claim, verdict (confirmed / refuted / partly), evidence (test name or
file:line), notes.

Stream and events
1. `events.preview()` cuts every `TOOL_CALL_RESULT` output to 2,000 characters (agent-harness/src/trellis/harness/events.py:68, :207). A dict or list over that becomes Python `repr()` text cut with "…", which isn't valid JSON. `agui/translate.py:109` sends it as `content`. Check `a2a/translate.py` too.
2. No full-result reference travels with `TOOL_CALL_RESULT` on any transport.
3. `ToolOutcome.artifacts: list[ArtifactRef]` ("Large outputs passed by reference", agent-contracts/src/trellis/contracts/tool.py:103) exists, but the harness never fills it.

Storing large results
4. Results over `MAX_CHARS` (80,000 characters) are stored in the run's journal and the model reads a summary instead (tools/results.py `readable` / `keep`). `keep()` stores the whole text inline in `journal.results`: check what that costs at 10 MB for checkpoints and resume on another worker.
5. Interrupt payloads over 16 KB are uploaded as run artifacts and sent as `payload_ref` (runtime.py:82, :1140). But `/runs/{run_id}/artifacts/{artifact_id}` (agui/__init__.py:624) only serves the payload of the interrupt the run is waiting on.

Query engine and nested JSON
6. `query_result` turns every array of objects in a nested JSON into a table (tools/query.py:285 `parts_of`), named by the last key only. Check what happens with: two arrays with the same last key at different paths; maps keyed by id (`{"878285": {...}}`); arrays inside rows; arrays of arrays and column-wise data; a single object of numbers.
7. The Parquet cache `TYPED` (query.py:1319) is in memory, per process, so another replica parses the JSON again. Measure parse and type time for a 10 MB complex JSON against the 5-second query limit (`SECONDS`) and `LOAD_SECONDS`.
8. `query_result` returns at most `ROWS` = 200 rows and `OUTPUT_CHARS` = 20,000 characters (query.py:150, :158).

Table naming and earlier turns
9. Several calls of one tool are named by their differing arguments only in LangGraph middleware (middleware.py:943 `_table`). The Claude (tools/convert/claude.py:160), OpenAI (convert/openai_agents.py:460) and ACP/MCP (convert/mcp.py:133) paths name by tool only.
10. Results from earlier turns of a conversation can be queried, up to `PAST_RESULTS` = 8 (query.py:123).

Showing things to the user
11. `ask_user` (with `component`/`props`) and front-end tools both pause the run (tools/ask.py, frontend.py). No native tool shows something without pausing.
12. MCP `_meta` on tool results is dropped: tools/mcp.py:436 `answer_of` reads only `structured_content`/`content`. `outputSchema` is read (mcp.py:273).

Engine-specific paths
13. Claude: the team's own MCP servers in `ClaudeAgentOptions.mcp_servers` are called by the CLI directly. Only the harness's own tools go through the in-process `trellis` server (adapters/claude.py:1624). `MAX_MCP_OUTPUT_TOKENS` is raised to 60,000 (adapters/claude.py:333). Over that, the CLI saves the result to its own session file, which neither `read_file` nor `query_result` reads. — Confirm with a real oversized result in the CI container. — Find out whether a `PostToolUse` hook can replace an MCP tool's output BEFORE the CLI's limit applies.
14. Kimi (ACP): the agent's own MCP servers are called by Kimi directly. The harness reads their results from ACP afterwards and doesn't store them.
15. OpenAI Agents: does `GovernedMCPServer` (adapters/openai_sdk.py) store and cut results like converted tools do?
16. Deep Agents / ReAct with a backend: results cut by Deep Agents' own `FilesystemMiddleware` also go through `results.keep` (middleware.py:4089)?

Already available
17. Code Mode exists for gateway MCP tools (features.py, harness.py:731). The sandbox writes stored results in as files (`SandboxSource.with_results`). Skills reach every engine (skills.py: Claude plugin, Kimi skills folder, OpenAI `Skills`, `load_skill` elsewhere), with versions pinned for the run.

Checks specific to the engine list
18. E1 ReAct (auto): when a run switches mid-way from lean to Deep Agents (`long_task`), do stored results, table names and artifact references stay the same before and after the switch? Is a result from before the switch still bindable after it?
19. E7 SandboxAgent: do large outputs from its own capabilities (code, shell) reach `results.readable` and get stored? Can code in its sandbox read the harness's stored results as files? Does the harness give skills to the SDK's `Skills` capability, including the files a view template needs?
20. E8 LangGraph: with a custom `StateGraph` that doesn't use `middleware()`, does the harness see, store and cut tool results at all? If not, what is the least a team must add, and can the adapter add it automatically?

If a finding is refuted, adjust the plan in Phase 2 and say so. Don't build on a refuted claim.

### Phase 2: Gap list and design note
- Sort what's missing, in the harness and contracts only. For each unused but relevant item (for example `ToolOutcome.artifacts`), decide whether its purpose is covered elsewhere, relevant but not implemented (wire it in, don't delete it), or truly obsolete.
- Write an ADR in `agent-harness/docs/adr/` (next free number, plus the README index row) that settles the design below.
- Stop and ask the user only if a finding contradicts the design, or a contract change would break existing clients.

### Phase 3: Implement
Each item gets its own failing-first test. Reuse existing mechanisms; one implementation per concern.

Harness, shared by every SDK
- H1 A large result (over the inline limit) is uploaded once as a run artifact, named by its content, and `ToolOutcome.artifacts` is filled. Reuse the `runs.artifacts.upload` path that `payload_ref` uses.
- H2 `TOOL_CALL_RESULT` carries `artifacts`, and its preview is valid, cleanly cut JSON (with a `truncated` flag), on AG-UI and A2A.
- H3 Flatten the result once, when it arrives, into tables: arrays of objects; maps keyed by id → rows with a `key` column; arrays inside rows → child tables with parent keys; arrays of arrays and column-wise data → rows; a single object of numbers → one row. Table names are unique, by path when names clash. The Parquet is stored next to the artifact so any replica can serve it. Extend `query.py`'s existing reader; don't write a second one.
- H4 An outline of fixed size for the model (aim for 4k tokens or less, whatever the result's size): every table's path, name, row count, column types and a few sample rows, plus tool hints. Use it in the summary `results.py` writes and in `query.also`.
- H5 A table paging endpoint next to the artifact route: `GET /runs/{run}/results/{ref}/tables` and `/tables/{t}` taking `columns`, `where` (column:op:value), `search`, `sort`, `group` + `sum`, `limit` (capped) and `cursor`, returning `{columns, rows, total, next}`. No SQL from the client: the harness builds it, with column names checked against the schema. Same limits as `query_result`; only the run's own user can read it. Pages stay stable because a result's content never changes.
- H6 A `show` native tool that doesn't pause the run. It takes either a skill's view template or `intent` (for the [CUT — rest of H6 not in the photos; presumably: UI service's /compose with the outline when there is no skill])
- H7 Keep MCP `_meta` as data for the screen only: never shown to the model, but available to bind.
- H8 At 10 MB, store results by reference in the journal (`result_refs`), not inline.
- H9 Sources by name for skills: a tool name, optionally narrowed by its arguments, or `all` for every call → stored results in the run and its conversation. All calls of a tool form one table, with the arguments as columns.
- H10 Per-call table names on every SDK. Reuse `middleware._table`'s naming in the Claude, OpenAI and ACP/MCP converters.
- H11 Derived results. A view's SQL output, `query_result` output, and a sandbox script's output each become a stored result with a reference that can be bound.
- H12 View conditions (`when`: an SQL check) and text with values filled from SQL (`{{ sql: … }}`, `{{row.x}}`), run by the harness.
- H13 Actions on components: an event becomes a governed tool call with arguments filled in; writes go through approval as today. The result updates the view.
- H14 View updates by `view_id` (replace or patch), from a later step or a background task.
- H15 `show` reads templates, SQL files and scripts from the loaded skill version.
- H16 Retention and access. Results a saved view refers to outlive the run. Every bind, page and action checks the user's access.
- H17 Skill evals. Sample results in, then check the view is valid and every binding resolves (extend `evals.py`).

Harness, per SDK: tools the engine calls directly
- S1 Claude: data-heavy MCP servers go through the harness's `trellis` server, or a `PostToolUse` replacement if Phase 1 shows it runs before the CLI's limit. The harness stores the result; the CLI gets the outline.
- S2 Kimi (ACP): the same.
- S3 OpenAI (E6): `GovernedMCPServer` results go through `results.readable`.
- S4 ReAct (Deep Agents) and Deep Agents (E2, E3): results cut by `FilesystemMiddleware` also get H1. For ReAct (auto) (E1), references stay the same across the switch to Deep Agents.
- S5 OpenAI SandboxAgent (E7): large outputs from its own capabilities are stored (H1). Stored results are files in its sandbox. Skills, including view templates, SQL and scripts, reach the `Skills` capability.
- S6 LangGraph (E8): a custom `StateGraph` gets the same storing and cutting as `create_agent` + `middleware()`, added automatically by the adapter where Phase 1 shows that's possible.

All of these are automatic: no new options for users or agent authors (zero-config). Settings are for operators only.

Contracts (`agent-contracts`)
- C1 `ToolOutcome.artifacts`: no field change; document how it's used.
- C2 Document `TOOL_CALL_RESULT.data` (`output` JSON preview, `truncated`, `artifacts`), with a typed helper.
- C3 `ResultOutline` (tables, with path, name, rows, and columns with type, title and unit; plus hints: key, hierarchy, measures, series, base).
- C4 `TablePageQuery` and `TablePage`.
- C5 `ComponentSpec` (name, description, `props_schema`, `accepts`): the format of the UI service's catalog.
- C6 `View` (component tree, `props`, `bind`, `view_id`, `tool_call_id`, `artifacts`), sent as `CUSTOM` `render` (no new `RunEventType`) and kept as a message part.
- C7 `ArtifactRef.type` values `json` and `table_set`, with the outline in `metadata`.
- C8 `View.sources`: `{tool, args?, all?}`, `{ref}` or `{script, inputs}`.
- C9 `when`, and text with values.
- C10 `actions`: `{tool, args template, target}`.
- C11 `ViewPatch`.

Follow the repos' versioning and CHANGELOG conventions. Keep changes backward compatible.

### Phase 4: Test fully, after all the code is merged
Fixtures (reuse existing fixtures and fakes first; grep before creating any):
- A small result (under 16 KB).
- The real allocation scenario JSON. Ask the user for the path of `recomm_older_response.json`. Top level: `data.table_data.data.row_data` + `table_config`, `data.iris_highcharts.tables.plan_kpis` (6 strategies) and `data.iris_highcharts.tables.allocation_facts` (rows per strategy × article × size × store). Also build a generator that scales it to about 10 MB.
- A 10 MB complex synthetic JSON: 8+ levels of nesting; maps keyed by id; arrays inside rows; two same-named arrays at different paths; column-wise data; a scalar KPI block; mixed types; money and percent as strings; codes with leading zeros; ids over 64 bits; unicode.
- Data that isn't JSON: CSV, HTML, a PDF (must be refused as a table).
- A fake MCP server returning these, with `outputSchema` and `_meta` variants.
- A fake UI service with `GET /catalog` and `POST /compose(intent, outline)` returning a view.
- Skills in a directory source: (a) a one-tool allocation review; (b) a multi-tool risk review with `sources`, SQL files, a script, `when`, value-filled text and actions.

Scenarios. Run each one with a skill and without (UI service `/compose`):
| Id | Scenario | Must show |
|---|---|---|
| A | Small result | Sent inline, rendered, no artifact |
| B | Allocation JSON (~300 KB) | Artifact + outline; model's numbers come from `query_result`; view renders; drill-down tree pages by level |
| C | 10 MB complex JSON | Flattened once; outline at most 4k tokens; every awkward shape becomes a table; no limit hit; model context never holds the payload |
| D | Several tools joined | One view binds 3 sources; SQL join is correct |
| E | Fan-out: one tool × 14 calls | Per-call names on every SDK; `all` → one table; Code Mode path where available |
| F | Earlier turn | Binds a result from a previous turn; reloading the conversation re-renders |
| G | Derived data | SQL-derived and script-derived results can be bound |
| H | Conditions and text | `when` true and false; numbers in text match SQL exactly |
| I | Actions | A read action updates the view; a write action asks for approval; a rejected write changes nothing |
| J | Updates | A background task patches the view by `view_id` |
| K | Paging | sort / filter / search / group / tree / expand-all cap; cursor stable across pages; `limit` cap; another user is refused (404/401); another replica serves pages from the stored Parquet |
| L | Errors | Bad binding, unknown component, props that don't match the schema → a tool error the model can fix; data that isn't JSON handled as in fixtures |
| M | Resume | Pause or restart mid-run, resume on another worker: results, outline and views intact |
| N | Tools the engine calls directly | A 10 MB result from Claude's own MCP server and from Kimi's own server is stored by the harness, not left in the engine's session file. The same goes for Deep Agents' file cut (E2, E3), SandboxAgent's code and shell output (E7), and a custom LangGraph graph's tools (E8). For ReAct (auto) (E1), a result from before the switch to Deep Agents is still bindable after it. |
| O | Screen-only data | `_meta` data is bindable and never in the model's context (assert on the prompt the model received) |

Engine coverage. Run every scenario on all eight engines (E1–E8): 15 scenarios × with/without a skill × 8 engines = 240 cells. If a cell doesn't apply, mark it N/A with the reason (for example, Code Mode fan-out only where gateway MCP tools exist). Never skip one silently.
- For E1 ReAct (auto), run each scenario twice: once in a short run (stays lean), and once in a run long enough to switch to Deep Agents part-way.
- For E8 LangGraph, run each scenario on both `create_agent` + `middleware()` and a custom `StateGraph`.
Use the repo's scripted or fake models so these runs are deterministic and free. Extend the existing matrix (`tests/matrix/`, `tests/features/`) rather than starting a new one.
Paid live model runs: list them and their expected cost, and run them only after the user says yes.

## Rules (must follow)
- Branch and commits: work on a new branch. Don't commit or push until the user asks.
- Secrets: never ask for or print API keys. They live in the git-ignored `.env`. Keep gstack telemetry off.
- TDD: write or update the test first, see it fail on the assertion, then make it pass.
- No duplicate tests: grep for existing ones and update them; keep each test case in one layer.
- Precise changes: no drive-by refactors or reformatting. One implementation per concern; reuse and extend what exists, and delete what a change replaces.
- Checks on the touched files: ruff, pyright, the cycles check; pylint duplicate-code at 6 lines; vulture; 100% line coverage of changed lines (explain any gap).
- Consolidate, then test: while coding, run each item's own tests, the fast unit suite and the static checks. Run the full suites once, after all items are merged; then fix everything found in one batch and re-run once.
- Zero failures, zero skips in the free suites: use the CI-like environment: a `python:3.12` container with ripgrep, Node 22.19 and Kimi Code 2.6.2 [NOTE: the repo pins Kimi Code 2.8.1 in compat.py and CI — use what the repo pins; flagged to the owner]. Run harness `make test` without `MEMORY_URL`/`RUNS_URL`/`TRELLIS_API_KEY` set. Isolation tests need `--security-opt seccomp=unconfined --cap-add SYS_ADMIN`. Unset `LLM_*` for the free runs. Run the contracts suite. Run the agent-runs suite only if it was touched. "Pre-existing" or "environmental" is not an acceptable final state. Known flaky test: `tests/unit/test_skills.py::test_a_folder_is_read_again_only_when_something_in_it_changed` — it compares mtime with `now()` on a coarse clock; the fix is to count mtimes up to 2 s before the cursor as changed.
- Measure, don't assume: report only measured numbers (sizes, token counts, timings), and label any estimate as one.
- Use credits sparingly: no sub-agents, short tool output (tail or grep), targeted test runs, and each full suite once.

## Deliverables
1. The Phase 1 verification table.
2. The gap sorting and the ADR.
3. The code and tests for H1–H17, S1–S6 and C1–C11, with CHANGELOG entries.
4. The Phase 4 results: a grid of scenario × with/without skill × engine (E1–E8), with pass/fail and the measured values (outline tokens, parse time, page latency, model-context bytes for C/N/O), and the full-suite counts (passed / failed / skipped).
5. What's left for others: the UI service (catalog, `/compose`, renderer), skill content, and allocation backend data gaps. The backend gaps: no weekly series; no strategy class or ranking; no per-strategy setting changes; no style names; challengers identical to the base plan; a mismatched recommendation label.

## Owner's target screen (8 photos, 15 Dec 10:09–10:10; saved under /root/.claude/uploads/dce2e0ac-…/) — ONE EXAMPLE ONLY (owner: "it can be many other way… we do not know that"). The harness must know NO component, layout or template; this is a test fixture shape, never a design input
User asks: "Show me the allocation scenarios for styles gaining momentum with constrained DC inventory". One answer shows:
1. Text summary (14 styles, $212K at stake, base + 4 challengers, best move named).
2. Row of 5 strategy cards (Base, Balanced/Best Move, 2× Conservative, Aggressive): 4 KPIs each with delta chips; per card `Compare` checkbox and `Review scenario` button.
3. "Deep dive" line chart: inventory by week, one series per plan ticked + forecast; `Store` dropdown (All stores).
4. Review panel for one scenario: setting chips (Min 12→6, WOS 4→3), 8 KPI tiles, tabs DC/Style/Size/Store view, filter All/Increased/Reduced, "Δ only" toggle, text filter, Expand/Collapse all; hierarchical table Style › Colour › Size › Store with 8 numeric columns ("560 of 1,680 SKU-store combos shown", click row to expand, click store row for "Why this row"); buttons Finalize scenario, Export, Dismiss from comparison, scenario dropdown.
5. "What changed vs the base plan": settings comparison table (Base vs each ticked plan, with explanation text per cell).
6. "Execution impact scorecard": collapsible groups (Allocation Scale, Risk & Trade-off, Allocation Drivers, Multi-DC Logistics) each with a headline KPI per plan and a metric table with delta chips; nested DC-wise table.
7. Footer: "3 Plans Loaded · Draft · Read-only simulation"; buttons Scenario recommendation, Purge, Finalize Plan.
Needs: one view bound to several results/tables; grouped/hierarchical paging (drill by parent key); client-side filter/sort/search via paging route; view update when a Compare box is ticked (H14); buttons as governed tool calls (H13); export (files route); conditions/text from data (H12).
