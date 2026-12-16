# a2a-ui-tools-only at b4f6dc79: report (tools way only)

Branch head: b4f6dc79 (pushed, fast-forward, no force). Base: origin/main a6b6405c, merged with d28536b4 (af8e2809).

## 0. What was run, and what was not

| Head | What | Result |
|---|---|---|
| c9724964 | Full selection, 6 shards with coverage (`-m "not performance and not live and not matrix and not features and not scenario"`) | 11921 passed, 1 skipped, 9 xfailed, 0 failed |
| c9724964 | `make coverage-gate` | FAILED: 13 lines and 8 branches uncovered. Fixed in b4f6dc79 (section 4). |
| b4f6dc79 | Every touched file, run alone. Ruff, format, `make typecheck` (0 errors), the three budgets, docs-check (0 problems), contract (128 passed / 1 xfailed, the 6 Kimi skips there only because PATH lacked kimi) | pass |
| b4f6dc79 | Full suite + coverage gate | **NOT completed.** The container restart killed it. Your CI copy is the proof. |
| branch | `make matrix`, `make examples`, real Haiku | **not run by me** |

## 1. Skip / xfail inventory

### What the last full log shows (c9724964)

1 skip and 9 xfails. b4f6dc79 changes none of the markers. A Kimi or Claude CLI test skips only where that CLI is missing. Here Kimi is at `~/.kimi-code-npm/bin` and must be on PATH.

| Test | Kind | Reason (as in the marker) | Group | Tools way? |
|---|---|---|---|---|
| `tests/unit/test_bench_freeconv.py::test_a_cell_given_a_tag_runs_on_that_users_store_and_loads_nothing` | skip (runtime) | "no memory service: MEMORY_URL and TRELLIS_API_KEY" | Cannot run here: memory service off by rule. CI: skips too (ci.yml sets no MEMORY_URL). | no |
| `tests/integration/test_calls_route_cascade.py::test_the_cascade_through_a_ui_tools_own_payload_and_the_calls_route[function]` | xfail strict | "missing capability: a function target keeps no result, so render_ui's reference is refused: 'render_ui was not run: no stored result … in this run'" | Pinned capability gap. A function target has no model that reads a stub, so nothing is kept for a data reference. | **yes** |
| `…::test_the_front_end_pages_the_rendered_result_by_its_data_reference[None-function]` | xfail strict | same | same | **yes** |
| `…::test_the_front_end_pages_the_rendered_result_by_its_data_reference[1000-function]` | xfail strict | same | same | **yes** |
| `tests/integration/test_large_result_ui_flow.py::test_a_run_cut_by_its_budget_ends_partial_and_the_front_end_is_told` | xfail strict | "H13: a run cut by its budget is reported to the front end as a success" | Pinned known fault H13 | **yes**: the large-result flow's budget case |
| `tests/integration/test_result_content_kinds.py::test_a_streamed_result_reaches_the_screen_exactly` | xfail strict | "F-E: a result past query.STREAM_CHARS (64 MiB) is streamed, and its pages serve values as typed, not as the JSON held them: true as 'true', a nested value as its JSON text, '' as null, '+15' as 15, an integer past 64 bits as text" | Pinned known fault F-E | **yes**: tables-route pages of a result over 64 MiB |
| `tests/integration/test_tools_change_at_source.py::test_a_journaled_call_names_the_shape_of_the_tool_it_used` | xfail strict | "a journaled call is ToolCall(tool, args, task, step, idempotency_key): nothing of the tool's schema, side effects or a version is kept …" | Pinned known fault (journal/contracts) | no |
| `…::test_a_catalog_risk_does_not_carry_to_another_tool_of_the_same_name` | xfail strict | "the catalog's risk is kept by the tool's name and has the last word over its annotations …" | Pinned known fault (governance) | no |
| `…::test_a_conversations_allow_does_not_carry_to_another_tool_of_the_same_name` | xfail strict | "an allow is kept by the tool's name (tools/bridge.py:1135 reach(decision.tool, …)) …" | Pinned known fault (bridge) | no |
| `tests/integration/test_store_life.py::test_after_a_restart_a_runs_record_says_what_it_spent` | xfail strict | "blocked on agent-runs: a run's metadata is written at its start only (RunStart) …" | Pinned known fault, blocked on agent-runs | no |

Xfails this branch removed because they are now fixed:
- graph arm: H23/H6, by binding `harness_tools`;
- Deep Agents waiting picks ×2: 16a9b88f.

No skip hides a runnable test: every one in the log is the memory service.

### Conditional skips in the tree, outside that log

| Marker | Where | Skips here? | Skips in CI? |
|---|---|---|---|
| `needs_kimi` (skipif kimi missing and not `CI`) | tests/support/kimi.py; `adapters._kimi`; matrix test_approval_rule | only without PATH | never: with `CI` set it runs, and fails if kimi is missing |
| `needs_claude_cli` (same rule) | contract/test_native_claude.py, unit/test_bench_complex.py | no | never |
| `skipif(not docker_answers())` | integration/test_custom_sandbox_arms.py:289, test_run_history.py:867; contract conformance's docker kinds (also `live`, deselected) | no (not in the log) | GitHub runners have Docker, so no |
| `importorskip("cryptography")` | integration/test_openai_agents_as_is.py:1086 | no | no (an extra installs it) |
| `pytest.skip` when node's directory holds ripgrep | integration/test_kimi.py:252 | no | depends on the runner image; normally no |
| `needs_checkout` / no `REAL_PYTHON` | unit/test_bench_locomo.py | no (the memory repository is next door) | ci.yml checks out no sibling repository. **Likely skips in CI; please confirm in your CI log.** |
| agent-runs not checked out | tests/support/openapi.py:123 | no | same: likely skips in CI, confirm |
| bash/jq missing | unit/test_ci_gate.py | no | no |
| no unshare / root | tests/support/isolation.py | no (root) | no (passwordless sudo) |
| live xfail, shared Docker listing | contract/test_sandbox_provider_conformance.py:287 | deselected (`live`) | live job only. Known fault sandbox/shared.py:205, not the tools way |
| matrix strict xfails from cell notes | tests/matrix/test_matrix.py | — | your matrix run lists them; I did not run the matrix |

## 2. Front-end table: what the front end gets and calls after the removal

Path prefix `{path}` is the `serve_chat` mount. Every route is for the run's own user only; any other user gets 404.

| Item | What it is | What to do |
|---|---|---|
| `TOOL_CALL_START/ARGS/END` | A tool call. For a UI tool, its arguments arrive with the rows already in place of each data reference. | Render the UI tool's payload from the ARGS. |
| `TOOL_CALL_RESULT.content` | The result, or its preview: past 2,000 characters, cut. Structured results stay valid JSON. | Show it. |
| `metadata.trellis.truncated` | `true` when `content` was cut | Fetch the whole result by `result` (below). |
| `metadata.trellis.result` | The call id that names the whole result | `GET …/results/{result}`, and `…/results/{result}/tables[/{table}]` |
| `metadata.trellis.artifacts` / `meta` / `meta_truncated` | Where the whole is kept; an MCP result's `_meta` (screen-only, credentials masked) | Optional |
| `CUSTOM bound_rows` `{tool_call_id, bind: {pointer: Binding}, data: {pointer: {columns, total, next}}}` | For a call whose arguments held data references: where each reference stood, its binding (ref, table…), and how to page it | Page the rest with the tables route: `ref` and `table` from `bind`, cursor `next`. Send events on that call by `tool_call_id`. |
| `{"trellis/cell": {id, chars, prefix, json}}` in a page row or filled arguments | A cell over 100,000 characters, sent as a reference | `GET …/results/{id}` (offset/limit) for the whole cell. Parse it as JSON when `json` is true. |
| `CUSTOM file` `{name, size, content_type, source, url}` | A file kept for the user. `url` = `{path}/runs/{run}/files/{name}` | Link the name the answer says to `url`, fetched on click (307 to a 5-minute signed link, or streamed). |
| `ACTIVITY_SNAPSHOT` (activity line) | The run's calls grouped in one line | Optional collapsed view |
| `RUN_FINISHED.outcome` | `success`, `interrupt` (`interrupts[]`: `approval` / question), or `cancelled` | On interrupt, answer with `resume` on `/run`. A budget-cut run arrives as `success` plus a `warning` code `budget` (H13). |
| `RUN_ERROR` | Failure; for example, a calls-route tool the agent no longer has: "action X: no tool X in this run" | Show it. |
| `POST {path}/run` | Start or resume; `runId` optional | 422 for a used or invalid runId, 429 Retry-After when throttled |
| `GET {path}/runs/{run}/events`, `GET {path}/threads/{thread}/events` | Reconnect; thread stream | — |
| `POST {path}/runs/{run}/cancel` | Cancel | 409 once ended |
| `GET {path}/runs/{run}/files/{name}` | A kept file | — |
| `GET {path}/runs/{run}/results/{id}?offset&limit` | The whole result by call id or ref, or a cell by its id, in parts of at most 1,000,000 characters: `{id, offset, total, text, next}`. Works after a pause or on another server, and for Deep Agents-kept results (H22, e439f94d). | 404 when nothing is kept; 400 for a bad offset or limit |
| `GET {path}/runs/{run}/results/{ref}/tables` | Outline: each table's `name, path, rows, columns, sample, parent, key, sql` | 404 for an unknown ref, or a result the model read whole |
| `GET {path}/runs/{run}/results/{ref}/tables/{table}` | Page `{columns, rows, total, next}`. Query: `columns, where=col:op:value, search, sort, group, sum, limit (≤200), cursor, rows=arrays|objects` | 404 unknown table; 422 bad column/op; 400 bad value; 503 reader failure; 429 Retry-After at the reader limit |
| `POST {path}/runs/{run}/calls/{call_id}/actions/{tool}` body `{"args": {...}, "runId"?: "..."}` | An event on what call `call_id` put on screen. It becomes one governed call of `tool` (policy, hooks, approval, budgets), as a turn of the conversation with no model step, streamed as `/run`. Data references in `args` are filled, including from the rendering run after it ended or while it waits (any server). | **Send a fresh `runId` per click.** With `runId`: once; sent twice or again → 422. Without: the same tool+args by the same rendering call, while an earlier non-read one runs or waits for approval → **409 naming that run**; a read runs each time; after the first ended → a new call. 404: not your run, a call that put no rows on screen, or unknown. 429 when throttled. The same-call check is per process. |

Removed and no longer sent: `ACTIVITY_SNAPSHOT trellis.view`, `CUSTOM render`, `POST …/views/{view_id}/actions/{name}`, the `trellis/view` marker, `TRELLIS_UI_URL`.

## 3. What the model is still told (exact current wording)

- **Large-result stub** (Deep Agents' text, as it is):
  "Tool result too large, the result of this tool call {tool_call_id} was saved in the filesystem at this path: {file_path}\n\nYou can read the result from the filesystem by using the read_file tool, but make sure to only read part of the result at a time.\n\nYou can do this by specifying an offset and limit in the read_file tool call. For example, to read the first 100 lines, you can use the read_file tool with offset=0 and limit=100.\n\n{preview_note}\n\n{content_sample}".
  - For a file in the agent's own folder, the read_file paragraph is replaced by "Open that file with your own file tools, a part at a time: a range of its lines, or a search in it."
- **Rows note after the stub** (`results.QUERY`):
  "Its rows are the table {table} (columns: {columns}). For a count, a sum, an average, a filter, a ranking or a group over them, call query_result(file_path=\"{path}\", sql=\"SELECT ... FROM {table} ...\"): it computes over every row, exactly. Every result this run saved is a table of the same query, named by its tool, so one query can JOIN them. Do not add up, divide or rank rows yourself: with sql alone, query_result computes with figures you already have (SELECT 1250.50 / 37). {private}"
  - `{private}` is "The path is this run's own working copy, for read_file and query_result: the user cannot open or download it, so never offer it to them as a file." (or the `save_as` variant).
  - With a sandbox it adds `results.CODE`.
- **A table read whole**: "These {rows} rows are also saved at {path}. " followed by the same rows note.
- **Data references**: the harness itself gives the model no general instruction on `{"trellis/rows": …}`. The tool's description, or a skill, tells it (docs/tools.md). The harness's own texts that mention them:
  - **(changed in 663282d9)** query_result `keep` parameter: "Also keep every row as a stored result, by a ref a data reference or a query names." Before: "…by a ref to show or query."
  - **(changed in 663282d9)** after a kept query: "Every row is kept as {path} (ref {ref}): name it by that ref in a data reference, or query it as the table {table}." Before: "…show it by that ref…"
  - A refused reference is a tool error the model reads: "{tool} was not run: no stored result {ref} in this run. Call it again with arguments that fit its schema."
  - In a run that keeps no large result at all, the same refusal adds: ", which keeps no large result: a graph built by hand keeps them only with the harness's readers, bind `await h.harness_tools()` to its model and its ToolNode".
  - Binding refusals name the binding, e.g. "binding {prop}: no table {table} in {ref}: its tables are …", and a size refusal: "{n} characters filled, past what is sent at once (at most 1,000,000): ask for fewer rows or columns".
- **New: earlier turns' results note** (800aacdb; `past_runs.EARLIER_HEAD` and lines):
  "Large results this chat's earlier turns kept, newest first (a data reference names one by the last part of its path):\n- {path}: {tool}'s result, fetched {when}\n…\n- and N more"
  - At most 10 lines.
  - `{tool}` is "a tool" when unknown (Deep Agents' own saved file at turn start). `{when}` is "an unknown time" when unknown.
  - Only when something was kept, memory is off, and the framework does not hold the turns itself.

## 4. The three checks removed in b4f6dc79 as unreachable

1. **`bound.bindings`: "bind is an object of bindings".** Its one caller is `expanded()`, which passes `references(args)`. That function always builds and returns a `dict` of pointer → binding. Since the views were removed, no other caller exists: `git grep "bindings("` finds only bound.py:219.
2. **`bound.place` / `_step`: "binding {pointer}: no such place in the view"** (a parent that is neither object nor list, a missing key, a bad index).
   - Every pointer comes from `references()` walking the same arguments: `filled` runs on `copy.deepcopy(args)`.
   - Each step is a key the walker read from a dict, or an index from `enumerate` over a list.
   - The walker does not descend into a reference, so no pointer passes through a place another reference fills. The last step's parent is always the dict or list the reference was found in.
   - Keys are escaped (`~`→`~0`, `/`→`~1`) and unescaped in RFC 6901 order.
   - No input reaches the refusal unless a key is not a string. That is impossible for JSON arguments.
3. **`conversation.waiting`: `not a_turn(record) or turn_user(record) != runtime.user`.**
   - The listing is `runs.iterate(agent_id, thread_id, user=runtime.user, top_level=True)`.
   - `top_level` gives `parent_run_id is None`, so `a_turn` is always true.
   - `user` filters by `run_user` (user_id, else on_behalf_of). `turn_user` differs only for a run with no user_id, on_behalf_of set, and **no** `schedule_id` in its metadata. For that run the old check said "not a turn" and the new code reads its checkpoint.
   - I know of no top-level run like that (a schedule's fire has schedule_id; background tasks are child runs), but **I did not prove none can exist**. If you want zero risk, I restore the check with a test that builds such a record.
   - What is left is `record is None` (the store let the run go), which returns None.

## 5. Unfinished or unverified

- **The b4f6dc79 full suite + coverage gate never finished** (the restart). The gate failure on c9724964 is fixed only by targeted tests. Your CI run is the proof.
- **Matrix, examples, matrix-models and real-Haiku runs: not run by me** on any branch head.
- **H13** (budget-cut run reported as success to the front end) is still a pinned xfail on the tools way.
- **F-E** (pages of a result over 64 MiB typed, not as the JSON held them) is still pinned.
- **The function arm keeps no results**, so a data reference cannot work there (3 strict xfails).
- **H31's same-call check is per process.** A click served by another replica is not checked; documented. A second identical click while the first is undecided waits for the first's decision event.
- **H34**: Deep Agents' own saved result shows "a tool's result" (no tool name at turn start). No note when memory is on: memory's replay is assumed to carry the stubs, and I did not verify that with memory on.
- `Runtime.kept_calls` and the carried "trellis/calls" still carry tool **args** nobody reads (kept only for the tool name that names Deep Agents' saved tables in later turns).
- `views.BadView` keeps its name, though no views remain. agent-contracts' `trellis.contracts.views` types (RENDER_EVENT, ComponentSpec, Binding, View, ToolCallsSource, RefSource, ViewAction) are unused by the harness. Untouched, as you decided.
- `CHANGELOG` 0.7.0 wording was rewritten (unreleased). docs/research/ still mentions views (historical, left as is).
- Local leftovers: worktrees `/home/user/ui-rm` (a2a-ui-tools-only), `/home/user/ui-head` (detached 14160c22, has copied test files), `/home/user/ui-next` (local branch a2a-ui-tools-next = b4f6dc79). They need removing once you are done; I have not removed any.
