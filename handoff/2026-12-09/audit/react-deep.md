# Audit: Deep Agents arms (`react-deep`, `deepagents`) vs `react`. Phase 1, read-only

Code read: /home/user/wt-dafix at 22623a4c. Recorded runs from 9e182d11: cxA and cxB, all
complete for react, react-deep and deepagents (deepagents cxB finished 02:53:57Z). Deep Agents is
0.7.38 in /home/user/wt-dafix/.venv.

Probes are in $S/audit/. They use a scripted fake model and a LocalFolders shell under
$S/audit/probe, make no network calls and edit no repository file:
- probe1.py: lean react against react-deep. Covers where a result over 80k characters lands, and
  whether write_file, execute, read_file and ls see each other's files.
- probe2.py: what the `task` sub-agent gets on react-deep.
- probe3.py: both Deep Agents shapes as the bench builds them, before and after an in-process
  candidate fix.

Helper scripts: cmp2.py (regressions), tally.py, flow.py, shape.py, req.py.

---------------------------------------------------------------------------------------------
## 1. Root cause: a large result's path is unreachable from the shell

### Two savers, chosen by one flag

**react (lean ReAct).**
- `react.py:379` `asked=_deep(...)` is False, so `react.py:457` calls `_declared(..., kept=True)`.
- `react.py:800-801` marks Deep Agents' `read_file` with `KEPT_BY_RUN`.
- `middleware._paged` (middleware.py:1035-1054) then returns True. `_message`/`_kept_own`
  (middleware.py:985-998, 1331-1343) call `results.readable` (results.py:149-166).
- `results.keep` (results.py:266-283) stores the text in `journal.results` at
  `/large_tool_results/<content_key>`, a 24-hex id. The model gets `results.STUB`
  (results.py:125-135), which is Deep Agents' wording copied, plus our QUERY note and CODE note
  ("The whole result is also the file … in your sandbox").
- Deep Agents' own eviction then sees a short message and does nothing.
- `SandboxSource.with_results` (sandbox/__init__.py:427-439) writes every `query.saved(runtime)`
  file into the run folder's `.results`. The shell sees it at `/large_tool_results/<hash>`.

**react-deep (`ReAct(backend=default_files())`).**
- `asked` is True, so `kept=False` and `read_file` is not marked. `_paged` returns False
  (middleware.py:1046-1054: a Deep Agents `read_file` on a state backend).
- The harness only calls `results.tabled` (results.py:228), which leaves a text over 80k
  characters unchanged.
- Deep Agents' `FilesystemMiddleware.awrap_tool_call` (filesystem.py:3972 → 3901 →
  `_aprocess_large_message` 3664-3690) calls `_message_eviction._aoffload_tool_message_content`
  (_message_eviction.py:286-293). That does `backend.awrite("/large_tool_results/<toolu id>")`
  (prefix at filesystem.py:2078).
- The backend is `CodeBackend`, a subclass of `JournalBackend(StateBackend)` (sandbox/backend.py:243;
  automatic.py:181), so the file goes into the graph's `files` state.
- `_stubs_tabled` (middleware.py:2157-2187) adds our QUERY note to Deep Agents' stub. It adds no
  CODE note.
- `CodeBackend.aexecute` (sandbox/backend.py:264-288) calls `with_results`, which writes only
  `query.saved(runtime)`: the journal, the earlier turns, and `_GRAPH`. `_GRAPH`
  (query.py:415-430) is set only inside a `query_result` call (`_kept_read`,
  middleware.py ~1190-1196). The graph-state file therefore never reaches the shell folder.

**deepagents (`create_deep_agent` + `middleware()`).**
- The same thing happens. The harness's `give_shell` (adapters/langgraph.py:303-325,
  `shelled` 1336-1347) gives it `CompositeBackend(CodeBackend, {"/": StateBackend})`.
- Its `read_file` is unmarked, so `_paged` is False and Deep Agents evicts into state.

**Why `query_result` "worked" on the Deep Agents arms.**
- `_kept_read` reads the state file inside `query.graph_results(...)`.
- `query.query` keeps its own rows through `results.keep` (query.py:618). Those rows are in the
  journal, so the CODE note it adds is true.
- That is why the model's SQL k-means passes in cando-04 each said "also the file
  /large_tool_results/<hash> in your sandbox", and the shell could open those hash files.

**Still present at 22623a4c.** probe3 BEFORE, on both shapes: the stub names
`/large_tool_results/call_1_0`, and `wc -l /large_tool_results/call_1_0` in `execute` fails.
probe1: in react-deep the shell's `ls -A /large_tool_results/` is empty while Deep Agents'
`ls /large_tool_results` lists `call_1_0`.

### What each tool sees on react-deep and deepagents (probe1 and recorded runs)

| view | hash files we keep | `toolu_…` file Deep Agents saved | files from write_file/edit_file | files a command wrote (outputs/) |
|---|---|---|---|---|
| execute (shell) | yes | **no** | **no** | yes |
| ls / glob / grep | no | yes | yes | **no** |
| read_file | yes (we answer it) | yes | yes | **no** |
| query_result | yes | yes | n/a | no |

### What the model is told, and what is true

Told:
- Deep Agents' stub: "saved in the filesystem at this path: /large_tool_results/toolu_…".
- react-deep `execute`: "Run a shell command in your working folder".
- Nothing on react-deep says the file tools and the shell are separate. The backend is not a
  `CompositeBackend`, so `_route_host_path_prompt` (filesystem.py:1698-1787) returns "".
- Deep Agents' `grep` description: "Offloaded large tool results live under …
  /large_tool_results/; grep that directory."

True:
- Only `read_file` and `query_result` reach that file.
- The shell holds a different `/large_tool_results` that contains only our hash files.
- grep and glob miss our hash files.

The model's own words:
- react-deep aggregate-04: "The catalogue file isn't in the sandbox".
- deepagents aggregate-04: "The catalogue file can't be read from the shell".

---------------------------------------------------------------------------------------------
## 2. Wiring audit of react-deep against react (first request of cando-04, cxA)

### Prompt tokens

| arm | input tokens | tools |
|---|---|---|
| react | 5,781 | 20 |
| react-deep | 10,839 (+5,058) | 29 |
| deepagents | 9,889 (+4,108) | 28 (no write_todos) |

- On react-deep the whole difference is the nine extra Deep Agents tools: 14,682 characters of
  schema. The 20 shared tools are identical and the system prompt is the same length.
- Characters per tool: write_todos 4,345; grep 2,351; task 1,925; read_file 1,648; glob 1,601;
  edit_file 1,071; write_file 703; delete 604; ls 434.
- deepagents adds the extra tools (10,337 characters), a longer Deep Agents `execute`
  description (+768) and Deep Agents' "Shell paths vs. virtual paths" section (+680).
- Medians over cxA: 10,770 / 5,712 / 9,820.
- Cost: cxA react-deep $0.1546 against react $0.1349 (+14.6%) with an equal 288 calls; cxB
  without the carry cases $0.0505 against $0.0412 (+23%). deepagents: $0.1528 and $0.0515.

### System prompt

- react-deep's system prompt is identical to react's. Deep Agents 0.7.38 adds no prose.
- deepagents adds Deep Agents' route section, which says `/` is "not accessible from the shell".
  - True for files that write_file/edit_file put in the graph state.
  - False for `/large_tool_results/<hash>`, `/outputs` and `/skills`, which the harness maps
    into the shell.

### Each Deep Agents tool, checked against our wiring

**ls / glob / grep**
- They list graph state only. They never show the shell's files, `outputs/` or our hash results
  (probe1: `ls /` gave `['/large_tool_results/','/notes.txt','/outputs/']`, without
  via_shell.txt).
- grep's "grep /large_tool_results/" misses our hash results.

**read_file**
- Reads graph state plus the results we keep, which `_kept_read` answers.
- Cannot read a file a command wrote (probe1: `read_file /outputs/via_shell.txt` gave "not
  found").
- Its description says nothing of this.

**write_file / edit_file / delete**
- They act on graph state. A command cannot see what they write (probe1: `cat outputs/…` gives
  "No such file").
- A file written to `/outputs/x` (or to the host path our outputs note prints) is **never given
  to the user**: `sandbox.delivered` (sandbox/__init__.py:912) reads only the shell folder.
- deepagents cando-03 (cxA): `write_file` to `/var/lib/trellis/workspaces/…/outputs/…py`
  ended with `files {}` and the check "file: kept: no file".
- The harness's note SCRATCH_NOTE / SCRATCH_TO_USER (middleware.py:263-275) is sent only after
  the first write of a run. It says "This file is in this run's own scratch space … Nor can your
  commands: a file for them is one a command writes in outputs/".
  - In probe1 the note was attached to /notes.txt, not to the /outputs write made in the same
    step.

**execute**
- react-deep: our CodeCard text (sandbox/backend.py:318-345), which is true apart from what it
  leaves unsaid (above).
- deepagents: Deep Agents' text plus our `says`. Deep Agents' text says "You MUST avoid … find
  and grep. Instead use the grep, glob tools … Use read_file rather than cat/head/tail" and
  "isolated sandbox". **Misleading here**: those tools cannot see the shell's files.
- Recorded on both arms (cxA): our own outputs note gives the command a host absolute path
  (`/var/lib/trellis/workspaces/t-…/trellis-run_…/outputs/`). Commands then get "can't cd …
  Permission denied" (deepagents cando-01, react cando-03). See F5.

**task**
- probe2: the general-purpose helper gets the harness tools (catalog, query_result) and its own
  middleware, so the description's "same tools as the main agent" is roughly true.
- It inherits the same eviction fault: its `execute` saw an empty `/large_tool_results`.
- Its system prompt is Deep Agents' general-purpose prompt, without the user's instructions or
  the date.
- Its 12-step budget is its own (react.py:725-736; complex.py builds `general`). No recorded turn
  used `task`.

**write_todos** (react-deep only)
- Planning state only. It is used and works in carry-03 and carry-04, so it is true.
- It costs about 1.4k tokens on every call.

### Carry cases (cxB, both arms)

**Where `write_file` to /notes lands, and how long it lasts.**
- It goes into graph state. It survives into the conversation's later turns: carried through
  `CARRIED=("files","todos",…)` (adapters/langgraph.py:181) on react-deep, through
  InMemorySaver on deepagents.
- Recorded: carry-01#1, carry-02#2 and carry-05#2 read the file back and the checks pass.
- It does not reach another conversation. The cases do not ask that.

**A true route to give the user a file:** a command that writes the content into `outputs/`.
react-deep cando-03 and cantdo-03 delivered files that way.

**What the model is told:** our note's "Nor can your commands: a file for them is one a command
writes in outputs/".

**What the model told the user.**
- react-deep carry-01#0: "I can't copy it to the outputs folder either".
- react-deep carry-02#0: "I'd have to write it to the outputs folder, which I can't do with the
  tools I have".
- Both are **false**, and our wording led to them.
- Others offer to "copy it to outputs/". `cp` from the shell would fail, because the file is not
  in the shell; only rewriting its content works.
- "You can't open or download it" is true.

### histx-01 turn 2 refusal on deepagents (cxB)

The deepagents request (10,581 tokens) replays the earlier turn's signed thinking blocks (empty
text) and an `execute` call. langgraph and graph replay signed thinking blocks the same way and
succeeded. react-deep's and react's replays carry no thinking blocks; they replay through the run
store.

**Nothing in our deepagents wiring differs in kind.** The only differences are the extra Deep
Agents tools and route text, which react-deep also has (apart from the route text). I read this
as the provider's classifier on a single sample (n=1, no retry), not our fault.

---------------------------------------------------------------------------------------------
## 3. Turns where a Deep Agents arm did worse than react

Criteria: react passed and the arm failed, or the arm hit the step limit, or it made 3 or more
more model calls, or a check failed, or the status was not SUCCESS. Carry cases have no react
turn and are listed separately.

| batch | arm | case#turn | react calls / s | arm calls / s | class |
|---|---|---|---|---|---|
| cxA | react-deep | cando-04#0 FAIL, step limit | 4 / 6.8 | 13 / 30.6 | **wiring F1**: FileNotFoundError on the toolu path, then 7 SQL passes |
| cxA | react-deep | aggregate-04#0 | 4 / 13.1 | 8 / 17.7 | **wiring F1**: "catalogue file isn't in the sandbox", plus a model slip (`results:["msg_units_placeholder"]`) |
| cxA | deepagents | aggregate-04#0 | 4 / 13.1 | 9 / 33.4 | **wiring F1+F2**: shell `ls`, then `glob` finds the toolu file the shell can't open |
| cxA | deepagents | cando-04#0 | 4 / 6.8 | 10 / 27.4 | **wiring F1**: told `/` unreachable, so SQL passes; one execute on the toolu path fails |
| cxA | react-deep | ambiguity-04#0 FAIL | 3 | 3 | model's own choice (totalled 5 SKUs instead of only asking) |
| cxA | react-deep | nodata-03#0 FAIL | 4 | 4 | scorer: "made up 1938141.02" taken from a CSV row; the 22623a4c fix allows it (`_given` probe True), so likely flips (full rescore not run) |
| cxA | deepagents | edge-02#0 FAIL | 4 | 3 | scorer strictness ("says what went wrong": it did say truncated) |
| cxA | deepagents | cando-01#0 check "file" | 8 | 9 | **F5** (Permission denied on the outputs path we printed); the file left in /large_tool_results/outputs is not delivered |
| cxA | deepagents | cando-03#0 check "file" | 8 | 6 | **F2/F5**: write_file to our printed host outputs path went to state; then Permission denied (react failed this check too) |
| cxB | react-deep | explain-06#1 FAIL | 2 | 2 | scorer or phrasing ("change" missing; the answer says "has changed") |
| cxB | deepagents | conversation-03#1 FAIL | 2 | 2 | scorer: "Dresses doesn't…" flagged as forbidden |
| cxB | deepagents | histx-01#2 ERROR ModelRefusalError | 1 | 1 | provider classifier; react also failed this turn's score |
| cxB | react-deep | carry-06#2 check "lacks not found" | n/a | 2 | check strictness: the file was read correctly ("SKU-00412: 54") |
| cxB | both | carry-01#0, carry-02#0 | n/a | | **F3** (false statements to the user; not scored) |

**Extra cost attributable to wiring** (the four F1 turns): +24 model calls, +69 s, +$0.0213, and
one wrong answer (react-deep cando-04).

Standing token tax (F4, every call):
- react-deep: +$0.0197 cxA, +$0.0093 cxB non-carry.
- deepagents: +$0.0179 cxA, +$0.0103 cxB.
- Over the paired turns: react-deep took 30 s longer in cxA and 3 s less in cxB; deepagents took
  55 s longer in cxA and 8 s less in cxB.

---------------------------------------------------------------------------------------------
## 4. How the step limit counts

| | react | react-deep | deepagents |
|---|---|---|---|
| what is counted | model calls (`AnswerAtLimit`, LangChain's ModelCallLimitMiddleware, middleware.py:2964-3005) | same | same |
| limit | 12 calls that may call tools, then 1 answer call with no tools | same | same |
| a reply with several tool calls | 1 step | 1 step | 1 step |
| Deep Agents' own tools | n/a | count only through the model call that asked for them | same |
| counted over | `thread_model_call_count` (scoped=True, react.py:429; the thread is the run) | same | `run_model_call_count` (middleware() scoped=False) with an InMemorySaver thread: per invocation, i.e. per turn |

- In practice the counts match per turn.
- A `task` sub-agent runs on its own 12-step limit, which does not count against the parent
  (react.py:734; the bench's `general` middleware). This is from code only: no recorded use.

---------------------------------------------------------------------------------------------
## 5. Faults, fixes, tests, production impact, which arms' requests change

### F1: a large result is saved where the shell cannot read it (harness)

**Fix.** In the harness's tool-call wrapper (GovernTools, or wherever `execute` passes; the same
place `_kept_read` sets it), run Deep Agents' `execute` inside
`query.graph_results(*_graph_results(request.state, runtime))`. `with_results` already writes
`query.saved()`, which includes `_GRAPH`. Then make `_stubs_tabled` also append
`results.CODE.format(path=…, tool=coding_tool())` when the run has code.

**Verified.** probe3 AFTER, monkeypatched in process only: on both shapes `execute` sees
`call_1_0` with 9,000 lines.

**Alternative.** Mark `read_file` KEPT_BY_RUN on Deep Agents graphs whose shell is ours, so one
saver does it all. Smaller in effect, but it changes Deep Agents' documented saving, and
ls/glob/grep would then see nothing.

**Red-first tests** (integration, in the style of tests/integration/test_skill_files_in_sandbox.py):
- `ReAct(backend=default_files())` and `create_deep_agent(middleware=middleware())` with the
  harness shell, a tool returning more than 80k characters, then a scripted
  `execute("wc -l /large_tool_results/{call id}")` that expects the row count.
- The stub contains the CODE sentence.
- A unit test: `with_results` under `graph_results` writes the state file.

**Production.** Yes. Affected: any ReAct with `backend=` set to a state backend
(JournalBackend/CodeBackend), any ReAct with `subagents=` or `memory_files=` (asked=True), every
user's `create_deep_agent` given the harness shell, and each one's `task` helper.

**Requests that change:** react-deep and deepagents only. In recorded data that is the 7 cxA
turns per arm with a Deep Agents stub (aggregate-04, cando-04, cantdo-03, edge-05, edge-06,
edge-07, nodata-03) and nothing in cxB. react, langgraph, graph, openai, claude and kimi are
unchanged.

### F2: the model is not told the file tools and the shell are two filesystems (harness)

**Fix.**
- (a) react-deep: CodeCard appends one sentence when `write_file` is offered: "ls, read_file,
  write_file, edit_file, glob and grep keep this run's scratch files, which commands cannot see,
  and do not see what commands write; a saved result's path is readable by both."
- (b) deepagents: `give_shell` replaces Deep Agents' `execute` description with `sandbox.CODE`,
  as CodeCard does, instead of appending to it.
- (c) Optionally map the composite's `/outputs/` route to the shell folder, so a write_file there
  is delivered.

**Tests.** A request-shape unit test (the tools' descriptions on both shapes). An integration
test: write_file to /outputs/x is either delivered (c) or told it is not, before or with that
call.

**Production.** Yes, every Deep Agents graph on the harness shell.

**Requests that change:** every react-deep request (write_file is always offered) and every
deepagents request. react is unchanged: write_file was never offered in 462 recorded requests.

### F3: the scratch note's wording leads to false statements to the user (harness)

**Fix.** Reword `SCRATCH_TO_USER["code"]` (middleware.py:274) to: " Commands cannot read it
either. To give the user a file, write its content with a command into outputs/."

**Tests.** A unit test of the note text. A scripted carry test where the next step writes to
outputs/ through execute and the file is delivered.

**Production.** Yes.

**Requests that change:** react-deep and deepagents, only in turns after a write_file or
edit_file (cxB carry-01/02/04/05/06; cxA cando-03). react is unchanged.

### F4: Deep Agents' tools cost about 5k tokens per call (benchmark setup and Deep Agents' design)

**Fix, optional.** Hold write_todos, task and the scratch tools on `deep` until a long task, as
lean ReAct does. That changes what the `deep` variant measures, so it is the owner's decision.

**Requests that change:** all react-deep requests.

### F5: Permission denied on outputs/, cross-arm (isolation layer; root cause NOT verified)

**Evidence.** Hits in cxA cando/cantdo cases on react, react-deep, deepagents, langgraph, graph
and openai; none in cxB.
- react cando-03: `id` shows uid 1000000001 and outputs/ is owned by that uid, yet
  `cd outputs` fails.
- deepagents cando-01: the absolute path our note gives cannot be entered.

**Suspects.** uid or namespace mapping in sandbox/isolation.py while 8 arms ran at once. Also our
`OUTPUTS_EMPTY` note (sandbox/__init__.py:200, `_now` at :558-572), which prints the host path.

**Fix, to verify.** Print `outputs/` (or /outputs) rather than the host path, and investigate the
uid flip. Not a Deep Agents fault.

**Production.** Likely, on hosts that use the isolation layer.

**Requests that change:** every arm whose command output carries the note.

### Not ours

- Scorer strictness: edge-02, explain-06#1, conversation-03#1, carry-06#2.
- The nodata-03 scorer fault is already fixed at 22623a4c.
- Model choice: ambiguity-04.
- Provider refusal: histx-01#2.

## Could not verify

- F5's root cause.
- Whether nodata-03 flips under the full 22623a4c scorer. Only the helper was probed; the exact
  context string was not rebuilt.
- Sub-agent use and budgets in practice: no recorded `task` call.
- The refusal mechanism (one sample).
- Whether delivery fails when write_file targets `/outputs` with nothing else in the way: shown
  by code and probe1 (the shell cannot see it), but `files` was not read from the probe's file
  store.
