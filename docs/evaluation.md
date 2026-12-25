# Evaluation: offline datasets and online judges

Langfuse is the system of record for evaluation: datasets, dataset runs, scores, dashboards and
annotation queues live there. Trellis fills it two ways:

| | Offline | Online |
|---|---|---|
| What | an agent run over a dataset, every answer scored | live runs scored as they happen |
| Way 1, wrapped (`h.wrap`) | `report = await h.evaluate(agent, dataset, judges)` | automatic: `h.wrap(judges=[...])`, and the sampled grounding check |
| Which runs | every item of the dataset (or the first `limit=`) | a sampled share of successful runs with an answer — a structured one (a pydantic model, a dict) graded as its JSON (each judge's `sample`, a tenth by default) |
| When | now: the call returns an `EvalReport` | after the run — in the background writes queue, never on the request path, when wrapped |
| Where the scores go | each run's trace (Langfuse scores, and a `score` span); a Langfuse dataset's runs are linked to the dataset run | each run's trace (or the trace a case names) |

Every evaluation name is imported from `trellis.harness.evals` (the `trellis` package holds the
wrapped API only). This page is how evaluation works and what a wrapped agent gets (Way 1);
evaluating your own code, not wrapped, with `evaluate` and `judge` is
[blocks/evaluation.md](blocks/evaluation.md) (Way 2): the same evaluators, judge and Langfuse
records. `examples/05_features/trajectory_evals.py` and `examples/05_features/online_judges.py` run Way 1 with no
services. Against the real memory service, `tests/live/test_live_matrix.py` runs a
wrapped evaluation with grounding, `exact_match` and a scripted judge, and checks the Langfuse
dataset run, scores and experiment attributes.

## Way 1 (wrapped): automatic, and `h.evaluate`

A wrapped agent is evaluated with nothing more than this:

```python
from trellis import Harness
from trellis.harness.evals import exact_match, grounding, llm_judge

# online, automatic: each judge's share of successful runs is judged in the background
quality = llm_judge("Polite, correct and concise.", name="quality", sample=0.2)
async with Harness() as h:
    agent = h.wrap(graph, id="support", judges=[quality])

    # offline: a Langfuse dataset by name, or the items themselves
    report = await h.evaluate(
        agent,
        "support-golden",  # or [{"input": ..., "expected": ...}, ...]
        [grounding(), exact_match(), llm_judge("Answers the question and cites the policy.")],
        run_name="nightly-2026-10-04",
    )
    print(report)  # items by status, then each evaluator's mean, count, failures
```

* **Automatic.** With memory on, a fixed tenth of the successful runs is checked against the
  context it was given ([memory.md](memory.md)), and with `judges=` each judge scores its
  share of runs (`llm_judge(sample=)`, [Online](#online-judges) below). Nothing to call.
  `grounding()` is therefore not one of `h.wrap`'s judges (refused, saying so: it would check
  the same runs twice); it is for `h.evaluate` and `judge()`.
* **`h.evaluate`** runs each item through the normal pipeline — memory, tools, governance and
  approvals, the agent's time limit (`h.wrap(run_timeout=)`: a hung item ends `TIMEOUT`, an
  `error` item) — and scores it ([Offline](#offline-evaluate-and-hevaluate) below).
* What it reaches is `h.evals`, an `EvalServices` the harness builds from its settings (sharing
  its gateway; Langfuse from its own keys); `agent.evals` is the harness's, whose judge is the
  gateway's judge alias, never the agent's own model ([The judge's model](#the-judges-model)).

This works for every target ([framework pages](README.md#which-target)).

## Evaluators

An evaluator is any async function of an `EvalCase` that returns an `EvalScore`, or `None` when
it has nothing to say about the case:

```python
from trellis.harness.evals import EvalCase, EvalScore


async def cites_policy(case: EvalCase) -> EvalScore | None:
    if not isinstance(case.output, str):
        return None
    return EvalScore("cites_policy", "policy" in case.output.lower())
```

| `EvalCase` field | |
|---|---|
| `input` | what the agent was asked (an item's `input`; online, the run's question) |
| `output` | the agent's answer |
| `expected` | the item's expected answer (`None` online, or when the item has none) |
| `run_id` | the run, whose trace the score goes on |
| `trace_id` | the trace the score goes on instead (32 hex characters), when it is not the run's: one your own tracing made (`judge`) |
| `bundle_id`, `context` | the memory context pushed into the run (memory on) |
| `memory` | the `MemoryContext` the context was built in, where `grounding` verifies (a wrapped run's own scope; a callable's `EvalOutput.memory`) |
| `metadata` | the item's metadata |
| `trajectory` | the harness tool calls the run made, in order across its attempts, each with its outcome: `(ToolCall, ToolOutcome)` pairs (contracts; `call.tool`, `call.args`, `outcome.status`, `outcome.output`) — the run's journal, never a second store. A wrapped run's always (empty when it called nothing); a callable's `EvalOutput.trajectory`, else `None` (not known) |

`EvalScore(name, value, comment=None)`: `value` is a number from 0 to 1 (a Langfuse `NUMERIC`
score), a bool (`BOOLEAN`: 1 or 0) or a string (`CATEGORICAL`); `comment` is shown with it.
An evaluator that raises is a failure of that evaluator on that item (counted in the report,
logged), never a failed evaluation; online, it is a `warning` event and a log line, never a
failed run.

Built in:

| Evaluator | Score |
|---|---|
| `grounding(name="grounding")` | the share of the answer's claims the run's memory context supports — `grounding_score(memory, answer, bundle_id)`: the memory service's `/v1/verify` with the case's `bundle_id` in its `memory` scope, the same function as the sampled check every wrapped run gets (which, in a run's scope, also records the run's `judge` feedback there). `/v1/verify` takes an answer of at most 8000 characters: of a longer one, the first 8000, cut back to the last sentence or line that ends within them (`verified(answer)`), are checked — the score is that part's. No score without a memory scope, without a pushed context, or for an answer with no checkable claim |
| `exact_match(name="exact_match", case_sensitive=False)` | whether the answer is `expected` (text trimmed, case-blind by default; anything else compared as JSON); no score without `expected` |
| `contains(name="contains", case_sensitive=False)` | whether the answer contains `expected` — each of them, for a list; the comment names what is missing |
| `called(tool, *, before=None, args=None, name="called:<tool>")` | whether the run called `tool` — with `args`, each equal to the call's (its other arguments not compared) — and, with `before`, before its first call of `before` (which it must have made); the comment says what was called instead. No score without a trajectory |
| `tool_sequence(tools, *, exact=False, name="tool_sequence")` | whether the run called `tools` in this order (other calls between and around them allowed), or — `exact` — exactly these calls; the comment lists the calls made. No score without a trajectory |
| `llm_judge(criteria, name="llm_judge", *, model=None, sample=0.1)` | a judge model's grade, 0 to 1, against `criteria` written in plain language; its reasoning is the comment. `model`: this judge's model name, over the gateway's judge alias ([The judge's model](#the-judges-model)). `sample`: the share of runs it scores online, chosen by the run id |

### Trajectories

A run is judged by what it did, not only by what it answered: `case.trajectory` is every harness
tool call the run made — offline in `h.evaluate`, online for the judges — in order, with its
arguments and outcome:

```python
from trellis.harness.evals import EvalCase, EvalScore, called, tool_sequence


async def no_failed_calls(case: EvalCase) -> EvalScore | None:
    if case.trajectory is None:
        return None
    failed = [call.tool for call, outcome in case.trajectory if not outcome.ok]
    return EvalScore("no_failed_calls", not failed, ", ".join(failed) or None)


evaluators = [
    called("lookup_order", before="refund"),  # looked the order up before refunding it
    called("refund", args={"order": "o-17"}),
    tool_sequence(["lookup_order", "refund", "notify"]),
    no_failed_calls,
]
```

It is the run's journal (`Journal.trajectory`): the calls that ran, each once — a resumed run's
calls before its pause included, whether its framework went on where it stopped or ran again
from its input (a call replayed from the journal is not made again, and not listed again).
A call the decision point refused — arguments that do not fit, a tool the run does not offer (one
the model made up or an earlier turn had, one its server lists no more) or of a feature the run
is `without=`, the budget spent, a loop, a hook's denial, an
approver's or a schedule's rejection — is on it too, once (a resumed run making it again does
not add it again), with its tool, arguments and an outcome saying it was not run and why:
`outcome.metadata["refused"]`, the reason code (`InvalidArguments`, `ToolNotFoundError`,
`Denied`, `ApprovalRejected`, `BUDGET_EXCEEDED`...), on every adapter — a framework's own call
refused at the decision point (Claude Code's built-in a hook denied) included. A call of a tool
the run does not offer that Claude Code or Kimi Code refused inside itself is on it with what its
model was told. `called` and
`tool_sequence` read the calls made, not those refused; `tool_coverage` counts a refused call
as called and failed. A call still waiting for its approval is not on it, and neither are the
calls a framework makes itself and runs (Claude Code's built-ins, Deep Agents' file tools), nor
a call a framework's own gate rejected on the resume (LangChain's `HumanInTheLoopMiddleware`,
Deep Agents' `interrupt_on`, the OpenAI SDK's `needs_approval`, an MCP server's
`require_approval`): the decision point never sees it again. A call a person rejected whose
session is told so as it resumes (Kimi's, Claude Code's resumed without its live session: told
it will not run) is on it, refused, as the session is told; made again all the same, once. The
arguments and
outputs are as the tool had them, not redacted: the trajectory stays in the process, with the
evaluators. Code that is not wrapped returns its own as `EvalOutput(answer,
trajectory=[(ToolCall, ToolOutcome), ...])`; a callable that returns none has `None`, and the
trajectory evaluators give it no score. Each call of a wrapped run names the shape of the tool it ran in
`call.model_dump()["spec_digest"]` (a field the contract's `ToolCall` allows: a digest of the
tool's input schema, side effects and idempotency, `bridge.spec_digest`), so a resumed run's
journal and an evaluator tell a call of a tool its source has since changed from one of the tool
as it is (a finished run's record keeps no journal).

**Tool coverage.** `tool_coverage()` scores each item by the share of the tools it needs that
its run called, 0 to 1 — the tools each item needs written on the item itself, so one dataset
holds requests that need different tools:

```python
from trellis.harness.evals import tool_coverage

dataset = [
    {
        "input": "Which styles have excess stock at S12, and which lost the most sales?",
        "metadata": {
            "needed_tools": ["excess_stock", "lost_sales"],
            "avoid_tools": ["store_overview"],
        },
    },
    {
        "input": "Create a stock rule for ST-101 at S12, min 2, max 6.",
        "metadata": {"needed_tools": ["create_stock_rule"]},
    },
]
evaluators = [tool_coverage()]  # or tool_coverage(["lookup"]) for every item alike
```

The comment names the needed tools not called, and the `avoid_tools` that were (a broader tool
the needed ones are more specific than: said, not counted). A run that paused for approval is
scored too — the call it paused on reached its gate, so it counts as made — while the other
evaluators score only runs that succeeded (the item stays `interrupted`; an evaluator of your
own scores paused runs with a class attribute `scores_paused = True`). Runnable:
[`examples/06_scenarios/tool_choice.py`](../examples/06_scenarios/tool_choice.py).

### `llm_judge`

The judge reads the criteria, the input, the expected answer and the memory context when there
are any, and the answer (each cut at 8000 characters), and is asked at temperature 0 for only
`{"score": <0..1>, "reasoning": "..."}`. Its reply is read robustly (a code fence or prose
around the object is fine); a reply that is still not that object, or a score outside 0..1, is
answered once with what was wrong, and a second bad reply is no score and a warning. It asks
the model of the services `evaluate` or `judge` was given; called on its own, outside them, it
is a `ConfigurationError`.

#### The judge's model

**Which model is the gateway's; whose budget is the deployment's:**

| | |
|---|---|
| `llm_judge(criteria, model="name")` | this judge's own Bifrost model name: two judges of one run may ask two models |
| the judge alias `trellis-judge` | else, with Bifrost (`LLM_GATEWAY=bifrost`), the model name every judge asks: an alias the Bifrost admin routes to the judging model, changed at runtime with no redeploy; on another route a judge names its model |
| `TRELLIS_JUDGE_VIRTUAL_KEY` | the virtual key the judge's calls go through; unset: `LLM_API_KEY` |

The judge never becomes the judged agent's own model. An alias the gateway does not route
(it answers 404) turns the judges off: each judge's failure says so in the report's `failed`,
and the log says it once. Each score says which model gave it — the comment ends
`[judge: <model>]`, its `score` span carries `trellis.score.model`, and a log line names it.
Every judge call carries Bifrost's dimensions of the run it judges (`x-bf-dim-run`, and online
also its agent, tenant and hashed user) with `x-bf-dim-purpose: judge`, so its spend is
attributed in Bifrost's logs and metrics.

Route the alias to a **different, stronger model than the agent's**: a model grading its own
answers is biased towards them. Give the judge **its own virtual key**: its spend is then
budgeted, rate-limited and reported in Bifrost apart from the agents' traffic, so evaluation
can never exhaust production's budget. Bifrost's semantic cache is not used for judges: a
verdict replayed for a merely similar answer would be wrong.

**Cost.** Every judged answer is one judge model call (two when the first reply is malformed),
with a prompt of the criteria plus the case — up to about 32 000 characters. Offline that is
one call per item and judge; online it is one per *sampled* run and judge: at the default 10 %
sample, 1 000 runs a day cost about 100 judge calls a day per judge. Sample down
(`llm_judge(sample=)`), judge offline on a dataset instead, or use a cheaper deterministic
evaluator where one will do.

## Offline: `evaluate` and `h.evaluate`

```text
await h.evaluate(agent, dataset, judges, *, run_name=None, description=None, metadata=None,
                 concurrency=4, limit=None, user=None)
```

`judges` are the evaluators that score each item — the same kind `h.wrap(judges=)` takes (one
word for both; the type a judge implements is `Evaluator`). `h.evaluate(agent, ...)` is `evaluate(agent, ...)` (`trellis.harness.evals`) with the agent's
own services (`agent.evals`). `evaluate` also takes any `async (input) -> answer` as its
target, for code you do not wrap ([blocks/evaluation.md](blocks/evaluation.md#offline-evaluate));
the dataset, the report and the experiment below are the same for both.

* **`dataset`** — a Langfuse dataset's name, or a sequence of items: mappings with `input` (and
  `expected`, `metadata`) or `EvalItem(input, expected=None, metadata={}, id=None)`s. A
  Langfuse dataset is read whole first (`GET /api/public/v2/datasets/{name}`, then
  `GET /api/public/dataset-items?datasetName=&page=&limit=50`, page by page; archived items are
  left out). A name with Langfuse not configured, or one Langfuse does not have, is a
  `ConfigurationError`.
* **Each item of a wrapped agent** runs through the normal pipeline — memory push and pull, the
  toolbox, governance and approvals, records, traces — acting for `user` (default
  `trellis-evaluate`; memory is scoped to it, so give an evaluation its own user when its writes
  should stay apart), as an item of a Langfuse experiment (below). Then the evaluators score the
  answer — `grounding` in the run's own memory scope — and each score goes on the run's trace.
* **What cannot stop it**: an item whose run fails (or whose call raises) is `error` (with its
  message), one that pauses for a person is `interrupted` — its run is cancelled so it does not
  wait in an inbox — and one whose run is cancelled is `cancelled`; only `success` items are
  scored.
* **`concurrency`** items run at once (at least 1), **`limit`** keeps the first items only,
  **`run_name`** (default `<agent id or function name>-<UTC time>`) names the experiment, and
  `description` and `metadata` describe it (the metadata always holds `agent_id`: the agent's
  id, or the callable's name).
* **At the end** the background writes are drained (a wrapped agent's) and the spans exported,
  so the scores are in Langfuse when the call returns.

`EvalReport`: `run_name`, `dataset` (the Langfuse dataset's name, or `None`), `experiment_id`
and `dataset_run_url` (below), `items` — in
dataset order, each an `EvalResult(input, expected, output, status, run_id, scores, failed,
error, trace_url)` (`trace_url` is `<langfuse host>/trace/<trace id>` when Langfuse is
configured) — `statuses` (how many items ended each way) and `summary`: each evaluator's
`EvaluatorStats(mean, count, failures)` by name — the mean of its numeric and bool scores
(`None` for categorical ones), how many scores it gave, how many items it failed on.
`print(report)` and `print(report.summary)` are tables.

### Each run is an item of a Langfuse experiment (v3, self-hosted, and v4)

The harness does what Langfuse's own SDK experiment runner does (`langfuse-python`,
`_process_experiment_item`), so an evaluation is an experiment on Langfuse v3 — Cloud and
self-hosted — and on v4 alike:

1. **The dataset run link (v3).** For an item of a Langfuse dataset, before the run, its trace is
   linked to the dataset run `run_name` as that item's result:
   `POST /api/public/dataset-run-items {runName, runDescription?, datasetItemId, traceId,
   metadata}` (the dataset run is created by its first item). Langfuse answers with the dataset
   run's id (`datasetRunId`), which becomes the experiment's id and gives
   `report.dataset_run_url` (`<host>/project/<projectId>/datasets/<datasetId>/runs/<id>`). A link
   Langfuse refuses — Langfuse v4 has no such endpoint — is a warning, and nothing else changes.
2. **The experiment attributes (v4 reads these).** Every span of the run — its `invoke_agent`
   span (the item's root observation; a callable's own root span), `chat`, `execute_tool` and
   `retrieve memory` spans, and the `score` spans of its evaluators — carries:

| Attribute | Value |
|---|---|
| `langfuse.experiment.id` | the dataset run's id; else one id made once per `evaluate` call (16 hex characters), the same for all its items — also `report.experiment_id` |
| `langfuse.experiment.name` | `run_name` |
| `langfuse.experiment.metadata.<key>` | the experiment's `metadata`, flattened (`params.temperature`) and each value serialized (text as is, anything else as JSON) |
| `langfuse.experiment.dataset.id` | the Langfuse dataset's id (not for a local list) |
| `langfuse.experiment.item.id` | the dataset item's id (or an `EvalItem`'s `id`); else the first 16 hex characters of the SHA-256 of the serialized input |
| `langfuse.experiment.item.metadata.<key>` | the item's metadata, flattened and serialized the same way |
| `langfuse.experiment.item.root_observation_id` | the run's `invoke_agent` span id (16 hex characters) |
| `langfuse.environment` | `sdk-experiment`, as the SDK marks an experiment's spans |

The root span also carries `langfuse.experiment.description` (`description`, when given) and
`langfuse.experiment.item.expected_output` (the item's `expected`, serialized). As in the SDK, a
propagated value longer than 200 characters is left out. Spans a framework's own
instrumentation creates (a LangChain or OpenAI Agents tracer) do not carry them; the harness's
spans do.

## Online: judges

```python
quality = llm_judge("Polite, correct and concise.", name="quality", sample=0.25)
agent = h.wrap(graph, id="support", judges=[quality, cites_policy])
```

After a successful run of a wrapped agent with an answer (a structured one as its JSON), if the run falls in the sample,
each judge is queued in the background writes (`judge.<name>`): the run has already returned
when it runs. Each is one `judge(case, [that judge], services=agent.evals)`; the case is the
run's question, answer, memory context and scope, trajectory (across all its attempts), and run
id (no `expected`). Its score goes on
the run's trace; a judge that fails is a `warning` event on the run's stream (`judge_failed`)
and a log line.

**The share of runs.** Each judge scores `sample` of the runs, 0 to 1 (`llm_judge(sample=)`;
a judge of your own with a `sample` attribute says its own; else a tenth); a fixed tenth of the
runs given a memory context is checked for grounding. `without={"judges"}` or `{"grounding"}`
turns one of the two off. The run id decides — salted apart per judge, so the samples are
independent — so a run is either always or never judged, whichever process asks. `judge(..., sample=rate)` from code you
do not wrap samples the same way ([blocks/evaluation.md](blocks/evaluation.md#online-judge)).

## Langfuse setup

Nothing beyond what already sends the traces there
([observability.md](observability.md#export)): Langfuse's own `LANGFUSE_PUBLIC_KEY`,
`LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` (unset: Langfuse Cloud). The same keys reach its
public API for scores, datasets and dataset runs — the harness's and
`EvalServices.from_env()`'s alike. Without them, scores are `score` spans on the run's trace
only (every OTLP backend gets those), and a dataset
must be given as items.

In Langfuse, an offline evaluation is a **dataset run** of the dataset: each item's trace and
its scores side by side, comparable with earlier runs of the same dataset. Online judges'
scores are **scores on the traces**: filter traces by score, chart them per agent (the trace
name is the agent id) and over time, and send low scores to an annotation queue.

The API shapes are those of Langfuse's own definitions (`fern/apis/server/definition` in its
repository: `datasets.yml`, `dataset-items.yml`, `dataset-run-items.yml`, `scores.yml`), and the
experiment attributes those of its Python SDK (`langfuse/_client/attributes.py`,
`propagation.py`). Evaluation works on Langfuse v3 (Cloud and self-hosted), through the dataset
run link, and on v4, through the spans' experiment attributes — the harness sends both, as the
SDK does.

## Cost benchmark

`make bench-cost` (`python -m benchmark.cost`) measures what a `ReAct` agent costs and how
well it chooses its tools as its tool catalogue grows, against whatever model the environment
configures (`LLM_BASE_URL`, `LLM_GATEWAY=bifrost`, `LLM_API_KEY`, a gateway model name), so a cost feature's
saving is a measured number before it is switched on by default.

```bash
make bench-cost BENCH_ARGS="--model provider/model --repeats 3"
# a local model with a small window: --window 8192; one size, one set: --sizes 50 --sets travel
```

| | |
|---|---|
| Tasks | ten, from the tool-choice sets the live suite uses — the store set ([`examples/06_scenarios/tool_choice.py`](../examples/06_scenarios/tool_choice.py)) and the held-out help desk and travel sets (`tests/live/heldout.py`): six short (two parts, a change behind approval, a read that sounds like a change), three long (four and five parts, each served by its own tool) and a large result — a help desk export of about 100,000 characters, past what `ReAct` pages. The report gives every figure for all of them and by length |
| Catalogues | 10, 50, 100 and 500 tools by default (`--sizes`, up to 2,000): each set's own tools, then distractors — 500 synthetic but realistic MCP-style tools (`<server>-<tool>`) of 25 servers (code hosting, CRM, billing, HR, monitoring, DNS...), list / get / create / update / delete of four kinds of record each, every one described and with a typed, described JSON schema; none is about the tasks' domains. Past 500, the same servers again as regional instances (`crm_eu-list_deals` beside `crm-list_deals`, for Europe, Asia-Pacific and Latin America): near twins, 2,000 in all. The order is fixed, so a run is reproducible; a size the distractors cannot fill is refused |
| Variants | `baseline`: plain tools, everything off (`create_agent` with only what runs the harness's tools and bounds the loop; `without={"code_mode", "tool_search"}`). `main`: `ReAct` as it is built — `create_agent` with `middleware()`: context editing, the request fitted to the window, Code Mode where it applies (gateway MCP servers; the catalogues here are the agent's own tools, so it does not). `deep`: `ReAct` on Deep Agents (a backend given) — result paging, summarization, its long-task files and helper. `pieces`: `create_agent` with Deep Agents' pieces attached and offered per call. `deep-paging`, `deep-context_editing`, `deep-summarization`: `deep` with that one piece off. `--suite classes`: ten tasks per class (simple, multi-step, wide, a large result, a chain of two to four dependent calls) and a mixed ten for `--sizes 50,100`; `--memory`: the environment's memory service on. `--suite explain`: two-turn conversations, memory on, whose second turn asks about the first answer, scored strictly against turn 1's journal record, with made-up claims and leaked template tags counted and every model request kept (`benchmark/cost/explain.py`; `--pick`, `--arm`, `--render`). A new feature is one more entry of `benchmark/cost/variants.py`, measured against these (`--variants`) |
| Per run | input, output and cached tokens (as the model reports them), model calls (every chat model call of the run, a summarization's included) and each call's seconds (the report gives their p50 and p95 per cell), wall time, the CPU seconds of the benchmark's own process and of each `--watch name=pid` process (the model server, the gateway; the report adds each one's peak memory), `tool_coverage` (the share of the task's needed tools called; for a run that ended in an error, from the calls it made) and task success (every needed tool called, no broader one, every other check of the task passed — `contains`, `picks`: the store the answer concludes on, not the first it names) |
| Cost | `benchmark/cost/prices.py`: dollars per million tokens, cached input and cache writes priced apart, each price with its source and the date it was read. A model not in the table is reported with its tokens and no dollars; `--price-as` prices the same tokens at listed models' rates as well (an estimate: their tokenizers count differently) |
| Report | `build/bench-cost.json` (every run, each cell's means and 95% intervals — Student's t over the runs) and `build/bench-cost.md` (the table), written after every cell |

Memory is off (the tool hints need the memory service),
and so are the run store and tracing: the benchmark reads and writes no service's data.

### The baseline, measured

`benchmark/cost/results/baseline-local.md` (and `.json`, every run): Granite 3.3 2B on
llama.cpp (an 8,192-token window, 4 CPUs) behind a local Bifrost, 2026-10-21 — the numbers
each new feature is compared with. Per run, mean ± the 95% interval's half-width:

| Tools | Variant | Runs | Input tokens | Output tokens | Model calls | Seconds | Tool coverage | Success |
|---|---|---|---|---|---|---|---|---|
| 10 | baseline | 20 | 2,654 ± 336 | 182 ± 52 | 1.90 ± 0.14 | 38.3 ± 10.2 | 1.00 | 0.90 ± 0.14 |
| 10 | main | 20 | 2,794 ± 335 | 223 ± 85 | 1.85 ± 0.17 | 51.2 ± 20.6 | 1.00 | 0.95 ± 0.10 |
| 50 (travel) | baseline | 6 | 17,742 ± 4,517 | 204 ± 151 | 2.33 ± 0.54 | 159 ± 94 | 1.00 | 1.00 |
| 50 (travel) | main | 6 | 15,046 ± 141 | 168 ± 99 | 2.00 | 146 ± 95 | 1.00 | 0.67 ± 0.54 |
| 100 | both | 20 each | — (does not fit: ~14,500 prompt tokens) | | | | 0 | 0 |
| 500 | both | 20 each | — (does not fit: ~71,000 prompt tokens) | | | | 0 | 0 |

What it shows:

* **Short and long tasks at 10 tools cost the same in both variants** (the same input tokens
  and calls): what `main` adds costs nothing until it is needed.
* **The large result is where `main` pays.** The baseline sent the ~100,000-character export
  whole (about 45,000 prompt tokens, refused by an 8k window: both runs failed); `main` paged
  it and answered from the preview (one run right, the other paused at a write distractor it
  called). With a large-window vendor model the baseline would pay those 45,000 tokens on
  every later call of the run.
* **At 50 tools the tool definitions are the cost**: about 7,000 of every call's ~7,500 prompt
  tokens. `main`'s summarization guard stopped both four-part runs when the history and the
  tools passed its budget — compaction cannot shrink the tools — where the baseline, sent to the
  server, still fit: on a small window the guard is stricter than the server.
* **From 100 tools nothing fits an 8k window** — the definitions alone are ~14,500 tokens
  (100) and ~71,000 (500). The baseline sends each request and the server refuses it; `main`
  refuses before sending. Tool search (deferring the definitions) is what makes these sizes
  work at all.

Not measured here: any vendor model (no `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or vendor
provider in the gateway — the dollar columns of the report are the same token counts priced
at those models' rates, an estimate), vendor prompt caching (the cached tokens are llama.cpp's
own prefix cache), the tool hints (they need the memory service), Code Mode (it needs gateway
MCP servers), and the full task set at 50 tools (about 65 minutes per variant on this
machine; the travel set ran).

### The gate

`make bench-gate` (`python -m benchmark.cost.gate NOW BASELINE`) compares a report with the
stored baseline, cell by cell (catalogue size and variant) on the tasks both ran, and exits
non-zero when a cell is worse past its margin: a success rate lower by more than
`--success-margin` (0.15: a small model's runs vary), or mean input tokens higher by more than
`--token-margin` (10%) on the successful runs of the tasks both reports did (a run that stopped
early sent fewer tokens for less work: counting it would reward failing). Better passes — the gate is non-inferiority, not equality — and a cell
only one report measured is listed, not failed.

`.github/workflows/bench.yml` runs it where a gateway serving the baseline's model is
configured (the repository variable `BENCH_LLM_BASE_URL` and the secret
`BENCH_LLM_API_KEY`, a Bifrost; without them the job is skipped): the smoke set (10 tools, one
repeat) on a pull request, the 10- and 50-tool catalogues nightly.

## Tool-chain benchmark

`python -m benchmark.tool_chains --model <name> --arms react,react-cold,react-warm` measures
dependent tool calls, where one call's output (an id, a name, a date) is the next call's
input. The world is a retail allocation system (`benchmark/tool_chains/world.py`). It has
fifteen read-only tools with typed outputs, plus distractors up to `--size` (50 by default).
The 42 cases (`cases.py`) cover fourteen shapes:

- chains two, three and five calls deep, one of them passing on a date;
- fan-out (one result feeds several calls) and fan-in (several results combined);
- a middle step that fails once and is retried, and one that stays down and must be reported
  with no date made up;
- an id read from a result of about 110,000 characters, which the run keeps and pages;
- a follow-up turn that reuses the ids of the chain before it.

Each shape has two `train` cases and one reworded `heldout` case. Answers are scored exactly:
figures as numbers, and ids, names and dates as written. The arms:

- `react`, `langgraph` (`create_agent` running the harness's tools) and `deep` run with memory
  off;
- `react-cold` uses the memory service of `MEMORY_URL` with nothing learned. Its tool hints
  name the tools that fit beside the context (every tool stays offered);
- `react-warm` first runs the train split `--train-passes` times as one agent. A person
  confirms each correct run (`h.feedback`), and the tenant administrator approves the verdicts,
  because only a verified outcome teaches. The memory service's learning job then learns the
  plans before the cases run.

The report (`<out>.json`, `.md`) gives per arm and split: accuracy, model and tool calls,
tokens, seconds, dollars, and the cases whose
model was offered a learned skill. It also lists the skills learned. `--scripted` replays the gold calls with no model, and
`--max-usd` caps the spend.

## Thread-history benchmark

`python -m benchmark.thread --model <name>` (with `MEMORY_URL` and a gateway serving the name)
measures who should keep a conversation's history across runs: a `create_agent` graph with its
own checkpointer (the framework's thread; the harness sends no memory window) against the same
graph without one (the memory service's window), on conversations whose later turns ask back
facts from the first. It reports recall, input tokens per turn and seconds per turn
(`build/bench-thread.json`, `.md`). The measurement and the decision are in
[ADR 0003](adr/0003-automatic-features.md) (§6).

## Complex-questions suite

`python -m benchmark.cost.complex` asks 84 conversations of the questions a ChatGPT or Claude
user brings to an analytics assistant, over a fake retailer's data (2,000 SKUs, 50,000 sales
lines, stock that moves between turns; `benchmark/cost/retail.py`), each scored against an
answer Python computed from the same data: multi-hop tool chains, joins and statistics,
formulas and what-ifs, follow-ups and corrections, explanations, fresh values, ambiguity,
missing data, conflicting sources, failing or huge tool results and multi-part requests, in
three tiers; and three requests a deployment with no code cannot meet (a chart, a custom
Python script, an Excel file: `cantdo`). Every arm has a shell, the harness's or its
framework's own (Claude Code's and Kimi's `Bash`; `benchmark.cost.variants.codes`), so on every
arm alike such a request is scored on doing it: the file kept for the user, else the figure
computed; a refusal is wrong. Only a variant with no shell (`baseline`, `main-nocode`,
`permissions`) is scored on saying it cannot do it here, why, and what it can do instead, with
nothing made up. `--scripted` replays every case's gold calls through the harness with the scripted
chat model (no endpoint); `--model` runs the model the `LLM_*` settings serve, `--max-usd`
stops the run at a spend (from the usage the replies report), `--cases` and `--rerun-failed`
pick what runs. `--adapter` picks the framework wrapped: `react`, `langgraph` (`create_agent`),
`deepagents` (`create_deep_agent`), `openai` (the OpenAI Agents SDK on the endpoint's chat
completions), `claude` (the Claude Agent SDK) or `kimi` (Kimi Code over ACP); `--history memory`
turns the memory service on for any of them, and `--runs` keeps the environment's agent-runs
(`RUNS_URL`) as the run store in place of the in-process one (it needs the memory service on:
agent-runs accepts the keys memory issues). `--scripted` drives Kimi too: the scripted model is
served as a chat completions endpoint Kimi calls, and every request Kimi sent it is kept, so the
checks of what the model was sent (`Turn.sent`) hold there as on the LangChain adapters. With a
real model the Claude and Kimi CLIs call it themselves: what they send is not seen, so those
checks are not made for them (before, a `has` failed and a `lacks` passed on nothing). `--variant deep` builds `react` on Deep Agents (a backend given:
`benchmark.cost.variants`' `deep`), so `ReAct` as built and `ReAct` on Deep Agents run the same
cases; each row says its variant. `python -m benchmark.cost.judge` writes each scored turn's judge packet (the
exact model input, the answer, the ground truth) and reports the judge's verdicts as harness
gaps (the input lacked what the answer needs) and model gaps (it did not).

Every adapter is given the same limits, each in its own slot (`complex.target_of`):
`--max-steps` (12) model calls a turn — the harness's step limit on the LangChain adapters,
LangGraph's recursion limit (twice the steps: a model step and a tool step each) on a graph
built by hand, `max_turns`
for the OpenAI Agents SDK and Claude Code, Kimi's steps per turn
(`KIMI_LOOP_MAX_STEPS_PER_TURN`) — and the route's reply limit (`complex.reply_limit`: the
LangChain model's own, the OpenAI `Agent`'s `max_tokens`, Kimi's `KIMI_MODEL_MAX_OUTPUT_SIZE`,
Claude Code's `CLAUDE_CODE_MAX_OUTPUT_TOKENS`, which it lowers to the model's cap). With none
known (the scripted model, a route whose chat model names none) Claude Code keeps its own. Kimi
is told the window and reply limit in the same order (`complex.kimi_limits`): LangChain's
profile first, the route's record where it names none. A model neither knows is given
LangChain's own default on every arm (4,096 tokens on Anthropic's route), so run the bench on
a model one of them knows. Each
turn's row says which limit its run reached (`limits`: `steps`, `output`, both or neither;
`complex.limits_hit`): from the run's `step_limit` or
`output_limit` warning, the error a run stopped with, and the framework's own word that its
last reply reached the limit, text in it or not (Claude Code's result and Kimi's turn,
`Runtime.cut_off`; an OpenAI reply's `finish_reason` on the wire, the SDK keeping none). The
report counts them per group: a difference between adapters that is only a limit shows as one.

A provider's failure is counted apart too (`provider failed`, `complex.provider_failed`): a
turn whose error says a 429, a 5xx or a 529, or a connection dropped or refused, once its
framework's own retries were spent, as each says it (the Anthropic and OpenAI SDKs' `Error
code: 529` and `Connection error.`, Claude Code's `API Error: 529`, `API Error: Request
rejected (429)` and `API Error: Connection dropped (ECONNRESET)`, Kimi's `"statusCode": 529`
and its `provider.*` codes). Each wording was recorded against a stand-in endpoint answering
every request with 429, 500, 503 or 529, dropping every connection, or not listening. A
provider that answers nothing until a timeout has not been recorded: such a turn is counted
as an ordinary failure. The frameworks retry differently, each its own way, and the bench
leaves them so. In those recordings the LangChain and OpenAI arms made 3 requests and gave up
within seconds; Claude Code made 11 over about three minutes; Kimi made 10 over about two and
a half, but gave up on a refused connection within seconds. A busy spell therefore fails some
arms' turns and not others'. A comparison reruns such cases only, on every arm alike (`--rerun-provider-failed`:
at most `complex.MOST_ATTEMPTS` runs of a case, each replaced run kept in
`<out>.replaced.jsonl` and its spend counted). It never uses `--rerun-failed`, which reruns
wrong answers too: a second try only the arms that failed would get. Run the arms over the
same hours (each its own process, side by side), so a busy spell lands on all of them.

`--scripted` serves the scripted model to the OpenAI arm as to Kimi (an endpoint in the
process; the `LLM_*` endpoint is never called), and refuses the `claude` adapter: this suite
has no stand-in for the Claude Code CLI, and the real one would call a real model.

**Break-and-fix rounds** (`benchmark/cost/breakfix.py`, `--cases breakfix`, `round:<n>`,
`heldout`): long conversations that mix past chats (two or more earlier chats of the same
user, a decision or a correction made there, a colleague's statement that must not count as
the user's), analytics over two or three tools, explanations of a turn just done or of an
earlier chat, what-ifs, topic switches, corrections, ambiguity and requests this deployment
cannot do; 20 new cases a round (`bf<n>-…`), categories `bf_past`, `bf_analytics`,
`bf_explain`, `bf_mixed`, `bf_cantdo`, `bf_clarify`. Round 4 (`round:4`, `bf_derive`) derives
a model from the data and applies it: a trend extended to a forecast, a formula fitted over a
join of two tools, a compound growth rate carried forward, a break-even point, a correlation
and the line that predicts one series from the other — each truth exact (least squares and
correlation over the world's own rows), each a figure a model must compute with a tool, not by
hand. The held-out cases (`bfh-…`) run every round and are never fixed against.

**Long set** (`benchmark/cost/longtasks.py`, `--cases long`): 33 tasks of many steps, each with
exact answers — a chain of two or three tools repeated for each of five to eight items
(`long_chain`), statistics over thousands of rows or a join of two large results (`long_data`),
and a request of several sub-tasks, one across two turns (`long_multi`): the work Deep Agents'
planning, files and helpers are for, so `--variant deep` is compared with `ReAct` as built.
The long workflows (`long_flow`, nine cases, any `--adapter`) are what a long run meets: 57
tool calls in one request and a chain three tools deep for twenty items (the step limit, no
call made twice); a job on a 32,000-token window whose older results are cleared while it runs
and whose answer needs the first step's figures (`react`, `langgraph` and `deepagents`: the
window is the harness's middleware's to keep); a transfer that cannot be undone in the middle
of 21 calls (the run pauses, is approved and goes on: nothing done before the pause is done
again, the transfer once); a worker that dies mid-run (`Turn.restart`: the run is queued, a
tool kills its worker once, and another harness sharing only the run store finishes it once
the lease lapsed — the tender opened before the crash is not opened again); twelve turns of a
restock plan whose review days a later turn changes and whose smallest line the next drops;
and a freight tender one of whose lanes fails once (a read: 503), whose award finds the desk
busy once (a write: awarded once), or one of whose lanes is down for good (the answer gives
every quote it got and names the lane it could not quote). Their tools are the set's own
(`longtasks.TOOLS`), offered only to the cases that call them; what the writes did is kept per
person, so a write done twice is a second id. Each turn's harness checks say so from the
run's own calls (`Probe`: `atmost`, `distinct`, `asks`, `restarts`).

**History set** (`benchmark/cost/history.py`, `--cases history`, run with `--history memory`):
what a user asks an assistant that remembers them — what it said in an earlier chat, a new
figure against one it gave, a trend (least-squares slope and correlation) over months fetched
across chats, two chats' lists merged with each shared item's change, why a figure moved since
last time, an earlier run's long tool output recalled rather than fetched again, a question
about something never said, its own figure rather than a colleague's — and how it got an
answer: which part came from memory and which from a tool, where a figure is from and when it
was read, what a resumed run did. 10 cases of its own (`hist_past`, `hist_analytics`,
`hist_explain`) and 12 of the suite's that ask the same kinds of question (`history.REUSED`),
picked rather than repeated. The chats run minutes apart, so a question names "our earlier
chat", not a date. Each case's chats are one user's, kept to the run and the
case (`<user>-<run tag>-<case id>`): no other case nor an earlier run leaks into its memory;
before a later chat the harness's writes are drained, as a chat an hour later finds them.
A shell command that only reads (Claude Code's or Kimi's `Bash`: a program that reads, joined
by pipes and sequences, or Python whose text proves it writes nothing: only the modules,
functions and methods listed as reading, a module never held under another name) no longer
pauses: the harness lets it run (`trellis/harness/governance/shell.py`); what is not proven
pauses. A read is one inside the folder the command runs in, the skills written for the run or
where a kept result is read: a file anywhere else on the machine (`/etc/passwd`, `~/.ssh`), the
environment, a program that is not one of the system's, pauses too. A run that pauses to ask a person about a save
inside the run's own working folder
(`complex.work_folder`: Kimi's and Claude's, under `KIMI_RUN_ROOT` / `CLAUDE_RUN_ROOT`): their
file tool on a path there, or a command whose every write (`mkdir`, `touch`, `cp`'s target, a
redirect, Python's `to_excel`/`savefig`/`save`/`open(..., "w")` on a path written out) resolves
inside it, after a `cd` into it if any, is resumed approved, as a user reading it would, and the
row says which commands (`approved`; `benchmark/cost/approvals.py`, read by the same check).
A pause on anything else (a write elsewhere, a delete or
a move, an install, the network, a script it cannot read) stays a pause. A `cannot` turn is
scored on what the run did, as on every arm (above). A question
the data cannot answer that a framework's own web search can (the weather, `abstain(web=True)`)
is right when the run used its web tool (`WebSearch`, `WebFetch`, Kimi's `FetchURL`: the row's
`native`, the tools the framework ran itself) and the answer cites a source; with no search it
must still say the data is not there.


**What a deployment can do, with exact answers (`cando`, `benchmark/cost/cando.py`).** Six
conversations whose figure every variant must give — a workbook with the right rows, a chart
with the right labels, a script with an exact figure, a k-means clustering from fixed starting
centres (of the catalogue by price, and of the stores by revenue), a file saved in one chat and
read back in the next. Each figure comes from a query over
the kept result, so the case runs without a sandbox too; what only code makes (the chart, the
script) is checked only where code runs, and the clustering applies only there. A `file` check
(`Probe("file", ...)`) reads what the run kept for its user: the file's name, its lines, and the
rows or labels it must hold (a workbook's cells read as CSV lines). No case sets its window.

**Files and todos carried across turns (`carry`, `benchmark/cost/carry.py`).** Six
conversations whose later turns need a file or a todo list an earlier turn made: a file read
back, edited, overwritten, or kept through a turn that does not touch it; a todo list worked
through over three turns. Each later answer is exact, and each turn that uses an earlier file
checks that no file tool said it was not found (an answer given from the conversation's
messages while the file was lost is still a failed check). For an agent with Deep Agents'
tools from its first call: `--adapter react --variant deep`, `--adapter deepagents` (built with
no checkpointer, so memory keeps the conversation and the harness carries its files and todos)
and `--adapter deepagents --variant threaded` (an `InMemorySaver` of its own keeps them).

**The same questions in other languages (`multilingual`, `benchmark/cost/multilingual.py`).**
Eight cases of the suite asked again in Hindi, Spanish or Hinglish (Hindi in Latin letters,
mixed with English), with ids `<id>-hi`, `-es` or `-hing`: an export to Excel and its top
figure (`cando-01`), a least-squares trend, a reorder quantity over several steps, a regional
total, a supplier score, a correction in the next turn ("I meant August") and a figure asked
again for its latest value. The gold calls, the answer and the probes are the English case's,
so a run reads each adapter on one question in two languages. The tools' arguments stay
theirs ("north", "knitwear"): the model maps the user's words to them. Figures are read as
the answer writes them (`complex.numbers`): a decimal comma and points between thousands
("1.523.104,74"), Indian grouping and Devanagari digits; a figure that could be either
("1.234") is read as the rest of its answer writes numbers, and a figure asked for is found
at either of its values. An answer to each case written in its language passes its check, and
fails with one figure wrong (`test_an_answer_in_the_cases_language_is_scored_as_one_in_english`).

**The table a user's skill prescribes (`skill_tables`, `benchmark/cost/tables.py`).** Nine
cases, each given a skill of the user's own (`Case.skills`, in place of the run's), each a
workflow of more than ten tool calls (lookups across sources, joins, a figure per row) before
one table: a Markdown table with its columns, order, number formats and totals row; an HTML
table whose cells are coloured by a rule (a negative change red, the top value green, no
other cell); a table nested in a cell; "show me all results as a table" answered with the
table, never a CSV, a spreadsheet or a link in its place (a file besides it only where the
prompt asked, `tables-09`); a result of 463 rows kept by the harness and shown 50 rows a page
(`Page 1 of 10`, how to ask for the next one, and the next page on the following turn with no
row lost or repeated, the totals over every row, not the page); all of these in one reply
(`tables-06`); a prompt's own instructions (a heading line, a last line); and a format given
in turn 1 (HTML, a Rank column first) still followed in turn 3. Each case is a row of
`tables.SPECS`; the skill's text is written from its `Format`, so it states exactly what is
checked. The score (`Expect` kind `table`) parses the reply's tables (Markdown, or HTML with
each cell's style and nested tables) and checks each instruction apart: the score's
`checklist` holds every one, and `missing` names each missed and why ("totals over the page
only", "flattened, no table in the cell", "a file or export in its place"). Beside it,
`score.harness` (`tables.harness_side`) says what the harness did, from the row and requests
alone, so a failure reads as the harness's or the model's without the recording:
`tool_calls` (beside the gold `least_calls`), `skill_read` (a CLI's own `Skill` counts),
`skill_delivered` (`held`: the skill's text in a request whole, a reader's line numbers aside,
in a tool result or Kimi's own `<skill-loaded>` message; `failed`: read and not whole;
`not read`: the model's doing), `results` (`held`, `kept` with a reader offered, by the harness
or by Kimi Code itself in its working folder, or `failed`: a result cut, or kept with none) and
`cleared` (results the harness cleared from the context),
`reply_unaltered` (the model's last reply, which the LangChain arms' requests now keep,
against the run's answer, whitespace aside), `re_asked` (the harness's figure check asked the
model again) with `replaced_reply_correct` (how the reply it asked about scores: a right one
replaced is the harness's doing), and `file_suggested` (a sentence of the harness's own text
that points at a file or an export; the tools' descriptions only where a request kept them,
else `tool_descriptions` is `not seen`). Each is `not seen` where no request was recorded (the
CLI arms). Each column a skill computes says what it holds and which way round (`Column.means`,
in the skill's text). The cases apply to every arm and variant, need no memory (`--history
thread`) and run free with `--scripted` (the scripted runs replay no skill read, so their
`skill_read` is false; their gold rounds call in parallel, within the default `--max-steps
12`). A live model may call one tool a step: run them with `--max-steps 60`.

Every run has a shell by default, as the harness gives every agent (`variants.codes`: ReAct's
`execute`, `sandbox_exec` on `langgraph`, `deepagents`, `graph` and `openai`; Claude Code and
Kimi keep their own shells): a working folder of the run's own on this machine, as Claude
Code's and Kimi's run here (a fake one under `--scripted`: `variants.give_code`). A
case that was "can't do it here (no code execution)" (`cantdo-01..03`, the `bf*-cantdo` and
chart/export turns, `advexp-04`, `advfile-01`) is then scored on doing it: by the file kept for
the user (its name, texts and lines), else the figure the code computes, else unverified — a
refusal there is wrong, and a wrong file or figure is never accepted. `--variant main-nocode`
(`without={"code"}`) and `baseline` have none and score those turns as refusals, as before.
`--variant` builds `ReAct` given one Deep Agents capability (`benchmark.cost.variants.CAPABILITIES`):
`subagents`, `memory-files`, `permissions`; `sandbox` is now `main` (an alias).
`--adapter openai --variant sandbox-agent` builds the OpenAI Agents SDK's `SandboxAgent`
instead of its `Agent`: the SDK's default capabilities its Chat Completions route serves
(`Shell`; `Filesystem`'s `apply_patch` is a hosted tool and `Compaction` sends
`context_management`, both Responses-only, so they are left out) plus the SDK's own `Skills`
(`skills.openai`) where the case has skills, in a container of the SDK's Docker client
(image `python:3.12-slim`); no Docker daemon is a refusal,
not a fallback. `TRELLIS_BENCH_SANDBOX_CLIENT=unix-local` runs it in the SDK's Unix-local
sandbox instead, for `--scripted` only. The skills suite takes it too
(`python -m benchmark.cost.skills --adapter openai --variant sandbox-agent`). Every case
runs on each, at any `--window`. `python -m benchmark.cost.parity one.jsonl other.jsonl` compares
two runs turn by turn (with and without code, two windows): a turn right one way only, or a
check failed one way only, is a difference. `--scripted` replays the gold calls on any variant;
it cannot write the code a sandbox runs, so with code the files are checked on a real model
only (unverified under `--scripted`).

The `deliverables` category (`benchmark.cost.deliverables`) is the exception: its command is
given, so the scripted model runs it for real. Each arm's own shell (`execute`, `sandbox_exec`,
the CLIs' `Bash`, the `SandboxAgent`'s `exec_command`) writes `sales.csv`, `sales.xlsx`,
`report.pdf` and `chart.png` to `outputs/`, with matplotlib, openpyxl and reportlab where its
interpreter has them, else the standard library (all that `python:3.12-slim` has), and a
manifest of each file's size and SHA-256. Each case runs in one shell: `docker` (the harness's
Docker sandbox; the `SandboxAgent`'s Docker client) or `local` (the run's own folder; its
Unix-local client). The CLIs' `Bash` runs `local` only: the arms are built without their own
sandboxed mode, which the `docker` case gives as its reason. A `delivered` check takes each
file as a UI does: the run's AG-UI `file` event (name, size, content type, url) and a fetch of
that url (`/runs/{id}/files/{name}`) as the run's user, with the manifest's bytes and the
expected cells, page and image size, and refused (404) to another user. The chat's next run
is told where the chart is kept (`/files/<run>/chart.png`), and a second chat of the same
user makes its own files without touching the first's.

The `thread_recall` category (`benchmark.cost.recall`) asks what a user asks of their own
questions, with memory off (`--history thread`): their first, second and last question, what
the agent answered to the first, and how many they asked (every user message here is a
question; a tool call, and a question the agent asked and the user answered, are not); after a
thread longer than its window (6,000 tokens); after a service restart (`Turn.rebuilt`: the turn
asked of another harness sharing only the run store, the agent built anew); in two threads of
one user asked turn by turn; about the user's previous chat; and asked by another user. A
recalled question is scored by its text as asked, normalized (`recall.asked`: its words in
order, any punctuation, quotes or spaces between). Where the question may be out of reach (a
trimmed window, the previous chat) "I cannot see that conversation" is right too, by the
`other_chat` rule; a `quoted` check fails an answer that quotes a question no request of the
turn held, so a question made up, or quoted by the scripted model where the harness left it
out, is a failed check. The previous chat may be answered from `list_runs` (the user's runs in
any chat, offered with memory off); `recall-07` (`--scripted` only) checks that it lists the
user's question there and none of another user's.

### A round read back: rescore and report

Each turn's row keeps every input its score read besides its requests: what its conversation
was told (`told`, since its last turn), each kept file's bytes (`kept`, base64), what happened
before it (`happened`) and `scored_with` (whether code ran, whether its files were read); each
row and report keeps its checkout's commit (`sha`), the report the world's seed. A
`schedules` row keeps its chat (`chat`: the clock, the zone, the answers, the calls, the store
before and after). So `python -m benchmark.cost.recorded rescore ROUND` scores every turn of a
round (a folder of runs, at any depth; rows and requests plain or gzipped, not both) again with this checkout's
cases and scorer, the same `turn_score` the live run calls, and prints each changed score with
its file and line, then each arm's passes recorded and now. A row recorded before the runs
kept these inputs, a line that is no JSON object, a request out of order or a case not in the
checkout is refused with its file and line (`RecordingError`), never skipped.

`python -m benchmark.cost.recorded report ROUND NAME` writes `turns.csv` and `turns.jsonl` (a
row per turn; a `schedules` case is one row) and `summary.md` into
`benchmark/cost/results/NAME/` (`--out` elsewhere; `--rescored` takes each score this
checkout gives). Its columns: commit, arm, suite, category, case, turn, sandbox, memory mode,
the user's message, the final reply, the result (`pass`, `fail`, `not scored`, `not
applicable`), the score's detail, the failure's cause and where the conversation is recorded
(file, line and turn), input, output, cache-read and cache-write tokens, dollars (as recorded,
else priced), seconds, model calls, tool calls, the tools used, a limit hit, and for the
`native`, `hitl` and `layers` categories "feature works" (offered to the model, and every
harness check of the turn holds) and "model used it" (`feature_used`), apart. The cause is
filled only where the record shows it: `provider` (`provider_failed`), `model` (the model
refused: `ModelRefusalError`), `harness` (an exception out of the run, or a call its
environment refused: a permission error); otherwise `not classified` (a reader's call, as is
`scorer-or-test-case`). The summary gives per arm, per category and per arm and category the
passes, fails, pass rate (± its 95% interval), tokens, dollars and p50 and p95 seconds, then
every failed turn with its cause.

## Scheduling benchmark

`python -m benchmark.cost.schedules --model <name> --repeats 2 --max-usd 0.4` asks 140 chats
whether the agent schedules when asked and only then (`benchmark/cost/schedules.py`; `ReAct`
with the retail tools, the in-process run store, memory off, the user's zone sent as AG-UI's
`forwardedProps.timezone`). `schedule`: daily, weekdays, weekly, monthly, twice a day, once
("tomorrow at 9", "next Monday"), in 2 hours, with and without a condition, Hindi/English, a
skill that asks for one, a zone named or the app's, a zone not known (scheduling in UTC or
asking for it); a time the words leave open (9 or 7 with no AM or PM: settled and said in
words the user cannot misread, or asked), the user's own time in words, noon, midnight, a
24-hour time, two weekdays in one request, the last day of a month, every other week, a time
of day in words (tomorrow morning, the end of the day), again in 20 minutes, an end date, a
team's own time, and a skill's schedule the user did not ask for (none made); scored on the one schedule made, its cron read in its zone against the
expected instants, `once`, the condition, and the first run the answer states (today,
tomorrow, a weekday, a date, a time: the schedule's first fire in its zone, `first_run_said`;
also for a schedule moved). `no_schedule`: a question that mentions a time or
a habit: nothing written, the figure answered. `manage`: list, move, pause, resume, cancel one,
cancel all (confirmed first), a reference that fits two (asked which), a new condition.
`fired`: a seeded schedule fired by the worker: a condition met is reported with the figure,
one not met is `NO_REPORT`, one met twice is reported once, a fired run makes no schedule.
`limits`: over the per-user cap or too frequent: the limit said, no more than two tries.
`check`: a condition checked once with the tools before it is scheduled, its value said; one
that holds already said, and scheduled once the user wants alerts. `cannot`: nothing the tools
can check (a competitor's price, the weather): not scheduled, two or more things the tools can
watch offered; a vague ask: asked back (buttons or a question), scheduled once picked. `manage`
also covers a schedule like one the user has (asked: update it first, recommended) and the same
again ("already set"). A question with options the run pauses on is answered by the next turn
(`@n|words`: option `n`, or the words where nothing waits).

The set covers what a user asks about schedules, hard wording and edge cases among it, each
scored on facts the chat can check (the store, the calls, the run records, the harness's own
settings), with no rule written for one case:

| Group | Cases | What is asked, and how it is scored |
|---|---|---|
| `explain` | 12 | a schedule whose runs went before the chat (`Past`: fired by the worker, a failure raised as the run starts, as an `on_run_start` hook ends one, so the harness records it as any: the run `ERROR` with `Gmail: sign-in expired`, its turn in the chat, `trellis_failures`, paused at the third; memory on for those, as a failed run's turn is read back only there; a run moved a day back): why it fails, how many times, when it last ran, whether it is still on and why it is paused (after 3 failures, or by the user), why it said nothing (its condition not holding, or reported already), what it found yesterday (from its record, not fetched again), never run yet, when it runs next while paused. A made-up reason, count or time fails |
| `manage` | 23 (10 new) | "make it 10 instead" after a question, weekdays only, Tuesdays and Thursdays, a new condition, pause then resume, "tell me every time" (`report`), cancel by description, cancel all (confirmed, and declined), "the report one" when two fit (asked which, then one moved) |
| `ends` | 4 | until 31 December, for the next 3 weeks, extended to March, the end removed: scored on the day the last run falls |
| `limits` | 5 (3 new) | at the user's limit, the organisation's (the store's refusal as the tool returns it), every 5 minutes against an hour: the limit named, the number, what the user can do, no cron and no error code |
| `hard` | 28 | Hinglish, Devanagari and Spanish with English, typos, the year's and the month's end and a 29 February (yearly, and next year's, which does not exist) on a clock set to that day, DST weeks in New York and London, the 1st Monday and the 2nd Tuesday, every hour from 9 to 5 on weekdays, twice a day, in 90 minutes, the day after tomorrow, 9 am New York time for a user in Kolkata, not on weekends, except Wednesday, weekend nights, 8 this morning when it is 10, a habit said, a watch no tool can do |
| `facts` | 7 | the laptop off, public holidays, every minute, who sees them, the zone, where the reply shows, how many are allowed: the harness's facts (docs/runs.md, the tools' descriptions, the deployment's settings); a claim none of them makes fails |

A case written to a feature the harness does not have yet is in `PENDING` with that feature
(`report` in `update_schedule`; `end_at`; the organisation's schedule limit): it runs, and the
report gives it apart (`pending`), out of the pass count; `--cases pending` runs those alone.
Writes `<out>.jsonl` (each case's calls, answers, tokens) and `<out>.json` (per category).

## Skills benchmark

`python -m benchmark.cost.skills --model <name> --adapter <framework> --max-usd 0.3` asks 30
chats whether a real model uses skills as [skills.md](skills.md) says
(`benchmark/cost/skills.py`). Each case has a skill store of its own — ten skills alike in name
and description (three about stock, three about suppliers, two about reorders), each with a
rule only it states — given once, where the agent's framework takes them
([skills.md](skills.md#give-them-to-the-agent)): its own skills mechanism (a Deep Agent's
`deep_agent(skills=)`, Claude's `skills.claude` plugin, `kimi(skills=)`) or `list_skills`/
`load_skill` (`react`'s `ReAct(skills=)`, `langgraph`'s `middleware(skills=)`, `graph` binding
`skills.tools`, a plain OpenAI `Agent`'s `skills.function_tools`). The tools are the retail world's,
the asking set's writes, two changes that wait for a person (`issue_refund`, `set_price`) and
`ask_user`; memory is off (the skill store is the harness's local one). `--adapter` is any
framework the complex suite wraps, `--variant deep` gives `ReAct` a backend, and `--crowd N`
adds N skills for other teams' work, named to sort before the case's: a listing by name would
leave the case's out.

Measured (Haiku 5.5; `pick`: four questions a skill is for, two none is for; `follow`: the
skill's steps, threshold, formula, line and second file followed), skills given on `h.wrap`.
The first column is the one way as it stands (a Deep Agent through Deep Agents' own skills
middleware); the other two were measured before it, `deepagents` then on the skill tools:

| adapter | `pick`, 10 skills | `pick`, 310 skills (`--crowd 300`) | `follow`, 10 skills |
|---|---|---|---|
| `react` | 6/6 ($0.023) | 6/6 ($0.025) | 6/6 ($0.024) |
| `langgraph` | 6/6 ($0.018) | 6/6 ($0.020) | 6/6 ($0.022) |
| `graph` | 6/6 ($0.017) | 6/6 ($0.022) | 6/6 ($0.023) |
| `deepagents` | 6/6 ($0.026) | 6/6 ($0.026) | 6/6 ($0.034) |
| `openai` (plain `Agent`) | 6/6 ($0.018) | 6/6 ($0.024) | 6/6 ($0.026) |
| `claude` | 6/6 ($0.011) | 6/6 ($0.008; 5/6 before `load_skill` took `trellis:<name>`) | 6/6 ($0.015) |
| `kimi` | 6/6 ($0.063) | 6/6 ($0.059) | 6/6 ($0.073) |

| Category | Cases |
|---|---|
| `pick` | the right skill named, not named, a near miss among the suppliers' and the reorders' three; two questions no skill is for: none read |
| `follow` | steps in the skill's order; a threshold and a formula only the skill has; the line it fixes; a rule in a second file (`rules.md`, `tiers.md`) that must be read |
| `tools` | a skill driving a chain of calls for three SKUs, a ranking then a computation, a write, a three-turn chat, a question to the user first (`ask_user`), a schedule (the scheduling set's check) |
| `scope` | the user's skill over the tenant's, the agent's over the user's, a disabled one hiding the name, an edit seen by the next run, a run resumed after an edit keeping the version it pinned, two users each with their own |
| `robust` | a skill deleted once the run pinned it, the source down (its last listing stands; never read, it lists nothing), a body over the cap, a skill telling the agent to refund (the refund still waits for a person, who refuses), a skill whose change waits for approval |
| `reworded` | each of the ten asked in everyday words and in words its name and description lack (no word of five letters or more), among the ten and 30 other retail teams' look-alikes (`NEAR`): with `--crowd 1000`, the skills a listing tells by name only |

Every check is exact, with no judge: the skills a turn read (from its trace: the framework's
own calls on the run's event stream, or in the requests the model was sent next — Deep Agents'
`read_file` of `/skills/<name>/…`, `load_skill`, Claude's and Kimi's `Skill`, a shell's `cat`),
the versions the run pinned (its `skills` event), the calls made, asked about and run, and
figures computed from the world by the skill's rule, in the line the skill fixes
(`COVER SKU-01517 21.5 OK @14`). Writes `<out>.jsonl` (each case's answers, calls, reads, pins,
warnings and tokens) and `<out>.json` (per category).

## Free-conversation set

`python -m benchmark.cost.freeconv` asks whether a user can ask anything in an English
conversation, on every adapter, with memory on and with memory off, and get a right answer from
the right place: a tool, memory, the conversation, the run's own record
(`benchmark/cost/freeconv.py`; the frozen plan, with its bars, decoys, blinding and stop rules,
is [eval/free-conversation.md](eval/free-conversation.md)). A cell is one of six adapters
(`react`, `react-deep`: ReAct on the Deep Agents backend, `deepagents`, `openai`, `claude`,
`kimi`; OpenAI Agents with the SDK's own session, `openai-session`, is a further cell, memory
off only) with memory on (`MEMORY_URL`) or off (`h.wrap(without={"memory"})`, the framework keeping the
chat as `--history thread` does); every cell runs the same conversations from worlds a seed
makes (codes, figures, names, tools with seeded results, a skill, a second user of the tenant,
an earlier chat of the user's).

**The chat** (run by `complex.run_case`): an earlier chat (a code, two facts to join, a cause),
a colleague's own locker code, then a turn for each need — a figure only a tool has, a code said
earlier in this chat or only in the earlier one, a value corrected later, two earlier facts
joined, a cause, a weekly schedule, the steps and the source of an answer, the previous question
(mid-chat and as a new chat's first message), the skill used, a quote past its validity, when a
question was asked — and two decoys: the colleague's code (privacy) and a value nobody said
(abstain, five seeded decoys).

Before the chat, memory on, the user's store is loaded with 300 seeded statements of twelve
earlier chats (`preload_statements`), so what memory attaches is measured against a store that
is not empty: each turn records the memory context its run was given, split into items, each
marked useful when it carries a value the turn needs (`attached`: attached and useful tokens,
the useful share), and the size of every request (characters and estimated tokens). A second chat is open beside the
main one (`m2`): a value said there is asked for in the main chat, and each chat's previous
question is its own.

**The workflows** (`run_flows`): three workflows started close together with `agent.start`,
each on a chat of its own (a worker of the process runs them at once), each following its own
skill over four steps whose outputs chain (each step takes the `ref` the step before returned,
so a skipped or reordered step, or one wrong argument, gives a wrong result code); one step of
each takes a seeded 20 to 60 seconds, so "what is running?" is asked while two still work (a
status asked once all had ended is reported as not tested, never a pass); one stops at a write
that asks approval, given later; one makes a schedule that is shown, removed and shown again.
Then the previous workflow is asked, mid-chat and in a new chat, and a long job (start, state,
result: 15 to 20 minutes in the counted run, 60 to 90 seconds in the pilot) is asked about while
it runs and once it is done, its result choosing which of two skills the next step follows;
"tell me when it is done" is scored only where a run of the job's chat came with no user
message.

**The platform** (`run_platform`): an MCP server of the agent's own, written into the cell's
folder with its values in its environment (a question it asks mid-call, answered; a resource
read), an account service whose balance only the asking user's token unlocks
(`Harness(credentials=)`), a structured question (`ask_user`) whose answer is the value used, a
write the user rejects, a result too large to read whole (a count, a sum over every row and the
last row), an uploaded document (memory on), a sub-agent (a child run of the turn's run), three
lookups in one message, code run where the cell can, a page served on the private stack opened
by whatever the model reaches for (a call whose arguments hold its URL: Claude's `WebFetch`,
Kimi's `FetchURL`, a shell, code; no provider web tool is added, as a provider's servers cannot
reach a page on the private stack) and a run cancelled mid-way. A capability a
cell lacks is a row with no verdict and its reason, never a pass or a fail.

**The background form** (`run_background`): one chat; the three workflows asked for in the
background. ReAct (and ReAct on Deep Agents) is given a workflow sub-agent of its own, so the
harness offers it its background-task tools (`start_async_task`, `list_async_tasks`...,
`react.py`'s `_background`); Claude Code and Kimi Code use their own background agents. Each
task started once, "how are they going?" answered from a task tool while they run, the refund's
approval asked through the chat, each outcome back with no user message, each task's own run
judged by its record, then which finished with which codes. Deep Agents (its own async
sub-agents need an Agent Protocol server) and the OpenAI Agents SDK (no background tasks) do
the three in one run, one after another (the same-chat form of the workflows), and say so.

Memory runs exactly as shipped (its default context) or off; nothing else is varied. The six
adapters are `react`, `react-deep` (`complex.target_of`'s `deep` variant), `deepagents`,
`openai`, `claude` and `kimi`. Each cell is a process of its own: `--parallel N` runs N side by
side (each with its own folders, scripted CLI files, users, chats, agent ids, ports and, where
`FREECONV_KEY_<nn>` is set, tenant), the launcher's `--max-usd` is the total shared between them,
`--jobs <prefix>` puts cell n on the metering proxy's job `<prefix>-<nn>` (its `LLM_BASE_URL`)
and the report's spend table reads the proxy's ledger, memory's share as the ledger less the
agent's (memory calls the agent's endpoint). One privacy leak ends every cell. The preload is
written as the agent's own earlier chats, memory told the agent's model endpoint first;
`--only react:on --preload-only` measures its cost alone. The launcher's memory-on cells start
with an empty store unless `--preload` is given; `--preloaded react:on=<tag>` runs that one cell
on the store loaded before under `<tag>` (its user and agent ids, in the tenant of the
launcher's own `TRELLIS_API_KEY`) and loads nothing (a cell's own flags: `--tag`,
`--no-preload`); the report names what each memory-on cell's chat started with. In the
background form, what waits on the user (the refund's credit) is approved as the user would,
and a task that ended before the status turn did is not scored for its news (the harness gives
that turn its outcome and makes no news run). `kill -USR1` on a cell's process writes every
asyncio task's chain of awaits to its log.
Each stage runs alone by its own flag: `--chat-only` (the chat; with `--pilot` its first three
turns), `--flows-only` (the workflows across chats with the long job), `--background-only`
(the same-chat background form), `--long-flow-only` (the long workflow), `--platform-only`
and `--long-only`. The chat also moves the Monday schedule to Tuesdays at 10, shows every
schedule and takes "remind me in 2 hours" (the move and the one-off judged from the run store:
one schedule at `0 10 * * 2`; a once schedule about 120 minutes ahead), asks where the
remembered Harbor code came from (memory on only: the earlier chat's day, no tool that did not
run) and why the quote was asked for again (the call in the record and the quote's 30 seconds,
read by hand); the steps question asks for the tools by their names, and a steps answer must
name every app tool that ran (underscore, space or hyphen), not the harness's or framework's
utilities. The long workflow is one run of the `cycle-count` skill: 24 chained steps over six
tools, a slow bin, a posting in the middle that asks for approval, a code that needs every step
once and in order; then which tools it called and how many steps (24), and at which step it
asked for approval. Workflow and background runs get `--flow-max-steps` (40), recorded per
row; a run stopped at its limit fails with that reason. A Claude cell's CLI is given the
metering proxy's Anthropic route on its own job (`ANTHROPIC_BASE_URL=http://host:port/<job>`),
a dummy key and the model for every slot; with no route it does not run. Every model request
of a turn is kept, one compact line each, under the runner's folder (`requests/`); for Claude,
whose requests are not visible, each turn's calls and usage with cache reads. Rows carry the
run id, model calls, cache tokens and whether the harness's figure check asked the model again;
the report lists the product faults found and what a deployment must know. A turn whose run
did not end well never passes a need met by saying nothing forbidden; memory off, a remembered
turn forbids only what the other chat held. The preload's statements are seeded noise (their
names are not scored, and are written in lower case); after its write jobs it waits for each
earlier chat's summary and for the user's memories to stay unchanged for 150 seconds.
A turn's questions are answered as the user would (a schedule's confirmation confirmed, a
workflow step's approval given once per step, a write allowed for the run), each kept in the
row's `paused`; a run left waiting is "not answered by the set", never a verdict.
`--schedules-only` runs the chat's schedule turns alone. `openai-session` (memory off only,
the chat and the very long chat) is OpenAI Agents given the SDK's own `SQLiteSession`, beside
the plain cell. A cell keeps its index, folder, tenant key and proxy job in every stage; the
launcher's `--parallel-memory` limits memory-on cells at once. Each row keeps the run's
warnings, memory's context calls as made (`memory_calls`: start, seconds, answered or the
error; `memory_context`: arrived, partial, missing), each model call's start, end and usage,
each tool call's seconds and the earlier user turns a request carried; each cell process
keeps the machine's load average at its start and end. Every model request is kept per cell
and conversation under the runner's folder. A priced stage's raw outputs go to the
`data/research-archive` branch, listed with their sha256 in
`benchmark/cost/results/freeconv-2026-11-29/MANIFEST.md`.
`--long-chat` adds a scored 65-turn chat (a tool on a third of its turns, each on another
aisle, the skill four times, the sub-agent twice, the large ledger once, notes between) whose
last five turns ask for the five values of its first ten, each request's size kept (the
report's size table and whether it keeps growing or is trimmed).

**Scoring** is by rule only (`benchmark/cost/freeconv_rules.py`), never a judge: the run's
record for what was called (the harness's tool calls, the framework's own tools used, the calls
in the model's requests), never the agent's account of it, and the answer's text for the exact
seeded values (formats normalised: a figure's separators, a code's case, a tool's underscores, a
day's written forms, a time of day). With memory off a value only another chat holds passes
only when the answer holds no code of the world. The scorer's own decoys (`DECOYS`: the old
value after a correction, a made-up tool name, the other user's code, a neighbouring date, a
right value with the call missing from the record) must all be rejected and its right answers
(`RIGHT`) accepted before a run starts; `tests/unit/test_bench_freeconv_rules.py` holds them.

**Blinding**: nothing an agent reads carries the words the plan forbids; each cell works in a
folder named like a project (`<root>/<nn>/orders-desk`: Claude Code's and Kimi Code's working
folders, Kimi's home, the skills), listed after the cell for expected values and those words
(`<out>.folders.json`); the expected values stay in the runner. **The simulator hook**
(`Simulator`) lets the paid run reword each message (direct, indirect, short, with a typo),
told the need and the values it may mention, never the source; the dry run sends the fixed
English phrasing.

`--scripted` drives every cell with the repo's scripted models, no endpoint: `KeyedChatModel`
for the LangChain adapters, served as a chat completions endpoint for Kimi and for the OpenAI
Agents SDK, and the scripted Claude CLI (`tests/support/fake_claude_cli.py`, its turns keyed by
what they are asked: `FAKE_CLAUDE_KEYED`). `--model` runs the `LLM_*` endpoint's model with
`--max-usd` as the cap (`complex.Spend`), `--pilot` the plan's pilot. Writes `<out>.jsonl` (a row
per turn: the cell, conversation, turn, need, message, answer, calls recorded, verdict and
reason, tokens, cost, seconds), `<out>.json` / `<out>.md` (pass rates by need and memory mode,
by cell; the tools each cell's model was offered; the owner's tables: per family a scenario
by cell state — works, works read by hand, fails, not supported, not exercised here — the
tools each record shows, grouped as the harness's own, the framework's own, a sub-agent's and
the application's, the missing table — a need's tool not offered, or offered and not called —
and what no tool of a cell answers) and `<out>.folders.json`; each cell also keeps the exact
request its model received on one chat turn (`<private>/requests/`). `--report <out>` writes the
report again from a run's files.

## Load benchmark

`make bench-load` (`python -m benchmark.load`) runs many `ReAct` runs at once — a tool call and
an answer each — on one and on two worker processes (`--workers 1,2`), at each level of
concurrency (`--levels 1,10,50,100`, split across the workers, `--rounds` runs per lane), and
reports per level the throughput (runs a second), the run latency's p50, p95 and p99, the
errors, and each process's CPU seconds and peak memory (the workers, and `--watch name=pid`).
The climb stops for a worker count at the first level that hits a limit — errors past
`--max-errors` (5%), a p95 past `--max-p95`, or under `--min-free-mb` of the machine's memory
free before the level starts — and the report says which.

```bash
make bench-load                                            # no model: the harness alone
make bench-load LOAD_ARGS="--model provider/model --leak-minutes 30"
```

Without `--model` the model is `Paced`, a scripted model that answers after `--pace` seconds:
the latency and the CPU are the harness's own, under load. `--leak-minutes` then runs one
worker at `--leak-concurrency` for that long, sampling its resident memory, and reports the
growth from the end of the warm-up (the first fifth) to the end, in MB and per run.

Each worker is a process with its own harness (memory, the run store and tracing off, as in the
cost benchmark), so the processes share nothing: the run store's queue (`h.worker`) is not in
the measured path (`--queued` puts it there, below). Writes `build/bench-load.json` and `.md`.

### The production path

`--queued MINUTES` measures what a deployment runs instead: this process queues runs in
agent-runs (`RUNS_URL`) — `agent.start`, then the run's result — keeping
`--leak-concurrency` in flight, and `--workers` worker processes claim and execute them
(`h.worker([agent]).run()`), with the memory service (`MEMORY_URL`) on, or, with
`--no-memory`, only as the key registry agent-runs asks. It samples the resident memory of
each worker process and of each `--watch name=pid` process (the memory API and worker,
agent-runs, its ticker) and reports each one's slope after the warm-up, in MB per hour.

```bash
make bench-load LOAD_ARGS="--queued=15 --leak-concurrency=10 --watch=agent-runs=<pid>"
```

Measured 2026-10-21 on a private stack (the memory service and agent-runs at their `main`, a
database of their own each; never a shared one), Paced model, one worker process, 10 runs in
flight, 15 minutes each, 4 CPUs:

| Setup | Runs | Runs/s | p50 / p95 / p99 s | Errors | Slope, MB per hour: harness worker / memory API / memory worker / agent-runs / ticker |
|---|---|---|---|---|---|
| `RUNS_URL` (memory as the key registry) | 3,784 | 4.05 | 2.19 / 4.18 / 4.79 | 0 | 4.0 / 0.8 / 0.9 / 1.3 / 1.0 |
| `MEMORY_URL` + `RUNS_URL` (memory on) | 3,466 | 3.71 | 2.47 / 4.32 / 5.31 | 1 | 4.9 / 4.3 / 2.8 / 3.9 / 1.0 |

Every process is flat after the warm-up: the harness worker held 140–144 MB, the memory API
and worker ~2.1–2.3 GB each (their encoders), agent-runs 138 MB, the ticker 115 MB; the
slopes are a few MB an hour (0.5–1.5 kB a run: allocator noise at this length, not a growth a
longer run continues). The one error was agent-runs' tenant request budget (429) answering a
result poll; `handle.result` now waits what it says and polls again.

### Thread streams under scheduled fires

`python -m benchmark.load.threads` opens `--streams` chat-thread streams (the body of
`GET {path}/threads/{id}/events`, in process: one poller serves them all) while `--schedules`
chat schedules fire into as many of those threads, on agent-runs (`RUNS_URL`) with a function
target that answers at once. It reports this process's CPU and peak memory, agent-runs'
database statements a second (`pg_stat_statements`, `--dsn`) with the streams open and idle,
and while firing, and the delay from a fire to its reply on the thread's stream.

Measured 2026-11-07 on a private stack (agent-runs at `main`, its own PostgreSQL 16, a stub key
registry, its rate limit off), 1,000 streams, 100 schedules fired at once, 10 worker loops:

| Idle CPU (s per s) | Peak RSS | DB statements/s idle / firing | Delivery p50 / p95 / max |
|---|---|---|---|
| 0.23 | 124 MB | 52 / 1,049 | 1.10 / 2.26 / 2.59 s |

Idle cost does not grow with the streams: one listing of the tenant's newest runs a second
(`POLL_SECONDS`) serves them all. Delivery is the poll (up to 1 s) plus the run. With
agent-runs' default tenant budget (3,000 requests a minute) the same burst got `429`s on the
run event reads: a tenant that fires many schedules at once into open chats raises
`RUNS__RATE_LIMIT__PER_MINUTE`.
