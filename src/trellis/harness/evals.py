"""Evaluation: score what an agent answered, offline over a dataset or online on live runs —
for a wrapped agent, or for any code.

An :class:`Evaluator` is any ``async (EvalCase) -> EvalScore | None``: it reads the case — the
input, the answer, what was expected, the memory context the run was given — and returns a
score, or ``None`` when it has nothing to say about this case. Built in:

* :func:`grounding` — the answer checked against the memory context the run was given (the
  memory service's ``/v1/verify`` with the run's ``bundle_id``: :func:`grounding_score`, the
  same check as the sampled one every wrapped run gets);
* :func:`exact_match`, :func:`contains` — against the case's ``expected``;
* :func:`called`, :func:`tool_sequence`, :func:`tool_coverage` — against the run's trajectory
  (``EvalCase.trajectory``: the tool calls it made, in order, with their arguments and
  outcomes); :func:`tool_coverage` reads the tools each item needs from the item itself
  (``metadata["needed_tools"]``), and also scores an item whose run paused for approval —
  the call that paused counts as made;
* :func:`llm_judge` — a judge model scores the answer against plain-language criteria (strict
  JSON ``{score, reasoning}`` at temperature 0). Its model is the deployment's (the gateway's
  judge alias) unless the code names one (``llm_judge(model=)``); the virtual key its calls go
  through is always the deployment's (``TRELLIS_JUDGE_VIRTUAL_KEY``).

What evaluation reaches — Langfuse, the judge's gateway and model — is an
:class:`EvalServices`: ``EvalServices.from_env()``, or a wrapped agent's own (``agent.evals``).

Langfuse is the system of record: every score goes on the run's trace (``POST
/api/public/scores``, and a ``score`` span); each run is an item of a Langfuse experiment, as
its SDK's experiment runner makes one — a dataset read from Langfuse gets each run's trace
linked to the dataset run (``POST /api/public/dataset-run-items``, Langfuse v3), and every
span of the run carries the experiment's attributes (``langfuse.experiment.*``, what Langfuse v4
builds experiments from: ``telemetry.Experiment``).

* **Offline** — :func:`evaluate` (``h.evaluate`` for a wrapped agent): each item is run —
  through the normal pipeline (memory, tools, approvals) for a wrapped agent, as a call of any
  ``async (input) -> answer`` otherwise — evaluated, and scored; :class:`EvalReport` says how
  each item went and the mean of each evaluator.
* **Online** — :func:`judge` scores one case from any code. A wrapped agent does it by itself:
  ``h.wrap(judges=[...])`` — after a successful run each judge samples (``llm_judge(sample=)``,
  by the run id) runs in the background writes queue, never on the request path, and its
  score lands on the run's trace. A judge that fails is a warning, never a failed run.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from trellis.contracts import (
    ConfigurationError,
    Interrupt,
    ModelError,
    RunStatus,
    ToolCall,
    ToolOutcome,
    ToolStatus,
    new_id,
)
from trellis.harness import pipeline, telemetry
from trellis.harness.clients.bifrost import Gateway, PromptPin
from trellis.harness.gateways import ModelGateway, model_gateway, openai_auth, profile
from trellis.harness.identity import Identity
from trellis.harness.journal import Journal
from trellis.harness.removed import removed
from trellis.harness.settings import Settings
from trellis.harness.tools.base import FAILED
from trellis.harness.tools.bridge import REFUSED

if TYPE_CHECKING:
    from trellis.harness.agent import Agent
    from trellis.memory import MemoryContext

log = logging.getLogger("trellis.evals")

#: Items evaluated at once by default.
CONCURRENCY: Final = 4
#: The share of a wrapped agent's successful runs (given a memory context) checked against
#: it (``/v1/verify``: the grounding check), chosen by the run id: fixed.
GROUNDING_SAMPLE: Final = 0.1
#: The share of runs an online judge scores unless it says (``llm_judge(sample=)``).
JUDGE_SAMPLE: Final = 0.1
#: The user offline evaluation runs act for, unless ``user=`` names one (memory is scoped to it).
EVAL_USER: Final = "trellis-evaluate"
#: Who cancels an item's run that paused, so it does not wait in an inbox.
EVAL_REVIEWER: Final = "trellis:evaluate"
#: The item metadata keys :func:`tool_coverage` reads: the tools an item needs, and those it
#: should not need (a broader tool the needed ones are more specific than).
NEEDED_TOOLS: Final = "needed_tools"
AVOID_TOOLS: Final = "avoid_tools"
#: The ``ToolOutcome.metadata`` flag of the call an item's run paused on for approval (on the
#: trajectory the evaluators that score a paused run read: ``scores_paused``).
PAUSED: Final = "paused"
#: What the judge model is told: score the answer against the criteria, as strict JSON.
JUDGE_SYSTEM: Final = (
    "You are a strict evaluator. You grade an AI assistant's answer against the criteria you "
    "are given, and nothing else. Reply with only a JSON object, no prose and no code fence: "
    '{"score": <a number from 0 to 1, where 1 fully meets the criteria>, "reasoning": '
    '"<one or two sentences>"}'
)
#: What the judge is told when its reply was not that JSON object (it is asked once more).
JUDGE_RETRY: Final = (
    'That was not the JSON object asked for ({problem}). Reply with only {{"score": <0 to 1>, '
    '"reasoning": "<text>"}}.'
)
#: How much of each part of the case the judge reads (characters).
JUDGE_PART_CHARS: Final = 8000
#: The longest answer ``/v1/verify`` checks (its ``answer``'s ``maxLength``): of a longer one,
#: its head — up to the last sentence or line that ends within it — is checked (:func:`verified`).
VERIFY_MAX_CHARS: Final = 8000
_ENDS: Final = re.compile(r"[.!?](?=\s)|\n")
_JSON_OBJECT: Final = re.compile(r"\{.*\}", re.S)

ItemStatus = Literal["success", "error", "interrupted", "cancelled"]
#: One step of a run's trajectory: a tool call and how it came out (contracts ``ToolCall`` and
#: ``ToolOutcome``, as the run's tool records hold them).
Step = tuple[ToolCall, ToolOutcome]


# --------------------------------------------------------------------------- the model


@dataclass(frozen=True, slots=True)
class EvalCase:
    """What an evaluator judges: one run's input and answer, and what it is compared with."""

    input: Any
    #: the agent's answer
    output: Any
    #: what the answer should be, when the dataset says
    expected: Any = None
    #: the run: its trace gets the scores (``telemetry.trace_hex(run_id)``) unless ``trace_id``
    #: names another
    run_id: str | None = None
    #: the trace the scores go on (32 hex characters), when it is not the run's: a trace the
    #: team's own tracing made
    trace_id: str | None = None
    #: the memory context pushed into the run (its ``bundle_id`` and rendered text), if any
    bundle_id: str | None = None
    context: str | None = None
    #: the memory scope the context was built in (what :func:`grounding` verifies in)
    memory: MemoryContext | None = field(default=None, repr=False, compare=False)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    #: the harness tool calls the run made, in order across its attempts, each with its
    #: outcome (the run's journal: ``Journal.trajectory``) — ``None`` when it is not known (a
    #: target of :func:`evaluate` that returned none in its :class:`EvalOutput`)
    trajectory: Sequence[Step] | None = None


@dataclass(frozen=True, slots=True)
class EvalScore:
    """One score: a number from 0 to 1, a bool (Langfuse ``BOOLEAN``) or a category (a string,
    ``CATEGORICAL``)."""

    name: str
    value: float | bool | str
    comment: str | None = None
    #: the model that gave it, when a model did (:class:`llm_judge`): on its span
    model: str | None = None


Evaluator = Callable[[EvalCase], Awaitable[EvalScore | None]]


@dataclass(frozen=True, slots=True)
class EvalOutput:
    """What a target of :func:`evaluate` may return instead of its bare answer: the answer, the
    memory context it was given — its ``bundle_id`` and the scope it was built in — which
    :func:`grounding` checks the answer against, and the tool calls it made (its
    ``trajectory``, which :func:`called` and :func:`tool_sequence` read)."""

    answer: Any
    bundle_id: str | None = None
    memory: MemoryContext | None = field(default=None, repr=False, compare=False)
    trajectory: Sequence[Step] | None = None


#: Any code :func:`evaluate` can run on an item: ``async (input) -> answer`` (or an
#: :class:`EvalOutput`).
Target = Callable[[Any], Awaitable[Any]]


class EvalItem(BaseModel):
    """One dataset item: the input the agent is run on, what is expected, and its Langfuse id
    when it came from a Langfuse dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input: Any
    expected: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    id: str | None = None


@dataclass(frozen=True, slots=True)
class EvalResult:
    """How one item went: the run, its answer, its scores (an evaluator that failed is in
    ``failed``, by name, with why)."""

    input: Any
    expected: Any
    output: Any
    status: ItemStatus
    run_id: str | None
    scores: list[EvalScore] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    trace_url: str | None = None


@dataclass(frozen=True, slots=True)
class EvaluatorStats:
    """One evaluator over the report: the mean of its numeric and bool scores (``None`` with
    none), how many scores it gave, and how many times it failed."""

    mean: float | None
    count: int
    failures: int


class Summary(dict[str, EvaluatorStats]):
    """Each evaluator's :class:`EvaluatorStats`, by name; ``print(report.summary)`` is a
    table."""

    def __str__(self) -> str:
        lines = [f"{'evaluator':<24} {'mean':>6} {'count':>6} {'failures':>8}"]
        for name, stats in self.items():
            mean = "-" if stats.mean is None else f"{stats.mean:.3f}"
            lines.append(f"{name:<24} {mean:>6} {stats.count:>6} {stats.failures:>8}")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class EvalReport:
    """An offline evaluation: every item in dataset order, and each evaluator's summary."""

    run_name: str
    items: list[EvalResult]
    summary: Summary
    #: the Langfuse dataset it ran, when it came from one
    dataset: str | None = None
    #: the experiment's id in Langfuse: the dataset run's (as Langfuse answered the first
    #: link), else one made for this evaluation — what every item's spans carry
    experiment_id: str | None = None
    #: where Langfuse shows the dataset run, when it is one
    dataset_run_url: str | None = None

    @property
    def statuses(self) -> dict[str, int]:
        """How many items ended each way (``success``, ``error``, ``interrupted``...)."""
        counted: dict[str, int] = {}
        for item in self.items:
            counted[item.status] = counted.get(item.status, 0) + 1
        return counted

    def __str__(self) -> str:
        ended = ", ".join(f"{n} {status}" for status, n in self.statuses.items())
        where = f" — {self.dataset_run_url}" if self.dataset_run_url else ""
        return f"{self.run_name}: {len(self.items)} items ({ended}){where}\n{self.summary}"


# --------------------------------------------------------------------------- the services


@dataclass(slots=True)
class EvalServices:
    """What evaluation reaches: Langfuse (``None``: scores are ``score`` spans only, and a
    dataset must be given as items), the judge's gateway, and the model :func:`llm_judge` asks —
    a judge's own (``llm_judge(model=)``), else ``judge_model`` (these services' default: a
    name, or a chat-completions object asked as it is), else the gateway's
    judge alias :data:`JUDGE_ALIAS`, which the Bifrost admin routes to a model — never the
    judged agent's own. An alias the gateway does not route turns the judges off, said once.
    :meth:`from_env` reads the deployment from the environment, and a wrapped agent's
    (``agent.evals``) are its harness's."""

    langfuse: telemetry.Langfuse | None = None
    judge_gateway: Gateway | None = None
    judge_model: Any = None
    #: how a model name is routed without a gateway client (the harness's:
    #: ``Harness.model_gateway``)
    models: ModelGateway | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> EvalServices:
        """The services the environment names: Langfuse through the OTLP variables, or its own
        keys (which also export the spans, unless the application installed its own tracer
        provider), the judge through the route's gateway client (Bifrost's) with
        ``TRELLIS_JUDGE_VIRTUAL_KEY`` (else ``LLM_API_KEY``), else on the route itself. Close
        them with :meth:`aclose` (or ``async with``)."""
        telemetry.configure(environ)
        return cls.of(Settings.from_env(environ), environ=environ)

    @classmethod
    def of(
        cls,
        settings: Settings,
        *,
        gateway: Gateway | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> EvalServices:
        """The services ``settings`` name. ``gateway`` is the agents' own (``Harness``): the
        judge's too, unless the judge has a virtual key of its own (its budget apart)."""
        models = model_gateway(settings)
        own_key = settings.judge_virtual_key not in (None, settings.llm_api_key)
        judge_gateway = gateway
        if gateway is None or own_key:
            judge_gateway = models.gateway_client(settings.judge_virtual_key) or gateway
        return cls(
            langfuse=telemetry.Langfuse.of(environ),
            judge_gateway=judge_gateway,
            models=models,
        )

    def model(self, named: str | None = None) -> Any:
        """The chat model the judge asks: ``named`` (a judge's own, ``llm_judge(model=)``),
        else the judge's model (``judge_model``), else the gateway's judge alias
        (:data:`JUDGE_ALIAS`), each through the judge's gateway."""
        model = named or self.judge_model or JUDGE_ALIAS
        if not isinstance(model, str):
            return model
        if self.judge_gateway is not None:
            return _Named(self.judge_gateway, model)
        # no gateway client in the settings given (the harness's, else the environment's): the
        # route itself, as the agents' models are routed
        if model == JUDGE_ALIAS:
            raise ConfigurationError(
                f"the judge alias {JUDGE_ALIAS!r} is Bifrost's (LLM_GATEWAY=bifrost): without "
                "it, name the judge's model, llm_judge(model='...')"
            )
        return (self.models or model_gateway(Settings.from_env())).judge(model)

    async def score(
        self,
        trace_id: str,
        name: str,
        value: float | bool | str,
        *,
        key: str,
        comment: str | None = None,
        run_id: str | None = None,
        model: str | None = None,
    ) -> None:
        """A score on the trace ``trace_id`` (32 hex characters; a run's is
        ``telemetry.trace_hex(run_id)``): a ``score`` span always, and Langfuse's scores API
        when it is reached — a number (``NUMERIC``), a bool (``BOOLEAN``, 1 or 0) or a
        category (``CATEGORICAL``). ``key`` makes a retry update the score rather than add one;
        ``model`` is the model that gave it (on the span)."""
        data_type: telemetry.ScoreType = "NUMERIC"
        if isinstance(value, bool):
            data_type, value = "BOOLEAN", float(value)
        elif isinstance(value, str):
            data_type = "CATEGORICAL"
        telemetry.score_span(trace_id, name, value, comment, run_id=run_id, model=model)
        if self.langfuse is not None:
            await self.langfuse.post(
                trace_id, name, value, data_type=data_type, comment=comment, key=key
            )

    async def aclose(self) -> None:
        """Close the clients (the ones :meth:`from_env` made; a harness closes its own)."""
        clients = (self.judge_gateway, self.langfuse)
        await asyncio.gather(*(c.aclose() for c in clients if c is not None))

    async def __aenter__(self) -> EvalServices:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


#: The services the evaluators of the current :func:`judge` call use (:func:`llm_judge`'s model).
_services: ContextVar[EvalServices | None] = ContextVar("trellis_eval_services", default=None)


# --------------------------------------------------------------------------- evaluators


def name_of(evaluator: Evaluator) -> str:
    """The name an evaluator's scores and failures are reported under."""
    named = getattr(evaluator, "name", None)
    return named if isinstance(named, str) else getattr(evaluator, "__name__", "evaluator")


@dataclass(frozen=True, slots=True)
class grounding:
    """The share of the answer's claims the run's memory context supports
    (:func:`grounding_score`: ``/v1/verify`` with the case's ``bundle_id``, in its ``memory``
    scope); no score without memory, without a pushed context, for an answer with no
    checkable claim, or against a context that held no evidence."""

    name: str = "grounding"

    async def __call__(self, case: EvalCase) -> EvalScore | None:
        if case.memory is None or case.bundle_id is None:
            return None
        if not isinstance(case.output, str) or not case.output:
            return None
        score = await grounding_score(case.memory, case.output, case.bundle_id)
        return None if score is None else EvalScore(self.name, score)


async def grounding_score(memory: MemoryContext, answer: str, bundle_id: str) -> float | None:
    """The share of ``answer``'s claims the context ``bundle_id`` supports (the memory service's
    ``/v1/verify``, in the scope ``memory`` built it in), or ``None`` - no verdict - for an
    answer with no checkable claim or a context that held no evidence: against nothing every
    claim is "unsupported", one the run's own tools returned too, so 0.0 would only say memory
    was empty. The service records no verdict for either, and in a run's scope records the
    others as the run's ``judge`` feedback itself; this is the same number, for the run's
    trace. A long answer is checked on its head (:func:`verified`)."""
    report = await memory.verify(verified(answer), bundle_id=bundle_id)
    if not report.claims or report.evidence_count == 0:
        return None
    return round(1.0 - report.per_claim_hallucination_rate, 4)


def verified(answer: str) -> str:
    """What of ``answer`` grounding checks: all of it, or — longer than ``/v1/verify`` takes
    (:data:`VERIFY_MAX_CHARS`) — its first :data:`VERIFY_MAX_CHARS` characters, cut back to the
    last sentence or line that ends within them (when one does): the score is that part's."""
    if len(answer) <= VERIFY_MAX_CHARS:
        return answer
    head = answer[:VERIFY_MAX_CHARS]
    ends = [m.end() for m in _ENDS.finditer(head)]
    cut = head[: ends[-1]].rstrip() if ends else ""
    return cut or head


@dataclass(frozen=True, slots=True)
class exact_match:
    """Whether the answer is the expected one (text compared trimmed, and case-blind unless
    ``case_sensitive``); no score without an ``expected``."""

    name: str = "exact_match"
    case_sensitive: bool = False

    async def __call__(self, case: EvalCase) -> EvalScore | None:
        if case.expected is None:
            return None
        if isinstance(case.output, str) and isinstance(case.expected, str):
            got, want = case.output.strip(), case.expected.strip()
            if not self.case_sensitive:
                got, want = got.casefold(), want.casefold()
            return EvalScore(self.name, got == want)
        return EvalScore(self.name, pipeline.jsonable(case.output) == case.expected)


@dataclass(frozen=True, slots=True)
class contains:
    """Whether the answer contains the expected text — every one of them, when ``expected`` is
    a list (case-blind unless ``case_sensitive``); no score without an ``expected``."""

    name: str = "contains"
    case_sensitive: bool = False

    async def __call__(self, case: EvalCase) -> EvalScore | None:
        if case.expected is None:
            return None
        wanted = case.expected if isinstance(case.expected, list) else [case.expected]
        text = case.output if isinstance(case.output, str) else json.dumps(case.output)
        if not self.case_sensitive:
            text = text.casefold()
        found = [str(w) if self.case_sensitive else str(w).casefold() for w in wanted]
        missing = [w for w, f in zip(wanted, found, strict=True) if f not in text]
        comment = f"missing: {', '.join(map(str, missing))}" if missing else None
        return EvalScore(self.name, not missing, comment)


def made(trajectory: Sequence[Step]) -> list[Step]:
    """The steps of a trajectory whose call was made: a call the decision point refused (its
    outcome's ``metadata["refused"]``: ``bridge.REFUSED``) is a step too, but not a call the run
    made — :func:`called` and :func:`tool_sequence` read the calls made."""
    return [(call, outcome) for call, outcome in trajectory if REFUSED not in outcome.metadata]


@dataclass(frozen=True, slots=True)
class called:
    """Whether the run called ``tool`` — with ``args``, each of them equal to the call's (the
    call's others not compared) — and, with ``before``, did so before its first call of
    ``before`` (which it must have made). Named ``called:<tool>`` unless ``name`` says; no score
    without a trajectory."""

    tool: str
    before: str | None = field(default=None, kw_only=True)
    args: Mapping[str, Any] | None = field(default=None, kw_only=True)
    name: str = field(default="", kw_only=True)

    def __post_init__(self) -> None:
        if not self.name:
            object.__setattr__(self, "name", f"called:{self.tool}")

    async def __call__(self, case: EvalCase) -> EvalScore | None:
        if case.trajectory is None:
            return None
        steps = made(case.trajectory)
        tools = [call.tool for call, _ in steps]
        wanted = self.args or {}
        found = [
            n
            for n, (call, _) in enumerate(steps)
            if call.tool == self.tool
            and all(k in call.args and call.args[k] == v for k, v in wanted.items())
        ]
        if not found:
            how = " with those arguments" if self.tool in tools else ""
            return EvalScore(self.name, False, f"{self.tool} was not called{how}: {_said(tools)}")
        if self.before is None:
            return EvalScore(self.name, True)
        if self.before not in tools:
            return EvalScore(self.name, False, f"{self.before} was not called: {_said(tools)}")
        if found[0] < tools.index(self.before):
            return EvalScore(self.name, True)
        return EvalScore(self.name, False, f"{self.tool} came after {self.before}: {_said(tools)}")


@dataclass(frozen=True, slots=True)
class tool_sequence:
    """Whether the run called ``tools`` in this order — other calls between and around them
    allowed, or, ``exact``, its calls being exactly these. No score without a trajectory."""

    tools: Sequence[str]
    exact: bool = field(default=False, kw_only=True)
    name: str = field(default="tool_sequence", kw_only=True)

    async def __call__(self, case: EvalCase) -> EvalScore | None:
        if case.trajectory is None:
            return None
        tools = [call.tool for call, _ in made(case.trajectory)]
        if self.exact:
            ok = tools == list(self.tools)
        else:
            remaining = iter(tools)
            ok = all(tool in remaining for tool in self.tools)  # in order: consumes the calls
        return EvalScore(self.name, ok, None if ok else _said(tools))


@dataclass(frozen=True, slots=True)
class tool_coverage:
    """The share of the tools a case needs that its run called, from 0 to 1: ``needed``, else
    the item's own ``metadata["needed_tools"]`` (each item its own list). A call that paused
    for approval counts as made — the write reached its gate — so an item whose run paused is
    scored too. The comment names the needed tools not called, and the calls of ``avoid``
    (else ``metadata["avoid_tools"]``): tools the case should not need, such as a broader one
    the needed tools are more specific than — said, not counted. No score without a trajectory,
    or with nothing needed. A needed tool whose every call failed (an error, a timeout) counts
    as called — the model chose it — and the comment says so."""

    needed: Sequence[str] | None = None
    avoid: Sequence[str] | None = field(default=None, kw_only=True)
    name: str = field(default="tool_coverage", kw_only=True)
    #: scored on a run that paused for approval as well (:func:`evaluate`)
    scores_paused: ClassVar[bool] = True

    async def __call__(self, case: EvalCase) -> EvalScore | None:
        needed = _names(self.needed, case.metadata.get(NEEDED_TOOLS))
        if case.trajectory is None or not needed:
            return None
        made = [call.tool for call, _ in case.trajectory]
        missing = [tool for tool in needed if tool not in made]
        ok = {call.tool for call, outcome in case.trajectory if outcome.status not in FAILED}
        failed = [tool for tool in needed if tool in made and tool not in ok]
        avoided = [t for t in _names(self.avoid, case.metadata.get(AVOID_TOOLS)) if t in made]
        said = [
            *([f"not called: {', '.join(missing)}"] if missing else []),
            *([f"every call failed: {', '.join(failed)}"] if failed else []),
            *([f"called though not needed: {', '.join(avoided)}"] if avoided else []),
        ]
        value = round((len(needed) - len(missing)) / len(needed), 4)
        return EvalScore(self.name, value, "; ".join(said) or None)


def _names(given: Sequence[str] | None, from_item: Any) -> list[str]:
    """The tool names given, else the item's (a list, or one name), without repeats."""
    names = given if given is not None else from_item
    if isinstance(names, str):
        names = [names]
    return list(dict.fromkeys(str(n) for n in names or ()))


def _said(tools: Sequence[str]) -> str:
    return f"the calls were {', '.join(tools)}" if tools else "no tool was called"


@dataclass(frozen=True, slots=True)
class llm_judge:
    """A judge model scores the answer against ``criteria`` (0 to 1, with its reasoning as the
    comment, which names the judge's model). The model is ``model`` (a model name, routed as
    every model name is: two judges may use two models), else the one :func:`evaluate` or
    :func:`judge` was given (:meth:`EvalServices.model`: the gateway's judge alias through
    ``LLM_GATEWAY=bifrost`` with ``TRELLIS_JUDGE_VIRTUAL_KEY``, else ``LLM_API_KEY``). Online
    (``h.wrap(judges=)``) it scores ``sample`` of the agent's successful runs, chosen by the
    run id. A reply that is not the JSON asked for is asked once more; a second one is no
    score, with a warning."""

    criteria: str
    name: str = "llm_judge"
    #: the model this judge asks, over the services' default
    model: str | None = field(default=None, kw_only=True)
    #: the share of runs it scores online, 0 to 1
    sample: float = field(default=JUDGE_SAMPLE, kw_only=True)

    def __post_init__(self) -> None:
        if not 0 <= self.sample <= 1:
            raise ConfigurationError(
                f"llm_judge(sample=) is a share of runs, 0 to 1: not {self.sample}"
            )

    async def __call__(self, case: EvalCase) -> EvalScore | None:
        services = _services.get()
        if services is None:
            raise ConfigurationError(
                "llm_judge runs inside evaluate() or judge(): their services name the judge's model"
            )
        model = services.model(self.model)
        asked = model.model if isinstance(model, _Named) else None
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": _judge_prompt(self.criteria, case)},
        ]
        # temperature 0, unless the model's profile says it takes none (Anthropic's newest
        # models refuse one: "`temperature` is deprecated for this model")
        named = model.model if isinstance(model, _Named | OpenAICompatibleJudge) else None
        sampling = {"temperature": 0} if named is None or profile(named).temperature else {}
        for attempt in range(2):
            message = _message(await model.complete(messages, **sampling))
            content = message.get("content")
            score, problem = _verdict(content)
            if score is not None:
                said = score[1] or None
                if asked is not None:
                    log.info("judge %s scored run %s with %s", self.name, case.run_id, asked)
                    said = f"{said} [judge: {asked}]" if said else f"[judge: {asked}]"
                return EvalScore(self.name, score[0], said, model=asked)
            if attempt == 0:
                messages.append({"role": "assistant", "content": str(content or "")})
                messages.append({"role": "user", "content": JUDGE_RETRY.format(problem=problem)})
        log.warning(
            "judge %s gave no score for run %s: its reply was not the JSON asked for twice",
            self.name,
            case.run_id,
        )
        return None


def _judge_prompt(criteria: str, case: EvalCase) -> str:
    parts = [("Criteria", criteria), ("Input", case.input)]
    if case.expected is not None:
        parts.append(("Expected answer", case.expected))
    if case.context:
        parts.append(("Context the assistant was given", case.context))
    parts.append(("Answer to grade", case.output))
    return "\n\n".join(f"## {title}\n{_part(value)}" for title, value in parts)


def _part(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text[:JUDGE_PART_CHARS]


def _verdict(content: Any) -> tuple[tuple[float, str] | None, str]:
    """``((score, reasoning), "")`` read from a judge's reply, or ``(None, what is wrong)``."""
    if not isinstance(content, str) or not content.strip():
        return None, "the reply was empty"
    found = _JSON_OBJECT.search(_unfenced(content))
    if found is None:
        return None, "no JSON object in it"
    try:
        verdict = json.loads(found.group(0))
    except ValueError:
        return None, "the JSON did not parse"
    score = verdict.get("score") if isinstance(verdict, dict) else None
    if isinstance(score, bool) or not isinstance(score, int | float) or not 0 <= score <= 1:
        return None, "score must be a number from 0 to 1"
    reasoning = verdict.get("reasoning")
    return (float(score), reasoning if isinstance(reasoning, str) else ""), ""


@dataclass(frozen=True, slots=True)
class _Named:
    """A Bifrost model name, asked through ``gateway`` (with the stored ``prompt`` every call
    selects)."""

    gateway: Any
    model: str
    prompt: PromptPin | None = None

    async def complete(self, messages: list[dict[str, Any]], **body: Any) -> dict[str, Any]:
        try:
            return await self.gateway.complete(
                messages, model=self.model, prompt=self.prompt, **body
            )
        except Exception as exc:
            if self.model == JUDGE_ALIAS and _status(exc) in (400, 404):
                _unrouted()
                raise ConfigurationError(
                    f"the judge alias {JUDGE_ALIAS!r} is not routed in the gateway: the judges "
                    "are off (route it in Bifrost, or give llm_judge(model=))"
                ) from exc
            raise


@dataclass
class OpenAICompatibleJudge:
    """A model name on an OpenAI-compatible endpoint: ``base_url`` (``LLM_BASE_URL``) with
    ``auth`` (its strategy), else the one the OpenAI SDK's own variables name (``key``: the
    one to send when the SDK has none, for a server that takes none)."""

    model: str
    key: str | None = None
    client: Any = None
    base_url: str | None = None
    auth: Any = None
    #: what the route adds to its client (Bifrost's deny-all MCP scope, no retries)
    options: dict[str, Any] = field(default_factory=dict)

    async def complete(self, messages: list[dict[str, Any]], **body: Any) -> dict[str, Any]:
        if self.client is None:
            import openai  # noqa: PLC0415 - the react extra installs it

            # unset, OPENAI_BASE_URL and OPENAI_API_KEY (the SDK's own)
            self.client = openai.AsyncOpenAI(
                api_key=self.key,
                base_url=self.base_url,
                http_client=openai.DefaultAsyncHttpxClient(auth=openai_auth(self.auth)),
                **self.options,
            )
        response = await self.client.chat.completions.create(
            model=self.model, messages=messages, **body
        )
        return dict(response.model_dump())


#: The model name the judge asks unless a judge names its own: an alias the Bifrost admin
#: routes to the judging model (another, stronger model than the agents'), on the judge's
#: virtual key — the deployment chooses it at runtime, no redeploy.
JUDGE_ALIAS: Final = "trellis-judge"


def _status(exc: BaseException) -> int | None:
    """The HTTP status a gateway error carries (bifrost-sdk's ``status``)."""
    status = getattr(exc, "status", None)
    return status if isinstance(status, int) else None


@functools.cache
def _unrouted() -> None:
    log.warning(
        "the judge alias %r is not routed in the gateway: the judges are off (route it in "
        "Bifrost, or give llm_judge(model=))",
        JUDGE_ALIAS,
    )


def _message(reply: dict[str, Any]) -> dict[str, Any]:
    """The assistant message of a chat-completions response."""
    try:
        message = dict(reply["choices"][0]["message"])
    except (KeyError, IndexError, TypeError) as exc:
        raise ModelError(f"the model returned no message: {str(reply)[:300]}") from exc
    message.setdefault("role", "assistant")
    return {k: v for k, v in message.items() if v is not None}


def _unfenced(text: str) -> str:
    """``text`` without the code fence a model may wrap JSON in."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        stripped = stripped.rsplit("```", 1)[0]
    return stripped.strip()


# --------------------------------------------------------------------------- running them


async def judge(
    case: EvalCase,
    judges: Sequence[Evaluator],
    *,
    services: EvalServices,
    sample: float | None = None,
) -> tuple[list[EvalScore], dict[str, str]]:
    """Score ``case`` with each of ``judges`` — from any code, on-line — and put each score on
    its trace (``case.trace_id``, else its run's); the scores, and the judges that failed with
    why. With ``sample`` (0 to 1) only that share of cases is judged, chosen by the case's run
    id (else its trace id) so a run is always or never judged, whichever process asks. A judge
    that raises is a failure (logged), and a score Langfuse refuses a warning — never an
    exception."""
    ref = case.run_id or case.trace_id
    if sample is not None:
        if ref is None:
            raise ConfigurationError("a sampled case needs a run_id or a trace_id to sample by")
        if not sampled(f"{ref}:judges", sample):
            return [], {}
    trace_id = case.trace_id or (telemetry.trace_hex(case.run_id) if case.run_id else None)
    scores: list[EvalScore] = []
    failed: dict[str, str] = {}
    # the judge's gateway calls say whose run they judge (Bifrost's dimensions), unless the
    # online judging already said more (its agent and tenant)
    dims = {"run": case.run_id, "purpose": "judge"} if case.run_id else {"purpose": "judge"}
    outer = telemetry.current_attribution()
    for evaluator in judges:
        name = name_of(evaluator)
        token = _services.set(services)
        try:
            with telemetry.attributed(outer or dims):
                score = await evaluator(case)
        except Exception as exc:
            failed[name] = f"{type(exc).__name__}: {exc}"
            log.warning("evaluator %s failed on run %s: %s", name, ref, exc)
            continue
        finally:
            _services.reset(token)
        if score is None:
            continue
        scores.append(score)
        if trace_id is None:
            continue
        try:
            await services.score(
                trace_id,
                score.name,
                score.value,
                key=f"{ref}:{score.name}",
                comment=score.comment,
                run_id=case.run_id,
                model=score.model,
            )
        except Exception as exc:
            log.warning("score %s of run %s was not posted: %s", score.name, ref, exc)
    return scores, failed


def sample_of(evaluator: Evaluator) -> float:
    """The share of runs an online judge scores (``llm_judge(sample=)``; another evaluator:
    :data:`JUDGE_SAMPLE`)."""
    found = getattr(evaluator, "sample", None)
    return float(found) if isinstance(found, int | float) else JUDGE_SAMPLE


def sampled(key: str, rate: float) -> bool:
    """Whether ``key`` (a run id) falls in the ``rate`` sample (stable across processes)."""
    digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64 < rate


def items_of(dataset: Sequence[Any]) -> list[EvalItem]:
    """A local dataset as items: :class:`EvalItem`\\ s, or mappings with ``input`` (and
    ``expected``, ``metadata``, ``id``)."""
    return [
        item if isinstance(item, EvalItem) else EvalItem.model_validate(item) for item in dataset
    ]


def _langfuse_item(item: Mapping[str, Any]) -> EvalItem:
    metadata = item.get("metadata")
    return EvalItem(
        input=item.get("input"),
        expected=item.get("expectedOutput"),
        metadata=metadata if isinstance(metadata, dict) else {},
        id=item.get("id"),
    )


def item_id_of(item: EvalItem) -> str:
    """The experiment item id: the dataset item's, else — as Langfuse's SDK makes it — the first
    16 hex characters of the SHA-256 of the serialized input."""
    if item.id:
        return item.id
    text = telemetry.serialized(item.input)
    return hashlib.sha256((text if text is not None else "null").encode()).hexdigest()[:16]


@dataclass(slots=True)
class _Run:
    """One evaluation, as its items share it: where its items go in Langfuse."""

    name: str
    langfuse: telemetry.Langfuse | None
    #: the Langfuse dataset (its ``id``, ``projectId``), when the items came from one
    dataset: dict[str, Any] | None
    description: str | None
    metadata: dict[str, Any]
    #: the experiment id when no dataset run says one (made once per evaluation, as the SDK
    #: makes its fallback)
    fallback_id: str = field(default_factory=lambda: os.urandom(8).hex())
    #: the dataset run's id, as Langfuse answered the first link
    dataset_run_id: str | None = None

    async def experiment(self, run_id: str, item: EvalItem) -> telemetry.Experiment:
        """The item's experiment: linked to the dataset run first (v3; a refusal is a warning),
        so the run's spans carry the dataset run's id."""
        linked: str | None = None
        if self.langfuse is not None and self.dataset is not None and item.id:
            try:
                linked = await self.langfuse.link(
                    run_id,
                    run_name=self.name,
                    item_id=item.id,
                    metadata=self.metadata,
                    description=self.description,
                )
            except Exception as exc:
                log.warning("run %s was not linked to dataset run %s: %s", run_id, self.name, exc)
        self.dataset_run_id = self.dataset_run_id or linked
        return telemetry.Experiment(
            id=linked or self.dataset_run_id or self.fallback_id,
            name=self.name,
            item_id=item_id_of(item),
            dataset_id=self.dataset.get("id") if self.dataset is not None else None,
            description=self.description,
            metadata=telemetry.flattened(self.metadata),
            expected_output=telemetry.serialized(item.expected),
            item_metadata=telemetry.flattened(item.metadata),
        )

    def url(self) -> str | None:
        dataset = self.dataset or {}
        project, dataset_id = dataset.get("projectId"), dataset.get("id")
        if self.langfuse is None or not (project and dataset_id and self.dataset_run_id):
            return None
        return self.langfuse.dataset_run_url(project, dataset_id, self.dataset_run_id)


@removed(evaluators="it is judges= now (evaluate(target, dataset, judges))")
async def evaluate(
    target: Agent | Target,
    dataset: str | Sequence[Any],
    judges: Sequence[Evaluator],
    *,
    services: EvalServices | None = None,
    user: str | None = None,
    run_name: str | None = None,
    description: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    concurrency: int = CONCURRENCY,
    limit: int | None = None,
) -> EvalReport:
    """Run ``target`` on every item of ``dataset`` and score its answers with ``judges``.

    ``target`` is a wrapped ``Agent`` — each item runs through the normal pipeline, as
    ``h.evaluate`` (see there) — or any ``async (input) -> answer`` (the answer, or an
    :class:`EvalOutput` with the memory context it was given): each item is one call, in a span
    of its own under a run id made for it, in that run's trace. Either way each run is an item
    of the Langfuse experiment ``run_name`` (linked to the dataset run, for a Langfuse dataset,
    and its spans carrying ``langfuse.experiment.*``), and its scores go on its trace.

    ``services`` are the agent's own by default (``agent.evals``), else
    :meth:`EvalServices.from_env` (closed at the end). ``user`` is whom the runs act for
    (default ``trellis-evaluate``)."""
    from trellis.harness.agent import Agent  # noqa: PLC0415 - agent.py imports this module

    if concurrency < 1:
        raise ConfigurationError("evaluate runs at least one item at a time")
    agent = target if isinstance(target, Agent) else None
    owned = services is None and agent is None
    if services is None:
        services = agent.evals if agent is not None else EvalServices.from_env()
    try:
        return await _evaluated(
            target,
            agent,
            dataset,
            judges,
            services=services,
            user=user or EVAL_USER,
            run_name=run_name,
            description=description,
            metadata=metadata,
            concurrency=concurrency,
            limit=limit,
        )
    finally:
        if owned:
            await services.aclose()


async def _evaluated(
    target: Agent | Target,
    agent: Agent | None,
    dataset: str | Sequence[Any],
    evaluators: Sequence[Evaluator],
    *,
    services: EvalServices,
    user: str,
    run_name: str | None,
    description: str | None,
    metadata: Mapping[str, Any] | None,
    concurrency: int,
    limit: int | None,
) -> EvalReport:
    langfuse = services.langfuse
    found: dict[str, Any] | None = None
    if isinstance(dataset, str):
        if langfuse is None:
            raise ConfigurationError(
                f"the dataset {dataset!r} is read from Langfuse: set OTEL_EXPORTER_OTLP_ENDPOINT "
                "and OTEL_EXPORTER_OTLP_HEADERS to Langfuse's (or pass the items themselves)"
            )
        found, rows = await langfuse.dataset(dataset)
        items = [_langfuse_item(i) for i in rows]
    else:
        items = items_of(dataset)
    items = items[:limit] if limit is not None else items
    name = agent.id if agent is not None else _name_of(target)
    run = _Run(
        name=run_name or f"{name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        langfuse=langfuse,
        dataset=found,
        description=description,
        metadata={"agent_id": name, **(metadata or {})},
    )
    slots = asyncio.Semaphore(concurrency)

    async def one(item: EvalItem) -> EvalResult:
        async with slots:
            if agent is not None:
                return await _item(agent, item, evaluators, services=services, user=user, run=run)
            call = cast("Target", target)  # not an Agent
            return await _called(
                call, name, item, evaluators, services=services, user=user, run=run
            )

    results = await asyncio.gather(*(one(item) for item in items))
    if agent is not None:
        await agent.harness.writes.drain()
    await telemetry.flush()
    return EvalReport(
        run_name=run.name,
        items=list(results),
        summary=_summary(results, evaluators),
        dataset=dataset if isinstance(dataset, str) else None,
        experiment_id=run.dataset_run_id or run.fallback_id,
        dataset_run_url=run.url(),
    )


def _name_of(target: Any) -> str:
    """A callable target's name: its function's, else its type's."""
    named = getattr(target, "__name__", None)
    return named if isinstance(named, str) else type(target).__name__


async def _item(
    agent: Agent,
    item: EvalItem,
    evaluators: Sequence[Evaluator],
    *,
    services: EvalServices,
    user: str,
    run: _Run,
) -> EvalResult:
    """Run one item through the pipeline, as an item of the experiment, and evaluate its
    answer; whatever goes wrong is the item's error, never the evaluation's."""
    pushed: list[Any] = []
    run_id: str | None = None
    journal = Journal()  # the run's: its trajectory is the case's
    try:
        record = await agent._opened(item.input, user=user, thread=None, tenant=None)
        run_id = record.run_id
        current = await run.experiment(run_id, item)
        with telemetry.experiment(current):
            result = await pipeline.attempt(
                agent, record, item.input, journal=journal, observe=pushed.append
            )
        paused = result.interrupt if result.status is RunStatus.PAUSED else None
        if paused is not None:
            await agent.resume(paused.interrupt_id, "cancel", reviewer=EVAL_REVIEWER)
    except Exception as exc:
        log.warning("evaluation item failed: %s", exc)
        return _result(services, item, None, "error", run_id, error=f"{type(exc).__name__}: {exc}")
    trajectory: list[Step] = list(journal.trajectory)
    if paused is not None and paused.tool_call is not None:
        # the call the run paused on reached its approval: on the trajectory, for the
        # evaluators that score a paused run (``scores_paused``)
        trajectory.append((paused.tool_call.model_copy(update={"task": None}), _paused(paused)))
        chosen = [e for e in evaluators if getattr(e, "scores_paused", False)]
    else:
        chosen = []
    if result.status is not RunStatus.SUCCESS and not chosen:
        status: ItemStatus = (
            "interrupted"
            if result.status is RunStatus.PAUSED
            else "cancelled"
            if result.status is RunStatus.CANCELLED
            else "error"
        )
        error = result.error.message if result.error is not None else None
        return _result(services, item, None, status, run_id, error=error)
    context = pushed[0] if pushed else None
    memory = await agent.run_memory(Identity.of(record))
    succeeded = result.status is RunStatus.SUCCESS
    case = EvalCase(
        input=item.input,
        output=result.answer if succeeded else None,
        expected=item.expected,
        run_id=run_id,
        bundle_id=getattr(context, "bundle_id", None),
        context=getattr(context, "rendered", None),
        memory=memory.ctx if memory is not None else None,
        metadata=item.metadata,
        trajectory=trajectory,
    )
    with telemetry.experiment(current):  # the score spans are the experiment's too
        scores, failed = await judge(case, evaluators if succeeded else chosen, services=services)
    if not succeeded:
        return _result(services, item, None, "interrupted", run_id, scores=scores, failed=failed)
    return _result(services, item, result.answer, "success", run_id, scores=scores, failed=failed)


def _paused(interrupt: Interrupt) -> ToolOutcome:
    """The outcome of the call a run paused on, on its trajectory: not run, waiting for a
    person (the evaluation cancels the run)."""
    assert interrupt.tool_call is not None  # an approval's
    return ToolOutcome(
        tool=interrupt.tool_call.tool,
        status=ToolStatus.CANCELLED,
        output=f"{interrupt.tool_call.tool} paused for approval",
        metadata={PAUSED: True},
    )


async def _called(
    target: Target,
    name: str,
    item: EvalItem,
    evaluators: Sequence[Evaluator],
    *,
    services: EvalServices,
    user: str,
    run: _Run,
) -> EvalResult:
    """Call ``target`` on one item, in its own span as an item of the experiment, and evaluate
    its answer; whatever the call raises is the item's error, never the evaluation's."""
    run_id = new_id("run_")
    current = await run.experiment(run_id, item)
    try:
        with (
            telemetry.experiment(current),
            telemetry.item_span(run_id, name, item.input, user=user) as span,
        ):
            returned = await target(item.input)
            output = returned if isinstance(returned, EvalOutput) else EvalOutput(returned)
            telemetry.output(span, output.answer)
    except Exception as exc:
        log.warning("evaluation item failed: %s", exc)
        return _result(services, item, None, "error", run_id, error=f"{type(exc).__name__}: {exc}")
    case = EvalCase(
        input=item.input,
        output=output.answer,
        expected=item.expected,
        run_id=run_id,
        bundle_id=output.bundle_id,
        memory=output.memory,
        metadata=item.metadata,
        trajectory=output.trajectory,
    )
    with telemetry.experiment(current):
        scores, failed = await judge(case, evaluators, services=services)
    return _result(services, item, output.answer, "success", run_id, scores=scores, failed=failed)


def _result(
    services: EvalServices,
    item: EvalItem,
    output: Any,
    status: ItemStatus,
    run_id: str | None,
    **fields: Any,
) -> EvalResult:
    langfuse = services.langfuse
    url = langfuse.trace_url(run_id) if langfuse is not None and run_id else None
    return EvalResult(
        input=item.input,
        expected=item.expected,
        output=output,
        status=status,
        run_id=run_id,
        trace_url=url,
        **fields,
    )


def _summary(results: Sequence[EvalResult], evaluators: Sequence[Evaluator]) -> Summary:
    summary = Summary()
    for evaluator in evaluators:
        name = name_of(evaluator)
        given = [s for r in results for s in r.scores if s.name == name]
        numbers = [float(s.value) for s in given if not isinstance(s.value, str)]
        summary[name] = EvaluatorStats(
            mean=round(sum(numbers) / len(numbers), 4) if numbers else None,
            count=len(given),
            failures=sum(name in r.failed for r in results),
        )
    return summary


__all__ = [
    "EvalCase",
    "EvalItem",
    "EvalOutput",
    "EvalReport",
    "EvalResult",
    "EvalScore",
    "EvalServices",
    "Evaluator",
    "EvaluatorStats",
    "Step",
    "Summary",
    "Target",
    "called",
    "contains",
    "evaluate",
    "exact_match",
    "grounding",
    "grounding_score",
    "judge",
    "llm_judge",
    "tool_coverage",
    "tool_sequence",
]
