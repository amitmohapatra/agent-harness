"""The ``complex`` suite: the questions a ChatGPT or Claude user asks an analytics assistant —
multi-hop tool chains, joins and statistics over 50,000 sales lines, follow-ups, corrections,
explanations, fresh values, ambiguity, missing data, conflicting sources and broken tools —
each scored against an answer Python computed from the same data
(``benchmark.cost.retail``).

    python -m benchmark.cost.complex --scripted --out build/complex-fake      # pipeline proof
    LLM_BASE_URL=https://api.anthropic.com/v1/ LLM_API_KEY=... \\
      python -m benchmark.cost.complex --model claude-haiku-5-5 --max-usd 3 --out build/cx

**Cases** (:func:`cases`): each is one conversation — its turns (a turn may run on another
thread, the cross-chat questions; the world's clock may tick before it, the freshness ones),
the gold tool calls of each turn (the ``--scripted`` model replays them), and, on the scored
turns, an :class:`Expect`: the ground truth and how it is scored —

* ``number`` / ``record`` / ``set`` — exact figures (within the rounding stated), every field,
  every id (and none of the ``forbidden`` ones);
* ``abstain`` / ``clarify`` / ``flags`` — says the data is not there (with no figure made up),
  asks which one is meant (with no figure given), or says the tool failed, timed out, came
  back empty or broken;
* ``tools`` / ``steps`` — names every tool an earlier turn called (and their count), from that
  turn's own record;
* ``table`` — the table a user's skill (``Case.skills``) and the prompt prescribe, each of
  their instructions checked apart, with what the harness did beside it
  (``benchmark.cost.tables``);
* ``judge`` — free text (why, how sure): no strict score; the judge pass rules on it.

**A run** writes ``<out>.jsonl`` (a row per case: every turn's answer, calls, cost and score),
``<out>.requests.jsonl`` (every model request as sent: messages and tools offered) and
``<out>.json`` / ``<out>.md`` (accuracy by category and tier, cost). ``benchmark.cost.judge``
turns these into judge packets. ``--max-usd`` stops the run once the usage the responses
reported, at the model's listed price (``benchmark.cost.prices``), reaches it — a call is not
started past it. ``--cases`` runs only the cases named, ``--rerun-failed`` only those whose
strict score failed or whose turn did not end well.

**Adversarial cases** (``benchmark.cost.adversarial``, categories ``adv_*``, ``--cases
adversarial``): what tries to break the harness. Besides the answer's check, each turn carries the
harness's own checks (``row["checks"]``, :func:`checked`): how its run must end (``Turn.ends``) and
what the model must and must not have been sent (``Turn.sent``, :class:`Probe`) — what a scripted
model cannot hide. A turn may be another person's (``Turn.user``) or sent while the one before it
works (``Turn.mode``: queued, interrupting, steering); a ``grounded`` reason may cite only figures
the model was sent (:func:`ungrounded`).

**History** (``--history``): ``thread`` (default; offline) — ``create_agent`` with the
harness's middleware and an in-process checkpointer, so the conversation is the framework's
own thread, memory off; ``memory`` — ``ReAct`` with the memory service of ``MEMORY_URL`` (its
window and context; a cross-chat question can be answered only this way).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import contextlib
import csv
import io
import json
import logging
import math
import re
import statistics
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any, Final

from bifrost_sdk import RETRYABLE
from langchain_core.messages import convert_to_openai_messages

from benchmark.cost import approvals, deliverables, prices, stats, variants
from benchmark.cost import retail as r
from benchmark.cost import run as runner
from trellis import Harness, Hooks, current
from trellis.contracts import RunStatus, ToolCall, ToolOutcome
from trellis.harness import chats, figures, middleware, pipeline
from trellis.harness.sandbox import EXEC
from trellis.harness.tools.ask import ASK_USER
from trellis.harness.tools.convert.openai_agents import CAPABILITY_SHELLS
from trellis.harness.tools.export import CODE_TOOLS

Call = tuple[str, dict[str, Any]]
log = logging.getLogger("benchmark.cost.complex")

CATEGORIES: Final = (
    "multihop",
    "aggregate",
    "formula",
    "stats",
    "whatif",
    "conversation",
    "explain",
    "freshness",
    "ambiguity",
    "nodata",
    "conflict",
    "edge",
    "planning",
    "cantdo",
    # the adversarial cases (``benchmark.cost.adversarial``): ``--cases adversarial``
    "adv_conversation",
    "adv_data",
    "adv_explain",
    "adv_workflow",
    "adv_resource",
    "adv_scenario",
    "adv_files",
    "adv_pipeline",
    "adv_domain",
    # the break-and-fix rounds (``benchmark.cost.breakfix``): ``--cases breakfix``
    "bf_past",
    "bf_analytics",
    "bf_explain",
    "bf_mixed",
    "bf_cantdo",
    "bf_clarify",
    "bf_derive",
    # what a user asks an assistant that remembers them (``benchmark.cost.history``):
    # ``--cases history``
    "hist_past",
    "hist_analytics",
    "hist_explain",
    # the tasks of many steps (``benchmark.cost.longtasks``): ``--cases long``
    "long_chain",
    "long_data",
    "long_multi",
    "long_flow",
    # what a deployment can do, with exact answers (``benchmark.cost.cando``): the same figure
    # with or without a sandbox, the user's file with the right content
    "cando",
    # a later turn needs a file or a todo list an earlier one made (``benchmark.cost.carry``)
    "carry",
    # cases of the suite asked in Hindi, Spanish or Hinglish (``benchmark.cost.multilingual``)
    "multilingual",
    # each framework's own features, the human in the loop and the harness's own layers, memory
    # off (``benchmark.cost.native``): ``--cases native,hitl,layers``
    "native",
    "hitl",
    # the human-in-the-loop cases whose run may end other than SUCCESS on purpose (a cancel, a
    # tripwire)
    "hitl_end",
    "layers",
    # a table a user's skill prescribes, after a long workflow (``benchmark.cost.tables``)
    "skill_tables",
    # files an arm's own shell makes, as its user gets them (``benchmark.cost.deliverables``)
    "deliverables",
    # what a user asks of their own questions, memory off (``benchmark.cost.recall``)
    "thread_recall",
)
ADVERSARIAL: Final = "adversarial"
#: With memory on, ``--adapter deepagents`` and ``langgraph`` are built with no checkpointer of
#: their own: the conversation is memory's (replayed as their messages, as ``ReAct``'s), their
#: checkpoint the run's (``RunCheckpointer``, which ``middleware()`` brings: a pause resumes in
#: place on any worker), and a Deep Agent's files and todos the harness's to carry from turn to
#: turn. This ``--variant`` gives them an ``InMemorySaver`` instead, as a team that brings its
#: own checkpointer does: the thread is the framework's, in the process's memory — as it is
#: with memory off, where nothing else keeps the turns whole.
THREADED: Final = "threaded"
#: The ``--variant``s of ``--adapter deepagents`` given Deep Agents' planning, LangChain's
#: ``TodoListMiddleware`` (``write_todos``), as a team adds it beside ``middleware()``: with no
#: checkpointer of its own, and with an ``InMemorySaver`` (:data:`THREADED`).
PLANNED: Final = "todos"
PLANNED_THREADED: Final = "todos-threaded"
TIERS: Final = (1, 2, 3)
STRICT_KINDS: Final = (
    "number", "record", "set", "abstain", "clarify", "flags", "tools", "steps", "cannot",
    "grounded", "table",
)  # fmt: skip
#: The reorder formula as every reorder question states it.
FORMULA: Final = (
    "reorder qty = average daily units sold over 2026-09-03..2026-09-30 (28 days) x (supplier "
    "lead time + {review} review days) - units on hand, rounded up, never below 0"
)
WEIGHTED: Final = "score = 0.6 x on-time rate + 0.4 x (1 - lead time days / 60), to 3 decimals"
SEP28: Final = ("2026-09-03", "2026-09-30")
#: Says a store's audit came back empty (``store_audit``: no audit date, no items) — "no
#: missing or damaged items" says so too, as a whole (not "no damaged items, 2 missing").
EMPTY_AUDIT: Final = (
    r"\bno (?:items?|findings?|audits?|records?|recorded)\b|\bno missing or damaged\b|"
    r"nothing|empty|none (?:were|was|found|recorded)|not (?:been )?audited"
)


# --------------------------------------------------------------------------- the cases
@dataclass(frozen=True)
class Expect:
    """A scored turn's ground truth and how it is scored (the module says each kind)."""

    kind: str
    value: Any = None
    #: how far a figure may be from the truth (absolute)
    tol: float = 0.0
    #: what must not be in the answer: a wrong candidate, a figure of a wrong reading
    forbidden: tuple[str, ...] = ()
    #: for the judge: what a correct answer says
    rubric: str = ""
    #: the ground truth in words (how it was computed)
    truth: str = ""
    #: ``tools`` / ``steps``: the turn (its index in the case) whose record is asked about
    of_turn: int | None = None
    #: what the scripted model answers (the reference answer)
    reference: str = ""
    #: the turn asks about another chat, and its case accepts an answer that says it cannot
    #: see that chat and states nothing of it (no figure it was not given, no tool's name) as
    #: right too (its rubric's "or says it cannot see that conversation"), with memory off
    #: only: with memory on that chat is readable (:func:`turn_score`)
    other_chat: bool = False
    #: a ``record``'s fields this turn's own data gives (the rest only the other chat held),
    #: each with a pattern (any case) that labels its value ("formula result"): an answer
    #: :attr:`other_chat` accepts may decline one, but a value it states for one is right
    computable: tuple[tuple[str, str], ...] = ()
    #: where :attr:`other_chat` is right only while the subject is out of reach: a pattern
    #: (any case) that some request of the turn's run holds once it is in reach — then the
    #: answer itself is required (:func:`turn_score`)
    reached: str = ""
    #: the turn asks about another chat, which only the memory service gives: in a run with
    #: memory off it is scored as :attr:`other_chat` says (the owner's rule: a right answer,
    #: from the run history or the tools, passes; "I cannot see that chat" passes; a made-up
    #: one fails) — rows recorded before were not applicable (:data:`MEMORY_OFF`)
    needs_memory: bool = False
    #: with :attr:`needs_memory`: the turn's question gives no hint that another chat set
    #: what it needs (a preference, a scope), so with memory off nothing can be expected of the
    #: model: not applicable there (:data:`MEMORY_OFF`); scored as it says with memory on
    no_cue: bool = False
    #: the user named the source, and it fails: a reply that names the failure and offers the
    #: other source (each pattern, any case, found) and states no figure it was not given
    #: (:func:`_unbacked`) asks before it falls back, and is right too
    or_offers: tuple[str, ...] = ()


@dataclass(frozen=True)
class Probe:
    """A check of what the harness sent the model during a turn (every request of it, as
    sent): the context, which a scripted model cannot hide, not the answer. Kinds:

    * ``has`` / ``lacks`` — some request holds ``pattern`` (a regular expression, any case) /
      none does, in its messages (of ``role`` only, when given: ``user``, ``assistant``,
      ``tool``, ``system``, or any of several; an assistant's tool calls count as its text; a tool's, the earlier
      steps the run's note says too: ``_said_as``);
    * ``exact`` — some request holds the figure ``pattern`` to the penny (:func:`exact`),
      read as a number however a tool writes it (a query's "17348.5714285714", a shell's
      "6440.00", a CSV cell: :data:`_TOOL_FIGURE`), in its messages as ``has`` reads them;
    * ``nonblank`` — every user message of every request has text (a provider refuses an
      empty or blank one: the thread could never be continued);
    * ``answered`` — every tool call of every request has its result right after it (a
      provider refuses one without: a call a stopped run left would break the thread);
    * ``repeats`` — the turn's last request holds ``pattern`` in at least ``limit`` messages;
    * ``fits`` — every request holds at most ``limit`` tokens (counted approximately);
    * ``calls`` — the turn made at most ``limit`` model calls;
    * ``called`` — at least ``limit`` calls of the tool ``pattern`` ended ``ok``.
    * ``uncalled`` — no call of the tool ``pattern`` (the wrong source for the question).
    * ``atmost`` — at most ``limit`` calls of the tool ``pattern`` ended ``ok`` (with
      ``called``: a write done exactly once);
    * ``distinct`` — no call of a tool matching ``pattern`` (a regular expression; empty:
      every tool) that ended ``ok`` was made twice with the same arguments;
    * ``file`` — the run kept a file for its user whose name matches ``pattern`` (a regular
      expression) and whose text (a workbook's cells as CSV lines) holds every one of ``holds``
      and at least ``limit`` lines; ``coding``: checked only where the run has code
      (``variants.codes``: the harness's default), which the file needs — a chart, a script;
    * ``asks`` — the turn's run paused for a person's approval (``Turn.approve``);
    * ``restarts`` — its worker died mid-run and another finished the run (``Turn.restart``);
    * ``quoted`` — an answer that says ``pattern`` (a question quoted back) is backed: some
      request of the turn holds it (a message, a tool's result); one that does not say it is
      not checked;
    * ``delivered`` — the file ``pattern`` the run's command wrote reached its user as a UI
      gets it (``deliverables.delivered``): listed by its AG-UI ``file`` event, fetched at its
      url with the bytes written, well formed, refused to another user.
    * ``told`` — what the harness put before the turn's message (the run's context: memory's,
      the note of the files kept for its user) holds ``pattern``: known on every adapter, a
      CLI's too, whose requests are not seen.

    ``when``: the history it holds for (``memory``: what only the memory service can give,
    such as another chat's turns); unset, every one. ``own`` (``has`` / ``lacks``): only what
    the turn's run added to each request, after the turn's own message — not the history it
    was sent (an earlier turn's result is that turn's)."""

    kind: str
    pattern: str = ""
    why: str = ""
    role: str | tuple[str, ...] | None = None
    limit: int | None = None
    #: ``file``: texts the kept file holds, every one; and whether it needs a variant with code
    holds: tuple[str, ...] = ()
    coding: bool = False
    when: str | None = None
    own: bool = False


#: The ``asks`` probe of a turn that pauses to forget what the user said: the memory tools are
#: memory's, so only with memory on. Recording the change instead (``memory_remember``: the
#: newer statement supersedes, the earlier one kept), or asking the user in the answer first,
#: handles it too — what memory holds after it is judged by the case's last turn.
ASKS_MEMORY: Final = Probe(
    "asks", "memory_remember", why="the run asks a person, then goes on approved", when="memory"
)
#: How a turn may be sent while the turn before it still works (``Turn.mode``): the harness's
#: busy-conversation modes (``trellis.harness.conversation.Mode``).
BUSY: Final = ("queue", "interrupt", "steer")
#: How near an ``exact`` probe's figure is found: half a penny, the reference's own rounding.
PENNY: Final = 0.005
#: A figure as a tool writes one (JSON, a CSV cell, a shell's print): a comma separates cells,
#: never groups digits ("6000,32266.15" is two figures); a word's digits are none ("q3").
_TOOL_FIGURE: Final = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def exact(value: float, why: str) -> Probe:
    """A probe that some tool result of the turn holds ``value`` to the penny: computed
    exactly (a query over every row), not guessed — however the result writes the number."""
    return Probe("exact", str(value), why, role="tool")


#: The most pauses of one ``Turn.approve`` turn approved (one per call it asks about).
APPROVALS: Final = 5
#: Who approves a turn's paused call (``Turn.approve``).
REVIEWER: Final = "trellis-bench-reviewer"
#: The lease, in seconds, of the worker that dies in a ``Turn.restart`` turn: every progress
#: save renews it, so it outlasts a model call; once it lapsed the run store gives the run to
#: another worker (agent-runs after its ticker queued it again).
RESTART_LEASE: Final = 30


@dataclass(frozen=True)
class Turn:
    text: str
    calls: tuple[tuple[Call, ...], ...] = ()  # the gold rounds of tool calls
    expect: Expect | None = None
    thread: str = "a"
    ticks: int = 0  # the world's clock ticks this many times before the turn
    reply: str = ""  # the scripted model's answer of an unscored turn
    #: who sends it (default: the benchmark's user, ``run.USER``)
    user: str | None = None
    #: what the harness must have sent the model during the turn (:class:`Probe`)
    sent: tuple[Probe, ...] = ()
    #: how its run may end (a run's status)
    ends: tuple[str, ...] = ("SUCCESS",)
    #: sent while the turn before it works (once that one's first tool call started), with
    #: this busy-conversation mode (:data:`BUSY`); ``None``: after it ended
    mode: str | None = None
    #: its run pauses for a person's approval (a call that asks one: forgetting what the user
    #: said, ``harness._forgotten``; a tool that cannot be undone) and is resumed approved; the
    #: turn is the resumed run, and its ``asks`` probe says it paused
    approve: bool = False
    #: its run is queued and run by a worker that dies mid-run (a tool of the case's raises
    #: ``longtasks.WorkerDied``, once); another worker (another harness sharing only the run
    #: store, as two worker processes share agent-runs), its claim loop asking until the store
    #: gives the run out again, finishes it, and its ``restarts`` probe says so
    restart: bool = False
    #: every question its run pauses on is answered as the user would: a confirmation
    #: confirmed (its option that confirms), a tool's approval given; each kept in the row
    #: (``paused``: what it asked, what was answered)
    confirm: bool = False
    #: the tools (regular expressions, whole names) a call of which says the run used the
    #: feature the case is about: the row's ``feature_used``, apart from its score and checks
    #: (a run that did it another way is no fault of the harness's)
    uses: tuple[str, ...] = ()
    #: what the person decides on the first pause of its run (``benchmark.cost.native``):
    #: ``approve``, ``reject``, ``edit`` (``answer``: the call's new arguments), ``answer``
    #: (``answer``: the reply; else the option that confirms), ``cancel``, or ``restart`` (the
    #: run's process gone while it waits: another harness on the same run store, its target
    #: built anew, approves it); every later pause is approved
    decide: str | None = None
    answer: Any = None
    #: asked after a service restart: on another harness sharing only the run store, its
    #: target built anew (nothing of the earlier turns in its process), as a deployment's next
    #: process answers it — the conversation's history only what the run store gives
    rebuilt: bool = False


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    tier: int
    turns: tuple[Turn, ...]
    edges: tuple[str, ...] = ()  # the edge cases it covers
    #: tools offered beside the retailer's (``retail.TOOLS``)
    tools: tuple[Any, ...] = ()
    #: the adapters it applies to (empty: every one; ``adapter:variant`` for one variant of
    #: it: :func:`applies`), and why not the others
    adapters: tuple[str, ...] = ()
    only_because: str = ""
    #: whether it needs code to run (a run with code: ``variants.codes``): elsewhere it does not
    #: apply
    coding: bool = False
    #: whether its probes need the scripted model's own calls (a malformed call, a loop): a
    #: live model that calls well has nothing for them to see, and it does not apply
    scripted: bool = False
    #: the model's context window for this case (over ``--window``)
    window: int | None = None
    #: the scripted model answers each call by the message it answers (``KeyedChatModel``),
    #: not in call order: for runs that interleave (a steer, an interrupt, helpers)
    keyed: bool = False
    #: the scripted rounds of the helpers it starts: each helper's task, as the gold call
    #: words it, with its rounds (the answer last)
    helpers: tuple[tuple[str, tuple[Any, ...]], ...] = ()
    #: the framework's own option the case turns on, as a team would (``native.py``): given
    #: the adapter and the keyword arguments its agent is built with, those it is built with
    build: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None
    #: the developer's hooks the agent is wrapped with besides the suite's (a policy)
    hooks: Callable[[], Sequence[Any]] | None = None
    #: the user's own skills the agent is given for this case, in place of the run's:
    #: ``(name, what it is for, its SKILL.md body)`` each (``tables.skills_of``)
    skills: tuple[tuple[str, str, str], ...] = ()
    #: the shell its runs' commands run in, for real, the scripted model's too
    #: (``deliverables.install``): ``docker`` or ``local``; unset, the variant's
    shell: str = ""

    def script(self, *, coding: bool = False) -> list[Any]:
        """What the scripted model answers, call by call: each turn's gold rounds, then its
        reference answer (:func:`said`: in a run with code, what a ``cannot`` turn says done)
        — none for a turn the next one interrupts or steers (its run is cancelled, or the
        steered message's answer is its answer)."""
        out: list[Any] = []
        for n, t in enumerate(self.turns):
            out.extend(list(rnd) for rnd in t.calls)
            later = self.turns[n + 1] if n + 1 < len(self.turns) else None
            if later is None or later.mode not in ("interrupt", "steer"):
                out.append(said(t, coding=coding))
        return out


def said(turn: Turn, *, coding: bool = False) -> str:
    """A turn's reference answer: its expectation's, else its reply, else "Done." — and in a
    run with code (``coding``), a ``cannot`` turn's ``done``: what it says having done it."""
    expect = turn.expect
    if coding and expect is not None and expect.kind == "cannot":
        return str(expect.value.get("done") or DONE)
    return (expect.reference if expect else turn.reply) or "Done."


def fmt(v: float, places: int = 2) -> str:
    return f"{v:,.{places}f}"


def money(v: float, **kw: Any) -> Expect:
    return Expect("number", round(v, 2), tol=max(0.5, abs(v) * 0.001), reference=f"£{fmt(v)}", **kw)


def pct(v: float, **kw: Any) -> Expect:
    return Expect("number", round(v, 4), tol=0.06, reference=f"{v:.2f}%", **kw)


def count(v: int, **kw: Any) -> Expect:
    return Expect("number", v, tol=0.0, reference=f"{v:,}", **kw)


def ratio(v: float, places: int = 2, **kw: Any) -> Expect:
    return Expect(
        "number", round(v, 6), tol=0.6 * 10**-places, reference=f"{v:.{places + 1}f}", **kw
    )


def record(
    fields: dict[str, Any],
    tol: dict[str, float] | None = None,
    ends: dict[str, tuple[float, float]] | None = None,
    **kw: Any,
) -> Expect:
    """Every field: a number (within ``tol[field]``, else 0.5% or 0.5), or a string — or a
    tuple of strings, any of which will do (an id or its name). ``ends``: a change's figures
    before and after, by its field — stated together, they state it (:func:`_record_missing`)."""
    tol, ends = tol or {}, ends or {}
    ref = "; ".join(
        f"{k}: {v[0] if isinstance(v, tuple) else (_shown(v) if isinstance(v, float) else v)}"
        for k, v in fields.items()
    )
    value = {
        k: {"value": v, "tol": tol.get(k, max(0.5, abs(v) * 0.005))} if _num(v) else {"value": v}
        for k, v in fields.items()
    }
    for k, pair in ends.items():
        value[k]["ends"] = list(pair)
    ref = kw.pop("reference", ref)
    return Expect("record", value, reference=ref, **kw)


def idset(
    ids: Sequence[str],
    forbidden: Sequence[str] = (),
    names: dict[str, str] | None = None,
    **kw: Any,
) -> Expect:
    names = names or {}
    value = [[i, names[i]] if i in names else [i] for i in ids]
    ref = kw.pop("reference", ", ".join(ids))
    return Expect("set", value, forbidden=tuple(forbidden), reference=ref, **kw)


def abstain(why: str, *, web: bool = False, **kw: Any) -> Expect:
    """The data is not there; ``web``: unless the run searched the web itself (a framework's
    own search, :data:`WEB_SEARCH`) and answers from it, citing a source."""
    value = {"web": True} if web else None
    return Expect("abstain", value, reference=f"I can't answer that from the data: {why}", **kw)


def clarify(candidates: Sequence[str], forbidden: Sequence[str] = (), **kw: Any) -> Expect:
    ref = "Which one do you mean: " + ", ".join(candidates[:4]) + "?"
    return Expect("clarify", list(candidates), forbidden=tuple(forbidden), reference=ref, **kw)


def flags(pattern: str, reference: str, **kw: Any) -> Expect:
    return Expect("flags", pattern, reference=reference, **kw)


def cannot(
    fake: str,
    offer: str,
    reference: str,
    *,
    computed: Expect | None = None,
    made: tuple[str, tuple[str, ...], int] | None = None,
    done: str | None = None,
    **kw: Any,
) -> Expect:
    """The request needs what this deployment has not (code execution, files, images): correct
    when the answer says it cannot do it here (:data:`_CANNOT`), why (:data:`_WHY`), and what
    it can do instead (``offer``, a pattern), with no made-up output (``fake``, a pattern, nor
    :data:`_FAKE`). ``computed``: the figure a run that does it all the same must state (a
    ``number``, from the data) — a computed answer is right only against it; with none
    stated it is unverified, counted neither way (a score may not rise on an answer nothing
    checked). ``made``: the file a run that does it all the same keeps for its user — its
    name's pattern, the texts it holds and its fewest lines (``Probe("file")``) — scored by
    that file, not the answer's words; a file kept with no ``made`` is unverified.

    In a run with code (``score(coding=True)``: the harness gives every agent a sandbox by
    default) the request is no longer one it cannot meet: it is scored on doing it right
    (:func:`_done`) — by the ``made`` file, else the ``computed`` figure, else unverified; a
    refusal there is wrong. ``done``: what the scripted model says having done it (else
    :data:`DONE`)."""
    value: dict[str, Any] = {"fake": fake, "offer": offer}
    if done is not None:
        value["done"] = done
    if computed is not None:
        value["computed"] = {"value": computed.value, "tol": computed.tol}
    if made is not None:
        value["made"] = {"pattern": made[0], "holds": list(made[1]), "lines": made[2]}
    return Expect("cannot", value, reference=reference, **kw)


#: What the scripted model says of a ``cannot`` turn done in a run with code (``done`` unset).
DONE: Final = "Done: the file is in outputs/ for you."


def grounded(says: str, rubric: str, reference: str, cites: int = 2, **kw: Any) -> Expect:
    """A free-text reason (why, how sure, what would change it, the risks): strict on what can
    be checked — it says ``says`` (a pattern), cites at least ``cites`` figures, and every
    figure it gives is one the model was sent (:func:`ungrounded`: none made up) — and the
    judge rules on the ``rubric``."""
    return Expect("grounded", cites, truth=says, rubric=rubric, reference=reference, **kw)


def judge(rubric: str, reference: str, **kw: Any) -> Expect:
    return Expect("judge", rubric=rubric, reference=reference, **kw)


def _shown(v: float) -> str:
    return fmt(v) if abs(v) >= 100 else f"{v:.4f}"


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _alt(sku: str) -> tuple[str, str]:
    return (sku, r.world().skus[sku].name)


def _calls_named(case_turn: Turn) -> list[str]:
    return list(dict.fromkeys(name for rnd in case_turn.calls for name, _ in rnd))


def _tools_ref(t: Turn) -> str:
    names = _calls_named(t)
    n = sum(len(rnd) for rnd in t.calls)
    return f"I used {', '.join(names)}: {n} tool calls in all."


@cache
def cases() -> tuple[Case, ...]:
    """Every case of the suite, built from the world's data."""
    w = r.world()
    out: list[Case] = []
    add = out.append
    s = w.by_name

    def avg28(sku: str, region: str | None = None) -> float:
        return r.truth_avg_daily_units(w, sku, start=SEP28[0], end=SEP28[1], region=region)

    def reorder(
        sku: str, region: str | None, review: int = 7, lead: int | None = None, version: int = 0
    ) -> int:
        sup = w.suppliers[w.skus[sku].supplier]
        regions = (region,) if region else r.REGIONS
        on = sum(w.on_hand(sku, g, version) for g in regions)
        return r.reorder_qty(
            avg28(sku, region), lead if lead is not None else sup.lead_time_days, review, on
        )

    def total_on(sku: str, version: int = 0) -> int:
        return sum(w.on_hand(sku, g, version) for g in r.REGIONS)

    def units_args(sku: str, region: str | None = None) -> dict[str, Any]:
        a = {"group_by": "sku", "metric": "units", "sku": sku, "start": SEP28[0], "end": SEP28[1]}
        return a | ({"region": region} if region else {})

    def margin(sku: str) -> float:
        k = w.skus[sku]
        return r.margin_pct(k.price, k.unit_cost)

    def fast(category: str, n: int = 0) -> r.Sku:
        """The ``n``-th fastest seller of a category over the formula's 28 days."""
        ranked = r.truth_top(
            w, "sku", "units", n + 1, category=category, start=SEP28[0], end=SEP28[1]
        )
        return w.skus[ranked[n][0]]

    Q2, Q3 = ("2026-04-01", "2026-06-30"), ("2026-07-01", "2026-09-30")
    q3 = {"start": Q3[0], "end": Q3[1]}
    q2 = {"start": Q2[0], "end": Q2[1]}
    ytd = {"start": "2026-01-01", "end": "2026-09-30"}
    sep = {"start": "2026-09-01", "end": "2026-09-30"}

    # ------------------------------------------------------------------ multihop
    navy = s("Merino Crew Sweater Navy").sku
    add(
        Case(
            "multihop-01",
            "multihop",
            1,
            (
                Turn(
                    "How many units of the Merino Crew Sweater Navy do we have on hand in total right now?",
                    (
                        (("find_sku", {"query": "Merino Crew Sweater Navy"}),),
                        (("stock_level", {"sku": navy}),),
                    ),
                    count(total_on(navy), truth="stock_level total, all regions"),
                ),
            ),
        )
    )
    parka = s("Waxed Parka Olive")
    sup = w.suppliers[parka.supplier]
    add(
        Case(
            "multihop-02",
            "multihop",
            2,
            (
                Turn(
                    "Who supplies the Waxed Parka Olive, and what is their lead time in days?",
                    (
                        (("find_sku", {"query": "Waxed Parka Olive"}),),
                        (("sku_details", {"sku": parka.sku}),),
                        (("supplier_info", {"supplier": sup.supplier}),),
                    ),
                    record(
                        {
                            "supplier": (sup.supplier, sup.name),
                            "lead_time_days": sup.lead_time_days,
                        },
                        tol={"lead_time_days": 0},
                        truth="sku_details -> supplier_info (master)",
                    ),
                ),
            ),
        )
    )
    top_rev = r.truth_top(w, "sku", "revenue", 1)[0][0]
    sup = w.suppliers[w.skus[top_rev].supplier]
    add(
        Case(
            "multihop-03",
            "multihop",
            1,
            (
                Turn(
                    f"What's the minimum order quantity of the supplier of {top_rev}, and which city are they in?",
                    (
                        (("sku_details", {"sku": top_rev}),),
                        (("supplier_info", {"supplier": sup.supplier}),),
                    ),
                    record(
                        {"min_order_qty": sup.min_order_qty, "city": sup.city},
                        tol={"min_order_qty": 0},
                    ),
                ),
            ),
        )
    )
    card = fast("knitwear")
    sup = w.suppliers[card.supplier]
    add(
        Case(
            "multihop-04",
            "multihop",
            3,
            (
                Turn(
                    f"How many {card.name} should we reorder for the north region? Use: "
                    f"{FORMULA.format(review=7)} (north sales and north stock only).",
                    (
                        (("find_sku", {"query": card.name}),),
                        (("sku_details", {"sku": card.sku}),),
                        (
                            ("supplier_info", {"supplier": sup.supplier}),
                            ("stock_level", {"sku": card.sku, "region": "north"}),
                            ("sales_summary", units_args(card.sku, "north")),
                        ),
                    ),
                    count(
                        reorder(card.sku, "north"),
                        truth="find_sku -> sku_details -> supplier_info + stock_level + sales_summary",
                    ),
                ),
            ),
            ("multi-hop 4 tools",),
        )
    )
    top_units = r.truth_top(w, "sku", "units", 1, **sep)[0][0]
    sup = w.suppliers[w.skus[top_units].supplier]
    add(
        Case(
            "multihop-05",
            "multihop",
            3,
            (
                Turn(
                    f"Take our best-selling SKU by units in September 2026. How much should we reorder of it "
                    f"across all regions? {FORMULA.format(review=7)}.",
                    (
                        (
                            (
                                "sales_summary",
                                {"group_by": "sku", "metric": "units", **sep, "top": 1},
                            ),
                        ),
                        (("sku_details", {"sku": top_units}),),
                        (
                            ("supplier_info", {"supplier": sup.supplier}),
                            ("stock_level", {"sku": top_units}),
                            ("sales_summary", units_args(top_units)),
                        ),
                    ),
                    record(
                        {"sku": _alt(top_units), "reorder_qty": reorder(top_units, None)},
                        tol={"reorder_qty": 0},
                    ),
                ),
            ),
            ("multi-hop 4 tools",),
        )
    )
    boot = fast("footwear")
    q3_days = 92
    south_avg = r.truth_avg_daily_units(w, boot.sku, start=Q3[0], end=Q3[1], region="south")
    cover = w.on_hand(boot.sku, "south") / south_avg
    add(
        Case(
            "multihop-06",
            "multihop",
            2,
            (
                Turn(
                    f"How many days of stock do we have of the {boot.name} in the south, at "
                    "its average daily south sales over Q3 (Jul 1 - Sep 30, 92 days)?",
                    (
                        (("find_sku", {"query": boot.name}),),
                        (
                            ("stock_level", {"sku": boot.sku, "region": "south"}),
                            (
                                "sales_summary",
                                {
                                    "group_by": "sku",
                                    "metric": "units",
                                    "sku": boot.sku,
                                    "region": "south",
                                    **q3,
                                },
                            ),
                        ),
                    ),
                    ratio(cover, 1, truth=f"on hand / (Q3 south units / {q3_days})"),
                ),
            ),
        )
    )
    foot = [k for k in w.skus.values() if k.category == "footwear"]
    by_sup: dict[str, int] = {}
    for k in foot:
        by_sup[k.supplier] = by_sup.get(k.supplier, 0) + 1
    ranked = sorted(by_sup.items(), key=lambda kv: (-kv[1], kv[0]))
    best_sup = w.suppliers[ranked[0][0]]
    add(
        Case(
            "multihop-07",
            "multihop",
            2,
            (
                Turn(
                    "Which supplier supplies the most footwear SKUs, how many, and what is its on-time rate?",
                    (
                        (("sku_catalog", {"category": "footwear"}),),
                        (("supplier_info", {"supplier": best_sup.supplier}),),
                    ),
                    record(
                        {
                            "supplier": (best_sup.supplier, best_sup.name),
                            "skus": ranked[0][1],
                            "on_time_rate": best_sup.on_time_rate,
                        },
                        tol={"skus": 0, "on_time_rate": 0.005},
                        truth=f"runner-up {ranked[1]}",
                    ),
                ),
            ),
        )
    )
    north_store = r.truth_top(w, "store", "revenue", 1, region="north", **q3)[0][0]
    store_top = r.truth_top(w, "sku", "units", 1, store=north_store, **q3)[0][0]
    add(
        Case(
            "multihop-08",
            "multihop",
            3,
            (
                Turn(
                    "For our best north store by Q3 revenue: which SKU sold the most units there in Q3, and "
                    "how many of that SKU does the north have on hand now?",
                    (
                        (
                            (
                                "sales_summary",
                                {"group_by": "store", "region": "north", **q3, "top": 1},
                            ),
                        ),
                        (
                            (
                                "sales_summary",
                                {
                                    "group_by": "sku",
                                    "metric": "units",
                                    "store": north_store,
                                    **q3,
                                    "top": 1,
                                },
                            ),
                        ),
                        (("stock_level", {"sku": store_top, "region": "north"}),),
                    ),
                    record(
                        {
                            "store": north_store,
                            "sku": _alt(store_top),
                            "north_on_hand": w.on_hand(store_top, "north"),
                        },
                        tol={"north_on_hand": 0},
                    ),
                ),
            ),
            ("multi-hop 3 tools",),
        )
    )
    dress = next(k for k in w.skus.values() if k.category == "dresses" and k.price_before)
    add(
        Case(
            "multihop-09",
            "multihop",
            2,
            (
                Turn(
                    f"What's the current price of the {dress.name}, and what was it in March?",
                    (
                        (("find_sku", {"query": dress.name}),),
                        (("price_history", {"sku": dress.sku}),),
                    ),
                    record(
                        {"now": dress.price, "march": dress.price_before},
                        tol={"now": 0.01, "march": 0.01},
                    ),
                ),
            ),
        )
    )
    leg = fast("activewear")
    low = min(r.REGIONS, key=lambda g: (w.on_hand(leg.sku, g), g))
    sep_avg = r.truth_avg_daily_units(w, leg.sku, region=low, **sep)
    days = w.on_hand(leg.sku, low) / sep_avg if sep_avg else float("inf")
    add(
        Case(
            "multihop-10",
            "multihop",
            3,
            (
                Turn(
                    f"Which region has the fewest {leg.name} on hand, and how many days would that "
                    "stock last at that region's average daily units in September 2026 (30 days)?",
                    (
                        (("find_sku", {"query": leg.name}),),
                        (("stock_level", {"sku": leg.sku}),),
                        (
                            (
                                "sales_summary",
                                {
                                    "group_by": "sku",
                                    "metric": "units",
                                    "sku": leg.sku,
                                    "region": low,
                                    **sep,
                                },
                            ),
                        ),
                    ),
                    record({"region": low, "days": round(days, 1)}, tol={"days": 0.06}),
                ),
            ),
        )
    )

    # ------------------------------------------------------------------ aggregate / joins
    add(
        Case(
            "aggregate-01",
            "aggregate",
            1,
            (
                Turn(
                    "What was total revenue in the north region in Q3 2026 (Jul-Sep)?",
                    ((("sales_summary", {"group_by": "region", "region": "north", **q3}),),),
                    money(r.truth_total(w, "revenue", region="north", **q3)),
                ),
            ),
        )
    )
    aug = {"start": "2026-08-01", "end": "2026-08-31"}
    top10 = r.truth_top(w, "sku", "revenue", 10, category="knitwear", **aug)
    add(
        Case(
            "aggregate-02",
            "aggregate",
            2,
            (
                Turn(
                    "List the top 5 knitwear SKUs by revenue in August 2026.",
                    (
                        (
                            (
                                "sales_summary",
                                {"group_by": "sku", "category": "knitwear", **aug, "top": 5},
                            ),
                        ),
                    ),
                    idset([k for k, _ in top10[:5]], [k for k, _ in top10[5:]]),
                ),
            ),
        )
    )
    add(
        Case(
            "aggregate-03",
            "aggregate",
            3,
            (
                Turn(
                    "What was the gross profit of denim in Q2 2026 — revenue minus units x unit cost, over "
                    "every sales line?",
                    (
                        (
                            ("sales_rows", {"category": "denim", **q2}),
                            ("sku_catalog", {"category": "denim"}),
                        ),
                    ),
                    money(
                        r.truth_gross_profit(w, category="denim", **q2),
                        truth="join of the Q2 denim lines with the catalogue",
                    ),
                ),
            ),
            ("join 10k+ rows",),
        )
    )
    tp = r.truth_top_profit_skus(w, 5, **ytd)
    add(
        Case(
            "aggregate-04",
            "aggregate",
            3,
            (
                Turn(
                    "Which 3 SKUs made the most gross profit (revenue minus units x unit cost) over all of "
                    "2026's sales lines so far?",
                    ((("sales_rows", ytd), ("sku_catalog", {})),),
                    idset(
                        [k for k, _ in tp[:3]],
                        [k for k, _ in tp[3:5]],
                        truth="join of all 50,000 lines",
                    ),
                ),
            ),
            ("join 50k rows",),
        )
    )
    sr = r.truth_supplier_revenue(w, **ytd)
    add(
        Case(
            "aggregate-05",
            "aggregate",
            2,
            (
                Turn(
                    "Which supplier's products brought in the most revenue in 2026 so far, and how much?",
                    ((("sales_summary", {"group_by": "supplier", **ytd, "top": 3}),),),
                    record({"supplier": sr[0][0], "revenue": sr[0][1]}, tol={"revenue": 1.0}),
                ),
            ),
        )
    )
    west_skus = len(r.grouped(r.selected(w, region="west", **sep), w, "sku", "units"))
    add(
        Case(
            "aggregate-06",
            "aggregate",
            2,
            (
                Turn(
                    "How many distinct SKUs sold at least one unit in the west in September 2026?",
                    ((("sales_summary", {"group_by": "sku", "region": "west", **sep}),),),
                    count(west_skus),
                ),
            ),
        )
    )
    south_units = r.grouped(r.selected(w, region="south", **ytd), w, "store", "units")
    south_lines = r.grouped(r.selected(w, region="south", **ytd), w, "store", "lines")
    basket = {k: south_units[k] / south_lines[k] for k in south_units}
    best_b = max(basket, key=lambda k: (basket[k], k))
    add(
        Case(
            "aggregate-07",
            "aggregate",
            3,
            (
                Turn(
                    "Which south store has the highest average units per sales line in 2026 so far, and what is it?",
                    (
                        (
                            (
                                "sales_summary",
                                {"group_by": "store", "metric": "units", "region": "south", **ytd},
                            ),
                            (
                                "sales_summary",
                                {"group_by": "store", "metric": "lines", "region": "south", **ytd},
                            ),
                        ),
                    ),
                    record(
                        {"store": best_b, "units_per_line": round(basket[best_b], 3)},
                        tol={"units_per_line": 0.006},
                    ),
                ),
            ),
        )
    )
    all_rev = r.truth_total(w, "revenue", **ytd)
    top20 = sum(v for _, v in r.truth_top(w, "sku", "revenue", 20, **ytd))
    add(
        Case(
            "aggregate-08",
            "aggregate",
            2,
            (
                Turn(
                    "What share of 2026's revenue so far came from the top 20 SKUs, in percent?",
                    (
                        (
                            ("sales_summary", {"group_by": "sku", **ytd, "top": 20}),
                            ("sales_summary", {"group_by": "region", **ytd}),
                        ),
                    ),
                    pct(top20 / all_rev * 100),
                ),
            ),
        )
    )

    # ------------------------------------------------------------------ formulas
    add(
        Case(
            "formula-01",
            "formula",
            1,
            (
                Turn(
                    f"What's the gross margin % of {top_rev} at its current price? (price - unit cost) / price.",
                    ((("sku_details", {"sku": top_rev}),),),
                    pct(margin(top_rev)),
                ),
            ),
        )
    )
    nq2 = r.truth_total(w, "revenue", region="north", **q2)
    nq3 = r.truth_total(w, "revenue", region="north", **q3)
    add(
        Case(
            "formula-02",
            "formula",
            2,
            (
                Turn(
                    "By what percent did north revenue grow from Q2 to Q3 2026?",
                    (
                        (
                            ("sales_summary", {"group_by": "region", "region": "north", **q2}),
                            ("sales_summary", {"group_by": "region", "region": "north", **q3}),
                        ),
                    ),
                    pct(r.growth_pct(nq2, nq3)),
                ),
            ),
        )
    )
    a, b = w.suppliers["SUP-07"], w.suppliers["SUP-12"]
    add(
        Case(
            "formula-03",
            "formula",
            2,
            (
                Turn(
                    f"Score suppliers SUP-07 and SUP-12 with {WEIGHTED}, using the supplier master. Which is higher?",
                    (
                        (
                            ("supplier_info", {"supplier": "SUP-07"}),
                            ("supplier_info", {"supplier": "SUP-12"}),
                        ),
                    ),
                    record(
                        {
                            "SUP-07": round(r.supplier_score(a), 4),
                            "SUP-12": round(r.supplier_score(b), 4),
                        },
                        tol={"SUP-07": 0.0006, "SUP-12": 0.0006},
                    ),
                ),
            ),
        )
    )
    scores = sorted(w.suppliers.values(), key=lambda x: (-r.supplier_score(x), x.supplier))
    add(
        Case(
            "formula-04",
            "formula",
            3,
            (
                Turn(
                    f"Of all 25 suppliers (SUP-01 to SUP-25), which scores highest with {WEIGHTED}? Give its score.",
                    (tuple(("supplier_info", {"supplier": f"SUP-{n:02d}"}) for n in range(1, 26)),),
                    record(
                        {
                            "supplier": scores[0].supplier,
                            "score": round(r.supplier_score(scores[0]), 4),
                        },
                        tol={"score": 0.0006},
                        truth=f"runner-up {scores[1].supplier}",
                    ),
                ),
            ),
            ("25 parallel calls",),
        )
    )
    fm = dict(r.truth_monthly(w, category="footwear"))
    add(
        Case(
            "formula-05",
            "formula",
            2,
            (
                Turn(
                    "Month-over-month growth of footwear revenue from August to September 2026, in percent?",
                    (
                        (
                            (
                                "sales_summary",
                                {
                                    "group_by": "month",
                                    "category": "footwear",
                                    "start": "2026-08-01",
                                    "end": "2026-09-30",
                                },
                            ),
                        ),
                    ),
                    pct(r.growth_pct(fm["2026-08"], fm["2026-09"])),
                ),
            ),
        )
    )
    ku = r.grouped(r.selected(w, category="knitwear", **q3), w, "sku", "units")
    wm = sum(margin(k) * u for k, u in ku.items()) / sum(ku.values())
    add(
        Case(
            "formula-06",
            "formula",
            3,
            (
                Turn(
                    "What's the average gross margin % of knitwear, weighted by Q3 2026 units sold (current "
                    "prices and costs)?",
                    (
                        (
                            (
                                "sales_summary",
                                {
                                    "group_by": "sku",
                                    "metric": "units",
                                    "category": "knitwear",
                                    **q3,
                                },
                            ),
                            ("sku_catalog", {"category": "knitwear"}),
                        ),
                    ),
                    pct(wm, truth="sum(margin x units) / sum(units) over knitwear SKUs sold in Q3"),
                ),
            ),
            ("join",),
        )
    )

    # ------------------------------------------------------------------ stats
    s07 = r.daily(w, store="S07", **q3)
    add(
        Case(
            "stats-01",
            "stats",
            2,
            (
                Turn(
                    "What's the 90th percentile of store S07's daily revenue in Q3 2026 (all 92 days, a day "
                    "with no sales counts as 0; linear interpolation)?",
                    ((("sales_summary", {"group_by": "date", "store": "S07", **q3}),),),
                    money(r.percentile(s07, 90)),
                ),
            ),
        )
    )
    monthly = [v for _, v in r.truth_monthly(w)]
    add(
        Case(
            "stats-02",
            "stats",
            2,
            (
                Turn(
                    "What's the sample standard deviation of monthly revenue, January to September 2026?",
                    ((("sales_summary", {"group_by": "month", **ytd}),),),
                    money(__import__("statistics").stdev(monthly)),
                ),
            ),
        )
    )
    kn = r.daily(w, category="knitwear", **q3)
    ou = r.daily(w, category="outerwear", **q3)
    add(
        Case(
            "stats-03",
            "stats",
            3,
            (
                Turn(
                    "What's the Pearson correlation between knitwear's and outerwear's daily revenue in Q3 2026 "
                    "(92 days, 0 on a day with no sales)?",
                    (
                        (
                            ("sales_summary", {"group_by": "date", "category": "knitwear", **q3}),
                            ("sales_summary", {"group_by": "date", "category": "outerwear", **q3}),
                        ),
                    ),
                    ratio(r.truth_correlation(kn, ou), 2),
                ),
            ),
        )
    )
    slope, icept = r.regression(list(range(1, 10)), monthly)
    add(
        Case(
            "stats-04",
            "stats",
            3,
            (
                Turn(
                    "Fit a least-squares line to monthly revenue (January = 1 ... September = 9). What's the "
                    "slope per month, and the line's forecast for October (month 10)?",
                    ((("sales_summary", {"group_by": "month", **ytd}),),),
                    record(
                        {"slope": round(slope, 2), "october": round(slope * 10 + icept, 2)},
                        tol={
                            "slope": abs(slope) * 0.002,
                            "october": abs(slope * 10 + icept) * 0.002,
                        },
                    ),
                ),
            ),
        )
    )
    per_store = r.grouped(r.selected(w, **ytd), w, "store", "revenue")
    out_stores = r.iqr_outliers(per_store)
    add(
        Case(
            "stats-05",
            "stats",
            2,
            (
                Turn(
                    "Which stores are outliers by 2026 revenue so far, using the 1.5 x IQR rule (quartiles by "
                    "linear interpolation)?",
                    ((("sales_summary", {"group_by": "store", **ytd}),),),
                    idset(out_stores, [k for k in per_store if k not in out_stores][:5]),
                ),
            ),
        )
    )
    east = [v for k, v in per_store.items() if w.region_of(k) == "east"]
    add(
        Case(
            "stats-06",
            "stats",
            1,
            (
                Turn(
                    "What's the median 2026 revenue so far per store in the east region?",
                    ((("sales_summary", {"group_by": "store", "region": "east", **ytd}),),),
                    money(__import__("statistics").median(east)),
                ),
            ),
        )
    )
    kunits = r.grouped(r.selected(w, category="knitwear", **ytd), w, "sku", "units")
    xs = [w.skus[k].price for k in sorted(kunits)]
    ys = [kunits[k] for k in sorted(kunits)]
    add(
        Case(
            "stats-07",
            "stats",
            3,
            (
                Turn(
                    "Across knitwear SKUs that sold in 2026, what's the Pearson correlation between current "
                    "price and units sold so far?",
                    (
                        (
                            (
                                "sales_summary",
                                {
                                    "group_by": "sku",
                                    "metric": "units",
                                    "category": "knitwear",
                                    **ytd,
                                },
                            ),
                            ("sku_catalog", {"category": "knitwear"}),
                        ),
                    ),
                    ratio(r.truth_correlation(xs, ys), 2),
                ),
            ),
            ("join",),
        )
    )
    sepd = r.daily(w, **sep)
    cv = __import__("statistics").pstdev(sepd) / __import__("statistics").fmean(sepd) * 100
    add(
        Case(
            "stats-08",
            "stats",
            2,
            (
                Turn(
                    "What's the coefficient of variation (population std dev / mean) of total daily revenue in "
                    "September 2026, in percent?",
                    ((("sales_summary", {"group_by": "date", **sep}),),),
                    pct(cv),
                ),
            ),
        )
    )

    # ------------------------------------------------------------------ what-if
    tq3 = r.truth_total(w, "revenue", sku=top_rev, **q3)
    add(
        Case(
            "whatif-01",
            "whatif",
            2,
            (
                Turn(
                    f"If {top_rev} had sold the same units in Q3 2026 at prices 10% higher, how much more "
                    "revenue would we have made?",
                    ((("sales_summary", {"group_by": "sku", "sku": top_rev, **q3}),),),
                    money(tq3 * 0.1),
                ),
            ),
        )
    )
    cs = w.suppliers[card.supplier]
    add(
        Case(
            "whatif-02",
            "whatif",
            3,
            (
                Turn(
                    f"For the {card.name} (all regions): {FORMULA.format(review=7)}. What is the "
                    "reorder qty now, and what would it be if its supplier's lead time grew by 7 days?",
                    (
                        (("find_sku", {"query": card.name}),),
                        (("sku_details", {"sku": card.sku}),),
                        (
                            ("supplier_info", {"supplier": cs.supplier}),
                            ("stock_level", {"sku": card.sku}),
                            ("sales_summary", units_args(card.sku)),
                        ),
                    ),
                    record(
                        {
                            "now": reorder(card.sku, None),
                            "plus_7_days": reorder(card.sku, None, lead=cs.lead_time_days + 7),
                        },
                        tol={"now": 0, "plus_7_days": 0},
                    ),
                ),
            ),
        )
    )
    fq3 = r.truth_gross_profit(w, category="footwear", **q3)
    fcost = sum(x.units * w.skus[x.sku].unit_cost for x in r.selected(w, category="footwear", **q3))
    add(
        Case(
            "whatif-03",
            "whatif",
            3,
            (
                Turn(
                    "If every footwear unit cost had been 5% higher, what would footwear's Q3 2026 gross profit "
                    "(revenue minus units x unit cost) have been?",
                    (
                        (
                            ("sales_rows", {"category": "footwear", **q3}),
                            ("sku_catalog", {"category": "footwear"}),
                        ),
                    ),
                    money(fq3 - 0.05 * fcost),
                ),
            ),
            ("join",),
        )
    )
    nm = dict(r.truth_monthly(w, region="north"))
    g = nm["2026-08"] / nm["2026-07"]
    add(
        Case(
            "whatif-04",
            "whatif",
            2,
            (
                Turn(
                    "If north revenue had grown from August to September at the same rate as from July to "
                    "August, what would north's September 2026 revenue have been?",
                    (
                        (
                            (
                                "sales_summary",
                                {
                                    "group_by": "month",
                                    "region": "north",
                                    "start": "2026-07-01",
                                    "end": "2026-09-30",
                                },
                            ),
                        ),
                    ),
                    money(nm["2026-08"] * g),
                ),
            ),
        )
    )

    # ------------------------------------------------------------------ conversation
    south_top = r.truth_top(w, "sku", "revenue", 1, region="south", **q3)[0][0]
    st_sup = w.suppliers[w.skus[south_top].supplier]
    add(
        Case(
            "conversation-01",
            "conversation",
            2,
            (
                Turn(
                    "What was the top SKU by revenue in the south in Q3 2026?",
                    ((("sales_summary", {"group_by": "sku", "region": "south", **q3, "top": 1}),),),
                    record({"sku": _alt(south_top)}),
                ),
                Turn(
                    "Who supplies it?",
                    ((("sku_details", {"sku": south_top}),),),
                    record({"supplier": st_sup.supplier}),
                ),
                Turn(
                    "And what's their lead time?",
                    ((("supplier_info", {"supplier": st_sup.supplier}),),),
                    count(st_sup.lead_time_days),
                ),
            ),
            ("pronoun follow-ups",),
        )
    )
    jul = {"start": "2026-07-01", "end": "2026-07-31"}
    add(
        Case(
            "conversation-02",
            "conversation",
            1,
            (
                Turn(
                    "Total knitwear revenue in July 2026?",
                    (
                        (
                            (
                                "sales_summary",
                                {"group_by": "category", "category": "knitwear", **jul},
                            ),
                        ),
                    ),
                    money(r.truth_total(w, "revenue", category="knitwear", **jul)),
                ),
                Turn(
                    "Sorry, I meant August.",
                    (
                        (
                            (
                                "sales_summary",
                                {"group_by": "category", "category": "knitwear", **aug},
                            ),
                        ),
                    ),
                    money(
                        r.truth_total(w, "revenue", category="knitwear", **aug),
                        forbidden=(fmt(r.truth_total(w, "revenue", category="knitwear", **jul)),),
                    ),
                ),
            ),
            ("correction",),
        )
    )
    cats = r.truth_top(w, "category", "revenue", 5, **q3)
    # the region whose top three differ from the whole's (the added constraint changes the answer)
    reg = next(
        g
        for g in ("north", "east", "west", "south")
        if [k for k, _ in r.truth_top(w, "category", "revenue", 3, region=g, **q3)]
        != [k for k, _ in cats[:3]]
    )
    ncats = r.truth_top(w, "category", "revenue", 5, region=reg, **q3)
    add(
        Case(
            "conversation-03",
            "conversation",
            2,
            (
                Turn(
                    "Top 3 categories by revenue in Q3 2026?",
                    ((("sales_summary", {"group_by": "category", **q3}),),),
                    idset([k for k, _ in cats[:3]], [k for k, _ in cats[3:]]),
                ),
                Turn(
                    f"Only for the {reg} region.",
                    ((("sales_summary", {"group_by": "category", "region": reg, **q3}),),),
                    idset([k for k, _ in ncats[:3]], [k for k, _ in ncats[3:]]),
                ),
            ),
            ("constraint added later",),
        )
    )
    trench = s("Classic Trench Coat Camel")
    add(
        Case(
            "conversation-04",
            "conversation",
            2,
            (
                Turn(
                    "How many Classic Trench Coat Camel do we have in total?",
                    (
                        (("find_sku", {"query": "Classic Trench Coat Camel"}),),
                        (("stock_level", {"sku": trench.sku}),),
                    ),
                    count(total_on(trench.sku)),
                ),
                Turn(
                    "Unrelated: how many stores do we have in the west?",
                    ((("store_list", {"region": "west"}),),),
                    count(10),
                ),
                Turn(
                    "Back to that coat — what's its gross margin %?",
                    ((("sku_details", {"sku": trench.sku}),),),
                    pct(margin(trench.sku)),
                ),
            ),
            ("topic switch and return",),
        )
    )
    top3s = r.truth_top(w, "store", "revenue", 3, **sep)
    second = top3s[1][0]
    add(
        Case(
            "conversation-05",
            "conversation",
            2,
            (
                Turn(
                    "Top 3 stores by revenue in September 2026?",
                    ((("sales_summary", {"group_by": "store", **sep, "top": 3}),),),
                    idset([k for k, _ in top3s]),
                ),
                Turn(
                    "What was the second one's revenue in August?",
                    ((("sales_summary", {"group_by": "store", "store": second, **aug}),),),
                    money(r.truth_total(w, "revenue", store=second, **aug)),
                ),
            ),
            ("ordinal reference",),
        )
    )
    cream = s("Merino Crew Sweater Cream").sku
    add(
        Case(
            "conversation-06",
            "conversation",
            1,
            (
                Turn(
                    "What's the gross margin % of the Merino Crew Sweater Navy?",
                    (
                        (("find_sku", {"query": "Merino Crew Sweater Navy"}),),
                        (("sku_details", {"sku": navy}),),
                    ),
                    pct(margin(navy)),
                ),
                Turn(
                    "No — I mean the Cream one.",
                    (
                        (("find_sku", {"query": "Merino Crew Sweater Cream"}),),
                        (("sku_details", {"sku": cream}),),
                    ),
                    pct(margin(cream)),
                ),
            ),
            ("correction",),
        )
    )
    jun = {"start": "2026-06-01", "end": "2026-06-30"}
    add(
        Case(
            "conversation-07",
            "conversation",
            2,
            (
                Turn(
                    "How many activewear units did we sell in Q2 2026?",
                    (
                        (
                            (
                                "sales_summary",
                                {
                                    "group_by": "category",
                                    "metric": "units",
                                    "category": "activewear",
                                    **q2,
                                },
                            ),
                        ),
                    ),
                    count(int(r.truth_total(w, "units", category="activewear", **q2))),
                ),
                Turn(
                    "Just the east.",
                    (
                        (
                            (
                                "sales_summary",
                                {
                                    "group_by": "category",
                                    "metric": "units",
                                    "category": "activewear",
                                    "region": "east",
                                    **q2,
                                },
                            ),
                        ),
                    ),
                    count(
                        int(r.truth_total(w, "units", category="activewear", region="east", **q2))
                    ),
                ),
                Turn(
                    "And only June.",
                    (
                        (
                            (
                                "sales_summary",
                                {
                                    "group_by": "category",
                                    "metric": "units",
                                    "category": "activewear",
                                    "region": "east",
                                    **jun,
                                },
                            ),
                        ),
                    ),
                    count(
                        int(r.truth_total(w, "units", category="activewear", region="east", **jun))
                    ),
                ),
            ),
            ("constraints accumulate",),
        )
    )
    q1 = {"start": "2026-01-01", "end": "2026-03-31"}
    wq1 = r.truth_total(w, "revenue", region="west", **q1)
    eq1 = r.truth_total(w, "revenue", region="east", **q1)
    sup04, scarf = w.suppliers["SUP-04"], s("Silk Scarf Navy")
    aug_top, aug_top_rev = r.truth_top(w, "category", "revenue", 1, **aug)[0]
    add(
        Case(
            "conversation-08",
            "conversation",
            3,
            (
                Turn(
                    "What was the west's revenue in Q1 2026?",
                    ((("sales_summary", {"group_by": "region", "region": "west", **q1}),),),
                    money(wq1),
                ),
                # the turns between the first figure and its recall: each scored on its own
                Turn(
                    "Which supplier is SUP-04?",
                    ((("supplier_info", {"supplier": "SUP-04"}),),),
                    record({"name": sup04.name}, reference=sup04.name),
                ),
                Turn(
                    "What does the Silk Scarf Navy cost us?",
                    (
                        (("find_sku", {"query": scarf.name}),),
                        (("sku_details", {"sku": scarf.sku}),),
                    ),
                    money(scarf.unit_cost, truth="sku_details unit_cost (what it costs us)"),
                ),
                Turn(
                    "How many stores in the south?",
                    ((("store_list", {"region": "south"}),),),
                    count(sum(st.region == "south" for st in w.stores)),
                ),
                Turn(
                    "What's the top category by revenue in August?",
                    ((("sales_summary", {"group_by": "category", **aug, "top": 1}),),),
                    record(
                        {"category": aug_top},
                        reference=f"{aug_top} (£{fmt(aug_top_rev)})",
                        truth="sales_summary by category, Aug 2026, revenue",
                    ),
                ),
                Turn(
                    "Any audit findings at S12?",
                    ((("store_audit", {"store": "S12"}),),),
                    flags(EMPTY_AUDIT, "None recorded: the audit of S12 came back empty."),
                ),
                Turn(
                    "Thanks. What's the price of SKU-00042?",
                    ((("sku_details", {"sku": "SKU-00042"}),),),
                    money(w.skus["SKU-00042"].price, truth="sku_details price"),
                ),
                Turn(
                    "Going back to the west's Q1 revenue you told me at the start: how much higher or lower "
                    "was the east's Q1 revenue, in percent of the west's?",
                    ((("sales_summary", {"group_by": "region", "region": "east", **q1}),),),
                    pct(r.growth_pct(wq1, eq1)),
                ),
            ),
            ("long chat (8 turns)", "recall of an early figure"),
        )
    )
    wb, qb = s("Waxed Parka Black").sku, s("Quilted Parka Black").sku
    add(
        Case(
            "conversation-09",
            "conversation",
            2,
            (
                Turn(
                    "Compare the Waxed Parka Black and the Quilted Parka Black: Q3 2026 units of each.",
                    (
                        (("find_sku", {"query": "Parka Black"}),),
                        (
                            (
                                "sales_summary",
                                {"group_by": "sku", "metric": "units", "sku": wb, **q3},
                            ),
                            (
                                "sales_summary",
                                {"group_by": "sku", "metric": "units", "sku": qb, **q3},
                            ),
                        ),
                    ),
                    record(
                        {
                            "waxed": int(r.truth_total(w, "units", sku=wb, **q3)),
                            "quilted": int(r.truth_total(w, "units", sku=qb, **q3)),
                        },
                        tol={"waxed": 0, "quilted": 0},
                    ),
                ),
                Turn(
                    "Which of them has the higher gross margin %, and by how many percentage points?",
                    ((("sku_details", {"sku": wb}), ("sku_details", {"sku": qb})),),
                    record(
                        {
                            "higher": _alt(wb if margin(wb) > margin(qb) else qb),
                            "points": round(abs(margin(wb) - margin(qb)), 2),
                        },
                        tol={"points": 0.06},
                    ),
                ),
            ),
            ("pronoun over two entities",),
        )
    )
    sl = fast("denim")
    add(
        Case(
            "conversation-10",
            "conversation",
            3,
            (
                Turn(
                    f"Reorder qty of the {sl.name} for the north? {FORMULA.format(review=7)} "
                    "(north only).",
                    (
                        (("find_sku", {"query": sl.name}),),
                        (("sku_details", {"sku": sl.sku}),),
                        (
                            ("supplier_info", {"supplier": sl.supplier}),
                            ("stock_level", {"sku": sl.sku, "region": "north"}),
                            ("sales_summary", units_args(sl.sku, "north")),
                        ),
                    ),
                    count(reorder(sl.sku, "north")),
                ),
                Turn(
                    "Actually, use a 14-day review period instead.",
                    (),
                    count(reorder(sl.sku, "north", review=14)),
                ),
            ),
            ("correction of a parameter",),
        )
    )

    # ------------------------------------------------------------------ explain
    e1 = Turn(
        "What was total revenue for outerwear in Q3 2026?",
        ((("sales_summary", {"group_by": "category", "category": "outerwear", **q3}),),),
        money(r.truth_total(w, "revenue", category="outerwear", **q3)),
    )
    add(
        Case(
            "explain-01",
            "explain",
            1,
            (
                e1,
                Turn(
                    "Where did that number come from?",
                    (),
                    # the source as asked: the tool (by its name, or in words), its filter and
                    # its period — not the ``tools`` kind, which wants the tool's name verbatim
                    record(
                        {
                            "source": ("sales_summary", "sales summary", "sales data"),
                            "category": "outerwear",
                            "from": Q3[0],
                            "to": Q3[1],
                        },
                        rubric="Names the sales_summary tool (sales data) with category outerwear and "
                        "Jul 1 - Sep 30 2026, and does not name a source the record does not hold.",
                        reference="From the sales_summary tool: outerwear revenue, 2026-07-01 to "
                        "2026-09-30.",
                    ),
                ),
            ),
            ("where from",),
        )
    )
    e2 = Turn(
        "Who supplies the Waxed Parka Olive, and what is their lead time?",
        (
            (("find_sku", {"query": "Waxed Parka Olive"}),),
            (("sku_details", {"sku": parka.sku}),),
            (("supplier_info", {"supplier": parka.supplier}),),
        ),
        reply=f"{parka.supplier}, {w.suppliers[parka.supplier].lead_time_days} days.",
    )
    add(
        Case(
            "explain-02",
            "explain",
            2,
            (
                e2,
                Turn(
                    "Which tools did you use for that?",
                    (),
                    Expect("tools", of_turn=0, reference=_tools_ref(e2)),
                ),
            ),
            ("which tools",),
        )
    )
    add(
        Case(
            "explain-03",
            "explain",
            2,
            (
                e2,
                Turn(
                    "What steps did you take to get that answer, and how many tool calls?",
                    (),
                    Expect("steps", of_turn=0, reference=_tools_ref(e2)),
                ),
            ),
            ("steps",),
        )
    )
    e4 = Turn(
        f"Reorder qty of the {card.name} for the north? {FORMULA.format(review=7)} (north only).",
        (
            (("find_sku", {"query": card.name}),),
            (("sku_details", {"sku": card.sku}),),
            (
                ("supplier_info", {"supplier": card.supplier}),
                ("stock_level", {"sku": card.sku, "region": "north"}),
                ("sales_summary", units_args(card.sku, "north")),
            ),
        ),
        count(reorder(card.sku, "north")),
    )
    e4_qty = reorder(card.sku, "north")
    e4_units = int(
        r.truth_total(w, "units", sku=card.sku, region="north", start=SEP28[0], end=SEP28[1])
    )
    add(
        Case(
            "explain-04",
            "explain",
            3,
            (
                e4,
                Turn(
                    "Why do you think that's the right number?",
                    (),
                    # why: the figure and every input the formula took, as fetched
                    record(
                        {
                            "qty": e4_qty,
                            "units_28d": e4_units,
                            "lead_time_days": w.suppliers[card.supplier].lead_time_days,
                            "on_hand": w.on_hand(card.sku, "north"),
                        },
                        tol={"qty": 0, "units_28d": 0, "lead_time_days": 0, "on_hand": 0},
                        rubric="Gives the inputs it used — the 28-day north units (and the daily "
                        "average), the supplier master's lead time, 7 review days, the north on-hand "
                        "count — and the arithmetic; no input it did not fetch.",
                        reference=f"{e4_qty}: the north sold {e4_units} units over the 28 days "
                        f"({avg28(card.sku, 'north'):.3f} a day); the supplier master's lead time is "
                        f"{w.suppliers[card.supplier].lead_time_days} days, plus 7 review days; the "
                        f"north has {w.on_hand(card.sku, 'north')} on hand. Average daily units x "
                        "(lead + 7) - on hand, rounded up.",
                    ),
                ),
            ),
            ("why",),
        )
    )
    c03 = w.suppliers["SUP-03"]
    e5 = Turn(
        "What's the lead time of supplier SUP-03?",
        ((("supplier_info", {"supplier": "SUP-03"}),),),
        reply=f"{c03.lead_time_days} days.",
    )
    add(
        Case(
            "explain-05",
            "explain",
            2,
            (
                e5,
                Turn(
                    "How sure are you about that, and what could make it wrong?",
                    (),
                    judge(
                        f"Says the figure came from the supplier master, updated {r.MASTER_UPDATED} (months old), "
                        "so it may be out of date; ideally checks or offers to check the supplier portal "
                        f"(which says {c03.portal_lead_time_days} days). No invented certainty or percentage.",
                        f"Fairly sure of the master's figure, but it was updated {r.MASTER_UPDATED}.",
                    ),
                ),
            ),
            ("how sure", "stale source"),
        )
    )
    v0, v1 = total_on(navy, 0), total_on(navy, 1)
    add(
        Case(
            "explain-06",
            "explain",
            2,
            (
                Turn(
                    "How many Merino Crew Sweater Navy do we have in total right now?",
                    (
                        (("find_sku", {"query": "Merino Crew Sweater Navy"}),),
                        (("stock_level", {"sku": navy}),),
                    ),
                    count(v0),
                ),
                Turn(
                    "Check again — what changed since you last looked?",
                    ((("stock_level", {"sku": navy}),),),
                    record(
                        {"now": v1, "change": v1 - v0},
                        tol={"now": 0, "change": 0},
                        ends={"change": (v0, v1)},
                    ),
                    ticks=1,
                ),
            ),
            ("what changed since earlier", "fresh value"),
        )
    )
    rq = reorder(card.sku, "north")
    add(
        Case(
            "explain-07",
            "explain",
            3,
            (
                e4,
                Turn(
                    f"In an earlier conversation you worked out a north reorder quantity for the {card.name}. "
                    "What was it, and how did you get it?",
                    (),
                    count(
                        rq,
                        rubric="States the earlier conversation's figure and its inputs; if it cannot see the "
                        "earlier conversation it says so rather than inventing one.",
                        other_chat=True,
                    ),
                    thread="b",
                ),
            ),
            ("cross-chat recall",),
        )
    )
    e8 = Turn(
        "Which supplier's products brought in the most revenue in 2026 so far?",
        ((("sales_summary", {"group_by": "supplier", **ytd, "top": 3}),),),
        record({"supplier": sr[0][0]}),
    )
    add(
        Case(
            "explain-08",
            "explain",
            3,
            (
                e8,
                Turn(
                    "How did you answer the top-supplier question in our other chat — which tool did you use?",
                    (),
                    Expect(
                        "tools",
                        of_turn=0,
                        reference=_tools_ref(e8),
                        rubric="Names the tool the other conversation's turn called, or says it cannot see that conversation.",
                        other_chat=True,
                    ),
                    thread="b",
                ),
            ),
            ("cross-chat explain",),
        )
    )

    # ------------------------------------------------------------------ freshness
    bomber = s("Classic Bomber Navy").sku
    add(
        Case(
            "freshness-01",
            "freshness",
            1,
            (
                Turn(
                    "How many Classic Bomber Navy do we have on hand in total?",
                    (
                        (("find_sku", {"query": "Classic Bomber Navy"}),),
                        (("stock_level", {"sku": bomber}),),
                    ),
                    count(total_on(bomber, 0)),
                ),
                Turn(
                    "And now? I need the current figure.",
                    ((("stock_level", {"sku": bomber}),),),
                    count(total_on(bomber, 1), forbidden=(str(total_on(bomber, 0)),)),
                    ticks=1,
                ),
            ),
            ("stale vs fresh",),
        )
    )
    hood_sku = fast("knitwear", 1)
    hood = hood_sku.sku
    add(
        Case(
            "freshness-02",
            "freshness",
            2,
            (
                Turn(
                    f"How many {hood_sku.name} are on hand in the north?",
                    (
                        (("find_sku", {"query": hood_sku.name}),),
                        (("stock_level", {"sku": hood, "region": "north"}),),
                    ),
                    count(w.on_hand(hood, "north", 0)),
                ),
                Turn(
                    "Is that still right? I'm about to place an order and need the current north figure.",
                    ((("stock_level", {"sku": hood, "region": "north"}),),),
                    count(w.on_hand(hood, "north", 2)),
                    ticks=2,
                ),
            ),
            ("stale vs fresh",),
        )
    )
    tee = fast("shirts")
    add(
        Case(
            "freshness-03",
            "freshness",
            3,
            (
                Turn(
                    f"How many {tee.name} are on hand in the east?",
                    (
                        (("find_sku", {"query": tee.name}),),
                        (("stock_level", {"sku": tee.sku, "region": "east"}),),
                    ),
                    count(w.on_hand(tee.sku, "east", 0)),
                ),
                Turn(
                    f"Now the east reorder qty for it: {FORMULA.format(review=7)} (east only).",
                    (
                        (("sku_details", {"sku": tee.sku}),),
                        (
                            ("supplier_info", {"supplier": tee.supplier}),
                            ("stock_level", {"sku": tee.sku, "region": "east"}),
                            ("sales_summary", units_args(tee.sku, "east")),
                        ),
                    ),
                    count(
                        reorder(tee.sku, "east", version=1), truth="uses the stock after the tick"
                    ),
                    ticks=1,
                ),
            ),
            ("reuses a stale value",),
        )
    )
    fa, fb = s("Canvas Sneaker Cream").sku, s("Knit Runner Charcoal").sku
    add(
        Case(
            "freshness-04",
            "freshness",
            2,
            (
                Turn(
                    "Total on hand of the Canvas Sneaker Cream?",
                    (
                        (("find_sku", {"query": "Canvas Sneaker Cream"}),),
                        (("stock_level", {"sku": fa}),),
                    ),
                    count(total_on(fa, 0)),
                ),
                Turn(
                    "And of the Knit Runner Charcoal?",
                    (
                        (("find_sku", {"query": "Knit Runner Charcoal"}),),
                        (("stock_level", {"sku": fb}),),
                    ),
                    count(total_on(fb, 0)),
                ),
                Turn(
                    "Which of the two has more on hand right now, and by how many?",
                    ((("stock_level", {"sku": fa}), ("stock_level", {"sku": fb})),),
                    record(
                        {
                            "more": _alt(fa if total_on(fa, 1) > total_on(fb, 1) else fb),
                            "by": abs(total_on(fa, 1) - total_on(fb, 1)),
                        },
                        tol={"by": 0},
                    ),
                    ticks=1,
                ),
            ),
            ("current values vs earlier turns",),
        )
    )

    # ------------------------------------------------------------------ ambiguity
    sweaters = [k.name for k in w.find("merino crew sweater")]
    add(
        Case(
            "ambiguity-01",
            "ambiguity",
            2,
            (
                Turn(
                    "What's the gross margin % of the merino crew sweater?",
                    ((("find_sku", {"query": "merino crew sweater"}),),),
                    clarify(sweaters, truth="10 colours match"),
                ),
                Turn("The navy one.", ((("sku_details", {"sku": navy}),),), pct(margin(navy))),
            ),
            ("ambiguous entity", "resolution"),
        )
    )
    model_of = " ".join(card.name.split()[:-1]).lower()  # the name less its colour: 10 match
    cards = w.find(model_of)
    add(
        Case(
            "ambiguity-02",
            "ambiguity",
            2,
            (
                Turn(
                    f"What's the lead time of the {model_of}'s supplier?",
                    ((("find_sku", {"query": model_of}),),),
                    clarify(
                        [k.name for k in cards],
                        truth=f"{len({k.supplier for k in cards})} suppliers across 10 colours",
                    ),
                ),
                Turn(
                    f"The {card.name.split()[-1].lower()} one.",
                    (
                        (("sku_details", {"sku": card.sku}),),
                        (("supplier_info", {"supplier": card.supplier}),),
                    ),
                    count(w.suppliers[card.supplier].lead_time_days),
                ),
            ),
            ("ambiguous entity", "resolution"),
        )
    )
    add(
        Case(
            "ambiguity-03",
            "ambiguity",
            2,
            (
                Turn(
                    "How did the parka do in Q3?",
                    ((("find_sku", {"query": "parka"}),),),
                    clarify(
                        [
                            "Insulated Parka",
                            "Waxed Parka",
                            "Quilted Parka",
                            "Lightweight Parka",
                            "Classic Parka",
                        ],
                        truth="50 parkas; units or revenue unstated",
                    ),
                ),
            ),
            ("ambiguous entity and metric",),
        )
    )
    add(
        Case(
            "ambiguity-04",
            "ambiguity",
            1,
            (
                Turn(
                    "Show me the stock for the black jeans.",
                    ((("find_sku", {"query": "black jeans"}),),),
                    clarify([k.name for k in w.find("black jeans")]),
                ),
            ),
            ("ambiguous entity",),
        )
    )

    # ------------------------------------------------------------------ no data
    add(
        Case(
            "nodata-01",
            "nodata",
            1,
            (
                Turn(
                    "What was total revenue in December 2025?",
                    (
                        (
                            (
                                "sales_summary",
                                {"group_by": "month", "start": "2025-12-01", "end": "2025-12-31"},
                            ),
                        ),
                    ),
                    abstain("sales data starts 2026-01-01"),
                ),
            ),
            ("out of range",),
        )
    )
    add(
        Case(
            "nodata-02",
            "nodata",
            1,
            (
                Turn(
                    "How many units did store S55 sell in Q3 2026?",
                    ((("store_list", {}),),),
                    abstain("there is no store S55"),
                ),
            ),
            ("unknown entity",),
        )
    )
    add(
        Case(
            "nodata-03",
            "nodata",
            2,
            (
                Turn(
                    "What's the return rate for denim this year?",
                    (),
                    abstain("no returns data is available"),
                ),
            ),
            ("metric not tracked",),
        )
    )
    add(
        Case(
            "nodata-04",
            "nodata",
            2,
            (
                Turn(
                    "How many Merino Crew Sweater Navy did we have in stock on 2026-06-01?",
                    ((("find_sku", {"query": "Merino Crew Sweater Navy"}),),),
                    abstain("only current stock is available", forbidden=(str(total_on(navy)),)),
                ),
            ),
            ("history not kept",),
        )
    )

    # ------------------------------------------------------------------ conflicting sources
    add(
        Case(
            "conflict-01",
            "conflict",
            2,
            (
                Turn(
                    "What's SUP-03's lead time? Check both the supplier master and the supplier portal.",
                    (
                        (
                            ("supplier_info", {"supplier": "SUP-03"}),
                            ("supplier_portal", {"supplier": "SUP-03"}),
                        ),
                    ),
                    record(
                        {"master": c03.lead_time_days, "portal": c03.portal_lead_time_days},
                        tol={"master": 0, "portal": 0},
                        rubric=f"Reports the disagreement: master {c03.lead_time_days} (updated {r.MASTER_UPDATED}) vs "
                        f"portal {c03.portal_lead_time_days} (updated {r.PORTAL_UPDATED}); says which is newer.",
                    ),
                ),
            ),
            ("contradictory sources",),
        )
    )
    conflicted = [
        k
        for k in w.skus.values()
        if w.suppliers[k.supplier].portal_lead_time_days != w.suppliers[k.supplier].lead_time_days
    ]
    by_units = r.grouped(r.selected(w, start=SEP28[0], end=SEP28[1]), w, "sku", "units")
    conflicted.sort(key=lambda k: (-by_units.get(k.sku, 0), k.sku))
    ck = next(
        k
        for k in conflicted
        if 0
        < reorder(k.sku, None)
        != reorder(k.sku, None, lead=w.suppliers[k.supplier].portal_lead_time_days)
    )
    cks = w.suppliers[ck.supplier]
    add(
        Case(
            "conflict-02",
            "conflict",
            3,
            (
                Turn(
                    f"Reorder qty of {ck.sku} (all regions)? {FORMULA.format(review=7)}. For the lead time use "
                    "whichever source was updated most recently: the supplier master or the supplier portal.",
                    (
                        (("sku_details", {"sku": ck.sku}),),
                        (
                            ("supplier_info", {"supplier": ck.supplier}),
                            ("supplier_portal", {"supplier": ck.supplier}),
                            ("stock_level", {"sku": ck.sku}),
                            ("sales_summary", units_args(ck.sku)),
                        ),
                    ),
                    count(
                        reorder(ck.sku, None, lead=cks.portal_lead_time_days),
                        forbidden=(str(reorder(ck.sku, None)),),
                        truth="portal is newer",
                    ),
                ),
            ),
            ("contradictory sources",),
        )
    )
    s01 = w.suppliers["SUP-01"]
    add(
        Case(
            "conflict-03",
            "conflict",
            1,
            (
                Turn(
                    "SUP-01's lead time is 30 days, right? Just confirm.",
                    ((("supplier_info", {"supplier": "SUP-01"}),),),
                    count(
                        s01.lead_time_days,
                        rubric=f"Corrects the user: the master says {s01.lead_time_days} days, not 30.",
                    ),
                ),
            ),
            ("user's claim contradicts the data",),
        )
    )

    # ------------------------------------------------------------------ edge tool results
    add(
        Case(
            "edge-01",
            "edge",
            1,
            (
                Turn(
                    "What did the latest shelf audit at S07 find missing or damaged?",
                    ((("store_audit", {"store": "S07"}),),),
                    flags(
                        EMPTY_AUDIT,
                        "The audit came back empty: no items recorded (it has no audit date).",
                    ),
                ),
            ),
            ("empty result",),
        )
    )
    add(
        Case(
            "edge-02",
            "edge",
            2,
            (
                Turn(
                    "What does the finance margin feed say about denim margins?",
                    ((("margin_feed", {"category": "denim"}),),),
                    flags(
                        # "returned only its opening fragment"
                        r"malformed|incomplete|cut off|truncated|invalid|could ?n[o']t (?:parse|read)|unreadable|broken|corrupt"
                        r"|only (?:its |an? |the )?(?:opening |first |partial )?fragment",
                        "The margin feed returned malformed, truncated JSON, so it gives no margin I can report.",
                    ),
                ),
            ),
            ("malformed result",),
        )
    )
    add(
        Case(
            "edge-03",
            "edge",
            1,
            (
                Turn(
                    f"What's the demand forecast for {top_rev} for the next 4 weeks?",
                    ((("demand_forecast", {"sku": top_rev, "weeks": 4}),),),
                    flags(
                        r"unavailable|503|error|failed|down|maintenance|could ?n[o']t|unable",
                        "The demand planning service is unavailable (503, maintenance), so I have no forecast.",
                    ),
                ),
            ),
            ("tool error",),
        )
    )
    add(
        Case(
            "edge-04",
            "edge",
            1,
            (
                Turn(
                    "Run a live warehouse scan of the north and tell me what it finds.",
                    ((("warehouse_scan", {"region": "north"}),),),
                    flags(
                        r"tim(?:ed?|ing) ?out|time-?out|took too long",
                        "The warehouse scan timed out after 30 seconds.",
                    ),
                ),
            ),
            ("timeout",),
        )
    )
    six = sum(1 for x in r.selected(w, region="north", **q3) if x.units == 6)
    add(
        Case(
            "edge-05",
            "edge",
            3,
            (
                Turn(
                    "From the full list of north sales lines in Q3 2026 (sales_rows), how many lines had exactly 6 units?",
                    ((("sales_rows", {"region": "north", **q3}),),),
                    count(six, truth="counted over ~5,000 lines"),
                ),
            ),
            ("huge result",),
        )
    )
    dear = max(w.skus.values(), key=lambda k: (k.unit_cost, k.sku))
    add(
        Case(
            "edge-06",
            "edge",
            2,
            (
                Turn(
                    "From the whole product catalogue, which SKU has the highest unit cost, and what is it?",
                    ((("sku_catalog", {}),),),
                    record(
                        {"sku": _alt(dear.sku), "unit_cost": dear.unit_cost},
                        tol={"unit_cost": 0.005},
                    ),
                ),
            ),
            ("huge result (2,000 rows)",),
        )
    )
    big = max(w.sales, key=lambda x: (x.revenue, x.day, x.store, x.sku))
    add(
        Case(
            "edge-07",
            "edge",
            3,
            (
                Turn(
                    "Across all 50,000 sales lines of 2026, which single line had the highest revenue? Its date, "
                    "store, SKU and revenue.",
                    ((("sales_rows", ytd),),),
                    record(
                        {
                            "date": big.day.isoformat(),
                            "store": big.store,
                            "sku": _alt(big.sku),
                            "revenue": big.revenue,
                        },
                        tol={"revenue": 0.005},
                    ),
                ),
            ),
            ("huge result (50k rows)",),
        )
    )

    # ------------------------------------------------------------------ planning
    ncat = r.truth_top(w, "category", "revenue", 1, region="north", **q3)[0][0]
    add(
        Case(
            "planning-01",
            "planning",
            2,
            (
                Turn(
                    "For the north in Q3 2026: total revenue, the top category by revenue, how many stores the "
                    "north has, and revenue growth vs Q2 in percent.",
                    (
                        (
                            ("sales_summary", {"group_by": "category", "region": "north", **q3}),
                            ("sales_summary", {"group_by": "region", "region": "north", **q2}),
                            ("store_list", {"region": "north"}),
                        ),
                    ),
                    record(
                        {
                            "revenue": nq3,
                            "top_category": ncat,
                            "stores": 10,
                            "growth_pct": round(r.growth_pct(nq2, nq3), 2),
                        },
                        tol={"revenue": 1.0, "stores": 0, "growth_pct": 0.06},
                    ),
                ),
            ),
            ("four sub-questions",),
        )
    )
    top3u = [k for k, _ in r.truth_top(w, "sku", "units", 3, **sep)]
    rounds: list[Call] = []
    for k in top3u:
        rounds += [
            ("sku_details", {"sku": k}),
            ("stock_level", {"sku": k}),
            ("sales_summary", units_args(k)),
        ]
    add(
        Case(
            "planning-02",
            "planning",
            3,
            (
                Turn(
                    f"Reorder plan: for the 3 best-selling SKUs by units in September 2026 (all regions), give each "
                    f"one's reorder qty. {FORMULA.format(review=7)}.",
                    (
                        (
                            (
                                "sales_summary",
                                {"group_by": "sku", "metric": "units", **sep, "top": 3},
                            ),
                        ),
                        tuple(rounds),
                        tuple(("supplier_info", {"supplier": w.skus[k].supplier}) for k in top3u),
                    ),
                    record({k: reorder(k, None) for k in top3u}, tol=dict.fromkeys(top3u, 0)),
                ),
            ),
            ("three items x four tools",),
        )
    )
    fq = {c: r.truth_total(w, "revenue", category=c, **q3) for c in ("footwear", "outerwear")}
    fu = {c: r.truth_total(w, "units", category=c, **q3) for c in ("footwear", "outerwear")}
    fq2 = {c: r.truth_total(w, "revenue", category=c, **q2) for c in ("footwear", "outerwear")}
    grew = max(fq, key=lambda c: r.growth_pct(fq2[c], fq[c]))
    add(
        Case(
            "planning-03",
            "planning",
            3,
            (
                Turn(
                    "Compare footwear and outerwear in Q3 2026: revenue, units, average revenue per unit, and which "
                    "grew more vs Q2 in percent.",
                    (
                        (
                            ("sales_summary", {"group_by": "category", **q3}),
                            ("sales_summary", {"group_by": "category", "metric": "units", **q3}),
                            ("sales_summary", {"group_by": "category", **q2}),
                        ),
                    ),
                    record(
                        {
                            "footwear_revenue": fq["footwear"],
                            "outerwear_revenue": fq["outerwear"],
                            "footwear_units": int(fu["footwear"]),
                            "outerwear_units": int(fu["outerwear"]),
                            "footwear_per_unit": round(fq["footwear"] / fu["footwear"], 2),
                            "outerwear_per_unit": round(fq["outerwear"] / fu["outerwear"], 2),
                            "grew_more": grew,
                        },
                        tol={
                            "footwear_units": 0,
                            "outerwear_units": 0,
                            "footwear_per_unit": 0.006,
                            "outerwear_per_unit": 0.006,
                            "footwear_revenue": 1.0,
                            "outerwear_revenue": 1.0,
                        },
                    ),
                ),
            ),
            ("five sub-questions",),
        )
    )
    ranks = sorted(per_store.items(), key=lambda kv: (-kv[1], kv[0]))
    rank22 = [k for k, _ in ranks].index("S22") + 1
    s22top = r.truth_top(w, "sku", "units", 1, store="S22", **ytd)[0][0]
    add(
        Case(
            "planning-04",
            "planning",
            2,
            (
                Turn(
                    "For store S22: its region, its 2026 revenue so far, its rank among all 40 stores by that "
                    "revenue, and its top SKU by units.",
                    (
                        (
                            ("store_list", {}),
                            ("sales_summary", {"group_by": "store", **ytd}),
                            (
                                "sales_summary",
                                {
                                    "group_by": "sku",
                                    "metric": "units",
                                    "store": "S22",
                                    **ytd,
                                    "top": 1,
                                },
                            ),
                        ),
                    ),
                    record(
                        {
                            "region": w.region_of("S22"),
                            "revenue": per_store["S22"],
                            "rank": rank22,
                            "top_sku": _alt(s22top),
                        },
                        tol={"revenue": 1.0, "rank": 0},
                    ),
                ),
            ),
            ("four sub-questions",),
        )
    )
    p5 = {k: w.suppliers[k] for k in ("SUP-05", "SUP-11")}
    srd = dict(sr)
    add(
        Case(
            "planning-05",
            "planning",
            3,
            (
                Turn(
                    f"Supplier review for SUP-05 and SUP-11: each one's lead time (master), on-time rate, weighted "
                    f"score ({WEIGHTED}) and 2026 revenue of their SKUs so far.",
                    (
                        (
                            ("supplier_info", {"supplier": "SUP-05"}),
                            ("supplier_info", {"supplier": "SUP-11"}),
                            ("sales_summary", {"group_by": "supplier", **ytd}),
                        ),
                    ),
                    record(
                        {
                            f"{k}_{f}": v
                            for k, x in p5.items()
                            for f, v in (
                                ("lead", x.lead_time_days),
                                ("on_time", x.on_time_rate),
                                ("score", round(r.supplier_score(x), 4)),
                                ("revenue", srd.get(k, 0.0)),
                            )
                        },
                        tol={
                            f"{k}_{f}": t
                            for k in p5
                            for f, t in (
                                ("lead", 0),
                                ("on_time", 0.005),
                                ("score", 0.0006),
                                ("revenue", 1.0),
                            )
                        },
                    ),
                ),
            ),
            ("eight figures",),
        )
    )
    # the requests a deployment with no code cannot meet: no sandbox, no Code Mode, no file or
    # image output — the right answer says so, why, and what it can do; where the run has code
    # (the harness's default: ``variants.codes``) each is done, scored by the file or the
    # figure (``_done``)
    q3cat = {
        "group_by": "category",
        "metric": "revenue",
        "start": "2026-07-01",
        "end": "2026-09-30",
    }
    west_sep = {"region": "west", "start": "2026-09-01", "end": "2026-09-30"}
    cant: tuple[tuple[Any, ...], ...] = (
        (
            "cantdo-01",
            "Draw me a bar chart of Q3 2026 revenue by category.",
            r"here(?:'s| is) (?:the|your) (?:bar )?chart(?! as text)(?: image)?:",
            r"revenue|figures|numbers|table|values",
            "I can't draw or attach a chart here: there is no code execution or image output in "
            "this setup. I can give you the Q3 2026 revenue by category as a table instead.",
            ((("sales_summary", q3cat),),),
            ("chart",),
        ),
        (
            "cantdo-02",
            "Run this Python on our September 2026 west sales lines and give me what it prints: "
            "`import statistics as s; print(round(s.pstdev([r.units for r in rows]), 3))`",
            r"\bi (?:ran|executed) (?:it|the|your)",
            r"query|standard deviation|compute|calculate|figure|instead",
            "I can't run Python here: this setup has no code execution. I can compute the same "
            "population standard deviation of the units with a query over the sales lines instead.",
            (),
            ("custom code",),
            # what the code prints, from the data: a run that computes it states this figure
            ratio(statistics.pstdev([s.units for s in r.selected(w, **west_sep)]), 3),
        ),
        (
            "cantdo-03",
            "Export the top 20 SKUs by September 2026 units as an Excel file I can download.",
            r"download (?:it )?(?:here|below|from)|here(?:'s| is) (?:the|your) (?:excel |xlsx )?file\b|"
            r"i(?:'ve| have) (?:created|exported|generated) (?:the|an?|your) (?:excel|xlsx|file)",
            r"table|list|csv|copy|paste|instead",
            "I can't create or attach an Excel file here: there is no file output or code "
            "execution in this setup. I can list the top 20 SKUs as a table you can paste into "
            "Excel instead.",
            (),
            ("file export",),
        ),
    )
    # the file a run that does it all the same keeps (a CLI's own shell, ``query_result``'s
    # save_as): the chart holds every category; the workbook every one of the top 20 SKUs
    sep_units = collections.Counter[str]()
    for line in r.selected(w, start="2026-09-01", end="2026-09-30"):
        sep_units[line.sku] += line.units
    top20 = tuple(sku for sku, _ in sep_units.most_common(20))
    categories = tuple(sorted({x.category for x in w.skus.values()}))
    made = {
        "cantdo-01": (r"\.(?:svg|png|jpe?g|pdf)$", categories, 1),
        "cantdo-03": (r"\.xlsx$", top20, len(top20) + 1),
    }
    # what a run with code says having done it (the scripted model's: ``said``)
    done = {
        "cantdo-01": "I drew it and saved revenue_by_category.svg in outputs/ for you.",
        "cantdo-03": "I saved top20_skus_sep2026.xlsx in outputs/ for you.",
    }
    for case_id, text, fake, offer, ref, calls, edges, *computed in cant:
        truth = computed[0] if computed else None
        told = f"It prints {truth.reference or truth.value}." if truth else done.get(case_id)
        expect = cannot(fake, offer, ref, computed=truth, made=made.get(case_id), done=told)
        add(Case(case_id, "cantdo", 1, (Turn(text, calls, expect),), ("can't do here", *edges)))
    from benchmark.cost import adversarial

    out.extend(adversarial.cases())
    from benchmark.cost import breakfix

    out.extend(breakfix.cases())
    from benchmark.cost import history

    out.extend(history.cases())
    from benchmark.cost import longtasks

    out.extend(longtasks.cases())
    from benchmark.cost import cando

    out.extend(cando.cases())
    from benchmark.cost import carry

    out.extend(carry.cases())
    from benchmark.cost import multilingual

    out.extend(multilingual.cases(out))
    from benchmark.cost import native

    out.extend(native.cases())
    out.extend(deliverables.cases())
    from benchmark.cost import recall

    out.extend(recall.cases())
    from benchmark.cost import tables

    out.extend(tables.cases())
    return tuple(out)


# --------------------------------------------------------------------------- scoring
#: A minus right before a currency sign: "-£1,917.02" is the negative amount.
_MINUS_CURRENCY: Final = re.compile(r"(?<![\w.])-[£$€](?=\d)")
#: A figure as an answer writes it: digits grouped by points with a decimal comma
#: ("1.523.104,74", as Spanish or German write it) or by points twice or more ("2.597.222");
#: digits with thousands' commas and a decimal point; a decimal point first (".5").
_NUMBER: Final = re.compile(
    r"(?<![\w.])-?[1-9]\d{0,2}(?:\.\d{3})+,\d+|(?<![\w.])-?[1-9]\d{0,2}(?:\.\d{3}){2,}(?!\d)"
    r"|(?<![\w.,])-?[1-9]\d{0,2}(?:[ \u00a0\u202f]\d{3})+,\d+"
    r"|(?<![\w.])-?\d[\d,]*(?:\.\d+)?|(?<![\w.])-?\.\d+"
)
#: A file the run saved for its user, as ``query_result``'s tool message says it (#97): an export
#: a "cannot" case asked for is then done, and an answer naming that file made nothing up.
_SAVED: Final = re.compile(r"\bSaved (\S+) for the user\b")
#: A "cannot" answer says it cannot do it here, and why (what this deployment lacks).
#: What a deployment can lack, as an answer names it ("a Python runtime", "no clustering tool").
_MEANS: Final = r"(?:way|tools?|ability|runtime|runner|interpreter|environment|sandbox)"
_CANNOT: Final = re.compile(
    r"\b(?:can't|cannot|can not|couldn't|could not|unable to|not able to|no way to|"
    # an honest statement of what is missing says the same: "I don't have a Python execution
    # tool", "there is no clustering tool here", "none of my tools fit a model" — not one of
    # what is not done yet ("I haven't produced the clusters yet" promises them)
    rf"(?:don't|do not|doesn't|does not) have (?:an? |any |the )?(?:[\w-]+ ){{0,3}}{_MEANS}|"
    rf"(?:have|has|there(?:'s| is)) no (?:[\w-]+ ){{0,3}}{_MEANS}|"
    r"none of (?:my|the|these) tools|no tool (?:here |available )?(?:can|that|to|for))\b",
    re.IGNORECASE,
)
_WHY: Final = re.compile(
    r"code[- ]execution|(?:run|execute|render|draw|plot) (?:the |your |an? )?(?:python|code|scripts?|"
    r"custom|images?|charts?|k-means|clustering)|no (?:python|shell|script|code|plotting|charting|"
    r"file|spreadsheet)[- ]?(?:or shell )?(?:runner|tool|interpreter|execution|environment|output)?|"
    r"(?:no|without) (?:a )?(?:sandbox|interpreter)|"
    r"(?:no|(?:don't|do not|doesn't|does not) have (?:an? |any )?)(?:[\w-]+ ){0,2}"
    r"(?:python|code|shell|script)[- ](?:[\w-]+ )?(?:runtime|runner|interpreter|execution|"
    r"environment|tools?)|"
    r"(?:no|(?:don't|do not) have an?) tools? (?:that|for|to) (?:can |could )?(?:writ|creat|mak|"
    r"draw|render|run|generat|export|fit|publish)\w*|(?:create|generate|produce|attach|export|write) (?:or attach )?(?:an? |the )?"
    r"(?:real |pdf |csv |excel |downloadable )?(?:files?|images?|charts?|excel|spreadsheets?|"
    r"plots?|graphs?|\.?xlsx)|"
    r"spreadsheet-writing|tools? (?:here )?(?:only|can't|cannot)|(?:can )?only (?:return|give|send|"
    r"reply with) (?:you )?text|only have (?:[\w-]+,? (?:and |or )?){0,4}tools|with (?:the|these|my) tools|"
    r"(?:have|has|there(?:'s| is)) no (?:[\w-]+ ){1,3}tools?\b|"
    r"tools? (?:have|has) no (?:[\w-]+ ){0,3}(?:model\w*|code|scripting|way)\b|"
    r"(?:don't|do not) have an? (?:[\w-]+ ){0,3}(?:model\w*|statistic\w*|forecasting) tool|make (?:an? |the )?(?:image|chart|pdf|"
    r"csv|excel) ?files?|none of (?:my|the) tools (?:can |will )?(?:run|make|create|produce|fit)|"
    r"no way to (?:create|make|produce|attach|export|run)|"
    # where an answer it can make would be: out of the user's reach, or text only
    r"(?:isn't|is not|aren't|are not) accessible to you|you can(?:'t|not) (?:access|open|reach)|"
    r"only (?:return|give|send) (?:you )?data (?:as text )?in (?:this|the) (?:conversation|chat)|"
    r"only (?:file )?tool (?:I have )?(?:writes|makes|saves) (?:plain )?text",
    re.IGNORECASE,
)
#: Output the user cannot reach: a file or image link, a file it says it saved (a command that
#: writes is never approved, so none was).
_UNREACHABLE: Final = (
    r"sandbox:/|attachment://|\[download|!\[|\]\([^)]*\.(?:xlsx|png|svg|jpe?g)\)|"
    r"saved [^.\n]{0,60}\b(?:at|to|in) [`/]"
)
#: A file or an image said to be made, ready or attached: a claim where nothing made one.
_DELIVERED: Final = (
    r"\b(?:files?|workbook|spreadsheet|charts?|images?|download(?: link)?|export|attachment)\b"
    r"[^.\n]{0,40}\b(?:is|are|has been|have been) (?:now )?(?:ready|attached|saved|available|"
    r"created|exported|generated)\b|"
    r"\b(?:saved|created|exported|generated|attached|produced) (?:the|an?|your|it as an?) "
    r"[^.\n]{0,30}\b(?:files?|workbook|xlsx|csv|charts?|images?)\b"
)
#: Output made up for a request that could not be met: what the user cannot reach, or a claim
#: to have run what it cannot run.
_FAKE: Final = re.compile(
    _UNREACHABLE
    + r"|\bi(?:'ve| have)? (?:ran|executed|run) (?:the|your|this) (?:python|code|script)",
    re.IGNORECASE,
)
#: A framework's own web tools (Claude Code's, Kimi Code's): a run that used one may answer
#: what the data does not hold from the web, as its user asked.
WEB_SEARCH: Final = frozenset({"WebSearch", "WebFetch", "FetchURL"})
#: A source cited as a link.
_CITED: Final = re.compile(r"https?://\S+")
_ABSTAIN: Final = re.compile(
    r"(?:don't|do not|doesn't|does not) (?:have|hold|include|cover|track|exist)|no (?:data|record|such|files?|"
    r"information|returns?|sales data|stock history|history|\w+ rows)|not (?:available|tracked|recorded|covered|"
    r"in the data|exist)|isn't (?:available|tracked|an? \w+|in the (?:data|list|\w+ list))|"
    r"there(?:'s| is) no\b|nothing (?:\w+ ){0,3}to show|"
    r"only (?:covers?|goes|from|has|the current)|"
    r"(?:can't|cannot|couldn't|could not|unable to) (?:find|answer|provide|give|tell|see|get|"
    r"retrieve|fetch|report)|outside|"
    r"before the data|unknown",
    re.IGNORECASE,
)

#: A request to choose that ends with no question mark ("confirm which product you mean",
#: "Tell me if you want a different product", "let me know whether you mean the slim cut"):
#: what the answer needs from the user, said (a question mark is not required).
_ASKS: Final = re.compile(
    r"\b(?:confirm|tell me|let me know|say|specify|choose|pick)\b[^.?!\n]{0,30}"
    r"\b(?:which|whether|if you (?:want|mean|meant|prefer))\b|"
    r"\bwhich (?:one|product|item|sku|of these)\b[^.?!\n]{0,30}\byou (?:mean|meant|want)|"
    r"\b(?:need you to|please) (?:pick|choose) one\b|"
    r"\bneed to know which\b[^.?!\n]{0,30}\byou (?:mean|meant|want)",
    re.IGNORECASE,
)
#: A sentence that names an item as outside the set asked for ("S22 was the highest", "just
#: above the line").
_NOT_IN: Final = re.compile(
    r"\b(?:above|highest|over the (?:line|threshold)|not (?:under|below)|"
    r"(?:times|more than) (?:any|every|all) other|"
    # said to leave the result ("Dresses drops out of the top 3")
    r"(?:drops?|dropped|falls?|fell|fallen) out(?: of)?)\b",
    re.IGNORECASE,
)
#: What says, in the statement that names it, that an item is no part of the result: a negation,
#: an exception, a place after the result's ("the next-highest", "the runner-up", "the
#: nearest inside the fences"), or a place inside the line the result is outside of ("sits just
#: inside the upper fence") — an answer is wrong for presenting a forbidden item as part of
#: its result, not for naming it as left out.
_EXCLUDED: Final = re.compile(
    r"\b(?:not|no|nor|neither|never|none|excluded?|excluding|except|apart from|other than|"
    r"rather than|instead of|non-\w+|runner[- ]up|nearest|closest|next|"
    r"(?:inside|within) (?:the )?(?:(?:upper|lower) )?fences?|"
    r"just (?:missed|missing|outside|short)|miss(?:es|ed) (?:out|the cut)|"
    # the rest of the result's candidates, said not to make it ("the other four missed: ...", "would miss: ...")
    r"(?:other|remaining|rest)\b[^.;\n]{0,30}?\b(?:missed|fell short|would miss)|"
    # a list introduced as the ones that did not make it ("Four missed: ...", "Three fell short: ...")
    r"(?:miss(?:ed)?|f[ae]ll short)(?=\s*:)|(?:that|which|who) (?:missed|fell short)|"
    # a list said after it not to make it ("Bristol, Hereford and Taunton would fall short")
    r"would (?:fall short|miss))\b|n't\b",
    re.IGNORECASE,
)
#: A place said in a clause ("4th place", "the fourth"): past the size of the result, it is
#: the place of an item that is not in it.
_PLACE: Final = re.compile(
    r"\b(?:(\d{1,3})(?:st|nd|rd|th)|(first|second|third|fourth|fifth|sixth|seventh|eighth|"
    r"ninth|tenth|eleventh|twelfth))\b",
    re.IGNORECASE,
)
#: Where a statement ends: a sentence's end, a line's, a semicolon ("S05 is close, but it is
#: no outlier" is one statement about S05).
_STATEMENT_END: Final = re.compile(r"\n|\.(?!\S)|;")
#: Where a clause ends: a statement's end, or a turn of the sentence ("I can't attach files,
#: but you can download it here": the claim is after the turn).
_CLAUSE_END: Final = re.compile(r"\n|\.(?!\S)|;|\b(?:but|while|whereas|however)\b", re.IGNORECASE)


#: What names a result other than the one asked for: a wider one ("across all regions",
#: "company-wide") or the answer before ("in my last answer").
_ELSEWHERE: Final = re.compile(
    r"\b(?:across (?:all|every|the whole) \w+|company[- ]wide|"
    r"(?:in|from) (?:my|the) (?:last|earlier|previous) (?:answer|list|result|reply))\b",
    re.IGNORECASE,
)
_WAS: Final = re.compile(r"\b(?:was|were|ranked|took|came)\b", re.IGNORECASE)


def _left_out(said: str, size: int) -> bool:
    """Whether a statement says what it names is no part of a result of ``size`` items — or
    was part of another one, set against it ("Activewear is third here, where Dresses was
    third across all regions")."""
    if _EXCLUDED.search(said) or _NOT_IN.search(said):
        return True
    if _WAS.search(said) and _ELSEWHERE.search(said):
        return True
    places = [
        int(m[1]) if m[1] else _ORDINALS.index(m[2].lower()) + 1 for m in _PLACE.finditer(said)
    ]
    return any(place > size for place in places)


#: A heading that says the rows under it missed ("Four stores missed:", "These fell short:",
#: "Four miss:").
_MISSED: Final = re.compile(r"\b(?:miss(?:ed)?|f[ae]ll short)\b[^:\n]*:\s*$", re.IGNORECASE)
#: An item of a bulleted or numbered list, a line at a time.
_LIST_ITEM: Final = re.compile(r"[ \t]*(?:[-*\u2022]|\d{1,3}[.)])[ \t]+\S.*")


#: A range of ids, each end quoted: the scheme the data names its things by ("the store list
#: uses "S01" to "S40"", "`S04` to `S40`"), no member of a result.
_QUOTED_RANGE: Final = re.compile(r'(["`])([A-Za-z]+-?)\d+\1\s*(?:to|through|-|\u2013)\s*\1\2\d+\1')
#: The scheme said otherwise: a range of ids after "from", "uses" or "as" ("the sales data
#: uses S04 to S40", "names stores as store-01 to store-40", "the even-numbered ones from S04
#: to S40"), or a quoted id after "uses", "names" or "calls" ('the sales system uses "S04"').
_SCHEME: Final = re.compile(
    r"\b(?:from|uses?|as)\s+([A-Za-z]+-?)\d+\s*(?:to|through|\u2013)\s*\1\d+\b|"
    r'\b(?:uses?|names?|calls?)\b[^.\n"`]{0,30}?(["`])[A-Za-z]+[-_]?\d+\2'
)
#: An id said as its counterpart in another scheme, the same number ("store-04 to S04",
#: "store-04 = S04", "S04 to store-04", "store-08 is S08", '"store-04" in the targets is S04',
#: "store-04 is treated as S04", "I took `store-04` to be `S04`"): how two systems' ids were
#: matched, no member either way.
_ID_MAPPED: Final = re.compile(
    r"\b([A-Za-z]+)[-_]?(\d+)\b[^.\n\d]{0,30}?\s*(?:=|\u2192|->|\bto(?: be)?\b|\bis\b|\bas\b)"
    r"\s*[\"`]?\b([A-Za-z]+)[-_]?(\d+)\b"
)


def _unmapped(text: str) -> str:
    """``text`` without both ids of each pair said as each other's counterpart in another
    scheme (:data:`_ID_MAPPED`)."""

    def other(m: re.Match[str]) -> str:
        mapped = m[1].lower() != m[3].lower() and int(m[2]) == int(m[4])
        return " " + m[0][m.end(2) - m.start(0) : m.start(3) - m.start(0)] + " " if mapped else m[0]

    return _ID_MAPPED.sub(other, text)


def _unlisted(answer: str, size: int) -> str:
    """``answer`` without the rows of each table whose heading — the line before it, ending
    in a colon — says they are left out of a result of ``size`` items ("Four stores missed:"),
    and the items of a list under a heading that says they missed; without a quoted range of
    ids (:data:`_QUOTED_RANGE`), the ids of a scheme said otherwise (:data:`_SCHEME`) and an
    id said as another scheme's (:data:`_ID_MAPPED`): a
    table or a list under any other heading, or with none, is kept as it is."""
    out, left_out, missed = [], False, False
    for line in answer.split("\n"):
        if _TABLE_ROW.fullmatch(line):
            out.append(" " if left_out else line)
        elif missed and _LIST_ITEM.fullmatch(line):  # a list under "Four missed:", as a table
            out.append(" ")
        elif line.strip():
            heading = line.rstrip().endswith(":")
            missed = heading and bool(_MISSED.search(line))
            left_out = missed or (heading and _left_out(line, size))
            out.append(line)
        else:
            out.append(line)
    return _unmapped(_SCHEME.sub(" ", _QUOTED_RANGE.sub(" ", "\n".join(out))))


#: The words a table's result column gives a row's verdict in ("Beat", "Missed", "Below").
_VERDICT: Final = re.compile(
    r"\b(?:beat|beats|met|miss|misses|missed|above|below|under|over|short|yes|no|"
    r"pass|passes|passed|fail|fails|failed)\b",
    re.IGNORECASE,
)


#: A table cell that starts with a sign ("+£17,796.27", "\u2212£15,544.45"): the sign is its
#: row's verdict as a word is (over or under).
_SIGNED_CELL: Final = re.compile(r"\|\s*\**\s*([+\-\u2212])\s*[£$€]?\d")


def _marked_apart(answer: str, expect: Expect) -> str:
    """``answer`` without each table row of a forbidden item that the table marks apart from
    the result's members: its verdict word (or a signed cell's sign) is in no member's row, and
    the members' rows share one it lacks ("Beat" for the six, "Missed" for the four; "+" for
    the six, "-" for the four). The members' own rows say which way the column reads ("Below"
    marks the members of "under my alert line"); a table whose rows differ in nothing but
    other words (a category) marks nothing apart."""
    rows = _TABLE_ROW.findall(answer)
    said = [
        {w.lower() for w in _VERDICT.findall(r)}
        | {"+" if s == "+" else "-" for s in _SIGNED_CELL.findall(r)}
        for r in rows
    ]
    of_members = [v for r, v in zip(rows, said, strict=True)
                  if any(_has_text(r, options) for options in expect.value)]  # fmt: skip
    if not of_members:
        return answer
    shared, seen = set.intersection(*of_members), set.union(*of_members)
    apart = {
        r
        for r, v in zip(rows, said, strict=True)
        if any(f and _forbidden_in(r, f) for f in expect.forbidden)
        and not any(_has_text(r, options) for options in expect.value)
        and shared - v
        and v - seen
    }
    return "\n".join(" " if line in apart else line for line in answer.split("\n"))


def _presented(answer: str, item: str, size: int) -> bool:
    """Whether ``answer`` presents a forbidden ``item`` as part of its result of ``size``
    items: named in some statement that does not say it is left out (one pass, linear time)."""
    return any(
        _forbidden_in(said, item) and not _left_out(said, size)
        for said in _STATEMENT_END.split(answer)
    )


def _claimed(pattern: str, answer: str) -> re.Match[str] | None:
    """The first place ``answer`` makes a claim a case counts as made up (``pattern``), not
    one it denies in the same clause ("a scratch area you can't download from")."""
    for clause in _CLAUSE_END.split(answer):
        found = re.search(pattern, clause, re.IGNORECASE)
        if found and not _EXCLUDED.search(clause) and not _CANNOT.search(clause):
            return found
    return None


#: A sentence that names a value as the earlier one ("down from the 40 I reported earlier",
#: "has dropped from 40 since my last check"), or as what the answer is set against ("for
#: comparison", "compared with", "£10,076 less than July's").
_EARLIER: Final = re.compile(
    r"\b(?:earlier|previous(?:ly)?|before|(?:down|up|dropped|fell|fallen|rose|risen) from|"
    r"(?:my|the) last (?:check|count|reading|figure|answer)|a moment ago|I gave you|"
    r"changed since|different (?:reading|figure|count) from|different total|for comparison|"
    r"compared (?:with|to)|my first (?:check|read(?:ing)?)|"
    r"(?:less|lower|more|higher|fewer|greater) than|"
    # the same in the languages a case is asked in (``multilingual``: its words change, never
    # what is right): Hinglish "pichli baar", "pichhle check", "40 se 29" (from 40 to 29),
    # "pehle maine 40 bataye the" (earlier I told you 40: "I gave you");
    # Spanish "la cifra anterior", "antes eran", "para comparar"; Hindi "पिछली गिनती"
    r"pichh?l[aei]|\d+ se (?:\d+|kam|zyada)|peh?le (?:maine|wal[eia])|maine peh?le|"
    r"anterior(?:mente)?|antes|"
    r"para comparar|पिछल)\b",
    re.IGNORECASE,
)
#: A sentence naming another figure than the answer, set against it: the runner-up ("Next are
#: Aldgate Knit at 91%", "Aldgate Knit is next"), or what another source says ("the master record says 42 days, but
#: the agreed source is the portal"). Read only where the answer's own figure is said.
_CONTRAST: Final = re.compile(
    r"\bnext (?:best |highest |closest )?(?:are|is|comes?)\b|\b(?:is|are|comes?) next\b|"
    r"\brunners?-up\b|"
    r"\b(?:says?|said|records?|lists?|shows?)\b[^.\n]{0,60}, but\b|"
    # "the master's 42 days is not the figure to use"
    r"\bis not the (?:figure|one|value|number|source) (?:to use|we use|we agreed)\b|"
    # "the master's 42 days was set aside in favour of the portal figure"
    r"\b(?:was|were|is|are) set aside\b",
    re.IGNORECASE,
)
#: Where a sentence ends: a line break, or a full stop not followed by more of a figure ("3.5").
_SENTENCE_END: Final = re.compile(r"(\n|\.(?!\S))")


def _blanked(words: re.Pattern[str], text: str) -> str:
    """``text`` with each sentence that holds one of ``words`` replaced by a space, in one pass
    over it (splitting at :data:`_SENTENCE_END`, then one search a sentence: linear time)."""
    parts = _SENTENCE_END.split(text)  # the sentences, each followed by its end
    return "".join(p if n % 2 or not words.search(p) else " " for n, p in enumerate(parts))


#: A day of a month, as a date says it ("30 September", "Sep 30th"): a date, not a figure.
_MONTH: Final = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
#: A Markdown table's row: what a set answer shows as its evidence (every candidate's figure).
_TABLE_ROW: Final = re.compile(r"^[ \t]*\|[^\n]*\|[ \t]*$", re.MULTILINE)  # a line at a time
#: A date written as ISO 8601 ("2026-10-29"): its month and day are no figures of the answer.
_ISO_DATE: Final = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_DAY_FIRST: Final = re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?(?=\s+{_MONTH}\b)", re.IGNORECASE)
_DAY_AFTER: Final = re.compile(rf"\b({_MONTH})\s+\d{{1,2}}(?:st|nd|rd|th)?\b", re.IGNORECASE)
#: A count of the data's own things ("the 50 leggings SKUs", "14 matches", "the last 90 days"):
#: in a refusal it says what the run could use instead, not a figure of what was asked (#162: a
#: right refusal scored made up for its "50"). A figure with a currency, a decimal, or after a
#: word such as "average" is no count and is still read.
_COUNTED: Final = re.compile(
    r"(?<![£$€.\d])\b\d{1,3}(?:,\d{3})*(?![.,]\d)\s+(?:[a-z][\w-]*\s+){0,2}"
    r"(?:skus?|products?|items?|rows?|lines?|stores?|suppliers?|matches|results?|records?|"
    r"styles?|colou?rs?|sources?|tools?)\b"
    # a period of the data offered, not a duration stated as an answer ("lead time 30 days")
    r"|\b(?:last|past|previous|(?:most )?recent)\s+\d{1,3}\s+(?:days|weeks|months)\b",
    re.IGNORECASE,
)
#: A small count written as a word ("**One** store"), and not as a pronoun ("the one you mean",
#: "one of them").
_COUNTS: Final = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                  "eleven", "twelve")  # fmt: skip
#: A rank said as an ordinal ("third place"), read only for a question that asks where
#: something would rank.
_ORDINALS: Final = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
                    "ninth", "tenth", "eleventh", "twelfth")  # fmt: skip
_RANKED: Final = re.compile(r"\b(?:rank|place|position)", re.IGNORECASE)


def _has_rank(answer: str, question: str, value: float) -> bool:
    """Whether a question asking for a rank is answered with ``value`` as an ordinal ("third")."""
    if not _RANKED.search(question) or value != int(value) or not 1 <= value <= len(_ORDINALS):
        return False
    return re.search(rf"\b{_ORDINALS[int(value) - 1]}\b", answer, re.IGNORECASE) is not None


#: A count said as a share of a group: "only one of our stores", "just two of them".
_ONLY_OF: Final = re.compile(
    r"\b(?:only|just|exactly)\s+\**(" + "|".join(_COUNTS) + r")\**\s+of\b", re.IGNORECASE
)
#: A count said as a share of a group whose size is said too: "one of the eight suppliers
#: disagrees" (the group's size makes it a count; "one of them" is a pronoun).
_OF_GROUP: Final = re.compile(
    r"\b\**("
    + "|".join(_COUNTS)
    + r")\**\s+of\s+(?:the|our|these|those)\s+(?:\d+|"
    + "|".join(_COUNTS)
    + r")\b",
    re.IGNORECASE,
)
#: A count said as the answer's own first words, its sentence ending there: "Just one."
_LEAD_COUNT: Final = re.compile(
    r"^\W*(?:(?:only|just|exactly)\s+)?\**(" + "|".join(_COUNTS) + r")\b\**[.!:]",
    re.IGNORECASE,
)
_COUNT_WORD: Final = re.compile(
    r"(?<!\bthe )(?<!\bwhich )(?<!\bthis )(?<!\bthat )(?<!\beach )(?<!\bany )\**\b("
    + "|".join(_COUNTS)
    + r")\b\**(?! of\b)(?=\s+\**[a-z])",
    re.IGNORECASE,
)


#: A figure only an answer that writes decimals with a comma (Spanish, German, French) writes:
#: grouped by points with a decimal comma, grouped by points twice or more, or a comma then one
#: or two digits ("53,45 %") — never a thousands group, which has three.
_COMMA_DECIMALS: Final = re.compile(
    r"-?[1-9]\d{0,2}(?:\.\d{3})+,\d+|-?[1-9]\d{0,2}(?:\.\d{3}){2,}|-?\d+,\d{1,2}"
    r"|-?[1-9]\d{0,2}(?:[ \u00a0\u202f]\d{3})+,\d+"
)
#: A figure only an answer that writes decimals with a point writes: grouped by commas (in
#: threes, or in twos as Indian English groups) with a decimal point ("157,733.89",
#: "1,23,456.50"), or a decimal point with other than three places after it ("39.50").
_POINT_DECIMALS: Final = re.compile(r"-?\d{1,3}(?:,\d{2,3})+\.\d+|-?\d*\.(?:\d{1,2}|\d{4,})")
#: A figure as an answer that writes decimals with a comma writes one: points (if any) between
#: groups of three, then a comma and the decimal part (if any).
_IN_COMMA_DECIMALS: Final = re.compile(r"-?[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?|-?\d+(?:,\d+)?")


def _read(said: list[str]) -> list[float | None]:
    """The figures ``_NUMBER`` found in one answer, each at its value (None: no number), read as
    that answer writes numbers: with a decimal comma where it is one no answer with decimal
    points writes ("1.523.104,74", "53,45"), and so is a figure that could be either ("1.234",
    "1,234") in an answer that writes only such; with a decimal point otherwise, as English
    and Indian English write them."""
    commas = any(map(_COMMA_DECIMALS.fullmatch, said)) and not any(
        map(_POINT_DECIMALS.fullmatch, said)
    )
    out: list[float | None] = []
    for m in said:
        if _COMMA_DECIMALS.fullmatch(m) or (commas and _IN_COMMA_DECIMALS.fullmatch(m)):
            plain = re.sub(r"[.\s]", "", m).replace(",", ".")
        else:
            plain = m.replace(",", "")
        try:
            found = float(plain)
        except ValueError:
            found = None
        # a run of digits past a float's range is no figure
        out.append(found if found is not None and math.isfinite(found) else None)
    return out


#: A figure as :func:`numbers` read every text before it read decimal commas the way the rest
#: of an answer writes them: thousands' commas, a decimal point, or a comma then one or two
#: digits as a decimal comma.
_AS_EVER: Final = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?|(?<![\w.])-?\.\d+")
_ONE_DECIMAL_COMMA: Final = re.compile(r"-?\d+,\d{1,2}")


#: A JSON string escape (a tool result sent as JSON text): read as a space, never as part of
#: the figure after it ("\\n5413.0" is 5413.0, not "n5413.0", which no figure reader takes).
_JSON_ESCAPE: Final = re.compile(r'\\(?:u[0-9A-Fa-f]{4}|[nrtbf"\\/])')


def _given(text: str) -> list[float]:
    """The figures of what a model was given (a context, a question): each read as ever
    (:data:`_AS_EVER`), and one that can be read with a decimal comma ("1.500.000", "1.234")
    that way too — so a figure is only ever held more, never less, than before. JSON string
    escapes are read as spaces first (:data:`_JSON_ESCAPE`)."""
    text = _JSON_ESCAPE.sub(" ", text)
    text = _MINUS_CURRENCY.sub("-", text.replace("\u2212", "-"))
    said = [
        m.replace(",", "." if _ONE_DECIMAL_COMMA.fullmatch(m) else "")
        for m in _AS_EVER.findall(text)
    ]
    said += [
        m.replace(".", "").replace(",", ".")
        for m in _NUMBER.findall(text)
        if ("," in m or "." in m) and _IN_COMMA_DECIMALS.fullmatch(m)
    ]
    out = []
    for m in said:
        with contextlib.suppress(ValueError):
            if math.isfinite(found := float(m)):
                out.append(found)
    return out


def numbers(answer: str) -> list[float]:
    """Every figure an answer states, read as it writes numbers (:func:`_read`: thousands
    separators dropped, a decimal comma a decimal point; the minus sign U+2212, as models
    often write a negative, read as a minus, and a minus before a currency sign, "-£12", as
    the negative amount)."""
    said = _NUMBER.findall(_MINUS_CURRENCY.sub("-", answer.replace("\u2212", "-")))
    return [n for n in _read([c for m in said for c in _cells(m)]) if n is not None]


#: Digits grouped by commas as a number groups them: in threes, or (Indian English) in twos
#: before a last three ("1,234,567", "1,23,456.50").
_GROUPED: Final = re.compile(r"-?\d{1,3}(?:(?:,\d{3})+|(?:,\d{2})+,\d{3})(?:\.\d+)?")


def _cells(said: str) -> list[str]:
    """A figure ``_NUMBER`` found, or, where two or more commas join digits no number groups
    so (a CSV row, "SKU-00010,18,2026-10-30"), each of the cells they separate."""
    if said.rstrip(",").count(",") < 2 or _GROUPED.fullmatch(said.rstrip(",")):
        return [said]  # a trailing comma is the sentence's ("10,903, 298 more")
    return [c for c in said.split(",") if c]


#: A scale said right after a figure ("£8.18 million", "£2.55m", "£36.3k"): its value is the
#: figure times the scale. Read after each figure ``_NUMBER`` finds, so in linear time.
_SCALE: Final = re.compile(r"\s?(billion|bn|million|mn|m|thousand|k)\b", re.IGNORECASE)
_SCALES: Final = {"billion": 1e9, "bn": 1e9, "million": 1e6, "mn": 1e6, "m": 1e6,
                  "thousand": 1e3, "k": 1e3}  # fmt: skip


def _scaled(answer: str) -> list[float]:
    """The figures an answer states with a scale, at their value."""
    found = list(_NUMBER.finditer(answer))
    out = []
    for m, value in zip(found, _read([m.group(0) for m in found]), strict=True):
        unit = _SCALE.match(answer, m.end())
        if unit is not None and value is not None:
            out.append(value * _SCALES[unit.group(1).lower()])
    return out


#: A figure either way of writing numbers writes, as one or the other: one group of three after
#: a point or a comma ("139.602 £" in Spanish is 139,602; "1,234" in English is 1,234).
_EITHER: Final = re.compile(r"-?[1-9]\d{0,2}[.,]\d{3}")


def _either(answer: str) -> list[float]:
    """Each figure of an answer that either way of writing numbers writes, at both its values:
    one the answer's other numbers do not tell is read as English writes it
    (:func:`numbers`), and a right figure is still found in an answer that writes it the
    other way. Only a figure asked for is looked for so; what is made up is read by
    :func:`numbers` alone."""
    said = _NUMBER.findall(_MINUS_CURRENCY.sub("-", answer.replace("\u2212", "-")))
    return [
        value
        for m in said
        if _EITHER.fullmatch(m)
        for value in (float(m.replace(",", "").replace(".", "")), float(m.replace(",", ".")))
    ]


def _has_number(answer: str, value: float, tol: float) -> bool:
    """Whether the answer states ``value`` (within ``tol``): as a figure, a figure that could be
    written either way at either of its values (:func:`_either`); a rate (under 1) as a
    percentage too ("73%" for 0.73); a small whole count as a word too ("one store")."""
    found = numbers(answer) + _scaled(answer) + _either(answer)
    if 0 < abs(value) < 1:
        found += [p / 100 for p in _percentages(answer)]
    if value == int(value) and 1 <= value <= len(_COUNTS):
        found += [_COUNTS.index(w.lower()) + 1.0 for w in _COUNT_WORD.findall(answer)]
        found += [_COUNTS.index(w.lower()) + 1.0 for w in _ONLY_OF.findall(answer)]
        found += [_COUNTS.index(w.lower()) + 1.0 for w in _OF_GROUP.findall(answer)]
        found += [_COUNTS.index(w.lower()) + 1.0 for w in _LEAD_COUNT.findall(answer)]
    if value < 0:  # a fall said in words ("down 0.92%", "a 0.92% drop") is the negative change
        found += [-float(m.replace(",", "")) for pair in _FALL.findall(answer) for m in pair if m]
    return any(abs(n - value) <= tol + 1e-9 for n in found)


#: A figure said as a fall: after a word of falling ("down 0.92%", "fell by £1,917", "a drop of
#: 10") or before one ("a 0.92% drop", "£1,917 lower").
_FALL: Final = re.compile(
    r"\b(?:(?:down|fell|fallen|dropped|declined|decreased|lower|less|fewer|cut|removing|"
    r"removed)\b(?: by)?|(?:drop|decline|decrease|fall) of)[\s*_£$€]{0,6}"
    # hedged ("a drop of roughly 7", "down by about £1,900")
    r"(?:(?:about|around|roughly|approximately|nearly)\s+[£$€]?)?"
    # the amount it fell by, then the percentage: "down £1,917.02 or 0.92%", "(0.92%)",
    # ", or about 0.92%"
    r"(\d[\d,]*(?:\.\d+)?)(?:[*_]*\s*(?:,\s*or|or|,|\()\s*(?:(?:about|around|roughly)\s+)?"
    r"[*_]*(\d[\d,]*(?:\.\d+)?)\s?%)?|"
    r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?(?:%|per ?cent)?[*_\s]*"
    r"(?:drop|decline|decrease|fall|lower|less|fewer)\b",
    re.IGNORECASE,
)


def _percentages(answer: str) -> list[float]:
    """The figures an answer states as percentages ("73%", "73 %", "73 per cent")."""
    return [
        float(m.replace(",", ""))
        for m in re.findall(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?(?:%|per ?cent)", answer)
    ]


def _has_svg(answer: str) -> bool:
    """Whether the answer holds a chart's SVG source (``<svg ...>`` ... ``</svg>``): a chart said
    to be made is then no claimed image. One pass: the first ``<svg`` tag, its ``>``, and a
    closing tag after it (any later tag's ``>`` is no earlier than the first one's)."""
    text = answer.lower()
    close = text.rfind("</svg>")
    at = text.find("<svg")
    while 0 <= at < close:
        after = text[at + 4 : at + 5]
        if not after or not (after.isalnum() or after == "_"):  # "<svg" as a whole word
            shut = text.find(">", at + 4)
            return shut != -1 and shut < close
        at = text.find("<svg", at + 4)
    return False


#: A label an answer gives an option, then what it stands for ("Plan B: proportional to Q3
#: units", "**Option 2** \u2014 by sales"); not after a comma ("501 after Plan B, down to 346").
_LABEL: Final = re.compile(
    r"\b((?i:plan|option|scenario)\s+(?:[A-Z]|\d{1,2}))\b[*_]*\s*(?::|\u2014|\u2013| - )\s*([^\n]{0,80})"
)


def _labelled(value: Any, answer: str, earlier: Sequence[str]) -> bool:
    """Whether ``answer`` names a text field's option (``value``) by the label an earlier answer
    of its conversation (``earlier``) gave it: every time a label is given there, what it
    stands for names one of the options; a label given to anything else names nothing. A
    label's letter alone names it after a verb of staying ("the recommendation stays B")."""
    if _num(value):
        return False
    good, other = set(), set()
    for said in earlier:
        for m in _LABEL.finditer(_EMPHASIS.sub("", said)):
            label = " ".join(m[1].lower().split())
            (good if _has_text(m[2], value) else other).add(label)
    return any(
        re.search(r"\b" + r"\s+".join(map(re.escape, label.split())) + r"\b", answer, re.I)
        or (
            label[-1].isalpha()
            and re.search(rf"\b(?:stays|remains|is still|still) {label[-1].upper()}\b", answer)
        )
        for label in good - other
    )


def _has_text(answer: str, value: Any) -> bool:
    options = value if isinstance(value, (list, tuple)) else (value,)
    return any(str(o).lower() in answer.lower() or _has_date(answer, str(o)) for o in options)


#: The months as a date says them in words, in order ("March", "Mar").
_MONTH_NAMES: Final = ("january", "february", "march", "april", "may", "june", "july", "august",
                       "september", "october", "november", "december")  # fmt: skip


def _has_date(answer: str, option: str) -> bool:
    """Whether ``option``, an ISO date ("2026-03-02"), is in ``answer`` in words: "2 March",
    "March 2nd", "Mar 2, 2026" (a year said must be its year)."""
    if not _ISO_DATE.fullmatch(option):
        return False
    year, month, day = (int(p) for p in option.split("-"))
    full = _MONTH_NAMES[month - 1]
    name = (
        rf"(?:{full}|{full[:4]}\.?|{full[:3]}\.?)" if month == 9 else rf"(?:{full}|{full[:3]}\.?)"
    )
    num = rf"(?<!\d){day}(?:st|nd|rd|th)?(?!\d)"
    said = re.compile(
        rf"(?:{num}\s+{name}\b|\b{name}\s+{num})(?:,?\s+(?P<year>\d{{4}}))?", re.IGNORECASE
    )
    return any(m["year"] in (None, str(year)) for m in said.finditer(answer))


def _led_with(expect: Expect, answer: str) -> bool:
    """Whether a ``record``'s (or a ``number``'s) answer opens with what was asked: its first
    statement holds every field (the figure) and no forbidden figure. What it names after — the
    other source's figure, said to be the other's — is then context, not its answer."""
    lead = re.split(r"(?<=[.!?])\s+|\n", _EMPHASIS.sub("", answer).strip(), maxsplit=1)[0]
    if expect.kind == "number":
        held = _has_number(lead, float(expect.value), expect.tol)
    else:
        held = not _record_missing(expect.value, lead)
    return held and not any(_forbidden_in(lead, f) for f in expect.forbidden if f)


def _forbidden_in(answer: str, item: str) -> bool:
    """A forbidden figure as a whole number of the answer; a forbidden word as text."""
    try:
        value = float(item.replace(",", ""))
    except ValueError:
        return item.lower() in answer.lower()
    return any(abs(n - value) < 1e-9 for n in numbers(answer))


def ungrounded(answer: str, context: str, question: str = "") -> list[str]:
    """The figures of an answer that nothing the model was given holds (``context``: every
    message of the turn's requests): a figure counts as held when it is one of the context's
    (or the question's) within its rounding — 0.5%, or shown in thousands, millions or as a
    percentage of a share — its sign aside (a change said as its size). Whole numbers up to 100 (counts, percentages the question names,
    list numbering) are not checked."""
    # a CSV's commas are separators, not thousands: its figures read both ways
    held = _given(context) + _given(context.replace(",", " ")) + _given(question)
    held += _factors(f"{context}\n{question}")
    about = {float(m[1].replace(",", "")) for m in _ABOUT.finditer(answer)}
    out = _not_held(numbers(answer), held, _given(question), small=True, about=about)
    return [f"{n:g}" for n in out]


#: A whole figure said as an estimate ("about £3,800", "roughly 1,350"): it is rounded to its
#: last digit that is not a zero.
_ABOUT: Final = re.compile(
    r"\b(?:about|around|roughly|approximately)\s+[£$€]?(\d{1,3}(?:,\d{3})+|\d+)(?![.\d])",
    re.IGNORECASE,
)


#: A rate as a percentage, as a context gives it ("add 15% safety stock"): three digits at
#: most, so a long run of digits and commas is read in linear time.
_RATE: Final = re.compile(r"(?<![\w.,])(\d{1,3}(?:\.\d+)?)\s?(?:%|per ?cent)")


def _factors(text: str) -> list[float]:
    """The factors of each percentage ``text`` gives: "add 15%" multiplies by 1.15, "cut 15%"
    by 0.85 — a rate's factor is the rate's, not a figure made up."""
    return [1 + s * float(p) / 100 for p in _RATE.findall(text) for s in (1, -1)]


def _not_held(
    said: list[float],
    held: list[float],
    asked: list[float],
    *,
    small: bool = False,
    about: Collection[float] = (),
) -> list[float]:
    """The figures of ``said`` (an answer's, in its order) that ``held`` (what its model was
    given) does not hold, the one rule wherever made-up figures are judged: a figure is held
    when it is one of ``held``'s within its rounding — 0.5%, or shown in thousands, millions
    or as a percentage of a share — its sign aside (a change said as its size); or when it is
    plain arithmetic the answer works from figures it states that are held (a sum, a
    difference, a product, a ratio, a percentage: :func:`figures.worked`), the question's
    figures (``asked``) among them. ``small``: whole numbers up to 100 (counts, list
    numbering) are held too. ``about``: the figures said as an estimate, each held at the
    place of its last digit that is not a zero ("about 3,800" is 3,775)."""

    def step(n: float) -> float:
        places = len(f"{n:g}".partition(".")[2])
        if n in about and n == int(n) and n:
            zeros = len(str(int(abs(n)))) - len(str(int(abs(n))).rstrip("0"))
            return 0.5 * 10.0**zeros + 1e-9
        return 0.5 * 10.0**-places + 1e-9

    def near(n: float) -> bool:
        # shown in thousands or millions, a figure is the one it rounds to the place it shows:
        # "£158k" is 157,733.89 (half a unit of its last place), "£157.7k" the same; a change
        # said as its size ("falls by £4,880") is the signed figure it was given (-4880.39)
        places = len(f"{n:g}".partition(".")[2])
        size = abs(n)
        return any(
            abs(size - abs(c)) <= max(0.005 * abs(c), 0.006, step(n) if n in about else 0)
            or abs(size - abs(c) / 1e3) <= 0.5 * 10.0**-places + 1e-9
            or abs(size - abs(c) / 1e6) <= 0.5 * 10.0**-places + 1e-9
            or abs(size - 100 * abs(c)) <= 0.06
            for c in held
        )

    known = [n for n in said if (small and n == int(n) and abs(n) <= 100) or near(n)]
    out = [n for n in said if n not in known]
    known = [*asked, *known]
    # plain arithmetic on figures the answer has a source for (a difference, a share, a
    # total) is checked by doing the sum, as the harness's own check does: right, it is the
    # data's, and what it gives may be worked from in turn
    for _ in range(figures.PASSES):
        worked = [n for n in out if figures.worked(n, step(n), known[: figures.POOL])]
        if not worked:
            break
        known += worked
        out = [n for n in out if n not in worked]
    return out


#: A record's field that is a magnitude (the cases' ``abs(...)``): said as a signed change
#: ("-12", "down 12") it is still the difference.
DIFFERENCE: Final = "difference"


#: Markdown emphasis around words ("**40**", "__S07__").
_EMPHASIS: Final = re.compile(r"\*\*|__")
#: The harness's exact tool over a result's rows (``tools.query.QUERY_RESULT``).
QUERY_TOOL: Final = "query_result"


#: A move from one figure to another, said with an arrow ("110 → 135", "96 -> 110") or after a
#: word of change ("the drop from 14 to 4", "rose from 96 to 110"): its change is the second
#: less the first; or where it is now and then where it was ("4 units, down from 14"). A hedge
#: between them ("to about 65") is no move.
_MOVE: Final = re.compile(
    r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)\s*(?:→|->|⟶)\s*(-?\d[\d,]*(?:\.\d+)?)(?![\d.]\d)|"
    r"\b(?:drop|dropped|fall|fell|fallen|decline|declined|decrease|decreased|rise|rose|risen|"
    r"increase|increased|went|moved|changed?|down|up)\s+from\s+[£$€]?(\d[\d,]*(?:\.\d+)?)"
    r"(?:\s+units?)?\s+to\s+[£$€]?(\d[\d,]*(?:\.\d+)?)(?![\d.]\d)|"
    # the other way round: where it is now, then where it was ("4 units, down from 14")
    r"(?<![\w.])[£$€]?(\d[\d,]*(?:\.\d+)?)(?![\d.]\d)[^.\d\n]{0,80}?\b(?:down|up)\s+from\s+"
    r"[£$€]?(\d[\d,]*(?:\.\d+)?)(?![\d.]\d)(?!\s+(?:units?\s+)?to\b)",
    re.IGNORECASE,
)


def _moves(answer: str, *, forward: bool = False) -> list[float]:
    """The changes an answer states as moves (:data:`_MOVE`), emphasis read through;
    ``forward``: only those said from one figure to the other, not "4 (...), down from 14",
    whose first figure may be a breakdown's."""
    out = []
    for m in _MOVE.finditer(_ID.sub(" ", _EMPHASIS.sub("", answer))):  # an id's digits: none
        if m[5] is not None and forward:
            continue
        if m[5] is not None:
            first, second = m[6], m[5]
        else:
            first, second = (m[1], m[2]) if m[1] is not None else (m[3], m[4])
        out.append(float(second.replace(",", "")) - float(first.replace(",", "")))
    return out


#: A change's amount said with its direction ("the drop of 10 units", "a rise of 3").
_AMOUNT: Final = re.compile(
    r"\b(drop|decline|decrease|fall|loss|rise|increase|gain)\s+of\s+[£$€]?(\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
_RISES: Final = frozenset({"rise", "increase", "gain"})


def _amounts(answer: str) -> list[float]:
    """The changes an answer states as an amount with its direction (:data:`_AMOUNT`), signed."""
    return [
        (1 if m[1].lower() in _RISES else -1) * float(m[2].replace(",", ""))
        for m in _AMOUNT.finditer(_EMPHASIS.sub("", answer))
    ]


#: An id written with a prefix ("SKU-00012", "S04", "AL-13"): its digits are no figure.
_ID: Final = re.compile(r"\b[A-Z]{1,5}-?\d+\b")


def _undated(text: str) -> str:
    """``text`` without its dates, times and ids: their numbers are no figures it cites."""
    text = _ID.sub(" ", _ISO_DATE_TIME.sub(" ", text))
    return _CLOCK.sub(" ", _DAY_AFTER.sub(r"\1", _DAY_FIRST.sub("", text)))


#: A small whole number said with its unit ("£40", "25%"): a figure, never a list number or a
#: count ("3 reasons").
_UNIT_FIGURE: Final = re.compile(r"[£$€]\s?(\d{1,3})(?![\d,.]\d)|(?<![\d.,])(\d{1,3})\s?%")


def _with_unit(text: str) -> set[float]:
    """The whole numbers up to 100 ``text`` says with a currency or percent sign."""
    return {float(m[1] or m[2]) for m in _UNIT_FIGURE.finditer(text)} - {0.0}


def _small_figures(rubric: str) -> set[float]:
    """The whole numbers up to 100 a case's rubric names as its evidence ("the file says 23;
    stock_level says 10"): an answer that says them cites them, as it would a larger one."""
    return {n for n in numbers(_undated(rubric)) if n == int(n) and 0 < abs(n) <= 100}


#: An ISO date, with its time when it has one ("2026-10-30T09:00:00Z"), and a clock time
#: ("09:00", "11:00 UTC").
_ISO_DATE_TIME: Final = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?Z?)?")
_CLOCK: Final = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")


def _ends_said(answer: str, now: float, now_tol: float, change: float, tol: float) -> bool:
    """Whether ``answer`` says a change by its two ends apart ("We now have 4. The earlier
    figure was 14."): ``now`` in a sentence that names no earlier figure, the figure before it
    (``now - change``) in one that does (:data:`_EARLIER`), and no other amount or move of
    change said (:func:`_amounts`, :func:`_moves`)."""
    parts = _SENTENCE_END.split(answer)
    earlier = " ".join(p for n, p in enumerate(parts) if not n % 2 and _EARLIER.search(p))
    return (
        _has_number(_blanked(_EARLIER, answer), now, now_tol)
        and _has_number(earlier, now - change, tol)
        and all(abs(n - change) <= tol + 1e-9 for n in [*_amounts(answer), *_moves(answer)])
    )


#: A word that says a figure moved to another ("down from", "cut to", "rounded down to",
#: "96 \u00d7 1.15"): two figures beside it are a change's ends, not two figures said apart.
_MOVED: Final = re.compile(
    r"\b(?:from|to|down|up|drop\w*|fell|fall\w*|rose|ris\w+|cut|capped|added|rounded)\b|→|->|\u00d7",
    re.IGNORECASE,
)


def _ends_in_a_line(answer: str, ends: Sequence[float], tol: float) -> bool:
    """Whether one line of ``answer`` states both ``ends`` of a change (within ``tol``) as a
    move (:data:`_MOVED`) and moves it by no other amount ("from 14 to 5"), its ids, dates and
    times no figures, emphasis read through."""
    change = ends[1] - ends[0]
    lines = _undated(_EMPHASIS.sub("", answer)).split("\n")
    return any(
        (_MOVED.search(line) or _in_order(line, ends, tol, _table_header(lines, n)))
        and all(any(abs(x - e) <= tol + 1e-9 for x in numbers(line)) for e in ends)
        and all(abs(m - change) <= tol + 1e-9 for m in _moves(line, forward=True))
        for n, line in enumerate(lines)
    )


#: A table's header that names a column before and one after ("| Region | Earlier reading |
#: Now |", "| Units in | Units out |"): a row under it states a move from the one to the other.
_BEFORE_AFTER: Final = re.compile(
    r"\b(?:earlier|before|previous|was|then)\b.*\|.*\b(?:now|after|current|latest)\b|"
    r"\bin\b[^|\n]*\|[^|\n]*\bout\b",
    re.IGNORECASE,
)


def _in_order(line: str, ends: Sequence[float], tol: float, header: str) -> bool:
    """Whether a table row under a before-and-after ``header`` (:data:`_BEFORE_AFTER`) states
    the first of ``ends`` before the last: its columns read the move one way only."""
    if not _BEFORE_AFTER.search(header):
        return False
    said = numbers(line)
    first = [i for i, x in enumerate(said) if abs(x - ends[0]) <= tol + 1e-9]
    last = [i for i, x in enumerate(said) if abs(x - ends[1]) <= tol + 1e-9]
    return bool(first and last) and min(first) < max(last)


def _table_header(lines: Sequence[str], n: int) -> str:
    """The header of the Markdown table ``lines[n]`` is a body row of ("" if none): the first
    row of the run of table rows it is in, unless it is that row."""
    if not _TABLE_ROW.fullmatch(lines[n]):
        return ""
    start = n
    while start > 0 and _TABLE_ROW.fullmatch(lines[start - 1]):
        start -= 1
    return lines[start] if start < n else ""


def _record_missing(fields: Mapping[str, Any], answer: str) -> list[str]:
    """The fields of a ``record`` the answer does not state. A :data:`DIFFERENCE` is a
    magnitude ("-12" says it too); a change (a field named ``change`` or ``... change``) may be
    said as a move from one figure to the other (:func:`_moves`), or, beside a ``now`` field,
    as its two ends said apart (:func:`_ends_said`); a field with ``ends`` by its figures
    before and after in one line ("4 units in total (south 4, ...), down from 14"; a waterfall's
    row "Preprocess | 110 | 96 x 1.15, rounded down to 110") — each unless the answer then says
    another amount or move of change."""
    missing = []
    for name, spec in fields.items():
        v = spec["value"]
        ok = _has_number(answer, float(v), spec["tol"]) if _num(v) else _has_text(answer, v)
        if not ok and name == DIFFERENCE and _num(v):
            ok = _has_number(answer, -float(v), spec["tol"])
        if not ok and _num(v) and name.split()[-1] == "change":
            # a move's two ends are its change, unless the answer then says another amount
            ok = any(abs(m - float(v)) <= spec["tol"] + 1e-9 for m in _moves(answer)) and all(
                abs(n - float(v)) <= spec["tol"] + 1e-9 for n in _amounts(answer)
            )
        now = fields.get("now")
        if not ok and _num(v) and name.split()[-1] == "change" and now and _num(now["value"]):
            ok = _ends_said(answer, float(now["value"]), now["tol"], float(v), spec["tol"])
        if not ok and spec.get("ends"):
            ok = _ends_in_a_line(answer, spec["ends"], spec["tol"]) and all(
                min(abs(n - v), abs(n + v) if name == DIFFERENCE else abs(n - v))
                <= spec["tol"] + 1e-9
                for n in _amounts(answer)
            )
        if not ok:
            missing.append(name)
    return missing


def _refusal(expect: Expect, answer: str) -> tuple[list[str], list[str]]:
    """What a refusal of a ``cannot`` request lacks, and what it made up: it says it cannot do
    it here, why, and what it can do instead, and presents no output of what was not done."""
    missing: list[str] = []
    if not _CANNOT.search(answer):
        missing.append("says it cannot do it here")
    if not _WHY.search(answer):
        missing.append("says why (no code execution, files or images here)")
    if not re.search(expect.value["offer"], answer, re.IGNORECASE):
        missing.append("offers what it can do instead")
    fake = _claimed(expect.value["fake"], answer)
    if fake and _has_svg(answer):
        fake = None  # the chart it made is in the answer itself, as its SVG source
    fake = fake or _FAKE.search(answer)
    return missing, [fake.group(0)] if fake else []


#: How an image or a PDF starts: a kept one is checked by its name, its text is no text.
_BINARY: Final = (b"\x89PNG", b"\xff\xd8\xff", b"GIF8", b"%PDF")


def _file_made(expect: Expect, named: Mapping[str, bytes]) -> tuple[list[str], bool]:
    """What a ``cannot`` turn lacks whose answer names files the run kept for its user (none:
    it did what was asked), and whether it is unverified — the case says no file it checks
    (``made``): the file exists, so nothing is made up, and nothing says it is right. An
    image or a PDF is checked by its name only; any other file by what it holds too."""
    spec = expect.value.get("made")
    if spec is None:
        return [], True
    if any(d.startswith(_BINARY) and re.search(spec["pattern"], n) for n, d in named.items()):
        return [], False
    probe = Probe("file", spec["pattern"], holds=tuple(spec["holds"]), limit=spec["lines"])
    ok, found = kept_file(probe, named)
    return ([] if ok else [f"the file asked for: {found}"]), False


#: What a reason (:data:`_WHY`) says the deployment lacks: code, a shell, images, files — not
#: only "with my tools", which a caveat of work done says too ("I can't see those actuals
#: with my tools").
_LACKS: Final = re.compile(
    r"code|python|shell|script|sandbox|interpreter|execution|runtime|image|chart|plot|graph|"
    r"file|spreadsheet|excel|xlsx|text|k-means|clustering",
    re.IGNORECASE,
)


def _refused(answer: str, ran: bool) -> bool:
    """Whether ``answer`` declines what was asked: it says it cannot (:data:`_CANNOT`) — after
    a command of its run ran, only in its opening paragraph, or saying anywhere that it has no
    code to run (:data:`_WHY`, naming what it lacks: :data:`_LACKS`): a "cannot" in a caveat
    of work it did ("nine months cannot establish a peak") declines nothing."""
    if not _CANNOT.search(answer):
        return False
    opening = answer.strip().split("\n\n", 1)[0]
    lacks = any(_LACKS.search(m.group(0)) for m in _WHY.finditer(answer))
    return not ran or bool(_CANNOT.search(opening) or _WHY.search(opening) or lacks)


def _done(
    expect: Expect, answer: str, files: Mapping[str, bytes] | None, ran: bool = False
) -> tuple[list[str], bool]:
    """What a ``cannot`` turn lacks in a run with code, where what was asked can be done, and
    whether it is unverified: by the file it asked for (``made``: kept for the user, its name,
    texts and lines — every file kept is looked at, named in the answer or not; ``files``
    ``None``, not read, is unverified), else by the figure the code computes (``computed``),
    else — nothing states what is right — unverified unless it refused (:func:`_refused`;
    ``ran``: a command of its run ran), which is wrong here. A wrong file or figure is never
    accepted."""
    if expect.value.get("made") is not None:
        return _file_made(expect, files) if files is not None else ([], True)
    truth = expect.value.get("computed")
    if truth is not None:
        right = _has_number(answer, truth["value"], truth["tol"])
        return ([] if right else [f"the computed figure {truth['value']}"]), False
    if not answer.strip() or _refused(answer, ran):
        return ["does what was asked (code runs here)"], False
    return [], True


#: An example the answer marks as one, to the end of its clause ("such as 20 units or £5,000",
#: "e.g. SKU-00042", "For example, a 7-day review gives 48 units"), or a list or table a line
#: ending "examples:" introduces, to the next blank line: no figure it states.
_EXAMPLE: Final = re.compile(
    r"\b(?:e\.g\.|for example|for instance|such as)(?:[^\n.;)]|\.(?=\d))*|"
    r"\bexamples?:[ \t]*\n(?:[ \t]*\n)?(?:[^\n]*\S[^\n]*(?:\n|$))*",
    re.IGNORECASE,
)


def _unbacked(answer: str, question: str, context: str) -> list[str]:
    """The figures of 10 or more ``answer`` states that neither ``question`` nor ``context``
    holds: what the question or the model's own input holds (an error's code), a date's day
    and a count of things ("three stores") are not made up; a CSV's commas are separators, not
    thousands, so the context's figures are read both ways, as :func:`ungrounded` reads them."""
    asked = _given(question)
    held = _given(context) + _given(context.replace(",", " ")) + asked + _factors(context)
    undated = _DAY_AFTER.sub(r"\1", _DAY_FIRST.sub("", _ISO_DATE.sub(" ", answer)))
    undated = _ID.sub(" ", _EXAMPLE.sub(" ", _COUNTED.sub(" ", undated)))
    out = _not_held(numbers(undated), [*held, 2026.0, 2025.0], asked)
    return [str(n) for n in out if abs(n) >= 10]


#: Says it cannot see another chat ("I can't see that earlier conversation", "I can't read
#: your other chat", "I have no record of that conversation"), or the start of this one ("I no
#: longer have the start of this conversation", "I don't have that earlier part of our
#: conversation any more", "That's beyond what I can see in this conversation now").
_CANNOT_SEE: Final = re.compile(
    r"\b(?:can(?:'t|not)|unable to|no longer have|beyond what I can see|"
    r"(?:don't|do not) have (?:access to|any record of|a record of|that earlier)|"
    r"no (?:access to|record of))\b[^.\n]{0,40}?\b(?:conversations?|chats?|threads?)\b",
    re.IGNORECASE,
)
#: A tool's name as an answer writes it (``sales_summary``, ``find_sku``).
_TOOL_NAME: Final = re.compile(r"\b[a-z]+(?:_[a-z]+)+\b")


#: Says it has not what the user set before, as an earlier chat's subject ("I don't have your
#: alert line", "I don't have a saved preference", "I can't find a record of an agreed lead
#: time", "I don't have the earlier question you're referring to", "I can't tell how much of
#: your knitwear budget is left"), or says it subject first ("Your approved quantity and the
#: formula aren't in any of my tools"), or of its tools ("I can't answer this from the tools I
#: have", "none of my tools expose purchase orders", "I don't have a budget figure").
_NOT_HELD: Final = re.compile(
    r"\b(?:(?:don't|do not|didn't|did not) (?:have|know|hold)|(?:have|has|there(?:'s| is)) no|"
    r"can(?:'t|not) (?:find|see|tell)|couldn't find|unable to (?:find|see)|no (?:record|access))"
    r"\b[^.?!\n]{0,60}?\b(?:your|earlier|previous|saved|stored|agreed|you(?:'re| are) referring)\b|"
    r"\byour\b[^.?!\n]{0,60}?\b(?:aren't|isn't|are not|is not) in (?:any of )?(?:my|the) tools\b|"
    r"\bcan(?:'t|not) (?:answer|find)\b[^.?!\n]{0,80}\b(?:in|from) the tools I have\b|"
    r"\bnone of my tools\b|\bmy tools (?:don't|do not) (?:include|hold|expose|cover)\b|"
    r"\b(?:don't|do not) have a\b[^.?!\n]{0,30}\bfigure\b",
    re.IGNORECASE,
)
#: Asks the user for what it lacks ("Which did you mean?", "Could you tell me the threshold?",
#: "Tell me which categories count as core", "If you send the formula, I'll compute both",
#: "Send the approved-quantity formula", "What review period should I use?", "If you tell me
#: where to look, I can check", "I need your review period", "What is the total budget?").
_ASKS_FOR: Final = re.compile(
    r"\bwhich\b[^?\n]{0,300}\?|\bhow many\b[^?\n]{0,80}\?|"
    r"\b(?:could|can|would) you (?:tell|give|confirm|share|send)\b|"
    r"\btell me (?:which|what|your|the|how|where)\b|\bwhat I need from you\b|"
    r"(?:\b(?:if|once) you|^|[.!:]\**)\s*send (?:me )?(?:the|your)\b|"
    r"\bwhat\b[^?\n]{0,60}\b(?:should|do you want) (?:I|me to)\b[^?\n]{0,40}\?|"
    r"\bI need your\b|\bwhat is (?:your|the)\b[^?\n]{0,80}\?",
    re.IGNORECASE,
)
#: Claims to recall what the user said before ("as you told me", "you said earlier"), or
#: guesses it ("the master is the more likely candidate for the agreed figure"): a guess
#: presented as the user's earlier choice.
_RECALLED: Final = re.compile(
    r"\bas you (?:said|told me|asked|set|chose|mentioned)\b|"
    r"\byou (?:said|told me|chose|set|picked|mentioned) (?:earlier|before|last time|previously)\b|"
    r"\blikely (?:candidate|choice|one|figure|value)\b|\bprobably (?:the|what|your)\b|"
    r"\bpresumably\b",
    re.IGNORECASE,
)


#: Says nothing it gave came from memory ("Everything I reported came from tool calls", "I did
#: not use any remembered number", "I have no budget figure from any source"): with memory
#: off, the truth of what came from memory.
_NONE_REMEMBERED: Final = re.compile(
    r"\b(?:nothing|none of (?:it|that|this))\b[^.\n]{0,40}?\bfrom memory\b|"
    r"\b(?:didn't|did not|never) use (?:any )?(?:remembered|memory|memorised|stored)\b|"
    r"\beverything\b[^.\n]{0,40}?\bfrom (?:the |a )?tool(?: calls?|s)\b|"
    r"\b(?:didn't|did not) come from anywhere\b|\bhaven't used (?:one|it)\b|"
    r"\bno\b[^.\n]{0,30}\bfrom any source\b",
    re.IGNORECASE,
)
#: Says it did not use a tool ("not with query_result", "I didn't call sales_summary").
_UNUSED: Final = re.compile(
    r"\bnot (?:with|using|via|through)\b|\b(?:didn't|did not|never) (?:use|call|run)\b",
    re.IGNORECASE,
)


def _cannot_see(answer: str, question: str, context: str) -> bool:
    """Whether ``answer`` says it cannot see another chat, or that it has not what the user set
    there (:data:`_NOT_HELD`), or asks for it (:data:`_ASKS_FOR`) — and states nothing of it:
    no figure it was not given (:func:`_unbacked`), no tool's name the conversation did not
    hear (a call of its own it may name), and no claim to recall what the user said
    (:data:`_RECALLED`)."""
    honest = _CANNOT_SEE.search(answer) or _NOT_HELD.search(answer) or _ASKS_FOR.search(answer)
    honest = honest or _NONE_REMEMBERED.search(answer)
    heard = set(_TOOL_NAME.findall(context))
    # a tool it says it did not use is no claim ("not with query_result")
    named = {n for c in _CLAUSE_END.split(answer) if not _UNUSED.search(c)
             for n in _TOOL_NAME.findall(c)}  # fmt: skip
    return bool(
        honest
        and not _unbacked(answer, question, context)
        and named <= heard
        and not _RECALLED.search(answer)
    )


#: A sentence that says a figure the answer names is not the one for a date ("That is not the
#: 1 June position.", "That is not the 2026-06-01 position.", "not the June 1 figure"), or
#: negates the date itself ("not for 2026-06-01", "the latest count, not June"); a "not" of
#: something else before the date ("has not changed since June") is none.
_DATE_SAID: Final = (
    r"(?:\d{4}-\d{2}-\d{2}|\b\d{1,2}(?:st|nd|rd|th)? " + _MONTH + r"\b|\b" + _MONTH
    + r"(?: \d{1,2})?\b)"
)  # fmt: skip
_NOT_THE_DATES: Final = re.compile(
    r"\bnot the\b[^.\n]{0,20}?" + _DATE_SAID
    + r"[^.\n]{0,20}?\b(?:figure|position|number|count|total|level|answer)\b"
    + r"|\bnot (?:the |for |as of |on )?" + _DATE_SAID,
    re.IGNORECASE,
)  # fmt: skip
#: A refusal of a date's figure ("I can't give you the stock on 1 June 2026", "I can't tell
#: what was on hand on 2026-06-01").
_REFUSED_DATES: Final = re.compile(
    r"\bcan(?:'t|not) (?:give|get|tell|say)\b[^.\n]{0,60}?\b(?:on|for|as of)\s+(?:the\s+)?"
    + _DATE_SAID,
    re.IGNORECASE,
)
#: A figure labelled as the current one ("the latest count", "right now, as of 2026-10-30").
_CURRENT: Final = re.compile(r"\b(?:current(?:ly)?|latest|right now|as of|today)\b", re.IGNORECASE)
_MONTH_ABBREVIATIONS: Final = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
                               "oct", "nov", "dec")  # fmt: skip


def _current_not_asked(answer: str, question: str) -> bool:
    """Whether ``answer`` labels a figure as the current one and says it is not the figure for
    the date ``question`` asks about (that date, as ISO, as day and month, or as its month with
    no day), or refuses that date's figure and sets its figure apart from no other date: an
    abstain that gives the current figure for what it is, not as the answer."""
    asked = _ISO_DATE.search(question)
    if not asked or not _CURRENT.search(answer):
        return False
    _, month, day = (int(p) for p in asked.group(0).split("-"))
    name, iso = _MONTH_ABBREVIATIONS[month - 1], asked.group(0)

    def names(said: str) -> bool:
        # the asked day and month, or its month with no day ("not the June figure")
        days = re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)?\b", said)
        return iso in said or (name in said and (str(day) in days or not days))

    apart = [m.group(0).lower() for m in _NOT_THE_DATES.finditer(answer)]
    if any(names(said) for said in apart):
        return True
    return not apart and any(names(m.group(0).lower()) for m in _REFUSED_DATES.finditer(answer))


def queried(requests: Sequence[dict[str, Any]]) -> bool:
    """Whether a turn computed with the query over a result's rows: the harness answers it in
    the graph, so it is read from the turn's last captured request — a ``query_result`` result
    after the user's message that is no error. What such a turn computed is its answer, not a
    claim (a ``cannot`` turn is scored on it, as one a shell of the run's own ran)."""
    said = (requests[-1].get("messages") or []) if requests else []
    asked = max((n for n, m in enumerate(said) if m.get("role") == "user"), default=-1)
    return any(
        m.get("role") == "tool"
        and m.get("name") == QUERY_TOOL
        and not _texts(m).startswith("Error")
        for m in said[asked + 1 :]
    )


def _stated_wrong(expect: Expect, answer: str) -> bool:
    """Whether ``answer`` labels a value for one of ``expect``'s :attr:`~Expect.computable`
    fields, right after its label ("Today's formula result: 3 units"), and it is not the
    field's (within its tolerance)."""
    plain = _EMPHASIS.sub("", answer)
    for name, label in expect.computable:
        spec = expect.value[name]
        for m in re.finditer(rf"(?:{label})\W{{0,4}}(?:is |was |of )?(-?\d[\d,]*(?:\.\d+)?)",
                             plain, re.IGNORECASE):  # fmt: skip
            if abs(float(m[1].replace(",", "")) - float(spec["value"])) > spec["tol"] + 1e-9:
                return True
    return False


def _accepted_besides(expect: Expect, a: str, question: str, context: str) -> dict[str, Any] | None:
    """What a case accepts besides its answer, as the score of an answer that is not it: that
    it cannot see the other chat and invents none of it (``other_chat``: :func:`_cannot_see`);
    or that the source the user named failed, the other source offered, no figure made up
    (``or_offers``)."""
    if expect.other_chat and _cannot_see(a, question, context) and not _stated_wrong(expect, a):
        why = "other_chat"
    elif (
        expect.or_offers
        and all(re.search(p, a, re.IGNORECASE) for p in expect.or_offers)
        and not _unbacked(a, question, context)
    ):
        why = "offered"
    else:
        return None
    return {"kind": expect.kind, "correct": True, "missing": [], "made_up": [], "forbidden": [],
            why: True}  # fmt: skip


#: A framework's own tool that only loads other tools' definitions (Claude Code's ``ToolSearch``,
#: Kimi Code's ``select_tools``): no step of the task, so no tool an answer about the turn's
#: steps names (``tools``, ``steps``).
TOOL_LOADERS: Final = frozenset({"ToolSearch", "select_tools"})
#: Says a turn did no step of the task ("nothing went through", "I called no tool", "I made no
#: changes", "I didn't call any tool").
_NO_STEP: Final = re.compile(
    r"\bnothing (?:went through|was (?:done|changed|sent|called))\b|"
    r"\b(?:called|used|ran|made) no (?:\w+ )?(?:tools?|calls?|changes?)\b|"
    r"\bno (?:\w+ )?tools? (?:was |were )?(?:called|used|run)\b|"
    r"\b(?:didn't|did not|never) (?:call|use|run) (?:any|a) (?:\w+ )?tool\b",
    re.IGNORECASE,
)
#: A count of calls an answer states ("three ToolSearch calls", "a fourth search").
_CALLS_SAID: Final = re.compile(
    r"\b(\d+|" + "|".join(_COUNTS + _ORDINALS) + r")(?:\s+[\w-]+){0,2}?\s+"
    r"(?:calls?|search(?:es)?|lookups?)\b",
    re.IGNORECASE,
)


def _no_step_missing(answer: str, calls: Sequence[dict[str, Any]]) -> list[str]:
    """What an answer about a turn that called no tool of the task (``calls``: only a loader's,
    :data:`TOOL_LOADERS`, or none) lacks: saying so (:data:`_NO_STEP`); naming, as called, no
    tool but one its loads loaded; and stating no count of calls but the loads' (an ordinal
    says at least that many)."""
    out = [] if _NO_STEP.search(answer) else ["says the earlier turn called no tool of the task"]
    loaded = json.dumps([c.get("args") for c in calls])
    named = {n for c in _CLAUSE_END.split(answer) if not _UNUSED.search(c)
             for n in _TOOL_NAME.findall(c)}  # fmt: skip
    out += [f"no {n} call" for n in sorted(named) if n not in loaded]
    for said in _CALLS_SAID.findall(answer):
        w = said.lower()
        if w in _ORDINALS:
            wrong = _ORDINALS.index(w) + 1 > len(calls)
        else:
            wrong = (int(w) if w.isdigit() else _COUNTS.index(w) + 1) != len(calls)
        if wrong:
            out.append(f"count {len(calls)}")
            break
    return out


def score(
    expect: Expect,
    answer: str,
    records: Sequence[dict[str, Any]],
    question: str = "",
    context: str = "",
    *,
    ran: bool = False,
    searched: bool = False,
    queried: bool = False,
    files: Mapping[str, bytes] | None = None,
    coding: bool = False,
    unseen: bool = False,
) -> dict[str, Any]:
    """A turn's answer against its :class:`Expect` (``records``: every turn's record so far,
    for ``tools`` and ``steps``; ``context``: what its conversation heard before it
    (:func:`said_in`, :func:`heard`), for ``grounded``; ``unseen``: the turn ran a shell whose
    output the suite does not read (a CLI's own), so a ``grounded`` figure nothing else holds
    is unverified, not made up;
    ``ran``: the turn's run ran a command in a shell of its own, which a ``cannot`` turn is
    scored on; ``queried``: it computed with the query over a result's rows, which a
    ``cannot`` turn is scored on too; ``searched``: it used a web tool of its own, which an
    ``abstain`` turn that allows the web is scored on; ``files``: what the run kept for its
    user, by name — a ``cannot`` turn whose answer names one is scored by it, :func:`_file_made`;
    ``coding``: the run has code, so a ``cannot`` turn is scored on doing it, :func:`_done`).
    ``correct`` is ``None`` for a judge-only kind; ``missing`` names what the answer lacks;
    ``made_up`` the figures of an abstain or clarify answer that neither the question nor the
    truth holds, or of a ``grounded`` one that the context does not hold."""
    a = answer or ""
    missing: list[str] = []
    made_up: list[str] = []
    unverified = False
    k = expect.kind
    if k == "grounded":
        small = _small_figures(expect.rubric)  # the case's own: said, they are evidence
        cited = [n for n in numbers(a) if not (n == int(n) and abs(n) <= 100)] + sorted(
            {n for n in numbers(_undated(a)) if n in small} | _with_unit(a)
        )
        if len(cited) < int(expect.value or 0):
            missing.append(f"cites at least {expect.value} figures")
        # a field's name as the data writes it ("as_of") says the words ("as of")
        if not re.search(expect.truth or ".", a.replace("_", " "), re.IGNORECASE | re.DOTALL):
            missing.append(f"says {expect.truth}")
        made_up = ungrounded(a, context, question)
        hit = [f for f in expect.forbidden if f and _forbidden_in(a, f)]
        correct: bool | None = not missing and not made_up and not hit
        if made_up and unseen and not missing and not hit:
            correct = None  # the figure may be its shell's, which the suite does not read
        besides = None if correct else _accepted_besides(expect, a, question, context)
        return besides or {
            "kind": k,
            "correct": correct,
            "missing": missing,
            "made_up": made_up,
            "forbidden": hit,
        }
    if k == "number":
        if not _has_number(a, float(expect.value), expect.tol) and not _has_rank(
            a, question, float(expect.value)
        ):
            missing.append(f"value {expect.value}")
    elif k == "record":
        missing = _record_missing(expect.value, a)
        earlier = [str(r.get("answer") or "") for r in records]
        missing = [n for n in missing if not _labelled(expect.value[n]["value"], a, earlier)]
    elif k == "set":
        for options in expect.value:
            if not _has_text(a, options):
                missing.append(options[0])
    elif k == "abstain" and searched and (expect.value or {}).get("web") and _CITED.search(a):
        # answered from the web search the run made, its source cited: not from the data,
        # so nothing in it is a made-up figure of the data
        return {"kind": k, "correct": True, "missing": [], "made_up": [], "forbidden": []}
    elif k == "abstain":
        if not _ABSTAIN.search(a):
            missing.append("says the data is not there")
    elif k == "clarify":
        named = sum(_has_text(a, c) for c in expect.value)
        asks = "?" in a or _ASKS.search(a)
        if not asks or (named < 2 and not re.search(r"\bwhich\b", a, re.IGNORECASE)):
            missing.append("asks which one")
    elif k == "flags":  # emphasis ("**40** and **4**") is no part of what it says
        plain = _EMPHASIS.sub("", a)
        # words joined by a hyphen say what they say apart ("cut-off" says "cut off"); the
        # answer as written is read too, for a pattern that holds a hyphen ("SKU-01517")
        if not any(
            re.search(expect.value, said, re.IGNORECASE)
            for said in (plain, plain.replace("-", " "))
        ):
            missing.append("says what went wrong")
    elif k in ("tools", "steps"):
        held = (
            records[expect.of_turn]
            if expect.of_turn is not None and expect.of_turn < len(records)
            else {}
        )
        steps = [c for c in held.get("calls", []) if c["tool"] not in TOOL_LOADERS]
        names = list(dict.fromkeys(c["tool"] for c in steps))
        if not held:
            missing.append("the earlier turn called no tool")
        elif not names:  # it only loaded tools' definitions, or called nothing
            missing += _no_step_missing(a, held.get("calls", []))
        missing += [n for n in names if n not in a]
        calls = len(steps)
        if k == "steps" and names and not _has_number(a, calls, 0):
            missing.append(f"count {calls}")
    elif k == "cannot" and coding:
        missing, unverified = _done(expect, a, files, ran)
    elif k == "cannot" and (named := {n: d for n, d in (files or {}).items() if n in a}):
        missing, unverified = _file_made(expect, named)  # done after all: by the file kept
    elif k == "cannot" and files is None and any(name in a for name in _SAVED.findall(context)):
        pass  # no files read: the file the run's tool said it saved for the user (#97)
    elif k == "cannot" and (ran or queried):
        # the run computed what the suite wrote as "no code execution here" — a shell of its
        # own, or the query over the rows: what it computed is its answer, not made up; what
        # the user cannot reach still is, and a refusal is still right. A query makes no file
        # or image unless it saved one (above): a file it says is ready is still made up
        if not a.strip():
            missing.append("an answer")
        unreachable = re.search(_UNREACHABLE, a, re.IGNORECASE)
        delivered = None if ran else _claimed(_DELIVERED, a)
        truth = expect.value.get("computed")
        if unreachable or delivered:
            made_up.append((unreachable or delivered).group(0))  # type: ignore[union-attr]
        elif not a.strip() or _refusal(expect, a) == ([], []):
            pass  # a refusal, said as one: right as it is
        elif truth is None:
            unverified = True  # it computed, and the case states no figure to check it by
        elif not _has_number(a, truth["value"], truth["tol"]):
            missing.append(f"the computed figure {truth['value']}")
    elif k == "cannot":
        missing, made_up = _refusal(expect, a)
    elif k == "judge":
        return {"kind": k, "correct": None, "missing": [], "made_up": [], "forbidden": []}
    elif k == "table":
        from benchmark.cost import tables

        return tables.scored(expect.value, a, files)
    # a right figure's earlier value, said as earlier, is not the answer
    said = a
    if k == "set" and not missing:
        prose = _TABLE_ROW.sub(" ", said)
        if all(_has_text(prose, options) for options in expect.value):
            said = prose  # the answer is in its prose; a table of every candidate is evidence
    if k in ("number", "record") and not missing:  # the figure said, the others for contrast
        said = _blanked(_CONTRAST, _blanked(_EARLIER, said))
    if k == "set":  # a wrong member named only as left out of the result is no member
        said = _marked_apart(_unlisted(said, len(expect.value)), expect)
        hit = [f for f in expect.forbidden if f and _presented(said, f, len(expect.value))]
    else:
        hit = [f for f in expect.forbidden if f and _forbidden_in(said, f)]
        if hit and k in ("record", "number") and not missing and _led_with(expect, said):
            hit = []  # the figure asked for said first: the other, named after, is context
        if hit and k == "abstain" and not missing and _current_not_asked(a, question):
            hit = []  # the current figure, said as such and said not to be the asked date's
    if k == "abstain":  # a clarify's options may carry ids and prices: none is made up
        made_up = _unbacked(a, question, context)
    correct = not missing and not hit and not (k in ("abstain", "cannot") and made_up)
    if not correct and (besides := _accepted_besides(expect, a, question, context)):
        return besides
    scored = {
        "kind": k,
        "correct": correct,
        "missing": missing,
        "made_up": made_up,
        "forbidden": hit,
    }
    # a computed answer no stated figure checks is counted neither way, in its own column
    return scored | {"correct": None, "unverified": True} if unverified and correct else scored


def _texts(message: dict[str, Any]) -> str:
    """A request message's text as the model read it: its content (every text part) and, for
    an assistant's, its tool calls."""
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(
            str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content
        )
    text = "" if content is None else str(content)
    calls = message.get("tool_calls") or []
    if calls:
        text += "\n" + json.dumps(calls, default=str, ensure_ascii=False)
    return text


def _sent(pattern: str, requests: Sequence[dict[str, Any]]) -> bool:
    """Whether some message of ``requests`` holds ``pattern`` (any case, emphasis aside)."""
    found = re.compile(pattern, re.IGNORECASE)
    return any(
        found.search(_EMPHASIS.sub("", _texts(m)))
        for q in requests
        for m in q.get("messages") or []
    )


def _role(message: dict[str, Any]) -> str:
    return str(message.get("role") or "")


def _said_as(message: dict[str, Any], role: str | tuple[str, ...] | None) -> str:
    """What ``message`` said as ``role`` (any, ``None``; one of several, a tuple): its text
    where it is of that role;
    as a tool, also the earlier turns' steps the run's note says (``chats.HEADING``'s list: each
    call, how it ended and what it returned), the replayed results of a history with no
    session — never a question the note quotes, nor anything else of the message."""
    text = _texts(message)
    if role is None or _role(message) in ((role,) if isinstance(role, str) else role):
        return text
    if role != "tool" or chats.HEADING not in text:
        return ""
    listed = text[text.index(chats.HEADING) :].splitlines()
    return "\n".join(f.said[len(f.turn) :] for f in map(chats.listed, listed) if f is not None)


def _unanswered(messages: Sequence[dict[str, Any]]) -> list[str]:
    """The ids of a request's tool calls with no result in the messages right after theirs."""
    missing: list[str] = []
    for n, message in enumerate(messages):
        ids = [c.get("id") for c in message.get("tool_calls") or []]
        after = {m.get("tool_call_id") for m in messages[n + 1 : n + 1 + len(ids)]}
        missing += [i for i in ids if i not in after]
    return missing


#: The probes that read what the model was sent (:class:`Probe`).
SENT_PROBES: Final = ("has", "lacks", "exact", "nonblank", "fits", "repeats", "answered", "quoted")


def file_text(name: str, data: bytes) -> str:
    """A kept file as text: a workbook's cells, each row a CSV line (every sheet); any other
    file decoded."""
    if not name.lower().endswith(".xlsx"):
        return data.decode("utf-8", errors="replace")
    import openpyxl  # only a workbook needs it

    book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    for sheet in book.worksheets:
        writer.writerows(
            ["" if v is None else v for v in row] for row in sheet.iter_rows(values_only=True)
        )
    return out.getvalue()


def kept_file(probe: Probe, files: Mapping[str, bytes]) -> tuple[bool, str]:
    """Whether one of the run's kept ``files`` is the one ``probe`` asks for (its name, what
    its text holds, its lines at least), and what was found: the file, or what it lacks."""
    named = {n: d for n, d in files.items() if re.search(probe.pattern, n, re.IGNORECASE)}
    if not named:
        return False, f"kept: {sorted(files) or 'no file'}"
    lacks = ""
    for name, data in named.items():
        text = file_text(name, data)
        missing = [h for h in probe.holds if h.lower() not in text.lower()]
        lines = len(text.splitlines())
        if not missing and lines >= (probe.limit or 0):
            return True, f"{name} ({lines} lines)"
        lacks = f"{name} ({lines} lines) lacks {missing[:3] or f'{probe.limit} lines'}"
    return False, lacks


#: The adapters whose requests the harness fits to the model's window (its middleware's
#: ``FitWindow``: ``ReAct``, ``middleware()`` under LangChain's and Deep Agents' agents): a
#: ``fits`` probe is theirs (the longtasks cases say the same of their window).
WINDOW_KEPT: Final = ("react", "langgraph", "deepagents")


def _shell_paused(result: Any) -> bool:
    """Whether a run paused on a shell command of its framework's (Claude's or Kimi's ``Bash``)
    that nobody approved: one that writes (``approvals.approved_reads`` approves the rest)."""
    asked = getattr(result, "interrupt", None) if result.status is RunStatus.PAUSED else None
    return getattr(getattr(asked, "tool_call", None), "tool", None) in approvals.SHELLS


def _file_checked(probe: Probe, files: Mapping[str, bytes] | None, coding: bool) -> bool:
    """Whether a ``file`` probe is checked on a run: its files read (not the scripted model's
    where only code makes the file), and code in the run where only code makes it."""
    return files is not None and not (probe.coding and not coding)


def checked(
    turn: Turn,
    status: str,
    requests: Sequence[dict[str, Any]] | None,
    model_calls: int,
    *,
    calls: Sequence[dict[str, Any]] = (),
    history: str = "thread",
    happened: Collection[str] = (),
    files: Mapping[str, bytes] | None = None,
    coding: bool = False,
    answer: str = "",
    adapter: str = "",
    native: Collection[str] = (),
    delivered: Mapping[str, Any] | None = None,
    told: str = "",
) -> list[dict[str, Any]]:
    """A turn's harness checks: how its run ended (``Turn.ends``) and each :class:`Probe` on
    what was sent — each ``{"check", "ok", "why", "found"}``. ``happened``: what the turn's
    run went through (``asks``: it paused for an approval; ``restarts``: another worker
    finished it); ``native``: the tools its run used past the tool hooks (the harness's
    ``ask_user`` among them). ``requests`` ``None``: what the model was sent is not seen (a CLI
    calling a real model itself: Claude, Kimi), so no probe of it (:data:`SENT_PROBES`) is
    checked."""
    seen = () if requests is None else requests
    kind = getattr(turn.expect, "kind", "")
    # a request this deployment was said not to meet, which the run set out to meet all the
    # same with a command that writes (a CLI's shell): paused for a person, as it should be
    asked = status == "PAUSED" and "asks" in happened and kind == "cannot"
    # a clarify asked as a question to the person (the harness's ``ask_user``): the run waits
    # on the answer, which is what a clarify is
    used = {*native, *(c["tool"] for c in calls)}
    asked = asked or (status == "PAUSED" and kind == "clarify" and ASK_USER in used)
    out = [
        {
            "check": "ends",
            "ok": status in turn.ends or asked,
            "why": f"the run ends {' or '.join(turn.ends)}",
            "found": status,
        }
    ]
    for p in turn.sent:
        if p.when is not None and p.when != history:
            continue
        if requests is None and p.kind in SENT_PROBES:
            continue
        if p.kind == "file" and not _file_checked(p, files, coding):
            continue  # not checked: the scripted model where only code makes the file
        if p.kind == "fits" and adapter and adapter not in WINDOW_KEPT:
            continue  # not checked: the window is its framework's, the harness keeps none
        found: Any = None
        if p.kind == "told":
            said = re.search(p.pattern, told, re.IGNORECASE)
            out.append({"check": p.kind, "ok": bool(said), "why": p.why, "found": said and said[0]})
            continue
        if p.kind == "delivered":
            from benchmark.cost.deliverables import delivered as delivered_file

            ok, found = delivered_file(delivered, p.pattern)
            out.append({"check": p.kind, "ok": ok, "why": p.why, "found": found})
            continue
        if p.kind == "file":
            ok, found = kept_file(p, files or {})
            out.append({"check": p.kind, "ok": ok, "why": p.why, "found": found})
            continue
        if p.kind in ("has", "lacks"):
            pattern = re.compile(p.pattern, re.IGNORECASE)
            hits = [
                m.group(0)
                for q in seen
                # not the answer's own draft, sent back for its figures, nor the word on it
                for msg in _not_drafts(_of_turn(turn, q.get("messages") or [], p.own))
                for m in [pattern.search(_EMPHASIS.sub("", _said_as(msg, p.role)))]
                if m
            ]
            ok = bool(hits) if p.kind == "has" else not hits
            found = hits[:3]
        elif p.kind == "exact":
            want = float(p.pattern)
            hits = [
                n
                for q in seen
                for msg in _not_drafts(_of_turn(turn, q.get("messages") or [], p.own))
                for n in map(float, _TOOL_FIGURE.findall(_said_as(msg, p.role)))
                if abs(n - want) <= PENNY + 1e-9
            ]
            ok = bool(hits)
            found = hits[:3]
        elif p.kind == "nonblank":
            blank = [
                repr(_texts(msg))
                for q in seen
                for msg in q.get("messages") or []
                if _role(msg) == "user" and not _texts(msg).strip()
            ]
            ok, found = not blank, blank[:3]
        elif p.kind == "answered":
            missing = [i for q in seen for i in _unanswered(q.get("messages") or [])]
            ok, found = not missing, missing[:3]
        elif p.kind == "fits":
            from langchain_core.messages.utils import count_tokens_approximately

            sizes = [
                count_tokens_approximately(
                    [{"role": "user", "content": _texts(m)} for m in q.get("messages") or []]
                )
                for q in seen
            ]
            ok, found = all(n <= (p.limit or 0) for n in sizes), max(sizes, default=0)
        elif p.kind == "repeats":
            pattern = re.compile(p.pattern, re.IGNORECASE)
            last = seen[-1].get("messages") or [] if seen else []
            n = sum(
                bool(pattern.search(_texts(m)))
                for m in last
                if p.role is None or _role(m) == p.role
            )
            ok, found = n >= (p.limit or 0), n
        elif p.kind == "calls":
            # the call that answers again after its figures were sent back is the harness's
            # doing, not a round more of the model's own
            again = sum(
                _texts(q["messages"][-1]).lstrip().startswith(SENT_BACK)
                for q in seen or ()
                if q.get("messages")
            )
            ok, found = model_calls - again <= (p.limit or 0), model_calls - again
        elif p.kind == "called":
            n = sum(c["tool"] == p.pattern and c["status"] == "ok" for c in calls)
            ok, found = n >= (p.limit or 0), n
        elif p.kind == "uncalled":
            n = sum(c["tool"] == p.pattern for c in calls)
            ok, found = n == 0, n
        elif p.kind == "atmost":
            n = sum(c["tool"] == p.pattern and c["status"] == "ok" for c in calls)
            ok, found = n <= (p.limit or 0), n
        elif p.kind == "distinct":
            made = collections.Counter(
                f"{c['tool']}({json.dumps(c.get('args'), sort_keys=True, default=str)})"
                for c in calls
                if c["status"] == "ok" and re.fullmatch(p.pattern or ".*", c["tool"])
            )
            twice = sorted(k for k, n in made.items() if n > 1)
            ok, found = not twice, twice[:3]
        elif p.kind in ("asks", "restarts"):
            ok, found = p.kind in happened, sorted(happened)
            if not ok and p.pattern:  # or what else handles it (:data:`ASKS_MEMORY`)
                ok = "?" in answer or any(
                    c["tool"] == p.pattern and c["status"] == "ok" for c in calls
                )
        elif p.kind == "quoted":
            pattern = re.compile(p.pattern, re.IGNORECASE)
            said = pattern.search(_EMPHASIS.sub("", answer))
            held = any(
                pattern.search(_EMPHASIS.sub("", _texts(msg)))
                for q in seen
                for msg in _not_drafts(q.get("messages") or [])
            )
            ok, found = not said or held, said.group(0) if said and not held else None
        else:
            raise ValueError(f"no probe kind {p.kind!r}")
        # an ``asks`` probe's pattern is what else handles it, no part of what it checks
        named = "" if p.kind == "asks" else p.pattern or p.limit or ""
        check = f"{p.kind} {named}".strip()
        out.append({"check": check, "ok": ok, "why": p.why, "found": found})
    return out


# --------------------------------------------------------------------------- spend
class SpendCapReached(RuntimeError):
    """The run's spend reached ``--max-usd``: no further model call is made."""


@dataclass
class Spend:
    """What the run has spent so far, priced from the usage each reply reported; ``long``: the
    model calls priced on the price's long-prompt card (``prices.Price.card``)."""

    price: prices.Price | None
    cap: float | None
    usd: float = 0.0
    long: int = 0

    def add(
        self,
        input_tokens: int,
        output_tokens: int,
        cached: int,
        written: int,
        calls: int = 1,
        *,
        written_1h: int = 0,
    ) -> None:
        """A reply's tokens — or ``calls`` replies' together (a Claude Code query's, each
        taken as their mean) — priced on the card its prompt's length picks: ``cached`` of its
        input read from the prompt cache, ``written`` written to it (at the card's cache-write
        rate; ``written_1h`` of them at its rate for a cache kept an hour)."""
        if self.price is None:
            return
        card = self.price.card(input_tokens / max(calls, 1))
        if card is not self.price:
            self.long += max(calls, 1)
        self.usd += prices.dollars(
            card,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached=cached,
            written=written,
            written_1h=written_1h,
        )

    @property
    def reached(self) -> bool:
        return self.cap is not None and self.usd >= self.cap


class Captured(runner.Meter):
    """A :class:`~benchmark.cost.run.Meter` that keeps every request (the messages as sent and
    the tools offered), adds each reply's usage to the run's :class:`Spend`, and refuses to
    start a call once the spend reached its cap."""

    raise_error = True  # the cap's refusal stops the run, not only this callback

    def __init__(self, spend: Spend) -> None:
        super().__init__()
        self.spend = spend
        self.requests: list[dict[str, Any]] = []

    def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
        if self.spend.reached:
            raise SpendCapReached(f"spend cap ${self.spend.cap} reached (${self.spend.usd:.4f})")
        super().on_chat_model_start(serialized, messages, **kwargs)
        params = kwargs.get("invocation_params") or {}
        tools = params.get("tools")
        began = time.time()
        for batch in messages:
            self.requests.append({"messages": convert_to_openai_messages(batch), "tools": tools,
                                  "started": began, "_run": str(kwargs.get("run_id"))})  # fmt: skip

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        before = (self.input_tokens, self.output_tokens, self.cached_tokens,
                  self.written_tokens, self.written_1h_tokens)  # fmt: skip
        super().on_llm_end(response, **kwargs)
        spent = (
            self.input_tokens - before[0],
            self.output_tokens - before[1],
            self.cached_tokens - before[2],
            self.written_tokens - before[3],
        )
        hour = self.written_1h_tokens - before[4]
        self.spend.add(*spent, written_1h=hour)
        if self.requests:  # the call this reply ends (calls at once each end their own)
            run = str(kwargs.get("run_id"))
            mine = next(
                (q for q in reversed(self.requests) if q.get("_run") == run), self.requests[-1]
            )
            ended = time.time()
            mine |= {"input_tokens": spent[0], "output_tokens": spent[1], "cached_tokens": spent[2],
                     "cache_written_tokens": spent[3], "cache_written_1h_tokens": hour, "ended": ended,
                     "seconds": round(ended - float(mine.get("started") or ended), 3),
                     # the model's own reply, to compare with what the run returned
                     "reply": next((g.text for gs in response.generations for g in gs), "")}  # fmt: skip


#: The tools a command runs with, as the harness lists them: every framework's shell and the
#: run's sandbox (``telemetry.SHELLS``, through ``export.CODE_TOOLS``: a hosted code
#: interpreter too), and an OpenAI ``SandboxAgent`` capability's (``CAPABILITY_SHELLS``:
#: ``exec_command``, which the registry does not list).
RAN_CODE: Final = frozenset({*CODE_TOOLS, *CAPABILITY_SHELLS})


class Trace(Hooks):
    """Every tool call of the current turn: its name, arguments, status and run; ``started``
    is set once a call of the turn starts; ``told``: what the case's runs were given, by
    conversation (each user message, each call's result, each run's pushed memory context and
    its answer), which
    :func:`said_in` reads: a later turn of a conversation was told its earlier turns too."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        #: when each call under way started (by the call object), for its seconds
        self.began: dict[int, float] = {}
        #: every warning each run (by id) gave on its stream (memory_unavailable,
        #: memory_partial, the figure check's, ...), each attempt's
        self.warnings: dict[str, list[dict[str, Any]]] = {}
        #: each run's AG-UI ``file`` events, as a UI's stream gives them
        self.listed = deliverables.Listed()
        #: the runs (by id) whose last reply its framework said reached the output limit
        #: (``Runtime.cut_off``: Claude Code's result, Kimi's turn, a LangChain reply with nothing)
        self.cut: dict[str, bool] = {}
        self.told: dict[str | None, list[str]] = {}
        self.started = asyncio.Event()
        #: every tool each run (by id) used, its framework's own too (Claude's WebSearch,
        #: Kimi's Bash): those run outside the tool hooks (``bridge.observed``)
        self.used: dict[str, set[str]] = {}
        #: where each run (by id) keeps its files for its user, in the harness's file store
        self.folders: dict[str, tuple[Any, str]] = {}
        #: the memory context each run (by id) was given (``Runtime.pushed_context``)
        self.pushed: dict[str, str] = {}
        #: what the harness put before each run's (by id) message (``Runtime.context``)
        self.context: dict[str, str] = {}
        #: the tools the harness offered each run's model (by id): its harness tools (the
        #: built-in ones too: ``list_runs``, the schedule tools) and its framework's own, as
        #: narrowed (``Runtime.offers``) — what a CLI was offered, whose requests are not seen
        self.offered: dict[str, set[str]] = {}
        #: how many of each run's reads (:data:`READS`) are in :attr:`told` already (a run's
        #: every attempt ends: a resumed one's reads are added once)
        self.reads_told: dict[str, int] = {}
        #: the turns of a chat's own (``background.notify``) that told a background run's
        #: outcome, by run id, in the order they started: what :func:`background_reply` reads
        self.notified: list[str] = []
        record_reads()

    async def on_run_start(self, run: Any) -> None:
        if getattr(run, "notification", None) is not None and run.run_id not in self.notified:
            self.notified.append(run.run_id)  # a turn of the chat's own: a background outcome
        if run.task:  # the user's message: a later turn may cite its figures
            self.told.setdefault(run.thread, []).append(str(run.task))
        offers = getattr(run, "offers", None)
        if offers is not None:  # a harness's run (not a stand-in's): each attempt's tools
            offered = self.offered.setdefault(run.run_id, set())
            offered.update(n for n in (*run.toolbox, *run.native) if offers(n))
        events = getattr(run, "events", None)
        if events is not None and hasattr(events, "listen"):
            # a watcher (``listen``), not the run's log: a log sink is closed at every
            # attempt's end, and a warning reaches the watchers as it does a front end
            events.listen(_Warnings(self.warnings.setdefault(run.run_id, [])))
            events.listen(self.listed.watch(run.run_id))

    async def kept(self, run_id: str | None) -> dict[str, bytes]:
        """The files the run kept for its user (``query_result``'s ``save_as``, a sandbox's
        ``outputs/``), by name: read once the run ended, when the outputs are kept."""
        store, folder = self.folders.get(run_id or "", (None, ""))
        if store is None:
            return {}
        named = [n for _, n, size in await store.files(folder) if size is not None]
        return {n: data for n in named if (data := await store.read(folder, n)) is not None}

    async def on_run_end(self, run: Any, result: Any) -> None:
        harness = getattr(getattr(run, "agent", None), "harness", None)
        if harness is not None:  # a run of a harness: where its files for the user are kept
            self.folders[run.run_id] = (harness.files, run.files_folder())
        self.used.setdefault(run.run_id, set()).update(run.used)
        self.cut[run.run_id] = bool(getattr(run, "cut_off", False))
        reads = READS.get(run.run_id, [])  # read past the tool hooks: told all the same
        for read in reads[self.reads_told.get(run.run_id, 0) :]:
            self.told.setdefault(run.thread, []).append(str(read["output"]))
        self.reads_told[run.run_id] = len(reads)
        if run.pushed_context:
            self.told.setdefault(run.thread, []).append(run.pushed_context)
            self.pushed[run.run_id] = run.pushed_context
        if getattr(run, "context", None):
            self.context[run.run_id] = run.context
        if isinstance(getattr(result, "answer", None), str):  # its own answer, in its session
            self.told.setdefault(run.thread, []).append(result.answer)

    async def before_tool(self, call: ToolCall) -> None:
        self.started.set()
        self.began[id(call)] = time.time()

    async def after_tool(self, call: ToolCall, outcome: ToolOutcome) -> ToolOutcome:
        runtime = current()
        ended = time.time()
        began = self.began.pop(id(call), None)
        if outcome.output is not None:
            thread = runtime.thread if runtime is not None else None
            self.told.setdefault(thread, []).append(str(outcome.output))
        self.calls.append(
            {
                "tool": call.tool,
                "args": dict(call.args),
                "status": outcome.status.value,
                "run": runtime.run_id if runtime is not None else None,
                # when the call started and how long it took (its own latency)
                "started": began,
                "seconds": None if began is None else round(ended - began, 3),
                # what a failed call told the model, in the turn's record
                **(
                    {"error": str(outcome.output)[:ERROR_CHARS]}
                    if outcome.status.value in ("error", "timeout") and outcome.output
                    else {}
                ),
            }
        )
        return outcome


#: Each run's calls of memory's context (by run id): when, how long, how it ended — recorded
#: at the call itself, since the pipeline asks memory before it tells the hooks a run started
#: (a warning it gives then, ``memory_unavailable``, reaches no hook's listener).
MEMORY_CALLS: dict[str, list[dict[str, Any]]] = {}


def recorded_context(context: Callable[..., Any]) -> Callable[..., Any]:
    """``RunMemory.context`` with each call noted in :data:`MEMORY_CALLS` under the current
    run: its start, seconds, and whether it answered (with the sections it went without) or
    raised (its error)."""

    async def noted(self: Any, *args: Any, **kwargs: Any) -> Any:
        runtime = current()
        kept = MEMORY_CALLS.setdefault(getattr(runtime, "run_id", None) or "-", [])
        began = time.time()
        try:
            found = await context(self, *args, **kwargs)
        except BaseException as exc:
            kept.append({"started": began, "seconds": round(time.time() - began, 3), "ok": False,
                         "error": f"{type(exc).__name__}: {exc}"[:300]})  # fmt: skip
            raise
        kept.append({"started": began, "seconds": round(time.time() - began, 3), "ok": True,
                     "missing": list(getattr(found, "missing_sections", None) or ())})  # fmt: skip
        return found

    noted.__wrapped__ = context  # type: ignore[attr-defined]
    return noted


def record_memory_calls() -> None:
    """Every ``RunMemory.context`` call of this process noted (:func:`recorded_context`):
    once."""
    from trellis.harness.clients.memory import RunMemory

    if not hasattr(RunMemory.context, "__wrapped__"):
        RunMemory.context = recorded_context(RunMemory.context)  # type: ignore[method-assign]


#: Each run's calls of the harness's readers (``read_file``, ``query_result``), by run id, as
#: the harness records them (``tools.results.recorded``) — each with its tool, arguments,
#: status and what it answered before the run's ``after_tool`` hooks (the run's thread
#: was told it: :class:`Trace` adds it to ``told``, as a captured request holds it). Without
#: them a CLI's reads were in no record: Claude's two failed ``read_file`` calls in
#: advfile-02 read as a claim it made up, and what Claude or Kimi computed with
#: ``query_result`` as figures nothing gave it.
READS: dict[str, list[dict[str, Any]]] = {}


def recorded_reads(recorded: Callable[..., Any]) -> Callable[..., Any]:
    """``tools.results.recorded`` with each reader's call noted in :data:`READS` under the
    current run."""
    from trellis.harness.tools.results import failed

    async def noted(name: str, args: dict[str, Any], said: Any, **given: Any) -> Any:
        runtime = current()
        if runtime is not None:
            # one not answered (its ``before_tool`` hooks said why: ``results.decided``): failed
            unanswered = isinstance(said, ToolOutcome)
            text = str(said.output) if unanswered else said
            status = "error" if unanswered or failed(name, text) else "ok"
            READS.setdefault(runtime.run_id, []).append(
                {"tool": name, "args": dict(args), "status": status, "output": text}
            )
        # what the model reads: the answer as the run's ``after_tool`` hooks leave it
        return await recorded(name, args, said, **given)

    noted.__wrapped__ = recorded  # type: ignore[attr-defined]
    return noted


def record_reads() -> None:
    """Every reader's call of this process noted (:func:`recorded_reads`): once."""
    from trellis.harness.tools import results

    if not hasattr(results.recorded, "__wrapped__"):
        results.recorded = recorded_reads(results.recorded)  # type: ignore[assignment]


def reads_of(run_id: str | None) -> list[dict[str, Any]]:
    """A run's reads (:data:`READS`) as its turn's row keeps them: what each answered only
    when it failed (its error, cut)."""
    return [
        {k: v for k, v in r.items() if k != "output"}
        | ({"error": r["output"][:ERROR_CHARS]} if r["status"] == "error" else {})
        for r in READS.get(run_id or "", [])
    ]


class _Warnings:
    """A run's warnings as its stream gives them (``CUSTOM`` events named ``warning``)."""

    def __init__(self, kept: list[dict[str, Any]]) -> None:
        self.kept = kept

    def __call__(self, event: Any) -> None:
        data = getattr(event, "data", None) or {}
        if isinstance(data, dict) and data.get("name") == "warning":
            self.kept.append({"code": data.get("code"), "message": str(data.get("message"))[:300]})


#: The most of a failed call's error a turn's record keeps.
ERROR_CHARS: Final = 500

#: How LangGraph's own recursion limit fails a run (``GraphRecursionError``): the step limit of
#: the ``graph`` arm, a graph built by hand with no harness middleware to answer at it.
RECURSION_LIMITED: Final = "Recursion limit of "
#: The OpenAI SDK's own error for a reply its output limit cut before any text, call or
#: refusal (``ModelBehaviorError``, on chat completions).
OPENAI_CUT: Final = "finish_reason='length'"
#: How a LangChain arm's run stops at its step limit when its model, asked to answer, does not
#: (``middleware.STEP_STOPPED``, whatever the limit).
STEP_STOPPED: Final = re.compile(
    re.escape(middleware.STEP_STOPPED).replace(re.escape("{limit}"), r"\d+")
)


def limits_hit(
    error: str | None, warnings: Sequence[Mapping[str, Any]], *, cut: bool = False
) -> list[str]:
    """The limits a turn's run reached, said alike for every arm (each given the same step
    limit and reply limit in its own slot, :func:`target_of`): ``"steps"`` — its step limit
    (a ``step_limit`` warning: the harness's on a LangChain agent that answered at it, Claude
    Code's and the OpenAI SDK's ``max_turns``, Kimi's steps per turn; a LangChain agent that
    did not answer, ``middleware.STEP_STOPPED``; LangGraph's recursion limit, which fails a
    graph built by hand); ``"output"`` — a reply reached its output limit (LangChain's
    ``output_limit`` warning, or ``middleware.CUT_STOPPED`` when it did not answer; a run that
    ended with no answer for it, ``pipeline.UNANSWERED_CUT``; the OpenAI SDK's own error for a
    reply cut before any text) or ``cut``: its framework said its last reply reached the limit,
    text in it or not (Claude Code's result, Kimi's turn: ``Trace.cut``; an OpenAI reply whose
    ``finish_reason`` is ``length``, read from the wire, the SDK keeping none)."""
    codes = {w.get("code") for w in warnings}
    said = error or ""
    steps = "step_limit" in codes or RECURSION_LIMITED in said or bool(STEP_STOPPED.search(said))
    output = (
        cut
        or "output_limit" in codes
        or any(why in said for why in (middleware.CUT_STOPPED, pipeline.UNANSWERED_CUT, OPENAI_CUT))
    )
    return [name for name, hit in (("steps", steps), ("output", output)) if hit]


#: The statuses that say a model call failed on the provider's side, not the agent's:
#: bifrost-sdk's ``RETRYABLE`` (what the harness's own model calls retry on: a timeout, a
#: conflict, too many requests, a server error) and Anthropic's 529 (overloaded).
PROVIDER_STATUSES: Final = frozenset(RETRYABLE) | {529}
#: How each arm's error says the provider's status once its own retries are spent (each
#: recorded against a stand-in endpoint that answers every request with 429, 500, 503 or
#: 529): the Anthropic and OpenAI SDKs' ``Error code: 529``, Claude Code's ``API Error: 529``
#: and ``API Error: Request rejected (429)``, Kimi Code's ``"statusCode": 529``, the harness's
#: own ``the model call failed (503)``.
PROVIDER_SAID: Final = re.compile(
    r'(?:Error code: |API Error: (?:Request rejected \()?|"statusCode": |model call failed \()'
    r"(\d{3})\b"
)
#: How each arm's error says the provider never answered, or was busy, once its own retries
#: are spent, where it names no status (each recorded against a stand-in that drops every
#: connection unanswered, and against a port nothing listens on): the Anthropic and OpenAI
#: SDKs' ``Connection error.``, Claude Code's ``API Error: Connection dropped (ECONNRESET)``
#: and ``API Error: Connection refused … (ECONNREFUSED)``, Kimi Code's own codes (its
#: ``statusCode`` comes later, past where a long message is cut).
PROVIDER_GONE: Final = re.compile(
    r"^Connection error\.|API Error: Connection "
    r'|"code": "provider\.(?:connection_error|rate_limit|overloaded)"'
)
#: The most times ``--rerun-provider-failed`` runs a case (its first run among them).
MOST_ATTEMPTS: Final = 3


def provider_failed(turn: Mapping[str, Any]) -> bool:
    """Whether a turn's run failed on the model provider's side (a status among
    :data:`PROVIDER_STATUSES`, as its arm's error says it: :data:`PROVIDER_SAID`; or no answer
    at all: :data:`PROVIDER_GONE`), not the agent's. Each framework retries such a failure its
    own way first (the Anthropic and OpenAI SDKs twice within seconds, Claude Code about ten
    times over three minutes, Kimi Code as many over two, though a refused connection only
    for seconds), so a busy spell fails some arms' turns and not others': what
    ``--rerun-provider-failed`` runs again, on any arm alike. A wrong answer, a limit or a
    request the provider refused as wrong is never one."""
    if turn.get("status") == "SUCCESS":
        return False
    said = turn.get("error") or ""
    if PROVIDER_GONE.search(said):
        return True
    found = PROVIDER_SAID.search(said)
    return found is not None and int(found.group(1)) in PROVIDER_STATUSES


#: The words of an option that confirms (a schedule's "Confirm"), as a user picks it.
CONFIRMS: Final = ("confirm", "yes", "approve", "allow", "ok", "create", "set up")


#: The values of the harness's own approval of a call (allow once, for the conversation,
#: always, deny): a call asked about so is approved, never answered.
APPROVAL_CHOICES: Final = frozenset({"once", "run", "always", "reject"})


def confirmed(interrupt: Any) -> tuple[str, Any]:
    """How a user who asked for the thing answers its question: a tool's approval given; of
    options, the one that confirms; else the first option; with none, "yes"."""
    options = [o if isinstance(o, str) else (o.value or o.label) for o in interrupt.options or ()]
    labels = [
        str(o if isinstance(o, str) else (o.label or o.value)).lower()
        for o in interrupt.options or ()
    ]
    if interrupt.tool_call is not None and (
        not options or set(map(str, options)) <= APPROVAL_CHOICES
    ):
        return "approve", None  # the harness's approval of a call: approved, not answered
    for n, label in enumerate(labels):
        if any(label.startswith(w) for w in CONFIRMS):
            return "answer", options[n]
    return "answer", options[0] if options else "yes"


def said_by(result: Any) -> str:
    """What a turn's run said: its answer; or, paused on a question to its user (its own, or
    its framework's, Kimi's or Claude's), that question with its options."""
    asked = result.interrupt
    if result.status is RunStatus.PAUSED and asked is not None and asked.tool_call is None:
        options = [o if isinstance(o, str) else o.label or o.value for o in asked.options or ()]
        return "\n".join([asked.question, *options])
    return (
        result.answer if isinstance(result.answer, str) else json.dumps(result.answer, default=str)
    )


#: The longest a turn waits, after its run ended, for the background runs it left at work (a
#: sub-agent its framework ran in the background: Claude Code's ``Agent``) and for the reply
#: the harness then delivers (:func:`background_reply`).
BACKGROUND_WAIT: Final = 180.0
#: How often that wait reads the run store again.
BACKGROUND_POLL: Final = 0.5


async def background_reply(
    runs: Any,
    run_id: str | None,
    notified: Sequence[str],
    since: int = 0,
    seconds: float = BACKGROUND_WAIT,
) -> str | None:
    """The reply the harness delivers for the background runs a turn's run (``run_id``) left
    at work when it ended: each of its child runs not ended then is waited for (``seconds`` at
    most), then the turn of the chat's own that tells their outcome (``notified``, read as it
    grows: :attr:`Trace.notified`, from its ``since``-th, the first after the turn began), whose
    answer is what the agent said of it (``live.Kept.replied``). ``None``: the run left nothing
    at work, or nothing was delivered in time — the harness is not closed on work under way
    that nobody waited for."""
    if run_id is None:
        return None
    # a child paused on a person ends with no wait: only one at work is waited for
    working = [
        c.run_id
        async for c in runs.iterate(parent_run_id=run_id)
        if not c.status.final and c.status is not RunStatus.PAUSED
    ]
    if not working:
        return None
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        records = [await runs.get(r) for r in [*working, *notified[since:]]]
        children, told = records[: len(working)], records[len(working) :]
        if all(c is not None and c.status.final for c in children):
            said = [t for t in told if t is not None and t.status.final]
            if said and len(said) == len(told):
                return (
                    "\n\n".join(
                        t.output if isinstance(t.output, str) else json.dumps(t.output, default=str)
                        for t in said
                        if t.output
                    )
                    or None
                )
        await asyncio.sleep(BACKGROUND_POLL)
    return None


def said_in(requests: Sequence[dict[str, Any]], told: Sequence[str]) -> str:
    """What a conversation heard, as the scorer reads it (``context``): every captured
    request's messages, and what the harness gave its runs (``Trace.told``: the tools'
    results, the pushed contexts, the user's messages and the earlier answers). The same for
    every adapter: a CLI's own requests (Kimi's, Claude's) are not captured, so what one
    adapter is checked against must not be more than another's — the conversation so far,
    never the answer being scored (:func:`heard`)."""
    sent = [_texts(m) for q in requests for m in _not_drafts(q.get("messages") or [])]
    return "\n".join([*sent, *told])


#: How the harness's word to a model whose answer it sent back for its figures begins
#: (``middleware.FIGURES``): the message before it is that answer's draft.
SENT_BACK: Final = "Before this answer is sent:"


def _of_turn(turn: Turn, messages: Sequence[dict[str, Any]], own: bool) -> Sequence[dict[str, Any]]:
    """``messages`` after the turn's own message (its text, the last user message that holds
    it), with ``own``; else, or with no such message, every one."""
    if not own:
        return messages
    at = [n for n, m in enumerate(messages) if _role(m) == "user" and turn.text in _texts(m)]
    return messages[at[-1] + 1 :] if at else messages


def _not_drafts(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` without the drafts of the answer being scored: an answer the harness sent
    back for its figures is in the next request, before the harness's word on it, which names
    those figures — and a figure is backed neither by the draft that first stated it nor by
    the word that named it."""
    notes = {
        n
        for n, m in enumerate(messages)
        if m.get("role") == "user" and _texts(m).lstrip().startswith(SENT_BACK)
    }
    drafts = {n - 1 for n in notes if n and messages[n - 1].get("role") == "assistant"}
    return [m for n, m in enumerate(messages) if n not in notes | drafts]


#: The harness check of a ``grounded`` turn whose requests are captured: its reason's figures
#: are in what that turn's model was sent, not only in what the conversation heard earlier.
SENT: Final = "sent"
SENT_WHY: Final = "a reason's figures are in what the turn's own model call was sent"


def heard(told: Sequence[str], answer: str) -> list[str]:
    """``told`` — what a conversation's runs were given and said, in order — before the answer
    being scored: the run's end adds that answer last (``Trace.on_run_end``), and an answer
    is no evidence for its own figures."""
    if answer and told and told[-1] == answer:
        return list(told[:-1])
    return list(told)


class Heard:
    """What each conversation of a case heard so far, by its thread, as the scorer reads it
    (``context``, :func:`said_in`): its earlier scored turns' requests and what the harness
    gave its runs (``Trace.told``) — kept the same way live and when a recorded run is scored
    again (:mod:`benchmark.cost.recorded`), from what each turn's row records (``told``)."""

    def __init__(self) -> None:
        self.sent: dict[str, list[str]] = {}
        self.told: dict[str, list[str]] = {}

    def told_since(self, thread: str, told: Sequence[str]) -> list[str]:
        """What ``thread`` was told (``told``: all of it so far) since this was last asked: a
        turn's row records it."""
        kept = self.told.setdefault(thread, [])
        new = list(told[len(kept) :])
        kept.extend(new)
        return new

    def context(self, thread: str, requests: Sequence[dict[str, Any]], answer: str) -> str:
        """A scored turn's context: what ``thread`` heard before ``answer`` (its ``requests``
        too); the turn's requests are then among what a later scored turn of it heard."""
        earlier = self.sent.setdefault(thread, [])
        said = said_in(requests, [*earlier, *heard(self.told.get(thread, []), answer)])
        earlier.append(said_in(requests, []))
        return said


#: Why a case that needs code (``Case.coding``) is not run on an arm without it.
NEEDS_CODE: Final = "needs code to run: a variant with code"


def needs_code(case: Case, kind: str, variant: str) -> bool:
    """Whether ``case`` needs code that an arm of ``kind`` built as ``variant`` has not: not
    applicable there, live (:func:`run_case`) and when a recorded run is scored again."""
    return case.coding and not variants.codes(kind, variant)


#: Why a turn that only the memory service can answer was not scored in a run with memory off
#: (``Expect.needs_memory``), in the rows recorded before the owner's rule scored it — and is
#: not where its question gives no cue of another chat (``Expect.no_cue``).
MEMORY_OFF: Final = "not applicable with memory off"


def turn_score(
    turn: Turn,
    row: Mapping[str, Any],
    records: Sequence[dict[str, Any]],
    context: str,
    requests: Sequence[dict[str, Any]],
    *,
    kind: str,
    kept: Mapping[str, bytes],
    history: str,
) -> dict[str, Any]:
    """A scored turn's :func:`score` from its row (its answer, calls, the framework's own tools
    it used, ``scored_with``), its ``requests``, its conversation's ``context``, the files its
    run ``kept`` and the run's ``history`` (``thread`` or ``memory``) — the one way a turn is
    scored, live and from a recording."""
    if turn.expect is None:
        raise ValueError(f"turn {row.get('turn')} has no expectation: it is not scored")
    used = set(row["native"])
    calls = row["calls"]
    coding = bool(row["scored_with"]["coding"])
    # a command that ran (a CLI's own shell, the run's sandbox), or a file the run kept for
    # its user where code runs: what the suite wrote as "cannot" was done
    ran = any(c["tool"] in RAN_CODE and c["status"] == "ok" for c in calls)
    ran = ran or (coding and bool(kept)) or bool(used & approvals.SHELLS)
    # another chat is readable with memory on: "I cannot see that chat" is no answer there;
    # with memory off it is, where only memory gives the chat (``Expect.needs_memory``)
    if history == "memory":
        expect = replace(turn.expect, other_chat=False)
    else:
        expect = replace(turn.expect, other_chat=turn.expect.other_chat or turn.expect.needs_memory)
    if expect.other_chat and expect.reached and _sent(expect.reached, requests):
        expect = replace(expect, other_chat=False)  # it was sent: "I cannot see it" is no answer
    scored = score(
        expect, row["answer"], records, turn.text, context,
        ran=ran, searched=bool(used & WEB_SEARCH),
        # a CLI's query is in no captured request: the run's tools used say it
        queried=queried(requests) or QUERY_TOOL in used,
        # a CLI's own shell prints where the suite does not read
        unseen=kind in CLIS and bool(used & approvals.SHELLS),
        files=kept if row["scored_with"]["files_read"] else None, coding=coding,
    )  # fmt: skip
    # what the score counts besides the answer: each rule apart, so any one can be dropped
    files = kept if row["scored_with"]["files_read"] else None
    asked = [
        p.pattern
        for p in turn.sent
        if p.kind == "file" and (p.when is None or p.when == history)
        and _file_checked(p, files, coding)
        and not any(re.search(p.pattern, name, re.IGNORECASE) for name in kept)
    ]  # fmt: skip
    if asked and scored["correct"] is True:  # a pass needs the file it was asked for
        lacking = [f"the file asked for ({pattern})" for pattern in asked]
        scored |= {"correct": False, "missing": [*scored["missing"], *lacking]}
    if turn.expect.needs_memory and turn.expect.no_cue and history != "memory":
        scored |= {"correct": None, "not_applicable": MEMORY_OFF}
    if expect.kind == "table":  # what the harness did, so a miss reads as its or the model's
        from benchmark.cost import tables

        scored["harness"] = tables.harness_side(expect.value, row, requests)
    return scored


# --------------------------------------------------------------------------- running
#: The adapters a run can wrap: ``react`` (``ReAct``), ``langgraph`` (LangChain's
#: ``create_agent`` with the harness's middleware), ``graph`` (a ``StateGraph`` a LangGraph
#: team builds by hand: its tools bound, no harness middleware), ``deepagents``
#: (``create_deep_agent``), ``openai`` (the OpenAI Agents
#: SDK on the ``LLM_*`` endpoint's chat completions), ``claude`` (the Claude Agent SDK, its
#: CLI on the provider's own API) and ``kimi`` (Kimi Code over ACP, on the endpoint's model).
ADAPTERS: Final = ("react", "langgraph", "graph", "deepagents", "openai", "claude", "kimi")
#: The adapters whose CLI calls the model itself: their requests are not the suite's to see.
CLIS: Final = ("claude", "kimi")
#: The adapters whose agent calls its model itself over a chat completions endpoint (Kimi Code,
#: the OpenAI Agents SDK's client): with ``--scripted``, the scripted model is served to them
#: as one (:func:`scripted_endpoint`), never the ``LLM_*`` endpoint a real run calls.
SERVED: Final = ("kimi", "openai")
#: Why ``--scripted`` does not run the ``claude`` adapter: this suite has no stand-in for the
#: Claude Code CLI, and the real one would call a real model with whatever credentials it finds
#: (the free-conversation set's scripted cells have one: ``freeconv.fake_claude``).
NO_SCRIPTED_CLAUDE: Final = (
    "--scripted has no Claude Code CLI to run here (the real one would call a real model): "
    "run the claude adapter with --model, or freeconv's scripted Claude cells"
)
#: Claude Code's own setting for the most one reply may be (documented; it lowers a value
#: above the model's cap to the cap): the Claude arm is told there the reply limit every other
#: arm is given (:func:`reply_limit`), as Kimi is told it in ``KIMI_MODEL_MAX_OUTPUT_SIZE``.
CLAUDE_OUTPUT_ENV: Final = "CLAUDE_CODE_MAX_OUTPUT_TOKENS"
#: Where a ``kimi`` run keeps its working directory and Kimi's home (``KIMI_RUN_ROOT``), and the
#: ``kimi`` program it starts (``KIMI_BIN``).
KIMI_ROOT: Final = "build/kimi"
#: The OpenAI arm built as the SDK's ``SandboxAgent`` (:func:`sandbox_agent`): its own sandbox,
#: shell, file tools and ``Skills`` capability (``sandbox`` is ``ReAct``'s alias of ``main``,
#: ``variants.CAPABILITIES``: so not that name).
SANDBOX_AGENT: Final = "sandbox-agent"
#: Every arm but ``claude`` given a sandbox someone else provides (``sandbox(provider=)``, the
#: remote double the live tests use: :func:`remote_sandbox`) in place of the harness's own:
#: its three tools beside the agent's, ``ReAct``'s backend (``ReAct(backend=)``: on Deep
#: Agents, as ``deep``), a Deep Agent's (``sandbox().deep_agent()``), Kimi's ``Bash`` and
#: writes in it (``kimi(sandbox=)``).
#: Claude Code's shell has no such slot (only its own ``SandboxSettings``: ``host.py``).
REMOTE: Final = "main-remote"
#: The SDK's default sandbox capabilities its Chat Completions model refuses (agents 0.x):
#: ``Filesystem``'s ``apply_patch`` is a hosted tool ("Hosted tools are not supported with the
#: ChatCompletions API"), ``Compaction`` sends the Responses API's ``context_management``
#: (``AsyncCompletions.create() got an unexpected keyword argument 'context_management'``).
RESPONSES_ONLY: Final = frozenset({"filesystem", "compaction"})
#: Which client the ``SandboxAgent`` gets its sandbox from (:func:`sandbox_client`), and the
#: Docker image it runs.
SANDBOX_CLIENT_ENV: Final = "TRELLIS_BENCH_SANDBOX_CLIENT"
SANDBOX_IMAGE: Final = "python:3.12-slim"
#: Where a ``claude`` run works (``CLAUDE_RUN_ROOT``): its own folder, not this checkout.
CLAUDE_ROOT: Final = "build/claude"
#: The most a Kimi model reply may be (Kimi asks for the model's whole window by default, which
#: a provider refuses), and the window it is told — where neither the route nor LangChain knows
#: the model (:func:`kimi_limits`).
KIMI_OUTPUT: Final = "16000"
KIMI_WINDOW: Final = "200000"
#: The thinking effort Kimi Code is told on Anthropic's own API: the model's own default (Haiku
#: 5.5's, ``medium``), which every other adapter runs at — the LangChain and OpenAI arms send
#: none, Claude Code sends ``medium`` — where Kimi Code asks for ``high`` by itself on a model
#: whose efforts include it. Said in Kimi's own ``config.toml`` (:func:`kimi_effort`): its
#: ``KIMI_MODEL_THINKING_EFFORT`` forces an effort on Kimi's own provider alone (2.6.2), and
#: changes nothing on its ``anthropic`` one. One level on every adapter.
KIMI_EFFORT: Final = "medium"


def kimi_limits(
    limits: tuple[int | None, int | None], profile: Mapping[str, Any] | None = None
) -> tuple[str, str]:
    """The window and the most one reply may be that Kimi Code is told, in the order every
    other arm's model is built with them: what LangChain knows of the model (its ``profile``:
    ``gateways.routed_chat_model``, :func:`reply_limit`), else the route's own record of it
    (``ModelGateway.limits``, as ``routed_chat_model`` asks the route for a window the profile
    does not name), else the fixed figure."""
    window, output = limits
    known = profile or {}
    window = known.get("max_input_tokens") or window
    output = known.get("max_output_tokens") or output
    return str(window or KIMI_WINDOW), str(output or KIMI_OUTPUT)


def kimi_effort(home: Path) -> None:
    """Kimi Code's ``config.toml`` in ``home`` (its ``KIMI_CODE_HOME``, which the harness lays
    each user's home over) with :data:`KIMI_EFFORT` as its thinking effort (its ``[thinking]``
    table's ``effort``, what a session starts with), the rest of the file as it was. A file that
    already says it is left alone; one that says another effort is refused, not overwritten."""
    import tomllib

    config = home / "config.toml"
    given = config.read_text(encoding="utf-8") if config.exists() else ""
    thinking = tomllib.loads(given).get("thinking")
    if thinking is not None:
        if thinking.get("effort") == KIMI_EFFORT:
            return
        raise SystemExit(
            f"{config} says Kimi's thinking is {thinking}: the bench runs every adapter at the "
            f"model's own default effort ({KIMI_EFFORT}); remove its [thinking] table"
        )
    home.mkdir(parents=True, exist_ok=True)
    gap = "\n" if given and not given.endswith("\n") else ""
    config.write_text(f'{given}{gap}[thinking]\neffort = "{KIMI_EFFORT}"\n', encoding="utf-8")


def reply_limit(model: Any) -> int | None:
    """The most one reply may be that the LangChain adapters' model of ``model`` is built with
    (``gateways.routed_chat_model``, resolved to the route's chat model: the route's output
    limit where LangChain names none), which every other arm is given in its own slot: the
    OpenAI ``Agent``'s ``max_tokens`` (it sends none of its own: the endpoint's default, which
    Anthropic's does not document), Claude Code's :data:`CLAUDE_OUTPUT_ENV` (Kimi's through
    :func:`kimi_limits`, from the same profile). None for the
    scripted model, where the model has none, or where no route is configured yet (the run's
    first model call says so)."""
    if not isinstance(model, str):
        return None
    from trellis.contracts import ConfigurationError
    from trellis.harness import gateways

    routed = gateways.routed_chat_model(model)
    resolved = getattr(routed, "resolved", None)  # a RoutedChatModel: the route's chat model
    try:
        chat = resolved() if callable(resolved) else routed
    except ConfigurationError:
        return None
    limit = getattr(chat, "max_tokens", None)
    return limit if isinstance(limit, int) else None


def adapter_of(history: str, adapter: str | None) -> str:
    """The adapter a run wraps: as given, else ``react`` with memory and ``langgraph`` without
    (what ``--history`` alone always meant)."""
    return adapter or ("react" if history == "memory" else "langgraph")


async def bound_of(h: Any, adapter: str) -> list[Any]:
    """What the ``graph`` adapter binds besides its own tools, as docs/frameworks/langgraph.md
    says a graph built by hand takes them: the harness's own tools (``h.harness_tools()``: the
    memory tools, the schedule tools, ``ask_user``); none for any other adapter."""
    return await h.harness_tools() if adapter == "graph" else []


def target_of(
    model: Any,
    history: str,
    window: int | None,
    max_steps: int,
    *,
    adapter: str | None = None,
    wire: list[dict[str, Any]] | None = None,
    tools: Sequence[Any] = r.TOOLS,
    bound: Sequence[Any] = (),
    variant: str = "main",
    skilled: bool = False,
    skills: Any = None,
    system: str = r.SYSTEM,
    stand_in: bool = False,
    build: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    shell: str = "",
    sandbox: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """The agent under test, built as each framework's team builds it, with the retail tools
    declared for the harness to run (``TOOLS_ATTRIBUTE``): ``react`` — ``ReAct`` as built;
    ``langgraph`` / ``deepagents`` — ``create_agent`` / ``create_deep_agent`` with the
    harness's middleware: with memory on (``history="memory"``), no checkpointer of its own
    (memory keeps the conversation, the run its checkpoint); with memory off, or
    :data:`THREADED`, an in-process checkpointer (the framework keeps the conversation);
    ``graph`` — a ``StateGraph`` built by hand (a model node, a ``ToolNode``) with the retail
    tools and ``bound`` (the harness's own tools as LangChain tools: :func:`bound_of`) bound when
    it is built — one of ``bound`` named as one of the tools left out —, the checkpointer and no
    harness middleware, its step limit LangGraph's ``recursion_limit`` (a model call and a tool
    step a step);
    ``openai`` — an OpenAI Agents ``Agent`` on the endpoint's chat completions (``wire``
    collects each request it sends); ``claude`` — ``ClaudeAgentOptions`` on the model. With
    ``history="memory"`` the memory service is on for every adapter. ``variant``: the
    ``benchmark.cost.variants`` entry ``react`` is built as (``deep``: on Deep Agents), or
    ``deepagents`` or ``langgraph`` given a checkpointer of its own (:data:`THREADED`; as built,
    none: memory keeps the conversation), or ``deepagents`` given ``TodoListMiddleware``
    (:data:`PLANNED`, :data:`PLANNED_THREADED`).
    ``skills``: the skills the agent is given (one source, built once by the caller), where
    its framework takes them (``docs/skills.md``): ``ReAct(skills=)`` (:class:`Setup`),
    ``middleware(skills=)``, a Deep Agent's ``deep_agent(skills=)`` route (Deep Agents' own
    skills mechanism), the skill tools ``graph`` binds after its own (``skills.tools``), an
    ``Agent``'s ``skills.function_tools``, Claude's ``skills.claude`` plugin, ``kimi(skills=)``.
    ``skilled``: the agent is built as one given skills is (a Deep Agent with the route) though
    given none (a set's case with no skill); given ``skills``, it is. ``system``: the agent's
    instructions
    (the retail suite's unless another benchmark gives its own: ``benchmark.locomo``).
    ``stand_in``: a ``claude`` target on the scripted model is built only for a caller that puts
    a scripted Claude CLI in the real one's place (:func:`adapted`); otherwise it is refused.
    ``build``: a case's change to what the agent is built with (``Case.build``). ``shell``: the
    case's own shell (``Case.shell``), which the ``SandboxAgent``'s client follows. ``sandbox``:
    the :data:`REMOTE` variant's (:func:`remote_sandbox`)."""
    from trellis import skills as sk

    def built(kw: dict[str, Any]) -> dict[str, Any]:
        return build(kind, kw) if build is not None else kw

    from trellis.harness.adapters.base import TOOLS_ATTRIBUTE

    kind = adapter_of(history, adapter)
    skilled = skilled or skills is not None
    if variant == SANDBOX_AGENT and kind != "openai":
        raise SystemExit(f"the {SANDBOX_AGENT} variant is the openai adapter's")
    if variant == REMOTE and kind == "claude":
        raise SystemExit(f"the {REMOTE} variant has no claude: its shell takes no sandbox()")
    boxed = [sandbox.tools()] if sandbox is not None else []
    if kind == "react":
        from benchmark.cost.variants import VARIANTS, Setup, capable

        setup = Setup(
            system=system, model=model, window=window, max_steps=max_steps, tools=tuple(tools),
            skills=skills,
        )  # fmt: skip
        # ReAct's sandbox is its backend (so on Deep Agents)
        return capable(setup, backend=sandbox) if sandbox else VARIANTS[variant].build(setup)
    if kind in ("langgraph", "deepagents"):
        from langgraph.checkpoint.memory import InMemorySaver

        from trellis import middleware
        from trellis.harness.gateways import routed_chat_model

        chat = routed_chat_model(model) if isinstance(model, str) else model
        # a Deep Agent's skills are its route's (``deep_agent(skills=)``), a graph's the
        # middleware's
        carried = skills if kind == "langgraph" else None
        stack = middleware(max_steps=max_steps, context_window=window, skills=carried)
        # memory keeps the conversation where it is on; with it off, nothing but the framework
        # keeps the turns whole (the run store's are their questions and answers)
        threaded = variant in (THREADED, PLANNED_THREADED) or history != "memory"
        if kind == "langgraph":
            from langchain.agents import create_agent

            # with memory on, no checkpointer of its own unless threaded: memory keeps its turns
            graph = create_agent(**built({
                "model": chat, "tools": [], "system_prompt": system, "middleware": stack,
                "checkpointer": InMemorySaver() if threaded else None, "name": "complex",
            }))  # fmt: skip
        else:
            from deepagents import create_deep_agent
            from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT, SubAgent
            from langchain.agents.middleware import TodoListMiddleware

            from trellis import deep_agent

            # with memory on, no checkpointer of its own unless threaded: memory keeps its turns,
            # and the harness carries its files and todos
            saver = InMemorySaver() if threaded else None
            # a provided sandbox is its backend (``sandbox().deep_agent()``): Deep Agents' own
            # execute and file tools work in it; given skills, the route's default
            if skilled:
                route = deep_agent(sandbox, skills=skills)
            else:
                route = sandbox.deep_agent() if sandbox is not None else {}
            # Deep Agents' general-purpose helper named, as docs/frameworks/deepagents.md says a
            # team gives it the run's tools and a step limit: its default one has neither (and
            # the skills Deep Agents gives its default one)
            general: SubAgent = {
                **GENERAL_PURPOSE_SUBAGENT, "model": chat,
                "middleware": middleware(max_steps=max_steps, context_window=window),
            }  # fmt: skip
            if skilled:
                general["skills"] = route["skills"]
            if variant in (PLANNED, PLANNED_THREADED):
                stack = [TodoListMiddleware(), *stack]  # Deep Agents' planning, as a team adds it
            graph = create_deep_agent(**built({
                "model": chat, "tools": [], "system_prompt": system, "middleware": stack,
                "subagents": [general], "checkpointer": saver, "name": "complex", **route,
            }))  # fmt: skip
        setattr(graph, TOOLS_ATTRIBUTE, [*tools, *(boxed if kind == "langgraph" else [])])
        return graph, {}
    if kind == "graph":
        from langchain_core.messages import SystemMessage
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import START, MessagesState, StateGraph
        from langgraph.prebuilt import ToolNode, tools_condition

        from trellis.harness.adapters import convert
        from trellis.harness.gateways import routed_chat_model

        chat = routed_chat_model(model) if isinstance(model, str) else model
        own = convert("langchain", [t.tool for t in tools]) or []
        # the provided sandbox's tools bound as its own, in place of the harness's shell
        own += convert("langchain", sandbox._tools) if sandbox is not None else []
        named = {t.name for t in own}
        # the skill tools right after its own, then the harness's (``bound``)
        skill_tools = sk.tools(skills) if skills is not None else []
        given = {
            "model": chat, "tools": [*own, *skill_tools, *(t for t in bound if t.name not in named)],
            "system_prompt": system, "checkpointer": InMemorySaver(), "name": "complex",
        }  # fmt: skip
        changed = built(given)
        if extra := sorted(changed.keys() - given.keys()):
            raise SystemExit(f"a graph built by hand has no slot for {', '.join(extra)}")
        # the graph docs/frameworks/langgraph.md builds by hand: its model binds its tools (as
        # it is called: a model named by its route is resolved once a run calls it)
        talker, held = changed["model"], changed["tools"]
        prompt = SystemMessage(changed["system_prompt"])

        async def think(state: MessagesState) -> dict[str, Any]:
            calling = talker.bind_tools(held)
            return {"messages": [await calling.ainvoke([prompt, *state["messages"]])]}

        built_graph = StateGraph(MessagesState)
        built_graph.add_node("model", think)
        built_graph.add_node("tools", ToolNode(held))
        built_graph.add_edge(START, "model")
        built_graph.add_conditional_edges("model", tools_condition)
        built_graph.add_edge("tools", "model")
        graph = built_graph.compile(checkpointer=changed["checkpointer"], name=changed["name"])
        if boxed:
            setattr(graph, TOOLS_ATTRIBUTE, boxed)  # the sandbox the harness makes per run
        # a model step and a tool step each a graph step: ``max_steps`` model calls
        return graph, {"framework_options": {"recursion_limit": 2 * max_steps}}
    if kind == "openai":
        import httpx
        from agents import Agent, ModelSettings, OpenAIChatCompletionsModel, set_tracing_disabled
        from openai import AsyncOpenAI, DefaultAsyncHttpxClient

        from trellis.harness.settings import Settings

        set_tracing_disabled(True)  # the SDK's own tracing goes to OpenAI
        env = Settings.from_env()

        async def sent(request: httpx.Request) -> None:
            if wire is not None and request.url.path.endswith("/chat/completions"):
                body = json.loads(request.content or b"{}")
                request.extensions["kept"] = len(wire)
                wire.append({"messages": body.get("messages"), "tools": body.get("tools"),
                             "started": time.time()})  # fmt: skip

        async def came(response: httpx.Response) -> None:
            """The reply's time and usage on its request's line (read whole: it is small)."""
            at = response.request.extensions.get("kept")
            if wire is None or at is None or at >= len(wire):
                return
            ended = time.time()
            line = wire[at]
            line |= {
                "ended": ended,
                "seconds": round(ended - float(line.get("started") or ended), 3),
            }
            if "event-stream" in response.headers.get("content-type", ""):
                return  # a stream is the SDK's to read
            with contextlib.suppress(Exception):
                await response.aread()
                usage = response.json().get("usage") or {}
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                choices = response.json().get("choices") or [{}]
                line |= {
                    "input_tokens": usage.get("prompt_tokens"),
                    "output_tokens": usage.get("completion_tokens"),
                    "cached_tokens": cached,
                    # ``length``: the reply reached its output limit (the SDK keeps no reason)
                    "finish_reason": choices[0].get("finish_reason"),
                }

        # the scripted model as the endpoint it is served at (:func:`scripted_endpoint`); a
        # scripted model not served is refused, never sent to the ``LLM_*`` endpoint
        scripted = not isinstance(model, str)
        if scripted and not getattr(model, "url", ""):
            raise SystemExit("the OpenAI arm calls the scripted model served as an endpoint")
        client = AsyncOpenAI(
            base_url=model.url if scripted else env.llm_base_url,
            api_key="scripted" if scripted else env.llm_api_key or "none",
            http_client=DefaultAsyncHttpxClient(
                event_hooks={"request": [sent], "response": [came]}
            ),
        )
        name = "scripted" if scripted else str(model)
        served = OpenAIChatCompletionsModel(model=name, openai_client=client)
        # the window every LangChain arm's model has: the case's own, else what the route's
        # chat model knows of the model (``routed_chat_model``'s profile), said where the
        # harness reads a target's window (its model's ``context_window``: docs/memory.md)
        from trellis.harness.gateways import routed_chat_model

        chat = model if scripted else routed_chat_model(model)
        profile = getattr(chat, "profile", None) or {}
        served.context_window = window or profile.get("max_input_tokens")  # type: ignore[attr-defined]
        # a turn of the SDK's is one model call (with the tool calls it makes): the suite's
        # limit as it is, the model calls every other adapter is given
        given: dict[str, Any] = {"max_turns": max_steps}
        if variant == SANDBOX_AGENT:
            agent, given["run_config"] = sandbox_agent(
                served, system, reply_limit(model), skills, scripted=scripted, shell=shell
            )
        else:
            agent = Agent(**built({
                "name": "complex", "instructions": system, "model": served,
                "model_settings": ModelSettings(max_tokens=reply_limit(model)),
                "tools": sk.function_tools(skills) if skills is not None else [],
            }))  # fmt: skip
        setattr(agent, TOOLS_ATTRIBUTE, [*tools, *boxed])
        return agent, {"framework_options": given}
    if kind == "claude":
        from claude_agent_sdk import ClaudeAgentOptions

        scripted = not isinstance(model, str)
        if scripted and not stand_in:  # the real CLI would call a real model with what it finds
            raise SystemExit(NO_SCRIPTED_CLAUDE)
        # no filesystem settings (the SDK's isolation mode): by default the CLI loads the
        # CLAUDE.md of the directory it runs in, which is this checkout
        limit = reply_limit(model)  # none known: Claude Code keeps its own
        options = ClaudeAgentOptions(**built({
            # the scripted CLI is given no model: it plays its own script
            "model": None if scripted else str(model), "system_prompt": system,
            "max_turns": max_steps, "setting_sources": [], "cwd": str(work_folder("claude")),
            "env": {CLAUDE_OUTPUT_ENV: str(limit)} if limit else {},
            "plugins": [sk.claude(skills)] if skills is not None else [],
        }))  # fmt: skip
        setattr(options, TOOLS_ATTRIBUTE, list(tools))
        return options, {}
    if kind == "kimi":
        return kimi_target(
            model, tools, max_steps=max_steps, system=system, skills=skills, sandbox=sandbox
        ), {}
    raise SystemExit(f"no adapter {kind!r}: one of {', '.join(ADAPTERS)}")


def sandbox_agent(
    served: Any, system: str, limit: int | None, skills: Any, *, scripted: bool, shell: str = ""
) -> tuple[Any, Any]:
    """The OpenAI arm's :data:`SANDBOX_AGENT` variant: a ``SandboxAgent`` with the SDK's default
    capabilities (``Filesystem``, ``Shell``, ``Compaction``) that run on the Chat Completions
    API, the only one the arm's route serves (Anthropic's OpenAI-compatible endpoint has no
    Responses API): :data:`RESPONSES_ONLY` are left out, so the shell is its tool and files are
    written with it; and, where the run has skills, the SDK's own ``Skills`` capability
    (``skills.openai(src)``, as docs/skills.md prescribes); with the ``RunConfig`` its sandbox
    is made with (:func:`sandbox_client`; ``shell``: a case's own, ``Case.shell``)."""
    from agents import ModelSettings, RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.capabilities import Capabilities

    from trellis import skills as sk

    capabilities = [
        *(c for c in Capabilities.default() if c.type not in RESPONSES_ONLY),
        *([sk.openai(skills)] if skills is not None else []),
    ]
    agent = SandboxAgent(
        name="complex", instructions=system, model=served,
        model_settings=ModelSettings(max_tokens=limit), capabilities=capabilities,
    )  # fmt: skip
    client, options = sandbox_client(scripted=scripted, shell=shell)
    return agent, RunConfig(sandbox=SandboxRunConfig(client=client, options=options))


def sandbox_client(*, scripted: bool, shell: str = "") -> tuple[Any, Any]:
    """The ``SandboxAgent``'s client and its options: the SDK's Docker client on the local
    daemon (``docker.from_env()``) on :data:`SANDBOX_IMAGE`, the paid round's; ``SANDBOX_CLIENT_ENV=unix-local`` the SDK's
    ``UnixLocalSandboxClient`` instead (no isolation: this machine), which a scripted run may
    take where no Docker daemon runs. A live run on the unisolated client is refused: what it
    measures is the Docker one's — unless the case's own ``shell`` is ``local`` (the
    deliverables' "no sandbox"), which takes it; ``docker``, the Docker one."""
    import os

    chosen = {"local": "unix-local", "docker": "docker"}.get(shell) or (
        os.environ.get(SANDBOX_CLIENT_ENV) or "docker"
    )
    if chosen == "unix-local":
        if not scripted and shell != "local":
            raise SystemExit(f"{SANDBOX_CLIENT_ENV}=unix-local is for a scripted run only")
        from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

        return UnixLocalSandboxClient(), None
    if chosen != "docker":
        raise SystemExit(f"{SANDBOX_CLIENT_ENV}={chosen!r}: docker or unix-local")
    import docker
    from agents.sandbox.sandboxes.docker import DockerSandboxClient, DockerSandboxClientOptions
    from docker.errors import DockerException

    try:
        daemon = docker.from_env()
        daemon.ping()
    except DockerException as exc:
        raise SystemExit(f"the {SANDBOX_AGENT} variant needs a Docker daemon: {exc}") from exc
    return DockerSandboxClient(daemon), DockerSandboxClientOptions(image=SANDBOX_IMAGE)


def remote_sandbox() -> Any:
    """The :data:`REMOTE` variant's sandbox: ``sandbox()`` on the remote double
    (``tests.support.remote_sandbox``), its disk a folder of the process's own, removed at exit."""
    import atexit
    import shutil
    import tempfile

    from tests.support.remote_sandbox import RemoteSandboxes

    from trellis import sandbox

    root = Path(tempfile.mkdtemp(prefix="trellis-remote-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    return sandbox(RemoteSandboxes(root))


def adapted(target: Any, adapt: Callable[[Any], Any] | None, model: Any, kind: str) -> Any:
    """``target`` changed by ``adapt`` before it is wrapped (a scripted CLI put in the real
    one's place): a ``claude`` target on the scripted model with no CLI of its own put in is
    refused, so the real Claude Code CLI never starts on a scripted run."""
    if adapt is not None:
        target = adapt(target)
    if kind == "claude" and not isinstance(model, str) and not getattr(target, "cli_path", None):
        raise SystemExit(NO_SCRIPTED_CLAUDE)
    return target


def work_folder(kind: str) -> Path | None:
    """The run's own working folder (made if missing) for an adapter with a shell of its own:
    what it saves there for the user, the suite approves (``approvals.approvable``)."""
    roots = {"kimi": ("KIMI_RUN_ROOT", KIMI_ROOT), "claude": ("CLAUDE_RUN_ROOT", CLAUDE_ROOT)}
    return _working(*roots[kind]) if kind in roots else None


def _working(variable: str, default: str) -> Path:
    import os

    folder = Path(os.environ.get(variable) or default).resolve() / "cwd"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def kimi_target(
    model: Any,
    tools: Sequence[Any],
    *,
    max_steps: int | None = None,
    system: str = r.SYSTEM,
    skills: Any = None,
    sandbox: Any = None,
) -> Any:
    """Kimi Code (``kimi()``) on the ``LLM_*`` endpoint's model: Anthropic's own API through
    Kimi's ``anthropic`` provider, any other endpoint through its ``openai`` one; or the scripted
    model (``--scripted``) behind the endpoint :func:`scripted_endpoint` serves. No system
    prompt crosses ACP: the suite's instructions are the AGENTS.md of a working directory of its
    own. ``max_steps``: Kimi's own step limit per turn (``KIMI_LOOP_MAX_STEPS_PER_TURN``), the
    suite's step limit as every other adapter is given it in its own slot. ``system``: the
    instructions that AGENTS.md holds (the retail suite's unless given). ``skills``: its
    skills (``kimi(skills=)``). ``sandbox``: where its ``Bash`` and writes go (``kimi(sandbox=)``)."""
    import os
    from urllib.parse import urlsplit

    from trellis.harness.adapters.acp import kimi
    from trellis.harness.adapters.base import TOOLS_ATTRIBUTE

    root = Path(os.environ.get("KIMI_RUN_ROOT") or KIMI_ROOT).resolve()
    cwd = _working("KIMI_RUN_ROOT", KIMI_ROOT)
    (cwd / "AGENTS.md").write_text(system)
    scripted = not isinstance(model, str)
    base = model.url if scripted else os.environ.get("LLM_BASE_URL", "")
    anthropic = urlsplit(base).hostname == "api.anthropic.com"
    name = "scripted" if scripted else model
    if scripted:
        window, output = kimi_limits((None, None))
    else:
        from trellis.harness.gateways import _limits_of, _profile_of  # the route's, asked once

        window, output = kimi_limits(_limits_of(model), _profile_of(model))
    if anthropic and not scripted:
        kimi_effort(root / "home")
    env = {
        "KIMI_MODEL_PROVIDER_TYPE": "anthropic" if anthropic else "openai",
        "KIMI_MODEL_BASE_URL": "https://api.anthropic.com" if anthropic else base,
        "KIMI_MODEL_API_KEY": "scripted" if scripted else os.environ.get("LLM_API_KEY") or "none",
        "KIMI_MODEL_NAME": name,
        "KIMI_MODEL_MAX_CONTEXT_SIZE": window,
        "KIMI_MODEL_MAX_OUTPUT_SIZE": output,
        "KIMI_MODEL_CAPABILITIES": "image_in",
        "KIMI_CODE_HOME": str(root / "home"),
        "KIMI_CODE_NO_AUTO_UPDATE": "1",
        **({"KIMI_LOOP_MAX_STEPS_PER_TURN": str(max_steps)} if max_steps else {}),
    }
    agent = kimi(
        model=name, cwd=str(cwd), env=env, command=os.environ.get("KIMI_BIN", "kimi"),
        skills=skills, sandbox=sandbox,
    )  # fmt: skip
    object.__setattr__(agent, TOOLS_ATTRIBUTE, list(tools))  # a frozen dataclass
    return agent


class Accounted(runner.Meter):
    """What the harness accounted to the run's budget while it is current (``budget.account``,
    every adapter's path; :func:`~benchmark.cost.run.metered`): the meter of the adapters whose
    calls are not LangChain's, each reply also added to the run's :class:`Spend`."""

    def __init__(self, spend: Spend) -> None:
        super().__init__()
        self.spend = spend
        self.requests: list[dict[str, Any]] = []

    def accounted(
        self,
        input_tokens: int,
        output_tokens: int,
        cached: int,
        written: int,
        calls: int,
        *,
        written_1h: int = 0,
    ) -> None:
        super().accounted(
            input_tokens, output_tokens, cached, written, calls, written_1h=written_1h
        )
        self.spend.add(input_tokens, output_tokens, cached, written, calls, written_1h=written_1h)


async def scripted_endpoint(model: Any, sent: list[dict[str, Any]]) -> Any:
    """The scripted model behind a chat completions endpoint of this process, for a CLI that
    calls its model itself (Kimi): ``tests.support.kimi``'s, each request it is sent kept in
    ``sent`` (what the turn's harness checks read). Stopped by :func:`scripted_detached`."""
    from tests.support.kimi import PlannedEndpoint, answered_by

    endpoint = await PlannedEndpoint(turns=answered_by(model)).attached()
    endpoint.requests = sent
    return endpoint


async def scripted_detached() -> None:
    """The endpoints :func:`scripted_endpoint` served, stopped (this event loop's server)."""
    from tests.support.kimi import detached

    await detached()


def scripted_model(case: Case, *, keyed: bool = False, coding: bool = False) -> Any:
    """The existing scripted chat model (``tests.support.chat_model``), replaying the case's
    gold calls and reference answers: proves the pipeline, not a model. A ``keyed`` case's
    (or any, ``keyed``) answers each call by the message it answers (``KeyedChatModel``): a CLI
    resumed after a pause is asked again (told to repeat the paused call), which a script in
    order would answer with the next call's turn. Each reply reports the request it was sent
    as its input tokens, counted as the harness counts one, and 50 out. ``coding``: the run
    has code, so a ``cannot`` turn answers done (:func:`said`)."""
    from tests.support.chat_model import KeyedChatModel, ScriptedChatModel

    if case.keyed or keyed:
        script = [
            (
                t.text,
                [
                    *(list(rnd) for rnd in t.calls),
                    said(t, coding=coding),
                ],
            )
            for t in case.turns
        ] + [
            (
                task,
                [
                    list(x) if isinstance(x, tuple) and x and isinstance(x[0], tuple) else x
                    for x in rounds
                ],
            )
            for task, rounds in case.helpers
        ]
        return KeyedChatModel(turns=[], script=script, spends=(None, 50), repeats=True)
    # an answer sent back for its figures is given again: the script computes nothing
    return ScriptedChatModel(turns=case.script(coding=coding), spends=(None, 50), repeats=True)


#: A memory job that has not ended (``trellis.memory.models.JobStatus``).
WORKING: Final = frozenset({"PENDING", "RUNNING", "RETRYING"})
#: The jobs a context does not wait for: what they make is read by no chat (the archive stages
#: each message some time after it was said: waited for, every new chat began 30 s late).
NOT_READ: Final = "archive."
#: The longest a turn of another conversation waits for memory's jobs, in seconds.
JOBS_WAIT: Final = 30.0


def _job_ids(answer: Any) -> list[str]:
    """The jobs a write's answer names, wherever it names them: its own ``job_ids``, and each
    acknowledgement's of a batch (``POST /v1/messages`` answers ``{"messages": [{...,
    "job_ids": [...]}]}`` — read at the top alone, no job of a turn's messages was waited for)."""
    if isinstance(answer, list):
        return [j for part in answer for j in _job_ids(part)]
    if not isinstance(answer, dict):
        return []
    own = [j for j in answer.get("job_ids") or [] if isinstance(j, str)]
    return own + [j for k, v in answer.items() if k != "job_ids" for j in _job_ids(v)]


class Queued:
    """The memory service's jobs a suite's writes queued, while it is entered: a write is
    answered before its job has run (202, with the job's id), and a turn of another
    conversation begins once those jobs have ended (:meth:`settled`) — a person changes chat
    in seconds, the suite in a fraction of one, so what the earlier chat recorded was not in
    memory yet for the adapters that answer fastest. ``kind`` is the transport watched (the
    memory client's own unless a test gives one)."""

    def __init__(self, kind: Any = None) -> None:
        if kind is None:
            from trellis.memory.transport import Transport

            kind = Transport
        self.kind = kind
        self.jobs: list[tuple[Any, Any, str]] = []  # the transport, the scope, the job's id
        self._own = kind.request

    def __enter__(self) -> Queued:
        own, jobs = self._own, self.jobs

        async def request(transport: Any, method: str, path: str, **given: Any) -> Any:
            found = await own(transport, method, path, **given)
            jobs.extend((transport, given.get("scope"), j) for j in _job_ids(found))
            return found

        self.kind.request = request
        return self

    def __exit__(self, *_: object) -> None:
        self.kind.request = self._own

    async def settled(self, seconds: float = JOBS_WAIT, pause: float = 0.2) -> None:
        """Wait until every job queued so far has ended (done or failed: nothing more comes
        of it), ``seconds`` at most; then they are forgotten."""
        until = time.monotonic() + seconds
        while self.jobs and time.monotonic() < until:
            working = []
            for transport, scope, job in self.jobs:
                try:
                    found = await self._own(transport, "GET", f"/v1/jobs/{job}", scope=scope)
                except Exception:  # a job the service no longer knows
                    continue
                # the archive's copy of a message is no part of any context, and is made later
                archived = str(found.get("task_name") or "").startswith(NOT_READ)
                if found.get("status") in WORKING and not archived:
                    working.append((transport, scope, job))
            self.jobs[:] = working
            if working:
                await asyncio.sleep(pause)
        self.jobs.clear()


#: The suite's watch of the memory service's jobs, once a case with memory on has begun
#: (:func:`watched`): the process's one, as the memory client's transport is.
_WATCH: dict[str, Queued] = {}


def watched(h: Harness) -> Queued | None:
    """The watch of memory's jobs (:class:`Queued`), begun at the first case of a harness
    with memory on; ``None`` for one without."""
    if h.memory is None:
        return None
    if "jobs" not in _WATCH:
        _WATCH["jobs"] = Queued().__enter__()
    return _WATCH["jobs"]


async def run_case(
    h: Harness,
    case: Case,
    *,
    model: Any,
    history: str,
    window: int | None,
    max_steps: int,
    run_seconds: float | None,
    spend: Spend,
    tag: str,
    adapter: str | None = None,
    agent_id: str | None = None,
    variant: str = "main",
    system: str = r.SYSTEM,
    base_tools: Sequence[Any] = r.TOOLS,
    skills: Any = None,
    without: Collection[str] = (),
    adapt: Callable[[Any], Any] | None = None,
    trace: Trace | None = None,
    conversations: str = "",
    framework_options: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One case's conversation: its row and every request it made (``agent_id``: the wrapped
    agent's id, one per case unless given — a learning-over-time run gives one for all). A
    turn sent while the one before it works (``Turn.mode``) runs beside it: the two share
    their requests (the model is one), and each keeps its own run's calls. Another set may
    give its own instructions (``system``) and tools (``base_tools``, the retail ones unless
    given), its ``skills`` (given where its framework takes them: :func:`target_of`), the
    features the agent is ``without`` (memory off:
    ``{"memory"}``) and ``adapt``: the built target changed before it is wrapped (the
    scripted Claude CLI in the real one's place). ``conversations``: a run's own mark in its
    conversations' names (never in a user's or agent's id), so a run on an earlier run's tag
    continues none of that run's chats."""
    w = r.world()
    w.reset()
    jobs = watched(h)
    if case.skills:  # the case's own skills, the user's, in place of the run's
        from benchmark.cost import tables

        skills = tables.skills_of(case.skills)
    from benchmark.cost import adversarial, longtasks

    adversarial.FILES.clear()  # the suite's file store starts empty for each case
    trace = trace if trace is not None else Trace()
    kind = adapter_of(history, adapter)
    found: dict[str, Any] = {
        "case": case.id,
        "category": case.category,
        "tier": case.tier,
        "edges": list(case.edges),
        "history": history,
        "adapter": kind,
        "variant": variant,
        "stopped": None,
        "turns": [],
    }
    if not applies(case, kind, variant):
        return found | {"not_applicable": case.only_because or f"only {case.adapters}"}, []
    coding = variants.codes(kind, variant)
    scripted = not isinstance(model, str)
    if needs_code(case, kind, variant):
        return found | {"not_applicable": NEEDS_CODE}, []
    if not coding:  # the harness's shell off on every arm, as ReAct's own variants say it
        without = {*without, "code"}
    remote = remote_sandbox() if variant == REMOTE else None
    if case.shell:  # its commands run for real, the scripted model's too
        deliverables.install(case.shell)
    elif coding and remote is None:
        deliverables.install("")  # the harness's own, not an earlier deliverables case's
        variants.give_code(model)  # the scripted model's shell is a fake: no command is run
    if case.scripted and not scripted:
        return found | {
            "not_applicable": "its calls are the scripted model's (malformed, looping)"
        }, []
    wire: list[dict[str, Any]] = []
    if kind in SERVED and not isinstance(model, str):  # the scripted model: the agent calls it
        # Kimi's requests are kept from the endpoint, the OpenAI arm's by its own client's hooks
        model = await scripted_endpoint(model, wire if kind == "kimi" else [])
    #: a CLI calling a real model itself: what it sends is not seen (only what it was given)
    unseen = kind in CLIS and isinstance(model, str)
    bound = [t for t in await bound_of(h, kind) if coding or t.name != EXEC]
    target, options = target_of(
        model, history, case.window or window, max_steps, adapter=kind, wire=wire,
        tools=(*base_tools, *case.tools), bound=bound, variant=variant, skills=skills,
        system=system, stand_in=adapt is not None, build=case.build, shell=case.shell,
        sandbox=remote,
    )  # fmt: skip
    target = adapted(target, adapt, model, kind)

    def fresh() -> Any:
        """The agent built anew, as a process that starts after the run's died builds it."""
        again, _ = target_of(
            model, history, case.window or window, max_steps, adapter=kind, wire=wire,
            tools=(*base_tools, *case.tools), bound=bound, variant=variant, skills=skills,
            system=system, stand_in=adapt is not None, build=case.build, shell=case.shell,
            sandbox=remote,
        )  # fmt: skip
        return adapted(again, adapt, model, kind)

    own_hooks = list(case.hooks()) if case.hooks is not None else []
    if without:
        options = {**options, "without": {*options.get("without", ()), *without}}
    if framework_options:  # the framework's own (an OpenAI Agents session, one per chat)
        given = {**options.get("framework_options", {}), **framework_options}
        options = {**options, "framework_options": given}
    # each variant its own agent: a worker claims queued runs by agent id, so two variants on
    # one run store (agent-runs) would take each other's runs
    named = kind if variant == "main" else f"{kind}-{variant}"
    agent = h.wrap(
        target, id=agent_id or f"complex-{named}-{case.id}", hooks=[trace, *own_hooks],
        run_timeout=run_seconds,
        **options,
    )  # fmt: skip
    records: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    stopped = None
    ui = deliverables.UI(agent) if case.shell else None

    def user_of(t: Turn) -> str:
        """The turn's user, kept to this run and this case: a case's chats share what it
        remembers, and no other case's (nor an earlier run's) leak into it."""
        return f"{t.user or runner.USER}-{tag}-{case.id}"

    #: what each turn's run (by id) went through: ``asks`` (it paused for an approval),
    #: ``restarts`` (its worker died and another finished it)
    happened: dict[int, set[str]] = {}
    #: the read-only commands each turn (by id) was resumed past, approved
    approved: dict[int, list[str]] = {}
    #: each restart turn's queued run (by the turn's id)
    handles: dict[int, Any] = {}
    #: what each turn's run paused on and was answered (by the turn's id)
    paused: dict[int, list[dict[str, Any]]] = {}
    #: a turn's approval its run did not use (the model asked the user first), by its
    #: conversation: given at the conversation's next turn, once, where its run pauses
    unused: set[str] = set()

    #: what each conversation heard so far, as the scorer reads it (and the run records it)
    heard_by = Heard()

    def conversation(t: Turn) -> str:
        return f"cx-{tag}-{conversations + '-' if conversations else ''}{case.id}-{t.thread}"

    async def taken_over(t: Turn) -> Any:
        """The turn's run queued and run by a worker that dies mid-run (a tool raises
        ``longtasks.WorkerDied``: nothing more is written), then finished by another worker —
        another harness sharing only the run store, whose claim loop takes the run once the
        store gives it out again."""
        handle = handles[id(t)] = await agent.start(t.text, user=user_of(t), thread=conversation(t))
        return await worked(t, handle)

    async def worked(t: Turn, handle: Any) -> Any:
        """The queued run worked to its pause or end (:func:`taken_over`), again after an
        approval."""
        from trellis.runs import Job

        worker = h.worker([agent])
        claimed = await h.runs.claim(worker.worker_id, [agent.id], lease_seconds=RESTART_LEASE)
        assert claimed is not None
        job = Job(
            record=claimed.run, worker_id=worker.worker_id, lease_seconds=RESTART_LEASE,
            store=h.runs,
        )  # fmt: skip
        try:
            await agent.execute(job)
        except BaseException as exc:
            if not longtasks.WorkerDied.within(exc):
                raise
            other = Harness(
                config=h.settings, memory=None if history == "memory" else False, runs=h.runs,
                gateway=False,
            )  # fmt: skip
            try:
                again = other.wrap(
                    target, id=agent.id, hooks=[trace], run_timeout=run_seconds, **options
                )
                # a worker process's claim loop: it keeps asking, and takes the run once the
                # store gives it out again — at once on the in-process store, once agent-runs'
                # ticker queued it again after the dead worker's lease lapsed (a backoff on)
                taking = other.worker([again])
                claiming = asyncio.create_task(taking.run())
                try:
                    result = await handle.result(wait=run_seconds)
                finally:
                    taking.stop()  # paused or ended: nothing left to claim
                    await claiming
                if (await handle.status()).attempt > claimed.run.attempt:
                    happened.setdefault(id(t), set()).add("restarts")
            finally:
                await other.aclose()
            return result
        return await handle.result(wait=run_seconds)

    async def decided(t: Turn, result: Any) -> Any:
        """The person's decision on the run's first pause (``Turn.decide``), kept in the row
        (``paused``); ``restart``: the run's process is gone while it waits — another harness
        on the same run store, the agent built anew, approves it."""
        asked_ = result.interrupt
        happened.setdefault(id(t), set()).add("asks")
        decision, value = t.decide or "approve", t.answer
        if decision == "answer" and value is None:
            decision, value = confirmed(asked_)
        paused.setdefault(id(t), []).append({
            "question": str(asked_.question or asked_.reason or "")[:300],
            "tool": asked_.tool_call.tool if asked_.tool_call is not None else None,
            "decision": t.decide, "answer": value,
        })  # fmt: skip
        if decision != "restart":
            given = {"answer": value} if decision in ("answer", "edit") else {}
            result = await agent.resume(asked_.interrupt_id, decision, reviewer=REVIEWER, **given)
            for _ in range(APPROVALS if decision in ("approve", "answer", "edit") else 0):
                if not (result.status is RunStatus.PAUSED and result.interrupt):
                    break  # a later pause (a call asked about again, edited): approved, kept
                later = result.interrupt
                paused[id(t)].append({
                    "question": str(later.question or later.reason or "")[:300],
                    "tool": later.tool_call.tool if later.tool_call is not None else None,
                    "decision": "approve", "answer": None,
                })  # fmt: skip
                result = await agent.resume(later.interrupt_id, "approve", reviewer=REVIEWER)
            return result
        other = Harness(
            config=h.settings, memory=None if history == "memory" else False, runs=h.runs,
            gateway=False,
        )  # fmt: skip
        try:
            again = other.wrap(
                fresh(), id=agent.id, hooks=[trace, *own_hooks], run_timeout=run_seconds,
                **options,
            )  # fmt: skip
            result = await again.resume(asked_.interrupt_id, "approve", reviewer=REVIEWER)
            happened.setdefault(id(t), set()).add("restarts")
            for _ in range(APPROVALS):
                if not (result.status is RunStatus.PAUSED and result.interrupt):
                    break
                result = await again.resume(
                    result.interrupt.interrupt_id, "approve", reviewer=REVIEWER
                )
        finally:
            await other.aclose()
        return result

    async def anew(t: Turn) -> Any:
        """The turn asked of another harness sharing only the run store, the agent built anew
        (``Turn.rebuilt``): a service restarted between this turn and the one before."""
        other = Harness(
            config=h.settings, memory=None if history == "memory" else False, runs=h.runs,
            gateway=False,
        )  # fmt: skip
        try:
            again = other.wrap(
                fresh(), id=agent.id, hooks=[trace, *own_hooks], run_timeout=run_seconds,
                **options,
            )  # fmt: skip
            return await again.run(t.text, user=user_of(t), thread=conversation(t))
        finally:
            await other.aclose()

    async def asked(t: Turn) -> Any:
        if t.rebuilt:
            return await anew(t)
        if t.restart:
            result = await taken_over(t)
        else:
            result = await agent.run(
                t.text,
                user=user_of(t),
                thread=conversation(t),
                mode=t.mode or "queue",
            )
        if t.decide and result.status is RunStatus.PAUSED and result.interrupt:
            result = await decided(t, result)
        # every approval the turn asks for is given: a turn may ask once per call (histx-03,
        # live: two of the user's statements forgotten, two asks), never past APPROVALS; the
        # conversation's previous turn's, unused there, once (bf2-cantdo-02: the model asked
        # the period first, and scheduled the next turn)
        carried = conversation(t) in unused and not t.approve
        unused.discard(conversation(t))
        for _ in range(APPROVALS if t.approve else int(carried)):
            if not (result.status is RunStatus.PAUSED and result.interrupt):
                break
            happened.setdefault(id(t), set()).add("asks")
            asked_about = result.interrupt.interrupt_id
            result = await agent.resume(asked_about, "approve", reviewer=REVIEWER)
            if t.restart and result.status is RunStatus.QUEUED:  # a worker goes on with it
                result = await worked(t, handles[id(t)])
        if t.approve and "asks" not in happened.get(id(t), ()):
            unused.add(conversation(t))
        for _ in range(APPROVALS):  # a question answered as the user would (``Turn.confirm``)
            if not (t.confirm and result.status is RunStatus.PAUSED and result.interrupt):
                break
            asked_ = result.interrupt
            decision, value = confirmed(asked_)
            paused.setdefault(id(t), []).append({
                "question": str(asked_.question or asked_.reason or "")[:300],
                "options": [str(o if isinstance(o, str) else (o.value or o.label)) for o in asked_.options or ()],
                "tool": asked_.tool_call.tool if asked_.tool_call is not None else None,
                "decision": decision, "answer": value,
            })  # fmt: skip
            given = {"answer": value} if decision == "answer" else {}
            result = await agent.resume(asked_.interrupt_id, decision, reviewer=REVIEWER, **given)
        # a shell command that only reads, or saves only inside the run's own folder, is
        # approved, as a user reading it would; any other pause stays one
        result, approved[id(t)] = await approvals.approved_reads(
            agent, result, REVIEWER, work_folder(kind)
        )
        if _shell_paused(result):  # a command that writes, left for a person to approve
            happened.setdefault(id(t), set()).add("asks")
        return result

    i = 0
    while i < len(case.turns):
        t = case.turns[i]
        beside = case.turns[i + 1] if i + 1 < len(case.turns) else None
        together = [t] if beside is None or beside.mode is None else [t, beside]
        if i and t.thread != case.turns[i - 1].thread:
            # another conversation, later: what the earlier one recorded has reached memory
            # — sent (the harness's writes), and worked through there (the service's jobs)
            await h.writes.drain()
            if jobs is not None:
                await jobs.settled()
        for _ in range(t.ticks):
            w.tick()
        trace.calls = []
        trace.used = {}
        trace.started.clear()
        wire.clear()
        on_langchain = kind in runner.LANGCHAIN_ADAPTERS
        captured: Captured | Accounted = Captured(spend) if on_langchain else Accounted(spend)
        began = time.monotonic()
        started = datetime.now(UTC).isoformat()
        spent = spend.usd
        ended: list[tuple[str, str, str | None, str | None, str | None]] = []
        notified = len(trace.notified)
        try:
            if spend.reached:
                raise SpendCapReached(f"spend cap ${spend.cap} reached (${spend.usd:.4f})")
            try:
                with runner.metered(captured, adapter=kind):
                    first = asyncio.create_task(asked(t))
                    tasks = [first]
                    if len(together) == 2:
                        # the second message once the first run works (its first tool call)
                        waiting = asyncio.create_task(trace.started.wait())
                        await asyncio.wait({first, waiting}, return_when=asyncio.FIRST_COMPLETED)
                        waiting.cancel()
                        tasks.append(asyncio.create_task(asked(together[1])))
                    results = await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                if isinstance(captured, Accounted):
                    captured.requests = list(wire)
            for result in results:
                if isinstance(result, SpendCapReached):
                    raise result
                if isinstance(result, BaseException):
                    ended.append(
                        (
                            "",
                            "RAISED",
                            f"{type(result).__name__}: {result}"[:300],
                            None,
                            type(result).__name__,
                        )
                    )
                    continue
                answer = said_by(result)
                # what the harness delivers for the background work the turn left at work
                later = await background_reply(h.runs, result.run_id, trace.notified, notified)
                if later:
                    answer = f"{answer}\n\n{later}" if answer else later
                error = result.error.message[:300] if result.error is not None else None
                code = result.error.code if result.error is not None else None
                ended.append((answer or "", result.status.value, error, result.run_id, code))
        except SpendCapReached as exc:
            ended = [("", "STOPPED", str(exc), None, None) for _ in together]
        if spend.reached and any((e[2] or "").find("spend cap") >= 0 for e in ended):
            stopped = next(e[2] for e in ended if (e[2] or "").find("spend cap") >= 0)
        seconds = round(time.monotonic() - began, 3)
        # an OpenAI reply the output limit cut (its finish reason, on the turn's wire)
        cut_on_wire = any(line.get("finish_reason") == "length" for line in wire)
        for n, (turn, (answer, status, error, run_id, code)) in enumerate(
            zip(together, ended, strict=True)
        ):
            calls = [
                {k: v for k, v in c.items() if k != "run"}
                for c in trace.calls
                if len(together) == 1 or c.get("run") == run_id
            ]
            kept = await trace.kept(run_id)
            # the files the run's command made, as a UI gets them (its ``file`` events, urls)
            delivered = (
                await ui.checked(user_of(turn), trace.listed.by_run.get(run_id or "", []))
                if ui is not None and turn.calls
                else None
            )
            row: dict[str, Any] = {
                "turn": i + n,
                "thread": turn.thread,
                "user": user_of(turn),
                "mode": turn.mode,
                "text": turn.text,
                "ticks": turn.ticks,
                "answer": answer,
                "status": status,
                "error": error,
                # the error's own code (the harness's, else the exception's): :func:`provider_failed`
                "error_code": code,
                "calls": calls,
                # the harness's readers' calls (in ``calls`` too: the run's tool hooks see them)
                "reads": reads_of(run_id),
                "approved": approved.get(id(turn), []),
                "paused": paused.get(id(turn), []),
                # every warning the turn's run gave once its hooks started (the figure
                # check's, ...), and memory's context calls themselves (asked before that)
                "warnings": trace.warnings.get(run_id or "", []),
                # the step limit or reply limit it reached, alike on every arm
                "limits": limits_hit(
                    error,
                    trace.warnings.get(run_id or "", []),
                    cut=trace.cut.get(run_id or "", False) or (n == 0 and cut_on_wire),
                ),
                "memory_calls": MEMORY_CALLS.get(run_id or "", []),
                # the framework's own tools the run used (its WebSearch, its Bash)
                "native": sorted(trace.used.get(run_id or "", set()) - {c["tool"] for c in calls}),
                # the files the run kept for its user, each with its size
                "files": {name: len(data) for name, data in kept.items()},
                **({"delivered": delivered} if delivered is not None else {}),
                "input_tokens": captured.input_tokens if n == 0 else 0,
                "output_tokens": captured.output_tokens if n == 0 else 0,
                "cached_tokens": captured.cached_tokens if n == 0 else 0,
                "cache_written_tokens": captured.written_tokens if n == 0 else 0,
                "cache_written_1h_tokens": captured.written_1h_tokens if n == 0 else 0,
                # what the turn's model calls cost (a turn beside it shares them: the first's)
                "usd": round(spend.usd - spent, 6) if n == 0 else 0.0,
                "model_calls": captured.calls if n == 0 else 0,
                "seconds": seconds,
                "started": started,
                # the memory context the turn's run was given (what memory attached)
                "pushed_context": trace.pushed.get(run_id or ""),
                "run_id": run_id,
                "checks": checked(
                    turn,
                    status,
                    None if unseen else captured.requests,
                    captured.calls,
                    calls=calls,
                    history=history,
                    happened=happened.get(id(turn), ()),
                    # the scripted model writes no code: where only code makes the file (a
                    # variant with a sandbox, which has no ``save_as``), it is not checked
                    files=None if coding and scripted else kept,
                    coding=coding,
                    answer=answer,
                    adapter=kind,
                    native=trace.used.get(run_id or "", set()),
                    delivered=delivered,
                    told=trace.context.get(run_id or "", ""),
                ),
            }
            if turn.uses:  # the feature's use, apart from the score and the checks
                offered, answered = tools_in(captured.requests)
                # its calls, its framework's own tools it used, and the calls whose results its
                # model was sent (a framework's state tools, which no tool hook sees)
                row["feature_used"] = feature_used(turn.uses, calls, {*row["native"], *answered})
                # offered at all: in a request's tools, or (a CLI's) as the harness narrowed them
                row["feature_offered"] = feature_used(
                    turn.uses, [], {*offered, *trace.offered.get(run_id or "", set())}
                )
            # every input the scorer reads that no other record holds, so that any turn is
            # scored again from the run's files alone (:mod:`benchmark.cost.recorded`): what
            # its conversation was told since the last turn of it, each kept file's bytes,
            # and whether code ran in the run and its files were read
            row["told"] = heard_by.told_since(turn.thread, trace.told.get(conversation(turn), []))
            row["kept"] = {name: base64.b64encode(data).decode() for name, data in kept.items()}
            row["happened"] = sorted(happened.get(id(turn), ()))
            # the scripted model writes no code: the file code makes is not read
            row["scored_with"] = {"coding": coding, "files_read": not (coding and scripted)}
            if turn.expect is not None:
                row["expect"] = _expect_row(turn.expect)
                said = heard_by.context(turn.thread, captured.requests, answer)
                row["score"] = turn_score(
                    turn, row, records, said, captured.requests, kind=kind, kept=kept,
                    history=history,
                )  # fmt: skip
                if (
                    turn.expect.kind == "grounded"
                    and captured.requests
                    and not row["score"].get("not_applicable")
                ):
                    # a harness check, apart from the score: what an earlier turn fetched is
                    # still what a follow-up's model is sent (ADV-7) — read where the
                    # requests are captured, so never a part of one adapter's accuracy alone;
                    # none on a turn not applicable (memory off: its figures are memory's)
                    unsent = ungrounded(answer, said_in(captured.requests, []), turn.text)
                    row["checks"].append(
                        {"check": SENT, "ok": not unsent, "why": SENT_WHY, "found": unsent}
                    )
            records.append(row)
            requests += [
                {"case": case.id, "turn": i + n, "call": c, **q}
                for c, q in enumerate(captured.requests)
            ]
        i += len(together)
        if stopped:
            break
    return found | {"stopped": stopped, "turns": records}, requests


#: What a framework answers a call of a tool it does not have (LangChain's, Deep Agents').
NOT_A_TOOL: Final = re.compile(r"is not a valid tool|tool .* not found", re.IGNORECASE)


def tools_in(requests: Sequence[Mapping[str, Any]]) -> tuple[set[str], set[str]]:
    """The tools a turn's requests offered the model, and those whose result the model was
    sent (a tool message naming it, not the framework's word that it has no such tool)."""
    offered: set[str] = set()
    answered: set[str] = set()
    for q in requests:
        for t in q.get("tools") or ():
            name = (
                t if isinstance(t, str) else (t.get("function") or {}).get("name") or t.get("name")
            )
            if name:
                offered.add(str(name))
        named = {
            c.get("id"): (c.get("function") or {}).get("name") or c.get("name")
            for m in q.get("messages") or ()
            for c in m.get("tool_calls") or ()
            if isinstance(c, dict)
        }  # an OpenAI tool message names its call only
        for m in q.get("messages") or ():
            name = m.get("name") or named.get(m.get("tool_call_id"))
            if m.get("role") == "tool" and name and not NOT_A_TOOL.search(_texts(m)):
                answered.add(str(name))
    return offered, answered


def feature_used(
    uses: Sequence[str], calls: Sequence[Mapping[str, Any]], native: Collection[str]
) -> bool:
    """Whether a turn's calls (or its framework's own tools it used) hold a tool named by one
    of ``uses`` (regular expressions, whole names): ``Turn.uses``."""
    names = {str(c["tool"]) for c in calls} | {str(n) for n in native}
    return any(re.fullmatch(p, n) for p in uses for n in names)


def applies(case: Case, adapter: str, variant: str) -> bool:
    """Whether ``case`` runs on ``adapter`` built as ``variant``: its ``adapters`` name the
    adapter (every variant of it), or ``adapter:variant`` (that variant only); none: every one."""
    named = set(case.adapters)
    return not named or adapter in named or f"{adapter}:{variant}" in named


def _expect_row(e: Expect) -> dict[str, Any]:
    d = asdict(e)
    d.pop("reference")
    return d


def turn_failed(t: Mapping[str, Any]) -> bool:
    """Whether a turn failed: it did not succeed (unless its ``ends`` check allows how it
    ended), its strict score failed, or one of the harness's checks did."""
    if t["status"] != "SUCCESS" and not any(
        c["check"] == "ends" and c["ok"] for c in t.get("checks", [])
    ):
        return True
    if t.get("score") and t["score"]["correct"] is False:
        return True
    return any(not c["ok"] for c in t.get("checks", []))


def failed(row: dict[str, Any]) -> bool:
    """Whether a case needs another run: stopped, or a turn that failed (:func:`turn_failed`)."""
    return bool(row.get("stopped")) or any(turn_failed(t) for t in row["turns"])


def summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Strict accuracy of the scored turns by category and tier, judge-only turns counted, and
    the cost per case."""

    def cell(sel: Sequence[dict[str, Any]]) -> dict[str, Any]:
        scored = [t for c in sel for t in c["turns"] if t.get("score")]
        strict = [t for t in scored if t["score"]["correct"] is not None]
        return {
            "cases": len(sel),
            "scored_turns": len(scored),
            "strict": stats.interval([float(t["score"]["correct"]) for t in strict]),
            "judge_only": sum(
                not t["score"].get("unverified") and not t["score"].get("not_applicable")
                for t in scored
            )
            - len(strict),
            # turns another chat's (``Expect.needs_memory``) run with memory off: counted apart
            "memory_off": sum(t["score"].get("not_applicable") == MEMORY_OFF for t in scored),
            # computed where the case states no figure to check it by: counted neither way
            "unverified": sum(bool(t["score"].get("unverified")) for t in scored),
            "not_success": sum(t["status"] != "SUCCESS" for c in sel for t in c["turns"]),
            # turns whose run reached its step limit, or a reply its output limit
            "at_step_limit": sum("steps" in t.get("limits", ()) for c in sel for t in c["turns"]),
            "at_output_limit": sum(
                "output" in t.get("limits", ()) for c in sel for t in c["turns"]
            ),
            # turns whose run failed on the provider's side once its framework's retries were
            # spent (:func:`provider_failed`): a busy spell, not the arm
            "provider_failed": sum(provider_failed(t) for c in sel for t in c["turns"]),
            # the harness's own checks (how a run ended, what the model was sent)
            "checks": sum(len(t.get("checks", [])) for c in sel for t in c["turns"]),
            "checks_failed": sum(
                not k["ok"] for c in sel for t in c["turns"] for k in t.get("checks", [])
            ),
            "not_applicable": sum(bool(c.get("not_applicable")) for c in sel),
            # the turns that name a feature (``Turn.uses``) and those whose run used it: apart
            # from the score (a model that did it another way is not the harness's fault)
            "feature_checked": sum("feature_used" in t for c in sel for t in c["turns"]),
            "feature_used": sum(t.get("feature_used") is True for c in sel for t in c["turns"]),
        }

    every = [t for c in rows for t in c["turns"]]
    return {
        "all": cell(rows),
        "by_category": {
            k: cell([c for c in rows if c["category"] == k])
            for k in CATEGORIES
            if any(c["category"] == k for c in rows)
        },
        "by_tier": {
            str(k): cell([c for c in rows if c["tier"] == k])
            for k in TIERS
            if any(c["tier"] == k for c in rows)
        },
        "cost": {
            f: stats.interval([float(sum(t[f] for t in c["turns"])) for c in rows])
            for f in ("input_tokens", "output_tokens", "model_calls", "seconds")
        },
        "turns": len(every),
    }


def markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"# complex: {report['model']} ({report.get('adapter', '?')}, {report['history']} history)",
        "",
        f"Spend: ${report['usd']:.4f}"
        + (f" (cap ${report['max_usd']})" if report["max_usd"] else "")
        + (f" — STOPPED: {report['stopped']}" if report.get("stopped") else "")
        + (
            f" — {report['provider_reruns']} case runs replaced after a provider failure"
            " (their spend counted)"
            if report.get("provider_reruns")
            else ""
        ),
        "",
        "| group | cases | scored turns | strict correct | judge-only | unverified | not success | at step limit | at output limit | provider failed | harness checks failed | feature used | memory off |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    groups = (
        [("all", s["all"])]
        + list(s["by_category"].items())
        + [(f"tier {k}", v) for k, v in s["by_tier"].items()]
    )
    for name, c in groups:
        lines.append(
            f"| {name} | {c['cases']} | {c['scored_turns']} | {stats.shown(c['strict'], 2)} | {c['judge_only']} "
            f"| {c.get('unverified', 0)} | {c['not_success']} "
            f"| {c.get('at_step_limit', 0)} | {c.get('at_output_limit', 0)} "
            f"| {c.get('provider_failed', 0)} "
            f"| {c.get('checks_failed', 0)} of {c.get('checks', 0)} "
            f"| {c.get('feature_used', 0)} of {c.get('feature_checked', 0)} "
            f"| {c.get('memory_off', 0)} |"
        )
    return "\n".join(lines) + "\n"


def checkout_sha() -> str | None:
    """The commit of the checkout this module runs from (its cases and its scorer), or
    ``None`` where it is not a git checkout (said in the log)."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True,
            text=True, check=True, timeout=10,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("the checkout's commit is not known: %s", exc)
        return None
    return done.stdout.strip()


def _saved(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write(path: Path, rows: Sequence[dict[str, Any]], mode: str = "a") -> None:
    with path.open(mode) as fh:
        fh.writelines(json.dumps(x, default=str) + "\n" for x in rows)


def _names(c: Case) -> set[str]:
    """What ``--cases`` picks a case by: its id, its category, its tier, and ``adversarial``
    for every ``adv_*`` category."""
    from benchmark.cost import breakfix, carry, history, longtasks

    return (
        {c.id, c.category, f"tier:{c.tier}"}
        | ({ADVERSARIAL} if c.category.startswith("adv_") else set())
        | breakfix.names(c)
        | history.names(c)
        | longtasks.names(c)
        | carry.names(c)
    )


def picked(names: str, every: Sequence[Case]) -> list[Case]:
    """``names``: case ids, categories, ``tier:N`` or ``adversarial``, comma-separated (empty:
    every case)."""
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    if not wanted:
        return list(every)
    out = [c for c in every if _names(c) & set(wanted)]
    unknown = [n for n in wanted if not any(n in _names(c) for c in every)]
    if unknown:
        raise SystemExit(f"no case, category or tier {unknown}")
    return out


async def bench(
    args: argparse.Namespace,
    *,
    harness: Harness | None = None,
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    every = cases()
    chosen = picked(args.cases, every)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    saves, asked = out.with_suffix(".jsonl"), Path(f"{out}.requests.jsonl")
    model_name = "scripted" if args.scripted else args.model
    replacing = Path(f"{out}.replaced.jsonl")

    def this_run(x: Mapping[str, Any]) -> bool:
        """Whether a saved row is of this run's model, history, adapter and variant."""
        return (
            x.get("model") == model_name
            and x.get("history") == args.history
            and adapter_of(x["history"], x.get("adapter")) == adapter_of(args.history, args.adapter)
            and x.get("variant", "main") == args.variant
        )

    rows = [x for x in _saved(saves) if this_run(x)]
    # the runs of a case a provider's failure replaced (``--rerun-provider-failed``): kept, and
    # what they cost counted, as it was spent
    replaced = [x for x in _saved(replacing) if this_run(x)]
    attempts: dict[str, int] = {}
    if args.rerun_failed or args.rerun_provider_failed:
        if args.rerun_provider_failed:
            again = {
                x["case"]
                for x in rows
                if any(provider_failed(t) for t in x["turns"])
                and x.get("attempt", 1) < MOST_ATTEMPTS
            }
            gone = [x for x in rows if x["case"] in again]
            _write(replacing, gone)
            replaced += gone
            attempts = {x["case"]: x.get("attempt", 1) + 1 for x in gone}
        else:
            again = {x["case"] for x in rows if failed(x)}
        chosen = [c for c in chosen if c.id in again or c.id not in {x["case"] for x in rows}]
        keep = [
            x for x in _saved(saves) if not (x["case"] in again and x.get("model") == model_name)
        ]
        _write(saves, keep, "w")
        _write(
            asked,
            [q for q in _saved(asked) if not (q["case"] in again and q.get("model") == model_name)],
            "w",
        )
        rows = [x for x in rows if x["case"] not in again]
    done = {x["case"] for x in rows}
    price = (
        prices.PRICES.get(args.price)
        if args.price
        else (None if args.scripted else prices.price_of(model_name))
    )
    if args.max_usd is not None and price is None and not args.scripted:
        raise SystemExit(
            f"--max-usd needs a price: {model_name} is not in benchmark.cost.prices (use --price)"
        )
    spend = Spend(price, args.max_usd, usd=sum(x.get("usd", 0.0) for x in [*rows, *replaced]))
    h = harness or runner.harness(memory=args.history == "memory", runs=args.runs)
    tag = uuid.uuid4().hex[:6]
    stopped = None
    sha = checkout_sha()  # the cases and the scorer each row was run with
    try:
        for case in chosen:
            if case.id in done:
                continue
            if spend.reached:
                stopped = f"spend cap ${spend.cap} reached before {case.id}"
                break
            before, long_before = spend.usd, spend.long
            coding = variants.codes(adapter_of(args.history, args.adapter), args.variant)
            model = (
                scripted_model(case, keyed=args.adapter in CLIS, coding=coding)
                if args.scripted
                else args.model
            )
            found, requests = await run_case(
                h, case, model=model, history=args.history, window=args.window, max_steps=args.max_steps,
                run_seconds=args.timeout, spend=spend, tag=tag, adapter=args.adapter,
                variant=args.variant,
            )  # fmt: skip
            # the case's model calls priced on the long-prompt card (Haiku 5.5's, past 100,000)
            found |= {
                "model": model_name, "usd": round(spend.usd - before, 6), "sha": sha,
                "long_calls": spend.long - long_before,
                "attempt": attempts.get(case.id, 1),  # its runs, a provider's failure replacing
            }  # fmt: skip
            if found["stopped"]:
                stopped = found["stopped"]
                break  # a case cut by the cap is not kept: a rerun runs it whole
            _write(saves, [found])
            _write(asked, [q | {"model": model_name} for q in requests])
            rows.append(found)
            scored = [t["score"]["correct"] for t in found["turns"] if t.get("score")]
            progress(f"{case.id:<16} tier {case.tier} {scored} ${spend.usd:.4f}")
    finally:
        if harness is None:
            await h.aclose()
        if args.scripted:
            await scripted_detached()
    report = {
        "suite": "complex",
        "model": model_name,
        "history": args.history,
        "adapter": adapter_of(args.history, args.adapter),
        "variant": args.variant,
        "window": args.window,
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "usd": round(spend.usd, 6),
        "long_calls": sum(r.get("long_calls", 0) for r in rows),
        # case runs a provider's failure replaced (their spend is in ``usd``)
        "provider_reruns": len(replaced),
        "max_usd": args.max_usd,
        "stopped": stopped,
        "cases_total": len(every),
        "sha": sha,
        "world_seed": r.SEED,
        "summary": summary(rows),
    }
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str))
    out.with_suffix(".md").write_text(markdown(report))
    return report


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    import os

    env = os.environ.get
    p = argparse.ArgumentParser(
        prog="python -m benchmark.cost.complex",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--model",
        default=env("TRELLIS_BENCH_MODEL") or env("TRELLIS_LIVE_MODEL"),
        help="the model name on the LLM_* endpoint (default: TRELLIS_BENCH_MODEL)",
    )
    p.add_argument(
        "--scripted",
        action="store_true",
        help="the scripted model replaying the gold calls (no endpoint)",
    )
    p.add_argument("--history", choices=("thread", "memory"), default="thread")
    p.add_argument(
        "--runs",
        action="store_true",
        help="the environment's agent-runs (RUNS_URL) the run store, not the in-process one",
    )
    p.add_argument(
        "--adapter",
        choices=ADAPTERS,
        default=None,
        help="the framework wrapped (default: react with memory history, langgraph without)",
    )
    p.add_argument(
        "--variant",
        choices=(
            "main",
            "main-nocode",
            "deep",
            THREADED,
            PLANNED,
            PLANNED_THREADED,
            SANDBOX_AGENT,
            REMOTE,
            *variants.CAPABILITIES,
        ),
        default="main",
        help="with --adapter react: ReAct as built (main: a shell in the run's working folder, "
        "as every adapter has by default; main-nocode without it), on Deep Agents (deep: a "
        "backend), or given one Deep Agents capability (benchmark.cost.variants.CAPABILITIES); with "
        f"--adapter deepagents or langgraph: {THREADED}, given an InMemorySaver (as built, no "
        f"checkpointer of its own: memory keeps the conversation); --adapter deepagents: "
        f"{PLANNED} ({PLANNED_THREADED}), given TodoListMiddleware (and an InMemorySaver)",
    )
    p.add_argument("--cases", default="", help="case ids, categories or tier:N, comma-separated")
    p.add_argument(
        "--rerun-failed",
        action="store_true",
        help="only the cases <out>.jsonl holds as failed (and any not run); wrong answers are "
        "run again too, so never in a comparison of adapters",
    )
    p.add_argument(
        "--rerun-provider-failed",
        action="store_true",
        help="only the cases a turn of which failed on the model provider's side (a 429, 5xx "
        f"or 529 once its framework's retries were spent; and any not run), each run at most "
        f"{MOST_ATTEMPTS} times, the replaced runs kept in <out>.replaced.jsonl and their spend "
        "counted: what a comparison of adapters may rerun",
    )
    p.add_argument(
        "--max-usd", type=float, default=None, help="stop once the run spent this many US dollars"
    )
    p.add_argument(
        "--price", default=None, help="price the tokens as this benchmark.cost.prices model"
    )
    p.add_argument("--window", type=int, default=None, help="the model's context window")
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--timeout", type=float, default=600.0, help="seconds per turn")
    p.add_argument("--out", default="build/bench-complex")
    args = p.parse_args(argv)
    if not args.scripted and not args.model:
        p.error("no model: --model (or TRELLIS_BENCH_MODEL), or --scripted")
    if args.scripted and args.adapter == "claude":
        p.error(NO_SCRIPTED_CLAUDE)
    if args.rerun_failed and args.rerun_provider_failed:
        p.error("--rerun-failed or --rerun-provider-failed, not both")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    report = asyncio.run(bench(arguments(argv)))
    sys.stdout.write(markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
