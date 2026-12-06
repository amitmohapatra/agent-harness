"""Every LangChain chat model call made inside a harness run, accounted to the run's budget
(``trellis.harness.budget``), watched for a stall (``Runtime.model_started``) and for a reply
cut at the model's output limit with no answer (``Runtime.cut_off``, :func:`cut_off`): a LangChain
callback, attached to every LangChain run of the process (``register_configure_hook``), that
watches each call from its start to its reply or its error and accounts each reply's usage —
whatever graph made the call (``ReAct``'s loop, its summarization, a grader, a ``create_agent``
or LangGraph graph of the team's own, with or without ``ModelHooks``, a function's own model).
Each call's pace (seconds per output token) and a ``429`` from the provider or its gateway are
what the child runs' adaptive limit reads of the provider (``admission.py``). Outside a harness
run it does nothing."""

from __future__ import annotations

import functools
import logging
import sys
import time
from collections.abc import Mapping
from contextvars import ContextVar
from typing import Any, Final
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.decisions import ClassifierResponse
from langchain_core.messages import AIMessage
from langchain_core.tracers.context import register_configure_hook

from trellis.harness import admission, budget
from trellis.harness.bounded import LRU, SAID_ONCE, LRUSet
from trellis.harness.gateways import Capability
from trellis.harness.runtime import current
from trellis.runs import LeaseLostError

log = logging.getLogger("trellis.harness")


#: Where LangChain keeps why a reply ended (``response_metadata``), by provider: an
#: OpenAI-compatible endpoint's ``finish_reason``, Anthropic's ``stop_reason``, Bedrock
#: Converse's ``stopReason``, Ollama's ``done_reason``.
STOP_KEYS: Final = ("finish_reason", "stop_reason", "stopReason", "done_reason")
#: What they say when the reply reached the model's output limit (its ``max_tokens``):
#: ``length`` (OpenAI-compatible, Ollama), ``max_tokens`` (Anthropic, Bedrock), ``MAX_TOKENS``
#: (Gemini).
AT_OUTPUT_LIMIT: Final = frozenset({"length", "max_tokens", "MAX_TOKENS"})


def cut_off(message: AIMessage) -> bool:
    """Whether ``message`` is a reply cut at the model's output limit before it gave an answer:
    no text, no tool call — none whose arguments the limit cut short either — and the
    provider says it reached the limit."""
    if message.tool_calls or message.invalid_tool_calls or message.text.strip():
        return False  # a call the limit cut short is a call still: made again, not answered for
    return at_output_limit(message)


def at_output_limit(message: AIMessage) -> bool:
    """Whether the provider says ``message`` reached the model's output limit."""
    said = message.response_metadata or {}
    return any(said.get(key) in AT_OUTPUT_LIMIT for key in STOP_KEYS)


#: The chat models whose client tries a failed request again unless told otherwise
#: (``max_retries`` unset: the provider SDK's default retries), by LangChain class name.
RETRYING_CLIENTS: Final = frozenset({"ChatOpenAI", "AzureChatOpenAI", "ChatAnthropic"})


def retries_itself(serialized: Mapping[str, Any] | None) -> bool:
    """Whether the chat model a call was made with tries a failed request again itself, as
    LangChain serializes it (its class, the fields set on it): a ``max_retries`` set and not
    0, or — none set — one of :data:`RETRYING_CLIENTS`. A model the harness routes sets none
    and is none of them (the gateway retries)."""
    if not serialized:
        return False
    given = (serialized.get("kwargs") or {}).get("max_retries")
    if given is not None:
        return given != 0
    kind = (serialized.get("id") or [""])[-1]
    return kind in RETRYING_CLIENTS


class UsageAccounting(BaseCallbackHandler):
    """Each chat model reply's usage (and the gateway's cost), accounted to the current run;
    each call watched for a stall from its start to its end."""

    run_inline = True  # in the run's own task: ``current()`` is the run

    @property
    def raise_error(self) -> bool:  # pyright: ignore[reportIncompatibleVariableOverride]
        """Whether LangChain raises the error a callback of these just raised, which it
        asks as it catches one: a lost lease only (``Runtime.model_started``), which stops
        the model call; any other is LangChain's to log."""
        return isinstance(sys.exception(), LeaseLostError)

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[Any], *, run_id: UUID, **kwargs: Any
    ) -> None:
        runtime = current()
        if runtime is not None:
            runtime.model_started(str(run_id))
            _STARTED[str(run_id)] = time.monotonic()
            if retries_itself(serialized):
                _RETRYING.add(str(run_id))
            _routed_or_said(runtime, serialized)

    def on_llm_start(
        self, serialized: dict[str, Any], prompts: list[str], *, run_id: UUID, **kwargs: Any
    ) -> None:
        runtime = current()
        if runtime is not None:
            runtime.model_started(str(run_id))

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        runtime = current()
        if runtime is not None:
            runtime.model_ended(str(run_id))
            runtime.model_failures += 1
            if str(run_id) in _RETRYING:  # its client tried again before it failed
                runtime.model_failures += 1
            _STARTED.pop(str(run_id))
            _RETRYING.discard(str(run_id))
            if _status(error) == RATE_LIMITED:
                admission.ADMISSION.throttled()

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        """A decision model's answer (``langchain_core.decisions``: the classifier of
        LangChain's ``AutoModeMiddleware`` and ``ModelRouterMiddleware``) is a model call the
        run pays for: what it says it used is accounted as a reply's is. LangChain runs a
        decision model as a runnable, so its end comes here, with its response."""
        runtime = current()
        if runtime is None or not isinstance(outputs, ClassifierResponse) or not outputs.usage:
            return
        used = outputs.usage
        details = used.get("input_token_details") or {}
        written, hour = budget.cache_written(details)
        budget.account(
            runtime,
            model=outputs.model,
            input_tokens=int(used.get("input_tokens") or 0),
            output_tokens=int(used.get("output_tokens") or 0),
            cached=int(details.get("cache_read") or 0),
            written=written,
            written_1h=hour,
        )

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        runtime = current()
        if runtime is None:
            return
        runtime.model_ended(str(run_id))
        runtime.model_failures = 0
        began = _STARTED.pop(str(run_id))
        _RETRYING.discard(str(run_id))
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                if isinstance(message, AIMessage):
                    budget.account_reply(runtime, message)
                    runtime.cut_off = cut_off(message)
                    out = int((message.usage_metadata or {}).get("output_tokens") or 0)
                    if began is not None:
                        admission.ADMISSION.paced(time.monotonic() - began, out)


#: The status a rate-limited model call fails with.
RATE_LIMITED: Final = 429
#: When each chat model call under way started, by its LangChain run id (bounded: a call that
#: never ends is forgotten).
_STARTED: Final[LRU[str, float]] = LRU(1024)
#: The calls under way whose client tries a failed request again itself (:func:`retries_itself`).
_RETRYING: Final[LRUSet[str]] = LRUSet(maxsize=1024)


def _status(error: BaseException) -> int | None:
    """The HTTP status a model client's error carries (its own, or its response's)."""
    found = getattr(error, "status_code", None)
    if found is None:
        found = getattr(getattr(error, "response", None), "status_code", None)
    return found if isinstance(found, int) else None


#: Where a LangChain chat model says it sends its calls (its serialized constructor
#: arguments), by the arguments' names.
BASE_URL_ARGUMENTS: Final = ("openai_api_base", "base_url", "anthropic_api_url", "api_base")


def _routed_or_said(runtime: Any, serialized: dict[str, Any] | None) -> None:
    """With Bifrost serving the harness (a route with ``Capability.ATTRIBUTION``), a chat model
    call that does not go through it — a model object built with a client of its own, in a
    graph of the team's — is said once per agent and model (it is not routed: the harness
    cannot change a model object's client)."""
    gateway = runtime.agent.harness.model_gateway
    if not gateway.has(Capability.ATTRIBUTION) or not serialized:
        return
    kind = (serialized.get("id") or ["?"])[-1]
    if kind == "RoutedChatModel":
        return
    given = serialized.get("kwargs") or {}
    urls = [given.get(name) for name in BASE_URL_ARGUMENTS]
    if any(isinstance(url, str) and url.startswith(gateway.origin) for url in urls):
        return
    name = given.get("model_name") or given.get("model") or kind
    _unrouted(runtime.agent_id, str(kind), str(name))


@functools.lru_cache(maxsize=SAID_ONCE)  # said once per agent and model, of the most recent
def _unrouted(agent_id: str, kind: str, model: str) -> None:
    log.warning(
        "%s: its chat model %s (%s) calls its provider directly, not Bifrost: build it with a "
        "model name (ReAct(model='...')) or point its client at LLM_BASE_URL",
        agent_id,
        model,
        kind,
        extra={"agent_id": agent_id, "model": model},
    )


#: The callback, on every LangChain run of the process (inherited by the runs it starts).
ACCOUNTING: ContextVar[UsageAccounting | None] = ContextVar(
    "trellis_usage_accounting",
    default=UsageAccounting(),  # noqa: B039 - it holds no state: one for every context
)
register_configure_hook(ACCOUNTING, inheritable=True)
