"""Shared fixtures: a harness with nothing configured (in-process runs, memory off), and one
whose memory service is the in-process fake; and ``TEST_SHARD=i/n``, which runs the i-th of n
shards of whatever the command line selects (by a stable hash of each test's id), so CI can
split a suite across jobs: every test is in exactly one shard (``scripts/check_shards.py``)."""

from __future__ import annotations

import os
import zlib
from collections.abc import AsyncIterator, Callable, Iterator
from types import SimpleNamespace
from typing import Any, Final

import httpx
import pytest
from agents import set_tracing_disabled
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from tests.support import memory as fake_memory
from tests.support.memory import FakeMemoryService
from trellis import Harness, Settings
from trellis.harness import agent as agent_module
from trellis.harness import evals, telemetry

set_tracing_disabled(True)


def shard_of(node_id: str, shards: int) -> int:
    return zlib.crc32(node_id.encode()) % shards + 1


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    chosen = os.environ.get("TEST_SHARD", "").strip()
    if not chosen:
        return
    index, _, total = chosen.partition("/")
    which, shards = int(index), int(total)
    if not 1 <= which <= shards:
        raise pytest.UsageError(f"TEST_SHARD={chosen}: i/n with 1 <= i <= n")
    kept, dropped = [], []
    for item in items:
        (kept if shard_of(item.nodeid, shards) == which else dropped).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


@pytest.fixture(autouse=True)
def no_spool_on_this_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test reads its settings from the mapping it gives, never this machine's folders: no
    spool is detected (the test of the detection restores it)."""
    from trellis.harness import settings

    monkeypatch.setattr(settings, "default_spool", lambda environ: None)


#: The lock a test holds while it has an isolation layer of its own on this machine
#: (:func:`one_isolation_root_at_a_time`).
ISOLATION_LOCK: Final = "/tmp/trellis-tests-isolation.lock"


@pytest.fixture(autouse=True)
def one_isolation_root_at_a_time(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A test that makes an isolation layer (``sandbox.isolation.Isolation``: the host's, an
    in-process engine's) holds a lock of this machine until it ends. Each layer claims its uids
    in its own root's registry, from ``UID_BASE``, while its clean-up kills every process of a
    uid in the PID namespace: two tests on two workers, each with a root of its own, got the
    same uid, and one's clean-up killed the other's commands ("the processes of uid ... do not
    end"). A test that makes none takes no lock."""
    import fcntl

    from trellis.harness.sandbox import isolation

    held: list[Any] = []
    made = isolation.Isolation.__init__

    def locked(self: Any, *args: Any, **kwargs: Any) -> None:
        if not held:
            lock = open(ISOLATION_LOCK, "a")  # noqa: SIM115 - held until the test ends
            fcntl.flock(lock, fcntl.LOCK_EX)
            held.append(lock)
        made(self, *args, **kwargs)

    monkeypatch.setattr(isolation.Isolation, "__init__", locked)
    yield
    for lock in held:
        lock.close()  # its flock goes with it


@pytest.fixture(autouse=True)
def no_code_sandbox_here(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test's agents are given no shell by themselves (``sandbox.default_sandbox``): what a
    scripted model calls is the test's own, and no test runs a command on this machine unasked.
    A test of the default gives one (``_DEFAULT["default"]``: a fake provider's, or
    ``LocalFolders`` under its own folder) or has it made again (``_DEFAULT`` emptied)."""
    from trellis.harness import sandbox

    monkeypatch.setattr(sandbox, "_DEFAULT", {"default": None})


@pytest.fixture(autouse=True)
def no_ratio_learned_before() -> Iterator[None]:
    """A test's model calls start from no learned tokens-per-counted-token ratio
    (``middleware._RATIOS``, learned in the process from every reply): another test's scripted
    replies are not this one's model."""
    from trellis.harness import middleware

    yield
    middleware._RATIOS._data.clear()


@pytest.fixture(autouse=True)
def files_of_this_test(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: Any) -> None:
    """The files a test's runs keep with no ``TRELLIS_FILES_URL`` (the XDG data folder) are in
    a folder of the test's own, never this machine's: a run is told of the files kept for its
    user (``tools.stored``), and no test sees another's."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path_factory.mktemp("data")))


@pytest.fixture(autouse=True)
def no_real_claude(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Claude Agent SDK client a test starts without the scripted CLI (``cli_path``) must
    reach no model: looking for the real CLI fails the test. Live tests run the real CLI."""
    if request.node.get_closest_marker("live") is not None:
        return
    from claude_agent_sdk._internal.transport import subprocess_cli

    def refused(self: Any) -> str:
        raise AssertionError("a test started the real Claude Code CLI: give cli_path")

    monkeypatch.setattr(subprocess_cli.SubprocessCLITransport, "_find_cli", refused)


@pytest.fixture(autouse=True)
def memory_contract() -> Iterator[None]:
    """Every memory fake a test made spoke the memory service's OpenAPI document: what the
    harness sent and what the fake answered."""
    fake_memory.MADE.clear()
    yield
    violations = [v for fake in fake_memory.MADE for v in fake.violations]
    fake_memory.MADE.clear()
    assert not violations, "\n".join(violations)


@pytest.fixture(autouse=True)
def openai_on_httpx(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``ChatOpenAI`` a test builds (``ReAct`` with a gateway model name) sends through httpx,
    where ``respx`` mocks the gateway (the openai client's own transport is its httpx fork),
    with the auth strategy the route gave its clients (``gateways.openai_auth``'s, unwrapped).
    Live tests talk to the real gateway as they are."""
    if request.node.get_closest_marker("live") is not None:
        return
    import langchain_openai

    class OnHttpx(langchain_openai.ChatOpenAI):
        def __init__(self, **kwargs: Any) -> None:
            given = kwargs.get("http_async_client")
            if not isinstance(given, httpx.AsyncClient):
                # the hooks the harness gave its client (what it reads of a gateway's error)
                hooks = getattr(given, "event_hooks", None)
                kwargs["http_async_client"] = httpx.AsyncClient(
                    event_hooks=hooks, auth=_unwrapped(given)
                )
            synchronous = kwargs.get("http_client")
            if synchronous is not None and not isinstance(synchronous, httpx.Client):
                kwargs["http_client"] = httpx.Client(auth=_unwrapped(synchronous))
            super().__init__(**kwargs)

    monkeypatch.setattr(langchain_openai, "ChatOpenAI", OnHttpx)


@pytest.fixture(autouse=True)
def anthropic_models(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Anthropic's Models API, answered here: where the harness asks it of a model's context
    window and output limit (``gateways._anthropic_limits``), a test never reaches the real
    one. ``records`` are the models it knows by name (none: every model is a 404), ``asked``
    the requests it got. Live tests ask the real API."""
    if request.node.get_closest_marker("live") is not None:
        return None
    import anthropic
    import httpx2

    api = SimpleNamespace(records={}, asked=[])

    def answer(asked: httpx2.Request) -> httpx2.Response:
        api.asked.append(asked)
        record = api.records.get(asked.url.path.rpartition("/")[2])
        if record is None:
            error = {"type": "not_found_error", "message": "no such model"}
            return httpx2.Response(404, json={"type": "error", "error": error})
        return httpx2.Response(200, json=record)

    class Answered(anthropic.Anthropic):
        def __init__(self, **kwargs: Any) -> None:
            client = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(answer))
            super().__init__(http_client=client, **kwargs)

    monkeypatch.setattr(anthropic, "Anthropic", Answered)
    return api


def _unwrapped(client: Any) -> httpx.Auth | None:
    """The ``httpx.Auth`` a route gave an OpenAI client (``gateways.openai_auth`` wraps it in
    the client's own library's)."""
    return getattr(getattr(client, "auth", None), "inner", None)


#: The application's own tracer provider, as a test process has it (exporting nothing).
APPLICATIONS_PROVIDER = TracerProvider()


@pytest.fixture(autouse=True)
def an_applications_tracer_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tracer provider stands installed, as an application's would: a test that sets a
    deployment's variables (Langfuse's keys, ``OTEL_*``) never installs the harness's exporter
    in this process (``telemetry.configure`` keeps one already installed). The tests of
    ``configure`` itself put the API's stand-in back."""
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: APPLICATIONS_PROVIDER)


@pytest.fixture
def attended(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every run not fired by a schedule is one a person reads and answers
    (``Runtime.attended``), as a chat front end's is: the tests of what a framework's own
    question asks, which an unattended run never asks."""
    from trellis.harness.runtime import Runtime

    monkeypatch.setattr(Runtime, "attended", property(lambda runtime: runtime.scheduled is None))


@pytest.fixture
def writes_unasked(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``write`` runs announced, unasked: the tests of what a write does once it runs (its
    retries, a crash around it, its progress saves, its stream), whose subject is not whether
    it asks (``test_write_asks``, ``test_approvals``) — in this process and in the ones it
    starts."""
    from tests.support.arm import WRITES_UNASKED
    from trellis.harness.governance import decision

    monkeypatch.setitem(decision.ACTIONS, "write", decision.Action.ANNOUNCE)
    # and in the processes the test starts (a worker serving its agents: ``writes_unasked_here``)
    monkeypatch.setenv(WRITES_UNASKED, "1")


@pytest.fixture
def spans(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    """The spans the harness ends during the test, in memory."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "_tracer", provider.get_tracer("t"))
    yield exporter


@pytest.fixture
def sampled(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Sets the share of successful runs checked for grounding and scored by a judge that names
    none (fixed in a deployment: ``GROUNDING_SAMPLE``, ``JUDGE_SAMPLE``)."""

    def share(value: float) -> None:
        monkeypatch.setattr(agent_module, "GROUNDING_SAMPLE", value)
        monkeypatch.setattr(evals, "JUDGE_SAMPLE", value)

    return share


@pytest.fixture
def langfuse_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Langfuse's own variables set (its scores API at ``https://lf.test``)."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://lf.test")


async def _kimi_endpoints_stopped() -> None:
    """The model endpoints a Kimi target of the test was given (``tests.support.adapters``),
    stopped before the test's loop closes."""
    from tests.support.kimi import detached

    await detached()


def deployment(request: pytest.FixtureRequest) -> Settings:
    """The deployment a test's harness fixture is: commands on this machine outside a sandbox
    refused, as by default, unless the test is marked ``host_execution`` (it runs Claude Code,
    Kimi Code or a local shell here: ``TRELLIS_HOST_EXECUTION=allow``)."""
    if request.node.get_closest_marker("host_execution") is not None:
        return Settings(host_execution="allow")
    return Settings()


@pytest.fixture
async def harness(request: pytest.FixtureRequest) -> AsyncIterator[Harness]:
    async with Harness(config=deployment(request)) as h:
        yield h
    await _kimi_endpoints_stopped()


@pytest.fixture
def memory_service() -> FakeMemoryService:
    return FakeMemoryService()


@pytest.fixture
async def memory_harness(
    request: pytest.FixtureRequest, memory_service: FakeMemoryService
) -> AsyncIterator[Harness]:
    async with Harness(config=deployment(request), memory=memory_service.client()) as h:
        yield h
    await _kimi_endpoints_stopped()
