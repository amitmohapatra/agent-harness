"""``trellis doctor``: the effective settings with their sources, secrets redacted; each service
reached with its key; the spool and the Docker daemon checked; suggestions, never changes.
And where the Docker daemon is, found as docker-py finds it."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver

from trellis.harness import doctor
from trellis.harness.adapters import langgraph as langgraph_adapter
from trellis.harness.adapters.langgraph import LangGraphAdapter
from trellis.harness.sandbox.docker import DOCKER_SOCKET, DockerSandbox, docker_host
from trellis.harness.settings import Settings

ENV = {
    "LLM_BASE_URL": "http://gw.test/v1",
    "LLM_API_KEY": "vk-secret-1234",
    "LLM_GATEWAY": "bifrost",
    "MEMORY_URL": "http://mem.test",
    "TRELLIS_API_KEY": "trk_secret_5678",
    "RUNS_URL": "http://runs.test",
    "TRELLIS_SPOOL_DIR": "",
}


def test_the_settings_are_shown_with_their_sources_and_secrets_redacted() -> None:
    rows = {name: (value, source) for name, value, source in doctor.effective(ENV)}
    assert rows["llm_base_url"] == ("http://gw.test/v1", "LLM_BASE_URL")
    assert rows["llm_api_key"] == ("set (...1234)", "LLM_API_KEY")
    assert rows["llm_gateway"] == ("bifrost", "LLM_GATEWAY")
    assert rows["llm_auth"] == ("unset", "default")
    assert rows["api_key"][0] == "set (...5678)" and "secret" not in rows["api_key"][0]
    assert rows["spool_dir"] == ("unset", "default")
    assert set(rows) == set(Settings.model_fields)  # every setting, and nothing else
    assert doctor.shown("api_key", "short") == "set"
    assert doctor.shown("api_key", "8letters") == "set"  # its last 4 would be half of it
    assert doctor.shown("api_key", "9_letters") == "set (...ters)"
    assert [n for n in doctor.SECRETS if n not in Settings.model_fields] == []  # no dead name
    secrets = [f for f in Settings.model_fields if f.endswith(("key", "secret", "headers"))]
    assert secrets == ["llm_api_key", "api_key", "judge_virtual_key"]
    for field in secrets:  # every key a setting holds: never in full
        assert doctor.shown(field, "a-long-secret-value") == "set (...alue)", field


MEM = "http://mem.test"
SERVICE_KEY = {"key_id": "k1", "tenant_id": "acme", "principal": "svc", "role": "service"}
READY = {"status": "ready", "dependencies": {"postgres": {"ok": True, "mandatory": True}}}
VERSION = {"service": "trellis-memory", "version": "0.4.1", "api_version": "v1"}


def memory_answers(
    key: dict[str, Any] | None = None,
    *,
    ready: tuple[int, dict[str, Any]] = (200, READY),
    suggestions: bool = True,
) -> None:
    """The memory service as ``doctor`` asks it: who the key is, readiness, version, and no
    approval suggestions for any agent."""
    respx.get(f"{MEM}{doctor.KEY_PATH}").mock(
        return_value=httpx.Response(200, json=key or SERVICE_KEY)
    )
    respx.get(f"{MEM}{doctor.READY_PATH}").mock(
        return_value=httpx.Response(ready[0], json=ready[1])
    )
    respx.get(f"{MEM}{doctor.VERSION_PATH}").mock(return_value=httpx.Response(200, json=VERSION))
    if suggestions:  # none for any agent (else the test answers them itself)
        respx.get(f"{MEM}{doctor.SUGGESTIONS_PATH}").mock(
            return_value=httpx.Response(200, json={"suggestions": []})
        )


@respx.mock
async def test_agent_runs_is_asked_with_the_key_in_the_header_it_reads(tmp_path: Path) -> None:
    """agent-runs reads the key from ``X-API-Key`` only (its api.md, "Authentication"); a key
    sent as a bearer token is refused there, so the check would always fail."""
    runs = respx.get("http://runs.test/v1/runs/doctor-check").mock(
        side_effect=lambda request: httpx.Response(
            404 if request.headers.get("x-api-key") == "trk_secret_5678" else 401
        )
    )
    settings = Settings.from_env({**ENV, "TRELLIS_SPOOL_DIR": str(tmp_path)})
    async with httpx.AsyncClient() as client:
        found = await doctor._runs(client, settings)
    assert found is not None and found.ok, found
    assert "authorization" not in runs.calls[0].request.headers


@respx.mock
async def test_each_service_is_reached_with_its_key(tmp_path: Path) -> None:
    models = respx.get("http://gw.test/v1/models").mock(return_value=httpx.Response(200, json={}))
    respx.post("http://gw.test/mcp").mock(return_value=httpx.Response(200, json={}))
    memory_answers(suggestions=False)
    respx.get("http://mem.test/v1/keys/self").mock(return_value=httpx.Response(401))
    respx.get("http://runs.test/v1/runs/doctor-check").mock(return_value=httpx.Response(404))
    learned = [
        {"tool": "po", "suggestion": "auto_approve", "accepted": True},
        {"tool": "wire", "suggestion": "auto_approve", "accepted": False},
    ]
    # learned per agent: the service lists an agent's in its scope only
    respx.get(f"{MEM}{doctor.SUGGESTIONS_PATH}", params={"agent_id": "buyer"}).mock(
        return_value=httpx.Response(200, json={"suggestions": learned})
    )
    respx.get(f"{MEM}{doctor.SUGGESTIONS_PATH}", params={"agent_id": "clerk"}).mock(
        return_value=httpx.Response(200, json={"suggestions": []})
    )
    settings = Settings.from_env({**ENV, "TRELLIS_SPOOL_DIR": str(tmp_path)})
    found = {c.name: c for c in await doctor.checks(settings, agents=["buyer", "clerk", "buyer"])}
    assert found["gateway"].ok and found["runs"].ok and found["spool"].ok
    assert found["gateway"].said == "http://gw.test/v1/models answered as bifrost (Bifrost)"
    assert models.calls[0].request.headers["authorization"] == "Bearer vk-secret-1234"
    assert not found["memory"].ok and "refused the key (401)" in found["memory"].said
    # wire waits for a person; each agent asked once
    assert found["approval_rules"].said == "accepted: buyer: po (auto_approve); clerk: none"
    # what needs the key is not asked; readiness and the version need none
    assert "memory key" not in found and "model key" not in found
    assert found["memory ready"].ok and found["memory version"].ok


def test_query_result_without_duckdb_fails_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """DuckDB is a required dependency (``query_result``'s engine, ADR 0007): an install that
    cannot import it is said, with how to fix it."""
    monkeypatch.setitem(sys.modules, "duckdb", None)  # an import of it raises ImportError
    found = doctor._query_engine()
    assert not found.ok
    assert found.said.startswith("duckdb cannot be imported")
    assert "pip install --force-reinstall duckdb" in found.said


@respx.mock
async def test_a_service_down_or_failing_is_a_failed_check(tmp_path: Path) -> None:
    respx.get("http://gw.test/v1/models").mock(side_effect=httpx.ConnectError("down"))
    respx.get("http://mem.test/v1/keys/self").mock(return_value=httpx.Response(500))
    respx.get("http://mem.test/v1/tools/approval-suggestions").mock(
        return_value=httpx.Response(403)
    )
    respx.get(f"{MEM}{doctor.READY_PATH}").mock(side_effect=httpx.ConnectError("down"))
    respx.get(f"{MEM}{doctor.VERSION_PATH}").mock(return_value=httpx.Response(502))
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    settings = Settings.from_env(
        {**ENV, "RUNS_URL": "", "TRELLIS_SPOOL_DIR": str(blocked / "spool")}
    )
    found = {c.name: c for c in await doctor.checks(settings, agents=["buyer"])}
    assert "cannot be reached (ConnectError)" in found["gateway"].said
    assert found["memory"].said.endswith("answered 500") and "runs" not in found
    assert not found["approval_rules"].ok and found["approval_rules"].said.endswith("403")
    assert not found["spool"].ok
    ready = found["memory ready"]
    assert not ready.ok and "cannot be read (ConnectError)" in ready.said
    assert not found["memory version"].ok and "HTTPStatusError" in found["memory version"].said


@respx.mock
@pytest.mark.parametrize(
    ("env", "mcp", "ok", "said"),
    [
        ({"LLM_GATEWAY": "bifrost"}, 200, True, "answered as bifrost (Bifrost)"),
        ({"LLM_GATEWAY": "bifrost"}, 404, False, "LLM_GATEWAY=bifrost, but http://gw.test/mcp"),
        ({"LLM_GATEWAY": "bifrost"}, None, False, "the endpoint is not Bifrost"),
        ({}, 404, True, "answered as openai-compatible (OpenAI-compatible endpoint)"),
        ({}, 200, True, "answers MCP as Bifrost does: LLM_GATEWAY=bifrost turns on"),
        ({"LLM_GATEWAY": "nowhere"}, 200, False, "LLM_GATEWAY='nowhere' names no route"),
    ],
)
async def test_the_declared_route_is_checked_against_the_endpoint(
    env: dict[str, str], mcp: int | None, ok: bool, said: str
) -> None:
    """A route with MCP (Bifrost) must answer MCP's ``tools/list`` at the endpoint's root; an
    endpoint that does under another route is said to have more to give."""
    respx.get("http://gw.test/v1/models").mock(return_value=httpx.Response(200, json={}))
    listing = respx.post("http://gw.test/mcp")
    if mcp is None:
        listing.mock(side_effect=httpx.ConnectError("no"))
    else:
        listing.mock(return_value=httpx.Response(mcp, json={}))
    settings = Settings.from_env({"LLM_BASE_URL": "http://gw.test/v1", **env})
    [check] = await doctor.checks(settings)
    assert check.name == "gateway" and check.ok is ok and said in check.said
    for call in listing.calls:  # MCP's own request: a JSON-RPC tools/list
        sent = json.loads(call.request.content)
        assert sent == {"jsonrpc": "2.0", "id": "trellis-doctor", "method": "tools/list"}


async def test_a_provider_sdk_route_is_not_asked() -> None:
    assert await doctor.checks(Settings()) == []


@respx.mock
async def test_a_memory_service_with_no_model_is_said_to_be_recall_only() -> None:
    """The service says it in ``/version``'s ``degraded`` (memory ADR 0056): with no model it
    keeps each message as said and reads nothing from it, so no rule, preference or profile
    of the person is learned. Still a working service: the check passes, and says so."""
    note = (
        "memory: recall-only - no model is configured, so each message is kept as said and "
        "retrieved, and nothing is read from it (no rule, preference or profile of the "
        "person); production needs a model"
    )
    memory_answers()
    respx.get(f"{MEM}{doctor.VERSION_PATH}").mock(
        return_value=httpx.Response(200, json={**VERSION, "degraded": [note]})
    )
    found = {c.name: c for c in await doctor.checks(Settings(memory_url=MEM, api_key="k"))}
    check = found["memory version"]
    assert check.ok and check.said == f"trellis-memory 0.4.1 (API v1); {note}"


@respx.mock
async def test_the_memory_service_is_ready_and_its_version_said() -> None:
    memory_answers()
    found = {c.name: c for c in await doctor.checks(Settings(memory_url=MEM, api_key="k"))}
    assert found["memory ready"].ok and found["memory ready"].said.endswith(": ready")
    assert found["memory version"].said == "trellis-memory 0.4.1 (API v1)"
    assert found["memory key"].ok and found["memory key"].said == "a service key of tenant acme"


@respx.mock
@pytest.mark.parametrize(
    ("status", "body", "ok", "said"),
    [
        (
            200,
            {"status": "degraded", "dependencies": {"qdrant": {"ok": False}}},
            True,
            "degraded (down: qdrant)",
        ),
        (
            503,
            {"status": "not_ready", "dependencies": {"postgres": {"ok": False}}},
            False,
            "not_ready (down: postgres)",
        ),
    ],
)
async def test_readiness_names_what_is_down(
    status: int, body: dict[str, Any], ok: bool, said: str
) -> None:
    memory_answers(ready=(status, body))
    found = {c.name: c for c in await doctor.checks(Settings(memory_url=MEM, api_key="k"))}
    assert found["memory ready"].ok is ok and found["memory ready"].said.endswith(said)


@respx.mock
@pytest.mark.parametrize(
    ("key", "ok", "said"),
    [
        ({**SERVICE_KEY, "role": "admin"}, False, "skip the review they wait for"),
        ({**SERVICE_KEY, "role": "platform", "tenant_id": None}, True, "names its tenant"),
        ({**SERVICE_KEY, "role": "reader"}, False, "role 'reader'"),
    ],
)
async def test_the_key_must_be_a_service_key(key: dict[str, Any], ok: bool, said: str) -> None:
    memory_answers(key)
    found = {c.name: c for c in await doctor.checks(Settings(memory_url=MEM, api_key="k"))}
    assert found["memory key"].ok is ok and said in found["memory key"].said


def _model_key(agent: str, answer: httpx.Response) -> None:
    respx.get(f"{MEM}{doctor.MODEL_KEY_PATH}", params={"agent_id": agent}).mock(return_value=answer)


async def _model_key_said() -> doctor.Check:
    respx.get("http://llm.test/v1/models").mock(return_value=httpx.Response(200, json={}))
    respx.post("http://llm.test/mcp").mock(return_value=httpx.Response(404))
    settings = Settings(
        memory_url=MEM, api_key="k", llm_base_url="http://llm.test/v1", llm_api_key="vk"
    )
    [said] = [c for c in await doctor.checks(settings) if c.name == "model key"]
    return said


@respx.mock
async def test_the_model_key_is_said_for_the_agents_the_key_names() -> None:
    memory_answers({**SERVICE_KEY, "may_act_as": ["user:*", "agent:support", "agent:billing"]})
    status = {"registered": True, "revoked": False, "revision": 2}
    _model_key("support", httpx.Response(200, json=status))
    _model_key("billing", httpx.Response(200, json={**status, "revoked": True, "revision": 3}))
    assert (await _model_key_said()).said == (
        "support: registered (revision 2); billing: revoked (told again at its next run)"
    )
    _model_key("billing", httpx.Response(200, json={**status, "registered": False}))
    assert (await _model_key_said()).said.endswith("billing: told at its first run")
    # what the service holds for the agent, and which endpoint its memory work uses now
    endpoint = {
        "base_url": "http://llm.test/v1",
        "gateway": "openai-compatible",
        "auth": "google",
        "model": None,
        "has_api_key": False,
        "profile": {"reasoning_output": True, "temperature": False, "tool_calling": True},
    }
    held = {**status, "endpoint": endpoint, "source": "agent", "reason": "registered"}
    _model_key("billing", httpx.Response(200, json=held))
    plain = {**held, "endpoint": {**endpoint, "profile": {}}, "source": "service", "reason": ""}
    _model_key("support", httpx.Response(200, json=plain))
    assert (await _model_key_said()).said == (
        "support: registered (revision 2): openai-compatible at http://llm.test/v1, auth google, "
        "model the service picks, profile a plain chat model; its memory work uses the service "
        "endpoint; billing: registered (revision 2): openai-compatible at http://llm.test/v1, "
        "auth google, model the service picks, profile reasoning_output, tool_calling; its "
        "memory work uses the agent endpoint (registered)"
    )
    _model_key("support", httpx.Response(403))
    refused = await _model_key_said()
    assert not refused.ok and "refused the key (403)" in refused.said


@respx.mock
async def test_the_model_key_without_named_agents_or_a_virtual_key() -> None:
    memory_answers()
    assert (await _model_key_said()).said.startswith("each agent tells the memory service its")
    for settings in (
        Settings(memory_url=MEM, api_key="k"),
        Settings(memory_url=MEM, api_key="k", llm_gateway="nowhere"),
    ):
        [said] = [c.said for c in await doctor.checks(settings) if c.name == "model key"]
        assert said.startswith("no model endpoint to tell")


@respx.mock
async def test_the_docker_daemon_is_pinged_when_sandboxes_are_docker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCKER_HOST", "tcp://docker.test:2375")
    respx.get("http://docker.test:2375/v1.43/_ping").mock(return_value=httpx.Response(200))
    [check] = await doctor.checks(Settings(), docker=True)
    assert check.ok and check.said == "tcp://docker.test:2375 answered 200"
    respx.get("http://docker.test:2375/v1.43/_ping").mock(side_effect=httpx.ConnectError("x"))
    [check] = await doctor.checks(Settings(), docker=True)
    assert not check.ok


def test_suggestions_never_apply_anything() -> None:
    settings = Settings.from_env(ENV)
    said = doctor.suggestions(settings, ENV)
    assert any("network_config.max_retries" in s for s in said)
    assert any("TRELLIS_SPOOL_DIR" in s for s in said)
    assert any("service.version" in s for s in said)
    versioned = {"OTEL_RESOURCE_ATTRIBUTES": "service.version=1"}
    assert doctor.suggestions(Settings(spool_dir="/s"), versioned) == []
    lone = Settings(memory_url="http://m", spool_dir="/s")
    assert doctor.suggestions(lone, versioned) == [
        "runs are kept in this process: set RUNS_URL for durable runs and workers"
    ]


@respx.mock
def test_main_prints_the_report_and_says_whether_everything_passed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert doctor.main([], {}) == 0  # nothing configured: nothing to fail but the install
    out = capsys.readouterr().out
    assert out.startswith("Settings (value, and where it came from):")
    assert "Checks:\n  ok    query engine: DuckDB " in out
    respx.get("http://gw.test/v1/models").mock(return_value=httpx.Response(403))
    assert doctor.main([], {"LLM_BASE_URL": "http://gw.test/v1"}) == 1


def test_the_cli_takes_doctor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["trellis"])
    assert doctor.cli() == 2
    monkeypatch.setattr("sys.argv", ["trellis", "doctor"])
    monkeypatch.setattr(doctor, "main", lambda argv: 0)
    assert doctor.cli() == 0


# --------------------------------------------------------------------------- the daemon
def test_the_daemon_is_found_as_docker_py_finds_it(tmp_path: Path) -> None:
    assert docker_host({"DOCKER_HOST": "tcp://h:2375"}) == "tcp://h:2375"
    config = tmp_path / ".docker"
    assert docker_host({"DOCKER_CONFIG": str(config)}) == f"unix://{DOCKER_SOCKET}"
    meta = config / "contexts" / "meta" / hashlib.sha256(b"remote").hexdigest()
    meta.mkdir(parents=True)
    (meta / "meta.json").write_text(json.dumps({"Endpoints": {"docker": {"Host": "ssh://u@box"}}}))
    (config / "config.json").write_text(json.dumps({"currentContext": "remote"}))
    assert docker_host({"DOCKER_CONFIG": str(config)}) == "ssh://u@box"
    assert docker_host({"DOCKER_CONFIG": str(config), "DOCKER_CONTEXT": "default"}) == (
        f"unix://{DOCKER_SOCKET}"
    )
    assert DockerSandbox(socket="/tmp/d.sock").host == "unix:///tmp/d.sock"
    assert DockerSandbox(host="tcp://x:1").host == "tcp://x:1"


def test_a_context_without_a_host_is_the_local_socket(tmp_path: Path) -> None:
    config = tmp_path / ".docker"
    meta = config / "contexts" / "meta" / hashlib.sha256(b"odd").hexdigest()
    meta.mkdir(parents=True)
    (meta / "meta.json").write_text(json.dumps({"Endpoints": {"docker": {"Host": ""}}}))
    (config / "config.json").write_text(json.dumps({"currentContext": "odd"}))
    assert docker_host({"DOCKER_CONFIG": str(config)}) == f"unix://{DOCKER_SOCKET}"


@respx.mock
async def test_approval_rules_that_cannot_be_listed_fail_the_check() -> None:
    respx.get("http://mem.test/v1/tools/approval-suggestions").mock(
        side_effect=httpx.ConnectError("down")
    )
    memory_answers({**SERVICE_KEY, "may_act_as": ["agent:support"]}, suggestions=False)
    settings = Settings.from_env({"MEMORY_URL": "http://mem.test", "TRELLIS_API_KEY": "k"})
    found = {c.name: c for c in await doctor.checks(settings)}
    assert "cannot be reached (ConnectError)" in found["approval_rules"].said
    assert "agent_id=support" in found["approval_rules"].said  # the agent the key acts as


@respx.mock
async def test_approval_rules_are_listed_per_agent_and_a_tenant_wide_read_lists_none() -> None:
    memory_answers()
    found = {c.name: c for c in await doctor.checks(Settings(memory_url=MEM, api_key="k"))}
    rules = found["approval_rules"]
    assert rules.ok and "trellis doctor --agent <id>" in rules.said
    # a tenant-wide read would list nothing: suggestions are an agent's
    assert not [c for c in respx.calls if c.request.url.path == doctor.SUGGESTIONS_PATH]


def test_the_cli_names_agents(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[list[str]] = []

    async def checks(settings: Settings, *, agents: list[str], docker: bool) -> list[doctor.Check]:
        asked.append(agents)
        return []

    monkeypatch.setattr(doctor, "checks", checks)
    assert doctor.main(["--agent", "a", "--agent=b"], {}) == 0
    assert asked == [["a", "b"]]
    for wrong in (["--agent"], ["--verbose"], ["--graph"]):
        with pytest.raises(SystemExit, match="usage: trellis doctor"):
            doctor.main(wrong, {})


class PostgresSaver(InMemorySaver):
    """A checkpointer that keeps state past the process (named as LangGraph's Postgres one)."""


DURABLE = create_agent(FakeListChatModel(responses=["hi"]), tools=[], checkpointer=PostgresSaver())
EPHEMERAL = create_agent(
    FakeListChatModel(responses=["hi"]), tools=[], checkpointer=InMemorySaver()
)


def test_a_graph_with_a_durable_checkpointer_of_its_own_is_said_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(doctor, "checks", lambda *a, **k: _none())
    here = __name__
    assert doctor.main([f"--graph={here}:EPHEMERAL"], {}) == 0
    assert doctor.main(["--graph", f"{here}:DURABLE"], {}) == 1
    plain = create_agent(FakeListChatModel(responses=["hi"]), tools=[])
    assert langgraph_adapter.durable_checkpointer(plain) is None, "no checkpointer: one copy"
    [found] = doctor.graph_checks([f"{here}:DURABLE"])
    assert not found.ok and "PostgresSaver" in found.said and "stored twice" in found.said
    adapter = LangGraphAdapter()
    monkeypatch.setattr(langgraph_adapter, "_warned", set())
    with caplog.at_level(logging.WARNING, logger="trellis.harness"):
        for _ in range(2):
            assert adapter.thread_store(DURABLE, {}) is DURABLE.checkpointer
        assert adapter.thread_store(EPHEMERAL, {}) is EPHEMERAL.checkpointer
    assert [r.getMessage() for r in caplog.records].count(
        langgraph_adapter.DUPLICATE_STORAGE.format(name="PostgresSaver")
    ) == 1, "said once per process, for the durable one only"


async def _none() -> list[doctor.Check]:
    return []


def test_records_failing_lists_the_memory_writes_waiting_in_the_spool(tmp_path: Path) -> None:
    from trellis.harness.writes import SPOOL_FILE

    found = doctor._records(str(tmp_path))
    assert found.ok and found.name == "records failing"
    lines = [
        json.dumps({"label": "memory.record_tool", "op": "record_tool"}),
        json.dumps({"label": "memory.record_tool", "op": "record_tool"}),
        json.dumps({"label": "memory.transcript", "op": "record_messages"}),
        "not json",
    ]
    (tmp_path / SPOOL_FILE).write_text("\n".join(lines[:3]) + "\n")
    (tmp_path / f"{SPOOL_FILE}.7.replaying").write_text("  \n" + lines[3] + "\n")
    failing = doctor._records(str(tmp_path))
    assert not failing.ok
    assert failing.said.startswith("4 memory write(s) failed and wait in")
    assert "(record_messages: 1, record_tool: 2, unreadable: 1)" in failing.said


def test_records_replayed_to_their_end_as_they_are_counted_wait_no_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A harness replaying the spool removes a file between the check's finding and reading it."""
    from trellis.harness.writes import SPOOL_FILE

    line = json.dumps({"op": "record_tool"}) + "\n"
    (tmp_path / SPOOL_FILE).write_text(line)
    ended = tmp_path / f"{SPOOL_FILE}.7.replaying"
    ended.write_text(line)
    read = Path.read_text

    def late(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == ended:
            ended.unlink()
        return read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", late)
    found = doctor._records(str(tmp_path))
    assert not found.ok and found.said.startswith("1 memory write(s) failed")


def test_records_that_cannot_be_read_fail_the_check(tmp_path: Path) -> None:
    from trellis.harness.writes import SPOOL_FILE

    (tmp_path / SPOOL_FILE).mkdir()  # not a file
    found = doctor._records(str(tmp_path))
    assert not found.ok and "cannot be read" in found.said


@respx.mock
async def test_the_spool_and_its_waiting_records_are_checked(tmp_path: Path) -> None:
    found = {c.name: c for c in await doctor.checks(Settings(spool_dir=str(tmp_path)))}
    assert found["spool"].ok and found["records failing"].ok
