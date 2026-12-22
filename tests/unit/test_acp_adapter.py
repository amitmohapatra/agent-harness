"""The ACP adapter's parts that need no agent: its options, its model routing through Bifrost,
the version check, and how it reads a call's arguments and output."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from trellis.contracts import ConfigurationError
from trellis.harness import compat
from trellis.harness.adapters import acp
from trellis.harness.adapters.acp import KIMI, KIMI_HEADERS, ACPAdapter, given, kimi
from trellis.harness.gateways import Bifrost, ProviderSDK


def runtime(gateway: Any) -> Any:
    harness = SimpleNamespace(model_gateway=gateway)
    return SimpleNamespace(agent=SimpleNamespace(harness=harness), agent_id="k")


def test_kimi_is_routed_through_bifrosts_openai_route() -> None:
    bifrost = Bifrost("http://bf/v1", "vk")
    env = {KIMI_HEADERS: "x-bf-prompt-id: p1\nx-bf-mcp-include-tools: all"}
    acp._kimi_routed(env, runtime(bifrost), "moonshot/kimi-k2")
    assert env["KIMI_MODEL_PROVIDER_TYPE"] == "openai"
    assert env["KIMI_MODEL_BASE_URL"] == "http://bf/v1" and env["KIMI_MODEL_API_KEY"] == "vk"
    assert env["KIMI_MODEL_NAME"] == "moonshot/kimi-k2"
    lines = env[KIMI_HEADERS].splitlines()
    assert "x-bf-prompt-id: p1" in lines  # theirs kept
    assert "x-bf-mcp-include-tools: " in lines and "x-bf-mcp-include-tools: all" not in lines


def test_kimi_keeps_its_own_endpoint_and_is_said_once_as_not_routed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    acp._unrouted.cache_clear()
    bifrost = Bifrost("http://bf/v1", None)
    theirs = {"KIMI_MODEL_BASE_URL": "https://api.moonshot.ai/v1"}
    with caplog.at_level("INFO", logger="trellis.harness"):
        acp._kimi_routed(theirs, runtime(bifrost), "kimi-k2")
        acp._kimi_routed({}, runtime(ProviderSDK()), None)
    assert theirs == {
        "KIMI_MODEL_BASE_URL": "https://api.moonshot.ai/v1",
        "KIMI_MODEL_NAME": "kimi-k2",
    }
    assert len([r for r in caplog.records if "do not go through Bifrost" in r.message]) == 1
    keyless = {}
    acp._kimi_routed(keyless, runtime(bifrost), "kimi-k2")
    assert keyless["KIMI_MODEL_API_KEY"] == "no-key"


def test_options_add_to_env_and_servers_and_replace_the_rest() -> None:
    target = kimi(env={"A": "1"}, mcp_servers=[{"name": "one", "command": "x"}])
    assert given(target, {}) is target
    changed = given(target, {"env": {"B": "2"}, "mode": "plan"})
    assert changed.env == {"A": "1", "B": "2"} and changed.mode == "plan"
    assert changed.mcp_servers == target.mcp_servers
    more = given(target, {"mcp_servers": [{"name": "two", "command": "y"}]})
    assert [s["name"] for s in more.mcp_servers] == ["one", "two"] and more.env == {"A": "1"}
    ACPAdapter().check_options({"cwd": "/tmp", "model": "m"})
    with pytest.raises(ConfigurationError, match="a mode that approves on its own"):
        ACPAdapter().check_options({"mode": "auto"})


def test_the_allow_rules_of_kimis_own_configuration_are_found_wherever_kimi_reads_them(
    tmp_path: Path,
) -> None:
    """Kimi reads ``allow`` rules from its ``config.toml`` (``[[permission.rules]]`` with the
    decision, ``[[permission.allow]]`` entries: a pattern, or a tool with what it matches) and
    from a project's ``.kimi-code/local.toml``, at the working folder or above it. Its ``ask``
    and ``deny`` rules let nothing run unasked."""
    home, work = tmp_path / "home", tmp_path / "repo" / "pkg"
    home.mkdir()
    work.mkdir(parents=True)
    env = {"KIMI_CODE_HOME": str(home)}
    assert acp.kimi_allows(env, str(work)) == []
    (home / "config.toml").write_text(
        '[[permission.rules]]\ndecision = "allow"\npattern = "Bash(ls *)"\n'
        '[[permission.rules]]\ndecision = "ask"\npattern = "Write"\n'
        '[[permission.rules]]\ndecision = "deny"\npattern = "Bash(rm *)"\n'
        '[[permission.allow]]\ntool = "Bash"\nmatch = "git status"\n'
        '[[permission.allow]]\ntool = "Edit"\n'
    )
    assert acp.kimi_allows(env, str(work)) == ["Bash(ls *)", "Bash(git status)", "Edit"]
    local = tmp_path / "repo" / ".kimi-code"
    local.mkdir()
    (local / "local.toml").write_text(
        '[[permission.rules]]\ndecision = "allow"\npattern = "Write"\n'
        '[[permission.rules]]\ndecision = "ask"\npattern = "Edit"\n'
    )
    # an ``ask`` rule of the same pattern stands before an ``allow`` rule, whichever file has
    # each (Kimi reads its ``ask`` rules first): that call asks — the project's ``Edit``, and
    # the project's ``allow`` of ``Write`` under the home's ``ask``
    assert acp.kimi_allows(env, str(work)) == ["Bash(ls *)", "Bash(git status)"]
    (home / "config.toml").write_text("not = toml =")  # Kimi itself refuses to start on it
    assert acp.kimi_allows(env, str(work)) == ["Write"]


async def test_a_form_the_agent_sends_while_no_turn_is_served_is_left_unfilled() -> None:
    """Nothing is there to ask a person: the agent's form is answered ``cancel``."""
    from trellis.harness.bridges import acp_live
    from trellis.harness.bridges.live import LiveSessions

    session = acp_live.ACPSession("chat", "form", LiveSessions(), owner="u", keeps=False, model="m")
    answer = await session.create_elicitation("Which?", SimpleNamespace(tool_call_id="0:x"))
    assert answer.action == "cancel"


class Answering:
    """A run whose person answers each question with the next of ``answers``."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.asked: list[tuple[str, dict[str, Any]]] = []

    async def ask(self, question: str, **fields: Any) -> Any:
        self.asked.append((question, fields))
        return self.answers.pop(0)


async def test_a_form_of_no_choice_is_filled_by_its_fields_and_left_by_words() -> None:
    """A form the agent sends whose fields pick from no values is asked as a form that may be
    answered in words: its fields fill it (``accept`` with them), words fill none of it (the
    agent is told them instead)."""
    from acp.schema import ElicitationSchema

    schema = {"type": "object", "properties": {"repo": {"type": "string"}}, "required": ["repo"]}
    mode = SimpleNamespace(requested_schema=ElicitationSchema.model_validate(schema))
    run = Answering({"repo": "acme/api"}, "whichever has the failing build")
    filled, answer = await acp._filled(run, "Which repo?", mode)  # type: ignore[arg-type]
    assert filled.action == "accept" and filled.content == {"repo": "acme/api"}
    assert answer == {"repo": "acme/api"}
    question, fields = run.asked[0]
    assert question == "Which repo?" and fields["expects"]["type"] == ["object", "string"]
    filled, answer = await acp._filled(run, "Which repo?", mode)  # type: ignore[arg-type]
    assert (filled, answer) == (None, "whichever has the failing build")


def test_a_version_outside_the_range_is_refused_saying_how_to_install() -> None:
    compat.require_binary("kimi-code", "2.8.1", command="kimi")
    compat.require_binary("kimi-code", "2.8.9", command="kimi")
    # below the tested range (2.6.2 resends a call with no arguments as '' on a resume, which
    # Anthropic's API refuses), and past it
    for outside in ("2.1.1", "2.6.2", "2.8.0", "2.9.0"):
        with pytest.raises(ConfigurationError, match=f"kimi-code {outside} answers at 'kimi'"):
            compat.require_binary("kimi-code", outside, command="kimi")
    with pytest.raises(ConfigurationError, match="reports no version"):
        compat.require_binary("kimi-code", "", command="kimi")


def test_a_calls_arguments_and_output_as_the_agent_shows_them() -> None:
    block = SimpleNamespace(content=SimpleNamespace(text='{"a": 1}'))
    assert acp._args({"x": 1}, None) == {"x": 1}
    assert acp._args(None, [block]) == {"a": 1}
    assert acp._args(None, []) == {}
    listed = SimpleNamespace(content=SimpleNamespace(text="[1]"))
    assert acp._args(None, [listed]) == {"request": "[1]"}
    prose = SimpleNamespace(content=SimpleNamespace(text="Running: ls"))
    assert acp._args(None, [prose]) == {"request": "Running: ls"}
    terminal = SimpleNamespace(terminal_id="t1")  # content with no text
    assert acp._text([terminal, block]) == '{"a": 1}'
    assert acp._output(SimpleNamespace(raw_output=None, content=[block])) == '{"a": 1}'
    assert acp._output(SimpleNamespace(raw_output=[1], content=None)) == "[1]"


def test_the_native_tools_are_kimis_own_by_their_risk() -> None:
    assert acp.native_spec("Bash", KIMI).side_effects == "write"  # Kimi's own policy asks first
    assert acp.native_spec("Agent", KIMI).tags == ["builtin", "helper"]
    assert acp.native_spec("Read", KIMI).tags == ["builtin"]  # the framework's: not counted
    assert acp.native_spec("mcp__crm__find", KIMI).server == "crm"
    assert acp.native_spec("mcp__crm__find", KIMI).tags == []  # its servers' tools: the run's
    assert acp.native_spec("Other", None).side_effects == "unknown"  # nothing said: it asks


def test_a_usage_log_reads_from_where_the_attempt_began(tmp_path: Any) -> None:
    folder = tmp_path / "sessions" / "wd" / "s1" / "agents" / "main"
    folder.mkdir(parents=True)
    log = folder / "wire.jsonl"
    log.write_text('{"type": "usage.record", "usage": {"output": 1}}\n')
    usage = acp.UsageLog(tmp_path, "s1")
    usage.start()  # an earlier attempt read that one: it is in the journal's spending
    with log.open("a") as file:
        file.write('{"type": "usage.record", "usage": {"output": 2}}\n')
    assert [r["usage"]["output"] for r in usage.records()] == [2]


def test_what_kimi_dropped_of_the_main_agents_messages_is_counted_from_its_whole_log(
    tmp_path: Path,
) -> None:
    """Kimi keeps the user's messages word for word through a compaction up to its limit, past
    it their start and end (``keptHeadUserMessageCount``, which may be 0): what it dropped of
    them — such a compaction, one whose line does not say it kept them whole, a clear, an undo
    — is counted from the main agent's log, a sub-agent's not read."""
    agents = tmp_path / "sessions" / "wd" / "s1" / "agents"
    for agent in ("agent-0", "main"):
        (agents / agent).mkdir(parents=True)
    compacted = {"type": acp.COMPACTED, "agentId": "main", "keptUserMessageCount": 3}
    lines = [
        compacted,  # kept whole: not counted
        {**compacted, "keptHeadUserMessageCount": 0},  # their start and end: counted
        {**compacted, "keptUserMessageCount": 0},  # none kept (its older shape)
        {"type": acp.COMPACTED, "agentId": "main"},  # a shape it does not say of
        {"type": "context.clear", "agentId": "main"},
        {"type": "context.undone", "agentId": "main", "turns": 1},
        {"type": "context.append_message", "agentId": "main", "content": "context.clear"},
    ]
    log = "\n".join(json.dumps(line) for line in lines)
    (agents / "main" / "wire.jsonl").write_text(f'{log}\n{{"type": "context.clear" broken\n')
    (agents / "agent-0" / "wire.jsonl").write_text(json.dumps({"type": "context.clear"}) + "\n")
    usage = acp.UsageLog(tmp_path, "s1")
    usage.start()  # whatever was read: the whole log is counted
    assert usage.dropped() == 5
    assert acp.UsageLog(tmp_path, "s2").dropped() == 0  # a session with no log yet


def test_a_sub_agents_end_is_read_after_what_it_logged_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kimi writes a sub-agent's lines (its usage) in its own log, then its end in the main
    agent's. Kimi writing both between the read of one file and the next, the end is never
    read before those lines: a run's end has what it spent."""
    agents = tmp_path / "sessions" / "wd" / "s1" / "agents"
    for agent in ("agent-0", "main"):
        (agents / agent).mkdir(parents=True)
        (agents / agent / "wire.jsonl").write_text("")
    usage = acp.UsageLog(tmp_path, "s1")
    usage.start()
    opened, real_open = [], Path.open

    def kimi_writes_between_reads(path: Path, *args: Any, **kwargs: Any) -> Any:
        opened.append(path)
        if len(opened) == 2:  # Kimi logs the task's usage, then its end, now
            with real_open(agents / "agent-0" / "wire.jsonl", "a") as file:
                file.write('{"type": "usage.record", "usage": {"output": 300}}\n')
            with real_open(agents / "main" / "wire.jsonl", "a") as file:
                file.write('{"type": "task.terminated", "info": {"agentId": "agent-0"}}\n')
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", kimi_writes_between_reads)
    read = [entry["type"] for _, entry in usage.entries()]
    monkeypatch.setattr(Path, "open", real_open)
    read += [entry["type"] for _, entry in usage.entries()]
    assert read == ["usage.record", "task.terminated"]


@pytest.mark.parametrize("named", ["s1", "..", "../wd", "s1/agents"])
def test_a_usage_logs_removal_takes_only_its_sessions_own_folder(
    tmp_path: Path, named: str
) -> None:
    """KIMI-LIVE-1: the session's folder, in whichever workspace's it is, goes; another
    session's, another workspace's, Kimi's config and login stay — whatever the agent named
    its session (a name that climbs out of a workspace's folder removes nothing)."""
    for workspace, session in [("wd", "s1"), ("wd", "s2"), ("other", "s3")]:
        (tmp_path / "sessions" / workspace / session / "agents" / "main").mkdir(parents=True)
    (tmp_path / "config.toml").write_text("")
    (tmp_path / "credentials").mkdir()
    acp.UsageLog(tmp_path, named).removed()
    left = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.glob("sessions/*/*"))
    gone = ["sessions/wd/s1"] if named == "s1" else []
    assert left == sorted({"sessions/other/s3", "sessions/wd/s1", "sessions/wd/s2"} - set(gone))
    assert (tmp_path / "config.toml").exists() and (tmp_path / "credentials").is_dir()
    assert (tmp_path / "sessions" / "wd" / "s1" / "agents").is_dir() == (named != "s1")


def test_a_run_home_of_an_agent_with_no_profile_keeps_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SOME_SETTING", "kept")
    target = acp.ACPAgent(command=("agent",), env={"OWN": "1"})
    home = acp.RunHome(target, SimpleNamespace(run_id="run_home_test"))  # type: ignore[arg-type]
    env = home.env()
    assert env["SOME_SETTING"] == "kept" and env["OWN"] == "1"
    assert "KIMI_CODE_HOME" not in env or env["KIMI_CODE_HOME"] != str(home.agent_home)
    import shutil

    shutil.rmtree(home.root)


#: How this machine reaches the network, written out here (not the adapter's own names).
NETWORK = (
    "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy",
    "NO_PROXY", "no_proxy",
    "NODE_EXTRA_CA_CERTS", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
)  # fmt: skip


@pytest.mark.parametrize("unset", [(), NETWORK[1::2]])
def test_a_sandboxed_run_home_keeps_only_how_this_machine_reaches_the_network(
    monkeypatch: pytest.MonkeyPatch, unset: tuple[str, ...]
) -> None:
    """The sandboxed agent's process calls its model from this machine: it keeps the proxy and
    certificate-authority variables that are set (none that is not), and no other variable."""
    import shutil

    for name in NETWORK:
        monkeypatch.delenv(name, raising=False)
        if name not in unset:
            monkeypatch.setenv(name, f"value-of-{name}")
    monkeypatch.setenv("SECRET_TOKEN", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    target = acp.ACPAgent(command=("agent",), env={"OWN": "1"}, sandbox=SimpleNamespace())  # type: ignore[arg-type]
    home = acp.RunHome(target, SimpleNamespace(run_id="run_home_network"))  # type: ignore[arg-type]
    try:
        env = home.env()
    finally:
        shutil.rmtree(home.root)
    assert {k: v for k, v in env.items() if k in NETWORK} == {
        name: f"value-of-{name}" for name in NETWORK if name not in unset
    }
    assert "SECRET_TOKEN" not in env and "AWS_SECRET_ACCESS_KEY" not in env
    assert env["OWN"] == "1" and env["HOME"] == str(home.home)


async def test_the_usage_log_is_read_until_it_stops_growing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(acp, "SETTLE_STEP", 0.0)
    attempt = acp.Attempt(ACPAdapter(), SimpleNamespace(), kimi())  # type: ignore[arg-type]
    attempt.usage = SimpleNamespace(ended=True)  # type: ignore[assignment]  # its end is read
    reads = iter([2, 1, 1, 0, 5])
    monkeypatch.setattr(attempt, "_accounted", lambda: next(reads))
    await attempt._settled()
    assert next(reads) == 5  # read until a read found nothing new


async def test_a_turns_end_logged_late_is_still_read(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kimi logs a turn's end (``turn.ended``, a step limit's reason in it) a moment after the
    turn's last usage: the turn is settled only once that line is read."""
    import asyncio
    import json

    monkeypatch.setattr(acp, "SETTLE_STEP", 0.01)
    folder = tmp_path / "sessions" / "wd" / "s1" / "agents" / "main"
    folder.mkdir(parents=True)
    log = folder / "wire.jsonl"
    log.write_text('{"type": "usage.record", "usage": {"output": 1}}\n')
    attempt = acp.Attempt(ACPAdapter(), SimpleNamespace(), kimi())  # type: ignore[arg-type]
    attempt.runtime = SimpleNamespace()  # type: ignore[assignment]
    attempt.target = SimpleNamespace(model=None)  # type: ignore[assignment]
    attempt.usage = acp.UsageLog(tmp_path, "s1")
    monkeypatch.setattr(acp.budget, "account", lambda *args, **kwargs: None)
    ended = {
        "type": acp.TURN_ENDED,
        "agentId": "main",
        "error": {"code": acp.AT_STEP_LIMIT, "details": {"maxSteps": 1}},
    }

    async def late() -> None:
        await asyncio.sleep(0.1)  # past several settle steps with nothing new
        with log.open("a") as file:
            file.write(json.dumps(ended) + "\n")

    writing = asyncio.create_task(late())
    await attempt._settled()
    await writing
    assert attempt.usage.limited == 1  # the step limit was read: the run asks once more
    assert attempt.usage.ended


async def test_a_prompt_waits_for_the_agent_to_be_free_and_fails_when_it_never_is() -> None:
    """A prompt is sent once the agent runs no turn of its own (``Keeper.settled``): one that
    never ends fails the turn — a prompt sent then would be queued behind it, unseen."""
    from trellis.harness.bridges.acp_live import QUEUED

    async def never() -> bool:
        return False

    attempt = acp.Attempt(ACPAdapter(), SimpleNamespace(), kimi())  # type: ignore[arg-type]
    attempt.session = SimpleNamespace(settled=never)  # type: ignore[assignment]
    with pytest.raises(acp.ACPRunError, match="queued the prompt"):
        async for _ in attempt._turn("hi"):
            pass
    assert "queued the prompt" in QUEUED


async def test_a_request_still_being_answered_as_the_attempt_ends_is_given_up() -> None:
    """The attempt ending (``Attempt.stopped``) cancels a request it is still answering — a
    decision, a command the agent waits on — and waits for it, before the connection closes;
    one already answered is left as it is."""
    import asyncio

    attempt = acp.Attempt(ACPAdapter(), SimpleNamespace(), kimi())  # type: ignore[arg-type]
    pending = asyncio.get_running_loop().create_future()
    answering = asyncio.create_task(asyncio.wait_for(pending, None))
    answered = asyncio.create_task(asyncio.sleep(0))
    await answered
    attempt.handling |= {answering, answered}
    await attempt.stopped()
    assert answering.cancelled() and not answered.cancelled()


async def test_a_sandboxed_command_still_running_as_the_attempt_ends_is_stopped() -> None:
    """The attempt ending (``Sandboxed.stopped``) stops each of its sandbox's commands still
    running and waits for it; one that ended is left as it is."""
    import asyncio

    events = SimpleNamespace(warning=lambda *_: None)
    runtime = SimpleNamespace(added=[], agent_id="runs-on", events=events)
    target = SimpleNamespace(sandbox=SimpleNamespace())
    boxed = acp.Sandboxed(target, runtime, SimpleNamespace(work="/w"))  # type: ignore[arg-type]
    running = asyncio.create_task(asyncio.sleep(30))
    ended = asyncio.create_task(asyncio.sleep(0))
    await ended
    boxed.terminals |= {"terminal-1": (running, None), "terminal-2": (ended, None)}
    await boxed.stopped()
    assert running.cancelled() and not ended.cancelled()


async def test_a_sandbox_that_cannot_make_kimis_folder_is_a_configuration_error_naming_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """In a sandbox with no workspace of the isolation layer's, Kimi's folder is made at its
    host path (:data:`acp.LINKED_WORK`); where that command fails (a read-only root, a provider
    with no POSIX shell) the run is not left with paths that do not exist: a
    ``ConfigurationError`` naming the provider, said once in the log with the run's id."""
    from trellis.harness.sandbox.base import ExecResult, SandboxRef

    class Box:
        ref = SandboxRef(provider="readonly-cloud", id="b1")

        async def exec(self, command: str, **_: Any) -> ExecResult:
            return ExecResult(exit_code=1, stderr="mkdir: Read-only file system")

    async def opened(_runtime: Any, *, changes: bool = False) -> Box:
        return Box()

    events = SimpleNamespace(warning=lambda *_: None)
    runtime = SimpleNamespace(added=[], agent_id="runs-on", events=events, run_id="run_9")
    target = SimpleNamespace(sandbox=SimpleNamespace(opened=opened))
    boxed = acp.Sandboxed(target, runtime, SimpleNamespace(work="/h/w"))  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="readonly-cloud"):
        await boxed.box()
    said = [r.getMessage() for r in caplog.records if "readonly-cloud" in r.getMessage()]
    assert len(said) == 1 and "run_9" in said[0], said


def test_kimi_is_refused_without_ripgrep_on_its_path_never_left_to_download_it(
    tmp_path: Path,
) -> None:
    """Kimi's Glob runs ripgrep (``rg``); without it on the PATH Kimi Code downloads it from its
    own CDN at the first Glob, or fails there. The harness says what to install, before the run."""
    found = tmp_path / "with"
    found.mkdir()
    (found / "rg").write_text("#!/bin/sh\n")
    (found / "rg").chmod(0o755)
    assert acp.missing(acp.KIMI, {"PATH": str(found)}) is None
    said = acp.missing(acp.KIMI, {"PATH": str(tmp_path / "without")})
    assert said is not None and "ripgrep" in said and "apt-get install -y ripgrep" in said
    assert acp.missing(acp.Profile(name="other", builtins={}), {"PATH": ""}) is None


def test_a_sessions_own_folder_holds_what_kimi_saved_of_its_tools_and_nothing_else(
    tmp_path: Path,
) -> None:
    """``UsageLog.holds``: the session's folder (``sessions/<workspace>/<session>``) holds the
    long outputs Kimi keeps of its own tools; another session's, a path out of it by ``..``, a
    relative one and one elsewhere are not."""
    usage = acp.UsageLog(tmp_path, "session_1")
    own = tmp_path / "sessions" / "wd_work" / "session_1" / "agents" / "main"
    assert usage.holds(str(own / "tasks" / "bash-1" / "output.log"))
    assert usage.holds(str(own.parent.parent))
    assert not usage.holds(str(tmp_path / "sessions" / "wd_work" / "session_2" / "x.log"))
    assert not usage.holds(str(own / ".." / ".." / ".." / "session_2" / "x.log"))
    assert not usage.holds("sessions/wd_work/session_1/x.log")
    assert not usage.holds(str(tmp_path / "config.toml"))
    assert not usage.holds(str(tmp_path / "sessions" / "wd_work"))


@pytest.mark.parametrize("before", ["none", "empty", "linked", "stale", "held", "clash"])
async def test_the_agents_folder_is_the_sandboxs_folder_or_the_run_says_why(
    tmp_path: Path, before: str
) -> None:
    """The path the agent works in is the sandbox's working directory, by construction
    (:data:`acp.LINKED_WORK`), with a provider that shares this machine's disk too, where
    the harness made that path first (the agent's own working folder), or a sandbox made again
    from its snapshot holds the link already, or an old link points elsewhere. What that folder
    held (the harness's kept results for the agent) is copied into the sandbox's first; a file
    that differs from the sandbox's is not overwritten, nor the folder kept beside the
    sandbox's as if it were it: the command fails, which the run says (``UNMADE_WORK``)."""
    import posixpath
    import shlex

    from tests.support.remote_sandbox import RemoteSandboxes
    from trellis.harness.sandbox.base import SandboxRef, SandboxSpec

    service = RemoteSandboxes(tmp_path / "service")
    box = await service.create(SandboxRef(provider="remote", id="r1"), SandboxSpec())
    here = (await box.exec("pwd -P")).stdout.strip()
    work = tmp_path / "trellis-acp" / "run" / "work"
    work.parent.mkdir(parents=True)
    if before == "empty":
        work.mkdir()
    elif before == "linked":
        work.symlink_to(here)
    elif before == "stale":
        work.symlink_to(tmp_path / "elsewhere")
    elif before in ("held", "clash"):
        (work / ".results").mkdir(parents=True)
        (work / ".results" / "r1").write_text("kept rows")
        (work / "kept.txt").write_text("mine")
        if before == "clash":
            (Path(here) / "kept.txt").write_text("the sandbox's")
    command = acp.LINKED_WORK.format(
        work=shlex.quote(str(work)), parent=shlex.quote(posixpath.dirname(str(work)))
    )
    made = await box.exec(command)
    if before == "clash":
        assert made.exit_code != 0 and (work / "kept.txt").read_text() == "mine"
        assert (Path(here) / "kept.txt").read_text() == "the sandbox's"
        return
    assert made.exit_code == 0, made.stderr
    assert work.resolve() == Path(here).resolve()  # noqa: ASYNC240 - a test's own folders
    if before == "held":  # what the harness put there for the agent, there still
        assert (work / ".results" / "r1").read_text() == "kept rows"
        assert (work / "kept.txt").read_text() == "mine"
    (work / "outputs").mkdir(exist_ok=True)
    (work / "outputs" / "top20.xlsx").write_text("x")
    assert (Path(here) / "outputs" / "top20.xlsx").exists()  # the user's file, where it is read


async def test_a_sandbox_failure_reaches_the_agent_with_its_own_words() -> None:
    """A read, write or command the run's sandbox fails is answered with the sandbox's own
    message (the agent's model reads it), never a bare "Internal error"; only a file that is
    not there is "Resource not found"."""
    from acp import RequestError

    from trellis.contracts import ToolError
    from trellis.harness.sandbox.base import NoSuchFile

    broken = "/w/a.csv was not written: unshare: cannot change root filesystem propagation"

    class Box:
        async def read(self, path: str) -> bytes:
            if path == "missing":
                raise NoSuchFile(f"there is no file /w/{path} in the sandbox", source="tools")
            raise ToolError(broken, source="tools")

        async def write(self, path: str, data: bytes) -> None:
            raise ToolError(broken, source="tools")

    async def opened(*_: Any, **__: Any) -> Box:
        return Box()

    async def unopened(*_: Any, **__: Any) -> Box:
        raise ToolError(broken, source="tools")

    events = SimpleNamespace(warning=lambda *_: None)
    runtime = SimpleNamespace(added=[], agent_id="runs-on", events=events, run_id="run_9")
    target = SimpleNamespace(sandbox=SimpleNamespace())
    boxed = acp.Sandboxed(target, runtime, SimpleNamespace(work="/w"))  # type: ignore[arg-type]
    boxed.box = opened  # type: ignore[method-assign]
    with pytest.raises(RequestError) as missing:
        await boxed.read("missing", None, None)
    assert (missing.value.code, str(missing.value)) == (-32002, "Resource not found")
    for failing in (boxed.read("a.csv", None, None), boxed.write("a.csv", "x")):
        with pytest.raises(RequestError) as failed:
            await failing
        assert str(failed.value) == broken and failed.value.code == -32603
    boxed.box = unopened  # type: ignore[method-assign]
    with pytest.raises(RequestError) as unread:
        await boxed.read("a.csv", None, None)
    assert str(unread.value) == broken
    made = await boxed.create("echo", ["hi"], {}, None)
    await boxed.wait(made.terminal_id)
    assert broken in boxed.output(made.terminal_id).output


def test_kimis_own_turn_that_goes_on_in_the_users_prompt_ended() -> None:
    """Kimi says its own turn goes on in another, and what comes is a prompt of the user's
    queued behind it: its own turn ended there, with what it said, and the session is free."""
    from trellis.harness.bridges import acp_live
    from trellis.harness.bridges.live import LiveSessions

    session = acp_live.ACPSession("chat", "form", LiveSessions(), owner="u", keeps=True, model="m")
    task = {"kind": "task", "taskId": "a1"}
    said = {"type": "content.part", "turnId": "1", "part": {"type": "text", "text": "Noted."}}
    ended = {"turnId": 1, "continuation": "turn"}
    session._turned("turn.prompt", {"origin": task, "promptId": "p1", "turnId": 1})
    session._turned("context.append_loop_event", {"event": said})
    session._turned("turn.ended", ended)
    assert session.injected and not session._settled.is_set()  # it goes on
    session._turned("turn.prompt", {"origin": {"kind": "user"}, "promptId": "p2", "turnId": 2})
    assert not session.injected and session._settled.is_set() and session._told == {"a1": "Noted."}
    # the user's own turn that ends so is no turn of Kimi's own
    session._turned("turn.ended", {"turnId": 2, "continuation": "turn"})
    assert session._settled.is_set() and not session.injected
