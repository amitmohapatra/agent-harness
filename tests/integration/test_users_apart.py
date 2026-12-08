"""Two users at once, memory off: each asks in a thread of the same name, each run writes a file of
the same name, and each user gets their own file and never the other's (a link of another
user's run is ``404``); once the runs end, no sandbox of theirs is left. With no memory a
deployment is one tenant (``Harness(memory=False)``: the local tenant), so its users are what
keeps runs apart.

Where: this machine's isolation layer (``HostSandbox``: each run its own uid and workspace;
needs root and util-linux) and the shell the harness gives with no sandbox (``LocalFolders``: a
folder per run), through ``ReAct`` and a Deep Agent given the sandbox as its backend, asked as a
chat UI asks (``serve_chat``)."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any, Final

import httpx
import pytest
from fastapi import FastAPI, Request
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

from tests.support.chat_model import ScriptedChatModel, own_words
from trellis import Harness, ReAct, Settings, deep_agent, sandbox
from trellis.harness import sandbox as sandbox_module
from trellis.harness.agui.sse import decode
from trellis.harness.sandbox.local import LABELS, LocalFolders

pytestmark = pytest.mark.host_execution

PATH: Final = "/agui"
#: Each user and the word they ask to be written: their file must hold it, and only it.
WORDS: Final = {"ada": "WORD-ada-41", "bob": "WORD-bob-73"}
WORD: Final = re.compile(r"WORD-[a-z]+-\d+")


class EachUsersOwn(ScriptedChatModel):
    """A model both users' runs share at once, so each answer is read from that run's messages
    alone: write the word the user asked for into ``outputs/report.csv``, then answer with what
    the command printed."""

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kw: Any
    ) -> Any:
        asked = " ".join(own_words(m.content) for m in messages if isinstance(m, HumanMessage))
        ran = [own_words(m.content) for m in messages if isinstance(m, ToolMessage)]
        if ran:
            self.turns = [f"Written: {ran[-1]}"]
        else:
            word = WORD.findall(asked)[-1]
            write = f"mkdir -p outputs && printf '%s' {word} > outputs/report.csv"
            self.turns = [("execute", {"command": f"{write} && cat outputs/report.csv"})]
        return super()._generate(messages, stop, run_manager, **kw)


def user_of(request: Request) -> str:
    return request.headers.get("x-user", "")


async def asked(client: httpx.AsyncClient, user: str, word: str) -> str:
    """``user``'s question in thread ``t1``, its pauses for a person approved; the ``url`` of the
    one file the run gives."""
    headers = {"x-user": user}
    payload: dict[str, Any] = {
        "threadId": "t1",
        "messages": [{"id": "m1", "role": "user", "content": f"Write {word} into the report."}],
    }
    events: list[dict[str, Any]] = []
    for _ in range(6):
        response = await client.post(f"{PATH}/run", json=payload, headers=headers)
        assert response.status_code == 200, response.text[:500]
        events += [event for _, event in decode(response.text)]
        outcome = events[-1].get("outcome") or {}
        if outcome.get("type") != "interrupt":
            break
        answer = {"interruptId": outcome["interrupts"][0]["id"], "decision": "approve"}
        payload = {"threadId": "t1", "resume": [answer]}
    assert events[-1]["type"] == "RUN_FINISHED", events[-1]
    assert events[-1]["outcome"] == {"type": "success"}, events[-1]
    files = [e["value"] for e in events if e.get("name") == "file"]
    assert [f["file"] for f in files] == ["report.csv"], files
    return str(files[0]["url"])


def place(where: str, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    """The sandbox provider for ``where``, and the sandbox to give the agent (``None``: the
    shell the harness gives by itself, which is the provider's)."""
    if where == "shell":
        provider = LocalFolders(tmp / "runs")
        monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(provider))
        return provider, None
    from tests.support.isolation import root_helper
    from trellis.harness.sandbox.isolation import HostSandbox

    provider = HostSandbox(root=str(tmp / "iso"), helper=root_helper())
    return provider, sandbox(provider)


def built(framework: str, model: EachUsersOwn, box: Any) -> Any:
    if framework == "react":
        return ReAct("Write what the user asks for.", model, **({"backend": box} if box else {}))
    from deepagents import create_deep_agent

    return create_deep_agent(model=model, **deep_agent(box))


@pytest.mark.parametrize("framework", ["react", "deepagents"])
@pytest.mark.parametrize("where", ["shell", "isolation"])
async def test_two_users_at_once_get_their_own_file_of_the_same_name_and_never_the_others(
    where: str, framework: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, box = place(where, tmp_path, monkeypatch)
    config = Settings(host_execution="allow", files_url=(tmp_path / "files").as_uri())
    async with Harness(config=config, memory=False) as h:
        # each model call waits a little, so both users' runs are in it at once
        model = EachUsersOwn(turns=[], stall=0.2)
        agent = h.wrap(built(framework, model, box), id=f"{framework}-{where}")
        app = FastAPI()
        agent.serve_chat(app, path=PATH, identity=user_of)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://ui") as client:
            urls = await asyncio.gather(*(asked(client, u, w) for u, w in WORDS.items()))
            assert len(set(urls)) == len(urls), urls
            for (user, word), url in zip(WORDS.items(), urls, strict=True):
                mine = await client.get(url, headers={"x-user": user})
                assert mine.status_code == 200 and mine.content == word.encode(), mine.text
                for other in set(WORDS) - {user}:
                    theirs = await client.get(url, headers={"x-user": other})
                    assert theirs.status_code == 404, (other, url, theirs.text)
    assert await provider.labelled({}) == []
    if where == "shell":
        assert [p.name for p in (tmp_path / "runs").iterdir() if p.name != LABELS] == []
