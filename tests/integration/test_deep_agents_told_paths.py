"""The told-path contract of the Deep Agents shapes: every path and route the model is told —
Deep Agents' stub of a result it saved, the note the harness adds to it, the files note beside
``execute``, the scratch note of a file the user cannot open — is taken from what the model
was actually sent, never from a constant of the harness's, and exercised for real; and every
"X cannot see Y" it is told is checked to be true. Three shapes: ``ReAct`` on Deep Agents
(``backend=default_files()``), a ``create_deep_agent`` graph with the harness's middleware on
the harness's shell, and a ``task`` helper of that graph given the harness's middleware — on
the default shell (a plain folder of the run's, ``LocalFolders``: the service's own user, root
or not, under umask 022 and 077). The shell's own paths (``/outputs``, the workspace) are the
shell-paths contract's."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Final

import pytest
from langchain_core.messages import BaseMessage, ToolMessage

from tests.support.chat_model import ScriptedChatModel
from trellis import Harness, ReAct, middleware, sandbox, tool
from trellis.contracts import RunStatus
from trellis.harness import sandbox as sandbox_module
from trellis.harness.adapters.base import TOOLS_ATTRIBUTE
from trellis.harness.sandbox import default_files
from trellis.harness.sandbox.local import LocalFolders

pytestmark = pytest.mark.host_execution

ROWS: Final = "sku,price\n" + "\n".join(f"SKU-{i:05d},{i % 250 + 0.99}" for i in range(9000))
#: a path the model is told a saved result is at, in any note
SAVED_AT: Final = re.compile(r"/large_tool_results/[^\s'\"`),;]+")
SHAPES: Final = ("react-deep", "deepagents", "helper")


@tool(side_effects="read")
def catalog() -> str:
    """The whole catalogue as CSV."""
    return ROWS


Step = Callable[[list[BaseMessage], dict[str, str]], Any]


class Told(ScriptedChatModel):
    """A scripted model whose turn may be a function of what it was sent (its messages and its
    tools' descriptions): a path is read from the text the model was given."""

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> Any:  # fmt: skip
        if self.turns and callable(self.turns[0]):
            self.turns[0] = self.turns[0](messages, self.described[-1])
        return super()._generate(messages, stop, run_manager, **kwargs)


def last(messages: list[BaseMessage]) -> str:
    return str(next(m for m in reversed(messages) if isinstance(m, ToolMessage)).content)


def said(model: Told) -> list[str]:
    """What the tools answered in the conversation that made the calls (a helper's, under a
    ``task``): the one the model was sent the most tool results in."""
    return max(
        ([str(m.content) for m in sent if isinstance(m, ToolMessage)] for sent in model.seen),
        key=len,
    )


@pytest.fixture(params=[0o022, 0o077], ids=["umask022", "umask077"])
def shell(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch,
          tmp_path: Path) -> Iterator[int]:  # fmt: skip
    """The shell the harness gives the agent by itself, the default: a plain folder of the
    run's (``LocalFolders``), as the service's own user, whoever that is — under either umask
    a service is commonly given."""
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(LocalFolders(tmp_path)))
    was = os.umask(request.param)
    try:
        yield request.param
    finally:
        os.umask(was)


def built(shape: str, model: Told) -> Any:
    """The agent of ``shape`` on ``model``; a helper's turns follow the parent's ``task``."""
    if shape == "react-deep":
        return ReAct("Work.", model, tools=[catalog], context_window=200_000,
                     max_steps=12, backend=default_files())  # fmt: skip
    from deepagents import create_deep_agent
    from langgraph.checkpoint.memory import InMemorySaver

    helpers: list[Any] = []
    if shape == "helper":
        stack = middleware(max_steps=12, context_window=200_000)
        helpers = [{"name": "worker", "description": "Does the work.", "system_prompt": "Work.",
                    "model": model, "middleware": stack}]  # fmt: skip
    graph = create_deep_agent(
        model=model, tools=[], system_prompt="Work.", subagents=helpers, checkpointer=InMemorySaver(),
        middleware=middleware(max_steps=12, context_window=200_000), name="deep",
    )  # fmt: skip
    setattr(graph, TOOLS_ATTRIBUTE, [catalog])
    return graph


def script(shape: str, turns: list[Any]) -> list[Any]:
    """``turns`` as ``shape`` plays them: a helper's after its parent's ``task``, the parent's
    answer after the helper's."""
    if shape != "helper":
        return turns
    task = ("task", {"description": "Do the work.", "subagent_type": "worker"})
    return [task, *turns, "done"]


async def ran(harness: Harness, shape: str, turns: list[Any]) -> Told:
    model = Told(turns=script(shape, turns))
    done = await harness.wrap(built(shape, model), id=shape.replace("-", "")).run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    return model


# --------------------------------------------------------------------------- saved results
@pytest.mark.parametrize("shape", SHAPES)
async def test_a_saved_result_is_read_by_a_command_at_every_path_it_is_told(
    harness: Harness, shell: int, shape: str
) -> None:
    """Deep Agents saves a result over 80,000 characters in the graph's state and names its
    path; the stub says too, as the harness's own do, that the file is there for code. Each
    path the stub names is read by a command: every row."""
    told: list[str] = []

    def count(messages: list[BaseMessage], _: dict[str, str]) -> Any:
        stub = last(messages)
        told.append(stub)
        paths = sorted(set(SAVED_AT.findall(stub)))
        assert paths, stub
        return ("execute", {"command": "; ".join(f"wc -l < {p}" for p in paths)})

    model = await ran(harness, shape, [("catalog", {}), count, "done"])
    [stub] = told
    paths = set(SAVED_AT.findall(stub))
    counted = said(model)[-1]
    assert counted.split()[: len(paths)] == ["9000"] * len(paths), counted
    assert "in your sandbox, for what a query cannot make" in stub  # the code sentence
    assert "Read that file in code with execute" in stub


@pytest.mark.parametrize(
    "call", [("sandbox_exec", "command", "[ -f {path} ]"), ("sandbox_read", "path", "{path}")]
)
async def test_a_saved_result_is_in_the_sandbox_its_tools_run_code_and_read_in(
    harness: Harness, call: tuple[str, str, str]
) -> None:
    """A Deep Agents graph whose files are its state (no ``execute``) with a sandbox among its
    tools: the stub of a result Deep Agents saved says the file is in the sandbox for
    ``sandbox_exec`` — so that sandbox holds it, every row, whether a command runs there or a
    file is read there first."""
    from deepagents import create_deep_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from tests.support.sandbox import FakeSandboxes

    boxes = FakeSandboxes()
    told: list[str] = []
    name, arg, value = call

    def use(messages: list[BaseMessage], _: dict[str, str]) -> Any:
        told.append(last(messages))
        [path] = set(SAVED_AT.findall(told[0]))
        return (name, {arg: value.format(path=path)})

    model = Told(turns=[("catalog", {}), use, "done"])
    graph = create_deep_agent(
        model=model, tools=[], system_prompt="Work.", checkpointer=InMemorySaver(),
        middleware=middleware(max_steps=12, context_window=200_000), name="deep",
    )  # fmt: skip
    setattr(graph, TOOLS_ATTRIBUTE, [catalog, sandbox(boxes).tools()])
    done = await harness.wrap(graph, id="deepsandbox").run("go", user="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    [stub] = told
    assert "Read that file in code with sandbox_exec" in stub, stub[:2_000]
    [path] = set(SAVED_AT.findall(stub))
    answered = said(model)[-1]
    assert "failed" not in answered, answered[:1_000]
    assert boxes.contents[path].decode() == ROWS
