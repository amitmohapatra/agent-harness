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


@tool
def approve() -> str:
    """Sends the order (a person approves it first)."""
    return "sent"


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
        return ReAct("Work.", model, tools=[catalog, approve], context_window=200_000,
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
    setattr(graph, TOOLS_ATTRIBUTE, [catalog, approve])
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


async def delivered(harness: Harness) -> dict[str, bytes]:
    found = await harness.files.files("")
    return {name: await harness.files.read(folder, name) or b"" for folder, name, _ in found}


def note(described: dict[str, str]) -> str:
    """The files note the model is told beside its commands (``execute``'s description)."""
    return described["execute"]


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


# --------------------------------------------------------------------------- the files note
@pytest.mark.parametrize("shape", SHAPES)
async def test_no_false_line_reaches_the_model_and_the_note_is_said_once(
    harness: Harness, shell: int, shape: str
) -> None:
    """Deep Agents' lines that are false beside the harness's shell never reach the model as
    they are: ``read_file`` rather than ``cat`` is taken out, and its list of what the shell
    cannot reach (the graph's files, ``/``) is followed by the folders it can; the note that
    says what is true is in ``execute``'s description, once."""
    model = await ran(harness, shape, ["done"])
    for sent, described in zip(model.seen, model.described, strict=True):
        text = "\n".join([*(str(m.content) for m in sent), *described.values()])
        assert "Use read_file rather than cat" not in text  # nor search with the file tools
        if "not accessible from the shell" in text:  # Deep Agents' list: corrected after it
            assert "are there for the shell too" in text
        said_note = note(described)
        assert said_note.count("/outputs/") >= 1
        assert said_note.count("Your file tools") == 1


@pytest.mark.parametrize("shape", SHAPES)
async def test_a_file_written_in_outputs_is_the_users_and_a_commands(
    harness: Harness, shell: int, shape: str
) -> None:
    """A file ``write_file`` puts directly in ``/outputs/`` is said to be the user's and a
    command's: a command reads it at the folder the write's result names, and the user is
    given it as the model last left it (edited after the command)."""
    folder: list[str] = []

    def read(messages: list[BaseMessage], _: dict[str, str]) -> Any:
        said = last(messages)
        [named] = re.findall(r"This file is in (/\S+/): the user is given it", said) or ["?"]
        assert "your commands find it there too" in said, said
        folder.append(named)
        return ("execute", {"command": f"cat {named}made.txt"})

    def edit(_: list[BaseMessage], __: dict[str, str]) -> Any:
        return ("edit_file", {"file_path": f"{folder[0]}made.txt", "old_string": "made",
                              "new_string": "remade"})  # fmt: skip

    write = ("write_file", {"file_path": "/outputs/made.txt", "content": "made\n"})
    model = await ran(harness, shape, [write, read, edit, "done"])
    assert said(model)[1].startswith("made"), said(model)
    assert (await delivered(harness)).get("made.txt") == b"remade\n"


@pytest.mark.parametrize("shape", SHAPES)
async def test_a_file_written_in_outputs_with_no_command_after_is_the_users(
    harness: Harness, shell: int, shape: str
) -> None:
    """Written by ``write_file`` with no command run in the run at all: given all the same."""
    await ran(harness, shape, [("write_file", {"file_path": "/outputs/only.txt",
                                               "content": "only\n"}), "done"])  # fmt: skip
    assert (await delivered(harness)).get("only.txt") == b"only\n"


@pytest.mark.parametrize("shape", SHAPES)
async def test_a_file_written_in_outputs_before_a_pause_is_the_users_after_it(
    harness: Harness, shell: int, shape: str
) -> None:
    """Written before the run waits for a person, and given once the run, resumed in an
    attempt of its own, succeeds: what the user is given is read from the state the run
    ended with, not from the attempt that wrote it."""
    turns = [("write_file", {"file_path": "/outputs/kept.txt", "content": "kept\n"}),
             ("approve", {}), "done"]  # fmt: skip
    model = Told(turns=script(shape, turns))
    agent = harness.wrap(built(shape, model), id=shape.replace("-", ""))
    paused = await agent.run("go", user="ada")
    assert paused.status is RunStatus.PAUSED and paused.interrupt is not None, paused.error
    assert "kept.txt" not in await delivered(harness)
    done = await agent.resume(paused.interrupt.interrupt_id, "approve", reviewer="ada")
    assert done.status is RunStatus.SUCCESS, done.error
    assert (await delivered(harness)).get("kept.txt") == b"kept\n"


async def test_a_file_in_outputs_past_what_the_user_may_be_given_is_not_written(
    harness: Harness, shell: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One past ``sandbox.OUTPUT_MAX_BYTES`` is not written in the shell (a warning says
    so), nor given."""
    monkeypatch.setattr(sandbox_module, "OUTPUT_MAX_BYTES", 4)
    turns = [("write_file", {"file_path": "/outputs/big.txt", "content": "too long"}),
             ("execute", {"command": "ls outputs/; echo listed"}), "done"]  # fmt: skip
    model = await ran(harness, "react-deep", turns)
    assert said(model)[-1].startswith("listed") and "big.txt" not in said(model)[-1]
    assert "big.txt" not in await delivered(harness)


@pytest.mark.parametrize("shape", SHAPES)
async def test_what_the_note_says_each_side_cannot_see_is_true(
    harness: Harness, shell: int, shape: str
) -> None:
    """The note says the file tools and the commands see separate files elsewhere: a file
    ``write_file`` made outside ``/outputs/`` is not a command's, and a file a command made is
    not ``read_file``'s — and the route it gives for each works: a command writes the file a
    command reads, a command reads the file a command wrote."""
    noted: list[str] = []

    def write(_: list[BaseMessage], described: dict[str, str]) -> Any:
        noted.append(note(described))
        return ("write_file", {"file_path": "/notes.txt", "content": "tides\n"})

    turns = [
        write,
        ("execute", {"command": "cat /notes.txt notes.txt; echo exit=$?"}),
        ("execute", {"command": "printf 'swell\\n' > made.txt; cat made.txt"}),
        ("read_file", {"file_path": "/made.txt"}),
        "done",
    ]
    model = await ran(harness, shape, turns)
    [told] = noted
    assert "see separate files" in told and "with a command" in told
    cat, made, read = said(model)[-3:]
    assert "tides" not in cat and "exit=1" in cat, cat  # the command does not see it
    assert "swell" in made  # the route: a command reads what a command wrote
    assert "swell" not in read, read  # read_file does not see it


# --------------------------------------------------------------------------- the scratch note
@pytest.mark.parametrize("shape", SHAPES)
async def test_the_scratch_note_names_the_route_to_the_user_and_it_works(
    harness: Harness, shell: int, shape: str
) -> None:
    """A file written where the user cannot open it is said to be so, with the route that
    gives it to them — never that no file can be made for them; that route, as told, works."""
    told: list[str] = []

    def again(messages: list[BaseMessage], _: dict[str, str]) -> Any:
        told.append(last(messages))
        [route] = re.findall(r"write it directly in (/outputs/)", told[0]) or ["?"]
        return ("write_file", {"file_path": f"{route}chart.txt", "content": "bars\n"})

    await ran(harness, shape, [("write_file", {"file_path": "/notes.txt", "content": "x"}),
                               again, "done"])  # fmt: skip
    [scratch] = told
    assert "the user cannot open or download it" in scratch
    assert "Nor can your commands" not in scratch and "No tool of this run" not in scratch
    assert (await delivered(harness)).get("chart.txt") == b"bars\n"
