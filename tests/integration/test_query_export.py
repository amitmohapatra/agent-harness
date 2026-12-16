"""``query_result(save_as=...)``: a query's whole result kept as a file for the user (CSV, or
Excel with the ``xlsx`` extra) through ``Runtime.save_file`` — offered only to a run with no
tool that runs code (``tools.export.runs_code``), which every adapter's tool set reads per run:
``ReAct`` and ``middleware()`` per model call, OpenAI Agents, Claude and MCP per attempt."""

from __future__ import annotations

import asyncio
import csv
import io
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import pytest
from claude_agent_sdk import ClaudeAgentOptions
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.utils.function_calling import convert_to_openai_tool
from openpyxl import load_workbook

from tests.support.adapters import BUILDERS, CLI
from tests.support.arm import arm, resolved
from tests.support.models import ScriptedChat
from tests.support.planned import FINAL, Call
from tests.support.sandbox import FakeSandboxes
from trellis import Harness, ReAct, sandbox, tool
from trellis.contracts import RunStatus
from trellis.harness import middleware as ours
from trellis.harness import runtime as runtime_module
from trellis.harness import sandbox as sandbox_module
from trellis.harness.adapters import convert
from trellis.harness.files import FileStore
from trellis.harness.frontend import Frontend
from trellis.harness.journal import Journal, content_key
from trellis.harness.tools import export, query, results
from trellis.harness.tools.convert import claude, mcp, openai_agents

#: 10,000 SKUs and their units in stock: 1,000 of them under 50 — more than a query's answer
#: shows (``query.ROWS``), every one of them in the file
SKUS: Final = [(f"SKU-{n:05d}", (n * 37) % 500) for n in range(1, 10_001)]
CSV: Final = "sku,stock\n" + "\n".join(f"{s},{u}" for s, u in SKUS)
KEPT: Final = f"/large_tool_results/{content_key('result', CSV)}"
LOW: Final = "SELECT sku, stock FROM result WHERE stock < 50 ORDER BY sku"
LOW_ROWS: Final = sorted((s, u) for s, u in SKUS if u < 50)


@tool(side_effects="read")
def inventory() -> str:
    """Every SKU with its units in stock, as CSV."""
    return CSV


@pytest.fixture
def stored(harness: Harness, tmp_path: Path) -> Path:
    """The harness's files kept below a folder of the test's own."""
    root = tmp_path / "files"
    harness.files = FileStore(root.as_uri())
    return root


def kept(root: Path, name: str) -> Path:
    [found] = list(root.rglob(name))
    return found


def saved(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file()]


def sheet_rows(path: Path) -> list[tuple[Any, ...]]:
    book = load_workbook(path, read_only=True)
    return [tuple(r) for r in book.worksheets[0].iter_rows(values_only=True)]


def save_plan(**save: Any) -> list[Call]:
    return [("inventory", {}), ("query_result", {"file_path": KEPT, "sql": LOW, **save})]


# --------------------------------------------------------------------------- every adapter
@pytest.mark.parametrize("framework", ["react", "middleware", "openai_agents"])
async def test_every_framework_saves_a_querys_whole_result_as_excel(
    harness: Harness, stored: Path, framework: str, tmp_path: Path
) -> None:
    plan = save_plan(save_as="xlsx", file_name="low-stock")
    target, own = await BUILDERS[framework](harness, [inventory], tmp_path, plan)
    result = await arm(harness.wrap(target, id=f"save-{framework}"), own).run("q", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer.startswith(
        f"Done. Saved low-stock.xlsx for the user: {len(LOW_ROWS)} rows"
    ), result.answer
    rows = sheet_rows(kept(stored, "low-stock.xlsx"))
    assert rows == [("sku", "stock"), *LOW_ROWS]  # every row, exactly: not the 200 shown


#: A small result, read whole (20 SKUs and their September units, as the ``cantdo-03`` question
#: asks for): kept beside the answer it is (``results.TABLE_ROWS``), so ``query_result`` saves it
TOP: Final = "sku,units\n" + "\n".join(f"SKU-{n:05d},{1000 - n * 7}" for n in range(1, 21))
TOP_KEPT: Final = f"/large_tool_results/{content_key('result', TOP)}"


@tool(side_effects="read")
def top_skus() -> str:
    """The 20 SKUs that sold the most units in September, as CSV."""
    return TOP


async def _deep_agents_with_middleware(
    harness: Harness, tools: list[Any], tmp: Path, plan: list[Call], **_: Any
) -> tuple[Any, list[Any]]:
    """``create_deep_agent`` with the harness's middleware, as a Deep Agents team wraps it (the
    benchmark's ``deepagents``): the run's tools come per model call."""
    from deepagents import create_deep_agent

    from tests.support.planned import PlannedChatModel
    from trellis import middleware

    model = PlannedChatModel(plan=plan)
    graph = create_deep_agent(model=model, tools=[], system_prompt="s", middleware=middleware())
    return graph, tools


@pytest.mark.parametrize(
    "framework", ["react", "middleware", "langgraph", "deepagents", "openai_agents"]
)
async def test_every_framework_saves_a_small_result_read_whole_as_excel(
    harness: Harness, stored: Path, framework: str, tmp_path: Path
) -> None:
    """Asked to "export the top 20 SKUs as Excel": a result of a few rows the model read whole
    is kept beside it, its note saying how ``query_result(save_as=)`` gives the user a file,
    and the call saves every row — on every adapter the harness gives its readers to
    (``ReAct``, ``middleware()`` under LangChain's or Deep Agents' agent, a ``create_agent``
    graph without it, OpenAI Agents; Claude and MCP as OpenAI's). Only a graph built by
    hand, whose model call the harness cannot reach, gets none (``test_large_data``)."""
    sql = "SELECT * FROM result ORDER BY units DESC"
    plan = [
        ("top_skus", {}),
        (
            "query_result",
            {"file_path": TOP_KEPT, "sql": sql, "save_as": "xlsx", "file_name": "top"},
        ),
    ]
    build = _deep_agents_with_middleware if framework == "deepagents" else BUILDERS[framework]
    target, own = await build(harness, [top_skus], tmp_path, plan)
    result = await arm(harness.wrap(target, id=f"small-{framework}"), own).run("q", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    assert result.answer.startswith("Done. Saved top.xlsx for the user: 20 rows"), result.answer
    rows = sheet_rows(kept(stored, "top.xlsx"))
    assert rows[0] == ("sku", "units") and len(rows) == 21
    assert rows[1] == ("SKU-00001", 993)


@pytest.mark.parametrize("code", [False, True], ids=["code-off", "shell"])
async def test_a_create_agent_graph_bound_with_the_harness_tools_saves_where_it_runs_no_code(
    harness: Harness, stored: Path, monkeypatch: pytest.MonkeyPatch, code: bool
) -> None:
    """A ``create_agent`` graph with no middleware, built with ``h.harness_tools()`` bound (the
    benchmark's ``graph``): its bound ``query_result`` is offered as the run offers it
    (``results.readers()``), as every other LangChain arm is — with ``save_as`` in a run that
    runs no code, which saves the file; without it beside a shell. Bound as
    ``h.harness_tools()`` built it, the plain reader, it had no ``save_as`` (graph-nocode
    ``cando-01``: "I can't create an Excel file")."""
    from langchain.agents import create_agent

    sql = "SELECT * FROM result ORDER BY units DESC"
    asked = {"file_path": TOP_KEPT, "sql": sql, "save_as": "xlsx", "file_name": "top"}
    model = ScriptedChat([("top_skus", {}), ("query_result", asked), "done"])
    # the shell ``h.harness_tools()`` binds (``sandbox.given_code``), on a fake provider
    monkeypatch.setitem(sandbox_module._DEFAULT, "default", sandbox(FakeSandboxes()))
    own = convert("langchain", await resolved(harness, top_skus))
    graph = create_agent(model, tools=[*own, *await harness.harness_tools()], system_prompt="s")
    agent = harness.wrap(graph, id=f"graph-save-{code}")
    result = await agent.run("q", user="u", without=[] if code else ["code"])
    assert result.status is RunStatus.SUCCESS, result.error
    offered = {t["function"]["name"]: t["function"] for t in model.requests[1]["tools"]}
    saves = "save_as" in offered["query_result"]["parameters"]["properties"]
    assert saves is not code  # a shell writes the user's files: one way, not two
    if code:
        assert not saved(stored)
    else:
        rows = sheet_rows(kept(stored, "top.xlsx"))
        assert rows[0] == ("sku", "units") and len(rows) == 21


def test_a_kept_tables_note_says_how_the_user_gets_a_file_where_the_run_saves(
    root: Path,
) -> None:
    """The kept copy is the run's own: where ``query_result`` saves (no tool that runs code),
    its note says that call gives the user a file, not to never offer one — a model told only
    "never offer it to them as a file" answered "I can't create an Excel file" with save_as
    offered (``cantdo-03``: graph, ReAct, ReAct on Deep Agents). The same words' length: no
    tokens added."""
    said = results.tabled(TOP, "top_skus")
    assert results.PRIVATE_SAVING in said and results.PRIVATE not in said, said
    assert len(results.PRIVATE_SAVING) <= len(results.PRIVATE)  # no token added
    runtime = runtime_module.current()
    assert runtime is not None
    runtime.native = {"sandbox_exec": None}  # type: ignore[dict-item]  # code writes its files
    said = results.tabled(TOP + "\n", "top_skus")
    assert results.PRIVATE in said and results.PRIVATE_SAVING not in said, said


def test_each_frameworks_tool_that_runs_code_is_known() -> None:
    """The harness's sandbox, Deep Agents' ``execute``, Claude Code's ``Bash``, OpenAI's code
    interpreter: a run with any of them writes its files with code."""
    from types import SimpleNamespace

    from trellis.harness.tools.export import runs_code

    for name in ("sandbox_exec", "execute", "Bash", "code_interpreter"):
        assert runs_code(SimpleNamespace(toolbox={}, native={name})) == name  # type: ignore[arg-type]
    assert runs_code(SimpleNamespace(toolbox={}, native=set())) is None  # type: ignore[arg-type]


def test_every_shell_the_harness_knows_runs_code() -> None:
    """One registry of the frameworks' shells (``telemetry.SHELLS``) answers whether a run has
    one: the OpenAI Agents SDK's ``ShellTool`` and Kimi Code's ``Shell`` too — a run with any of
    them writes its files with code."""
    from types import SimpleNamespace

    from trellis.harness.telemetry import SHELLS
    from trellis.harness.tools.export import runs_code

    assert {"shell", "local_shell", "Shell"} <= set(SHELLS)
    for name in SHELLS:
        assert runs_code(SimpleNamespace(toolbox={}, native={name})) == name  # type: ignore[arg-type]


@pytest.mark.host_execution
async def test_claude_without_bash_saves_and_with_bash_writes_with_its_code(
    harness: Harness, stored: Path, tmp_path: Path
) -> None:
    """Claude Code's ``Bash`` runs code: with it, ``query_result`` has no ``save_as`` (the call
    is refused, naming the argument); without it, the file is saved."""
    script = [
        {"tool": "inventory", "args": {}},
        {"tool": "query_result", "args": {"file_path": KEPT, "sql": LOW, "save_as": "csv"}},
        {"text": FINAL},
    ]

    def options(**more: Any) -> ClaudeAgentOptions:
        return ClaudeAgentOptions(
            cli_path=CLI, system_prompt="s", env={"FAKE_CLAUDE_SCRIPT": json.dumps(script)}, **more
        )

    # every shell of Claude Code's off (``Monitor`` runs a command too: ``telemetry.SHELLS``)
    shellless = options(disallowed_tools=["Bash", "Monitor"])
    saving = arm(harness.wrap(shellless, id="claude-save"), [inventory])
    result = await saving.run("q", user="u")
    assert result.status is RunStatus.SUCCESS, result.error
    assert "Saved query_result.csv for the user" in result.answer, result.answer
    text = kept(stored, "query_result.csv").read_text()
    assert list(csv.reader(io.StringIO(text)))[1:] == [[s, str(u)] for s, u in LOW_ROWS]

    coding = arm(harness.wrap(options(), id="claude-bash"), [inventory])
    result = await coding.run("q", user="u")
    assert "'save_as' was unexpected" in result.answer, result.answer  # the SDK's check


async def test_a_run_with_a_sandbox_writes_its_files_with_code_not_save_as(
    harness: Harness, stored: Path
) -> None:
    asked = {"file_path": KEPT, "sql": LOW, "save_as": "csv"}
    model = ScriptedChat([("inventory", {}), ("query_result", asked), "done"])
    tools = [inventory, sandbox(FakeSandboxes()).tools()]
    agent = arm(harness.wrap(ReAct(system_prompt="s", model=model), id="sbx-save"), tools)
    assert (await agent.run("q", user="u")).status is RunStatus.SUCCESS
    offered = {t["function"]["name"]: t["function"] for t in model.requests[1]["tools"]}
    assert "save_as" not in offered["query_result"]["parameters"]["properties"]
    told = str(model.requests[2]["messages"][-1]["content"])
    assert told.startswith("query_result was not run: unknown argument(s): save_as"), told
    assert not saved(stored)


# --------------------------------------------------------------------------- the variants
class Run:
    """A run in progress, as the converters read it: its framework's tools, and what it
    keeps."""

    def __init__(self, *, native: tuple[str, ...] = ()) -> None:
        self.replay = SimpleNamespace(journal=Journal())
        self.toolbox: dict[str, Any] = {}
        self.native = dict.fromkeys(native)
        self.bound: dict[str, Any] = {}  # the tools its requests bind (Runtime.bound)
        self.frontend: Frontend | None = None
        self.history: list[Any] | None = None  # no earlier turns replayed (Runtime.history)


@pytest.fixture(params=[(), ("sandbox_exec",), ("Bash",)], ids=["no-code", "sandbox", "bash"])
def run(request: pytest.FixtureRequest) -> Iterator[tuple[Run, bool]]:
    """A run with no code tool (it saves), with the harness's sandbox, with Claude's Bash."""
    names: tuple[str, ...] = request.param
    given = Run(native=names)  # the toolbox's own: a sandbox's tools (above)
    token = runtime_module._current.set(given)  # type: ignore[arg-type]
    yield given, not names
    runtime_module._current.reset(token)


def saves(schema: dict[str, Any]) -> bool:
    return "save_as" in schema["properties"]


async def test_each_converter_offers_the_runs_own_variant(run: tuple[Run, bool]) -> None:
    _, saving = run
    [function] = [t for t in openai_agents.convert([]) if t.name == "query_result"]
    assert saves(function.params_json_schema) is saving
    for server in (mcp.convert([]), claude.convert([])["instance"]):
        handler: Any = server._request_handlers["tools/list"].handler
        listed = await handler(None, None)
        [found] = [t for t in listed.tools if t.name == "query_result"]
        assert saves(found.input_schema) is saving
    assert results.readers() is (results.SAVING if saving else results.READERS)


async def test_react_offers_the_variant_per_model_call(run: tuple[Run, bool]) -> None:
    given, saving = run
    given.replay.journal.results["/large_tool_results/x"] = "a,b\n1,2"
    sent: list[Any] = []

    async def handler(request: Any) -> Any:
        sent.extend(request.tools)

    def made(**fields: Any) -> SimpleNamespace:
        given = {"tools": [], "messages": [], "state": {}, "system_message": None, **fields}
        return SimpleNamespace(**given, override=lambda **c: made(**{**given, **c}))

    request = made()
    await ours.HarnessTools().awrap_model_call(request, handler)  # type: ignore[arg-type]
    [found] = [t for t in sent if t.name == "query_result"]
    assert found is (ours.SAVING if saving else ours.READERS)["query_result"]


def test_the_line_on_kept_results_names_query_result_only_where_the_request_offers_it() -> None:
    """The model is never told of a tool its request does not offer: before a result is kept
    (no reader offered) the line says a large result is kept whole and a tool to query it is
    then offered, naming none; a request offering ``query_result`` is told it by its name."""
    look = {"type": "function", "function": {"name": "look", "parameters": {}}}
    query_tool = {"type": "function", "function": {"name": "query_result", "parameters": {}}}

    def made(tools: list[Any], system: Any = None) -> Any:
        given = {"tools": tools, "system_message": system or SystemMessage("You help.")}
        return SimpleNamespace(**given, override=lambda **c: made(tools, c["system_message"]))

    def said(tools: list[Any]) -> str:
        system = ours._kept_said(made(tools)).system_message
        assert system is not None
        return system.text

    before, after = said([look]), said([look, query_tool])
    assert "query_result" not in before and "kept whole" in before, before
    assert after == f"You help.\n\n{ours.READ_SAID}" and "query_result" in after, after


def test_a_run_is_told_before_any_result_that_a_large_one_is_kept_whole() -> None:
    """``read_file`` and ``query_result`` are offered only once a result is kept, so a model
    told nothing of them declined a question over many rows (all of a year's sales lines)
    without calling the tool that returns them: every call that offers a tool is told, after
    its instructions and once, in the same words (a prompt cache keeps them); one offering no
    tool is not."""
    look = {"type": "function", "function": {"name": "look", "parameters": {}}}

    def made(**fields: Any) -> Any:
        given = {"tools": [look], "system_message": SystemMessage("You help."), **fields}
        return SimpleNamespace(**given, override=lambda **c: made(**{**given, **c}))

    def said(request: Any) -> Any:  # the instructions sent
        return ours._kept_said(request).system_message

    told = ours._kept_said(made())
    assert said(told).text == f"You help.\n\n{ours.KEPT_SAID}"
    assert ours._kept_said(told) is told  # said once
    blocks: list[str | dict[Any, Any]] = [
        {"type": "text", "text": "You help.", "cache_control": {"type": "ephemeral"}}
    ]
    given = made(system_message=SystemMessage(content=blocks))
    assert said(given).content == [  # set apart: a provider joins the blocks as they are
        *blocks,
        {"type": "text", "text": f"\n\n{ours.KEPT_SAID}"},
    ]
    assert said(made(system_message=None)).content == ours.KEPT_SAID
    bare = made(tools=[])
    assert ours._kept_said(bare) is bare


def test_saving_adds_a_few_dozen_tokens_to_query_result_only() -> None:
    def tokens(found: Any) -> int:
        return count_tokens_approximately(
            [HumanMessage("x")], tools=[convert_to_openai_tool(found)]
        )

    added = tokens(ours.SAVING["query_result"]) - tokens(ours.READERS["query_result"])
    assert 0 < added <= 60, added
    assert ours.SAVING["read_file"] is ours.READERS["read_file"]  # the same tool, as it was


# --------------------------------------------------------------------------- the file
@pytest.fixture
def root(tmp_path: Path) -> Iterator[Path]:
    """A run saving files (no code tool) in a store at the folder yielded."""
    found = tmp_path / "files"
    store = FileStore(found.as_uri())

    async def save_file(name: str, data: bytes, *, source: str, **made: Any) -> Any:
        return await store.put("f", name, data, source=source)

    given = Run()
    given.save_file = save_file  # type: ignore[attr-defined]
    token = runtime_module._current.set(given)  # type: ignore[arg-type]
    yield found
    runtime_module._current.reset(token)


def ask(**args: Any) -> str:
    results.keep("other\n1", tool="other")  # a result the query does not read
    path = results.keep("n,name,blob\n1,a,\n2,b,x\n3,c,y")
    assert path is not None
    return asyncio.run(query.query({"file_path": path, **args}))


def test_a_csv_has_every_row_and_its_answer_the_first_few(root: Path) -> None:
    said = ask(sql="SELECT n, name FROM result ORDER BY n", save_as="csv", file_name="all.csv")
    assert said.startswith("Saved all.csv for the user: 3 rows, 19 bytes;"), said
    assert said.endswith("Its first rows:\nn,name\n1,a\n2,b\n3,c")
    assert kept(root, "all.csv").read_text() == "n,name\n1,a\n2,b\n3,c\n"


def test_a_download_link_is_said_only_where_an_app_shows_it(root: Path) -> None:
    """With no front end (A2A, MCP, a fired run, the API) no link is promised; with one (AG-UI,
    which shows the run's files) the chat's link is said."""
    said = ask(sql="SELECT n FROM result", save_as="csv", file_name="plain.csv")
    assert "download link" not in said and "kept with this run" in said, said
    runtime = runtime_module.current()
    assert runtime is not None
    runtime.frontend = Frontend()  # type: ignore[misc]
    said = ask(sql="SELECT n FROM result", save_as="csv", file_name="app.csv")
    assert "the chat shows its download link" in said, said


def test_an_excel_cell_that_is_no_number_or_text_is_its_text(root: Path) -> None:
    said = ask(sql="SELECT n, NULL AS z, CAST(name AS BLOB) AS b FROM result", save_as="xlsx")
    assert said.startswith("Saved query_result.xlsx for the user: 3 rows"), said
    rows = sheet_rows(kept(root, "query_result.xlsx"))
    assert rows == [("n", "z", "b"), (1, None, "b'a'"), (2, None, "b'b'"), (3, None, "b'c'")]


def test_a_saved_file_keeps_the_engines_values(root: Path) -> None:
    """What the engine answers with — a decimal, a boolean — is a number and
    a boolean in Excel, and exact text, ``true``/``false`` in CSV, as the answer shows it."""
    sql = "SELECT n, n * 1.5 AS d, n > 1 AS b FROM result ORDER BY n"
    said = ask(sql=sql, save_as="xlsx", file_name="v")
    flags = (False, True, True)
    rows = sheet_rows(kept(root, "v.xlsx"))
    assert rows == [("n", "d", "b"), *zip((1, 2, 3), (1.5, 3.0, 4.5), flags, strict=True)]
    shown = ("false", "true")
    assert said.endswith(f"n,d,b\n1,1.5,{shown[0]}\n2,3.0,{shown[1]}\n3,4.5,{shown[1]}"), said
    ask(sql=sql, save_as="csv", file_name="v")
    text = kept(root, "v.csv").read_text().splitlines()
    exact = ["1.5", "3.0", "4.5"]
    assert [r.split(",")[1:] for r in text[1:]] == [
        [d, f] for d, f in zip(exact, (shown[0], shown[1], shown[1]), strict=True)
    ]


@pytest.mark.parametrize(
    ("args", "said"),
    [
        ({"save_as": "pdf"}, "save_as is one of: csv, xlsx"),
        ({"save_as": "csv", "file_name": "../up"}, "'../up.csv' is not a file name"),
    ],
)
def test_a_save_the_harness_cannot_make_is_not_run(
    root: Path, args: dict[str, Any], said: str
) -> None:
    told = ask(sql="SELECT 1", **args)
    assert told.startswith(f"query_result was not run: {said}"), told


def test_more_rows_than_a_file_holds_are_refused(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(export, "MAX_ROWS", 2)
    for kind in export.formats():
        told = ask(sql="SELECT n FROM result", save_as=kind)
        assert told == (
            "Error: the query has more than 2 rows: a file holds at most that many: "
            "aggregate, or narrow it with WHERE"
        ), told
    assert not root.exists()


def test_a_query_is_a_tool_the_run_used(root: Path) -> None:
    """``query_result`` is answered by the harness, past the tool hooks: the run's ``used`` now
    names it as the run's other tools, so a run's record (a CLI's, whose requests no one
    captures) shows it computed with the query (``cantdo-02``, Kimi)."""
    runtime = runtime_module.current()
    assert runtime is not None
    runtime.used = set()  # type: ignore[misc]
    ask(sql="SELECT count(*) FROM result")
    assert runtime.used == {"query_result"}


def test_a_saved_files_answer_shows_its_first_5_rows(root: Path) -> None:
    said = ask(sql="SELECT range AS n FROM range(7)", save_as="csv", file_name="seven.csv")
    assert said.startswith("Saved seven.csv for the user: 7 rows"), said
    assert said.endswith("Its first rows:\nn\n0\n1\n2\n3\n4"), said  # 5 of the 7


def test_a_file_holds_excels_1048575_rows_and_no_more(root: Path) -> None:
    most = ask(sql="SELECT range AS n FROM range(1048575)", save_as="csv", file_name="most.csv")
    assert most.startswith("Saved most.csv for the user: 1048575 rows"), most
    told = ask(sql="SELECT range AS n FROM range(1048576)", save_as="csv", file_name="over.csv")
    assert told.startswith("Error: the query has more than 1048575 rows"), told


def test_a_failed_query_saves_nothing(root: Path) -> None:
    told = ask(sql="SELECT nope FROM result", save_as="csv")
    assert told.startswith("Error: the query failed:") and "nope" in told, told
    assert not root.exists()


def test_excel_is_offered_only_with_openpyxl(monkeypatch: pytest.MonkeyPatch) -> None:
    export.formats.cache_clear()
    monkeypatch.setattr(export.importlib.util, "find_spec", lambda name: None)
    try:
        assert export.formats() == ("csv",)
    finally:
        monkeypatch.undo()
        export.formats.cache_clear()
    assert export.formats() == ("csv", "xlsx")


# --------------------------------------------------------------------------- across a resume
@tool(side_effects="irreversible")
def reorder(sku: str) -> str:
    """Reorder a SKU from its supplier."""
    return f"reordered {sku}"


async def test_query_result_over_a_kept_result_is_the_same_after_a_resume(harness: Harness) -> None:
    """The run's kept result (``/large_tool_results/…``) comes back from the journal's
    segments when a worker resumes the run after a pause: ``query_result`` loads the same
    table and answers the same, its scope still the run's own results."""
    query = ("query_result", {"file_path": KEPT, "sql": LOW})
    straight = ScriptedChat([("inventory", {}), query, "done"])
    agent = arm(harness.wrap(ReAct(system_prompt="s", model=straight), id="straight"), [inventory])
    assert (await agent.run("q", user="u")).status is RunStatus.SUCCESS
    answered = str(straight.requests[-1]["messages"][-1]["content"])
    assert "SKU-" in answered

    paused_model = ScriptedChat(
        [("inventory", {}), ("reorder", {"sku": "SKU-00001"}), query, "done"]
    )
    resumed = arm(
        harness.wrap(ReAct(system_prompt="s", model=paused_model), id="resumed"),
        [inventory, reorder],
    )
    handle = await resumed.start("q", user="u")
    worker = harness.worker([resumed])
    assert await worker.run_once()
    paused = await handle.result(wait=5)
    assert paused.interrupt is not None
    record = await harness.runs.get(handle.id, tenant="default")
    assert record is not None and record.checkpoint is not None
    assert set(record.checkpoint) == {"trellis_segments"}, "the journal is kept in segments"
    await resumed.resume(paused.interrupt.interrupt_id, "approve", reviewer="u")
    assert await worker.run_once()
    assert (await handle.result(wait=5)).status is RunStatus.SUCCESS
    assert str(paused_model.requests[-1]["messages"][-1]["content"]) == answered


async def test_deep_agents_execute_on_a_backend_that_runs_nothing_is_no_code_tool() -> None:
    """``create_deep_agent`` lists ``execute`` whatever its backend; on one that runs no command
    (its default ``StateBackend``) Deep Agents takes it off every model call. Read as a tool that
    runs code, it took ``save_as`` away and told the model a kept result was a file in its
    sandbox: asked for an Excel file, it wrote one in its scratch space and told the user it
    could not give it (``cantdo-03``, deepagents). On a sandbox backend it is code's tool."""
    from deepagents import create_deep_agent

    from tests.support.planned import PlannedChatModel
    from trellis.harness.adapters.langgraph import LangGraphAdapter

    idle = create_deep_agent(model=PlannedChatModel(plan=[]), tools=[])
    names = {s.name for s in await LangGraphAdapter().native(idle)}
    assert "execute" not in names and "task" in names
    from trellis.harness.sandbox.backend import SandboxBackend

    box = SandboxBackend(object())  # a sandbox's: its commands run
    coding = create_deep_agent(model=PlannedChatModel(plan=[]), tools=[], backend=box)
    assert "execute" in {s.name for s in await LangGraphAdapter().native(coding)}
