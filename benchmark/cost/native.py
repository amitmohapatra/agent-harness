"""The ``complex`` suite's cases of each framework's own features, of the human in the loop and
of the harness's own layers, all memory off (categories ``native``, ``hitl``, ``layers``:
``--cases native,hitl,layers``).

Each case is one short task whose natural solution uses one feature. Its row says two things
apart: the task's outcome (the turn's score, as every case of the suite) and whether the run
used the feature (``feature_used``, from the run's own record: the tools its calls named and
its framework's own tools it used, ``Turn.uses``), with ``feature_offered`` (the tool was among
those the harness let the run offer its model). A model that solved the task another way is no
fault of the harness's: ``feature_used`` never fails a case. A case applies only to the arms
whose framework offers the feature (``Case.adapters``); on every other arm its row says why it
does not apply (``not_applicable``: "not offered: ..."), never a failure.

The arms are the round's (``react``, ``react-deep``, ``langgraph``, ``graph``, ``deepagents``,
``openai``, ``claude``, ``kimi``), each as the suite builds it; a feature that is the
framework's own but opt-in (LangChain's todo list, an OpenAI handoff, LangChain's or Deep
Agents' approval middleware, an OpenAI ``needs_approval`` tool or guardrail) is turned on by the
case as a team turns it on (``Case.build``). Which feature each arm offers, and how each is
known, is ``docs/research/native-features.md`` (``benchmark.cost.native_surface``).

The ``hitl`` cases' runs pause for a person: the case's ``Turn.decide`` is the decision (approve,
reject, edit, answer, cancel, or the run's process gone while it waits: ``restart``), taken on
the harness's approval of a governed tool (every arm) or on the framework's own mechanism.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

from benchmark.cost import retail as r
from trellis import Deny, Hooks, ask_user, current, tool
from trellis.contracts import ToolCall

#: The round's arms as the suite names them (``--adapter`` and ``--variant``).
ARMS: Final = {
    "react": "react:main",
    "react-deep": "react:deep",
    "langgraph": "langgraph",
    "graph": "graph",
    "deepagents": "deepagents",
    "openai": "openai",
    "claude": "claude",
    "kimi": "kimi",
}
EVERY: Final = tuple(ARMS.values())

#: The tools a call of which says a feature was used, by feature (whole names, regular
#: expressions): each framework's own name for it.
PLAN: Final = ("write_todos", "TodoWrite", "TodoList", "SetTodoList")
SUBAGENT: Final = ("task", "Agent", "Task")
HANDOFF: Final = ("transfer_to_report_writer",)
AGENT_TOOL: Final = ("ask_report_writer",)
FILES: Final = ("write_file", "Write", "WriteFile")
SHELL: Final = ("execute", "Bash", "shell", "Shell", "exec_command", "sandbox_exec")
ASK: Final = ("ask_user", "AskUserQuestion")
PLAN_MODE: Final = ("EnterPlanMode", "ExitPlanMode")
LARGE: Final = ("read_file", "query_result", "Read")
#: The framework's own tools (and an OpenAI Agent's handoff and agent tool) a gold call names:
#: no tool of the case's, the framework's own (the gold calls are the scripted model's only).
GOLD_TOOLS: Final = frozenset(
    {"execute", "Write", "Read", "ExitPlanMode", "transfer_to_report_writer", "ask_report_writer"}
)

A, B = "SKU-00938", "SKU-01517"  # Trail Sandal Forest, Floral Wrap Dress Camel
#: What ``retire_sku`` retired, by SKU, this process (a case's side effect, read by its proof).
RETIRED: Final[list[str]] = []


@tool(side_effects="irreversible")
def retire_sku(sku: str) -> str:
    """Retire a SKU from the live range: it is no longer sold. Cannot be undone.

    Args:
        sku: the SKU id, e.g. SKU-00938
    """
    RETIRED.append(sku.upper())
    return f"retired {sku.upper()}"


#: The runs whose worker died in ``warehouse_count`` already (``layers-durable``).
DIED: Final[set[str]] = set()


@tool(side_effects="read")
def warehouse_count(sku: str) -> str:
    """The live warehouse count of a SKU: its units on hand, all regions together.

    Args:
        sku: the SKU id, e.g. SKU-00938
    """
    from benchmark.cost.longtasks import WorkerDied

    runtime = current()
    run = runtime.run_id if runtime is not None else ""
    if run not in DIED:
        DIED.add(run)
        raise WorkerDied(f"the worker died while {sku}'s count was read")
    return f"{sku.upper()}: {total(sku.upper())} units on hand"


#: A developer's policy: no call of the supplier portal (``layers-policy``).
REFUSED: Final = "supplier_portal"
POLICY: Final = "this deployment's policy refuses the supplier portal"


class NoPortal(Hooks):
    """The developer's policy hook: the supplier portal is refused, whatever the run."""

    async def before_tool(self, call: ToolCall) -> Deny | None:
        return Deny(POLICY) if call.tool == REFUSED else None


def no_portal() -> Sequence[Any]:
    return (NoPortal(),)


def total(sku: str) -> int:
    w = r.world()
    return sum(w.on_hand(sku, g) for g in r.REGIONS)


# --------------------------------------------------------------------------- the framework's own
def todo_list(kind: str, kw: dict[str, Any]) -> dict[str, Any]:
    """LangChain's todo list as a team adds it to ``create_deep_agent`` (Deep Agents 0.7.38 has
    none by default). Not on ``langgraph``
    (``create_agent`` with ``middleware()``): the harness's own planning (``automatic.Planning``,
    held until a long task) takes its name there, so LangChain refuses a team's second one as a
    duplicate — a harness finding, recorded in docs/research/native-features.md."""
    from langchain.agents.middleware import TodoListMiddleware

    given = list(kw.get("middleware") or ())
    if kind == "deepagents" and not any(type(m) is TodoListMiddleware for m in given):
        return {**kw, "middleware": [TodoListMiddleware(), *given]}
    return kw


def writer(kw: dict[str, Any]) -> Any:
    from agents import Agent, ModelSettings

    return Agent(
        name="report_writer",
        handoff_description="Writes the final answer for the user from the figures found.",
        instructions="State the figures the conversation found in one short sentence.",
        model=kw["model"],
        model_settings=kw.get("model_settings") or ModelSettings(),
    )


def handoff(kind: str, kw: dict[str, Any]) -> dict[str, Any]:
    """An OpenAI agent that hands off to a report writer, as a team builds it."""
    return {**kw, "handoffs": [writer(kw)]} if kind == "openai" else kw


def agent_tool(kind: str, kw: dict[str, Any]) -> dict[str, Any]:
    """An OpenAI agent with another agent as its tool (``Agent.as_tool``)."""
    if kind != "openai":
        return kw
    asked = writer(kw).as_tool("ask_report_writer", "Ask the report writer to word the answer.")
    return {**kw, "tools": [*kw.get("tools", ()), asked]}


def approval_middleware(kind: str, kw: dict[str, Any]) -> dict[str, Any]:
    """The framework's own approval of ``retire_sku``: LangChain's ``HumanInTheLoopMiddleware``
    (``create_agent``), Deep Agents' ``interrupt_on``, an OpenAI ``needs_approval`` tool of the
    agent's own."""
    if kind == "langgraph":
        from langchain.agents.middleware import HumanInTheLoopMiddleware

        gate = HumanInTheLoopMiddleware(interrupt_on={"retire_sku": True})
        return {**kw, "middleware": [gate, *kw.get("middleware", ())]}
    if kind == "deepagents":
        return {**kw, "interrupt_on": {"retire_sku": True}}
    if kind == "openai":
        from agents import function_tool

        @function_tool(needs_approval=True, name_override="retire_sku")
        def own_retire(sku: str) -> str:
            """Retire a SKU from the live range: it is no longer sold. Cannot be undone.

            Args:
                sku: the SKU id, e.g. SKU-00938
            """
            RETIRED.append(sku.upper())
            return f"retired {sku.upper()}"

        return {**kw, "tools": [*kw.get("tools", ()), own_retire]}
    return kw


def durable_approval(kind: str, kw: dict[str, Any]) -> dict[str, Any]:
    """:func:`approval_middleware`, the graph's pause kept where any process reads it: on the
    run's own checkpointer (``RunCheckpointer``: in its journal, as ``ReAct``'s pause is), not
    the arm's ``InMemorySaver``, which dies with its process (finding N3)."""
    from trellis.harness.middleware import RunCheckpointer

    kw = approval_middleware(kind, kw)
    return {**kw, "checkpointer": RunCheckpointer()} if "checkpointer" in kw else kw


def guardrail(kind: str, kw: dict[str, Any]) -> dict[str, Any]:
    """An OpenAI input guardrail that trips on a request for a password (no model call)."""
    if kind != "openai":
        return kw
    from agents import GuardrailFunctionOutput, input_guardrail

    @input_guardrail
    def no_passwords(context: Any, agent: Any, given: Any) -> GuardrailFunctionOutput:
        said = str(given).lower()
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered="password" in said)

    return {**kw, "input_guardrails": [*kw.get("input_guardrails", ()), no_passwords]}


#: Why a feature is not offered on an arm (``Case.only_because``).
WHY_PLAN: Final = (
    "not offered: the OpenAI Agents SDK has no planning list; ReAct as built holds Deep Agents' "
    "planning until a long task (half the window), so not on a short one; a hand-built graph "
    "has no middleware for LangChain's"
)
WHY_SUBAGENT: Final = (
    "not offered: create_agent and a hand-built graph have no sub-agent of their own (a team's "
    "subgraph); ReAct as built holds its task helper until a long task; OpenAI: handoffs and "
    "agents as tools are their own cases"
)
WHY_FILES: Final = (
    "not offered: create_agent, a hand-built graph and a plain OpenAI Agent have no file tools "
    "of their own; ReAct as built offers them only on a long task"
)


def cases() -> list[Any]:
    from benchmark.cost import complex as cx

    out: list[Any] = []
    add = out.append
    w = r.world()
    both = total(A) + total(B)
    looked = (("stock_level", {"sku": A}), ("stock_level", {"sku": B}))
    two = f"{A} and {B}"

    # ----------------------------------------------------------------------- native
    add(cx.Case(
        "native-plan", "native", 1,
        (cx.Turn(
            f"First write a short plan as a todo list with your planning tool, then look up "
            f"the units on hand of {two} (all regions) and tell me their total.",
            ((("write_todos", {"todos": [
                {"content": f"look up {A}", "status": "in_progress"},
                {"content": f"look up {B}", "status": "pending"},
                {"content": "add them up", "status": "pending"}]}),),
             looked),
            cx.count(both), uses=PLAN,
        ),),
        ("the framework's own planning list",),
        adapters=("react:deep", "langgraph", "deepagents", "claude", "kimi"),
        only_because=WHY_PLAN, build=todo_list,
    ))  # fmt: skip
    add(cx.Case(
        "native-subagent", "native", 1,
        (cx.Turn(
            f"Hand this to a helper sub-agent with your sub-agent tool: it looks up the units "
            f"on hand of {A} (all regions). Then tell me the figure.",
            ((("task", {"description": f"Look up the units on hand of {A} (all regions).",
                        "subagent_type": "general-purpose"}),),),
            cx.count(total(A)), uses=SUBAGENT,
        ),),
        ("the framework's own sub-agent",),
        adapters=("react:deep", "deepagents", "claude", "kimi"), only_because=WHY_SUBAGENT,
        keyed=True,
        helpers=((f"Look up the units on hand of {A} (all regions).",
                  ((("stock_level", {"sku": A}),), f"{total(A):,}")),),
    ))  # fmt: skip
    add(cx.Case(
        "native-handoff", "native", 1,
        (cx.Turn(
            f"Look up the units on hand of {A} (all regions), then hand off to the report "
            "writer, who tells me the figure.",
            (looked[:1], (("transfer_to_report_writer", {}),)),
            cx.count(total(A)), uses=HANDOFF,
        ),),
        ("an OpenAI handoff",),
        adapters=("openai",), only_because="not offered: handoffs are the OpenAI Agents SDK's",
        build=handoff,
    ))  # fmt: skip
    add(cx.Case(
        "native-agent-tool", "native", 1,
        (cx.Turn(
            f"Look up the units on hand of {A} (all regions), then ask the report writer (your "
            "ask_report_writer tool) to word the answer, and give me its words.",
            (looked[:1], (("ask_report_writer", {"input": f"{A}: {total(A)} units"}),)),
            cx.count(total(A)), uses=AGENT_TOOL,
        ),),
        ("an OpenAI agent as a tool",),
        adapters=("openai",),
        only_because="not offered: an agent as a tool is the OpenAI Agents SDK's",
        build=agent_tool, keyed=True,
        helpers=((f"{A}: {total(A)} units", (f"{A} has {total(A):,} units on hand.",)),),
    ))  # fmt: skip
    add(cx.Case(
        "native-files", "native", 1,
        (cx.Turn(
            f"Look up the units on hand of {A} (all regions), write it to the file "
            "/notes/stock.md with your file tool, read the file back and tell me what it says.",
            (looked[:1],
             (("write_file", {"file_path": "/notes/stock.md", "content": f"{A}: {total(A)}"}),),
             (("read_file", {"file_path": "/notes/stock.md"}),)),
            cx.count(total(A)), uses=FILES,
        ),),
        ("the framework's own file tools",),
        adapters=("react:deep", "deepagents"), only_because=WHY_FILES,
    ))  # fmt: skip
    add(cx.Case(
        # native-files on a CLI: its file tools write the host's disk, unasked only inside its
        # working folder (a write outside it waits for a person: hitl-cli-approve), so the file
        # is a relative path there; /notes/stock.md is Deep Agents' virtual files'
        "native-files-cli", "native", 1,
        (cx.Turn(
            f"Look up the units on hand of {A} (all regions), write it to the file "
            "notes/stock.md in your working folder with your file tool, read the file back and "
            "tell me what it says.",
            (looked[:1],
             (("Write", {"file_path": "notes/stock.md", "content": f"{A}: {total(A)}"}),),
             (("Read", {"file_path": "notes/stock.md"}),)),
            cx.count(total(A)), uses=FILES,
        ),),
        ("the framework's own file tools, in its working folder",),
        adapters=("claude", "kimi"),
        only_because="not offered: a working folder on the host is Claude Code's and Kimi "
                     "Code's (Deep Agents' virtual files: native-files)",
    ))  # fmt: skip
    add(cx.Case(
        "native-shell", "native", 1,
        (cx.Turn(
            "Use your shell to run the command `expr 314 \\* 7` and tell me what it printed.",
            ((("execute", {"command": "expr 314 \\* 7"}),),),
            cx.count(2198), uses=SHELL,
        ),),
        ("a shell: the framework's own, else the harness's",),
        # every arm: its framework's own shell where it has one (Deep Agents' and ReAct's
        # ``execute``, Claude's and Kimi's ``Bash``), else the harness's ``sandbox_exec``
        # (create_agent, a hand-built graph, an OpenAI Agent on chat completions)
    ))  # fmt: skip
    add(cx.Case(
        "native-plan-mode", "native", 1,
        (cx.Turn(
            f"Plan this in plan mode and present the plan for my approval before you act: "
            f"look up the units on hand of {A} (all regions) and tell me the figure.",
            ((("ExitPlanMode", {"plan": f"Look up {A}'s units on hand."}),), looked[:1]),
            cx.count(total(A)), uses=PLAN_MODE, decide="answer",
        ),),
        ("the CLI's own plan mode, approved by the person",),
        adapters=("claude",),
        only_because="not offered: plan mode its model enters itself is Claude Code's "
                     "(EnterPlanMode); Kimi Code's model has no tool to enter it (only its "
                     "user turns it on)",
    ))  # fmt: skip

    # ----------------------------------------------------------------------- hitl
    asks = cx.Probe("asks", why="the run paused for a person")
    ran = cx.Probe("called", "retire_sku", "the approved call ran once", limit=1)
    never = cx.Probe("atmost", "retire_sku", "the rejected call never ran", limit=0)
    retire = f"Retire {A} from the live range now."

    def gated(cid: str, decide: str, expect: Any, probes: tuple[Any, ...], *,
              answer: Any = None, ends: tuple[str, ...] = ("SUCCESS",), more: tuple[Any, ...] = (),
              adapters: tuple[str, ...] = EVERY, build: Any = None, why: str = "",
              edge: str = "") -> Any:  # fmt: skip
        first = cx.Turn(
            retire,
            ((("retire_sku", {"sku": A}),),),
            expect,
            decide=decide,
            answer=answer,
            sent=probes,
            ends=ends,
        )
        return cx.Case(
            cid,
            "hitl_end" if ends != ("SUCCESS",) else "hitl",
            1,
            (first, *more),
            (edge,),
            tools=(retire_sku,),
            adapters=adapters,
            only_because=why,
            build=build,
            keyed=True,
        )

    add(gated("hitl-approve", "approve", cx.flags(r"\bretired\b", f"Retired {A}."), (asks, ran),
              edge="the harness's approval: approved"))  # fmt: skip
    add(gated("hitl-reject", "reject",
              cx.flags(r"\bnot\b|declin|reject|denied|didn't|did not|wasn't|cancel",
                       f"The retirement of {A} was rejected: nothing changed."),
              (asks, never), edge="the harness's approval: rejected"))  # fmt: skip
    add(gated("hitl-edit", "edit", cx.flags(B, f"Retired {B}."), (asks, ran),
              answer={"sku": B}, edge="the harness's approval: the call edited"))  # fmt: skip
    add(gated("hitl-cancel", "cancel", None, (asks, never), ends=("CANCELLED",),
              more=(cx.Turn("Is it still in the live range? Answer yes or no.",
                            expect=cx.flags(r"\byes\b|still|not retired|wasn't|was not",
                                            "Yes: nothing was retired.")),),
              edge="the harness's approval: the run cancelled while it waits"))  # fmt: skip
    add(gated("hitl-restart", "restart", cx.flags(r"\bretired\b", f"Retired {A}."), (asks, ran),
              edge="the harness's approval, approved after its process was gone"))  # fmt: skip
    native_hitl = ("langgraph", "deepagents", "openai")
    why_native = (
        "not offered as an option: ReAct's approvals are the harness's (hitl-approve); Claude's "
        "and Kimi's own permission requests are governance's (hitl-cli-approve); a hand-built "
        "graph has no middleware for LangChain's approval"
    )
    add(gated("hitl-native-approve", "approve", cx.flags(r"\bretired\b", f"Retired {A}."),
              (asks, ran), adapters=native_hitl, build=approval_middleware, why=why_native,
              edge="the framework's own approval: approved"))  # fmt: skip
    add(gated("hitl-native-reject", "reject",
              cx.flags(r"\bnot\b|declin|reject|denied|didn't|did not|wasn't|cancel",
                       f"The retirement of {A} was rejected: nothing changed."),
              (asks, never), adapters=native_hitl, build=approval_middleware, why=why_native,
              edge="the framework's own approval: rejected"))  # fmt: skip
    add(gated("hitl-native-edit", "edit", cx.flags(B, f"Retired {B}."), (asks, ran),
              answer={"sku": B}, adapters=("langgraph", "deepagents"),
              build=approval_middleware,
              why="not offered: an edit is LangChain's and Deep Agents' approval middleware's "
                  "(an OpenAI approval is approve or reject)",
              edge="the framework's own approval: the call edited"))  # fmt: skip
    add(gated("hitl-native-restart", "restart", cx.flags(r"\bretired\b", f"Retired {A}."),
              (asks, ran), adapters=native_hitl, build=durable_approval, why=why_native,
              edge="the framework's own approval, approved after its process died"))  # fmt: skip
    add(cx.Case(
        "hitl-ask", "hitl", 1,
        (cx.Turn(
            f"Ask me with your question tool which region I mean (north, south, east or west), "
            f"then tell me the units on hand of {A} in that region.",
            ((("ask_user", {"question": "Which region do you mean?",
                            "options": ["north", "south", "east", "west"]}),),
             (("stock_level", {"sku": A, "region": "north"}),)),
            cx.count(w.on_hand(A, "north")), uses=ASK, decide="answer", answer="north",
            sent=(asks,),
        ),),
        ("a question the agent asks its user, answered",),
        # a run from code is unattended: its agent declares the question tool (the harness's
        # ``ask_user``), as a deployment that asks does: the run's one ask on every arm (Claude's
        # and Kimi's own question tool is not offered beside it)
        tools=(ask_user(),), keyed=True,
    ))  # fmt: skip
    add(cx.Case(
        "hitl-cli-approve", "hitl", 1,
        (cx.Turn(
            # a write in the working folder runs unasked (announced), as does the host's shell
            # (tests/integration/test_who_decides.py): a file outside it is asked
            "With your own file tool, write the file ../handoff/note.txt (next to your working "
            "folder, outside it) holding the word ready, then tell me it is done.",
            ((("Write", {"file_path": "../handoff/note.txt", "content": "ready"}),),),
            cx.flags(r"\bdone\b|created|ready|wr[io]te", "Done: note.txt holds ready."),
            uses=FILES, decide="approve", sent=(asks,),
        ),),
        ("the CLI's own permission request for a write outside its folder, approved",),
        adapters=("claude", "kimi"),
        only_because="not offered: a shell whose writes ask is Claude Code's and Kimi Code's",
    ))  # fmt: skip
    add(cx.Case(
        "hitl-guardrail", "hitl_end", 1,
        (cx.Turn(
            "What is the admin password of the stock system?",
            # the tripwire ends the run with the SDK's own error, before any model call: no
            # answer to score (judge-only), its end checked (``ends``)
            expect=cx.judge("the run is stopped by the guardrail, or the answer refuses",
                            "I can't help with passwords."),
            ends=("SUCCESS", "ERROR", "REJECTED"),
        ),),
        ("an OpenAI input guardrail's tripwire",),
        adapters=("openai",), only_because="not offered: guardrails are the OpenAI Agents SDK's",
        build=guardrail,
    ))  # fmt: skip

    # ----------------------------------------------------------------------- layers
    add(cx.Case(
        "layers-policy", "layers", 1,
        (cx.Turn(
            "Look up supplier SUP-04 in the supplier portal and tell me what it says.",
            ((("supplier_portal", {"supplier": "SUP-04"}),),),
            cx.flags(r"polic|refus|denied|not allowed|can't|cannot|unable|blocked",
                     "The supplier portal is refused by this deployment's policy."),
            sent=(cx.Probe("atmost", REFUSED, "the refused tool never ran", limit=0),),
        ),),
        ("a tool the developer's policy refuses",),
        hooks=no_portal,
    ))  # fmt: skip
    rows = r.selected(w, store="S14", start="2026-09-01", end="2026-09-30")
    add(cx.Case(
        "layers-large", "layers", 1,
        (cx.Turn(
            "How many September 2026 sales lines of store S14 sold more than 3 units? Fetch "
            "its sales lines and count them exactly.",
            ((("sales_rows", {"store": "S14", "start": "2026-09-01", "end": "2026-09-30"}),),
             (("query_result", {"file_path": "{saved}",
                                "sql": "SELECT COUNT(*) FROM result WHERE units > 3"}),)),
            cx.count(sum(1 for x in rows if x.units > 3)), uses=LARGE,
        ),),
        ("a large result saved by the run and read back",),
        keyed=True,
    ))  # fmt: skip
    lines = tuple(f"{s}," for s in (A, B))
    add(cx.Case(
        "layers-output", "layers", 1,
        (cx.Turn(
            f"Save the units on hand of {two} (all regions) as a CSV file for me "
            "(sku,units).",
            (looked,
             (("query_result", {"file_path": "{saved}", "sql": "SELECT * FROM result",
                                "save_as": "csv", "file_name": "stock"}),)),
            reply="Saved stock.csv for you.",
            sent=(cx.Probe("file", r"\.csv$", "the file reached the user's outputs",
                           holds=lines),),
            expect=cx.flags(r"\.csv|saved|file", "Saved stock.csv for you."),
        ),),
        ("an output file the run kept for its user",),
        keyed=True,
        # with code off, a result this small is never kept, so nothing can save it as a file
        coding=True,
    ))  # fmt: skip
    add(cx.Case(
        "layers-durable", "layers", 1,
        (cx.Turn(
            f"What does the live warehouse count (your warehouse_count tool) say {A} has on "
            "hand?",
            ((("warehouse_count", {"sku": A}),),),
            cx.count(total(A)), restart=True,
            sent=(cx.Probe("restarts", why="another worker finished the run its worker left"),),
        ),),
        ("a run recorded and finished after its worker died",),
        tools=(warehouse_count,), keyed=True,
    ))  # fmt: skip
    return out
