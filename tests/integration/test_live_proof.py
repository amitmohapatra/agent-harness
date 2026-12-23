"""What the live suite reads a run by (``tests/live/proof.py``), on scripted models."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from tests.live.proof import Proof, governed, recorded, streamed
from tests.support.arm import arm
from tests.support.chat_model import ScriptedChatModel
from tests.support.memory import FakeMemoryService
from trellis import Harness, ReAct, Settings, tool


@tool(side_effects="read")
def stock(sku: str) -> int:
    """Units in stock of a SKU."""
    return 42


def called(ident: str, **args: str) -> AIMessage:
    call = {"name": "stock", "args": args, "id": ident, "type": "tool_call"}
    return AIMessage(content="", tool_calls=[call])


async def test_a_call_refused_for_its_arguments_is_a_step_of_the_run_that_no_hook_saw() -> None:
    """A model that gets a tool's arguments wrong and calls it again: the refused call is on
    the stream and the trajectory, and the proof of the calls that ran holds."""
    model = ScriptedChatModel(
        turns=[called("a", item="A-1"), called("b", sku="A-1"), AIMessage(content="42")]
    )
    proof, service = Proof(), FakeMemoryService()
    settings = Settings(memory_url="http://memory", api_key="k")
    async with Harness(config=settings, memory=service.client()) as h:
        agent = arm(h.wrap(ReAct("s", model), id="proof", hooks=[proof]), [stock])
        decisions = governed(h, await h._tenant())
        run = await streamed("react", agent.stream("stock?", user="u1"))
    assert (len(run.results()), len(proof.trajectory), len(proof.calls)) == (2, 2, 1)
    recorded(run, proof, decisions)


async def test_the_proof_says_what_memory_answered_for_the_context() -> None:
    """A context without the memory a live test seeded says why: how memory answered, and how
    many memories it gave."""
    service = FakeMemoryService()
    settings = Settings(memory_url="http://memory", api_key="k")
    async with Harness(config=settings, memory=service.client()) as h:

        async def answered(ident: str, without: tuple[str, ...] = ()) -> str:
            proof = Proof()
            model = ScriptedChatModel(turns=[AIMessage(content="42")])
            agent = h.wrap(ReAct("s", model), id=ident, hooks=[proof])
            await agent.run("stock?", user="u1", without=without)
            return proof.answered

        service.evidence_status, service.shown = "INSUFFICIENT", []
        assert await answered("a") == "memory answered INSUFFICIENT, with 0 memories"
        service.evidence_status, service.shown = "COMPLETE", ["mem_1", "mem_2"]
        assert await answered("b") == "memory answered COMPLETE, with 2 memories"
        assert await answered("c", without=("memory",)) == "memory gave the run no context"
