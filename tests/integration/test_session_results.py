"""A large result one turn kept (its preview shown, the whole kept by the run, ``read_file``
paging it) is readable by the conversation's next turn — in the process that kept it, and after
a restart, from the continued session that names its path.

Found while building the conversation's session (own-session step 1): the whole result is kept
in the run's journal and in this process (``Agent.results``) only, so a turn after a restart
has the session naming the path and nothing behind it. Not fixed here."""

from __future__ import annotations

from typing import Any, Final

import pytest

from tests.support.arm import arm
from tests.support.chat_model import SAVED, KeyedChatModel
from trellis import Harness, ReAct, Settings, tool
from trellis.contracts import RunStatus

FIRST: Final = "Pull the sales rows."
SECOND: Final = "Read row s2999 of those sales again."
ROWS: Final = 3000


@tool(side_effects="read")
def sales() -> str:
    """Sales rows (sku, units)."""
    return "sku,units\n" + "".join(f"s{n},{n % 7}\n" for n in range(ROWS))


def _agent(h: Harness) -> tuple[Any, KeyedChatModel]:
    model = KeyedChatModel(
        turns=[],
        script=[
            (FIRST, [("sales", {}), "Pulled."]),
            (SECOND, [("read_file", {"file_path": SAVED, "offset": ROWS - 5}), "Read."]),
        ],
    )
    react = ReAct("You work.", model, context_window=128_000)
    return arm(h.wrap(react, id="kept-results", without={"memory"}), [sales]), model


def _read_result(model: KeyedChatModel) -> str:
    """What the model was given back for its ``read_file`` call, in the turn's last request."""
    last = model.seen[-1]
    return str(last[-1].content)


@pytest.mark.parametrize(
    "restart",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.xfail(
                strict=True,
                reason="a kept large result lives in its run's journal and this process only "
                "(finding, not fixed here)",
            ),
        ),
    ],
    ids=["same-process", "restarted"],
)
async def test_a_large_result_kept_in_one_turn_is_read_in_the_next(
    harness: Harness, restart: bool
) -> None:
    agent, model = _agent(harness)
    first = await agent.run(FIRST, user="ada", thread="kept")
    assert first.status is RunStatus.SUCCESS, first.error
    fresh = None
    if restart:
        await agent.aclose()
        fresh = Harness(config=Settings(), runs=harness.runs)
        agent, model = _agent(fresh)
    try:
        second = await agent.run(SECOND, user="ada", thread="kept")
        assert second.status is RunStatus.SUCCESS, second.error
        assert "s2999" in _read_result(model), _read_result(model)[:400]
    finally:
        if fresh is not None:
            await agent.aclose()
            await fresh.aclose()
