"""``without={"results"}`` at the shared layer (``tools.results.used``): the name and what it
covers, a table read whole kept for no query, no reader of a kept file named, and a result
the turn's older results clear says nothing of a reader."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately

from trellis.contracts import ConfigurationError
from trellis.harness import runtime as runtime_module
from trellis.harness.features import NAMES, features
from trellis.harness.journal import Journal
from trellis.harness.middleware import CLEARED_UNREAD, ThisTurnsResults
from trellis.harness.react import CLEARED
from trellis.harness.tools import results, stored

#: a table of more rows than a table read whole is kept from (``results.TABLE_ROWS``)
TABLE = "sku,stock\n" + "".join(f"S{i},{i}\n" for i in range(20))


@pytest.fixture
def without() -> Iterator[Journal]:
    """A run without ``results`` in progress."""
    journal = Journal()
    run = SimpleNamespace(
        replay=SimpleNamespace(journal=journal), uses=lambda feature: feature != "results"
    )
    token = runtime_module._current.set(run)  # type: ignore[arg-type]
    yield journal
    runtime_module._current.reset(token)


def test_results_is_a_name_of_its_own() -> None:
    assert "results" in NAMES and features(["results"]) == {"results"}
    with pytest.raises(ConfigurationError, match="results"):
        features(["result"])


def test_a_table_read_whole_is_kept_for_no_query(without: Journal) -> None:
    assert results.tabled(TABLE, "stock") == TABLE and results.readable(TABLE, "stock") == TABLE
    assert without.results == {} and not results.kept() and results.readers() == ()


def test_a_kept_file_is_read_by_no_reader_of_the_harness() -> None:
    assert stored.readers(SimpleNamespace(uses=lambda feature: False)) == set()  # type: ignore[arg-type]


def test_a_cleared_result_names_no_reader(without: Journal) -> None:
    messages: list[AnyMessage] = [HumanMessage("stock?")]
    for n in range(3):
        call = {"id": f"c{n}", "name": "stock", "args": {"n": n}}
        messages += [
            AIMessage("", tool_calls=[call]),
            ToolMessage(TABLE * 10, tool_call_id=f"c{n}"),
        ]
    ThisTurnsResults(trigger=100, keep=1, placeholder=CLEARED).apply(
        messages, count_tokens=count_tokens_approximately
    )
    said = [m.content for m in messages if isinstance(m, ToolMessage)]
    assert said == [CLEARED_UNREAD, CLEARED_UNREAD, TABLE * 10]
