"""``templated.calls``: the call each stored result the run reads is the result of — kept with
it in this attempt, said by an earlier turn's reference, or only the tool its table is named by
— and no file of a graph's own, which no ref names."""

from __future__ import annotations

from types import SimpleNamespace

from trellis.contracts import ArtifactRef
from trellis.harness.journal import Journal, ResultRef
from trellis.harness.tools import query, templated


def test_each_stored_result_is_the_result_of_its_call() -> None:
    journal = Journal()
    journal.results["/large_tool_results/own"] = "a"
    journal.results["/large_tool_results/named"] = "b"
    artifact = ArtifactRef(artifact_id="x", uri="mem://x", type="json")
    told = {"run_id": "r0", "artifact": artifact, "tool": "sales", "args": {"region": "EU"}}
    journal.result_refs["/large_tool_results/told"] = ResultRef.model_validate(told)
    runtime = SimpleNamespace(
        replay=SimpleNamespace(journal=journal),
        earlier_results={"/large_tool_results/told": "c"},
        kept_from={"/large_tool_results/named": "plans"},
        kept_calls={"/large_tool_results/own": ("sales", {"region": "US"})},
    )
    with query.graph_results({"/state/file": "d"}, {"/state/file": "sales"}):
        found = templated.calls(runtime)  # type: ignore[arg-type]
    assert found == [
        ("/large_tool_results/told", "c", "sales", {"region": "EU"}),
        ("/large_tool_results/own", "a", "sales", {"region": "US"}),
        ("/large_tool_results/named", "b", "plans", None),
    ]
