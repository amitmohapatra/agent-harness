"""``ReAct`` given an OpenAPI document of 2,000 operations and a 32,000-token window, memory
off, through the harness: every request the model's server gets is within its window — the
operations the question is about offered, the others named after the instructions as far as
their share of the budget and counted — and the run calls the operation it needs. The names of
the held operations alone were 33,000 tokens, and the call failed as if the user's message were
too long; each operation's nested descriptions kept its signature as large as the operation."""

from __future__ import annotations

import json
import re
from typing import Any, Final

import httpx
import pytest
import respx
from deepagents.backends import StateBackend

from tests.support.arm import arm
from tests.support.models import Script, ScriptedChat
from trellis import Harness, ReAct, openapi
from trellis.contracts import RunStatus
from trellis.harness.clients.memory import TOOL_SEARCH
from trellis.harness.middleware import FIT_FOUND, FIT_HELD_SHARE, FIT_SHARE

WINDOW = 32_000
#: the server's tokens: a character in four, as the estimate counts
CHARS_PER_TOKEN = 4
OPERATIONS = 2_000
ABOUT = 20  # the operations the question is about
WANTED = "list_project_resources_07"


def described(name: str) -> dict[str, Any]:
    """An operation's body as a generator writes it: every field described, nested."""
    return {
        "type": "object",
        "description": f"The {name} to write.",
        "properties": {
            "owner": {
                "type": "object",
                "description": "Who owns it, as the directory names them.",
                "properties": {
                    "id": {"type": "string", "description": "The owner's id in the directory."},
                    "team": {"type": "string", "description": "The owner's team, if any."},
                },
            },
            "labels": {
                "type": "array",
                "description": "Labels, each as the label service keeps it.",
                "items": {"type": "string", "description": "One label."},
            },
        },
    }


def document() -> dict[str, Any]:
    paths: dict[str, Any] = {}
    for n in range(OPERATIONS):
        op = f"get_api_v2_organizations_org_id_projects_project_id_record_{n:04d}"
        paths[f"/records/{n}"] = {
            "post": {
                "operationId": op,
                "summary": f"Writes record {n} of a project's organization. Returns it.",
                "requestBody": {
                    "content": {"application/json": {"schema": described(f"record {n}")}}
                },
            }
        }
    for n in range(ABOUT):
        paths[f"/projects/{{project_id}}/resources/{n}"] = {
            "get": {
                "operationId": f"list_project_resources_{n:02d}",
                "summary": f"Lists the resources of a project, kind {n}.",
                "parameters": [
                    {
                        "name": "project_id",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string"},
                        "description": "The project's id.",
                    },
                ],
            }
        }
    return {"openapi": "3.1.0", "servers": [{"url": "http://api.test"}], "paths": paths}


def tokens(body: dict[str, Any]) -> int:
    """A request's size as the window's server counts it."""
    return len(json.dumps([body.get("messages"), body.get("tools")])) // CHARS_PER_TOKEN


class Server(Script):
    """A model server with a ``WINDOW``-token window: a request over it refused with its count,
    as OpenAI's is; the question answered with one call of :data:`WANTED`, then a reply."""

    def __init__(self) -> None:
        super().__init__([])
        self.sizes: list[int] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        size = tokens(json.loads(request.content))
        self.sizes.append(size)
        if size > WINDOW:
            message = (
                f"This model's maximum context length is {WINDOW} tokens. However, you "
                f"requested {size} tokens"
            )
            error = {"type": "invalid_request_error", "code": "context_length_exceeded"}
            return httpx.Response(400, json={"error": {**error, "message": message}})
        return super().handle(request)

    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        reply = super().reply(body)  # its usage: the request as the server counted it
        reply["usage"] = {"prompt_tokens": tokens(body), "completion_tokens": 5, "total_tokens": 1}
        return reply

    def next(self, body: dict[str, Any]) -> Any:
        if body["messages"][-1].get("role") == "tool":
            return "Project p-1 has 3 resources."
        return (WANTED, {"project_id": "p-1"})


def system_of(body: dict[str, Any]) -> str:
    return "\n".join(
        str(m.get("content")) for m in body["messages"] if m.get("role") in ("system", "developer")
    )


@respx.mock
async def test_thousands_of_operations_fit_the_window_and_the_one_needed_is_called(
    harness: Harness,
) -> None:
    called = respx.get(url__regex=r"http://api\.test/projects/p-1/resources/7").mock(
        return_value=httpx.Response(200, json={"resources": ["a", "b", "c"]})
    )
    server = Server()
    model = ScriptedChat(script=server)
    target = ReAct("You answer questions about projects.", model, context_window=WINDOW)
    agent = arm(harness.wrap(target, id="many-operations"), [openapi(document())])
    done = await agent.run("List the resources of project p-1.", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    assert done.answer == "Project p-1 has 3 resources."
    assert called.called
    assert max(server.sizes) <= WINDOW, server.sizes  # never refused
    first = server.requests[0]
    offered = [t["function"]["name"] for t in first["tools"]]
    assert WANTED in offered
    assert len(offered) > 100  # the room is used for tools, not for the names of the held
    system = system_of(first)
    held = next(part for part in system.split("\n\n") if part.startswith("Tools held back"))
    named = re.findall(r"get_api_v2_\w+|list_project_resources_\d+", held)
    assert re.search(r"and \d+ more", held)  # the rest counted
    assert set(named).isdisjoint(offered)
    budget = WINDOW * FIT_SHARE
    assert sum(len(n) + 2 for n in named) / 4 <= budget * FIT_HELD_SHARE


LOOKUP = "query_inventory_label_lookup"
COUNT = "query_inventory_on_hand_count"


def with_inventory() -> dict[str, Any]:
    """:func:`document` and two operations a question names no word of: one that finds an item
    by its label, and one that counts it by the id the first returns — named after the others
    (tools the question is no more about than another are ranked in their order)."""
    found = document()

    def operation(op: str, summary: str, param: str, described: str) -> dict[str, Any]:
        where = {"name": param, "in": "path", "required": True, "schema": {"type": "string"}}
        return {"get": {"operationId": op, "summary": summary, "parameters": [
            {**where, "description": described}
        ]}}  # fmt: skip

    found["paths"]["/inventory/labels/{label}"] = operation(
        LOOKUP, "Looks up an inventory item's id by the label printed on it.", "label", "The label."
    )
    found["paths"]["/inventory/{item_id}/on-hand"] = operation(
        COUNT, "Counts the units on hand of an inventory item, by its id.", "item_id", "Its id."
    )
    return found


class Finding(Server):
    """The model finds each operation it needs with ``tool_search``, then calls it."""

    PLAN: Final = (
        (TOOL_SEARCH, {"task": "look up an inventory item by its label"}),
        (LOOKUP, {"label": "blue-lamp"}),
        (TOOL_SEARCH, {"task": "count the units on hand of an inventory item"}),
        (COUNT, {"item_id": "i-9"}),
    )

    def next(self, body: dict[str, Any]) -> Any:
        done = sum(m.get("role") == "tool" for m in body["messages"])
        return self.PLAN[done] if done < len(self.PLAN) else "We have 4 blue lamps."


def offered_in(body: dict[str, Any]) -> set[str]:
    return {t["function"]["name"] for t in body.get("tools", [])}


def shop(kind: str, server: Finding) -> Any:
    """The shop's agent on ``kind``: ``ReAct``, ``ReAct`` on Deep Agents' files, or
    ``create_agent`` given ``trellis.middleware()`` — each one's tools fitted per model call."""
    model = ScriptedChat(script=server)
    if kind == "middleware":
        from langchain.agents import create_agent

        from trellis import middleware
        from trellis.harness.middleware import RunCheckpointer

        return create_agent(model, middleware=middleware(context_window=WINDOW),
                            checkpointer=RunCheckpointer())  # fmt: skip
    backend = StateBackend() if kind == "react-deep" else None
    return ReAct("You answer questions about the shop.", model, context_window=WINDOW,
                 backend=backend)  # fmt: skip


#: the arms whose model calls the harness's middleware makes, where a window is fitted
#: (``FitWindow``, ``src/trellis/harness/middleware.py:3802``, an ``AgentMiddleware``)
FITTED: Final = ("react", "react-deep", "middleware")


@respx.mock
@pytest.mark.parametrize("kind", FITTED)
async def test_with_memory_off_a_held_operation_is_found_and_offered_from_the_next_call(
    harness: Harness, kind: str
) -> None:
    """Memory off, the operations a question needs share no word with it: the window holds them
    back, and nothing found them — the line said "not offered at this window size". Where the
    run has no ``tool_search`` of memory's, the harness's own finds a held tool by what it is
    for, and offers it from the next call, as memory's does."""
    lookup = respx.get(url__regex=r"http://api\.test/inventory/labels/blue-lamp").mock(
        return_value=httpx.Response(200, json={"item_id": "i-9"})
    )
    count = respx.get(url__regex=r"http://api\.test/inventory/i-9/on-hand").mock(
        return_value=httpx.Response(200, json={"units": 4})
    )
    server = Finding()
    agent = arm(harness.wrap(shop(kind, server), id="finding-operations"),
                [openapi(with_inventory())])  # fmt: skip
    done = await agent.run("How many blue lamps do we still have?", user="u")
    assert done.status is RunStatus.SUCCESS, done.error
    assert done.answer == "We have 4 blue lamps."
    assert lookup.called and count.called
    assert max(server.sizes) <= WINDOW, server.sizes
    first, found, again, counted = server.requests[:4]
    assert TOOL_SEARCH in offered_in(first) and not {LOOKUP, COUNT} & offered_in(first)
    assert FIT_FOUND in system_of(first)
    assert LOOKUP in str(found["messages"][-1]["content"])  # what it found, said
    assert LOOKUP in offered_in(found) and COUNT in offered_in(counted)
    assert TOOL_SEARCH in offered_in(again)
