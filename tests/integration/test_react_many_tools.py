"""``ReAct`` given an OpenAPI document of 2,000 operations and a 32,000-token window, memory
off, through the harness: every request the model's server gets is within its window — the
operations the question is about offered, the others named after the instructions as far as
their share of the budget and counted — and the run calls the operation it needs. The names of
the held operations alone were 33,000 tokens, and the call failed as if the user's message were
too long; each operation's nested descriptions kept its signature as large as the operation."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
import respx

from tests.support.arm import arm
from tests.support.models import Script, ScriptedChat
from trellis import Harness, ReAct, openapi
from trellis.contracts import RunStatus
from trellis.harness.middleware import FIT_HELD_SHARE, FIT_SHARE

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
