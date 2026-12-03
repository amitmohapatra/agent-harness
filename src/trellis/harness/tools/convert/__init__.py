"""Harness tools as each framework's own tool type, one module per format.

Every converted tool does the same thing when the framework calls it: hand the arguments to
the bridge (``tools.bridge.call``) and give the framework the result as text. Nothing else
differs between formats.
"""

from __future__ import annotations

import json
from typing import Any, Final

#: The name of the harness's own MCP server, in every format that serves its tools through
#: one (Claude's in-process server, the HTTP server an ACP agent is given).
SERVER: Final = "trellis"
#: How an agent names a tool of that server: this before the tool's own name.
MCP_PREFIX: Final = f"mcp__{SERVER}__"
#: What an agent served that server (Claude Code, an ACP agent) is told about a call that
#: paused the run (a harness tool's, or a built-in's the permission check asked a person about).
WAITING: Final = "Waiting for a person's approval."
#: What an agent served that server (Claude Code, an ACP agent) is told about a call refused
#: because the run paused on another one (a call made beside the paused call, or in the
#: paused process's remaining reply): it did not run, nobody is asked about it, and the model
#: makes it again once the run goes on.
NOT_RUN: Final = (
    "Not run: the run paused on another call, which waits for a person's approval. "
    "Make this call again when the run goes on."
)
#: What an agent served that server is told about a call of a tool its turn does not have: one
#: the agent's process listed as it started, which its source has no more.
NO_TOOL: Final = "no tool named {name!r}"


def text_of(output: Any) -> str:
    """A tool result as the text a model reads."""
    if isinstance(output, str):
        return output
    try:
        return json.dumps(output, default=str)
    except (TypeError, ValueError):
        return str(output)
