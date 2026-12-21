"""The Bifrost gateway of the job: its ``config.json``, and the checks that it serves what the
live suite reads (no model call: the one paid check is ``smoke.py``'s).

``python gateway.py config DIR --meter-port P --mcp-url URL`` writes ``DIR/config.json`` (mode
600) and ``DIR/gateway.env`` (``BIFROST_CI_VK``: the default virtual key the suite's
``LLM_API_KEY`` is), both made for this job alone and never printed. What the config holds, and
why (agent-harness ``tests/live/conftest.py``, ``docs/research/live-direct-2026-11-15``):

* the Anthropic provider, its key ``env.ANTHROPIC_API_KEY`` (the container's environment, from
  the repository secret), every model allowed by the key, and ``network_config.base_url`` the
  spend meter (``meter.py``) on this machine: every model call is metered and capped;
* the four MCP clients of ``tests/live/mcp_fixture.py`` (a loopback server cannot be registered
  through the management API, so they are declared): three Code Mode wiki clients and the ops
  client, which forwards ``x-trellis-identity``;
* dashboard auth on with a random admin password (Bifrost 2.5 locks ``/api`` while it is off),
  and ``client.whitelisted_routes`` opening the management routes the suite and the harness
  call with no admin session (virtual keys, MCP clients, MCP and request logs, prompts, skills);
* inference auth on: a model call needs a virtual key; the default one allows every provider
  and no MCP tool (each test that needs MCP tools makes its own key);
* request logging on, in SQLite stores inside ``DIR``.

``python gateway.py check URL`` asks the management routes the suite uses, with no credential,
and fails naming each one that does not answer 2xx.
"""

from __future__ import annotations

import json
import secrets
import sys
import urllib.error
import urllib.request
from pathlib import Path

#: The management routes the live suite and the harness reach with no admin session
#: (prefix match: Bifrost's whitelist takes a trailing ``*`` as "starts with").
WHITELIST = [
    "/api/governance/virtual-keys", "/api/governance/virtual-keys/*",
    "/api/mcp/clients", "/api/mcp/client", "/api/mcp/client/*", "/api/mcp/*",
    "/api/mcp-logs", "/api/mcp-logs*",
    "/api/logs", "/api/logs*",
    "/api/prompt-repo/*",
    "/api/skills", "/api/skills*",
]
#: The ops server's client forwards this header (mcp_fixture.py: per-user identity).
IDENTITY_HEADER = "x-trellis-identity"


def ops_url(url: str) -> str:
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(url)
    return urlunsplit((parts.scheme, f"{parts.hostname}:{(parts.port or 80) + 1}", parts.path, "", ""))


def config(directory: Path, meter_port: int, mcp_url: str) -> dict:
    vk = "sk-bf-ci-" + secrets.token_hex(20)
    password = secrets.token_urlsafe(24)
    wiki = [
        {"name": name, "connection_type": "http", "connection_string": mcp_url,
         "tools_to_execute": ["*"], "is_code_mode_client": True}
        for name in ("trellislivewiki", "trellislivewiki2", "trellislivewiki3")
    ]
    ops = {"name": "trellisliveops", "connection_type": "http",
           "connection_string": ops_url(mcp_url), "tools_to_execute": ["*"],
           "allowed_extra_headers": [IDENTITY_HEADER]}
    made = {
        "client": {
            "enable_logging": True,
            "enforce_auth_on_inference": True,
            "allowed_origins": ["*"],
            "whitelisted_routes": WHITELIST,
            "dump_errors_in_console_logs": True,
        },
        "providers": {
            "anthropic": {
                "keys": [{"name": "ci-anthropic", "value": "env.ANTHROPIC_API_KEY",
                          "models": ["*"], "weight": 1.0}],
                "network_config": {
                    "base_url": f"http://127.0.0.1:{meter_port}",
                    "default_request_timeout_in_seconds": 300,
                    "max_retries": 2,
                },
            }
        },
        "governance": {
            "auth_config": {"admin_username": "ci-admin", "admin_password": password,
                            "is_enabled": True},
            "virtual_keys": [{
                "id": "vk-ci-default", "name": "ci-default", "value": vk, "is_active": True,
                "allow_all_providers": True, "provider_configs": [], "mcp_configs": [],
            }],
        },
        "mcp": {"client_configs": [*wiki, ops]},
        "config_store": {"enabled": True, "type": "sqlite",
                         "config": {"path": "/app/data/config.db"}},
        "logs_store": {"enabled": True, "type": "sqlite",
                       "config": {"path": "/app/data/logs.db"}},
    }
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "config.json"
    path.touch(mode=0o600)
    path.write_text(json.dumps(made, indent=2))
    env = directory / "gateway.env"
    env.touch(mode=0o600)
    env.write_text(f"export BIFROST_CI_VK={vk}\n")
    return made


def check(origin: str) -> int:
    """Each management route the suite uses, unauthenticated: its status."""
    failed = 0
    for route in ("/health", "/api/mcp/clients", "/api/governance/virtual-keys",
                  "/api/logs", "/api/mcp-logs", "/api/prompt-repo/prompts", "/api/skills"):
        try:
            with urllib.request.urlopen(origin + route, timeout=10) as answer:
                status, said = answer.status, answer.read(300)
        except urllib.error.HTTPError as exc:
            status, said = exc.code, exc.read(300)
        except OSError as exc:
            status, said = 0, str(exc).encode()
        ok = 200 <= status < 300
        failed += not ok
        extra = "" if ok else f"  {said.decode(errors='replace')[:200]}"
        sys.stdout.write(f"  {'ok  ' if ok else 'FAIL'} {status:3d} GET {route}{extra}\n")
    if route_clients := _clients(origin):
        sys.stdout.write(f"  MCP clients: {route_clients}\n")
    return 1 if failed else 0


def _clients(origin: str) -> str:
    try:
        with urllib.request.urlopen(origin + "/api/mcp/clients", timeout=10) as answer:
            data = json.loads(answer.read())
    except (OSError, ValueError):
        return ""
    items = data.get("clients", data) if isinstance(data, dict) else data
    out = []
    for c in items if isinstance(items, list) else []:
        cfg = c.get("config", c)
        out.append(f"{cfg.get('name')}:{c.get('state', '?')}:{len(c.get('tools') or [])} tools")
    return ", ".join(out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["config"]:
        args = dict(zip(sys.argv[3::2], sys.argv[4::2], strict=False))
        config(Path(sys.argv[2]), int(args["--meter-port"]), args["--mcp-url"])
    elif sys.argv[1:2] == ["check"]:
        sys.exit(check(sys.argv[2].rstrip("/")))
    else:
        sys.exit("gateway.py config DIR --meter-port P --mcp-url URL | check ORIGIN")
