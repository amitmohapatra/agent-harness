"""The deployment facts the harness reads from the environment, and nothing else (every one
is in ``.env.example``): where the models are and how they are reached (``LLM_BASE_URL``,
``LLM_API_KEY``, ``LLM_GATEWAY``, ``LLM_AUTH``, ``TRELLIS_JUDGE_VIRTUAL_KEY``), where the
services are and the key they are reached with (``MEMORY_URL``, ``TRELLIS_API_KEY``,
``RUNS_URL``), where undelivered writes are kept (``TRELLIS_SPOOL_DIR``), where the files
runs make for their users are (``TRELLIS_FILES_URL``), the two limits of schedules set in
chat (``TRELLIS_SCHEDULE_MIN_INTERVAL``, ``TRELLIS_SCHEDULE_MAX_PER_USER``) and whether
agents may run shell commands on this machine outside a sandbox (``TRELLIS_HOST_EXECUTION``:
``allow`` by default, ``deny`` the administrator's switch; ``trellis.harness.host``), and how
long an agent's tool listing is kept (``TRELLIS_TOOLS_TTL``, ``TRELLIS_TOOLS_RETRY``). Each
setting lives in exactly one layer:

* **the environment** — what differs per deployment: the ones above. The tools' own variables
  are read by their own SDKs, or under their own names, never mirrored here: ``OTEL_*`` (the
  OpenTelemetry SDK; ``service.version`` in ``OTEL_RESOURCE_ATTRIBUTES`` is the agents'
  version), ``LANGFUSE_*`` (its scores, datasets and — with no OpenTelemetry exporter variable
  — its traces), the providers' keys (``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``...: their SDKs),
  ``DOCKER_HOST``;
* **the code** — the agent's behaviour: models, prompts, tools, budgets, the worker's
  concurrency, the sandbox image;
* **the owning services** — the model gateway (Bifrost: routing, fallbacks, retries, rate
  limits, budgets, caching, stored prompts, the judge's model alias), the memory catalog
  (approval rules, tool risk), agent-runs (schedules);
* **internal facts** — thresholds (constants: a fixed share of runs is grounded), the model's
  window (its metadata), the tenant (the memory service says who ``TRELLIS_API_KEY`` is).

Explicit code (``Harness(config=Settings(...))``) beats the environment, and the environment
beats what is detected (the spool's default folder). ``python -m trellis.harness.doctor``
prints the effective settings and where each came from.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import logging
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, Literal
from urllib.parse import unquote

from pydantic import BaseModel, ConfigDict, Field, model_validator

from trellis.contracts import ConfigurationError

log = logging.getLogger("trellis.settings")

#: Langfuse's own defaults, as its SDK has them: its cloud, and where on a host it takes OTLP
#: (and so how its host is recognised in an endpoint).
LANGFUSE_CLOUD: Final = "https://cloud.langfuse.com"
LANGFUSE_OTLP_PATH: Final = "/api/public/otel"
#: The header Langfuse v4 (and its Cloud) processes the OTLP spans it is sent in real time with.
LANGFUSE_INGESTION_HEADER: Final = "x-langfuse-ingestion-version"
LANGFUSE_INGESTION_VERSION: Final = "4"
#: The OpenTelemetry SDK's own exporter variables: with any set, the SDK's exporter reads them
#: itself (the harness derives nothing from Langfuse's keys).
OTEL_EXPORTER_ENV: Final = (
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
)
#: The variables that mark a container or a serverless runtime, where a folder on local disk
#: does not outlive the process: the spool's default is not taken there.
EPHEMERAL_MARKERS: Final = ("K_SERVICE", "KUBERNETES_SERVICE_HOST", "AWS_LAMBDA_FUNCTION_NAME")
#: How much of the digest of a deployment's memory service and key names its spool folder.
SPOOL_DIGEST_CHARS: Final = 16
#: Each setting, by the variable it is read from.
VARIABLES: Final = {
    "llm_base_url": "LLM_BASE_URL",
    "llm_api_key": "LLM_API_KEY",
    "llm_gateway": "LLM_GATEWAY",
    "llm_auth": "LLM_AUTH",
    "api_key": "TRELLIS_API_KEY",
    "memory_url": "MEMORY_URL",
    "runs_url": "RUNS_URL",
    "judge_virtual_key": "TRELLIS_JUDGE_VIRTUAL_KEY",
    "spool_dir": "TRELLIS_SPOOL_DIR",
    "files_url": "TRELLIS_FILES_URL",
    "ui_url": "TRELLIS_UI_URL",
    "history_chars": "TRELLIS_HISTORY_CHARS",
    "schedule_min_interval": "TRELLIS_SCHEDULE_MIN_INTERVAL",
    "schedule_max_per_user": "TRELLIS_SCHEDULE_MAX_PER_USER",
    "schedule_default_time": "TRELLIS_SCHEDULE_DEFAULT_TIME",
    "schedule_run_timeout": "TRELLIS_SCHEDULE_RUN_TIMEOUT",
    "schedule_run_max_tool_calls": "TRELLIS_SCHEDULE_RUN_MAX_TOOL_CALLS",
    "schedule_pause_after_failures": "TRELLIS_SCHEDULE_PAUSE_AFTER_FAILURES",
    "schedule_expire_days": "TRELLIS_SCHEDULE_EXPIRE_DAYS",
    "host_execution": "TRELLIS_HOST_EXECUTION",
    "tools_ttl": "TRELLIS_TOOLS_TTL",
    "tools_retry": "TRELLIS_TOOLS_RETRY",
}
#: The settings a release took out, refused by name with what replaces them.
REMOVED: Final = {
    "require_sandbox": (
        "host_execution replaces require_sandbox: TRELLIS_HOST_EXECUTION=deny switches shell "
        "commands on this machine outside a sandbox off"
    ),
}
#: The variables of the settings a release took out: one still set refuses the start (it asked
#: for a safeguard, which is not silently dropped), naming what replaces it.
REMOVED_VARIABLES: Final = {"TRELLIS_REQUIRE_SANDBOX": "require_sandbox"}


class Settings(BaseModel):
    """One deployment. ``Settings.from_env()`` is what ``Harness()`` uses."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The OpenAI-compatible ``/v1`` root every model name is sent to (``trellis.harness.
    #: gateways``); unset: each provider's own SDK.
    llm_base_url: str | None = None
    #: The endpoint's bearer key (Bifrost's: the agent's virtual key — which models and MCP
    #: tools it may use, its budget); the memory service's own model work for the agent is
    #: sent to the same endpoint with it.
    llm_api_key: str | None = None
    #: The route's name in the gateways' registry: ``openai-compatible`` (unset, with
    #: ``LLM_BASE_URL``), ``bifrost``, or one a package registers.
    llm_gateway: str | None = None
    #: How the endpoint's requests are authenticated: ``bearer`` (unset; ``LLM_API_KEY``),
    #: ``google`` (a refreshed Google token), ``aws`` (SigV4) — bifrost-sdk's strategies.
    llm_auth: str | None = None
    #: The one Trellis key, for the memory service and agent-runs alike.
    api_key: str | None = None
    #: The memory service: memory is on exactly when this is set.
    memory_url: str | None = None
    #: agent-runs: durable runs, the worker queue, the inbox and schedules (else in process).
    runs_url: str | None = None
    #: A directory memory writes this process could not deliver are kept in, replayed at
    #: the next start (``writes.py``), in a folder of the deployment's own
    #: (:func:`deployment_spool`): ``TRELLIS_SPOOL_DIR``, else the XDG state folder where it
    #: lasts (:func:`default_spool`); unset: they are logged and counted, then lost.
    spool_dir: str | None = None
    #: The virtual key the judge's calls go through — its own budget, rate limits and models
    #: in Bifrost, so evaluation spend never exhausts the agents'; unset: ``LLM_API_KEY``.
    judge_virtual_key: str | None = None
    #: Where the files runs make for their users are kept (``files.FileStore``): an fsspec URL
    #: — ``gs://bucket/prefix``, ``s3://...``, ``az://...``, ``file:///path``; unset, the XDG
    #: data folder (:func:`default_files_url`).
    files_url: str | None = None
    #: The user's UI service (``clients.ui``): the components a run's ``show`` tool composes a
    #: view of; unset: ``show`` needs a skill's view template.
    ui_url: str | None = None
    #: The most characters a run keeps of what it did past its end (``trail.py``): its tool
    #: calls' whole results up to it, a later one dropped and said so to the run that reads it.
    history_chars: int = Field(default=4_000_000, gt=0)
    #: The least time between two runs of a schedule set in chat, in seconds (the schedule
    #: tools refuse a ``when`` that fires more often); ``Harness(schedule_limits=)`` overrides
    #: it per user (an admin's 15 minutes). agent-runs' own floor still applies.
    schedule_min_interval: float = Field(default=3600.0, gt=0)
    #: How many schedules set in chat one user may have, per agent; ``Harness(
    #: schedule_limits=)`` overrides it per user.
    schedule_max_per_user: int = Field(default=5, ge=0)
    #: The time a schedule runs at when the user names none (``HH:MM``, their zone); the model is
    #: told it, and says the time it used in its reply.
    schedule_default_time: str = Field(default="09:00", pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    #: The most seconds one fired run may take (a schedule made keeps it as its runs' timeout;
    #: an agent's own shorter ``run_timeout`` stays). ``Harness(schedule_limits=)`` per user.
    schedule_run_timeout: float = Field(default=600.0, gt=0)
    #: The most harness tool calls one fired run may make (its ``Budget(max_tool_calls=)``; an
    #: agent's own lower one stays). ``Harness(schedule_limits=)`` per user.
    schedule_run_max_tool_calls: int = Field(default=30, gt=0)
    #: Fired runs failed in a row that pause their schedule, said in the last one's error.
    schedule_pause_after_failures: int = Field(default=3, gt=0)
    #: Days a schedule runs unchanged before its next run asks the user to keep it (Keep
    #: renews it for as long again).
    schedule_expire_days: int = Field(default=90, gt=0)
    #: Whether agents may run shell commands on this machine outside a sandbox
    #: (``trellis.harness.host``): ``allow`` (the default) — the harness's own through its
    #: isolation layer, Claude Code's and Kimi Code's own shells as they run; ``deny`` — the
    #: administrator's switch: every such shell refused where the agent is wrapped (and the
    #: isolation layer's commands at the call), naming this setting. Commands in a sandbox are
    #: not affected. Never a run's user's to approve.
    host_execution: Literal["deny", "allow"] = "allow"
    #: How long an agent's tool listing is kept, in seconds (``tools.toolbox``): a source that
    #: neither says its tools changed (MCP's ``notifications/tools/list_changed``) nor answers a
    #: call with an unknown tool or arguments that no longer fit is seen to change within it
    #: (a short one where a change must be seen at once). ``tools_retry``: how long after a
    #: failed listing it is listed again (the last one standing meanwhile).
    tools_ttl: float = Field(default=300.0, gt=0)
    tools_retry: float = Field(default=30.0, gt=0)

    @model_validator(mode="before")
    @classmethod
    def _removed(cls, given: Any) -> Any:
        """A removed setting is refused by name, with what replaces it (:data:`REMOVED`)."""
        for name in REMOVED:
            if isinstance(given, Mapping) and name in given:
                raise ConfigurationError(f"Settings({name}=) was removed: {REMOVED[name]}")
        return given

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if environ is None else environ
        for variable, name in REMOVED_VARIABLES.items():
            if env.get(variable, "").strip():
                raise ConfigurationError(f"{variable} was removed: {REMOVED[name]}")
        given: dict[str, Any] = {name: value for name, (value, _) in sourced(env).items()}
        return cls(**given)


def sourced(environ: Mapping[str, str] | None = None) -> dict[str, tuple[object, str]]:
    """Each setting the environment gives, with where it came from (the variable's name, or
    ``detected``): what :meth:`Settings.from_env` builds from and what ``doctor`` prints."""
    env = os.environ if environ is None else environ
    found: dict[str, tuple[object, str]] = {}
    for field, name in VARIABLES.items():
        value = env.get(name, "").strip()
        if value:
            found[field] = (value, name)
    if "spool_dir" not in found:
        spool = default_spool(env)
        if spool is not None:
            found["spool_dir"] = (spool, "detected (the XDG state folder)")
    return found


def service_version(environ: Mapping[str, str]) -> str | None:
    """``service.version`` in ``OTEL_RESOURCE_ATTRIBUTES``, read by the OpenTelemetry spec's
    format for it (``k=v,k2=v2``, values URL-encoded) — what ``Resource.create()`` reads."""
    attributes = parse_headers(environ.get("OTEL_RESOURCE_ATTRIBUTES", ""))
    return attributes.get("service.version") or None


def default_files_url(environ: Mapping[str, str] | None = None) -> str:
    """Where files are kept when ``TRELLIS_FILES_URL`` is unset: the XDG data folder,
    ``$XDG_DATA_HOME/trellis/files``, else ``~/.local/share/trellis/files`` (a ``file://``
    URL). Nothing is made until a file is kept."""
    env = os.environ if environ is None else environ
    base = env.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return (Path(base) / "trellis" / "files").as_uri()


def default_spool(environ: Mapping[str, str]) -> str | None:
    """The XDG state folder for undelivered writes (``$XDG_STATE_HOME/trellis``, else
    ``~/.local/state/trellis``) — only where a folder on this disk outlives the process: not in
    a container or a serverless runtime (:data:`EPHEMERAL_MARKERS`, ``/.dockerenv``), and only
    when it can be written. ``None`` otherwise, said once: an undelivered write is then lost
    at a restart."""
    if any(environ.get(m) for m in EPHEMERAL_MARKERS) or _container():
        _no_spool("a container or a serverless runtime")
        return None
    base = environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    folder = Path(base) / "trellis"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder):
            pass
    except OSError:
        _no_spool(f"{folder} cannot be written")
        return None
    return str(folder)


def deployment_spool(settings: Settings) -> str | None:
    """Where this deployment's undelivered memory writes are kept: a folder of its own in
    ``spool_dir``, named by the memory service and the key its writes are made with (a digest
    of them, never the key). A process replays only its deployment's writes: another's sharing
    the directory — another key, another service — are not its to send (the service refuses
    a write made with a key it does not belong to), and the next process of the same
    deployment replays them. ``None`` without a spool directory."""
    if not settings.spool_dir:
        return None
    who = f"{settings.memory_url or ''}\n{settings.api_key or ''}".encode()
    return str(Path(settings.spool_dir) / hashlib.sha256(who).hexdigest()[:SPOOL_DIGEST_CHARS])


def _container() -> bool:
    """Whether this process runs in a Docker container (its ``/.dockerenv``)."""
    return Path("/.dockerenv").exists()


@functools.cache
def _no_spool(why: str) -> None:
    log.warning(
        "no spool for undelivered memory writes (%s): they will not survive a restart; set "
        "TRELLIS_SPOOL_DIR to a lasting folder",
        why,
    )


def parse_headers(text: str) -> dict[str, str]:
    """``OTEL_EXPORTER_OTLP_HEADERS`` as the OTel spec writes it: ``k1=v1,k2=v2``, values
    URL-encoded. Keys are kept lower-case (headers are case-insensitive)."""
    headers: dict[str, str] = {}
    for pair in text.split(","):
        key, sep, value = pair.partition("=")
        if sep and key.strip():
            headers[key.strip().lower()] = unquote(value.strip())
    return headers


def basic_auth(public_key: str, secret_key: str) -> str:
    """The ``Authorization`` value Langfuse takes its key pair as: ``Basic base64(pk:sk)``."""
    return "Basic " + base64.b64encode(f"{public_key}:{secret_key}".encode()).decode("ascii")


def langfuse_keys(environ: Mapping[str, str]) -> tuple[str, str, str] | None:
    """Langfuse's host and key pair, by the names its own SDK reads (``LANGFUSE_BASE_URL``,
    unset: its cloud; ``LANGFUSE_PUBLIC_KEY``, ``LANGFUSE_SECRET_KEY``); ``None`` without both
    keys."""
    public = environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    secret = environ.get("LANGFUSE_SECRET_KEY", "").strip()
    if not (public and secret):
        return None
    host = environ.get("LANGFUSE_BASE_URL", "").strip() or LANGFUSE_CLOUD
    return host.rstrip("/"), public, secret


def langfuse_otlp(host: str | None, public_key: str, secret_key: str) -> tuple[str, dict[str, str]]:
    """The OTLP endpoint and headers Langfuse's keys mean, as its SDK exports to: the host's
    ``/api/public/otel`` (``host`` unset: Langfuse Cloud) with Basic auth."""
    endpoint = (host or LANGFUSE_CLOUD).rstrip("/") + LANGFUSE_OTLP_PATH
    headers = {
        "authorization": basic_auth(public_key, secret_key),
        LANGFUSE_INGESTION_HEADER: LANGFUSE_INGESTION_VERSION,
    }
    return endpoint, headers
