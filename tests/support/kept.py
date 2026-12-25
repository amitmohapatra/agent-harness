"""Where a CLI's model is told a kept result is (``tools.query.told_path``), worked out as the
harness does (``tools.query.kept_folder``) from the folder the CLI works in and whose run it is."""

from __future__ import annotations

from pathlib import Path

from trellis.harness.identity import Identity
from trellis.harness.journal import content_key
from trellis.harness.tools.query import kept_folder


def kept_at(
    work: Path, text: str, *, agent: str, user: str, thread: str | None = None, run: str = ""
) -> Path:
    """The file of the kept result ``text`` in ``work``, for ``user``'s conversation ``thread``
    with ``agent`` (none: the run ``run`` is its own)."""
    whose = Identity(tenant="default", user=user, agent_id=agent, run_id=run, thread=thread)
    return Path(kept_folder(work, whose)) / content_key("result", text)
