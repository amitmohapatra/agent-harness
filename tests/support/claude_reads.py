"""What the harness adds so Claude Code reads only the run's folders (ADR 0011), written out for
the tests that compare the settings the CLI is started with: the two ``permissions`` (Claude
Code's own block of reads outside its working directories, the run's other folders exempt) and,
for an enabled sandbox naming no reads of the team's, its commands' read fence (on Linux)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from trellis.harness.adapters.claude import READ_BLOCK, READ_EXEMPT, SYSTEM_READS, config_folder
from trellis.harness.tools.on_disk import user_folder
from trellis.harness.tools.results import PREFIX


def run_folders(cwd: str | Path, *beside: str | Path, user: str = "u1") -> list[str]:
    """The folders a Claude run of the default tenant's ``user`` may read, in the order the
    harness names them: its working folder, ``beside`` (``add_dirs``, then its skills), the kept
    results (by their name, and their files' folder: ``tools.on_disk``), its Claude Code folder."""
    named = [cwd, *beside, PREFIX, user_folder("default", user), config_folder("default", user)]
    return [str(Path(n).resolve()) for n in named]


def read_rules(folders: list[str]) -> dict[str, Any]:
    """The ``permissions`` the harness adds where the team's name neither."""
    return {READ_BLOCK: True, READ_EXEMPT: folders}


def read_fence(folders: list[str]) -> dict[str, Any]:
    """The ``filesystem`` the harness gives an enabled sandbox naming no reads: every file denied
    but ``folders`` and the machine's software, on Linux; nothing elsewhere."""
    if not sys.platform.startswith("linux"):
        return {}
    return {"denyRead": ["/"], "allowRead": [*folders, *SYSTEM_READS]}
