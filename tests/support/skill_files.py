"""A skill with a script and a reference, and scripted models that take its folder from what
they were sent: a skill's files where its agent's commands run (``SandboxSource.with_skills``)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Final

from langchain_core.messages import BaseMessage

from tests.support.chat_model import ScriptedChatModel
from tests.support.openai_model import ScriptedModel

#: What the skill's script prints: (5 + 9) * 7 + 3, from the data file beside it.
TOTAL = "SCRIPT-TOTAL 101"
#: Its reference.
FORMAT = "Write it as: TOTAL <n> UNITS"
#: A call's argument holding this is given the skill's folder the model was told last.
SKILL = "{skill}"
#: The script run by its folder.
RUN = f"python3 {SKILL}/scripts/total.py"
#: A binary file of the skill (``assets/logo.bin``: no text, every byte value once).
LOGO: Final = bytes(range(256)) * 4
#: What its script ``scripts/logo.py`` prints of it: run by its path alone (a ``#!`` line),
#: so as a file it may run.
LOGO_SAID: Final = f"LOGO {len(LOGO)} {hashlib.sha256(LOGO).hexdigest()[:16]}"
#: That script, run as a command.
RUN_LOGO: Final = f"{SKILL}/scripts/logo.py"


def skill_folder(tmp: Path, *, rows: str = "a,5\nb,9\n", assets: bool = False) -> Path:
    """A ``report`` skill: its instructions, a reference, a script that totals the data file
    beside it (and with ``assets``, a binary file and a script run by its path alone that
    reads it: :data:`LOGO_SAID`); and ``other``, one more skill with a file of its own."""
    root = tmp / "skills"
    report = root / "report"
    for part in ("references", "scripts", "data"):
        (report / part).mkdir(parents=True)
    (report / "SKILL.md").write_text(
        "---\nname: report\ndescription: Totals a store's sales with the team's own script.\n"
        "---\nRead references/format.md for the line to write. Run scripts/total.py for the "
        "total.\n"
    )
    (report / "references" / "format.md").write_text(f"{FORMAT}\n")
    (report / "scripts" / "total.py").write_text(
        "import csv, pathlib\n"
        "here = pathlib.Path(__file__).resolve().parent\n"
        "rows = list(csv.reader(open(here.parent / 'data' / 'sales.csv')))\n"
        "print('SCRIPT-TOTAL', sum(int(r[1]) for r in rows) * 7 + 3, len(rows))\n"
    )
    (report / "data" / "sales.csv").write_text(rows)
    if assets:
        (report / "assets").mkdir()
        (report / "assets" / "logo.bin").write_bytes(LOGO)
        (report / "scripts" / "logo.py").write_text(
            "#!/usr/bin/env python3\n"
            "import hashlib, pathlib\n"
            "data = (pathlib.Path(__file__).resolve().parent.parent / 'assets' / 'logo.bin')"
            ".read_bytes()\n"
            "print('LOGO', len(data), hashlib.sha256(data).hexdigest()[:16])\n"
        )
    other = root / "other"
    (other / "notes").mkdir(parents=True)
    (other / "SKILL.md").write_text("---\nname: other\ndescription: Another team's.\n---\nNo.\n")
    (other / "notes" / "a.md").write_text("other's\n")
    return root


def told(text: str, name: str = "report") -> str:
    """The folder of skill ``name`` ``text`` names last; :data:`SKILL` itself where none."""
    # a path into it (``.../skills/report/SKILL.md``) or the folder alone, as Kimi's
    # ``<skill-loaded ... dir="...">`` gives it — or the SDK sandbox's, in its workspace
    # (``.agents/report``)
    pattern = rf"(?<![\w.-])((?:/[\w./-]*?skills|\.agents)/{re.escape(name)})(?=[/\"'\s`]|$)"
    found = re.findall(pattern, text)
    return found[-1] if found else SKILL


def filled(turn: Any, text: str, name: str = "report") -> Any:
    """``turn`` with :data:`SKILL` in its calls' arguments given the folder of skill ``name``
    ``text`` names."""
    if isinstance(turn, str):
        return turn
    if isinstance(turn, list):
        return [filled(t, text, name) for t in turn]
    tool, args = turn
    folder = told(text, name)
    return tool, {k: v.replace(SKILL, folder) if isinstance(v, str) else v for k, v in args.items()}


class ToldChatModel(ScriptedChatModel):
    """A LangChain chat model whose calls name the folder of skill ``skill`` its messages told
    it: ``/skills/<name>`` (the harness's sandbox), or Kimi's skills folder on this machine."""

    skill: str = "report"

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kw: Any
    ) -> Any:
        if self.turns:
            said = "\n".join(str(m.content) for m in messages)
            self.turns[0] = filled(self.turns[0], said, self.skill)
        return super()._generate(messages, stop, run_manager, **kw)


class ToldModel(ScriptedModel):
    """An OpenAI Agents model whose calls name the skill's folder its input told it."""

    def _next(self, input: Any, system: str | None) -> list[Any]:
        if self.turns:
            self.turns[0] = filled(self.turns[0], f"{system}\n{input}")
        return super()._next(input, system)
