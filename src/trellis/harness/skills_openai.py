"""Skills into the OpenAI Agents SDK's own slot: its ``Skills`` capability of a ``SandboxAgent``,
lazily loaded (``Skills(lazy_from=...)``). The capability is the SDK's, its instructions and
``load_skill`` tool too; what the harness adds is the source: the run's pinned skills listed,
and a skill ``load_skill`` asks for copied into the sandbox, its ``SKILL.md`` and its files
(``trellis.harness.skills``). A skill that cannot be loaded (deleted since the run pinned it, a
name the run has none for) is the tool's answer, saying why: the run goes on.

The SDK lists a lazy source's skills synchronously, so the capability pins them first, in its
(asynchronous) instructions: the same per-run pin as every framework's.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Final

from agents.sandbox.capabilities.skills import LazySkillSource, SkillMetadata, Skills
from agents.sandbox.manifest import Manifest
from agents.sandbox.session.base_sandbox_session import BaseSandboxSession
from agents.sandbox.types import User
from pydantic import ConfigDict, Field

from trellis.contracts import ToolError
from trellis.harness.runtime import current
from trellis.harness.sandbox import holds_skills, read_skill
from trellis.harness.sandbox.base import SKILLS_PATH, runnable
from trellis.harness.skills import SkillSet

#: The ``status`` of a skill ``load_skill`` could not load (``"loaded"`` is the SDK's own).
UNAVAILABLE: Final = "unavailable"
#: What ``load_skill`` says where the run's commands run in the SDK's own sandbox: the folder a
#: skill's text names its files by (the harness's, ``SKILLS_PATH``) is the SDK's there.
#: Where a skill loaded in the SDK's own sandbox is (its ``Skills`` folder, never the harness's
#: ``/skills``): the true path, in one sentence; and where the skill's text names the harness's
#: folder, that it is this one (:data:`NAMED_HERE`).
PATHS_HERE: Final = (
    "The files of this skill are at {here}/ in your workspace: run its scripts there."
)
NAMED_HERE: Final = " Where its text says {named}/, it means {here}/."


class TrellisSkillSource(LazySkillSource):
    """A lazy skill source over a :class:`SkillSet`: the run's skills, as its slot lists them."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    #: the set itself: shared, never copied or dumped (the SDK dumps a capability's fields
    #: to name the agent)
    skills: SkillSet = Field(exclude=True)

    @property
    def trellis_skills(self) -> SkillSet:
        """The set, as what carries an agent's skills keeps it (``skills.CARRIED``)."""
        return self.skills

    async def prepare(self) -> None:
        """Pin the skills (the run's: its journal's on a resume) and choose those the slot lists
        (``SkillSet.in_slot``) before they are listed."""
        await self.skills.in_slot()

    def list_skill_metadata(
        self, *, skills_path: str, source_grants: tuple[Any, ...] = ()
    ) -> list[SkillMetadata]:
        return [
            SkillMetadata(name=c.name, description=c.description, path=Path(skills_path) / c.name)
            for c in self.skills.in_slot_now().values()
        ]

    async def load_skill(
        self,
        *,
        skill_name: str,
        session: BaseSandboxSession,
        skills_path: str,
        user: str | User | None = None,
    ) -> dict[str, str]:
        skills = self.skills
        runtime = current()
        named, here = f"{SKILLS_PATH}/{skill_name}", f"{skills_path}/{skill_name}"
        # the folder the run's commands find it at: the harness's sandbox where they run there
        # (``holds_skills``: ``with_skills`` writes it, ``read_skill`` below), else the SDK's
        held = holds_skills(runtime)
        loaded = {"skill_name": skill_name, "path": named if held else here}
        try:
            files = await skills.files_of(skill_name)
        except ToolError as exc:
            # answered, not raised: the SDK's ``load_skill`` tool has no error function, so an
            # error raised here ends its run; the model reads why and the run goes on
            return {"status": UNAVAILABLE, **loaded, "error": str(exc)}
        home = Path(session.state.manifest.root) / skills_path / skill_name
        for path, data in files.items():
            await session.write(home / path, io.BytesIO(data), user=user)
        scripts = [home / path for path, data in files.items() if runnable(data)]
        if scripts:  # its scripts run by their path, as in the skill's own folder
            await session.exec("chmod", "+x", *scripts, shell=False, user=user)
        read_skill(runtime, skill_name)  # one the run used, as the harness's load_skill notes
        names = any(f"{named}/".encode() in data for data in files.values())
        note = PATHS_HERE + (NAMED_HERE if names else "")
        said = {} if held else {"note": note.format(named=named, here=here)}
        return {"status": "loaded", **loaded, **said}


class TrellisSkills(Skills):
    """The SDK's ``Skills`` capability whose lazy source is pinned before its instructions
    list it."""

    async def instructions(self, manifest: Manifest) -> str | None:
        source = self.lazy_from
        assert isinstance(source, TrellisSkillSource)
        await source.prepare()
        return await super().instructions(manifest)


def capability(skills: SkillSet) -> TrellisSkills:
    """``skills`` as the SDK's ``Skills`` capability, loaded lazily: a ``SandboxAgent``'s
    (``skills.openai(src)``), what the harness adds to one carrying skills otherwise
    (``Adapter.give_skills``)."""
    return TrellisSkills(lazy_from=TrellisSkillSource(skills=skills))
