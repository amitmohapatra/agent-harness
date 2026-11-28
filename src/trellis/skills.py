"""Skill sources (``trellis.harness.skills``): where a team keeps its skills, given to the
harness once.

    from trellis import Harness, skills

    src = skills.combine(skills.directory("skills"), skills.bifrost(), my_store)
    h = Harness(skills=src)   # every agent it wraps; h.wrap(..., skills=other) for one
"""

from __future__ import annotations

from trellis.harness.skills import (
    Level,
    Scope,
    SkillDoc,
    SkillInfo,
    SkillSet,
    SkillSource,
    bifrost,
    combine,
    directory,
    langfuse,
)

__all__ = [
    "Level",
    "Scope",
    "SkillDoc",
    "SkillInfo",
    "SkillSet",
    "SkillSource",
    "bifrost",
    "combine",
    "directory",
    "langfuse",
]
