"""Skill sources (``trellis.harness.skills``): where a team keeps its skills, given to an
agent where its framework takes them.

    from trellis import ReAct, skills

    src = skills.combine(skills.directory("skills"), skills.bifrost(), my_store)
    agent = h.wrap(ReAct("You review SQL.", model, skills=src), id="reviewer")

``middleware(skills=src)`` for a ``create_agent`` graph, ``deep_agent(backend, skills=src)``
for a Deep Agent, :func:`tools` for a graph that binds its tools, :func:`function_tools` for an
OpenAI ``Agent``, :func:`openai` for a ``SandboxAgent``, :func:`claude` for Claude Code,
``kimi(..., skills=src)`` for Kimi Code, :func:`given` for a function (``docs/skills.md``).
Each carries the skills to the harness, which finds them when it wraps the agent.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar, cast

from trellis.contracts import ConfigurationError
from trellis.harness.skills import (
    CARRIED,
    SKILL_TOOLS,
    ClaudeSkills,
    Level,
    Scope,
    SkillDoc,
    SkillInfo,
    SkillSet,
    SkillSource,
    SkillTools,
    bifrost,
    combine,
    directory,
    given_set,
    langfuse,
)

if TYPE_CHECKING:
    from claude_agent_sdk import SdkPluginConfig

__all__ = [
    "Level",
    "Scope",
    "SkillDoc",
    "SkillInfo",
    "SkillSet",
    "SkillSource",
    "bifrost",
    "claude",
    "combine",
    "directory",
    "function_tools",
    "given",
    "langfuse",
    "openai",
    "tools",
]

#: A function given skills (:func:`given`).
F = TypeVar("F", bound=Callable[..., Any])


def tools(source: Any) -> list[Any]:
    """``list_skills`` and ``load_skill`` as LangChain tools, for a graph that binds its tools as
    it is built (a graph built by hand, ``create_agent`` or ``create_deep_agent`` without the
    harness's middleware): ``tools=[*h.harness_tools(), *skills.tools(src)]``. Each run reads
    its agent's skills: ``source``'s, pinned for the run."""
    from trellis.harness.tools.convert.langchain import convert  # noqa: PLC0415 - its extra

    return convert(SkillTools(carried=_given(source)).tools())


def function_tools(source: Any) -> list[Any]:
    """``list_skills`` and ``load_skill`` as OpenAI Agents ``FunctionTool``s, for an ``Agent``
    (``tools=[*skills.function_tools(src)]``): the harness gives each run of it the two,
    reading ``source``'s skills pinned for the run, and tells it the listing."""
    from trellis.harness.tools.convert.openai_agents import convert  # noqa: PLC0415 - extra

    # the two alone: the readers it makes beside them are the harness's to give each run
    made = convert(SkillTools(carried=_given(source)).tools())
    return [t for t in made if t.name in SKILL_TOOLS]


def openai(source: Any) -> Any:
    """``source``'s skills as the OpenAI Agents SDK's ``Skills`` capability, loaded lazily, for a
    ``SandboxAgent``: ``capabilities=[*Capabilities.default(), skills.openai(src)]``."""
    from trellis.harness.skills_openai import capability  # noqa: PLC0415 - the openai extra

    return capability(_given(source))


def claude(source: Any) -> SdkPluginConfig:
    """``source``'s skills as a Claude Agent SDK local plugin (a :class:`ClaudeSkills`),
    written for each query with the run's pinned skills:
    ``ClaudeAgentOptions(plugins=[skills.claude(src)])``."""
    return cast("SdkPluginConfig", ClaudeSkills(_given(source)))


def given(source: Any) -> Callable[[F], F]:
    """A function agent's skills (``async (input, agent) -> answer``): its runs get
    ``list_skills`` and ``load_skill`` reading ``source``'s skills, and the listing::

        @skills.given(src)
        async def work(input, agent): ...
    """
    found = _given(source)

    def carrying(func: F) -> F:
        setattr(func, CARRIED, found)
        return func

    return carrying


def _given(source: Any) -> SkillSet:
    """``source`` as a :class:`SkillSet`; ``None`` or anything else refused."""
    found = given_set(source)
    if found is None:
        raise ConfigurationError("no skills given: a skill source, or skills.combine(...)")
    return found
