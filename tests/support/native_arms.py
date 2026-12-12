"""One case of the benchmark's round on one arm, scripted (no model, no real CLI): the shared
runner of the native-features tests (``tests/unit/test_native_*.py``). Each arm is a row of
:data:`ARMS`; a CLI arm plays the case's script (``test_bench_native.CLAUDE`` / ``KIMI``) on
the fake Claude CLI or the fake ACP agent. A new adapter is covered by adding its row."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import pytest

from benchmark.cost import complex as cx
from benchmark.cost import run as runner

#: Each arm of the round: its adapter and variant (a CLI's: :data:`CLIS`); the OpenAI arm as
#: the SDK's ``SandboxAgent`` too, scripted on the SDK's Unix-local client (this machine).
ARMS: Final[Mapping[str, tuple[str, str]]] = {
    "react": ("react", "main"), "react-deep": ("react", "deep"),
    "langgraph": ("langgraph", "main"), "graph": ("graph", "main"),
    "deepagents": ("deepagents", "main"), "openai": ("openai", "main"),
    "claude": ("claude", "main"), "kimi": ("kimi", "main"),
    "openai-sandbox": ("openai", cx.SANDBOX_AGENT),
}  # fmt: skip
CLIS: Final = ("claude", "kimi")
IN_PROCESS: Final = tuple(arm for arm in ARMS if arm not in CLIS)


def _adapt(arm: str, case: cx.Case, tmp: Path | None) -> Any:
    """The fake CLI playing ``case``'s script on a CLI arm (its files under ``tmp``); ``None``
    in process."""
    if arm not in CLIS:
        return None
    if tmp is None:
        raise ValueError(f"the scripted {arm} keeps its files in a folder: give run_arm tmp=")
    from tests.unit.test_bench_native import CLAUDE, KIMI, _claude, _kimi

    if arm == "claude":
        if case.id not in CLAUDE:
            raise LookupError(
                f"{case.id} has no script for the scripted claude (test_bench_native)"
            )
        return _claude(tmp, case, CLAUDE[case.id])
    if case.id not in KIMI:
        raise LookupError(f"{case.id} has no script for the scripted kimi (test_bench_native)")
    return _kimi(tmp, KIMI[case.id])


async def run_arm(
    arm: str,
    case: cx.Case | str,
    tmp: Path | None = None,
    *,
    model: Any = None,
    trace: cx.Trace | None = None,
    **wrapped: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``case`` (or its id) on ``arm``: its row and its model requests (none for a CLI's).
    ``model``: the scripted one, else the case's; ``wrapped``: what each agent is wrapped
    with besides (``hooks=``, ``budget=``), the run's own hooks kept first."""
    if arm not in ARMS:
        raise LookupError(f"no arm {arm!r}: one of {sorted(ARMS)}")
    if isinstance(case, str):
        named = {c.id: c for c in cx.cases()}
        if case not in named:
            raise LookupError(f"no case {case!r} in the round")
        case = named[case]
    adapter, variant = ARMS[arm]
    adapt = _adapt(arm, case, tmp)
    model = model if model is not None else cx.scripted_model(case, keyed=adapt is not None)
    h = runner.harness()
    if wrapped:
        wrap = h.wrap

        def with_ours(*a: Any, **kw: Any) -> Any:
            hooks = [*(kw.pop("hooks", None) or ()), *wrapped.get("hooks", ())]
            return wrap(*a, **kw, **{**wrapped, "hooks": hooks})

        h.wrap = with_ours  # type: ignore[method-assign]
    try:
        with pytest.MonkeyPatch.context() as env:
            if variant == cx.SANDBOX_AGENT:  # scripted: the SDK's client on this machine
                env.setenv(cx.SANDBOX_CLIENT_ENV, "unix-local")
            return await cx.run_case(
                h, case, model=model, history="thread", window=None, max_steps=12,
                run_seconds=60, spend=cx.Spend(None, None), tag=f"native-{arm}",
                adapter=adapter, variant=variant, trace=trace, adapt=adapt,
            )  # fmt: skip
    finally:
        await h.aclose()
