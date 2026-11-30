"""A run store from before agent-runs' user filter (agent-runs PR 42; ``trellis-runs>=0.4.0``
still allows one): it lists every user's runs whatever ``user`` says, as that server ignores the
query parameter. There, the harness's check of each record it reads is what keeps another
user's runs out."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from trellis.harness.runs import LocalRuns
from trellis.runs import RunSummary


class UnfilteredRuns(LocalRuns):
    """:class:`LocalRuns` whose listing ignores ``user``."""

    async def iterate(self, *, user: str | None = None, **given: Any) -> AsyncIterator[RunSummary]:
        async for summary in super().iterate(**given):
            yield summary
