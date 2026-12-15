"""The user's UI service (``TRELLIS_UI_URL``): the components it renders (``GET /catalog``:
each its ``name``, ``description``, ``props_schema`` and what it ``accepts``) and a view it
composes for an intent over a stored result's outline (``POST /compose``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

import httpx

from trellis.contracts import ErrorCategory, ToolError
from trellis.harness.views import BadView

if TYPE_CHECKING:
    from trellis.harness.views import Outline, View

#: The most one request to the UI service may take, in seconds.
TIMEOUT_SECONDS: Final = 10.0


class UIServiceUnavailable(ToolError):
    """The UI service could not be reached, was out of time, or answered an error."""

    code = "UI_SERVICE_UNAVAILABLE"
    category = ErrorCategory.DEPENDENCY
    retryable = True


class UIService:
    """The UI service at ``url`` (``transport``: another way to reach it, a test's app)."""

    def __init__(self, url: str, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.url, self.transport = url.rstrip("/"), transport

    async def catalog(self) -> list[dict[str, Any]] | None:
        """The components it renders; ``None`` when it serves no catalog (``404``: its views
        are opaque, ``show`` checks no component)."""
        return await self._request("GET", "/catalog", absent=True)

    async def compose(self, intent: str, outlines: list[Outline]) -> View:
        """A view for ``intent`` over the results ``outlines`` describe, each by its ``ref``
        (without its ``data``)."""
        sent = {"intent": intent, "outlines": outlines}
        return await self._request("POST", "/compose", json=sent)

    async def _request(self, method: str, path: str, *, absent: bool = False, **sent: Any) -> Any:
        """Its JSON answer (``None`` for a ``404``, when the path may be ``absent``);
        :class:`UIServiceUnavailable` when it cannot be reached, is out of time, or answers an
        error."""
        try:
            async with httpx.AsyncClient(
                timeout=TIMEOUT_SECONDS, transport=self.transport
            ) as client:
                answer = await client.request(method, f"{self.url}{path}", **sent)
                if absent and answer.status_code == httpx.codes.NOT_FOUND:
                    return None
                answer.raise_for_status()
                return answer.json()
        except RecursionError as exc:  # deeper than JSON is read: no view is so deep
            raise BadView(f"the UI service's answer to {path} nests too deep to read") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise UIServiceUnavailable(
                f"the UI service at {self.url} did not answer {path}: {type(exc).__name__}"
            ) from exc
