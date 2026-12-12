"""Request-size limits for the Worker Service HTTP boundary (ANC-24).

Extracted from ``worker_service`` so transport limiting has one reason to
change, separate from service logic and the CLI entrypoint.
"""

from __future__ import annotations

from typing import Any

from fastapi.responses import JSONResponse

DEFAULT_MAX_REQUEST_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_BUNDLE_BYTES = 256 * 1024 * 1024


class RequestTooLargeError(Exception):
    """Raised while streaming a body past the configured size limit."""


class RequestSizeLimitMiddleware:
    """Reject oversized request bodies with 413 before endpoint handlers run."""

    def __init__(
        self, app: Any, *, max_request_bytes: int, max_bundle_bytes: int
    ) -> None:
        self.app = app
        self.max_request_bytes = max_request_bytes
        self.max_bundle_bytes = max_bundle_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        limit = (
            self.max_bundle_bytes
            if scope.get("method") == "PUT" and path.startswith("/bases/")
            else self.max_request_bytes
        )
        for name, value in scope.get("headers", []):
            if name.lower() == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    declared = 0
                if declared > limit:
                    response = JSONResponse(
                        status_code=413,
                        content={
                            "detail": f"request body exceeds the limit of {limit} bytes"
                        },
                    )
                    await response(scope, receive, send)
                    return
                break

        seen = 0

        async def counting_receive() -> dict[str, Any]:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise RequestTooLargeError(limit)
            return message

        await self.app(scope, counting_receive, send)
