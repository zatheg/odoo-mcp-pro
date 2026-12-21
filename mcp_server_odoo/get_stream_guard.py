"""Refuse the standalone GET stream on the MCP endpoint with HTTP 405.

In the streamable HTTP transport, a client may open a GET stream on the MCP
endpoint so the server can send it messages that are not replies to a request.
This server never sends such messages (no notifications, sampling or
elicitation), yet the MCP SDK opens the stream anyway and keeps it alive with
pings until the client or the hosting platform closes it. On a host that bills
for every open request (Cloud Run with request-based billing), each client that
keeps reopening that stream keeps an instance billed around the clock for no
work.

The transport specification allows the refusal: the server MUST either return
Content-Type: text/event-stream in response to this HTTP GET, or else return
HTTP 405 Method Not Allowed, indicating that it does not offer an SSE stream at
this endpoint. Clients treat 405 as "no stream" and keep using POST.

The guard sits inside the SDK's authentication wrapper, so an unauthenticated
GET still receives the 401 challenge that OAuth clients use for discovery.
"""

import logging

from mcp.server.auth.middleware.bearer_auth import RequireAuthMiddleware
from starlette.applications import Starlette
from starlette.responses import Response
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

# Same JSON-RPC error shape as the SDK's own 405 for DELETE in stateless mode.
_METHOD_NOT_ALLOWED_BODY = (
    '{"jsonrpc":"2.0","id":"server-error","error":{"code":-32600,'
    '"message":"Method Not Allowed: this server does not offer an SSE stream '
    'at this endpoint"}}'
)


class RejectGetStream:
    """ASGI wrapper that answers GET with 405 and passes every other request on."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] == "GET":
            response = Response(
                _METHOD_NOT_ALLOWED_BODY,
                status_code=405,
                headers={"Allow": "POST"},
                media_type="application/json",
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def reject_get_stream(asgi_app: Starlette, mcp_path: str, requires_auth: bool) -> bool:
    """Install RejectGetStream on the MCP route of FastMCP's streamable HTTP app.

    Args:
        asgi_app: The app returned by FastMCP.streamable_http_app().
        mcp_path: The MCP endpoint path (FastMCP settings.streamable_http_path).
        requires_auth: True when FastMCP was given a token verifier, so the route
            is expected to be wrapped in RequireAuthMiddleware.

    Returns:
        True if the guard was installed. False if the route does not have the
        expected shape (another SDK version): an error is logged and the server
        keeps working without the guard, rather than answering 405 before
        authentication.
    """
    for route in asgi_app.routes:
        if not isinstance(route, Route) or route.path != mcp_path:
            continue
        endpoint = route.app
        if isinstance(endpoint, RequireAuthMiddleware):
            endpoint.app = RejectGetStream(endpoint.app)
            return True
        if not requires_auth:
            route.app = RejectGetStream(endpoint)
            return True
        break
    logger.error(
        "GET stream guard not installed: unexpected shape for the MCP route %s. "
        "GET requests will open SSE streams that stay open.",
        mcp_path,
    )
    return False
