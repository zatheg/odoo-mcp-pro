"""Simple bearer token authentication middleware with per-user Odoo credentials.

Maps bearer tokens to Odoo credentials via a JSON config in the
MCP_USERS environment variable. Each token maps to a user with their
own Odoo URL, database, username, and API key.

If MCP_USERS is not set, falls back to MCP_AUTH_TOKEN for simple
shared-secret auth (single Odoo connection for all users).

MCP_USERS format (JSON):
{
  "token-abc-123": {
    "odoo_url": "https://my.odoo.com",
    "odoo_db": "mydb",
    "odoo_user": "user@example.com",
    "odoo_api_key": "key123"
  },
  "token-def-456": { ... }
}
"""

import contextvars
import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, Optional

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

# Context var to pass the authenticated user's token to tool handlers
current_user_token: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "current_user_token", default=None
)


@dataclass
class UserCredentials:
    """Odoo credentials for a single user."""

    odoo_url: str
    odoo_db: str
    odoo_user: str
    odoo_api_key: str


def load_user_map() -> Dict[str, UserCredentials]:
    """Load token→credentials map from MCP_USERS env var."""
    raw = os.getenv("MCP_USERS", "").strip()
    if not raw:
        return {}

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid MCP_USERS JSON: {e}")
        return {}

    users = {}
    for token, creds in data.items():
        try:
            users[token] = UserCredentials(
                odoo_url=creds["odoo_url"],
                odoo_db=creds["odoo_db"],
                odoo_user=creds["odoo_user"],
                odoo_api_key=creds["odoo_api_key"],
            )
        except KeyError as e:
            logger.error(f"MCP_USERS entry missing field {e} — skipping")

    logger.info(f"Loaded {len(users)} user(s) from MCP_USERS")
    return users


class BearerTokenMiddleware:
    """ASGI middleware that validates bearer tokens.

    Three modes:
    - Multi-user + OAuth (MCP_USERS + OAUTH_ISSUER_URL set):
      Sets context var for known bearer tokens; passes ALL requests through
      to the MCP SDK's OAuth middleware (which uses CombinedTokenVerifier).
    - Multi-user standalone (MCP_USERS set, no OAuth):
      Maps tokens to per-user Odoo credentials, rejects unknown tokens.
    - Simple (MCP_AUTH_TOKEN set): single shared token, single Odoo connection.
    - No auth (neither set): all requests pass through.
    """

    def __init__(self, app: ASGIApp):
        self.app = app
        self.user_map = load_user_map()
        self.shared_token = os.getenv("MCP_AUTH_TOKEN", "").strip()
        self.oauth_enabled = bool(os.getenv("OAUTH_ISSUER_URL", "").strip())

        if self.user_map and self.oauth_enabled:
            logger.info(
                f"Multi-user bearer + OAuth mode ({len(self.user_map)} bearer users)"
            )
        elif self.user_map:
            logger.info(f"Multi-user bearer auth enabled ({len(self.user_map)} users)")
        elif self.shared_token:
            logger.info("Shared bearer token auth enabled (MCP_AUTH_TOKEN)")
        else:
            logger.warning("No auth configured — MCP endpoint is unauthenticated")

    @property
    def is_multi_user(self) -> bool:
        return bool(self.user_map)

    @property
    def has_auth(self) -> bool:
        return bool(self.user_map or self.shared_token)

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http" or not self.has_auth:
            await self.app(scope, receive, send)
            return

        request = Request(scope)
        path = request.url.path

        # Allow OAuth discovery and registration endpoints through without auth
        if path.startswith("/.well-known/") or path == "/register":
            await self.app(scope, receive, send)
            return

        auth_header = request.headers.get("authorization", "")

        if self.user_map and self.oauth_enabled:
            # Combined mode: only set context var for known tokens.
            # The MCP SDK's OAuth middleware (with CombinedTokenVerifier)
            # handles actual auth for ALL tokens.
            if auth_header.startswith("Bearer "):
                token = auth_header[7:]
                if token in self.user_map:
                    ctx_token = current_user_token.set(token)
                    try:
                        await self.app(scope, receive, send)
                    finally:
                        current_user_token.reset(ctx_token)
                    return
            # Not a known bearer token (or no auth header) — pass through
            # to SDK OAuth middleware which will handle it.
            await self.app(scope, receive, send)
            return

        if not auth_header.startswith("Bearer "):
            response = JSONResponse(
                {"error": "Missing or invalid Authorization header"},
                status_code=401,
            )
            await response(scope, receive, send)
            return

        token = auth_header[7:]

        if self.user_map:
            if token in self.user_map:
                # Known bearer token: resolve to per-user connection
                ctx_token = current_user_token.set(token)
                try:
                    await self.app(scope, receive, send)
                finally:
                    current_user_token.reset(ctx_token)
            else:
                response = JSONResponse(
                    {"error": "Invalid token"},
                    status_code=403,
                )
                await response(scope, receive, send)
        else:
            # Simple shared token mode
            if token != self.shared_token:
                response = JSONResponse(
                    {"error": "Invalid token"},
                    status_code=403,
                )
                await response(scope, receive, send)
                return
            await self.app(scope, receive, send)
