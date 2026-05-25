"""OAuth 2.1 token verification via Zitadel introspection.

This module provides TokenVerifier implementations that validate
Bearer tokens by calling Zitadel's RFC 7662 token introspection endpoint.

Security model:
- Claude.ai acts as a public client (PKCE, no client_secret) — this is
  correct per OAuth 2.1 for browser/CLI clients that cannot keep secrets.
- The MCP server acts as a Resource Server and validates tokens via
  introspection using its own client_id:client_secret (confidential).
- Audience validation ensures tokens are intended for this resource server.

CombinedTokenVerifier additionally supports MCP_USERS bearer tokens:
it checks a static token map first (returning a synthetic AccessToken)
before falling through to Zitadel introspection. This allows both
custom bearer tokens and OAuth tokens to coexist under the MCP SDK's
single auth middleware.

Used when the MCP server runs in HTTP transport mode with OAuth enabled.
Not used for stdio transport (local Claude Desktop).
"""

import base64
import logging
from typing import Dict, List, Optional, Set

import httpx
from mcp.server.auth.provider import AccessToken, TokenVerifier

logger = logging.getLogger(__name__)


class ZitadelTokenVerifier(TokenVerifier):
    """Validates Bearer tokens via Zitadel's introspection endpoint (RFC 7662).

    The MCP server acts as a Resource Server (RS). Zitadel is the
    Authorization Server (AS). Token validation uses the introspection
    endpoint with Basic Auth (client_id:client_secret).

    Security checks performed:
    1. Token is active (not revoked/expired) per Zitadel
    2. Audience matches this resource server (if configured)
    3. Required scopes are present (if configured)
    4. Token expiry is validated by the MCP middleware
    """

    def __init__(
        self,
        introspection_url: str,
        client_id: str,
        client_secret: str,
        expected_audience: Optional[str] = None,
        required_scopes: Optional[List[str]] = None,
        timeout: int = 10,
    ):
        self.introspection_url = introspection_url
        self._auth_header = (
            "Basic " + base64.b64encode(f"{client_id}:{client_secret}".encode()).decode()
        )
        self._expected_audience = expected_audience
        self._required_scopes = set(required_scopes) if required_scopes else set()
        self.timeout = timeout

    async def verify_token(self, token: str) -> Optional[AccessToken]:
        """Verify a Bearer token via Zitadel introspection.

        Validates token activity, audience, and scopes before returning
        an AccessToken that the MCP middleware uses for authorization.

        Args:
            token: The Bearer token from the Authorization header.

        Returns:
            AccessToken if valid, None if invalid/expired/wrong audience.
        """
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    self.introspection_url,
                    headers={
                        "Authorization": self._auth_header,
                        "Content-Type": "application/x-www-form-urlencoded",
                    },
                    data={"token": token},
                )

            if response.status_code != 200:
                logger.warning(f"Introspection endpoint returned {response.status_code}")
                return None

            data = response.json()

            if not data.get("active"):
                logger.debug("Token is not active")
                return None

            # Audience validation (RFC 7662 §2.2)
            # Ensures the token was issued for this resource server
            if self._expected_audience:
                token_aud = data.get("aud", [])
                if isinstance(token_aud, str):
                    token_aud = [token_aud]
                if self._expected_audience not in token_aud:
                    logger.warning(
                        f"Token audience {token_aud} does not include "
                        f"expected audience {self._expected_audience}"
                    )
                    return None

            # Extract scopes (space-separated string → list)
            scopes = data.get("scope", "").split() if data.get("scope") else []

            # Scope validation at introspection level
            if self._required_scopes and not self._required_scopes.issubset(set(scopes)):
                missing = self._required_scopes - set(scopes)
                logger.warning(f"Token missing required scopes: {missing}")
                return None

            # Extract user identity from token data
            # Store Zitadel subject ID (user identity) in client_id field
            # so tool handlers can identify the authenticated user via auth_context_var
            zitadel_sub = data.get("sub", data.get("client_id", "unknown"))

            # Single-org model: just use sub directly as client_id
            client_id = zitadel_sub

            # Extract expiry
            expires_at = data.get("exp")

            return AccessToken(
                token=token,
                client_id=client_id,
                scopes=scopes,
                expires_at=expires_at,
            )

        except httpx.TimeoutException:
            logger.error(f"Token introspection timeout after {self.timeout}s")
            return None
        except Exception as e:
            logger.error(f"Token introspection failed: {e}")
            return None


class CombinedTokenVerifier(TokenVerifier):
    """Token verifier that handles both MCP_USERS bearer tokens and OAuth tokens.

    Checks the static MCP_USERS token map first. If the token matches,
    returns a synthetic AccessToken immediately (no network call).
    Otherwise falls through to Zitadel introspection.

    For MCP_USERS tokens, client_id is set to the bearer token itself
    so that SimpleConnectionRegistry can look up the correct connection
    via the current_user_token context var (set by BearerTokenMiddleware).
    """

    def __init__(
        self,
        bearer_tokens: Set[str],
        zitadel_verifier: ZitadelTokenVerifier,
        required_scopes: Optional[List[str]] = None,
    ):
        self._bearer_tokens = bearer_tokens
        self._zitadel_verifier = zitadel_verifier
        self._synthetic_scopes = required_scopes or ["openid"]

    async def verify_token(self, token: str) -> Optional[AccessToken]:
        """Verify a token: check MCP_USERS first, then Zitadel."""
        if token in self._bearer_tokens:
            logger.debug("Token matched MCP_USERS — returning synthetic AccessToken")
            return AccessToken(
                token=token,
                client_id=f"bearer:{token}",
                scopes=self._synthetic_scopes,
                expires_at=None,
            )

        return await self._zitadel_verifier.verify_token(token)
