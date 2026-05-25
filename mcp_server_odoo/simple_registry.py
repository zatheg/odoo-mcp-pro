"""Simple connection registry for multi-user bearer token auth.

Maps bearer tokens to cached Odoo connections. Connections are created
at startup from the MCP_USERS config and reused across requests.
"""

import logging
from typing import Dict, Optional

from .access_control import AccessController
from .auth_middleware import UserCredentials, current_user_token
from .config import OdooConfig
from .connection_protocol import OdooConnectionProtocol
from .exceptions import OdooConnectionError
from .odoo_connection import OdooConnection
from .odoo_json2_connection import OdooJSON2Connection
from .performance import PerformanceManager
from .version_detect import detect_api_version

logger = logging.getLogger(__name__)


class CachedUserConnection:
    """A cached Odoo connection for a single user."""

    def __init__(
        self,
        connection: OdooConnectionProtocol,
        access_controller: AccessController,
        config: OdooConfig,
    ):
        self.connection = connection
        self.access_controller = access_controller
        self.config = config


class SimpleConnectionRegistry:
    """Maps bearer tokens to Odoo connections.

    All connections are created eagerly at startup.
    """

    def __init__(self):
        self._connections: Dict[str, CachedUserConnection] = {}

    def add_user(self, token: str, creds: UserCredentials) -> bool:
        """Create and cache an Odoo connection for a user token.

        Returns True if connection succeeded, False if it failed (user is skipped).
        """
        try:
            api_version, server_version = detect_api_version(creds.odoo_url)
            logger.info(
                f"Detected api_version={api_version} for {creds.odoo_user} "
                f"at {creds.odoo_url} (Odoo {server_version or 'unknown'})"
            )

            config = OdooConfig(
                url=creds.odoo_url,
                database=creds.odoo_db,
                api_key=creds.odoo_api_key,
                username=creds.odoo_user,
                api_version=api_version,
            )

            conn: OdooConnectionProtocol
            if api_version == "json2":
                conn = OdooJSON2Connection(config)
            else:
                conn = OdooConnection(config, performance_manager=PerformanceManager(config))

            conn.connect()
            conn.authenticate()

            access_controller = AccessController(config, connection=conn)

            self._connections[token] = CachedUserConnection(
                connection=conn,
                access_controller=access_controller,
                config=config,
            )
            logger.info(f"Connected user {creds.odoo_user} to {creds.odoo_url}")
            return True
        except Exception as e:
            logger.warning(f"Failed to connect user {creds.odoo_user}: {e} — skipping")
            return False

    def get_current_connection(self) -> CachedUserConnection:
        """Get the connection for the current request's bearer token.

        Reads the token from the context var set by BearerTokenMiddleware.

        Raises:
            OdooConnectionError: If no token in context or token not found.
        """
        token = current_user_token.get()
        if token is None:
            raise OdooConnectionError("No authentication token in request context")

        cached = self._connections.get(token)
        if cached is None:
            raise OdooConnectionError("No connection for this token")

        return cached

    def close_all(self):
        """Close all connections."""
        for token, cached in self._connections.items():
            try:
                cached.connection.disconnect()
            except Exception as e:
                logger.warning(f"Error closing connection: {e}")
        self._connections.clear()
        logger.info("Closed all user connections")
