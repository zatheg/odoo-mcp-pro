"""MCP Server implementation for Odoo.

This module provides the FastMCP server that exposes Odoo data
and functionality through the Model Context Protocol.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from .admin.db import DatabaseManager
    from .registry import ConnectionRegistry

from mcp.server import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from .access_control import AccessController
from .config import OdooConfig, get_config
from .error_handling import (
    ConfigurationError,
    ErrorContext,
    error_handler,
)
from .exceptions import OdooConnectionError
from .get_stream_guard import reject_get_stream
from .logging_config import get_logger, logging_config, perf_logger
from .odoo_connection import OdooConnection
from .odoo_json2_connection import OdooJSON2Connection
from .performance import PerformanceManager
from .version_detect import detect_api_version
from .resources import register_resources
from .tools import register_tools

# Set up logging
logger = get_logger(__name__)

# Server version
SERVER_VERSION = "1.1.3"
GIT_COMMIT = os.environ.get("GIT_COMMIT", "unknown")
_BUILD_ORIGIN = "pnl-mcp-7f3a"  # Pantalytics provenance tag


class OdooMCPServer:
    """Main MCP server class for Odoo integration.

    This class manages the FastMCP server instance and maintains
    the connection to Odoo. The server lifecycle is managed by
    establishing connection before starting and cleaning up on exit.
    """

    def __init__(self, config: Optional[OdooConfig] = None):
        """Initialize the Odoo MCP server.

        Args:
            config: Optional OdooConfig instance. If not provided,
                   will load from environment variables.
        """
        # Load configuration
        self.config = config or get_config()

        # Set up structured logging
        logging_config.setup()

        # Initialize connection and access controller (will be created on startup)
        self.connection = None  # OdooConnection or OdooJSON2Connection
        self.access_controller: Optional[AccessController] = None
        self.performance_manager: Optional[PerformanceManager] = None
        self.resource_handler = None
        self.tool_handler = None

        # Multi-tenant registry (HTTP mode with admin panel)
        self.db_manager: Optional[DatabaseManager] = None
        self.registry: Optional[ConnectionRegistry] = None
        self.simple_registry = None  # SimpleConnectionRegistry for multi-user bearer mode

        # Configure OAuth if environment variables are set
        auth_settings, token_verifier = self._build_oauth_settings()

        # Create FastMCP instance with server metadata.
        # stateless_http=True: each HTTP request stands alone, so any instance
        # can serve any client and a restart or a scale-out loses nothing (the
        # server keeps no session, and needs none: it sends no notifications).
        self.app = FastMCP(
            name="odoo-mcp-server",
            instructions="MCP server for accessing and managing Odoo ERP data through the Model Context Protocol",
            auth=auth_settings,
            token_verifier=token_verifier,
            stateless_http=True,
        )
        # FastMCP wraps the MCP route in RequireAuthMiddleware when it has a
        # token verifier; the GET guard must then go inside that wrapper.
        self._requires_auth = token_verifier is not None

        if auth_settings:
            logger.info(f"OAuth enabled (issuer: {auth_settings.issuer_url})")
            resource_url = (
                str(auth_settings.resource_server_url)
                if auth_settings.resource_server_url
                else None
            )
            oauth_issuer_url = os.getenv("OAUTH_ISSUER_URL", "").strip()
            self._register_oauth_metadata_route(
                str(auth_settings.issuer_url),
                resource_server_url=resource_url,
                zitadel_issuer_url=oauth_issuer_url,
            )

        logger.info(f"Initialized Odoo MCP Server v{SERVER_VERSION}")

    def _register_oauth_metadata_route(
        self,
        issuer_url: str,
        resource_server_url: str | None = None,
        zitadel_issuer_url: str = "",
    ):
        """Register OAuth metadata endpoints.

        Registers:
        - /.well-known/oauth-authorization-server (RFC 8414 OASM)
        - /register (RFC 7591 DCR — returns pre-configured client_id)

        The PRM (RFC 9728) is injected into asgi_app.routes in run_http()
        because it must override the SDK's auto-generated PRM at the
        path-suffixed URL, which custom_route cannot do.

        Claude.ai (web) constructs auth URLs relative to the MCP server root,
        so we serve our own OASM that points to Zitadel's actual endpoints.
        The DCR endpoint allows Claude.ai to auto-discover the client_id
        without users needing to enter it in Advanced Settings.
        """
        if not resource_server_url:
            return

        from starlette.requests import Request
        from starlette.responses import JSONResponse

        zitadel = zitadel_issuer_url.rstrip("/") if zitadel_issuer_url else issuer_url.rstrip("/")
        # Extract server root (without /mcp path) for authorization_servers
        from urllib.parse import urlparse

        parsed = urlparse(resource_server_url)
        server_root = f"{parsed.scheme}://{parsed.netloc}"
        oidc_client_id = os.getenv("MCP_OIDC_CLIENT_ID", "").strip()

        @self.app.custom_route(
            "/.well-known/oauth-authorization-server",
            methods=["GET"],
        )
        async def oauth_authorization_server_metadata(request: Request) -> JSONResponse:
            return JSONResponse(
                {
                    "issuer": server_root,
                    "authorization_endpoint": f"{zitadel}/oauth/v2/authorize",
                    "token_endpoint": f"{zitadel}/oauth/v2/token",
                    "registration_endpoint": f"{server_root}/register",
                    "scopes_supported": [
                        "openid",
                        "profile",
                        "email",
                        "offline_access",
                    ],
                    "response_types_supported": ["code"],
                    "grant_types_supported": [
                        "authorization_code",
                        "refresh_token",
                    ],
                    "token_endpoint_auth_methods_supported": ["none"],
                    "code_challenge_methods_supported": ["S256"],
                }
            )

        @self.app.custom_route("/register", methods=["POST"])
        async def register_client(request: Request) -> JSONResponse:
            """RFC 7591 Dynamic Client Registration (stub).

            Returns the pre-configured OIDC app client_id from Zitadel.
            Nothing is stored — all clients share the same Zitadel OIDC app.
            """
            body = await request.json()
            redirect_uris = body.get("redirect_uris", [])
            client_name = body.get("client_name", "unknown")

            return JSONResponse(
                {
                    "client_id": oidc_client_id,
                    "client_name": client_name,
                    "redirect_uris": redirect_uris,
                    "grant_types": ["authorization_code", "refresh_token"],
                    "response_types": ["code"],
                    "token_endpoint_auth_method": "none",
                }
            )

    @staticmethod
    def _build_oauth_settings():
        """Build OAuth auth settings from environment variables.

        Security design:
        - Claude.ai is a public client: uses PKCE (S256) instead of a
          client_secret. This is correct per OAuth 2.1 — browser/CLI
          clients cannot securely store secrets.
        - The MCP server validates tokens via Zitadel introspection using
          its own client_id:client_secret (confidential, server-side only).
        - Audience validation ensures tokens were issued for this server.
        - Required scopes are enforced at both introspection and middleware.

        Returns:
            Tuple of (AuthSettings | None, TokenVerifier | None).
            Both are None if OAuth is not configured.
        """
        issuer_url = os.getenv("OAUTH_ISSUER_URL", "").strip()
        introspection_url = os.getenv("ZITADEL_INTROSPECTION_URL", "").strip()
        client_id = os.getenv("ZITADEL_CLIENT_ID", "").strip()
        client_secret = os.getenv("ZITADEL_CLIENT_SECRET", "").strip()

        if not issuer_url:
            return None, None

        # Validate that all required OAuth vars are present
        missing = []
        if not introspection_url:
            missing.append("ZITADEL_INTROSPECTION_URL")
        if not client_id:
            missing.append("ZITADEL_CLIENT_ID")
        if not client_secret:
            missing.append("ZITADEL_CLIENT_SECRET")
        if missing:
            raise ConfigurationError(f"OAUTH_ISSUER_URL is set but missing: {', '.join(missing)}")

        from mcp.server.auth.settings import AuthSettings

        from .oauth import ZitadelTokenVerifier

        resource_server_url = os.getenv("OAUTH_RESOURCE_SERVER_URL", "").strip() or None

        # Required scopes that every token must have (enforced by MCP middleware)
        required_scopes = ["openid"]

        # Use the server root (without /mcp path) as issuer URL.
        # The MCP SDK uses this in the auto-generated PRM's authorization_servers.
        # Claude.ai discovers OASM at this URL, where we serve our custom metadata
        # that proxies auth endpoints to Zitadel.
        if resource_server_url:
            from urllib.parse import urlparse as _urlparse

            _parsed = _urlparse(resource_server_url)
            oasm_issuer = f"{_parsed.scheme}://{_parsed.netloc}"
        else:
            oasm_issuer = issuer_url
        auth_settings = AuthSettings(
            issuer_url=oasm_issuer,
            resource_server_url=resource_server_url,
            required_scopes=required_scopes,
        )

        # Audience validation: Zitadel uses project/app IDs as audience,
        # not the resource server URL. Use OAUTH_EXPECTED_AUDIENCE if set,
        # otherwise skip audience validation (Zitadel introspection already
        # confirms the token is valid for this project).
        expected_audience = os.getenv("OAUTH_EXPECTED_AUDIENCE", "").strip() or None

        zitadel_verifier = ZitadelTokenVerifier(
            introspection_url=introspection_url,
            client_id=client_id,
            client_secret=client_secret,
            expected_audience=expected_audience,
            required_scopes=required_scopes,
        )

        # When MCP_USERS is also configured, wrap the Zitadel verifier in a
        # CombinedTokenVerifier that checks bearer tokens first.
        mcp_users_raw = os.getenv("MCP_USERS", "").strip()
        if mcp_users_raw:
            import json as _json

            from .oauth import CombinedTokenVerifier

            try:
                bearer_tokens = set(_json.loads(mcp_users_raw).keys())
            except (ValueError, AttributeError):
                bearer_tokens = set()

            if bearer_tokens:
                token_verifier = CombinedTokenVerifier(
                    bearer_tokens=bearer_tokens,
                    zitadel_verifier=zitadel_verifier,
                    required_scopes=required_scopes,
                )
                logger.info(
                    f"Combined token verifier enabled "
                    f"({len(bearer_tokens)} bearer + Zitadel OAuth)"
                )
            else:
                token_verifier = zitadel_verifier
        else:
            token_verifier = zitadel_verifier

        return auth_settings, token_verifier

    def _ensure_connection(self):
        """Ensure connection to Odoo is established.

        Raises:
            ConnectionError: If connection fails
            ConfigurationError: If configuration is invalid
        """
        if not self.connection:
            try:
                logger.info("Establishing connection to Odoo...")
                with perf_logger.track_operation("connection_setup"):
                    # Auto-detect API version from Odoo server version
                    api_version, server_version = detect_api_version(self.config.url)
                    self.config.api_version = api_version
                    logger.info(
                        f"Auto-detected api_version={api_version}"
                        f" (Odoo {server_version or 'unknown'})"
                    )

                    if api_version == "json2":
                        # JSON/2 API (Odoo 19+)
                        logger.info("Using JSON/2 API for Odoo connection")
                        self.connection = OdooJSON2Connection(self.config)
                    else:
                        # XML-RPC (Odoo 14-18)
                        self.performance_manager = PerformanceManager(self.config)
                        self.connection = OdooConnection(
                            self.config, performance_manager=self.performance_manager
                        )

                    # Connect and authenticate
                    self.connection.connect()
                    self.connection.authenticate()

                logger.info(f"Successfully connected to Odoo at {self.config.url}")

                # Initialize access controller — pass connection for JSON/2 permission fetching
                self.access_controller = AccessController(self.config, connection=self.connection)
            except Exception as e:
                context = ErrorContext(operation="connection_setup")
                # Let specific errors propagate as-is
                if isinstance(e, (OdooConnectionError, ConfigurationError)):
                    raise
                # Handle other unexpected errors
                error_handler.handle_error(e, context=context)

    def _cleanup_connection(self):
        """Clean up Odoo connection."""
        if self.connection:
            try:
                logger.info("Closing Odoo connection...")
                self.connection.disconnect()
            except Exception as e:
                logger.error(f"Error closing connection: {e}")
            finally:
                # Always clear connection reference
                self.connection = None
                self.access_controller = None
                self.resource_handler = None
                self.tool_handler = None

    def _register_resources(self):
        """Register resource handlers after connection is established."""
        self.resource_handler = register_resources(
            self.app, self.connection, self.access_controller, self.config
        )
        logger.info("Registered MCP resources")

    def _register_tools(self):
        """Register tool handlers after connection is established."""
        self.tool_handler = register_tools(
            self.app, self.connection, self.access_controller, self.config
        )
        logger.info("Registered MCP tools")

    def _register_resources_with_registry(self):
        """Register resource handlers with ConnectionRegistry (multi-tenant)."""
        self.resource_handler = register_resources(
            self.app, config=self.config, registry=self.registry
        )
        logger.info("Registered MCP resources (multi-tenant)")

    def _register_tools_with_registry(self):
        """Register tool handlers with ConnectionRegistry (multi-tenant)."""
        self.tool_handler = register_tools(
            self.app,
            config=self.config,
            registry=self.registry,
            usage_tracker=getattr(self, "usage_tracker", None),
        )
        logger.info("Registered MCP tools (multi-tenant)")

    def _register_resources_with_simple_registry(self):
        """Register resource handlers with SimpleConnectionRegistry (multi-user bearer)."""
        self.resource_handler = register_resources(
            self.app,
            config=self.config,
            simple_registry=self.simple_registry,
            connection=self.connection,
            access_controller=self.access_controller,
        )
        logger.info("Registered MCP resources (multi-user)")

    def _register_tools_with_simple_registry(self):
        """Register tool handlers with SimpleConnectionRegistry (multi-user bearer)."""
        self.tool_handler = register_tools(
            self.app,
            config=self.config,
            simple_registry=self.simple_registry,
            connection=self.connection,
            access_controller=self.access_controller,
        )
        logger.info("Registered MCP tools (multi-user)")

    async def run_stdio(self):
        """Run the server using stdio transport.

        This is the main entry point for running the server
        with standard input/output transport (used by uvx).
        """
        try:
            # Establish connection before starting server
            with perf_logger.track_operation("server_startup"):
                self._ensure_connection()

                # Register resources after connection is established
                self._register_resources()
                self._register_tools()

            logger.info("Starting MCP server with stdio transport...")
            await self.app.run_stdio_async()

        except KeyboardInterrupt:
            logger.info("Server interrupted by user")
        except (OdooConnectionError, ConfigurationError):
            # Let these specific errors propagate
            raise
        except Exception as e:
            context = ErrorContext(operation="server_run")
            error_handler.handle_error(e, context=context)
        finally:
            # Always cleanup connection
            self._cleanup_connection()

    def run_stdio_sync(self):
        """Synchronous wrapper for run_stdio.

        This is provided for compatibility with synchronous code.
        """
        import asyncio

        asyncio.run(self.run_stdio())

    # SSE transport has been deprecated in MCP protocol version 2025-03-26
    # Use streamable-http transport instead

    async def run_http(self, host: str = "localhost", port: int = 8000):
        """Run the server using streamable HTTP transport.

        Two modes:
        - Single-tenant: Uses a single Odoo connection (env vars)
        - Multi-tenant: Uses ConnectionRegistry + DatabaseManager (DATABASE_URL set)

        When OAuth env vars are configured, all requests require a valid
        Bearer token (validated via Zitadel introspection).

        Args:
            host: Host to bind to
            port: Port to bind to
        """
        try:
            database_url = os.getenv("DATABASE_URL", "").strip()

            with perf_logger.track_operation("server_startup"):
                if database_url:
                    # Multi-tenant mode: use ConnectionRegistry
                    from .admin.db import DatabaseManager
                    from .registry import ConnectionRegistry

                    logger.info("Starting in multi-tenant mode (DATABASE_URL configured)")
                    self.db_manager = DatabaseManager(database_url)
                    await self.db_manager.connect()
                    self.registry = ConnectionRegistry(self.db_manager)

                    # Initialize usage tracking
                    from .usage import UsageTracker

                    self.usage_tracker = UsageTracker(self.db_manager._pool)
                    logger.info("Usage tracking enabled")

                    # Register tools/resources with registry (no single connection)
                    self._register_resources_with_registry()
                    self._register_tools_with_registry()
                elif os.getenv("MCP_USERS", "").strip():
                    # Multi-user bearer token mode: per-user connections from JSON config
                    from .auth_middleware import load_user_map
                    from .simple_registry import SimpleConnectionRegistry

                    logger.info("Starting in multi-user bearer token mode (MCP_USERS configured)")
                    user_map = load_user_map()
                    self.simple_registry = SimpleConnectionRegistry()
                    for token, creds in user_map.items():
                        self.simple_registry.add_user(token, creds)

                    # Also create a fallback connection from ODOO_URL env vars
                    # (used by OAuth users from Claude Cowork)
                    if self.config.url:
                        try:
                            self._ensure_connection()
                            logger.info("OAuth fallback connection established")
                        except Exception as e:
                            logger.warning(f"No OAuth fallback connection: {e}")

                    self._register_resources_with_simple_registry()
                    self._register_tools_with_simple_registry()
                else:
                    # Single-tenant mode: single connection from env vars
                    self._ensure_connection()
                    self._register_resources()
                    self._register_tools()

            logger.info(f"Starting MCP server with HTTP transport on {host}:{port}...")

            # Update FastMCP settings for host and port
            self.app.settings.host = host
            self.app.settings.port = port

            # Disable DNS rebinding protection when binding to all interfaces
            if host == "0.0.0.0":
                self.app.settings.transport_security = TransportSecuritySettings(
                    enable_dns_rebinding_protection=False
                )

            # Build ASGI app: MCP + optional admin panel
            asgi_app = self.app.streamable_http_app()

            # Answer GET on the MCP endpoint with 405 instead of an SSE stream
            # that would stay open with nothing to send (see get_stream_guard).
            reject_get_stream(
                asgi_app,
                self.app.settings.streamable_http_path,
                requires_auth=self._requires_auth,
            )

            # Override the SDK's auto-generated PRM to advertise offline_access
            # in scopes_supported. Without offline_access, Claude Code requests
            # only `openid`, Zitadel issues no refresh token, and the user must
            # re-run the full OAuth flow every time the access token expires
            # (~24h with Zitadel defaults). Inserted at index 0 because the SDK
            # registers its PRM before custom_routes, and routes are matched in
            # order — same trick used below for the admin panel.
            if self.app.settings.auth and self.app.settings.auth.resource_server_url:
                from urllib.parse import urlparse as _urlparse

                from starlette.responses import JSONResponse as _JSONResponse
                from starlette.routing import Route as _Route

                _resource_url = str(self.app.settings.auth.resource_server_url)
                _parsed = _urlparse(_resource_url)
                _resource_path = _parsed.path if _parsed.path != "/" else ""
                _prm_path = f"/.well-known/oauth-protected-resource{_resource_path}"
                _server_root = f"{_parsed.scheme}://{_parsed.netloc}"

                async def _prm_with_offline_access(request):
                    return _JSONResponse(
                        {
                            "resource": _resource_url,
                            "authorization_servers": [_server_root],
                            "scopes_supported": [
                                "openid",
                                "profile",
                                "email",
                                "offline_access",
                            ],
                            "bearer_methods_supported": ["header"],
                        }
                    )

                asgi_app.routes.insert(
                    0,
                    _Route(_prm_path, endpoint=_prm_with_offline_access, methods=["GET"]),
                )
                logger.info(
                    f"PRM override registered at {_prm_path} "
                    "(advertises offline_access so Claude Code requests refresh tokens)"
                )

            if database_url:
                # Multi-tenant: mount admin panel alongside MCP
                from starlette.routing import Mount

                from .admin.app import create_admin_app

                issuer_url = os.getenv("OAUTH_ISSUER_URL", "").strip()
                admin_app = create_admin_app(
                    db_manager=self.db_manager,
                    registry=self.registry,
                    zitadel_issuer_url=issuer_url,
                )
                # Insert admin routes at the beginning of the MCP ASGI app's routes.
                # We can't wrap in a new Starlette because that breaks the MCP SDK's
                # lifespan (StreamableHTTPSessionManager needs its task group).
                asgi_app.routes.insert(0, Mount("/admin", app=admin_app, name="admin"))
                logger.info("Admin panel mounted at /admin")

            # Wrap with bearer token middleware if MCP_AUTH_TOKEN is set
            from .auth_middleware import BearerTokenMiddleware

            asgi_app = BearerTokenMiddleware(asgi_app)

            import uvicorn

            config = uvicorn.Config(
                asgi_app,
                host=host,
                port=port,
                log_level=self.app.settings.log_level.lower(),
            )
            server = uvicorn.Server(config)
            await server.serve()

        except KeyboardInterrupt:
            logger.info("Server interrupted by user")
        except (OdooConnectionError, ConfigurationError):
            # Let these specific errors propagate
            raise
        except Exception as e:
            context = ErrorContext(operation="server_run_http")
            error_handler.handle_error(e, context=context)
        finally:
            # Cleanup
            self._cleanup_connection()
            if self.simple_registry:
                self.simple_registry.close_all()
                self.simple_registry = None
            if self.registry:
                self.registry.close_all()
                self.registry = None
            if self.db_manager:
                await self.db_manager.close()
                self.db_manager = None

    def get_capabilities(self) -> Dict[str, Dict[str, bool]]:
        """Get server capabilities.

        Returns:
            Dict with server capabilities
        """
        return {
            "capabilities": {
                "resources": True,  # Exposes Odoo data as resources
                "tools": True,  # Provides tools for Odoo operations
                "prompts": False,  # Prompts will be added in later phases
            }
        }

    def get_health_status(self) -> Dict[str, Any]:
        """Get server health status with error metrics.

        Returns:
            Dict with health status and metrics
        """
        is_connected = bool(self.connection and self.connection.is_authenticated)

        # Get performance stats if available
        performance_stats = None
        if self.performance_manager:
            performance_stats = self.performance_manager.get_stats()

        return {
            "status": "healthy" if is_connected else "unhealthy",
            "version": SERVER_VERSION,
            "git_commit": GIT_COMMIT,
            "connection": {
                "connected": is_connected,
                "url": self.config.url if self.config else None,
                "database": self.connection.database if self.connection else None,
            },
            "error_metrics": error_handler.get_metrics(),
            "recent_errors": error_handler.get_recent_errors(limit=5),
            "performance": performance_stats,
        }
