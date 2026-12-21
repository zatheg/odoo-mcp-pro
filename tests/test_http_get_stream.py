"""The HTTP endpoint must answer GET at once instead of holding a stream open.

Before this guard, an authenticated GET on /mcp opened an SSE stream that the
server held with nothing to send until the client or the platform closed it.
On a host billed per open request, clients that keep reopening that stream kept
an instance billed around the clock.

These tests start the real server in a subprocess, in the hosted mode
(MCP_USERS bearer tokens alongside OAuth), against a stand-in Odoo 19 served
from a thread. No real Odoo is needed.
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
import xmlrpc.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import httpx
import pytest

TOKEN = "test-bearer-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
POST_HEADERS = {
    **AUTH,
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}
INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-11-25",
        "capabilities": {},
        "clientInfo": {"name": "get-stream-test", "version": "1"},
    },
}

_VERSION = {
    "server_version": "19.0",
    "server_version_info": [19, 0, 0, "final", 0, ""],
    "server_serie": "19.0",
    "protocol_version": 1,
}
_PARTNERS: List[Dict[str, Any]] = [
    {"id": 1, "name": "Example Company", "is_company": True},
    {"id": 2, "name": "Example Person", "is_company": False},
]
_FIELDS = {
    "id": {"type": "integer", "string": "ID"},
    "name": {"type": "char", "string": "Name"},
    "is_company": {"type": "boolean", "string": "Is a Company"},
}


def _answer(model: str, method: str, body: Dict[str, Any]) -> Any:
    """Answer a JSON-2 call the way Odoo 19 would, for the few calls used here."""
    records = _PARTNERS if model == "res.partner" else []
    if model == "res.users" and method == "context_get":
        return {"uid": 2, "lang": "en_US", "tz": "UTC"}
    if method == "check_access_rights":
        return True
    if method == "fields_get":
        return _FIELDS
    if method == "search_count":
        return len(records)
    if method == "search":
        return [record["id"] for record in records]
    if method in ("read", "search_read"):
        wanted = set(body.get("ids") or [record["id"] for record in records])
        return [record for record in records if record["id"] in wanted]
    return []


class _StandInOdoo(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        if self.path.startswith("/web/version"):
            self._send(json.dumps(_VERSION).encode(), "application/json")
        else:
            self._send(b"{}", "application/json", 404)

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path.startswith("/xmlrpc/2/common"):
            reply = xmlrpc.client.dumps((_VERSION,), methodresponse=True, allow_none=True)
            self._send(reply.encode(), "text/xml")
            return
        parts = self.path.split("?")[0].split("/")
        if len(parts) == 5 and parts[1:3] == ["json", "2"]:
            body = json.loads(raw or b"{}")
            self._send(json.dumps(_answer(parts[3], parts[4], body)).encode(), "application/json")
            return
        self._send(b"{}", "application/json", 404)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _start_server(port: int, odoo_url: str, workdir: Path) -> Tuple[subprocess.Popen, Path]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("ODOO_", "OAUTH_", "ZITADEL_", "MCP_", "DATABASE_URL"))
    }
    env.update(
        {
            "MCP_USERS": json.dumps(
                {
                    TOKEN: {
                        "odoo_url": odoo_url,
                        "odoo_db": "test",
                        "odoo_user": "test@example.com",
                        "odoo_api_key": "test-key",
                    }
                }
            ),
            # OAuth alongside bearer tokens, as in the hosted deployment. The
            # authorization server is never called: tests use the bearer token.
            "OAUTH_ISSUER_URL": "http://127.0.0.1:9",
            "ZITADEL_INTROSPECTION_URL": "http://127.0.0.1:9/oauth/v2/introspect",
            "ZITADEL_CLIENT_ID": "test",
            "ZITADEL_CLIENT_SECRET": "test",
            "OAUTH_RESOURCE_SERVER_URL": f"http://127.0.0.1:{port}/mcp",
            "ODOO_MCP_LOG_LEVEL": "WARNING",
        }
    )
    log_path = workdir / f"server-{port}.log"
    with open(log_path, "w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "mcp_server_odoo",
                "--transport",
                "streamable-http",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=workdir,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    return process, log_path


def _wait_until_listening(port: int, process: subprocess.Popen, log_path: Path) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail(f"server exited early:\n{log_path.read_text()[-2000:]}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.1)
    pytest.fail(f"server did not listen within 30 s:\n{log_path.read_text()[-2000:]}")


@pytest.fixture(scope="module")
def servers(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Tuple[str, str]]:
    """Two server processes on the same stand-in Odoo, like two instances."""
    odoo = ThreadingHTTPServer(("127.0.0.1", 0), _StandInOdoo)
    threading.Thread(target=odoo.serve_forever, daemon=True).start()
    odoo_url = f"http://127.0.0.1:{odoo.server_address[1]}"
    workdir = tmp_path_factory.mktemp("http-get-stream")
    started = []
    try:
        for _ in range(2):
            port = _free_port()
            process, log_path = _start_server(port, odoo_url, workdir)
            started.append((port, process, log_path))
        for port, process, log_path in started:
            _wait_until_listening(port, process, log_path)
        urls = [f"http://127.0.0.1:{port}/mcp" for port, _, _ in started]
        yield urls[0], urls[1]
    finally:
        for _, process, _ in started:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        odoo.shutdown()
        odoo.server_close()


def _payload(response: httpx.Response) -> Dict[str, Any]:
    """Read a JSON-RPC reply sent either as JSON or as a one-event SSE stream."""
    if response.headers.get("content-type", "").startswith("text/event-stream"):
        for line in response.text.splitlines():
            if line.startswith("data:"):
                return json.loads(line[len("data:") :])
        raise AssertionError(f"SSE reply without data: {response.text!r}")
    return response.json()


def _initialize(client: httpx.Client, url: str) -> Dict[str, str]:
    """Initialize and return the headers a client sends on its next requests."""
    response = client.post(url, json=INITIALIZE, headers=POST_HEADERS)
    assert response.status_code == 200, response.text
    headers = {
        **POST_HEADERS,
        "MCP-Protocol-Version": _payload(response)["result"]["protocolVersion"],
    }
    session_id: Optional[str] = response.headers.get("mcp-session-id")
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    return headers


def test_authenticated_get_gets_405_instead_of_a_held_stream(servers):
    """What clients do after initializing: open the GET stream for server messages."""
    url = servers[0]
    with httpx.Client(timeout=httpx.Timeout(5.0)) as client:
        headers = _initialize(client, url)
        get_headers = {k: v for k, v in headers.items() if k != "Content-Type"}
        get_headers["Accept"] = "text/event-stream"
        started = time.monotonic()
        with client.stream("GET", url, headers=get_headers) as response:
            status = response.status_code
            allow = response.headers.get("allow", "")
            body = response.read() if status == 405 else b""
        elapsed = time.monotonic() - started

    assert status == 405, f"GET /mcp answered {status}: a 200 is an SSE stream held open"
    assert "POST" in allow
    assert json.loads(body)["error"]["code"] == -32600
    assert elapsed < 2.0, f"GET /mcp took {elapsed:.1f} s to answer"


def test_unauthenticated_get_still_gets_the_oauth_challenge(servers):
    response = httpx.get(servers[0], headers={"Accept": "text/event-stream"}, timeout=5.0)

    assert response.status_code == 401
    assert "www-authenticate" in response.headers


def test_initialize_returns_no_session_and_tools_work_without_one(servers):
    url = servers[0]
    with httpx.Client(timeout=10.0) as client:
        headers = _initialize(client, url)
        assert "Mcp-Session-Id" not in headers

        initialized = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        assert client.post(url, json=initialized, headers=headers).status_code == 202

        listed = client.post(
            url, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, headers=headers
        )
        names = {tool["name"] for tool in _payload(listed)["result"]["tools"]}
        assert {"search_records", "get_record", "server_info"} <= names

        search = {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "search_records", "arguments": {"model": "res.partner"}},
        }
        result = _payload(client.post(url, json=search, headers=headers))["result"]
        assert not result.get("isError"), result
        assert result["structuredContent"]["total"] == len(_PARTNERS)


def test_a_second_process_serves_a_client_initialized_on_the_first(servers):
    """After a restart or on another instance, the client carries on unchanged."""
    first, second = servers
    with httpx.Client(timeout=10.0) as client:
        headers = _initialize(client, first)
        call = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "server_info", "arguments": {}},
        }
        response = client.post(second, json=call, headers=headers)

    assert response.status_code == 200, response.text
    assert _payload(response)["result"]["structuredContent"]["connected"] is True
