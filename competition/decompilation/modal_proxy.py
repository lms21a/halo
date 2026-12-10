"""Local HTTP reverse proxy that injects Modal Proxy Auth headers and follows >150s 303 redirect chains."""

from __future__ import annotations

import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urljoin

import requests
from requests.adapters import HTTPAdapter

logger = logging.getLogger(__name__)

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)
_MAX_MODAL_REDIRECTS = 20


class ModalAuthReverseProxy:
    """Forwards localhost HTTP requests to a ``requires_proxy_auth=True`` Modal web server URL.

    Injects ``Modal-Key`` / ``Modal-Secret`` on every hop and explicitly follows Modal's 303 See Other
    redirect chain for requests exceeding Modal's 150s gateway hop limit (up to 20 hops = ~50 min).
    """

    def __init__(
        self,
        upstream_url: str,
        *,
        modal_key: str,
        modal_secret: str,
        listen_host: str = "127.0.0.1",
        listen_port: int = 30000,
        request_timeout_s: float = 900.0,
        pool_maxsize: int = 128,
    ) -> None:
        if not modal_key or not modal_secret:
            raise ValueError("ModalAuthReverseProxy requires non-empty modal_key and modal_secret")
        self.upstream_url = upstream_url.rstrip("/")
        self.modal_key = modal_key
        self.modal_secret = modal_secret
        self.request_timeout_s = float(request_timeout_s)
        self._session = requests.Session()
        adapter = HTTPAdapter(pool_connections=pool_maxsize, pool_maxsize=pool_maxsize)
        self._session.mount("http://", adapter)
        self._session.mount("https://", adapter)
        self._server = self._build_server(listen_host, listen_port)
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def local_url(self) -> str:
        host = self._server.server_address[0]
        return f"http://{host}:{self.port}"

    def _build_server(self, host: str, port: int) -> ThreadingHTTPServer:
        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug("modal-proxy: " + format, *args)

            def do_GET(self) -> None:
                self._forward("GET")

            def do_POST(self) -> None:
                self._forward("POST")

            def do_PUT(self) -> None:
                self._forward("PUT")

            def do_DELETE(self) -> None:
                self._forward("DELETE")

            def do_HEAD(self) -> None:
                self._forward("HEAD")

            def _forward(self, method: str) -> None:
                content_length = int(self.headers.get("Content-Length", "0") or "0")
                body = self.rfile.read(content_length) if content_length > 0 else b""
                headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP_HEADERS}
                try:
                    resp = proxy._send_with_modal_redirects(method, self.path, headers=headers, body=body)
                except requests.RequestException as exc:
                    payload = f"Modal upstream proxy error: {exc}".encode()
                    self.send_response(502)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    if method != "HEAD":
                        self.wfile.write(payload)
                    return

                payload = resp.content if method != "HEAD" else b""
                try:
                    self.send_response(resp.status_code)
                    for key, value in resp.headers.items():
                        if key.lower() in _HOP_BY_HOP_HEADERS or key.lower() == "content-encoding":
                            continue
                        self.send_header(key, value)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    if payload:
                        self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    logger.debug("modal-proxy: client closed connection before %s %s finished", method, self.path)

        class _Server(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        return _Server((host, port), _Handler)

    def _send_with_modal_redirects(
        self, method: str, path: str, *, headers: dict[str, str], body: bytes
    ) -> requests.Response:
        url = f"{self.upstream_url}{path}" if path.startswith("/") else f"{self.upstream_url}/{path}"
        req_headers = {**headers, "Modal-Key": self.modal_key, "Modal-Secret": self.modal_secret}
        cur_method = method
        cur_body: bytes | None = body
        for _ in range(_MAX_MODAL_REDIRECTS + 1):
            resp = self._session.request(
                cur_method,
                url,
                headers=req_headers,
                data=cur_body if cur_method not in ("GET", "HEAD") else None,
                timeout=self.request_timeout_s,
                allow_redirects=False,
            )
            if resp.status_code not in (301, 302, 303, 307, 308):
                return resp
            location = resp.headers.get("Location")
            if not location:
                return resp
            url = urljoin(url, location)
            if resp.status_code == 303:
                cur_method = "GET"
                cur_body = None
                req_headers = {
                    k: v for k, v in req_headers.items() if k.lower() not in ("content-type", "content-length")
                }
        return resp

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._server.serve_forever, name="ModalAuthReverseProxy", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._session.close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
