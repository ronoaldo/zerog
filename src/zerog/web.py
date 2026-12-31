"""Minimal stdlib HTTP + SSE server for zerog's local slim Web UI."""

from __future__ import annotations

import base64
from dataclasses import asdict, is_dataclass
import hmac
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import queue
import re
import threading
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse
import uuid
import webbrowser

from zerog import __version__
from zerog.attachments import is_supported_attachment
from zerog.config import ZerogConfig
from zerog.context import _display_telemetry_model, aggregate_telemetry
from zerog.models import collect_model_catalog, find_models_ini
from zerog.status import collect_status
from zerog.web_runtime import WebSessionManager

DEFAULT_WEB_HOST = "127.0.0.1"
DEFAULT_WEB_PORT = 8080
MAX_JSON_BODY_BYTES = 36 * 1024 * 1024  # accommodates 25 MB base64-encoded upload
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ALLOWED_STATIC_FILES = frozenset({"styles.css", "app.js", "markdown.js"})
_ALLOWED_BRAND_FILES = frozenset(
    {
        "zerog-mark.svg",
        "zerog-mark-dark.svg",
        "zerog-mark-light.svg",
        "zerog-lockup-dark.svg",
        "zerog-lockup-light.svg",
        "favicon-16.png",
        "favicon-32.png",
    }
)
_INLINE_MEDIA_TYPES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/gif",
        "image/bmp",
        "audio/wav",
        "audio/x-wav",
        "audio/mpeg",
        "audio/ogg",
        "audio/flac",
        "application/pdf",
    }
)
_CSP_HEADER = (
    "default-src 'self'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "style-src 'self'; "
    "script-src 'self'; "
    "connect-src 'self'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)


def is_loopback_host(host: str) -> bool:
    """Return True when host refers to a local loopback interface."""
    return host.strip().lower().strip("[]") in _LOOPBACK_HOSTS


def find_web_ui_dir() -> Path:
    """Locate bundled web_ui static directory."""
    return (Path(__file__).resolve().parent / "web_ui").resolve()


def find_brand_assets_dir() -> Path | None:
    """Locate official assets/brand directory inside the repo."""
    candidate = Path(__file__).resolve().parents[2] / "assets" / "brand"
    if candidate.is_dir():
        return candidate.resolve()
    return None


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _parse_host_header(raw_host: str) -> str:
    value = raw_host.strip()
    if not value:
        return ""
    if value.startswith("["):
        end = value.find("]")
        return value[1:end].lower() if end != -1 else value.lower()
    return value.split(":", 1)[0].lower()


def _sanitize_filename(raw_name: str) -> str:
    base = Path(raw_name).name or "attachment"
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        return "attachment"
    return cleaned[:100]


def _content_type_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".svg":
        return "image/svg+xml"
    if suffix == ".js":
        return "text/javascript; charset=utf-8"
    if suffix == ".css":
        return "text/css; charset=utf-8"
    if suffix == ".html":
        return "text/html; charset=utf-8"
    if suffix == ".glb":
        return "model/gltf-binary"
    if suffix == ".wav":
        return "audio/wav"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


class ZerogWebServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying zerog runtime state and security configuration."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        manager: WebSessionManager,
        config: ZerogConfig,
        search_provider_name: str = "auto",
        token: str | None = None,
        web_ui_dir: Path | None = None,
        brand_dir: Path | None = None,
    ) -> None:
        self.manager = manager
        self.config = config
        self.search_provider_name = search_provider_name
        self.auth_token = token.strip() if token and token.strip() else None
        self.bind_host = server_address[0]
        self.is_loopback = is_loopback_host(server_address[0])
        self.web_ui_dir = (web_ui_dir or find_web_ui_dir()).resolve()
        self.brand_dir = (brand_dir.resolve() if brand_dir is not None else find_brand_assets_dir())
        super().__init__(server_address, ZerogWebHandler)


class ZerogWebHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the slim UI, REST API, SSE stream, and safe media files."""

    protocol_version = "HTTP/1.1"
    server: ZerogWebServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep terminal output quiet unless debugging via env var.
        return

    def _add_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", _CSP_HEADER)
        self.send_header("Cache-Control", "no-store")

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self._add_security_headers()
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=_json_default).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message})

    def _allowed_hosts(self) -> set[str]:
        if self.server.is_loopback:
            return set(_LOOPBACK_HOSTS)
        return {self.server.bind_host.lower().strip("[]"), *_LOOPBACK_HOSTS}

    def _validate_host(self) -> bool:
        raw_host = self.headers.get("Host")
        if not raw_host:
            return True
        host = _parse_host_header(raw_host)
        if host not in self._allowed_hosts():
            self._send_error_json(403, f"Rejected Host header: {raw_host}")
            return False
        return True

    def _validate_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        parsed = urlparse(origin)
        if parsed.scheme not in ("http", "https"):
            self._send_error_json(403, "Rejected Origin scheme.")
            return False
        origin_host = (parsed.hostname or "").lower()
        if origin_host not in self._allowed_hosts():
            self._send_error_json(403, f"Rejected cross-origin request from {origin}.")
            return False
        return True

    def _extract_cookie_token(self) -> str | None:
        raw_cookie = self.headers.get("Cookie")
        if not raw_cookie:
            return None
        jar = cookies.SimpleCookie()
        try:
            jar.load(raw_cookie)
        except cookies.CookieError:
            return None
        morsel = jar.get("zerog_token")
        return morsel.value if morsel else None

    def _check_auth(self, query_params: dict[str, list[str]], *, allow_query: bool = False) -> bool:
        expected = self.server.auth_token
        if expected is None:
            return True
        provided = self.headers.get("X-Zerog-Token") or self._extract_cookie_token()
        if not provided and allow_query:
            vals = query_params.get("token")
            if vals:
                provided = vals[0]
        if provided and hmac.compare_digest(provided, expected):
            return True
        self._send_error_json(401, "Unauthorized: missing or invalid token.")
        return False

    def _read_json_body(self) -> dict[str, Any] | None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}
        try:
            length = int(raw_len)
        except ValueError:
            self._send_error_json(400, "Invalid Content-Length header.")
            return None
        if length < 0 or length > MAX_JSON_BODY_BYTES:
            self._send_error_json(413, "Request body too large.")
            return None
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_error_json(400, "Invalid JSON payload.")
            return None
        if not isinstance(data, dict):
            self._send_error_json(400, "Expected JSON object.")
            return None
        return data

    def _serve_file_from_dir(self, base_dir: Path | None, filename: str) -> None:
        if base_dir is None:
            self._send_error_json(404, "Asset directory not available.")
            return
        candidate = (base_dir / filename).resolve()
        if not candidate.is_relative_to(base_dir.resolve()) or not candidate.is_file():
            self._send_error_json(404, "Not found.")
            return
        data = candidate.read_bytes()
        self._send_bytes(200, data, _content_type_for(candidate))

    def _serve_media(self, raw_path: str) -> None:
        if not raw_path:
            self._send_error_json(400, "Missing 'path' query parameter.")
            return
        try:
            candidate = Path(raw_path).expanduser().resolve()
        except OSError:
            self._send_error_json(400, "Invalid media path.")
            return

        allowed_roots = [
            *(ws.resolve() for ws in self.server.manager.workspaces),
            self.server.manager.uploads_dir.resolve(),
        ]
        if not any(candidate.is_relative_to(root) for root in allowed_roots):
            self._send_error_json(403, "Path is outside allowed workspaces.")
            return
        if not candidate.is_file():
            self._send_error_json(404, "File not found.")
            return

        content_type = _content_type_for(candidate)
        extra_headers: dict[str, str] = {}
        if content_type not in _INLINE_MEDIA_TYPES:
            safe_name = _sanitize_filename(candidate.name)
            extra_headers["Content-Disposition"] = f'attachment; filename="{safe_name}"'
        data = candidate.read_bytes()
        self._send_bytes(200, data, content_type, extra_headers=extra_headers)

    def _handle_status(self) -> None:
        report = collect_status(
            self.server.config,
            base_url=self.server.manager.base_url,
            search_provider=self.server.search_provider_name,
        )
        self._send_json(200, asdict(report))

    def _handle_models(self) -> None:
        mgr = self.server.manager
        state = mgr.get_state()
        ini_path = (
            find_models_ini(None, mgr.workspaces[0]) if mgr.backend != "litert" and mgr.workspaces else None
        )
        catalog = collect_model_catalog(
            backend=mgr.backend,
            base_url=mgr.base_url,
            models_ini_path=ini_path,
            active_model=state["model_id"],
            default_model=self.server.config.defaults.model,
            litert_backend=mgr.litert_backend,
        )
        self._send_json(200, asdict(catalog))

    def _handle_stats(self, query_params: dict[str, list[str]]) -> None:
        backend_filter = (query_params.get("backend") or [None])[0] or None
        model_filter = (query_params.get("model") or [None])[0] or None
        records = self.server.manager.session_store.load_telemetry()
        summary = aggregate_telemetry(records, backend=backend_filter, model_filter=model_filter)
        filtered = [
            r
            for r in records
            if (not backend_filter or r.backend == backend_filter)
            and (not model_filter or model_filter.lower() in r.model.lower())
        ]
        total_prompt = sum(r.prompt_tokens for r in filtered)
        total_cached = sum(r.cached_tokens for r in filtered)
        totals = {
            "turns": len(filtered),
            "duration_s": round(sum(r.duration_s for r in filtered), 3),
            "prompt_tokens": total_prompt,
            "cached_tokens": total_cached,
            "cache_hit_pct": round((total_cached / total_prompt) * 100, 1) if total_prompt > 0 else 0.0,
            "candidates_tokens": sum(r.candidates_tokens for r in filtered),
            "thoughts_tokens": sum(r.thoughts_tokens for r in filtered),
            "total_tokens": sum(r.total_tokens for r in filtered),
        }
        recent = [
            {**asdict(r), "model": _display_telemetry_model(r.backend, r.model)}
            for r in reversed(filtered[-25:])
        ]
        self._send_json(
            200,
            {
                "totals": totals,
                "by_model": summary,
                "recent": recent,
                "telemetry_path": str(self.server.manager.session_store.telemetry_path),
            },
        )

    def _handle_upload_attachment(self, body: dict[str, Any]) -> None:
        raw_name = str(body.get("filename") or "attachment")
        b64_data = body.get("content_base64")
        if not isinstance(b64_data, str) or not b64_data:
            self._send_error_json(400, "Missing 'content_base64' field.")
            return
        safe_name = _sanitize_filename(raw_name)
        if not is_supported_attachment(Path(safe_name)):
            self._send_error_json(400, f"Unsupported attachment type: {safe_name}")
            return
        try:
            decoded = base64.b64decode(b64_data, validate=True)
        except (ValueError, base64.binascii.Error):
            self._send_error_json(400, "Invalid base64 encoding.")
            return
        if len(decoded) > MAX_UPLOAD_BYTES:
            self._send_error_json(413, "Attachment exceeds 25 MB limit.")
            return

        self.server.manager.uploads_dir.mkdir(parents=True, exist_ok=True)
        dest = (self.server.manager.uploads_dir / f"{uuid.uuid4().hex[:10]}_{safe_name}").resolve()
        dest.write_bytes(decoded)
        self._send_json(
            201,
            {
                "path": str(dest),
                "name": safe_name,
                "size_bytes": len(decoded),
                "url": f"/api/media?path={quote(str(dest), safe='')}",
            },
        )

    def _handle_chat_sse(self, body: dict[str, Any]) -> None:
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            self._send_error_json(400, "Prompt cannot be empty.")
            return

        conversation_id = body.get("conversation_id")
        if conversation_id is not None:
            conversation_id = str(conversation_id).strip() or None

        raw_attachments = body.get("attachments") or []
        if not isinstance(raw_attachments, list):
            self._send_error_json(400, "'attachments' must be a list of file paths.")
            return

        allowed_roots = [
            *(ws.resolve() for ws in self.server.manager.workspaces),
            self.server.manager.uploads_dir.resolve(),
        ]
        attachment_paths: list[Path] = []
        for raw_item in raw_attachments:
            try:
                candidate = Path(str(raw_item)).expanduser().resolve()
            except OSError:
                self._send_error_json(400, f"Invalid attachment path: {raw_item}")
                return
            if not any(candidate.is_relative_to(root) for root in allowed_roots):
                self._send_error_json(403, f"Attachment path not allowed: {raw_item}")
                return
            if not candidate.is_file() or not is_supported_attachment(candidate):
                self._send_error_json(400, f"Unsupported or missing attachment: {raw_item}")
                return
            attachment_paths.append(candidate)

        event_queue: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

        def _emit(event_name: str, payload: dict[str, Any]) -> None:
            event_queue.put((event_name, payload))

        def _worker() -> None:
            try:
                self.server.manager.stream_chat(
                    prompt,
                    attachment_paths,
                    _emit,
                    conversation_id=conversation_id,
                )
            except Exception as exc:
                _emit("error", {"message": str(exc) or type(exc).__name__})
                _emit("done", {"conversation_id": conversation_id, "status": "error"})
            finally:
                event_queue.put(None)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._add_security_headers()
        self.end_headers()
        self.close_connection = True

        worker = threading.Thread(target=_worker, name="zerog-sse-turn", daemon=True)
        worker.start()

        try:
            while True:
                try:
                    item = event_queue.get(timeout=15.0)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                if item is None:
                    break
                event_name, payload = item
                encoded = json.dumps(payload, ensure_ascii=False, default=_json_default)
                chunk = f"event: {event_name}\ndata: {encoded}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            try:
                self.server.manager.cancel_active_turn()
            except Exception:
                pass

    def do_GET(self) -> None:  # noqa: N802
        if not self._validate_host():
            return
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            if not self._check_auth(query, allow_query=True):
                return
            index_file = (self.server.web_ui_dir / "index.html").resolve()
            if not index_file.is_file():
                self._send_error_json(404, "Web UI index.html not found.")
                return
            extra: dict[str, str] = {}
            if self.server.auth_token and query.get("token"):
                extra["Set-Cookie"] = f"zerog_token={self.server.auth_token}; HttpOnly; SameSite=Strict; Path=/"
            self._send_bytes(200, index_file.read_bytes(), "text/html; charset=utf-8", extra_headers=extra)
            return

        if path.startswith("/static/brand/"):
            rel = path[len("/static/brand/") :]
            if rel not in _ALLOWED_BRAND_FILES:
                self._send_error_json(404, "Not found.")
                return
            self._serve_file_from_dir(self.server.brand_dir, rel)
            return

        if path.startswith("/static/"):
            rel = path[len("/static/") :]
            if rel not in _ALLOWED_STATIC_FILES:
                self._send_error_json(404, "Not found.")
                return
            self._serve_file_from_dir(self.server.web_ui_dir, rel)
            return

        if path == "/favicon.ico":
            self._serve_file_from_dir(self.server.brand_dir, "favicon-32.png")
            return

        if not self._check_auth(query, allow_query=False):
            return

        if path == "/api/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "version": __version__,
                    "busy": self.server.manager.busy,
                },
            )
            return
        if path == "/api/state":
            self._send_json(200, self.server.manager.get_state())
            return
        if path == "/api/status":
            self._handle_status()
            return
        if path == "/api/models":
            self._handle_models()
            return
        if path == "/api/stats":
            self._handle_stats(query)
            return
        if path == "/api/threads":
            q = (query.get("q") or [None])[0]
            ws = (query.get("workspace") or [None])[0]
            self._send_json(200, {"threads": self.server.manager.list_threads(query=q, workspace=ws)})
            return
        if path.startswith("/api/threads/"):
            conv_id = path[len("/api/threads/") :].strip("/")
            if not conv_id or "/" in conv_id:
                self._send_error_json(404, "Not found.")
                return
            activate = (query.get("activate") or ["1"])[0] != "0"
            detail = self.server.manager.get_thread_detail(conv_id, activate=activate)
            self._send_json(200, detail)
            return
        if path == "/api/media":
            raw_media = (query.get("path") or [""])[0]
            self._serve_media(raw_media)
            return

        self._send_error_json(404, "Not found.")

    def do_POST(self) -> None:  # noqa: N802
        if not self._validate_host() or not self._validate_origin():
            return
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)
        if not self._check_auth(query, allow_query=False):
            return

        body = self._read_json_body()
        if body is None:
            return

        if path == "/api/threads":
            self._send_json(200, self.server.manager.new_thread())
            return

        if path.startswith("/api/threads/") and path.endswith("/activate"):
            conv_id = path[len("/api/threads/") : -len("/activate")].strip("/")
            if not conv_id or "/" in conv_id:
                self._send_error_json(404, "Not found.")
                return
            detail = self.server.manager.activate_thread(conv_id)
            self._send_json(200, detail)
            return

        if path == "/api/settings":
            try:
                updated = self.server.manager.update_settings(
                    model=body.get("model"),
                    mode=body.get("mode"),
                    show_thoughts=body.get("show_thoughts"),
                    compaction_threshold=(
                        int(body["compaction_threshold"])
                        if body.get("compaction_threshold") not in (None, "")
                        else None
                    ),
                    clear_compaction_threshold=bool(body.get("clear_compaction_threshold", False)),
                )
            except (TypeError, ValueError) as exc:
                self._send_error_json(400, str(exc))
                return
            self._send_json(200, updated)
            return

        if path == "/api/chat":
            self._handle_chat_sse(body)
            return

        if path == "/api/chat/cancel":
            cancelled = self.server.manager.cancel_active_turn()
            self._send_json(200, {"cancelled": cancelled})
            return

        if path == "/api/attachments":
            self._handle_upload_attachment(body)
            return

        if path.startswith("/api/approvals/"):
            approval_id = path[len("/api/approvals/") :].strip("/")
            decision = str(body.get("decision") or "")
            try:
                resolved = self.server.manager.resolve_approval(approval_id, decision)
            except ValueError as exc:
                self._send_error_json(400, str(exc))
                return
            if not resolved:
                self._send_error_json(404, "Approval request not found or expired.")
                return
            self._send_json(200, {"ok": True, "id": approval_id, "decision": decision})
            return

        self._send_error_json(404, "Not found.")

    def do_PATCH(self) -> None:  # noqa: N802
        if not self._validate_host() or not self._validate_origin():
            return
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)
        if not self._check_auth(query, allow_query=False):
            return

        body = self._read_json_body()
        if body is None:
            return

        if path.startswith("/api/threads/"):
            conv_id = path[len("/api/threads/") :].strip("/")
            if not conv_id or "/" in conv_id:
                self._send_error_json(404, "Not found.")
                return
            title = str(body.get("title") or "")
            updated = self.server.manager.rename_thread(conv_id, title)
            self._send_json(200, {"thread": updated})
            return

        self._send_error_json(404, "Not found.")


def serve_web(
    *,
    manager: WebSessionManager,
    config: ZerogConfig,
    search_provider_name: str = "auto",
    host: str = DEFAULT_WEB_HOST,
    port: int = DEFAULT_WEB_PORT,
    open_browser: bool = False,
    token: str | None = None,
) -> int:
    """Start the zerog local Web UI server and block until Ctrl+C."""
    if not is_loopback_host(host):
        print(
            f"Warning: binding zerog web UI to non-loopback address '{host}'. "
            "Use --token and ensure your network is trusted.",
            flush=True,
        )

    manager.start()
    server = ZerogWebServer(
        (host, port),
        manager=manager,
        config=config,
        search_provider_name=search_provider_name,
        token=token,
    )
    actual_host, actual_port = server.server_address[:2]
    display_host = f"[{actual_host}]" if ":" in str(actual_host) else str(actual_host)
    url = f"http://{display_host}:{actual_port}/"
    if server.auth_token:
        url = f"{url}?token={quote(server.auth_token, safe='')}"

    print(f"zerog web UI {__version__} listening on {url}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping zerog web UI...")
    finally:
        server.server_close()
        manager.close()
    return 0
