"""LiteRT-LM token usage and throughput adapter for google-antigravity SDK.

In google-antigravity 0.1.x, the loopback OpenAI HTTP handler
(`LiteRTOpenAIHandler`) omits the `"usage"` field from both SSE streaming and
non-streaming `/v1/chat/completions` responses, even though `litert_lm` exposes
real KV-cache and turn-level benchmark counters via `conv.token_count` and
`conv.get_benchmark_info()`.

This module installs a lightweight, reversible `wfile` proxy around
`LiteRTOpenAIHandler._stream_response` and `_handle_synchronous` to:
1. Inject standard OpenAI `"usage"` payloads (`prompt_tokens`,
   `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens`)
   so `localharness` populates `agent.conversation.total_usage`.
2. Record real per-call prefill/decode throughput (`tok/s`) and TTFT in a
   thread-safe `LiteRTTurnMetricsRecorder` for `zerog` telemetry and `/usage`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import platform
import threading
import time
from typing import Any

_DONE_MARKER = b"data: [DONE]\n\n"
_logger = logging.getLogger(__name__)


def _safe_nonneg_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _safe_nonneg_float(value: Any) -> float:
    try:
        num = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return num if num > 0.0 else 0.0


@dataclass(frozen=True)
class LiteRTCallMetrics:
    """Real token and throughput counters captured from one LiteRT-LM call."""

    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    total_tokens: int
    prefill_tokens: int
    prefill_tps: float
    decode_tps: float
    ttft_s: float


@dataclass(frozen=True)
class LiteRTTurnMetrics:
    """Aggregated LiteRT-LM metrics across all LLM calls in a single agent turn."""

    calls: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    total_tokens: int
    prefill_tokens: int
    prefill_tps: float | None
    decode_tps: float | None
    ttft_s: float | None


def compute_litert_usage(
    prev_kv_tokens: int,
    bench_info: Any,
) -> LiteRTCallMetrics | None:
    """Build OpenAI-compatible usage and throughput counters from BenchmarkInfo.

    On a KV-cache hit (`prev_kv_tokens > 0`), `last_prefill_token_count` holds
    only the newly prefilled (uncached) prompt tokens, so:
        prompt_tokens = prev_kv_tokens + last_prefill_token_count
        cached_tokens = prev_kv_tokens
    """
    if bench_info is None:
        return None
    prefill_tokens = _safe_nonneg_int(getattr(bench_info, "last_prefill_token_count", 0))
    decode_tokens = _safe_nonneg_int(getattr(bench_info, "last_decode_token_count", 0))
    prefill_tps = _safe_nonneg_float(getattr(bench_info, "last_prefill_tokens_per_second", 0.0))
    decode_tps = _safe_nonneg_float(getattr(bench_info, "last_decode_tokens_per_second", 0.0))
    ttft_s = _safe_nonneg_float(getattr(bench_info, "time_to_first_token_in_second", 0.0))

    if prefill_tokens == 0 and decode_tokens == 0 and prev_kv_tokens == 0:
        return None

    cached_tokens = _safe_nonneg_int(prev_kv_tokens)
    prompt_tokens = cached_tokens + prefill_tokens
    total_tokens = prompt_tokens + decode_tokens
    return LiteRTCallMetrics(
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=decode_tokens,
        total_tokens=total_tokens,
        prefill_tokens=prefill_tokens,
        prefill_tps=prefill_tps,
        decode_tps=decode_tps,
        ttft_s=ttft_s,
    )


def format_openai_usage_payload(metrics: LiteRTCallMetrics) -> dict[str, Any]:
    """Serialize LiteRTCallMetrics into standard OpenAI usage dict."""
    return {
        "prompt_tokens": metrics.prompt_tokens,
        "completion_tokens": metrics.completion_tokens,
        "total_tokens": metrics.total_tokens,
        "prompt_tokens_details": {
            "cached_tokens": metrics.cached_tokens,
        },
    }


def aggregate_litert_calls(calls: list[LiteRTCallMetrics]) -> LiteRTTurnMetrics | None:
    """Aggregate one or more LiteRT LLM calls into a single turn summary."""
    if not calls:
        return None

    prompt_total = sum(c.prompt_tokens for c in calls)
    cached_total = sum(c.cached_tokens for c in calls)
    completion_total = sum(c.completion_tokens for c in calls)
    total_tokens = sum(c.total_tokens for c in calls)
    prefill_total = sum(c.prefill_tokens for c in calls)

    # Weighted throughput: total_tokens / sum(tokens / tok_per_sec)
    prefill_num = 0
    prefill_time = 0.0
    decode_num = 0
    decode_time = 0.0
    ttft_values: list[float] = []
    for c in calls:
        if c.prefill_tokens > 0 and c.prefill_tps > 0.0:
            prefill_num += c.prefill_tokens
            prefill_time += c.prefill_tokens / c.prefill_tps
        if c.completion_tokens > 0 and c.decode_tps > 0.0:
            decode_num += c.completion_tokens
            decode_time += c.completion_tokens / c.decode_tps
        if c.ttft_s > 0.0:
            ttft_values.append(c.ttft_s)

    prefill_tps = round(prefill_num / prefill_time, 2) if prefill_time > 0.0 else None
    decode_tps = round(decode_num / decode_time, 2) if decode_time > 0.0 else None
    ttft_s = round(sum(ttft_values) / len(ttft_values), 3) if ttft_values else None

    return LiteRTTurnMetrics(
        calls=len(calls),
        prompt_tokens=prompt_total,
        cached_tokens=cached_total,
        completion_tokens=completion_total,
        total_tokens=total_tokens,
        prefill_tokens=prefill_total,
        prefill_tps=prefill_tps,
        decode_tps=decode_tps,
        ttft_s=ttft_s,
    )


class LiteRTTurnMetricsRecorder:
    """Thread-safe collector for LiteRT-LM per-call metrics within a turn."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls: list[LiteRTCallMetrics] = []

    def record(self, metrics: LiteRTCallMetrics) -> None:
        with self._lock:
            self._calls.append(metrics)

    def clear(self) -> None:
        with self._lock:
            self._calls.clear()

    def drain(self) -> LiteRTTurnMetrics | None:
        with self._lock:
            calls = self._calls
            self._calls = []
        return aggregate_litert_calls(calls)


def _read_conv_token_count(conv: Any) -> int:
    try:
        return _safe_nonneg_int(getattr(conv, "token_count", 0))
    except Exception:  # pragma: no cover - defensive against C++ FFI errors
        return 0


def _read_benchmark_info(conv: Any) -> Any:
    getter = getattr(conv, "get_benchmark_info", None)
    if not callable(getter):
        return None
    try:
        return getter()
    except Exception as exc:  # pragma: no cover - defensive against C++ FFI errors
        _logger.debug("Failed to read LiteRT benchmark info: %s", exc)
        return None


class _SSEUsageWfileProxy:
    """Wraps a handler's wfile to emit an OpenAI usage SSE chunk before [DONE]."""

    def __init__(
        self,
        raw_wfile: Any,
        *,
        model_name: str,
        conv: Any,
        prev_kv_tokens: int,
        recorder: LiteRTTurnMetricsRecorder | None,
    ) -> None:
        self._raw = raw_wfile
        self._model_name = model_name
        self._conv = conv
        self._prev_kv_tokens = prev_kv_tokens
        self._recorder = recorder
        self._chunk_id = f"chatcmpl_{int(time.time())}"
        self._created_ts = int(time.time())
        self._saw_usage = False
        self._emitted = False

    def write(self, data: bytes) -> Any:
        if isinstance(data, (bytes, bytearray)):
            if b'"usage"' in data:
                self._saw_usage = True
            if data.startswith(b"data: {") and self._chunk_id.startswith("chatcmpl_"):
                try:
                    parsed = json.loads(data[6:].decode("utf-8").strip())
                    if isinstance(parsed, dict):
                        if parsed.get("id"):
                            self._chunk_id = str(parsed["id"])
                        if parsed.get("created"):
                            self._created_ts = int(parsed["created"])
                except (ValueError, UnicodeDecodeError):
                    pass
            if not self._emitted and not self._saw_usage and data == _DONE_MARKER:
                metrics = compute_litert_usage(self._prev_kv_tokens, _read_benchmark_info(self._conv))
                if metrics is not None:
                    self._emitted = True
                    if self._recorder is not None:
                        self._recorder.record(metrics)
                    usage_chunk = {
                        "id": self._chunk_id,
                        "object": "chat.completion.chunk",
                        "created": self._created_ts,
                        "model": self._model_name,
                        "choices": [],
                        "usage": format_openai_usage_payload(metrics),
                    }
                    self._raw.write(f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8"))
        return self._raw.write(data)

    def flush(self) -> Any:
        return self._raw.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


class _SyncUsageWfileProxy:
    """Wraps a handler's wfile to inject OpenAI usage into a non-streaming JSON body."""

    def __init__(
        self,
        raw_wfile: Any,
        *,
        conv: Any,
        prev_kv_tokens: int,
        recorder: LiteRTTurnMetricsRecorder | None,
    ) -> None:
        self._raw = raw_wfile
        self._conv = conv
        self._prev_kv_tokens = prev_kv_tokens
        self._recorder = recorder

    def write(self, data: bytes) -> Any:
        if isinstance(data, (bytes, bytearray)) and data.lstrip().startswith(b"{"):
            try:
                payload = json.loads(data.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return self._raw.write(data)
            if isinstance(payload, dict) and "usage" not in payload:
                metrics = compute_litert_usage(self._prev_kv_tokens, _read_benchmark_info(self._conv))
                if metrics is not None:
                    if self._recorder is not None:
                        self._recorder.record(metrics)
                    payload["usage"] = format_openai_usage_payload(metrics)
                    data = json.dumps(payload).encode("utf-8")
        return self._raw.write(data)

    def flush(self) -> Any:
        return self._raw.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


def wrap_litert_handler_class(
    handler_cls: type[Any],
    recorder: LiteRTTurnMetricsRecorder | None = None,
) -> tuple[Any, Any] | None:
    """Patch LiteRTOpenAIHandler methods to emit usage; returns originals for restore."""
    orig_stream = getattr(handler_cls, "_stream_response", None)
    orig_sync = getattr(handler_cls, "_handle_synchronous", None)
    if not callable(orig_stream) or not callable(orig_sync):
        return None

    def patched_stream(self: Any, conv: Any, prompt: Any, model_name: str) -> Any:
        prev_kv = _read_conv_token_count(conv)
        raw_wfile = self.wfile
        self.wfile = _SSEUsageWfileProxy(
            raw_wfile,
            model_name=model_name,
            conv=conv,
            prev_kv_tokens=prev_kv,
            recorder=recorder,
        )
        try:
            return orig_stream(self, conv, prompt, model_name)
        finally:
            self.wfile = raw_wfile

    def patched_sync(self: Any, conv: Any, prompt: Any, model_name: str) -> Any:
        prev_kv = _read_conv_token_count(conv)
        raw_wfile = self.wfile
        self.wfile = _SyncUsageWfileProxy(
            raw_wfile,
            conv=conv,
            prev_kv_tokens=prev_kv,
            recorder=recorder,
        )
        try:
            return orig_sync(self, conv, prompt, model_name)
        finally:
            self.wfile = raw_wfile

    handler_cls._stream_response = patched_stream
    handler_cls._handle_synchronous = patched_sync
    return orig_stream, orig_sync


_KNOWN_HARMLESS_STDERR_SUBSTRINGS = (
    "loader_icd_scan: Failed loading library associated with ICD JSON",
    "maxDynamicUniformBuffersPerPipelineLayout artificially reduced",
    "maxDynamicStorageBuffersPerPipelineLayout artificially reduced",
)


def _host_lib_dirs() -> tuple[Path, ...]:
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        multiarch = "x86_64-linux-gnu"
    elif machine in ("aarch64", "arm64"):
        multiarch = "aarch64-linux-gnu"
    else:
        multiarch = f"{machine}-linux-gnu"
    return (
        Path(f"/usr/lib/{multiarch}"),
        Path(f"/lib/{multiarch}"),
        Path("/usr/lib64"),
        Path("/usr/lib"),
    )


def discover_valid_vulkan_icds(
    *,
    icd_dirs: tuple[Path, ...] = (Path("/etc/vulkan/icd.d"), Path("/usr/share/vulkan/icd.d")),
    lib_dirs: tuple[Path, ...] | None = None,
) -> list[Path]:
    """Return Vulkan ICD JSON manifests whose library exists for the host architecture."""
    search_libs = _host_lib_dirs() if lib_dirs is None else lib_dirs
    valid: list[Path] = []
    for icd_dir in icd_dirs:
        if not icd_dir.is_dir():
            continue
        for manifest in sorted(icd_dir.glob("*.json")):
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            icd = data.get("ICD") if isinstance(data, dict) else None
            lib_path = icd.get("library_path") if isinstance(icd, dict) else None
            if not isinstance(lib_path, str) or not lib_path:
                continue
            if os.path.isabs(lib_path):
                exists = Path(lib_path).is_file()
            else:
                exists = any((lib_dir / lib_path).is_file() for lib_dir in search_libs)
            if exists:
                valid.append(manifest)
    return valid


def configure_vulkan_icd_env() -> bool:
    """Set VK_ICD_FILENAMES / VK_DRIVER_FILES to valid host ICDs when unset."""
    if os.environ.get("VK_ICD_FILENAMES") or os.environ.get("VK_DRIVER_FILES"):
        return False
    valid = discover_valid_vulkan_icds()
    if not valid:
        return False
    joined = ":".join(str(p) for p in valid)
    os.environ["VK_ICD_FILENAMES"] = joined
    os.environ["VK_DRIVER_FILES"] = joined
    return True


def _is_harmless_litert_stderr_line(line: str) -> bool:
    stripped = line.strip()
    if stripped.startswith("Warning: libvulkan_") and "No such file or directory" in stripped:
        return True
    return any(substr in stripped for substr in _KNOWN_HARMLESS_STDERR_SUBSTRINGS)


@contextmanager
def _filter_known_stderr_warnings() -> Iterator[None]:
    """Filter known harmless Vulkan/Dawn lines from fd 2 during Engine init."""
    try:
        orig_fd = os.dup(2)
    except OSError:
        yield
        return

    read_fd, write_fd = os.pipe()
    stop_event = threading.Event()

    def _pump() -> None:
        buf = b""
        try:
            while True:
                chunk = os.read(read_fd, 4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    decoded = raw_line.decode("utf-8", errors="replace")
                    if not _is_harmless_litert_stderr_line(decoded):
                        os.write(orig_fd, raw_line + b"\n")
            if buf:
                decoded = buf.decode("utf-8", errors="replace")
                if not _is_harmless_litert_stderr_line(decoded):
                    os.write(orig_fd, buf)
        except OSError:
            pass
        finally:
            try:
                os.close(read_fd)
            except OSError:
                pass
            stop_event.set()

    pump_thread = threading.Thread(target=_pump, daemon=True)
    pump_thread.start()
    os.dup2(write_fd, 2)
    os.close(write_fd)
    try:
        yield
    finally:
        try:
            os.dup2(orig_fd, 2)
            pump_thread.join(timeout=1.0)
        finally:
            os.close(orig_fd)


def _has_linux_drm_gpu() -> bool:
    dri = Path("/dev/dri")
    return dri.is_dir() and any(dri.glob("renderD*"))


class _SuppressFalseGpuWarningFilter(logging.Filter):
    """Suppress google-antigravity's Metal/CUDA-only warning when a DRM GPU exists."""

    _PREFIX = "GPU acceleration hardware (Metal or CUDA) was not verified"

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        return not msg.startswith(self._PREFIX)


@contextmanager
def litert_usage_patch(recorder: LiteRTTurnMetricsRecorder | None = None) -> Iterator[bool]:
    """Temporarily patch LiteRT server/engine to enable benchmarking, hide noise, and emit usage."""
    configure_vulkan_icd_env()

    try:
        from google.antigravity.connections.local import litert_server
    except ImportError:
        yield False
        return

    handler_cls = getattr(litert_server, "LiteRTOpenAIHandler", None)
    if handler_cls is None:
        yield False
        return

    originals = wrap_litert_handler_class(handler_cls, recorder=recorder)
    if originals is None:
        yield False
        return

    orig_stream, orig_sync = originals

    # litert_lm.Engine defaults to enable_benchmark=False; without enabling it,
    # conv.get_benchmark_info() returns zeros and no usage stats can be emitted.
    engine_cls = None
    orig_engine_init = None
    orig_engine_enter = None
    try:
        import litert_lm

        candidate_engine = getattr(litert_lm, "Engine", None)
        if candidate_engine is not None and callable(getattr(candidate_engine, "__init__", None)):
            engine_cls = candidate_engine
            orig_engine_init = engine_cls.__init__
            orig_engine_enter = getattr(engine_cls, "__enter__", None)

            def patched_engine_init(self: Any, *args: Any, **kwargs: Any) -> Any:
                kwargs.setdefault("enable_benchmark", True)
                with _filter_known_stderr_warnings():
                    return orig_engine_init(self, *args, **kwargs)

            engine_cls.__init__ = patched_engine_init

            if callable(orig_engine_enter):

                def patched_engine_enter(self: Any) -> Any:
                    with _filter_known_stderr_warnings():
                        return orig_engine_enter(self)

                engine_cls.__enter__ = patched_engine_enter
    except ImportError:
        pass

    gpu_filter: logging.Filter | None = None
    root_logger = logging.getLogger()
    if _has_linux_drm_gpu():
        gpu_filter = _SuppressFalseGpuWarningFilter()
        root_logger.addFilter(gpu_filter)

    try:
        yield True
    finally:
        handler_cls._stream_response = orig_stream
        handler_cls._handle_synchronous = orig_sync
        if engine_cls is not None and orig_engine_init is not None:
            engine_cls.__init__ = orig_engine_init
        if engine_cls is not None and orig_engine_enter is not None:
            engine_cls.__enter__ = orig_engine_enter
        if gpu_filter is not None:
            root_logger.removeFilter(gpu_filter)
