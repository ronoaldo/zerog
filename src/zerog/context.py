"""Workspace instructions, local skills discovery, and session persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

BASE_SYSTEM_INSTRUCTION = (
    "You are zerog, a local coding assistant running via llama.cpp. "
    "When asked who you are, identify yourself as zerog (not as Antigravity). "
    "Be concise, accurate, and verify file paths and command outputs directly."
)
LITERT_BASE_SYSTEM_INSTRUCTION = (
    "You are zerog, a local coding assistant running locally via LiteRT-LM. "
    "When asked who you are, identify yourself as zerog (not as Antigravity). "
    "Be concise, accurate, and verify file paths and command outputs directly."
)

_INSTRUCTION_FILES = ("AGENTS.md", "GEMINI.md")
_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


def default_data_dir() -> Path:
    """Return the XDG-compliant data directory for zerog."""
    env_dir = os.environ.get("ZEROG_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data).expanduser() if xdg_data else Path.home() / ".local" / "share"
    return base / "zerog"


def load_workspace_instructions(workspaces: list[Path], *, backend: str = "openai") -> str:
    """Build system instructions from AGENTS.md / GEMINI.md in the configured workspaces."""
    base_instruction = (
        LITERT_BASE_SYSTEM_INSTRUCTION if backend == "litert" else BASE_SYSTEM_INSTRUCTION
    )
    sections = [base_instruction]
    seen_files: set[Path] = set()

    for ws in workspaces:
        resolved_ws = ws.resolve()
        for filename in _INSTRUCTION_FILES:
            candidate = resolved_ws / filename
            if not candidate.is_file():
                continue
            real_path = candidate.resolve()
            if real_path in seen_files:
                continue
            seen_files.add(real_path)
            content = candidate.read_text(encoding="utf-8", errors="replace").strip()
            if content:
                sections.append(f"## Instructions from {candidate}\n\n{content}")

    return "\n\n".join(sections)


def discover_skills_paths(
    workspaces: list[Path],
    home: Path | None = None,
) -> list[str]:
    """Discover existing Agent Skills directories in workspaces and user home."""
    user_home = (home or Path.home()).resolve()
    candidates: list[Path] = []
    for ws in workspaces:
        resolved_ws = ws.resolve()
        candidates.append(resolved_ws / ".agents" / "skills")
        candidates.append(resolved_ws / ".gemini" / "skills")

    candidates.append(user_home / ".agents" / "skills")
    candidates.append(user_home / ".gemini" / "skills")

    discovered: list[str] = []
    seen: set[Path] = set()
    for path in candidates:
        if path.is_dir():
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                discovered.append(str(resolved))
    return discovered


@dataclass(frozen=True)
class TelemetryRecord:
    """Per-turn token and cache usage telemetry."""

    timestamp: str
    conversation_id: str | None
    model: str
    workspace: str
    duration_s: float
    prompt_tokens: int
    cached_tokens: int
    candidates_tokens: int
    thoughts_tokens: int
    total_tokens: int
    session_total_tokens: int
    backend: str = "openai"
    ctx_size: int | None = None
    status: str = "ok"
    usage_reported: bool = True
    prefill_tps: float | None = None
    decode_tps: float | None = None
    ttft_s: float | None = None
    llm_calls: int | None = None


@dataclass(frozen=True)
class ThreadSummary:
    """Aggregated thread summary combining telemetry, last_sessions, and web metadata."""

    conversation_id: str
    title: str
    custom_title: str | None
    preview: str | None
    workspace: str | None
    model: str | None
    backend: str
    ctx_size: int | None
    turns: int
    reported_turns: int
    duration_s: float
    prompt_tokens: int
    cached_tokens: int
    cache_hit_pct: float
    candidates_tokens: int
    thoughts_tokens: int
    total_tokens: int
    prefill_tps: float | None
    decode_tps: float | None
    wall_tps: float | None
    avg_ttft_s: float | None
    first_timestamp: str | None
    last_timestamp: str | None
    last_status: str | None
    is_last_for_workspace: bool = False


def _compute_record_stats(recs: list[TelemetryRecord]) -> dict[str, object]:
    turns = len(recs)
    duration_s = round(sum(r.duration_s for r in recs), 3)
    prompt_tokens = sum(r.prompt_tokens for r in recs)
    cached_tokens = sum(r.cached_tokens for r in recs)
    candidates_tokens = sum(r.candidates_tokens for r in recs)
    thoughts_tokens = sum(r.thoughts_tokens for r in recs)
    total_tokens = sum(r.total_tokens for r in recs)
    reported_turns = sum(
        1 for r in recs if r.usage_reported and (r.total_tokens > 0 or r.prompt_tokens > 0)
    )
    cache_hit_pct = round((cached_tokens / prompt_tokens) * 100, 1) if prompt_tokens > 0 else 0.0

    prefill_num = 0
    prefill_time = 0.0
    decode_num = 0
    decode_time = 0.0
    ttfts: list[float] = []
    for r in recs:
        if r.prefill_tps and r.prefill_tps > 0 and r.prompt_tokens > r.cached_tokens:
            new_p = r.prompt_tokens - r.cached_tokens
            prefill_num += new_p
            prefill_time += new_p / r.prefill_tps
        if r.decode_tps and r.decode_tps > 0 and r.candidates_tokens > 0:
            decode_num += r.candidates_tokens
            decode_time += r.candidates_tokens / r.decode_tps
        if r.ttft_s and r.ttft_s > 0:
            ttfts.append(r.ttft_s)

    prefill_tps = round(prefill_num / prefill_time, 1) if prefill_time > 0 else None
    decode_tps = round(decode_num / decode_time, 1) if decode_time > 0 else None
    avg_ttft_s = round(sum(ttfts) / len(ttfts), 2) if ttfts else None
    wall_tps = (
        round(candidates_tokens / duration_s, 1)
        if duration_s > 0 and candidates_tokens > 0
        else None
    )
    return {
        "turns": turns,
        "reported_turns": reported_turns,
        "duration_s": duration_s,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cache_hit_pct": cache_hit_pct,
        "candidates_tokens": candidates_tokens,
        "thoughts_tokens": thoughts_tokens,
        "total_tokens": total_tokens,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "wall_tps": wall_tps,
        "avg_ttft_s": avg_ttft_s,
    }


class SessionStore:
    """Tracks SDK save_dir, last conversation_id per workspace, and turn telemetry."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = (data_dir or default_data_dir()).resolve()
        self.save_dir = self.data_dir / "sessions"
        self.index_path = self.data_dir / "last_sessions.json"
        self.telemetry_path = self.data_dir / "telemetry.jsonl"
        self.threads_meta_path = self.data_dir / "threads_meta.json"

    def ensure_dirs(self) -> None:
        """Create session directories if they do not exist."""
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _read_json_dict(self, path: Path) -> dict[str, object]:
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_json_atomic(self, path: Path, payload: dict[str, object]) -> None:
        self.ensure_dirs()
        tmp_path = path.with_suffix(f"{path.suffix}.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_path.replace(path)

    def _read_index(self) -> dict[str, str]:
        raw = self._read_json_dict(self.index_path)
        return {str(k): str(v) for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}

    def get_last_conversation_id(self, workspace: Path) -> str | None:
        """Return the last saved conversation_id for the given workspace."""
        index = self._read_index()
        return index.get(str(workspace.resolve()))

    def set_last_conversation_id(self, workspace: Path, conversation_id: str) -> None:
        """Persist the latest conversation_id for the given workspace."""
        index = self._read_index()
        index[str(workspace.resolve())] = conversation_id
        self._write_json_atomic(self.index_path, dict(index))

    def _read_threads_meta(self) -> dict[str, dict[str, str]]:
        raw = self._read_json_dict(self.threads_meta_path)
        out: dict[str, dict[str, str]] = {}
        for key, value in raw.items():
            if isinstance(key, str) and isinstance(value, dict):
                out[key] = {
                    str(k): str(v)
                    for k, v in value.items()
                    if isinstance(k, str) and v is not None
                }
        return out

    def get_thread_metadata(self, conversation_id: str) -> dict[str, str]:
        """Return stored UI metadata for a single conversation_id."""
        return dict(self._read_threads_meta().get(conversation_id, {}))

    def update_thread_metadata(
        self,
        conversation_id: str,
        *,
        title: str | None = None,
        custom_title: str | None = None,
        clear_custom_title: bool = False,
        preview: str | None = None,
        workspace: str | Path | None = None,
        updated_at: str | None = None,
        preserve_existing_title: bool = False,
    ) -> dict[str, str]:
        """Update and persist lightweight UI metadata for a conversation."""
        all_meta = self._read_threads_meta()
        entry = dict(all_meta.get(conversation_id, {}))
        if title is not None and (not preserve_existing_title or not entry.get("title")):
            cleaned_title = title.strip()
            if cleaned_title:
                entry["title"] = cleaned_title
        if clear_custom_title:
            entry.pop("custom_title", None)
        elif custom_title is not None:
            cleaned_custom = custom_title.strip()
            if cleaned_custom:
                entry["custom_title"] = cleaned_custom
            else:
                entry.pop("custom_title", None)
        if preview is not None:
            entry["preview"] = preview.strip()
        if workspace is not None:
            entry["workspace"] = str(Path(workspace).resolve()) if isinstance(workspace, Path) else str(workspace)
        entry["updated_at"] = updated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        all_meta[conversation_id] = entry
        self._write_json_atomic(self.threads_meta_path, dict(all_meta))
        return dict(entry)

    def _discover_save_dir_ids(self) -> set[str]:
        """Best-effort scan for UUID-named session entries inside SDK save_dir."""
        found: set[str] = set()
        if not self.save_dir.is_dir():
            return found
        try:
            for item in self.save_dir.iterdir():
                name = item.name
                stem = item.stem if item.is_file() else name
                if _UUID_RE.match(name):
                    found.add(name)
                elif _UUID_RE.match(stem):
                    found.add(stem)
        except OSError:
            return found
        return found

    def list_threads(
        self,
        *,
        query: str | None = None,
        workspace: Path | str | None = None,
    ) -> list[ThreadSummary]:
        """List all known threads from telemetry, last_sessions, threads_meta, and save_dir."""
        records = self.load_telemetry()
        grouped: dict[str, list[TelemetryRecord]] = {}
        for rec in records:
            if rec.conversation_id:
                grouped.setdefault(rec.conversation_id, []).append(rec)

        last_index = self._read_index()
        last_ws_by_id: dict[str, str] = {}
        last_ids: set[str] = set()
        for ws_str, conv_id in last_index.items():
            if conv_id:
                last_ids.add(conv_id)
                last_ws_by_id[conv_id] = ws_str

        meta_map = self._read_threads_meta()
        save_dir_ids = self._discover_save_dir_ids()

        all_ids = set(grouped) | last_ids | set(meta_map) | save_dir_ids
        needle = query.strip().lower() if query and query.strip() else None
        ws_filter = str(Path(workspace).resolve()) if workspace else None

        summaries: list[ThreadSummary] = []
        for conv_id in all_ids:
            recs = sorted(grouped.get(conv_id, []), key=lambda r: r.timestamp)
            meta = meta_map.get(conv_id, {})
            stats = _compute_record_stats(recs)

            thread_ws: str | None = None
            model: str | None = None
            backend = "openai"
            ctx_size: int | None = None
            first_ts: str | None = None
            last_ts: str | None = None
            last_status: str | None = None

            if recs:
                first_ts = recs[0].timestamp
                last_rec = recs[-1]
                last_ts = last_rec.timestamp
                last_status = last_rec.status
                thread_ws = last_rec.workspace
                backend = last_rec.backend
                model = _display_telemetry_model(last_rec.backend, last_rec.model)
                ctx_size = last_rec.ctx_size
            else:
                thread_ws = meta.get("workspace") or last_ws_by_id.get(conv_id)

            if meta.get("updated_at") and (last_ts is None or meta["updated_at"] > last_ts):
                last_ts = meta["updated_at"]

            if ws_filter and thread_ws:
                try:
                    if str(Path(thread_ws).resolve()) != ws_filter:
                        continue
                except OSError:
                    if thread_ws != ws_filter:
                        continue
            elif ws_filter and not thread_ws:
                continue

            custom_title = meta.get("custom_title") or None
            auto_title = meta.get("title") or None
            display_title = custom_title or auto_title or conv_id[:8]
            preview = meta.get("preview") or None

            if needle:
                haystack = " ".join(
                    part
                    for part in (display_title, auto_title or "", custom_title or "", preview or "", conv_id, model or "", thread_ws or "")
                    if part
                ).lower()
                if needle not in haystack:
                    continue

            summaries.append(
                ThreadSummary(
                    conversation_id=conv_id,
                    title=display_title,
                    custom_title=custom_title,
                    preview=preview,
                    workspace=thread_ws,
                    model=model,
                    backend=backend,
                    ctx_size=ctx_size,
                    turns=int(stats["turns"]),
                    reported_turns=int(stats["reported_turns"]),
                    duration_s=float(stats["duration_s"]),
                    prompt_tokens=int(stats["prompt_tokens"]),
                    cached_tokens=int(stats["cached_tokens"]),
                    cache_hit_pct=float(stats["cache_hit_pct"]),
                    candidates_tokens=int(stats["candidates_tokens"]),
                    thoughts_tokens=int(stats["thoughts_tokens"]),
                    total_tokens=int(stats["total_tokens"]),
                    prefill_tps=stats["prefill_tps"],  # type: ignore[arg-type]
                    decode_tps=stats["decode_tps"],  # type: ignore[arg-type]
                    wall_tps=stats["wall_tps"],  # type: ignore[arg-type]
                    avg_ttft_s=stats["avg_ttft_s"],  # type: ignore[arg-type]
                    first_timestamp=first_ts,
                    last_timestamp=last_ts,
                    last_status=last_status,
                    is_last_for_workspace=conv_id in last_ids,
                )
            )

        summaries.sort(key=lambda s: (s.last_timestamp or "", s.conversation_id), reverse=True)
        return summaries

    def append_telemetry(
        self,
        *,
        conversation_id: str | None,
        model: str,
        workspace: Path,
        duration_s: float,
        prompt_tokens: int,
        cached_tokens: int,
        candidates_tokens: int,
        thoughts_tokens: int,
        total_tokens: int,
        session_total_tokens: int,
        backend: str = "openai",
        ctx_size: int | None = None,
        status: str = "ok",
        usage_reported: bool = True,
        prefill_tps: float | None = None,
        decode_tps: float | None = None,
        ttft_s: float | None = None,
        llm_calls: int | None = None,
    ) -> TelemetryRecord:
        """Append a turn telemetry record as a JSON line in telemetry.jsonl."""
        self.ensure_dirs()
        record = TelemetryRecord(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            conversation_id=conversation_id,
            model=model,
            workspace=str(workspace.resolve()),
            duration_s=round(duration_s, 3),
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            candidates_tokens=candidates_tokens,
            thoughts_tokens=thoughts_tokens,
            total_tokens=total_tokens,
            session_total_tokens=session_total_tokens,
            backend=backend,
            ctx_size=ctx_size,
            status=status,
            usage_reported=usage_reported,
            prefill_tps=prefill_tps,
            decode_tps=decode_tps,
            ttft_s=ttft_s,
            llm_calls=llm_calls,
        )
        with self.telemetry_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        return record

    def load_telemetry(self, *, conversation_id: str | None = None) -> list[TelemetryRecord]:
        """Load telemetry records from telemetry.jsonl, tolerating legacy or malformed lines."""
        if not self.telemetry_path.is_file():
            return []
        records: list[TelemetryRecord] = []
        valid_fields = set(TelemetryRecord.__dataclass_fields__)
        try:
            raw_lines = self.telemetry_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        for line in raw_lines:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            if conversation_id is not None and data.get("conversation_id") != conversation_id:
                continue
            filtered = {k: v for k, v in data.items() if k in valid_fields}
            if "backend" not in filtered and str(filtered.get("model", "")).lower().endswith(".litertlm"):
                filtered["backend"] = "litert"
            try:
                records.append(TelemetryRecord(**filtered))
            except TypeError:
                continue
        return records


def _display_telemetry_model(backend: str, model: str) -> str:
    if backend == "litert":
        from zerog.models import litert_model_alias

        return litert_model_alias(Path(model).expanduser())
    return model


def aggregate_telemetry(
    records: list[TelemetryRecord],
    *,
    backend: str | None = None,
    model_filter: str | None = None,
) -> list[dict[str, object]]:
    """Aggregate telemetry records grouped by (backend, display_model)."""
    grouped: dict[tuple[str, str], list[TelemetryRecord]] = {}
    needle = model_filter.lower() if model_filter else None

    for rec in records:
        if backend and rec.backend != backend:
            continue
        display_model = _display_telemetry_model(rec.backend, rec.model)
        if needle and needle not in display_model.lower() and needle not in rec.model.lower():
            continue
        grouped.setdefault((rec.backend, display_model), []).append(rec)

    summaries: list[dict[str, object]] = []
    for (rec_backend, display_model), recs in sorted(grouped.items()):
        stats = _compute_record_stats(recs)
        summaries.append(
            {
                "backend": rec_backend,
                "model": display_model,
                **stats,
            }
        )
    return summaries


def format_telemetry_summary(
    records: list[TelemetryRecord],
    *,
    backend: str | None = None,
    model_filter: str | None = None,
) -> list[str]:
    """Format aggregated telemetry records into human-readable comparison lines."""
    summaries = aggregate_telemetry(records, backend=backend, model_filter=model_filter)
    if not summaries:
        return ["Historical summary: (no matching telemetry records)"]

    lines = ["Historical summary (by backend / model):"]
    for s in summaries:
        parts = [
            f"{s['turns']} turn(s) ({s['reported_turns']} w/ usage)",
            f"{s['duration_s']:.1f}s",
            f"prompt={s['prompt_tokens']:,} (hit {s['cache_hit_pct']:.1f}%)",
            f"out={s['candidates_tokens']:,}",
        ]
        if s["prefill_tps"] is not None:
            parts.append(f"prefill={s['prefill_tps']:.1f} tok/s")
        if s["decode_tps"] is not None:
            parts.append(f"decode={s['decode_tps']:.1f} tok/s")
        elif s["wall_tps"] is not None:
            parts.append(f"~{s['wall_tps']:.1f} tok/s wall")
        if s["avg_ttft_s"] is not None:
            parts.append(f"TTFT={s['avg_ttft_s']:.2f}s")
        lines.append(f"  - [{s['backend']}] {s['model']}: {', '.join(parts)}")
    return lines
