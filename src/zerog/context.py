"""Workspace instructions, local skills discovery, and session persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path

BASE_SYSTEM_INSTRUCTION = (
    "You are zerog, a local coding assistant running via llama.cpp. "
    "Be concise, accurate, and verify file paths and command outputs directly."
)

_INSTRUCTION_FILES = ("AGENTS.md", "GEMINI.md")


def default_data_dir() -> Path:
    """Return the XDG-compliant data directory for zerog."""
    env_dir = os.environ.get("ZEROG_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data).expanduser() if xdg_data else Path.home() / ".local" / "share"
    return base / "zerog"


def load_workspace_instructions(workspaces: list[Path]) -> str:
    """Build system instructions from AGENTS.md / GEMINI.md in the configured workspaces."""
    sections = [BASE_SYSTEM_INSTRUCTION]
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


class SessionStore:
    """Tracks SDK save_dir, last conversation_id per workspace, and turn telemetry."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = (data_dir or default_data_dir()).resolve()
        self.save_dir = self.data_dir / "sessions"
        self.index_path = self.data_dir / "last_sessions.json"
        self.telemetry_path = self.data_dir / "telemetry.jsonl"

    def ensure_dirs(self) -> None:
        """Create session directories if they do not exist."""
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _read_index(self) -> dict[str, str]:
        if not self.index_path.is_file():
            return {}
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def get_last_conversation_id(self, workspace: Path) -> str | None:
        """Return the last saved conversation_id for the given workspace."""
        index = self._read_index()
        return index.get(str(workspace.resolve()))

    def set_last_conversation_id(self, workspace: Path, conversation_id: str) -> None:
        """Persist the latest conversation_id for the given workspace."""
        self.ensure_dirs()
        index = self._read_index()
        index[str(workspace.resolve())] = conversation_id
        self.index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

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
        )
        with self.telemetry_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        return record
