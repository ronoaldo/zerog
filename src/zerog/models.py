"""Model discovery and resolution for llama.cpp OpenAI-compatible server."""

from __future__ import annotations

import configparser
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "http://127.0.0.1:1234/v1"
DEFAULT_MODEL_ALIAS = "google-gemma-4-26b-a4b"
DEFAULT_CTX_SIZE = 102400

_CTX_SIZE_RE = re.compile(r"--ctx-size\s+(\d+)")


class ServerConnectionError(RuntimeError):
    """Raised when the local llama.cpp server cannot be reached."""


@dataclass(frozen=True)
class IniModelSpec:
    """Model entry parsed from models.ini."""

    section: str
    alias: str | None
    ctx_size: int


@dataclass(frozen=True)
class ServerModel:
    """Model entry returned by GET /v1/models."""

    id: str
    status: str
    ctx_size: int | None = None


@dataclass(frozen=True)
class ResolvedModel:
    """Final resolved model target and metadata."""

    model_id: str
    source: str
    ctx_size: int
    server_reachable: bool


def find_llama_backend_dir(cwd: Path | None = None) -> Path | None:
    """Locate the backends/llama-cpp directory from cwd/parents or repo root."""
    search_start = (cwd or Path.cwd()).resolve()
    for directory in (search_start, *search_start.parents):
        candidate = directory / "backends" / "llama-cpp"
        if (candidate / "llama-launcher").is_file():
            return candidate

    repo_candidate = Path(__file__).resolve().parents[2] / "backends" / "llama-cpp"
    if (repo_candidate / "llama-launcher").is_file():
        return repo_candidate
    return None


def find_models_ini(explicit_path: Path | None = None, cwd: Path | None = None) -> Path | None:
    """Locate models.ini from explicit path, ZEROG_MODELS_INI, cwd/parents, XDG config, or repo."""
    if explicit_path is not None:
        return explicit_path if explicit_path.is_file() else None

    env_ini = os.environ.get("ZEROG_MODELS_INI")
    if env_ini:
        candidate = Path(env_ini).expanduser()
        if candidate.is_file():
            return candidate

    search_start = (cwd or Path.cwd()).resolve()
    for directory in (search_start, *search_start.parents):
        for rel in (Path("models.ini"), Path("backends") / "llama-cpp" / "models.ini"):
            candidate = directory / rel
            if candidate.is_file():
                return candidate

    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    cfg_base = Path(xdg_cfg).expanduser() if xdg_cfg else Path.home() / ".config"
    user_ini = cfg_base / "zerog" / "models.ini"
    if user_ini.is_file():
        return user_ini

    repo_candidate = Path(__file__).resolve().parents[2] / "backends" / "llama-cpp" / "models.ini"
    if repo_candidate.is_file():
        return repo_candidate
    return None


def parse_models_ini(path: Path) -> list[IniModelSpec]:
    """Parse models.ini sections, aliases, and ctx-size values."""
    parser = configparser.ConfigParser(default_section="*", interpolation=None)
    parser.read(path, encoding="utf-8")

    default_ctx = DEFAULT_CTX_SIZE
    if "*" in parser and "ctx-size" in parser["*"]:
        try:
            default_ctx = int(parser["*"]["ctx-size"])
        except ValueError:
            pass

    specs: list[IniModelSpec] = []
    for section in parser.sections():
        data = parser[section]
        alias = data.get("alias")
        ctx_size = default_ctx
        if "ctx-size" in data:
            try:
                ctx_size = int(data["ctx-size"])
            except ValueError:
                pass
        specs.append(IniModelSpec(section=section, alias=alias, ctx_size=ctx_size))
    return specs


def fetch_server_models(base_url: str, timeout: float = 3.0) -> list[ServerModel]:
    """Fetch available models from llama-server GET /v1/models."""
    url = f"{base_url.rstrip('/')}/models"
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise ServerConnectionError(f"Could not reach llama.cpp server at {url}: {exc}") from exc

    models: list[ServerModel] = []
    for item in payload.get("data", []):
        model_id = item.get("id")
        if not model_id:
            continue
        status_obj = item.get("status") or {}
        status = status_obj.get("value", "unknown")
        args_str = " ".join(status_obj.get("args") or [])
        match = _CTX_SIZE_RE.search(args_str)
        ctx_size = int(match.group(1)) if match else None
        models.append(ServerModel(id=model_id, status=status, ctx_size=ctx_size))
    return models


def _match_server_model(candidates: list[str], server_models: list[ServerModel]) -> ServerModel | None:
    """Find first matching ServerModel by exact or case-insensitive ID."""
    by_exact = {m.id: m for m in server_models}
    for candidate in candidates:
        if candidate in by_exact:
            return by_exact[candidate]

    by_lower = {m.id.lower(): m for m in server_models}
    for candidate in candidates:
        matched = by_lower.get(candidate.lower())
        if matched is not None:
            return matched
    return None


def _candidates_for_request(requested: str, ini_specs: list[IniModelSpec]) -> tuple[list[str], int]:
    """Expand requested name using models.ini section<->alias pairs."""
    req_lower = requested.lower()
    for spec in ini_specs:
        if spec.section.lower() == req_lower or (spec.alias and spec.alias.lower() == req_lower):
            candidates = [requested]
            if spec.alias and spec.alias not in candidates:
                candidates.append(spec.alias)
            if spec.section not in candidates:
                candidates.append(spec.section)
            return candidates, spec.ctx_size
    return [requested], DEFAULT_CTX_SIZE


def resolve_model(
    requested: str | None,
    base_url: str,
    models_ini_path: Path | None = None,
) -> ResolvedModel:
    """Resolve model ID from CLI flag, ZEROG_MODEL, loaded server model, or default alias."""
    ini_specs = parse_models_ini(models_ini_path) if models_ini_path else []

    server_models: list[ServerModel] = []
    server_reachable = True
    try:
        server_models = fetch_server_models(base_url)
    except ServerConnectionError:
        server_reachable = False

    effective_request = requested or os.environ.get("ZEROG_MODEL")
    if effective_request:
        candidates, ini_ctx = _candidates_for_request(effective_request, ini_specs)
        matched = _match_server_model(candidates, server_models)
        if matched is not None:
            return ResolvedModel(
                model_id=matched.id,
                source="server",
                ctx_size=matched.ctx_size or ini_ctx,
                server_reachable=server_reachable,
            )
        # Fallback to alias/requested when server is offline or model id is passed raw
        preferred = candidates[1] if len(candidates) > 1 and not requested else candidates[0]
        if len(candidates) > 1 and effective_request.lower() != candidates[1].lower():
            # If user passed section name and server is offline, prefer alias if available
            preferred = candidates[1]
        return ResolvedModel(
            model_id=preferred,
            source="requested",
            ctx_size=ini_ctx,
            server_reachable=server_reachable,
        )

    for model in server_models:
        if model.status == "loaded":
            _, ini_ctx = _candidates_for_request(model.id, ini_specs)
            return ResolvedModel(
                model_id=model.id,
                source="loaded",
                ctx_size=model.ctx_size or ini_ctx,
                server_reachable=True,
            )

    candidates, ini_ctx = _candidates_for_request(DEFAULT_MODEL_ALIAS, ini_specs)
    matched = _match_server_model(candidates, server_models)
    if matched is not None:
        return ResolvedModel(
            model_id=matched.id,
            source="default",
            ctx_size=matched.ctx_size or ini_ctx,
            server_reachable=True,
        )

    return ResolvedModel(
        model_id=DEFAULT_MODEL_ALIAS,
        source="default",
        ctx_size=ini_ctx,
        server_reachable=server_reachable,
    )
