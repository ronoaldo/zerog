"""Model discovery and resolution for llama.cpp OpenAI-compatible server."""

from __future__ import annotations

import configparser
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "http://127.0.0.1:1234/v1"
DEFAULT_MODEL_ALIAS = "google-gemma-4-26b-a4b"
DEFAULT_CTX_SIZE = 102400
DEFAULT_LITERT_MODEL = "~/.litert-lm/models/gemma4-26b/model.litertlm"
DEFAULT_LITERT_MODELS_DIR = "~/.litert-lm/models"
DEFAULT_LITERT_CTX_SIZE = 65536
DEFAULT_LITERT_COMPACTION_THRESHOLD = 40960

_CTX_SIZE_RE = re.compile(r"(?:--ctx-size(?:=|\s+)|(?:^|\s)-c\s+)(\d+)")


class ServerConnectionError(RuntimeError):
    """Raised when the local llama.cpp server cannot be reached."""


def normalize_server_root(base_url: str) -> str:
    """Strip trailing slashes and optional /v1 suffix to get server root URL."""
    stripped = base_url.strip().rstrip("/")
    if stripped.endswith("/v1"):
        return stripped[:-3]
    return stripped


def normalize_openai_base_url(base_url: str) -> str:
    """Ensure an OpenAI-compatible base URL ends with /v1."""
    stripped = base_url.strip().rstrip("/")
    if not stripped:
        return DEFAULT_BASE_URL
    if stripped.endswith("/v1"):
        return stripped
    return f"{stripped}/v1"


@dataclass(frozen=True)
class IniModelSpec:
    """Model entry parsed from models.ini."""

    section: str
    alias: str | None
    ctx_size: int
    hf: str | None = None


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


@dataclass(frozen=True)
class ModelCatalogEntry:
    """Unified model entry across OpenAI server, models.ini, and LiteRT local files."""

    id: str
    status: str
    ctx_size: int | None = None
    alias_or_section: str | None = None
    size_bytes: int | None = None
    active: bool = False
    is_default: bool = False


@dataclass(frozen=True)
class ModelCatalog:
    """Resolved model listing for a given backend."""

    backend: str
    source_label: str
    entries: tuple[ModelCatalogEntry, ...]
    server_reachable: bool = True
    error: str | None = None
    ini_path: Path | None = None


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
        hf = data.get("hf")
        specs.append(IniModelSpec(section=section, alias=alias, ctx_size=ctx_size, hf=hf))
    return specs


def _extract_server_ctx_size(item: dict[str, Any], status_obj: dict[str, Any]) -> int | None:
    """Extract ctx_size from llama.cpp status.args or common OpenAI-compatible fields."""
    args_str = " ".join(str(a) for a in (status_obj.get("args") or []))
    match = _CTX_SIZE_RE.search(args_str)
    if match:
        return int(match.group(1))

    for key in ("context_length", "ctx_size", "max_context_length", "n_ctx"):
        val = item.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val

    meta = item.get("meta")
    if isinstance(meta, dict):
        for key in ("n_ctx_train", "n_ctx", "context_length"):
            val = meta.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
    return None


def fetch_server_models(base_url: str, timeout: float = 3.0) -> list[ServerModel]:
    """Fetch available models from OpenAI-compatible GET /v1/models."""
    url = f"{normalize_openai_base_url(base_url)}/models"
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise ServerConnectionError(f"Could not reach llama.cpp server at {url}: {exc}") from exc

    models: list[ServerModel] = []
    for item in payload.get("data", []):
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if not model_id:
            continue
        status_obj = item.get("status") if isinstance(item.get("status"), dict) else {}
        status = str(status_obj.get("value", "available" if not status_obj else "unknown"))
        ctx_size = _extract_server_ctx_size(item, status_obj)
        models.append(ServerModel(id=str(model_id), status=status, ctx_size=ctx_size))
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
        # Fallback when server is offline: prefer alias when user passed a section name,
        # otherwise keep what the user requested (never invert alias -> section).
        preferred = effective_request
        req_lower = effective_request.lower()
        for spec in ini_specs:
            if spec.section.lower() == req_lower and spec.alias:
                preferred = spec.alias
                break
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


def _format_size(num_bytes: int | None) -> str | None:
    if num_bytes is None or num_bytes < 0:
        return None
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.2f} GiB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / (1024**2):.1f} MiB"
    return f"{num_bytes} B"


def _paths_match(a: str, b: Path) -> bool:
    try:
        return Path(a).expanduser().resolve() == b.resolve()
    except OSError:
        return False


def litert_model_alias(path: Path, *, models_dir: Path | None = None) -> str:
    """Derive the short alias for a local .litertlm model file."""
    search_root = (models_dir or Path(DEFAULT_LITERT_MODELS_DIR)).expanduser()
    try:
        rel = path.relative_to(search_root)
    except ValueError:
        try:
            rel = path.resolve().relative_to(search_root.resolve())
        except (ValueError, OSError):
            rel = None

    if rel is not None:
        if path.name.lower() == "model.litertlm" and len(rel.parts) >= 2:
            return "/".join(rel.parts[:-1])
        return str(rel.with_suffix(""))

    if path.name.lower() == "model.litertlm" and path.parent.name:
        return path.parent.name
    return path.stem


def resolve_litert_model(
    requested: str,
    *,
    models_dir: Path | None = None,
) -> ResolvedModel:
    """Resolve a LiteRT model from an explicit path or short name in ~/.litert-lm/models."""
    cleaned = requested.strip()
    search_root = (models_dir or Path(DEFAULT_LITERT_MODELS_DIR)).expanduser()

    explicit = Path(cleaned).expanduser()
    if explicit.is_file():
        return ResolvedModel(
            model_id=str(explicit),
            source="litert",
            ctx_size=DEFAULT_LITERT_CTX_SIZE,
            server_reachable=True,
        )

    # Check direct alias paths inside ~/.litert-lm/models
    direct_candidates = (
        search_root / cleaned / "model.litertlm",
        search_root / f"{cleaned}.litertlm",
        search_root / cleaned,
    )
    for candidate in direct_candidates:
        if candidate.is_file() and candidate.suffix.lower() == ".litertlm":
            return ResolvedModel(
                model_id=str(candidate),
                source="litert",
                ctx_size=DEFAULT_LITERT_CTX_SIZE,
                server_reachable=True,
            )

    # Case-insensitive fallback across discovered local models
    req_low = cleaned.lower()
    for candidate in discover_litert_models(models_dir=search_root):
        alias = litert_model_alias(candidate, models_dir=search_root)
        if alias.lower() == req_low or candidate.stem.lower() == req_low:
            return ResolvedModel(
                model_id=str(candidate),
                source="litert",
                ctx_size=DEFAULT_LITERT_CTX_SIZE,
                server_reachable=True,
            )

    return ResolvedModel(
        model_id=cleaned,
        source="litert",
        ctx_size=DEFAULT_LITERT_CTX_SIZE,
        server_reachable=True,
    )


def discover_litert_models(
    configured_model: str | None = None,
    *,
    models_dir: Path | None = None,
) -> list[Path]:
    """Discover local .litertlm model files under ~/.litert-lm/models."""
    search_root = (models_dir or Path(DEFAULT_LITERT_MODELS_DIR)).expanduser()
    found: list[Path] = []
    seen: set[Path] = set()

    if search_root.is_dir():
        for candidate in sorted(search_root.rglob("*.litertlm")):
            if not candidate.is_file():
                continue
            try:
                resolved = candidate.resolve()
            except OSError:
                resolved = candidate
            if resolved not in seen:
                seen.add(resolved)
                found.append(candidate)

    if configured_model:
        cfg_path = Path(configured_model).expanduser()
        if cfg_path.is_file():
            try:
                resolved_cfg = cfg_path.resolve()
            except OSError:
                resolved_cfg = cfg_path
            if resolved_cfg not in seen:
                found.insert(0, cfg_path)
    return found


def _build_litert_catalog(
    *,
    active_model: str | None,
    default_model: str | None,
    models_dir: Path | None,
    litert_backend: str,
) -> ModelCatalog:
    search_root = (models_dir or Path(DEFAULT_LITERT_MODELS_DIR)).expanduser()
    raw_target = active_model or default_model or DEFAULT_LITERT_MODEL
    resolved_active = (
        resolve_litert_model(active_model, models_dir=search_root).model_id
        if active_model
        else None
    )
    resolved_default = (
        resolve_litert_model(default_model, models_dir=search_root).model_id
        if default_model
        else None
    )
    target = resolved_active or resolved_default or raw_target
    discovered = discover_litert_models(target, models_dir=search_root)
    entries: list[ModelCatalogEntry] = []
    seen_target = False

    def _display_path(p: Path) -> str:
        home = Path.home()
        for cand, base in ((p, home), (p.resolve(), home.resolve())):
            try:
                return f"~/{cand.relative_to(base)}"
            except ValueError:
                continue
        return str(p)

    for path in discovered:
        is_active = bool(resolved_active) and _paths_match(resolved_active, path)
        is_default = bool(resolved_default) and _paths_match(resolved_default, path)
        if _paths_match(target, path):
            seen_target = True
        try:
            size_bytes: int | None = path.stat().st_size
        except OSError:
            size_bytes = None
        alias = litert_model_alias(path, models_dir=search_root)
        entries.append(
            ModelCatalogEntry(
                id=alias,
                status="local",
                ctx_size=DEFAULT_LITERT_CTX_SIZE,
                alias_or_section=_display_path(path),
                size_bytes=size_bytes,
                active=is_active,
                is_default=is_default,
            )
        )

    if target and not seen_target:
        cfg_path = Path(target).expanduser()
        entries.insert(
            0,
            ModelCatalogEntry(
                id=raw_target,
                status="missing" if not cfg_path.is_file() else "local",
                ctx_size=DEFAULT_LITERT_CTX_SIZE,
                alias_or_section=None if raw_target == target else target,
                active=bool(active_model),
                is_default=bool(default_model),
            ),
        )

    return ModelCatalog(
        backend="litert",
        source_label=f"litert ({litert_backend})",
        entries=tuple(entries),
        server_reachable=True,
    )


def collect_model_catalog(
    *,
    backend: str = "openai",
    base_url: str = DEFAULT_BASE_URL,
    models_ini_path: Path | None = None,
    active_model: str | None = None,
    default_model: str | None = None,
    litert_backend: str = "gpu",
    litert_models_dir: Path | None = None,
) -> ModelCatalog:
    """Collect a unified model catalog for openai or litert backends."""
    if backend == "litert":
        return _build_litert_catalog(
            active_model=active_model,
            default_model=default_model,
            models_dir=litert_models_dir,
            litert_backend=litert_backend,
        )

    normalized_url = normalize_openai_base_url(base_url)
    ini_specs = parse_models_ini(models_ini_path) if models_ini_path else []
    alias_by_section = {s.section.lower(): s.alias for s in ini_specs if s.alias}
    section_by_alias = {s.alias.lower(): s.section for s in ini_specs if s.alias}
    ctx_by_id: dict[str, int] = {}
    for s in ini_specs:
        ctx_by_id[s.section.lower()] = s.ctx_size
        if s.alias:
            ctx_by_id[s.alias.lower()] = s.ctx_size

    def _matches(entry_id: str, target: str | None) -> bool:
        if not target:
            return False
        t_low = target.lower()
        e_low = entry_id.lower()
        if e_low == t_low:
            return True
        alt = alias_by_section.get(e_low) or section_by_alias.get(e_low)
        return bool(alt and alt.lower() == t_low)

    try:
        server_models = fetch_server_models(normalized_url)
    except ServerConnectionError as exc:
        entries = tuple(
            ModelCatalogEntry(
                id=spec.section,
                status="configured",
                ctx_size=spec.ctx_size,
                alias_or_section=spec.alias,
                active=_matches(spec.section, active_model),
                is_default=_matches(spec.section, default_model),
            )
            for spec in ini_specs
        )
        return ModelCatalog(
            backend="openai",
            source_label=normalized_url,
            entries=entries,
            server_reachable=False,
            error=str(exc),
            ini_path=models_ini_path,
        )

    entries_list: list[ModelCatalogEntry] = []
    seen_ids: set[str] = set()
    for m in server_models:
        m_low = m.id.lower()
        seen_ids.add(m_low)
        alt = alias_by_section.get(m_low) or section_by_alias.get(m_low)
        if alt:
            seen_ids.add(alt.lower())
        entries_list.append(
            ModelCatalogEntry(
                id=m.id,
                status=m.status,
                ctx_size=m.ctx_size or ctx_by_id.get(m_low),
                alias_or_section=alt,
                active=_matches(m.id, active_model),
                is_default=_matches(m.id, default_model),
            )
        )

    for spec in ini_specs:
        keys = {spec.section.lower()}
        if spec.alias:
            keys.add(spec.alias.lower())
        if keys & seen_ids:
            continue
        entries_list.append(
            ModelCatalogEntry(
                id=spec.section,
                status="ini-only",
                ctx_size=spec.ctx_size,
                alias_or_section=spec.alias,
                active=_matches(spec.section, active_model),
                is_default=_matches(spec.section, default_model),
            )
        )

    return ModelCatalog(
        backend="openai",
        source_label=normalized_url,
        entries=tuple(entries_list),
        server_reachable=True,
        ini_path=models_ini_path,
    )


def format_model_catalog(catalog: ModelCatalog, *, active_model: str | None = None) -> str:
    """Format a ModelCatalog for CLI (`zerog models`) and REPL (`/models`, `/model`)."""
    lines: list[str] = []
    if active_model:
        lines.append(f"Active model: {active_model} ({catalog.source_label})")

    if catalog.backend == "litert":
        if not active_model:
            lines.append(f"Local LiteRT models ({catalog.source_label}):")
    elif not catalog.server_reachable:
        header = f"Server offline ({catalog.error or catalog.source_label})"
        lines.append(header)
        if catalog.ini_path and catalog.entries:
            lines.append(f"Models defined in {catalog.ini_path}:")
    else:
        if not active_model:
            lines.append(f"Models on {catalog.source_label}:")

    if not catalog.entries:
        lines.append("  (no models found)")
        return "\n".join(lines)

    for entry in catalog.entries:
        marker = "*" if (entry.active or entry.status == "loaded") else "-"
        meta_parts: list[str] = [entry.status]
        if entry.ctx_size:
            meta_parts.append(f"ctx={entry.ctx_size:,}")
        size_str = _format_size(entry.size_bytes)
        if size_str:
            meta_parts.append(size_str)
        if entry.active:
            meta_parts.append("active")
        if entry.is_default:
            meta_parts.append("default")
        extra = f" <-> {entry.alias_or_section}" if entry.alias_or_section else ""
        lines.append(f"  {marker} {entry.id} [{', '.join(meta_parts)}]{extra}")

    return "\n".join(lines)
