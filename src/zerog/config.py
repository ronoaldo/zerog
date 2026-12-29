"""XDG-aware TOML configuration loader and precedence helpers for zerog."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import os
from pathlib import Path
import stat
import tomllib
from typing import Any, TypeVar

_T = TypeVar("_T")

DEFAULT_IMAGE_PRESET = "qwen-image-2.1"
DEFAULT_MESH3D_PRESET = "trellis2-balanced"
DEFAULT_AUDIO_PRESET = "voxcpm2"
DEFAULT_MEDIA_OUTPUT_DIR = "assets/generated"

_STARTER_CONFIG_TEMPLATE = """\
# zerog configuration file
# Precedence: CLI flags > environment variables > config.toml > defaults
# Keep file permissions restricted (chmod 600) when storing API keys or tokens.

[defaults]
# model = "google-gemma-4-26b-a4b"
# backend = "openai"          # "openai" or "litert"
# base_url = "http://127.0.0.1:1234/v1"
# litert_model = "~/.litert-lm/models/gemma4-26b/model.litertlm"
# hf_home = ""                # Hugging Face cache/models root (HF_HOME)
# models_home = "/path/to/zerog-models" # Local media models root (ZEROG_MODELS_HOME)

[search]
# provider = "auto"           # "auto", "brave", "exa", "tavily", "searxng", "none"
# brave_api_key = ""
# exa_api_key = ""
# tavily_api_key = ""
# searxng_url = "http://127.0.0.1:8080"

[tokens]
# hf_token = ""               # Hugging Face token (HF_TOKEN) for model downloads
# github_token = ""           # GitHub token (GITHUB_TOKEN) for release API queries

[image]
# enabled = true
# preset = "qwen-image-2.1"   # "qwen-image-2.1", "qwen-image-2.1-edit", "z-image-turbo", "flux-schnell"
# output_dir = "assets/generated"
# auto_unload_llm = true
# binary = ""

[mesh3d]
# enabled = true
# preset = "trellis2-balanced" # "trellis2-fast", "trellis2-balanced", "trellis2-hq"
# output_dir = "assets/generated"
# auto_unload_llm = true
# binary = ""

[audio]
# enabled = true
# preset = "voxcpm2"          # "voxcpm2", "voxcpm2-q8", "voxcpm2-f16"
# steps = 10                  # optional inference step override
# cfg = 2.0                   # optional guidance scale override
# output_dir = "assets/generated"
# auto_unload_llm = true
# binary = ""
"""


@dataclass(frozen=True)
class SearchConfig:
    """Web search provider and API credential defaults from config.toml."""

    provider: str | None = None
    brave_api_key: str | None = None
    exa_api_key: str | None = None
    tavily_api_key: str | None = None
    searxng_url: str | None = None


@dataclass(frozen=True)
class TokensConfig:
    """Authentication tokens forwarded to backend installers/launchers when unset in env."""

    hf_token: str | None = None
    github_token: str | None = None


@dataclass(frozen=True)
class DefaultsConfig:
    """Default CLI model and backend settings."""

    model: str | None = None
    backend: str | None = None
    base_url: str | None = None
    litert_model: str | None = None
    hf_home: str | None = None
    models_home: str | None = None


@dataclass(frozen=True)
class ImageBackendConfig:
    """On-demand image generation backend settings."""

    enabled: bool = True
    preset: str = DEFAULT_IMAGE_PRESET
    output_dir: str = DEFAULT_MEDIA_OUTPUT_DIR
    auto_unload_llm: bool = True
    binary: str | None = None


@dataclass(frozen=True)
class Mesh3DBackendConfig:
    """On-demand 3D mesh generation backend settings."""

    enabled: bool = True
    preset: str = DEFAULT_MESH3D_PRESET
    output_dir: str = DEFAULT_MEDIA_OUTPUT_DIR
    auto_unload_llm: bool = True
    binary: str | None = None


@dataclass(frozen=True)
class AudioConfig:
    """On-demand audio/TTS generation backend settings."""

    enabled: bool = True
    preset: str = DEFAULT_AUDIO_PRESET
    steps: int | None = None
    cfg: float | None = None
    auto_unload_llm: bool = True
    binary: str | None = None
    output_dir: str | None = None


@dataclass(frozen=True)
class ZerogConfig:
    """Loaded zerog configuration along with path metadata and permission warnings."""

    path: Path
    exists: bool = False
    search: SearchConfig = field(default_factory=SearchConfig)
    tokens: TokensConfig = field(default_factory=TokensConfig)
    defaults: DefaultsConfig = field(default_factory=DefaultsConfig)
    image: ImageBackendConfig = field(default_factory=ImageBackendConfig)
    mesh3d: Mesh3DBackendConfig = field(default_factory=Mesh3DBackendConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    warnings: tuple[str, ...] = ()


def default_config_path(environ: Mapping[str, str] | None = None) -> Path:
    """Return the XDG-compliant config.toml path for zerog.

    Checks `ZEROG_CONFIG`, then `$XDG_CONFIG_HOME/zerog/config.toml`,
    then `~/.config/zerog/config.toml`.
    """
    env = os.environ if environ is None else environ

    explicit = (env.get("ZEROG_CONFIG") or "").strip()
    if explicit:
        return Path(explicit).expanduser()

    xdg_config = (env.get("XDG_CONFIG_HOME") or "").strip()
    base = Path(xdg_config).expanduser() if xdg_config else Path.home() / ".config"
    return base / "zerog" / "config.toml"


def _is_set(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def _get_table(raw: Mapping[str, Any], *paths: str | tuple[str, ...]) -> Mapping[str, Any]:
    for spec in paths:
        parts = (spec,) if isinstance(spec, str) else spec
        current: Any = raw
        found = True
        for part in parts:
            if not isinstance(current, Mapping) or part not in current:
                found = False
                break
            current = current[part]
        if found:
            if not isinstance(current, Mapping):
                dotted = ".".join(parts)
                raise ValueError(f"Expected table for [{dotted}] in config.toml.")
            return current
    return {}


def _opt_str(table: Mapping[str, Any], section: str, key: str) -> str | None:
    if key not in table or table[key] is None:
        return None
    val = table[key]
    if not isinstance(val, str):
        raise ValueError(f"Invalid type for {section}.{key}: expected string.")
    stripped = val.strip()
    return stripped or None


def _req_str(table: Mapping[str, Any], section: str, key: str, default: str) -> str:
    val = _opt_str(table, section, key)
    return val if val is not None else default


def _req_bool(table: Mapping[str, Any], section: str, key: str, default: bool) -> bool:
    if key not in table or table[key] is None:
        return default
    val = table[key]
    if not isinstance(val, bool):
        raise ValueError(f"Invalid type for {section}.{key}: expected boolean.")
    return val


def _opt_int(table: Mapping[str, Any], section: str, key: str) -> int | None:
    if key not in table or table[key] is None:
        return None
    val = table[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Invalid type for {section}.{key}: expected integer.")
    return val


def _opt_float(table: Mapping[str, Any], section: str, key: str) -> float | None:
    if key not in table or table[key] is None:
        return None
    val = table[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Invalid type for {section}.{key}: expected number.")
    return float(val)


def _parse_audio_backend(raw: Mapping[str, Any]) -> AudioConfig:
    table = _get_table(raw, "audio", ("backends", "audio"))
    return AudioConfig(
        enabled=_req_bool(table, "audio", "enabled", True),
        preset=_req_str(table, "audio", "preset", DEFAULT_AUDIO_PRESET),
        steps=_opt_int(table, "audio", "steps"),
        cfg=_opt_float(table, "audio", "cfg"),
        auto_unload_llm=_req_bool(table, "audio", "auto_unload_llm", True),
        binary=_opt_str(table, "audio", "binary"),
        output_dir=_opt_str(table, "audio", "output_dir"),
    )


def _parse_media_backend(
    raw: Mapping[str, Any],
    section: str,
    cls: type[_T],
    default_preset: str,
) -> _T:
    table = _get_table(raw, section, ("backends", section))
    return cls(  # type: ignore[call-arg]
        enabled=_req_bool(table, section, "enabled", True),
        preset=_req_str(table, section, "preset", default_preset),
        output_dir=_req_str(table, section, "output_dir", DEFAULT_MEDIA_OUTPUT_DIR),
        auto_unload_llm=_req_bool(table, section, "auto_unload_llm", True),
        binary=_opt_str(table, section, "binary"),
    )


def load_config(path: Path | None = None) -> ZerogConfig:
    """Load zerog config.toml if present, or return defaults when missing."""
    target = (path if path is not None else default_config_path()).expanduser()
    if not target.exists():
        return ZerogConfig(path=target, exists=False)
    if not target.is_file():
        raise ValueError(f"Config path is not a regular file: {target}")

    warnings: list[str] = []
    if os.name == "posix":
        mode = stat.S_IMODE(target.stat().st_mode)
        if mode & 0o077 != 0:
            warnings.append(
                f"Config file {target} has permissive mode {oct(mode)}; "
                f"run 'chmod 600 {target}' to protect API keys and tokens."
            )

    with target.open("rb") as fh:
        raw = tomllib.load(fh)

    search_tbl = _get_table(raw, "search")
    tokens_tbl = _get_table(raw, "tokens")
    defaults_tbl = _get_table(raw, "defaults")

    return ZerogConfig(
        path=target,
        exists=True,
        search=SearchConfig(
            provider=_opt_str(search_tbl, "search", "provider"),
            brave_api_key=_opt_str(search_tbl, "search", "brave_api_key"),
            exa_api_key=_opt_str(search_tbl, "search", "exa_api_key"),
            tavily_api_key=_opt_str(search_tbl, "search", "tavily_api_key"),
            searxng_url=_opt_str(search_tbl, "search", "searxng_url"),
        ),
        tokens=TokensConfig(
            hf_token=_opt_str(tokens_tbl, "tokens", "hf_token"),
            github_token=_opt_str(tokens_tbl, "tokens", "github_token"),
        ),
        defaults=DefaultsConfig(
            model=_opt_str(defaults_tbl, "defaults", "model"),
            backend=_opt_str(defaults_tbl, "defaults", "backend"),
            base_url=_opt_str(defaults_tbl, "defaults", "base_url"),
            litert_model=_opt_str(defaults_tbl, "defaults", "litert_model"),
            hf_home=_opt_str(defaults_tbl, "defaults", "hf_home"),
            models_home=_opt_str(defaults_tbl, "defaults", "models_home"),
        ),
        image=_parse_media_backend(raw, "image", ImageBackendConfig, DEFAULT_IMAGE_PRESET),
        mesh3d=_parse_media_backend(raw, "mesh3d", Mesh3DBackendConfig, DEFAULT_MESH3D_PRESET),
        audio=_parse_audio_backend(raw),
        warnings=tuple(warnings),
    )


def resolve_value(
    cli_value: Any,
    env_names: Sequence[str],
    config_value: Any,
    default: Any = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> Any:
    """Resolve a setting using exact precedence: CLI > env > config > default."""
    if _is_set(cli_value):
        return cli_value

    env = os.environ if environ is None else environ
    for name in env_names:
        env_val = (env.get(name) or "").strip()
        if env_val:
            return env_val

    if _is_set(config_value):
        return config_value

    return default


def apply_token_env_defaults(
    cfg: ZerogConfig,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return an env dict with missing HF_TOKEN/GITHUB_TOKEN/HF_HOME/ZEROG_MODELS_HOME filled from config.

    Existing non-empty values in the environment are never overwritten.
    """
    env = dict(os.environ if environ is None else environ)
    hf_home = str(Path(cfg.defaults.hf_home).expanduser()) if cfg.defaults.hf_home else None
    models_home = (
        str(Path(cfg.defaults.models_home).expanduser()) if cfg.defaults.models_home else None
    )
    token_pairs = (
        ("HF_TOKEN", cfg.tokens.hf_token),
        ("GITHUB_TOKEN", cfg.tokens.github_token),
        ("HF_HOME", hf_home),
        ("ZEROG_MODELS_HOME", models_home),
    )
    for env_key, cfg_val in token_pairs:
        if cfg_val and not (env.get(env_key) or "").strip():
            env[env_key] = cfg_val
    return env


def init_config_file(path: Path | None = None, *, force: bool = False) -> Path:
    """Create parent directories and write a starter config.toml with mode 0o600."""
    target = (path if path is not None else default_config_path()).expanduser()
    if target.exists() and not force:
        raise FileExistsError(f"Config file already exists: {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(_STARTER_CONFIG_TEMPLATE)
        os.chmod(target, 0o600)
    else:
        target.write_text(_STARTER_CONFIG_TEMPLATE, encoding="utf-8")
    return target


def mask_secret(value: str | None) -> str:
    """Mask an API key or token for safe terminal display."""
    if value is None:
        return "(not set)"
    cleaned = value.strip()
    if not cleaned:
        return "(not set)"
    if len(cleaned) <= 8:
        return "***"
    return f"{cleaned[:3]}...{cleaned[-4:]}"


def _resolve_with_source(
    env_names: Sequence[str],
    config_value: Any,
    default: Any = None,
    *,
    has_config: bool = True,
    environ: Mapping[str, str] | None = None,
) -> tuple[Any, str]:
    env = os.environ if environ is None else environ
    for name in env_names:
        env_val = (env.get(name) or "").strip()
        if env_val:
            return env_val, f"env:{name}"
    if _is_set(config_value):
        return config_value, "config.toml" if has_config else "default"
    if default is not None:
        return default, "default"
    return None, "unset"


def _format_entry(
    label: str,
    env_names: Sequence[str],
    config_value: Any,
    default: Any = None,
    *,
    has_config: bool = True,
    secret: bool = False,
    environ: Mapping[str, str] | None = None,
) -> str:
    effective, source = _resolve_with_source(
        env_names,
        config_value,
        default,
        has_config=has_config,
        environ=environ,
    )
    if secret:
        rendered = mask_secret(effective)
    elif effective is None:
        rendered = "(not set)"
    else:
        rendered = str(effective)
    return f"  {label}: {rendered} [{source}]"


def format_config_summary(
    cfg: ZerogConfig,
    *,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Format a human-readable summary of config status, warnings, and masked values."""
    status = "loaded" if cfg.exists else "not found (using defaults)"
    lines = [
        f"Config file: {cfg.path}",
        f"Status: {status}",
    ]
    if cfg.warnings:
        lines.append("Warnings:")
        for warning in cfg.warnings:
            lines.append(f"  ! {warning}")

    has_config = cfg.exists
    lines.extend(
        [
            "[defaults]",
            _format_entry("model", ("ZEROG_MODEL",), cfg.defaults.model, has_config=has_config, environ=environ),
            _format_entry("backend", ("ZEROG_BACKEND",), cfg.defaults.backend, "openai", has_config=has_config, environ=environ),
            _format_entry(
                "base_url",
                ("ZEROG_BASE_URL",),
                cfg.defaults.base_url,
                "http://127.0.0.1:1234/v1",
                has_config=has_config,
                environ=environ,
            ),
            _format_entry("litert_model", ("ZEROG_LITERT_MODEL",), cfg.defaults.litert_model, has_config=has_config, environ=environ),
            _format_entry("hf_home", ("HF_HOME",), cfg.defaults.hf_home, has_config=has_config, environ=environ),
            _format_entry("models_home", ("ZEROG_MODELS_HOME",), cfg.defaults.models_home, has_config=has_config, environ=environ),
            "[search]",
            _format_entry(
                "provider",
                ("ZEROG_SEARCH_PROVIDER",),
                cfg.search.provider,
                "auto",
                has_config=has_config,
                environ=environ,
            ),
            _format_entry(
                "brave_api_key",
                ("BRAVE_API_KEY", "BRAVE_SEARCH_API_KEY"),
                cfg.search.brave_api_key,
                has_config=has_config,
                secret=True,
                environ=environ,
            ),
            _format_entry(
                "exa_api_key",
                ("EXA_API_KEY",),
                cfg.search.exa_api_key,
                has_config=has_config,
                secret=True,
                environ=environ,
            ),
            _format_entry(
                "tavily_api_key",
                ("TAVILY_API_KEY",),
                cfg.search.tavily_api_key,
                has_config=has_config,
                secret=True,
                environ=environ,
            ),
            _format_entry(
                "searxng_url",
                ("ZEROG_SEARXNG_URL", "SEARXNG_URL"),
                cfg.search.searxng_url,
                has_config=has_config,
                environ=environ,
            ),
            "[tokens]",
            _format_entry(
                "hf_token",
                ("HF_TOKEN",),
                cfg.tokens.hf_token,
                has_config=has_config,
                secret=True,
                environ=environ,
            ),
            _format_entry(
                "github_token",
                ("GITHUB_TOKEN",),
                cfg.tokens.github_token,
                has_config=has_config,
                secret=True,
                environ=environ,
            ),
            "[image]",
            _format_entry("enabled", (), cfg.image.enabled, True, has_config=has_config, environ=environ),
            _format_entry("preset", (), cfg.image.preset, DEFAULT_IMAGE_PRESET, has_config=has_config, environ=environ),
            _format_entry("output_dir", (), cfg.image.output_dir, DEFAULT_MEDIA_OUTPUT_DIR, has_config=has_config, environ=environ),
            _format_entry("auto_unload_llm", (), cfg.image.auto_unload_llm, True, has_config=has_config, environ=environ),
            _format_entry("binary", (), cfg.image.binary, has_config=has_config, environ=environ),
            "[mesh3d]",
            _format_entry("enabled", (), cfg.mesh3d.enabled, True, has_config=has_config, environ=environ),
            _format_entry("preset", (), cfg.mesh3d.preset, DEFAULT_MESH3D_PRESET, has_config=has_config, environ=environ),
            _format_entry("output_dir", (), cfg.mesh3d.output_dir, DEFAULT_MEDIA_OUTPUT_DIR, has_config=has_config, environ=environ),
            _format_entry("auto_unload_llm", (), cfg.mesh3d.auto_unload_llm, True, has_config=has_config, environ=environ),
            _format_entry("binary", (), cfg.mesh3d.binary, has_config=has_config, environ=environ),
            "[audio]",
            _format_entry("enabled", (), cfg.audio.enabled, True, has_config=has_config, environ=environ),
            _format_entry("preset", (), cfg.audio.preset, DEFAULT_AUDIO_PRESET, has_config=has_config, environ=environ),
            _format_entry("steps", (), cfg.audio.steps, has_config=has_config, environ=environ),
            _format_entry("cfg", (), cfg.audio.cfg, has_config=has_config, environ=environ),
            _format_entry("output_dir", (), cfg.audio.output_dir, DEFAULT_MEDIA_OUTPUT_DIR, has_config=has_config, environ=environ),
            _format_entry("auto_unload_llm", (), cfg.audio.auto_unload_llm, True, has_config=has_config, environ=environ),
            _format_entry("binary", (), cfg.audio.binary, has_config=has_config, environ=environ),
        ]
    )
    return "\n".join(lines)
