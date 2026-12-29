"""System, backend, and configuration status reporting for zerog."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess

from zerog import __version__
from zerog.config import ZerogConfig, _is_set
from zerog.models import ServerConnectionError, fetch_server_models
from zerog.search import detect_search_provider

_VERSION_DIR_RE = re.compile(
    r"^(?:b\d+|v?\d+\.\d+.*|master-.*|.*-(?:rocm|vulkan))$",
    re.IGNORECASE,
)
_GENERIC_BIN_DIRS = frozenset({"bin", "sbin", "local", "usr", "tmp", ""})
_BACKEND_CONTAINER_DIRS = frozenset({"llama.cpp", "sd.cpp", "trellis.cpp", "audio.cpp"})
_MEDIA_MODEL_DIR_ENV_VARS = {
    "sd": "ZEROG_SD_MODELS_DIR",
    "trellis": "ZEROG_TRELLIS_MODELS_DIR",
    "audio": "ZEROG_AUDIO_MODELS_DIR",
}


@dataclass(frozen=True)
class ModelDirStatus:
    """Resolved model directory metadata for a media backend."""

    kind: str
    path: Path
    source: str
    exists: bool
    fallback_from: Path | None = None


@dataclass(frozen=True)
class BackendStatus:
    """Discovered binary and runtime state for a local C++ backend."""

    name: str
    install_hint: str
    installed: bool
    bin_path: Path | None = None
    resolved_path: Path | None = None
    inferred_version: str | None = None
    inferred_flavor: str | None = None
    version_output: str | None = None
    server_reachable: bool | None = None
    loaded_models: tuple[str, ...] = ()
    available_models: tuple[str, ...] = ()


@dataclass(frozen=True)
class ZerogStatus:
    """Aggregated status snapshot for `zerog status`."""

    version: str
    config: ZerogConfig
    hf_home: str | None
    hf_home_source: str
    models_home: str | None
    models_home_source: str
    model_dirs: tuple[ModelDirStatus, ...]
    backends: tuple[BackendStatus, ...]
    base_url: str
    search_status: str
    image_status: str
    mesh3d_status: str
    audio_status: str


def _resolve_env_or_config(
    env_name: str,
    config_value: str | None,
    cfg_exists: bool,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[str | None, str]:
    env = os.environ if environ is None else environ
    env_val = (env.get(env_name) or "").strip()
    if env_val:
        return env_val, f"env:{env_name}"
    if _is_set(config_value):
        source = "config.toml" if cfg_exists else "default"
        return str(config_value), source
    return None, "unset"


def resolve_hf_home(
    cfg: ZerogConfig,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[str | None, str]:
    """Return effective HF_HOME value and its source ('env:HF_HOME', 'config.toml', or 'unset')."""
    return _resolve_env_or_config(
        "HF_HOME",
        cfg.defaults.hf_home,
        cfg.exists,
        environ=environ,
    )


def resolve_models_home(
    cfg: ZerogConfig,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[str | None, str]:
    """Return effective ZEROG_MODELS_HOME value and its source ('env:ZEROG_MODELS_HOME', 'config.toml', or 'unset')."""
    return _resolve_env_or_config(
        "ZEROG_MODELS_HOME",
        cfg.defaults.models_home,
        cfg.exists,
        environ=environ,
    )


def resolve_media_model_dir(
    kind: str,
    *,
    models_home: str | None,
    models_home_source: str,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> ModelDirStatus:
    """Resolve effective model directory for 'sd', 'trellis', or 'audio' matching wrapper scripts."""
    env = os.environ if environ is None else environ
    home_dir = Path.home() if home is None else home
    env_var = _MEDIA_MODEL_DIR_ENV_VARS.get(kind, f"ZEROG_{kind.upper()}_MODELS_DIR")

    explicit = (env.get(env_var) or "").strip()
    if explicit:
        path = Path(explicit).expanduser()
        return ModelDirStatus(
            kind=kind,
            path=path,
            source=f"env:{env_var}",
            exists=path.is_dir(),
        )

    xdg_data = (env.get("XDG_DATA_HOME") or "").strip()
    if xdg_data:
        xdg_dir = Path(xdg_data).expanduser() / "zerog" / "models" / kind
        xdg_source = "env:XDG_DATA_HOME"
    else:
        xdg_dir = home_dir / ".local" / "share" / "zerog" / "models" / kind
        xdg_source = "default"

    if models_home:
        models_dir = Path(models_home).expanduser() / kind
        if not models_dir.is_dir() and xdg_dir.is_dir():
            return ModelDirStatus(
                kind=kind,
                path=xdg_dir,
                source="XDG fallback",
                exists=True,
                fallback_from=models_dir,
            )
        return ModelDirStatus(
            kind=kind,
            path=models_dir,
            source=f"ZEROG_MODELS_HOME ({models_home_source})",
            exists=models_dir.is_dir(),
        )

    return ModelDirStatus(
        kind=kind,
        path=xdg_dir,
        source=xdg_source,
        exists=xdg_dir.is_dir(),
    )


def find_backend_binary(
    names: Sequence[str],
    *,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path | None:
    """Locate an executable binary in PATH or ~/.local/bin without resolving symlinks."""
    env = os.environ if environ is None else environ
    path_env = env.get("PATH")
    home_dir = Path.home() if home is None else home

    for name in names:
        found = shutil.which(name, path=path_env)
        if found:
            return Path(found)

    for name in names:
        local_candidate = home_dir / ".local" / "bin" / name
        if local_candidate.is_file() and os.access(local_candidate, os.X_OK):
            return local_candidate

    return None


def infer_version_and_flavor(resolved_path: Path) -> tuple[str | None, str | None]:
    """Infer installed tag/version and GPU flavor ('rocm' vs 'vulkan') from parent dir."""
    parent = resolved_path.parent
    if parent.name == "bin" and parent.parent.name not in _GENERIC_BIN_DIRS | {".local", "opt"}:
        parent = parent.parent

    dir_name = parent.name
    if dir_name.lower() in _GENERIC_BIN_DIRS:
        return None, None

    is_version_dir = (
        parent.parent.name in _BACKEND_CONTAINER_DIRS
        or bool(_VERSION_DIR_RE.match(dir_name))
    )
    if not is_version_dir:
        return None, None

    lower = dir_name.lower()
    if lower.endswith("-rocm"):
        return (dir_name[:-5] or dir_name), "rocm"
    if "rocm" in lower:
        return dir_name, "rocm"
    if lower.endswith("-vulkan"):
        return (dir_name[:-7] or dir_name), "vulkan"
    if resolved_path.parent.is_dir() and (
        any(resolved_path.parent.glob("libggml-hip*.so*"))
        or any(resolved_path.parent.glob("librocblas*.so*"))
    ):
        return dir_name, "rocm"
    return dir_name, "vulkan"


def probe_binary_version(
    bin_path: Path,
    *,
    is_trellis: bool = False,
    rocm_lib_dir: Path = Path("/opt/rocm/lib"),
    timeout: float = 2.0,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Run `<bin_path> --version` with a short timeout and return its first non-empty line."""
    env = dict(os.environ if environ is None else environ)
    if is_trellis and rocm_lib_dir.is_dir():
        rocm_paths = f"{rocm_lib_dir}:{rocm_lib_dir / 'llvm' / 'lib'}"
        existing = (env.get("LD_LIBRARY_PATH") or "").strip()
        env["LD_LIBRARY_PATH"] = f"{rocm_paths}:{existing}" if existing else rocm_paths

    try:
        proc = subprocess.run(
            [str(bin_path), "--version"],
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None

    if proc.returncode != 0:
        return None

    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
    for line in combined.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned[:117] + "..." if len(cleaned) > 120 else cleaned
    return None


def _inspect_backend(
    name: str,
    bin_names: Sequence[str],
    install_hint: str,
    *,
    is_trellis: bool = False,
    base_url: str | None = None,
    check_server: bool = False,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    rocm_lib_dir: Path = Path("/opt/rocm/lib"),
) -> BackendStatus:
    bin_path = find_backend_binary(bin_names, environ=environ, home=home)
    resolved_path = bin_path.resolve() if bin_path is not None else None
    inferred_version, inferred_flavor = (
        infer_version_and_flavor(resolved_path) if resolved_path is not None else (None, None)
    )
    version_output = (
        probe_binary_version(
            bin_path,
            is_trellis=is_trellis,
            rocm_lib_dir=rocm_lib_dir,
            environ=environ,
        )
        if bin_path is not None
        else None
    )

    server_reachable: bool | None = None
    loaded_models: tuple[str, ...] = ()
    available_models: tuple[str, ...] = ()
    if check_server and base_url:
        try:
            models = fetch_server_models(base_url, timeout=1.5)
            server_reachable = True
            loaded_models = tuple(m.id for m in models if m.status == "loaded")
            available_models = tuple(m.id for m in models)
        except ServerConnectionError:
            server_reachable = False

    return BackendStatus(
        name=name,
        install_hint=install_hint,
        installed=bin_path is not None,
        bin_path=bin_path,
        resolved_path=resolved_path,
        inferred_version=inferred_version,
        inferred_flavor=inferred_flavor,
        version_output=version_output,
        server_reachable=server_reachable,
        loaded_models=loaded_models,
        available_models=available_models,
    )


def _describe_search(preferred_provider: str, cfg: ZerogConfig) -> str:
    try:
        provider = detect_search_provider(preferred_provider, search_config=cfg.search)
    except ValueError as exc:
        return f"misconfigured ({exc})"
    return provider.name if provider is not None else "disabled"


def collect_status(
    cfg: ZerogConfig,
    *,
    base_url: str,
    search_provider: str = "auto",
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    rocm_lib_dir: Path = Path("/opt/rocm/lib"),
) -> ZerogStatus:
    """Gather version, config, HF_HOME, ZEROG_MODELS_HOME, backend binary, server, search, and media status."""
    hf_home, hf_home_source = resolve_hf_home(cfg, environ=environ)
    models_home, models_home_source = resolve_models_home(cfg, environ=environ)
    model_dirs = (
        resolve_media_model_dir(
            "sd",
            models_home=models_home,
            models_home_source=models_home_source,
            environ=environ,
            home=home,
        ),
        resolve_media_model_dir(
            "trellis",
            models_home=models_home,
            models_home_source=models_home_source,
            environ=environ,
            home=home,
        ),
        resolve_media_model_dir(
            "audio",
            models_home=models_home,
            models_home_source=models_home_source,
            environ=environ,
            home=home,
        ),
    )
    backends = (
        _inspect_backend(
            "llama.cpp",
            ("llama", "llama-cli"),
            "zerog server install",
            base_url=base_url,
            check_server=True,
            environ=environ,
            home=home,
            rocm_lib_dir=rocm_lib_dir,
        ),
        _inspect_backend(
            "stable-diffusion.cpp",
            ("sd-cli",),
            "zerog server sd install",
            environ=environ,
            home=home,
            rocm_lib_dir=rocm_lib_dir,
        ),
        _inspect_backend(
            "trellis.cpp",
            ("trellis-cli",),
            "zerog server trellis install",
            is_trellis=True,
            environ=environ,
            home=home,
            rocm_lib_dir=rocm_lib_dir,
        ),
        _inspect_backend(
            "audio.cpp",
            ("audiocpp_cli",),
            "zerog server audio install",
            environ=environ,
            home=home,
            rocm_lib_dir=rocm_lib_dir,
        ),
    )

    image_status = (
        f"enabled (preset: {cfg.image.preset})"
        if cfg.image.enabled
        else f"disabled (preset: {cfg.image.preset})"
    )
    mesh3d_status = (
        f"enabled (preset: {cfg.mesh3d.preset})"
        if cfg.mesh3d.enabled
        else f"disabled (preset: {cfg.mesh3d.preset})"
    )
    audio_status = (
        f"enabled (preset: {cfg.audio.preset})"
        if cfg.audio.enabled
        else f"disabled (preset: {cfg.audio.preset})"
    )

    return ZerogStatus(
        version=__version__,
        config=cfg,
        hf_home=hf_home,
        hf_home_source=hf_home_source,
        models_home=models_home,
        models_home_source=models_home_source,
        model_dirs=model_dirs,
        backends=backends,
        base_url=base_url,
        search_status=_describe_search(search_provider, cfg),
        image_status=image_status,
        mesh3d_status=mesh3d_status,
        audio_status=audio_status,
    )


def format_status(status: ZerogStatus) -> str:
    """Format a ZerogStatus snapshot into a clean, human-readable terminal report."""
    cfg_state = "loaded" if status.config.exists else "not found; using defaults"
    lines = [
        f"zerog {status.version}",
        "",
        "Config:",
        f"  path: {status.config.path} ({cfg_state})",
    ]
    for warning in status.config.warnings:
        lines.append(f"  warning: {warning}")

    hf_display = (
        f"{status.hf_home} [{status.hf_home_source}]"
        if status.hf_home
        else "(unset)"
    )
    models_home_display = (
        f"{status.models_home} [{status.models_home_source}]"
        if status.models_home
        else "(unset)"
    )
    lines.extend(
        [
            "",
            "Models & Cache:",
            f"  HF_HOME: {hf_display}",
            f"  ZEROG_MODELS_HOME: {models_home_display}",
        ]
    )
    for md in status.model_dirs:
        existence = "exists" if md.exists else "not found"
        if md.fallback_from is not None:
            source_desc = f"{md.source} from {md.fallback_from}"
        else:
            source_desc = md.source
        lines.append(f"  {md.kind} models: {md.path} [{source_desc}, {existence}]")

    lines.extend(["", "Backends:"])
    for backend in status.backends:
        lines.append(f"  {backend.name}:")
        if not backend.installed or backend.bin_path is None:
            lines.append(f"    binary: not installed (run '{backend.install_hint}')")
        else:
            if backend.resolved_path is not None and backend.resolved_path != backend.bin_path:
                bin_display = f"{backend.bin_path} -> {backend.resolved_path}"
            else:
                bin_display = str(backend.bin_path)
            lines.append(f"    binary: {bin_display}")

            version_parts: list[str] = []
            if backend.inferred_version:
                flavor = f" ({backend.inferred_flavor})" if backend.inferred_flavor else ""
                version_parts.append(f"{backend.inferred_version}{flavor}")
            if backend.version_output:
                version_parts.append(backend.version_output)
            if version_parts:
                lines.append(f"    version: {' | '.join(version_parts)}")

        if backend.server_reachable is not None:
            if backend.server_reachable:
                if backend.loaded_models:
                    models_desc = f"loaded: {', '.join(backend.loaded_models)}"
                elif backend.available_models:
                    models_desc = f"loaded: none (available: {len(backend.available_models)})"
                else:
                    models_desc = "loaded: none"
                lines.append(f"    server: online @ {status.base_url} ({models_desc})")
            else:
                lines.append(f"    server: offline ({status.base_url})")

    lines.extend(
        [
            "",
            "Tools:",
            f"  search: {status.search_status}",
            f"  image: {status.image_status}",
            f"  mesh3d: {status.mesh3d_status}",
            f"  audio: {status.audio_status}",
        ]
    )
    return "\n".join(lines)
