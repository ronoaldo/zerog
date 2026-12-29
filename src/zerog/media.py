"""On-demand local image, 3D mesh, and audio generation with automatic llama.cpp VRAM unloading."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Callable
import urllib.error
import urllib.request


def _normalize_server_root(base_url: str) -> str:
    """Strip trailing slashes and optional /v1 suffix to get llama-server root URL."""
    stripped = base_url.strip().rstrip("/")
    if stripped.endswith("/v1"):
        return stripped[:-3]
    return stripped


def unload_llama_vram(base_url: str, timeout: float = 5.0) -> list[str]:
    """Unload all currently loaded models from llama-server to free VRAM.

    Queries ``GET {root}/v1/models`` for entries with ``status.value == "loaded"``
    and sends ``POST {root}/models/unload`` for each. Gracefully returns ``[]`` if
    the server is unreachable or returns an invalid response.
    """
    if not base_url or not base_url.strip():
        return []

    root_url = _normalize_server_root(base_url)
    models_url = f"{root_url}/v1/models"
    unload_url = f"{root_url}/models/unload"

    get_req = urllib.request.Request(
        models_url,
        headers={"Accept": "application/json", "User-Agent": "zerog/0.1"},
    )
    try:
        with urllib.request.urlopen(get_req, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return []

    loaded_ids: list[str] = []
    for item in payload.get("data", []):
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        status_obj = item.get("status")
        if model_id and isinstance(status_obj, dict) and status_obj.get("value") == "loaded":
            loaded_ids.append(str(model_id))

    unloaded: list[str] = []
    for model_id in loaded_ids:
        body = json.dumps({"model": model_id}).encode("utf-8")
        post_req = urllib.request.Request(
            unload_url,
            data=body,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "zerog/0.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(post_req, timeout=timeout):
                unloaded.append(model_id)
        except (urllib.error.URLError, TimeoutError, OSError):
            continue

    return unloaded


def find_backend_script(
    backend_name: str,
    script_name: str,
    cwd: Path | None = None,
) -> Path | None:
    """Locate ``backends/<backend_name>/<script_name>`` from cwd/parents or repo root."""
    search_start = (cwd or Path.cwd()).resolve()
    for directory in (search_start, *search_start.parents):
        candidate = directory / "backends" / backend_name / script_name
        if candidate.is_file():
            return candidate

    repo_candidate = Path(__file__).resolve().parents[2] / "backends" / backend_name / script_name
    if repo_candidate.is_file():
        return repo_candidate
    return None


@dataclass(frozen=True)
class MediaResult:
    """Outcome of a media generation CLI invocation."""

    ok: bool
    output_path: Path | None
    duration_s: float
    unloaded_models: tuple[str, ...]
    command: tuple[str, ...]
    message: str


def _maybe_unload_vram(base_url: str | None, auto_unload_llm: bool) -> tuple[str, ...]:
    if not auto_unload_llm or not base_url:
        return ()
    return tuple(unload_llama_vram(base_url))


def _resolve_executable(
    binary: str | None,
    *,
    backend_name: str,
    wrapper_name: str,
    cli_fallback: str,
    cwd: Path | None = None,
) -> tuple[str, bool] | None:
    """Resolve executable path and whether it follows the wrapper CLI contract."""
    if binary:
        candidate = Path(binary).expanduser()
        if candidate.is_file():
            return str(candidate), candidate.name == wrapper_name
        found = shutil.which(binary)
        if found:
            return found, Path(found).name == wrapper_name
        return None

    script = find_backend_script(backend_name, wrapper_name, cwd=cwd)
    if script is not None:
        return str(script), True

    for name, is_wrapper in ((wrapper_name, True), (cli_fallback, False)):
        found = shutil.which(name)
        if found:
            return found, is_wrapper
        local_bin = Path.home() / ".local" / "bin" / name
        if local_bin.is_file():
            return str(local_bin), is_wrapper

    return None


def _execute_media_command(
    command: list[str],
    *,
    output_path: Path,
    unloaded: tuple[str, ...],
    install_hint: str,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> MediaResult:
    """Execute a media generation command and build a structured MediaResult."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd_tuple = tuple(command)
    start = time.monotonic()
    try:
        proc = subprocess.run(
            command,
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        duration_s = time.monotonic() - start
        return MediaResult(
            ok=False,
            output_path=None,
            duration_s=duration_s,
            unloaded_models=unloaded,
            command=cmd_tuple,
            message=f"Executable not found: {command[0]}. Install it with `{install_hint}`.",
        )
    except OSError as exc:
        duration_s = time.monotonic() - start
        return MediaResult(
            ok=False,
            output_path=None,
            duration_s=duration_s,
            unloaded_models=unloaded,
            command=cmd_tuple,
            message=f"Failed to execute {command[0]}: {exc}",
        )

    duration_s = time.monotonic() - start
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        if len(detail) > 600:
            detail = detail[-600:]
        msg = f"Command failed with exit code {proc.returncode}"
        if detail:
            msg = f"{msg}: {detail}"
        return MediaResult(
            ok=False,
            output_path=None,
            duration_s=duration_s,
            unloaded_models=unloaded,
            command=cmd_tuple,
            message=msg,
        )

    return MediaResult(
        ok=True,
        output_path=output_path,
        duration_s=duration_s,
        unloaded_models=unloaded,
        command=cmd_tuple,
        message=f"Generated {output_path} in {duration_s:.2f}s.",
    )


def run_image_generation(
    prompt: str,
    output_path: Path,
    *,
    preset: str = "qwen-image-2.1",
    width: int = 1024,
    height: int = 1024,
    steps: int | None = None,
    input_image: Path | None = None,
    base_url: str | None = None,
    auto_unload_llm: bool = True,
    binary: str | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> MediaResult:
    """Generate or edit an image via ``sd-run`` (or ``sd-cli`` fallback).

    Optionally unloads active LLM models from ``base_url`` before launching
    diffusion inference so Vulkan has full access to 16 GB VRAM.
    """
    unloaded = _maybe_unload_vram(base_url, auto_unload_llm)
    resolved = _resolve_executable(
        binary,
        backend_name="sd-cpp",
        wrapper_name="sd-run",
        cli_fallback="sd-cli",
        cwd=cwd,
    )
    if resolved is None:
        return MediaResult(
            ok=False,
            output_path=None,
            duration_s=0.0,
            unloaded_models=unloaded,
            command=(),
            message=(
                "Image generation backend not found (`sd-run` / `sd-cli`). "
                "Install it with `zerog server sd install`."
            ),
        )

    exe_path, is_wrapper = resolved
    out = Path(output_path)

    if is_wrapper:
        command = [
            exe_path,
            "--prompt",
            prompt,
            "--output",
            str(out),
            "--preset",
            preset,
            "--width",
            str(width),
            "--height",
            str(height),
        ]
        if steps is not None:
            command.extend(["--steps", str(steps)])
        if input_image is not None:
            command.extend(["--init-img", str(input_image)])
    else:
        command = [
            exe_path,
            "-p",
            prompt,
            "-o",
            str(out),
            "-W",
            str(width),
            "-H",
            str(height),
            "--offload-to-cpu",
        ]
        if steps is not None:
            command.extend(["--steps", str(steps)])
        if input_image is not None:
            command.extend(["--init-img", str(input_image)])

    return _execute_media_command(
        command,
        output_path=out,
        unloaded=unloaded,
        install_hint="zerog server sd install",
        cwd=cwd,
        env=env,
    )


def run_3d_generation(
    input_image: Path,
    output_path: Path,
    *,
    preset: str = "trellis2-balanced",
    faces: int | None = None,
    resolution: int | None = None,
    pbr: bool = True,
    base_url: str | None = None,
    auto_unload_llm: bool = True,
    binary: str | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> MediaResult:
    """Generate a 3D mesh (.glb) from an input image via ``trellis-run`` (or ``trellis-cli``).

    Optionally unloads active LLM models from ``base_url`` before launching
    3D reconstruction so Vulkan has full access to 16 GB VRAM.
    """
    unloaded = _maybe_unload_vram(base_url, auto_unload_llm)
    resolved = _resolve_executable(
        binary,
        backend_name="trellis-cpp",
        wrapper_name="trellis-run",
        cli_fallback="trellis-cli",
        cwd=cwd,
    )
    if resolved is None:
        return MediaResult(
            ok=False,
            output_path=None,
            duration_s=0.0,
            unloaded_models=unloaded,
            command=(),
            message=(
                "3D generation backend not found (`trellis-run` / `trellis-cli`). "
                "Install it with `zerog server trellis install`."
            ),
        )

    exe_path, is_wrapper = resolved
    in_path = Path(input_image)
    out = Path(output_path)

    if is_wrapper:
        command = [
            exe_path,
            "--input",
            str(in_path),
            "--output",
            str(out),
            "--preset",
            preset,
        ]
    else:
        command = [
            exe_path,
            "--input",
            str(in_path),
            "--output",
            str(out),
            "--backend",
            "Vulkan",
        ]

    if faces is not None:
        command.extend(["--faces", str(faces)])
    if resolution is not None:
        command.extend(["--resolution", str(resolution)])
    if not pbr:
        command.append("--no-pbr")

    return _execute_media_command(
        command,
        output_path=out,
        unloaded=unloaded,
        install_hint="zerog server trellis install",
        cwd=cwd,
        env=env,
    )


def _format_voxcpm_text(text: str, control: str | None) -> str:
    """Prepend a VoxCPM2 control/voice tag directly to text with no space after ')'."""
    cleaned = control.strip() if control is not None else ""
    if not cleaned:
        return text
    return f"({cleaned}){text}"


def run_audio_generation(
    text: str,
    output_path: Path,
    *,
    preset: str = "voxcpm2",
    control: str | None = None,
    ref_audio: Path | None = None,
    ref_text: str | None = None,
    steps: int | None = None,
    cfg: float | None = None,
    base_url: str | None = None,
    auto_unload_llm: bool = True,
    binary: str | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> MediaResult:
    """Generate speech audio (.wav) via ``audio-run`` (or ``audiocpp_cli`` fallback).

    Supports VoxCPM2 plain TTS, Voice Design (``control``), Controllable Voice
    Cloning (``ref_audio`` + ``control``), and Continuation/Ultimate Voice Cloning
    (``ref_audio`` + ``ref_text``). Optionally unloads active LLM models from
    ``base_url`` before launching Vulkan inference.
    """
    if not text or not text.strip():
        return MediaResult(
            ok=False,
            output_path=None,
            duration_s=0.0,
            unloaded_models=(),
            command=(),
            message="Text to synthesize must not be empty.",
        )

    control_clean = control.strip() if control is not None else ""
    ref_text_clean = ref_text.strip() if ref_text is not None else ""
    if control_clean and ref_text_clean:
        return MediaResult(
            ok=False,
            output_path=None,
            duration_s=0.0,
            unloaded_models=(),
            command=(),
            message=(
                "Cannot combine control/voice description with ref_text. "
                "Use control for Voice Design or Controllable Voice Cloning, "
                "or ref_text with ref_audio for Continuation Voice Cloning."
            ),
        )
    if ref_text_clean and ref_audio is None:
        return MediaResult(
            ok=False,
            output_path=None,
            duration_s=0.0,
            unloaded_models=(),
            command=(),
            message="ref_text requires ref_audio for Continuation Voice Cloning.",
        )

    unloaded = _maybe_unload_vram(base_url, auto_unload_llm)
    resolved = _resolve_executable(
        binary,
        backend_name="audio-cpp",
        wrapper_name="audio-run",
        cli_fallback="audiocpp_cli",
        cwd=cwd,
    )
    if resolved is None:
        return MediaResult(
            ok=False,
            output_path=None,
            duration_s=0.0,
            unloaded_models=unloaded,
            command=(),
            message=(
                "Audio generation backend not found (`audio-run` / `audiocpp_cli`). "
                "Install it with `zerog server audio install`."
            ),
        )

    exe_path, is_wrapper = resolved
    out = Path(output_path)

    if is_wrapper:
        command = [
            exe_path,
            "--text",
            text,
            "--output",
            str(out),
            "--preset",
            preset,
        ]
        if control_clean:
            command.extend(["--control", control_clean])
        if ref_audio is not None:
            command.extend(["--ref-audio", str(ref_audio)])
        if ref_text_clean:
            command.extend(["--ref-text", ref_text_clean])
        if steps is not None:
            command.extend(["--steps", str(steps)])
        if cfg is not None:
            command.extend(["--cfg", str(cfg)])
    else:
        formatted_text = _format_voxcpm_text(text, control_clean or None)
        command = [
            exe_path,
            "--task",
            "tts",
            "--family",
            "voxcpm2",
            "--backend",
            "vulkan",
            "--text",
            formatted_text,
            "--out",
            str(out),
        ]
        if ref_audio is not None:
            command.extend(["--voice-ref", str(ref_audio)])
        if ref_text_clean:
            command.extend(
                [
                    "--reference-text",
                    ref_text_clean,
                    "--request-option",
                    "ultimate_clone=true",
                ]
            )
        if steps is not None:
            command.extend(["--num-inference-steps", str(steps)])
        if cfg is not None:
            command.extend(["--guidance-scale", str(cfg)])

    return _execute_media_command(
        command,
        output_path=out,
        unloaded=unloaded,
        install_hint="zerog server audio install",
        cwd=cwd,
        env=env,
    )


def _resolve_tool_output_path(
    output_path: str | None,
    *,
    output_dir: Path,
    prefix: str,
    ext: str,
    cwd: Path | None = None,
) -> Path:
    if not output_path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        return output_dir / f"{prefix}_{stamp}.{ext}"

    candidate = Path(output_path).expanduser()
    if candidate.is_absolute():
        return candidate
    if candidate.parent == Path("."):
        return output_dir / candidate
    base = cwd or Path.cwd()
    return base / candidate


def _format_tool_report(kind: str, result: MediaResult) -> str:
    unloaded_str = ", ".join(result.unloaded_models) if result.unloaded_models else "none"
    if result.ok and result.output_path is not None:
        return (
            f"{kind} succeeded.\n"
            f"Output: {result.output_path}\n"
            f"Duration: {result.duration_s:.2f}s\n"
            f"Unloaded LLM models: {unloaded_str}"
        )
    return (
        f"{kind} failed.\n"
        f"Error: {result.message}\n"
        f"Duration: {result.duration_s:.2f}s\n"
        f"Unloaded LLM models: {unloaded_str}"
    )


def make_generate_image_tool(
    *,
    output_dir: Path | None = None,
    base_url: str | None = None,
    auto_unload_llm: bool = True,
    binary: str | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Callable[..., str]:
    """Build a ``generate_image`` agent tool bound to workspace output and VRAM settings."""
    resolved_dir = output_dir or ((cwd or Path.cwd()) / "assets" / "generated")

    def generate_image(
        prompt: str,
        preset: str = "qwen-image-2.1",
        width: int = 1024,
        height: int = 1024,
        steps: int | None = None,
        input_image: str | None = None,
        output_path: str | None = None,
    ) -> str:
        """Generate or edit an image locally using stable-diffusion.cpp.

        Args:
            prompt: Text description of the image to generate or edit instructions.
            preset: Model preset from sd-models.ini (e.g. 'qwen-image-2.1',
                'qwen-image-2.1-edit', 'z-image-turbo', 'flux-schnell').
            width: Output image width in pixels (default 1024).
            height: Output image height in pixels (default 1024).
            steps: Optional override for diffusion sampling steps.
            input_image: Optional input image path for image editing presets.
            output_path: Optional output PNG path; defaults to assets/generated/.
        """
        target = _resolve_tool_output_path(
            output_path,
            output_dir=resolved_dir,
            prefix="image",
            ext="png",
            cwd=cwd,
        )
        result = run_image_generation(
            prompt,
            target,
            preset=preset,
            width=width,
            height=height,
            steps=steps,
            input_image=Path(input_image) if input_image else None,
            base_url=base_url,
            auto_unload_llm=auto_unload_llm,
            binary=binary,
            cwd=cwd,
            env=env,
        )
        return _format_tool_report("Image generation", result)

    return generate_image


def make_generate_3d_tool(
    *,
    output_dir: Path | None = None,
    base_url: str | None = None,
    auto_unload_llm: bool = True,
    binary: str | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Callable[..., str]:
    """Build a ``generate_3d`` agent tool bound to workspace output and VRAM settings."""
    resolved_dir = output_dir or ((cwd or Path.cwd()) / "assets" / "generated")

    def generate_3d(
        input_image: str,
        preset: str = "trellis2-balanced",
        faces: int | None = None,
        resolution: int | None = None,
        pbr: bool = True,
        output_path: str | None = None,
    ) -> str:
        """Generate a 3D GLB mesh with optional PBR textures from a reference image.

        Args:
            input_image: Path to the input reference PNG/JPG image.
            preset: Preset name from trellis-presets.ini ('trellis2-fast',
                'trellis2-balanced', or 'trellis2-hq').
            faces: Optional target triangle/face count for mesh decimation.
            resolution: Optional voxel/cascade resolution (e.g. 512, 1024, 1536).
            pbr: Whether to generate PBR materials and textures (default True).
            output_path: Optional output GLB path; defaults to assets/generated/.
        """
        target = _resolve_tool_output_path(
            output_path,
            output_dir=resolved_dir,
            prefix="mesh",
            ext="glb",
            cwd=cwd,
        )
        result = run_3d_generation(
            Path(input_image),
            target,
            preset=preset,
            faces=faces,
            resolution=resolution,
            pbr=pbr,
            base_url=base_url,
            auto_unload_llm=auto_unload_llm,
            binary=binary,
            cwd=cwd,
            env=env,
        )
        return _format_tool_report("3D generation", result)

    return generate_3d


def make_generate_audio_tool(
    *,
    output_dir: Path | None = None,
    default_preset: str = "voxcpm2",
    default_steps: int | None = None,
    default_cfg: float | None = None,
    base_url: str | None = None,
    auto_unload_llm: bool = True,
    binary: str | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Callable[..., str]:
    """Build a ``generate_audio`` agent tool bound to workspace output and VRAM settings."""
    resolved_dir = output_dir or ((cwd or Path.cwd()) / "assets" / "generated")

    def generate_audio(
        text: str,
        preset: str = default_preset,
        control: str | None = None,
        ref_audio: str | None = None,
        ref_text: str | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        output_path: str | None = None,
    ) -> str:
        """Generate speech audio (.wav) locally using audio.cpp (VoxCPM2).

        Args:
            text: Text to synthesize into speech.
            preset: Preset name from audio-models.ini ('voxcpm2', 'voxcpm2-q8', 'voxcpm2-f16').
            control: Optional voice design or style control description (prepended as
                '(<control>)<text>' with no space). Cannot be combined with ref_text.
            ref_audio: Optional reference WAV path for voice cloning.
            ref_text: Optional exact transcript of ref_audio for continuation voice cloning.
                Cannot be combined with control.
            steps: Optional override for inference steps.
            cfg: Optional override for guidance scale (CFG).
            output_path: Optional output WAV path; defaults to assets/generated/.
        """
        target = _resolve_tool_output_path(
            output_path,
            output_dir=resolved_dir,
            prefix="audio",
            ext="wav",
            cwd=cwd,
        )
        result = run_audio_generation(
            text,
            target,
            preset=preset,
            control=control,
            ref_audio=Path(ref_audio) if ref_audio else None,
            ref_text=ref_text,
            steps=steps if steps is not None else default_steps,
            cfg=cfg if cfg is not None else default_cfg,
            base_url=base_url,
            auto_unload_llm=auto_unload_llm,
            binary=binary,
            cwd=cwd,
            env=env,
        )
        return _format_tool_report("Audio generation", result)

    return generate_audio
