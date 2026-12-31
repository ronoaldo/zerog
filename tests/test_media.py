"""Unit tests for zerog.media and backends/sd-cpp scripts."""

from __future__ import annotations

import configparser
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

from zerog.media import (
    MediaResult,
    _format_voxcpm_text,
    find_backend_script,
    make_generate_3d_tool,
    make_generate_audio_tool,
    make_generate_image_tool,
    run_3d_generation,
    run_audio_generation,
    run_image_generation,
    unload_llama_vram,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SD_BACKEND_DIR = REPO_ROOT / "backends" / "sd-cpp"


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestSdBackendScripts(unittest.TestCase):
    def test_sd_models_ini_presets(self) -> None:
        ini_path = SD_BACKEND_DIR / "sd-models.ini"
        self.assertTrue(ini_path.is_file())

        parser = configparser.ConfigParser(default_section="*", interpolation=None)
        parser.read(ini_path, encoding="utf-8")

        for preset in ("qwen-image-2.1", "qwen-image-2.1-edit", "z-image-turbo", "flux-schnell"):
            self.assertIn(preset, parser.sections())

        self.assertEqual(parser["qwen-image-2.1"]["steps"], "20")
        self.assertEqual(parser["qwen-image-2.1"]["cfg-scale"], "6.0")
        self.assertEqual(parser["qwen-image-2.1"]["width"], "512")
        self.assertEqual(parser["qwen-image-2.1"]["height"], "512")
        self.assertEqual(parser["qwen-image-2.1"]["offload-to-cpu"], "true")
        self.assertIn("mmproj", parser["qwen-image-2.1-edit"])
        self.assertEqual(parser["qwen-image-2.1-edit"]["width"], "512")
        self.assertEqual(parser["qwen-image-2.1-edit"]["height"], "512")
        self.assertEqual(parser["z-image-turbo"]["steps"], "8")
        self.assertEqual(parser["z-image-turbo"]["width"], "512")
        self.assertEqual(parser["flux-schnell"]["steps"], "4")
        self.assertEqual(parser["flux-schnell"]["width"], "512")

    def test_scripts_executable_and_help(self) -> None:
        for script_name in ("sd-installer", "sd-run"):
            script = SD_BACKEND_DIR / script_name
            self.assertTrue(script.is_file(), f"Missing {script}")
            self.assertTrue(os.access(script, os.X_OK), f"{script} is not executable")

            res = subprocess.run([str(script), "--help"], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"{script_name} --help failed: {res.stderr}")
            self.assertIn("Usage:", res.stdout)

    def test_sd_run_dry_run_presets_and_overrides(self) -> None:
        sd_run = SD_BACKEND_DIR / "sd-run"
        env = {**os.environ, "ZEROG_SD_MODELS_DIR": "/tmp/sd-models"}

        res_default = subprocess.run(
            [str(sd_run), "--prompt", "a red fox", "--output", "/tmp/fox.png", "--dry-run"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(res_default.returncode, 0, res_default.stderr)
        self.assertIn("--diffusion-model /tmp/sd-models/qwen_image_2.1-Q4_K.gguf", res_default.stdout)
        self.assertIn("--llm /tmp/sd-models/Qwen3VL-8B-Instruct-Q4_K_M.gguf", res_default.stdout)
        self.assertIn("--vae /tmp/sd-models/qwen_image_2.1_vae_bf16.safetensors", res_default.stdout)
        self.assertIn("--offload-to-cpu", res_default.stdout)
        self.assertIn("--steps 20", res_default.stdout)
        self.assertIn("--cfg-scale 6.0", res_default.stdout)
        self.assertIn("-W 512 -H 512", res_default.stdout)

        res_edit = subprocess.run(
            [
                str(sd_run),
                "--preset",
                "qwen-image-2.1-edit",
                "--prompt",
                "make sky sunset",
                "--output",
                "/tmp/edit.png",
                "--init-img",
                "/tmp/source.png",
                "--width",
                "768",
                "--height",
                "512",
                "--steps",
                "12",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(res_edit.returncode, 0, res_edit.stderr)
        self.assertIn("--llm_vision /tmp/sd-models/mmproj-Qwen3VL-8B-Instruct-F16.gguf", res_edit.stdout)
        self.assertIn("-r /tmp/source.png", res_edit.stdout)
        self.assertIn("-W 768 -H 512", res_edit.stdout)
        self.assertIn("--steps 12", res_edit.stdout)

        res_flux = subprocess.run(
            [
                str(sd_run),
                "--preset",
                "flux-schnell",
                "--prompt",
                "cyberpunk street",
                "--output",
                "/tmp/flux.png",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(res_flux.returncode, 0, res_flux.stderr)
        self.assertIn("--t5xxl /tmp/sd-models/t5xxl-Q4_K_M.gguf", res_flux.stdout)
        self.assertIn("--clip_l /tmp/sd-models/clip_l.safetensors", res_flux.stdout)
        self.assertIn("--steps 4", res_flux.stdout)

        res_turbo = subprocess.run(
            [
                str(sd_run),
                "--preset",
                "z-image-turbo",
                "--prompt",
                "a snowy cabin",
                "--output",
                "/tmp/turbo.png",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(res_turbo.returncode, 0, res_turbo.stderr)
        self.assertIn("--steps 8", res_turbo.stdout)
        self.assertIn("--offload-to-cpu", res_turbo.stdout)

    def test_sd_run_unknown_preset_fails(self) -> None:
        sd_run = SD_BACKEND_DIR / "sd-run"
        res = subprocess.run(
            [
                str(sd_run),
                "--preset",
                "nonexistent-preset",
                "--prompt",
                "hi",
                "--output",
                "/tmp/x.png",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("not found", res.stderr)

    def test_sd_run_models_home_precedence_and_xdg_fallback(self) -> None:
        sd_run = SD_BACKEND_DIR / "sd-run"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fake_home = tmp / "home"
            hf_home = tmp / "hf_cache"
            models_home = tmp / "zerog_models"
            xdg_data = tmp / "xdg_data"
            xdg_sd = xdg_data / "zerog" / "models" / "sd"
            xdg_sd.mkdir(parents=True)
            default_sd = fake_home / ".local" / "share" / "zerog" / "models" / "sd"

            fake_cli = tmp / "fake-sd-cli"
            fake_cli.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$*\"\n", encoding="utf-8")
            fake_cli.chmod(0o755)

            base_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(fake_home),
                "ZEROG_SD_CLI": str(fake_cli),
                # HF_HOME is strictly for Hugging Face / llama.cpp and must be ignored by sd-run.
                "HF_HOME": str(hf_home),
            }

            # 1) ZEROG_SD_MODELS_DIR beats ZEROG_MODELS_HOME and XDG_DATA_HOME
            res_explicit = subprocess.run(
                [str(sd_run), "--prompt", "fox", "--output", str(tmp / "o1.png"), "--dry-run"],
                capture_output=True,
                text=True,
                env={
                    **base_env,
                    "ZEROG_SD_MODELS_DIR": "/explicit/sd",
                    "ZEROG_MODELS_HOME": str(models_home),
                    "XDG_DATA_HOME": str(xdg_data),
                },
                check=False,
            )
            self.assertEqual(res_explicit.returncode, 0, res_explicit.stderr)
            self.assertIn("/explicit/sd/qwen_image_2.1-Q4_K.gguf", res_explicit.stdout)

            # 2) ZEROG_MODELS_HOME resolves to $ZEROG_MODELS_HOME/sd in --dry-run even if XDG dir exists
            res_models_dry = subprocess.run(
                [str(sd_run), "--prompt", "fox", "--output", str(tmp / "o2.png"), "--dry-run"],
                capture_output=True,
                text=True,
                env={**base_env, "ZEROG_MODELS_HOME": str(models_home), "XDG_DATA_HOME": str(xdg_data)},
                check=False,
            )
            self.assertEqual(res_models_dry.returncode, 0, res_models_dry.stderr)
            self.assertIn(f"{models_home}/sd/qwen_image_2.1-Q4_K.gguf", res_models_dry.stdout)

            # 3) At runtime (not --dry-run), fall back to XDG dir if $ZEROG_MODELS_HOME/sd doesn't exist
            res_runtime_fallback = subprocess.run(
                [str(sd_run), "--prompt", "fox", "--output", str(tmp / "o3.png")],
                capture_output=True,
                text=True,
                env={**base_env, "ZEROG_MODELS_HOME": str(models_home), "XDG_DATA_HOME": str(xdg_data)},
                check=False,
            )
            self.assertEqual(res_runtime_fallback.returncode, 0, res_runtime_fallback.stderr)
            self.assertIn(f"{xdg_sd}/qwen_image_2.1-Q4_K.gguf", res_runtime_fallback.stdout)

            # 4) Once $ZEROG_MODELS_HOME/sd exists, runtime uses it instead of XDG dir
            models_sd = models_home / "sd"
            models_sd.mkdir(parents=True)
            res_runtime_present = subprocess.run(
                [str(sd_run), "--prompt", "fox", "--output", str(tmp / "o4.png")],
                capture_output=True,
                text=True,
                env={**base_env, "ZEROG_MODELS_HOME": str(models_home), "XDG_DATA_HOME": str(xdg_data)},
                check=False,
            )
            self.assertEqual(res_runtime_present.returncode, 0, res_runtime_present.stderr)
            self.assertIn(f"{models_sd}/qwen_image_2.1-Q4_K.gguf", res_runtime_present.stdout)

            # 5) Without ZEROG_SD_MODELS_DIR or ZEROG_MODELS_HOME, HF_HOME is ignored; use XDG_DATA_HOME then ~/.local/share
            res_xdg = subprocess.run(
                [str(sd_run), "--prompt", "fox", "--output", str(tmp / "o5.png"), "--dry-run"],
                capture_output=True,
                text=True,
                env={**base_env, "XDG_DATA_HOME": str(xdg_data)},
                check=False,
            )
            self.assertEqual(res_xdg.returncode, 0, res_xdg.stderr)
            self.assertIn(f"{xdg_sd}/qwen_image_2.1-Q4_K.gguf", res_xdg.stdout)

            res_default = subprocess.run(
                [str(sd_run), "--prompt", "fox", "--output", str(tmp / "o6.png"), "--dry-run"],
                capture_output=True,
                text=True,
                env=base_env,
                check=False,
            )
            self.assertEqual(res_default.returncode, 0, res_default.stderr)
            self.assertIn(f"{default_sd}/qwen_image_2.1-Q4_K.gguf", res_default.stdout)


class TestMediaModule(unittest.TestCase):
    def test_unload_llama_vram_unloads_only_loaded_models(self) -> None:
        seen_requests: list[tuple[str, str, bytes | None]] = []

        def fake_urlopen(req, timeout=5.0):
            seen_requests.append((req.get_method(), req.full_url, req.data))
            if req.get_method() == "GET":
                return _FakeHTTPResponse(
                    {
                        "data": [
                            {"id": "gemma-4-26b", "status": {"value": "loaded"}},
                            {"id": "qwen-3.6-35b", "status": {"value": "unloaded"}},
                            {"id": "nomic-embed", "status": {"value": "loaded"}},
                        ]
                    }
                )
            return _FakeHTTPResponse({"status": "ok"})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            unloaded = unload_llama_vram("http://127.0.0.1:1234/v1")

        self.assertEqual(unloaded, ["gemma-4-26b", "nomic-embed"])
        self.assertEqual(seen_requests[0][1], "http://127.0.0.1:1234/v1/models")
        self.assertEqual(seen_requests[1][0], "POST")
        self.assertEqual(seen_requests[1][1], "http://127.0.0.1:1234/models/unload")
        self.assertEqual(json.loads(seen_requests[1][2].decode("utf-8")), {"model": "gemma-4-26b"})
        self.assertEqual(seen_requests[2][1], "http://127.0.0.1:1234/models/unload")

    def test_unload_llama_vram_root_url_and_unreachable(self) -> None:
        seen_urls: list[str] = []

        def fake_urlopen(req, timeout=5.0):
            seen_urls.append(req.full_url)
            return _FakeHTTPResponse({"data": [{"id": "m1", "status": {"value": "loaded"}}]})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            unloaded = unload_llama_vram("http://localhost:1234")
        self.assertEqual(unloaded, ["m1"])
        self.assertEqual(seen_urls, ["http://localhost:1234/v1/models", "http://localhost:1234/models/unload"])

        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("connection refused")):
            self.assertEqual(unload_llama_vram("http://127.0.0.1:1234/v1"), [])

    def test_find_backend_script(self) -> None:
        script = find_backend_script("sd-cpp", "sd-run", cwd=REPO_ROOT / "tests")
        self.assertIsNotNone(script)
        self.assertEqual(script.resolve(), (SD_BACKEND_DIR / "sd-run").resolve())
        self.assertIsNone(find_backend_script("sd-cpp", "no-such-script", cwd=REPO_ROOT))

    def test_run_image_generation_with_unload_and_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "nested" / "cat.png"
            init_img = Path(tmpdir) / "ref.png"

            with (
                patch("zerog.media.unload_llama_vram", return_value=["gemma-4-26b"]) as mock_unload,
                patch("subprocess.run") as mock_run,
            ):
                mock_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")
                result = run_image_generation(
                    "a studio photo of a cat",
                    out_path,
                    preset="qwen-image-2.1-edit",
                    width=768,
                    height=512,
                    steps=16,
                    input_image=init_img,
                    base_url="http://127.0.0.1:1234/v1",
                    auto_unload_llm=True,
                    cwd=REPO_ROOT,
                )

            mock_unload.assert_called_once_with("http://127.0.0.1:1234/v1")
            mock_run.assert_called_once()
            cmd = mock_run.call_args.args[0]
            self.assertTrue(cmd[0].endswith("sd-run"))
            self.assertEqual(
                cmd[1:],
                [
                    "--prompt",
                    "a studio photo of a cat",
                    "--output",
                    str(out_path),
                    "--preset",
                    "qwen-image-2.1-edit",
                    "--width",
                    "768",
                    "--height",
                    "512",
                    "--steps",
                    "16",
                    "--init-img",
                    str(init_img),
                ],
            )
            self.assertIsInstance(result, MediaResult)
            self.assertTrue(result.ok)
            self.assertEqual(result.output_path, out_path)
            self.assertEqual(result.unloaded_models, ("gemma-4-26b",))
            self.assertTrue(out_path.parent.is_dir())

    def test_run_image_generation_missing_binary_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "out.png"
            with (
                patch("zerog.media.find_backend_script", return_value=None),
                patch("shutil.which", return_value=None),
                patch("pathlib.Path.is_file", return_value=False),
            ):
                result = run_image_generation("hello", out_path, binary="missing-sd-bin")

            self.assertFalse(result.ok)
            self.assertIsNone(result.output_path)
            self.assertIn("zerog server sd install", result.message)

    def test_run_image_generation_sd_cli_fallback_and_nonzero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "out.png"
            fake_cli = Path(tmpdir) / "sd-cli"
            fake_cli.write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            with (
                patch("zerog.media.find_backend_script", return_value=None),
                patch("shutil.which", side_effect=lambda name: str(fake_cli) if name == "sd-cli" else None),
                patch("subprocess.run") as mock_run,
            ):
                mock_run.return_value = MagicMock(returncode=2, stdout="", stderr="Vulkan OOM")
                result = run_image_generation("hello", out_path, width=512, height=512, steps=10)

            cmd = mock_run.call_args.args[0]
            self.assertEqual(
                cmd,
                [str(fake_cli), "-p", "hello", "-o", str(out_path), "-W", "512", "-H", "512", "--offload-to-cpu", "--steps", "10"],
            )
            self.assertFalse(result.ok)
            self.assertIn("exit code 2", result.message)
            self.assertIn("Vulkan OOM", result.message)

    def test_run_3d_generation_contract_and_missing_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            in_img = Path(tmpdir) / "chair.png"
            out_glb = Path(tmpdir) / "chair.glb"
            fake_wrapper = Path(tmpdir) / "trellis-run"
            fake_wrapper.write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            with (
                patch("zerog.media.unload_llama_vram", return_value=["qwen-3.6-35b"]) as mock_unload,
                patch("zerog.media.find_backend_script", return_value=fake_wrapper),
                patch("subprocess.run") as mock_run,
            ):
                mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
                result = run_3d_generation(
                    in_img,
                    out_glb,
                    preset="trellis2-fast",
                    faces=50000,
                    resolution=512,
                    pbr=False,
                    base_url="http://127.0.0.1:1234/v1",
                    auto_unload_llm=True,
                )

            mock_unload.assert_called_once_with("http://127.0.0.1:1234/v1")
            cmd = mock_run.call_args.args[0]
            self.assertEqual(
                cmd,
                [
                    str(fake_wrapper),
                    "--input",
                    str(in_img),
                    "--output",
                    str(out_glb),
                    "--preset",
                    "trellis2-fast",
                    "--faces",
                    "50000",
                    "--resolution",
                    "512",
                    "--no-pbr",
                ],
            )
            self.assertTrue(result.ok)
            self.assertEqual(result.output_path, out_glb)
            self.assertEqual(result.unloaded_models, ("qwen-3.6-35b",))

            with (
                patch("zerog.media.find_backend_script", return_value=None),
                patch("shutil.which", return_value=None),
            ):
                missing = run_3d_generation(in_img, out_glb, binary="nonexistent-trellis")
            self.assertFalse(missing.ok)
            self.assertIn("zerog server trellis install", missing.message)

    def test_make_tools_metadata_and_output_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            gen_dir = Path(tmpdir) / "assets" / "generated"
            img_tool = make_generate_image_tool(
                output_dir=gen_dir,
                base_url="http://127.0.0.1:1234/v1",
                cwd=REPO_ROOT,
            )
            mesh_tool = make_generate_3d_tool(
                output_dir=gen_dir,
                base_url="http://127.0.0.1:1234/v1",
                cwd=REPO_ROOT,
            )

            self.assertEqual(img_tool.__name__, "generate_image")
            self.assertIn("Args:", img_tool.__doc__ or "")
            self.assertIn("default 512", img_tool.__doc__ or "")
            self.assertEqual(mesh_tool.__name__, "generate_3d")
            self.assertIn("Args:", mesh_tool.__doc__ or "")

            with patch("zerog.media.run_image_generation") as mock_img:
                mock_img.return_value = MediaResult(
                    ok=True,
                    output_path=gen_dir / "hero.png",
                    duration_s=3.45,
                    unloaded_models=("gemma-4-26b",),
                    command=("sd-run",),
                    message="ok",
                )
                report = img_tool("hero portrait", output_path="hero.png")

            self.assertEqual(mock_img.call_args.args[1], gen_dir / "hero.png")
            self.assertEqual(mock_img.call_args.kwargs["width"], 512)
            self.assertEqual(mock_img.call_args.kwargs["height"], 512)
            self.assertIn(str(gen_dir / "hero.png"), report)
            self.assertIn("3.45s", report)
            self.assertIn("gemma-4-26b", report)

            with patch("zerog.media.run_3d_generation") as mock_3d:
                mock_3d.return_value = MediaResult(
                    ok=False,
                    output_path=None,
                    duration_s=0.12,
                    unloaded_models=(),
                    command=("trellis-run",),
                    message="Install it with `zerog server trellis install`.",
                )
                report_3d = mesh_tool("hero.png")

            self.assertTrue(str(mock_3d.call_args.args[1]).startswith(str(gen_dir)))
            self.assertTrue(str(mock_3d.call_args.args[1]).endswith(".glb"))
            self.assertIn("failed", report_3d)
            self.assertIn("zerog server trellis install", report_3d)

    def test_format_voxcpm_text_no_space_after_paren(self) -> None:
        self.assertEqual(_format_voxcpm_text("Olá!", None), "Olá!")
        self.assertEqual(_format_voxcpm_text("Olá!", "   "), "Olá!")
        self.assertEqual(
            _format_voxcpm_text("Olá aventureiro!", "  warm deep voice  "),
            "(warm deep voice)Olá aventureiro!",
        )

    def test_run_audio_generation_wrapper_modes_and_unload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_wav = Path(tmpdir) / "nested" / "line.wav"
            ref_wav = Path(tmpdir) / "ref.wav"
            fake_wrapper = Path(tmpdir) / "audio-run"
            fake_wrapper.write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            with (
                patch("zerog.media.unload_llama_vram", return_value=["gemma-4-26b"]) as mock_unload,
                patch("zerog.media.find_backend_script", return_value=fake_wrapper),
                patch("subprocess.run") as mock_run,
            ):
                mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
                result = run_audio_generation(
                    "Olá aventureiro!",
                    out_wav,
                    preset="voxcpm2-f16",
                    control="  warm deep voice  ",
                    ref_audio=ref_wav,
                    steps=12,
                    cfg=2.5,
                    base_url="http://127.0.0.1:1234/v1",
                    auto_unload_llm=True,
                )

            mock_unload.assert_called_once_with("http://127.0.0.1:1234/v1")
            cmd = mock_run.call_args.args[0]
            self.assertEqual(
                cmd,
                [
                    str(fake_wrapper),
                    "--text",
                    "Olá aventureiro!",
                    "--output",
                    str(out_wav),
                    "--preset",
                    "voxcpm2-f16",
                    "--control",
                    "warm deep voice",
                    "--ref-audio",
                    str(ref_wav),
                    "--steps",
                    "12",
                    "--cfg",
                    "2.5",
                ],
            )
            self.assertTrue(result.ok)
            self.assertEqual(result.output_path, out_wav)
            self.assertEqual(result.unloaded_models, ("gemma-4-26b",))
            self.assertTrue(out_wav.parent.is_dir())

            # Continuation cloning via wrapper passes --ref-text
            with (
                patch("zerog.media.find_backend_script", return_value=fake_wrapper),
                patch("subprocess.run") as mock_run,
            ):
                mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
                cont = run_audio_generation(
                    "A taverna fica ali.",
                    out_wav,
                    ref_audio=ref_wav,
                    ref_text="Transcrição.",
                    auto_unload_llm=False,
                )
            self.assertTrue(cont.ok)
            self.assertEqual(
                mock_run.call_args.args[0],
                [
                    str(fake_wrapper),
                    "--text",
                    "A taverna fica ali.",
                    "--output",
                    str(out_wav),
                    "--preset",
                    "voxcpm2",
                    "--ref-audio",
                    str(ref_wav),
                    "--ref-text",
                    "Transcrição.",
                ],
            )

    def test_run_audio_generation_audiocpp_cli_fallback_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_wav = Path(tmpdir) / "out.wav"
            ref_wav = Path(tmpdir) / "ref.wav"
            fake_cli = Path(tmpdir) / "audiocpp_cli"
            fake_cli.write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            # Empty text, control+ref_text, and ref_text without ref_audio fail BEFORE unloading VRAM
            with patch("zerog.media.unload_llama_vram") as mock_unload:
                empty_res = run_audio_generation("   ", out_wav, base_url="http://127.0.0.1:1234/v1")
                combo_res = run_audio_generation(
                    "hi",
                    out_wav,
                    control="deep voice",
                    ref_audio=ref_wav,
                    ref_text="transcript",
                    base_url="http://127.0.0.1:1234/v1",
                )
                ref_only_res = run_audio_generation(
                    "hi",
                    out_wav,
                    ref_text="transcript",
                    base_url="http://127.0.0.1:1234/v1",
                )
            mock_unload.assert_not_called()
            self.assertFalse(empty_res.ok)
            self.assertIn("empty", empty_res.message.lower())
            self.assertFalse(combo_res.ok)
            self.assertIn("control", combo_res.message.lower())
            self.assertIn("ref_text", combo_res.message.lower())
            self.assertFalse(ref_only_res.ok)
            self.assertIn("ref_audio", ref_only_res.message.lower())
            self.assertIn("ref_text", ref_only_res.message.lower())

            # Direct audiocpp_cli fallback for Voice Design verifies NO space after ')'
            with (
                patch("zerog.media.find_backend_script", return_value=None),
                patch(
                    "shutil.which",
                    side_effect=lambda name: str(fake_cli) if name == "audiocpp_cli" else None,
                ),
                patch("subprocess.run") as mock_run,
            ):
                mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
                vd_res = run_audio_generation(
                    "Olá!",
                    out_wav,
                    control="  calm narrator  ",
                    steps=10,
                    cfg=2.0,
                )
            self.assertTrue(vd_res.ok)
            self.assertEqual(
                mock_run.call_args.args[0],
                [
                    str(fake_cli),
                    "--task",
                    "tts",
                    "--family",
                    "voxcpm2",
                    "--backend",
                    "vulkan",
                    "--text",
                    "(calm narrator)Olá!",
                    "--out",
                    str(out_wav),
                    "--num-inference-steps",
                    "10",
                    "--guidance-scale",
                    "2.0",
                ],
            )

            # Direct audiocpp_cli fallback for Continuation Cloning passes ultimate_clone=true
            with (
                patch("zerog.media.find_backend_script", return_value=None),
                patch(
                    "shutil.which",
                    side_effect=lambda name: str(fake_cli) if name == "audiocpp_cli" else None,
                ),
                patch("subprocess.run") as mock_run,
            ):
                mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
                cont_res = run_audio_generation(
                    "Próxima frase.",
                    out_wav,
                    ref_audio=ref_wav,
                    ref_text="Referência.",
                )
            self.assertTrue(cont_res.ok)
            self.assertEqual(
                mock_run.call_args.args[0],
                [
                    str(fake_cli),
                    "--task",
                    "tts",
                    "--family",
                    "voxcpm2",
                    "--backend",
                    "vulkan",
                    "--text",
                    "Próxima frase.",
                    "--out",
                    str(out_wav),
                    "--voice-ref",
                    str(ref_wav),
                    "--reference-text",
                    "Referência.",
                    "--request-option",
                    "ultimate_clone=true",
                ],
            )

    def test_run_audio_generation_missing_binary_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_wav = Path(tmpdir) / "out.wav"
            with (
                patch("zerog.media.find_backend_script", return_value=None),
                patch("shutil.which", return_value=None),
                patch("pathlib.Path.is_file", return_value=False),
            ):
                result = run_audio_generation("Olá!", out_wav, binary="missing-audio-bin")

            self.assertFalse(result.ok)
            self.assertIsNone(result.output_path)
            self.assertIn("zerog server audio install", result.message)

    def test_make_generate_audio_tool_metadata_defaults_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            gen_dir = Path(tmpdir) / "assets" / "generated"
            audio_tool = make_generate_audio_tool(
                output_dir=gen_dir,
                default_preset="voxcpm2-f16",
                default_steps=14,
                default_cfg=2.2,
                base_url="http://127.0.0.1:1234/v1",
                cwd=REPO_ROOT,
            )

            self.assertEqual(audio_tool.__name__, "generate_audio")
            self.assertIn("Args:", audio_tool.__doc__ or "")

            with patch("zerog.media.run_audio_generation") as mock_audio:
                mock_audio.return_value = MediaResult(
                    ok=True,
                    output_path=gen_dir / "guard.wav",
                    duration_s=2.34,
                    unloaded_models=("gemma-4-26b",),
                    command=("audio-run",),
                    message="ok",
                )
                report = audio_tool(
                    "Olá aventureiro!",
                    control="deep guard voice",
                    output_path="guard.wav",
                )

            self.assertEqual(mock_audio.call_args.args[0], "Olá aventureiro!")
            self.assertEqual(mock_audio.call_args.args[1], gen_dir / "guard.wav")
            self.assertEqual(mock_audio.call_args.kwargs["preset"], "voxcpm2-f16")
            self.assertEqual(mock_audio.call_args.kwargs["control"], "deep guard voice")
            self.assertEqual(mock_audio.call_args.kwargs["steps"], 14)
            self.assertEqual(mock_audio.call_args.kwargs["cfg"], 2.2)
            self.assertIn("Audio generation succeeded.", report)
            self.assertIn(str(gen_dir / "guard.wav"), report)
            self.assertIn("2.34s", report)
            self.assertIn("gemma-4-26b", report)

            with patch("zerog.media.run_audio_generation") as mock_audio_fail:
                mock_audio_fail.return_value = MediaResult(
                    ok=False,
                    output_path=None,
                    duration_s=0.05,
                    unloaded_models=(),
                    command=(),
                    message="Install it with `zerog server audio install`.",
                )
                fail_report = audio_tool("Teste.")

            self.assertTrue(str(mock_audio_fail.call_args.args[1]).startswith(str(gen_dir)))
            self.assertTrue(str(mock_audio_fail.call_args.args[1]).endswith(".wav"))
            self.assertIn("failed", fail_report)
            self.assertIn("zerog server audio install", fail_report)


if __name__ == "__main__":
    unittest.main()
