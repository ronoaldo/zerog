"""Unit tests for the audio.cpp (VoxCPM2) Vulkan backend scripts and presets."""

from __future__ import annotations

import configparser
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backends" / "audio-cpp"
UTILS_SH = BACKEND_DIR / "utils.sh"
INSTALLER = BACKEND_DIR / "audio-installer"
MODELS_INI = BACKEND_DIR / "audio-models.ini"
RUN_SCRIPT = BACKEND_DIR / "audio-run"


class TestAudioBackend(unittest.TestCase):
    def test_files_exist_and_executable_permissions(self) -> None:
        self.assertTrue(UTILS_SH.is_file(), f"Missing {UTILS_SH}")
        self.assertTrue(MODELS_INI.is_file(), f"Missing {MODELS_INI}")
        self.assertTrue(INSTALLER.is_file(), f"Missing {INSTALLER}")
        self.assertTrue(RUN_SCRIPT.is_file(), f"Missing {RUN_SCRIPT}")

        self.assertTrue(
            os.access(INSTALLER, os.X_OK),
            f"{INSTALLER} must be executable",
        )
        self.assertTrue(
            os.access(RUN_SCRIPT, os.X_OK),
            f"{RUN_SCRIPT} must be executable",
        )

    def test_audio_models_ini_parses_cleanly_with_all_presets(self) -> None:
        parser = configparser.ConfigParser(default_section="*", interpolation=None)
        read_files = parser.read(MODELS_INI, encoding="utf-8")
        self.assertEqual(read_files, [str(MODELS_INI)])

        expected_sections = {"voxcpm2", "voxcpm2-q8", "voxcpm2-f16"}
        self.assertEqual(set(parser.sections()), expected_sections)

        for section_name in expected_sections:
            sec = parser[section_name]
            self.assertEqual(sec["family"], "voxcpm2")
            self.assertEqual(sec["task"], "tts")
            self.assertEqual(sec["backend"], "vulkan")
            self.assertEqual(sec["hf-repo"], "audio-cpp/audio.cpp-gguf")
            self.assertEqual(sec.getint("steps"), 10)
            self.assertEqual(sec.getfloat("cfg"), 2.0)

        self.assertEqual(parser["voxcpm2"]["hf-file"], "VoxCPM2-GGUF/voxcpm2-q8_0.gguf")
        self.assertEqual(parser["voxcpm2-q8"]["hf-file"], "VoxCPM2-GGUF/voxcpm2-q8_0.gguf")
        self.assertEqual(parser["voxcpm2-f16"]["hf-file"], "VoxCPM2-GGUF/voxcpm2-bf16.gguf")

    def test_audio_installer_help_exits_zero(self) -> None:
        proc = subprocess.run(
            [str(INSTALLER), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("audio-installer", proc.stdout)
        self.assertIn("--list", proc.stdout)
        self.assertIn("--use", proc.stdout)
        self.assertIn("--remove", proc.stdout)
        self.assertIn("--check-only", proc.stdout)

    def test_audio_run_help_exits_zero(self) -> None:
        proc = subprocess.run(
            [str(RUN_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("audio-run", proc.stdout)
        self.assertIn("--text", proc.stdout)
        self.assertIn("--output", proc.stdout)
        self.assertIn("--preset", proc.stdout)
        self.assertIn("--control", proc.stdout)
        self.assertIn("--ref-audio", proc.stdout)
        self.assertIn("--ref-text", proc.stdout)
        self.assertIn("--steps", proc.stdout)
        self.assertIn("--cfg", proc.stdout)
        self.assertIn("--backend", proc.stdout)
        self.assertIn("--dry-run", proc.stdout)

    def _run_dry(
        self,
        extra_args: list[str],
        env_overrides: dict[str, str] | None = None,
        *,
        text: str = "Olá aventureiro!",
        output: str = "out.wav",
    ) -> list[str]:
        env = os.environ.copy()
        env["ZEROG_AUDIO_BIN"] = "audiocpp_cli"
        env["ZEROG_AUDIO_MODELS_DIR"] = "/opt/models/audio"
        if env_overrides:
            env.update(env_overrides)
        cmd = [
            str(RUN_SCRIPT),
            "--text",
            text,
            "--output",
            output,
            "--dry-run",
            *extra_args,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        return shlex.split(proc.stdout.strip())

    def test_audio_run_dry_run_plain_tts_default_preset(self) -> None:
        tokens = self._run_dry([])
        self.assertEqual(tokens[0], "audiocpp_cli")
        self.assertEqual(tokens[tokens.index("--task") + 1], "tts")
        self.assertEqual(tokens[tokens.index("--family") + 1], "voxcpm2")
        self.assertEqual(
            tokens[tokens.index("--model") + 1],
            "/opt/models/audio/VoxCPM2-GGUF/voxcpm2-q8_0.gguf",
        )
        self.assertEqual(tokens[tokens.index("--backend") + 1], "vulkan")
        self.assertEqual(tokens[tokens.index("--text") + 1], "Olá aventureiro!")
        self.assertEqual(tokens[tokens.index("--num-inference-steps") + 1], "10")
        self.assertEqual(tokens[tokens.index("--guidance-scale") + 1], "2.0")
        self.assertEqual(tokens[tokens.index("--out") + 1], "out.wav")
        self.assertIn("--metrics", tokens)
        self.assertNotIn("--voice-ref", tokens)
        self.assertNotIn("--reference-text", tokens)
        self.assertNotIn("--request-option", tokens)

    def test_audio_run_dry_run_voice_design_no_space_after_paren(self) -> None:
        tokens = self._run_dry(
            ["--control", "  Middle-aged male guard, warm deep voice  "],
            text="Olá aventureiro!",
        )
        expected = "(Middle-aged male guard, warm deep voice)Olá aventureiro!"
        actual = tokens[tokens.index("--text") + 1]
        self.assertEqual(actual, expected)
        # Explicitly verify NO space after closing parenthesis
        self.assertFalse(actual.split(")", 1)[1].startswith(" "))
        self.assertNotIn("--voice-ref", tokens)
        self.assertNotIn("--reference-text", tokens)

    def test_audio_run_dry_run_controllable_voice_cloning(self) -> None:
        tokens = self._run_dry(
            ["--ref-audio", "ref.wav", "--voice", "warm, calm voice"],
            text="Seja bem-vindo!",
        )
        self.assertEqual(tokens[tokens.index("--voice-ref") + 1], "ref.wav")
        self.assertEqual(tokens[tokens.index("--text") + 1], "(warm, calm voice)Seja bem-vindo!")
        self.assertNotIn("--reference-text", tokens)
        self.assertNotIn("ultimate_clone=true", tokens)

    def test_audio_run_dry_run_continuation_voice_cloning(self) -> None:
        tokens = self._run_dry(
            ["--ref-audio", "ref.wav", "--ref-text", "Transcrição de referência."],
            text="A taverna fica ali.",
        )
        self.assertEqual(tokens[tokens.index("--voice-ref") + 1], "ref.wav")
        self.assertEqual(tokens[tokens.index("--reference-text") + 1], "Transcrição de referência.")
        self.assertEqual(tokens[tokens.index("--text") + 1], "A taverna fica ali.")
        self.assertEqual(tokens[tokens.index("--request-option") + 1], "ultimate_clone=true")

    def test_audio_run_dry_run_presets_and_overrides(self) -> None:
        tokens_q8 = self._run_dry(["--preset", "voxcpm2-q8"])
        self.assertEqual(
            tokens_q8[tokens_q8.index("--model") + 1],
            "/opt/models/audio/VoxCPM2-GGUF/voxcpm2-q8_0.gguf",
        )

        tokens_f16 = self._run_dry(
            ["--preset", "voxcpm2-f16", "--steps", "16", "--cfg", "2.5", "--backend", "cpu"]
        )
        self.assertEqual(
            tokens_f16[tokens_f16.index("--model") + 1],
            "/opt/models/audio/VoxCPM2-GGUF/voxcpm2-bf16.gguf",
        )
        self.assertEqual(tokens_f16[tokens_f16.index("--num-inference-steps") + 1], "16")
        self.assertEqual(tokens_f16[tokens_f16.index("--guidance-scale") + 1], "2.5")
        self.assertEqual(tokens_f16[tokens_f16.index("--backend") + 1], "cpu")

    def test_audio_run_rejects_invalid_combinations_and_args(self) -> None:
        # --control + --ref-text is invalid
        res_combo = subprocess.run(
            [
                str(RUN_SCRIPT),
                "--text",
                "hi",
                "--output",
                "out.wav",
                "--ref-audio",
                "ref.wav",
                "--ref-text",
                "transcript",
                "--control",
                "warm voice",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(res_combo.returncode, 0)
        self.assertIn("Cannot combine --control with --ref-text", res_combo.stderr)

        # --ref-text without --ref-audio is invalid
        res_ref_text = subprocess.run(
            [
                str(RUN_SCRIPT),
                "--text",
                "hi",
                "--output",
                "out.wav",
                "--ref-text",
                "transcript",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(res_ref_text.returncode, 0)
        self.assertIn("--ref-text requires --ref-audio", res_ref_text.stderr)

        # Unknown preset
        res_preset = subprocess.run(
            [
                str(RUN_SCRIPT),
                "--text",
                "hi",
                "--output",
                "out.wav",
                "--preset",
                "no-such-preset",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(res_preset.returncode, 0)
        self.assertIn("not found", res_preset.stderr)

    def test_audio_installer_local_version_management(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            install_base = tmp / "audio.cpp"
            bin_dir = tmp / "bin"
            v1_dir = install_base / "v0.9.8"
            v2_dir = install_base / "v0.9.9"
            v1_dir.mkdir(parents=True)
            v2_dir.mkdir(parents=True)

            for ver_dir, include_server in ((v1_dir, True), (v2_dir, False)):
                cli = ver_dir / "audiocpp_cli"
                cli.write_text("#!/usr/bin/env bash\necho 'audio.cpp 0.9.x'\n", encoding="utf-8")
                cli.chmod(0o755)
                if include_server:
                    srv = ver_dir / "audiocpp_server"
                    srv.write_text("#!/usr/bin/env bash\necho audiocpp_server\n", encoding="utf-8")
                    srv.chmod(0o755)

            env = os.environ.copy()
            env["ZEROG_AUDIO_INSTALL_BASE"] = str(install_base)
            env["ZEROG_BIN_DIR"] = str(bin_dir)

            # Switch to v0.9.8 (has both audiocpp_cli and audiocpp_server)
            use_v1 = subprocess.run(
                [str(INSTALLER), "--use", "v0.9.8"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(use_v1.returncode, 0, msg=use_v1.stderr)
            self.assertEqual((bin_dir / "audiocpp_cli").resolve(), (v1_dir / "audiocpp_cli").resolve())
            self.assertEqual((bin_dir / "audiocpp_server").resolve(), (v1_dir / "audiocpp_server").resolve())

            # List shows v0.9.8 active
            listed = subprocess.run(
                [str(INSTALLER), "--list"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(listed.returncode, 0, msg=listed.stderr)
            self.assertIn("v0.9.8", listed.stdout)
            self.assertIn("(active)", listed.stdout)

            # Switch to 0.9.9 (normalizes to v0.9.9 and removes stale audiocpp_server symlink)
            use_v2 = subprocess.run(
                [str(INSTALLER), "--use", "0.9.9"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(use_v2.returncode, 0, msg=use_v2.stderr)
            self.assertEqual((bin_dir / "audiocpp_cli").resolve(), (v2_dir / "audiocpp_cli").resolve())
            self.assertFalse((bin_dir / "audiocpp_server").exists())

            # Remove active v0.9.9 cleans up symlink and directory
            removed = subprocess.run(
                [str(INSTALLER), "--remove", "v0.9.9"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(removed.returncode, 0, msg=removed.stderr)
            self.assertFalse(v2_dir.exists())
            self.assertFalse((bin_dir / "audiocpp_cli").exists())

    def test_audio_run_models_home_precedence_and_xdg_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fake_home = tmp / "home"
            hf_home = tmp / "hf_cache"
            models_home = tmp / "zerog_models"
            xdg_data = tmp / "xdg_data"
            xdg_audio = xdg_data / "zerog" / "models" / "audio"
            xdg_audio.mkdir(parents=True)
            default_audio = fake_home / ".local" / "share" / "zerog" / "models" / "audio"

            # Create fake model file in xdg_audio and models_home/audio for runtime checks
            (xdg_audio / "VoxCPM2-GGUF").mkdir(parents=True)
            (xdg_audio / "VoxCPM2-GGUF" / "voxcpm2-q8_0.gguf").write_bytes(b"GGUF")

            fake_cli = tmp / "fake-audiocpp-cli"
            fake_cli.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$*\"\n", encoding="utf-8")
            fake_cli.chmod(0o755)

            base_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(fake_home),
                "ZEROG_AUDIO_BIN": str(fake_cli),
                # HF_HOME is strictly for Hugging Face / llama.cpp and must be ignored by audio-run.
                "HF_HOME": str(hf_home),
            }

            # 1) ZEROG_AUDIO_MODELS_DIR beats ZEROG_MODELS_HOME and XDG_DATA_HOME
            res_explicit = subprocess.run(
                [str(RUN_SCRIPT), "--text", "hi", "--output", str(tmp / "o1.wav"), "--dry-run"],
                capture_output=True,
                text=True,
                env={
                    **base_env,
                    "ZEROG_AUDIO_MODELS_DIR": "/explicit/audio",
                    "ZEROG_MODELS_HOME": str(models_home),
                    "XDG_DATA_HOME": str(xdg_data),
                },
                check=False,
            )
            self.assertEqual(res_explicit.returncode, 0, res_explicit.stderr)
            self.assertIn(
                "--model /explicit/audio/VoxCPM2-GGUF/voxcpm2-q8_0.gguf",
                res_explicit.stdout,
            )

            # 2) ZEROG_MODELS_HOME resolves to $ZEROG_MODELS_HOME/audio in --dry-run even if XDG dir exists
            res_models_dry = subprocess.run(
                [str(RUN_SCRIPT), "--text", "hi", "--output", str(tmp / "o2.wav"), "--dry-run"],
                capture_output=True,
                text=True,
                env={**base_env, "ZEROG_MODELS_HOME": str(models_home), "XDG_DATA_HOME": str(xdg_data)},
                check=False,
            )
            self.assertEqual(res_models_dry.returncode, 0, res_models_dry.stderr)
            self.assertIn(
                f"--model {models_home}/audio/VoxCPM2-GGUF/voxcpm2-q8_0.gguf",
                res_models_dry.stdout,
            )

            # 3) At runtime (not --dry-run), fall back to XDG dir if $ZEROG_MODELS_HOME/audio doesn't exist
            res_runtime_fallback = subprocess.run(
                [str(RUN_SCRIPT), "--text", "hi", "--output", str(tmp / "o3.wav")],
                capture_output=True,
                text=True,
                env={**base_env, "ZEROG_MODELS_HOME": str(models_home), "XDG_DATA_HOME": str(xdg_data)},
                check=False,
            )
            self.assertEqual(res_runtime_fallback.returncode, 0, res_runtime_fallback.stderr)
            self.assertIn(
                f"--model {xdg_audio}/VoxCPM2-GGUF/voxcpm2-q8_0.gguf",
                res_runtime_fallback.stdout,
            )

            # 4) Once $ZEROG_MODELS_HOME/audio exists, runtime uses it
            models_audio = models_home / "audio"
            (models_audio / "VoxCPM2-GGUF").mkdir(parents=True)
            (models_audio / "VoxCPM2-GGUF" / "voxcpm2-q8_0.gguf").write_bytes(b"GGUF")
            res_runtime_present = subprocess.run(
                [str(RUN_SCRIPT), "--text", "hi", "--output", str(tmp / "o4.wav")],
                capture_output=True,
                text=True,
                env={**base_env, "ZEROG_MODELS_HOME": str(models_home), "XDG_DATA_HOME": str(xdg_data)},
                check=False,
            )
            self.assertEqual(res_runtime_present.returncode, 0, res_runtime_present.stderr)
            self.assertIn(
                f"--model {models_audio}/VoxCPM2-GGUF/voxcpm2-q8_0.gguf",
                res_runtime_present.stdout,
            )

            # 5) Without ZEROG_AUDIO_MODELS_DIR or ZEROG_MODELS_HOME, HF_HOME is ignored; use XDG_DATA_HOME then ~/.local/share
            res_xdg = subprocess.run(
                [str(RUN_SCRIPT), "--text", "hi", "--output", str(tmp / "o5.wav"), "--dry-run"],
                capture_output=True,
                text=True,
                env={**base_env, "XDG_DATA_HOME": str(xdg_data)},
                check=False,
            )
            self.assertEqual(res_xdg.returncode, 0, res_xdg.stderr)
            self.assertIn(
                f"--model {xdg_audio}/VoxCPM2-GGUF/voxcpm2-q8_0.gguf",
                res_xdg.stdout,
            )

            res_default = subprocess.run(
                [str(RUN_SCRIPT), "--text", "hi", "--output", str(tmp / "o6.wav"), "--dry-run"],
                capture_output=True,
                text=True,
                env=base_env,
                check=False,
            )
            self.assertEqual(res_default.returncode, 0, res_default.stderr)
            self.assertIn(
                f"--model {default_audio}/VoxCPM2-GGUF/voxcpm2-q8_0.gguf",
                res_default.stdout,
            )


if __name__ == "__main__":
    unittest.main()
