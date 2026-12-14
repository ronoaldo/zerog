"""Unit tests for the TRELLIS.2 Vulkan backend scripts and presets."""

from __future__ import annotations

import configparser
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backends" / "trellis-cpp"
UTILS_SH = BACKEND_DIR / "utils.sh"
INSTALLER = BACKEND_DIR / "trellis-installer"
PRESETS_INI = BACKEND_DIR / "trellis-presets.ini"
RUN_SCRIPT = BACKEND_DIR / "trellis-run"


class TestTrellisBackend(unittest.TestCase):
    def test_files_exist_and_executable_permissions(self) -> None:
        self.assertTrue(UTILS_SH.is_file(), f"Missing {UTILS_SH}")
        self.assertTrue(PRESETS_INI.is_file(), f"Missing {PRESETS_INI}")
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

    def test_presets_ini_parses_cleanly_with_all_three_presets(self) -> None:
        parser = configparser.ConfigParser()
        read_files = parser.read(PRESETS_INI, encoding="utf-8")
        self.assertEqual(read_files, [str(PRESETS_INI)])

        expected_sections = {"trellis2-fast", "trellis2-balanced", "trellis2-hq"}
        self.assertEqual(set(parser.sections()), expected_sections)

        # trellis2-fast
        fast = parser["trellis2-fast"]
        self.assertEqual(fast["backend"], "auto")
        self.assertEqual(fast.getint("resolution"), 512)
        self.assertFalse(fast.getboolean("pbr"))

        # trellis2-balanced (default)
        balanced = parser["trellis2-balanced"]
        self.assertEqual(balanced["backend"], "auto")
        self.assertEqual(balanced.getint("resolution"), 512)
        self.assertTrue(balanced.getboolean("pbr"))
        self.assertTrue(balanced.getboolean("fill-holes"))
        self.assertTrue(balanced.getboolean("decimate"))

        # trellis2-hq
        hq = parser["trellis2-hq"]
        self.assertEqual(hq["backend"], "auto")
        self.assertEqual(hq.getint("resolution"), 1024)
        self.assertTrue(hq.getboolean("pbr"))
        self.assertTrue(hq.getboolean("fill-holes"))
        self.assertTrue(hq.getboolean("decimate"))

        # Fast uses fewer steps than balanced; balanced uses lower res than hq
        self.assertLess(fast.getint("steps"), balanced.getint("steps"))
        self.assertLess(balanced.getint("resolution"), hq.getint("resolution"))

    def test_trellis_installer_help_exits_zero(self) -> None:
        proc = subprocess.run(
            [str(INSTALLER), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("trellis-installer", proc.stdout)
        self.assertIn("--list", proc.stdout)
        self.assertIn("--use", proc.stdout)
        self.assertIn("--remove", proc.stdout)
        self.assertIn("--check-only", proc.stdout)

    def test_trellis_run_help_exits_zero(self) -> None:
        proc = subprocess.run(
            [str(RUN_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("trellis-run", proc.stdout)
        self.assertIn("--input", proc.stdout)
        self.assertIn("--output", proc.stdout)
        self.assertIn("--preset", proc.stdout)
        self.assertIn("--faces", proc.stdout)
        self.assertIn("--resolution", proc.stdout)
        self.assertIn("--no-pbr", proc.stdout)
        self.assertIn("--dry-run", proc.stdout)

    def _run_dry(self, extra_args: list[str], env_overrides: dict[str, str] | None = None) -> list[str]:
        env = os.environ.copy()
        env.setdefault("ZEROG_TRELLIS_BIN", "trellis-cli")
        if env_overrides:
            env.update(env_overrides)
        cmd = [
            str(RUN_SCRIPT),
            "--input",
            "/tmp/sample_input.png",
            "--output",
            "/tmp/sample_output.glb",
            "--dry-run",
            *extra_args,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        return shlex.split(proc.stdout.strip())

    def test_trellis_run_dry_run_default_balanced(self) -> None:
        tokens = self._run_dry([], {"ZEROG_TRELLIS_MODELS_DIR": "/opt/models/trellis"})
        self.assertEqual(tokens[0], "trellis-cli")
        self.assertEqual(tokens[tokens.index("--image") + 1], "/tmp/sample_input.png")
        self.assertEqual(tokens[tokens.index("--output") + 1], "/tmp/sample_output.glb")
        self.assertEqual(tokens[tokens.index("--models") + 1], "/opt/models/trellis")
        self.assertEqual(tokens[tokens.index("--res") + 1], "512")
        self.assertIn("--xatlas", tokens)
        self.assertNotIn("--no-texture", tokens)

    def test_trellis_run_dry_run_fast_preset(self) -> None:
        tokens = self._run_dry(["--preset", "trellis2-fast"])
        self.assertEqual(tokens[tokens.index("--res") + 1], "512")
        self.assertIn("--no-texture", tokens)

    def test_trellis_run_dry_run_hq_preset(self) -> None:
        tokens = self._run_dry(["--preset", "trellis2-hq"])
        self.assertEqual(tokens[tokens.index("--res") + 1], "1024")
        self.assertIn("--xatlas", tokens)
        self.assertNotIn("--no-texture", tokens)

    def test_trellis_run_dry_run_cli_overrides(self) -> None:
        tokens = self._run_dry(["--faces", "42000", "--resolution", "768", "--no-pbr"])
        self.assertEqual(tokens[tokens.index("--res") + 1], "768")
        self.assertIn("--no-texture", tokens)

    def test_trellis_run_validates_missing_input_without_dry_run(self) -> None:
        proc = subprocess.run(
            [
                str(RUN_SCRIPT),
                "--input",
                "/tmp/definitely_does_not_exist_12345.png",
                "--output",
                "/tmp/out.glb",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Input file not found", proc.stderr)

    def test_trellis_run_rejects_unknown_preset(self) -> None:
        proc = subprocess.run(
            [
                str(RUN_SCRIPT),
                "--input",
                "/tmp/in.png",
                "--output",
                "/tmp/out.glb",
                "--preset",
                "nonexistent-preset",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Unknown preset", proc.stderr)

    def test_trellis_installer_local_version_management(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            install_base = tmp / "trellis.cpp"
            bin_dir = tmp / "bin"
            v1_dir = install_base / "v0.8.0"
            v2_dir = install_base / "v0.8.1"
            v1_dir.mkdir(parents=True)
            v2_dir.mkdir(parents=True)

            for ver_dir, include_server in ((v1_dir, True), (v2_dir, False)):
                cli = ver_dir / "trellis-cli"
                cli.write_text("#!/usr/bin/env bash\necho trellis-cli\n", encoding="utf-8")
                cli.chmod(0o755)
                if include_server:
                    srv = ver_dir / "trellis-server"
                    srv.write_text("#!/usr/bin/env bash\necho trellis-server\n", encoding="utf-8")
                    srv.chmod(0o755)

            env = os.environ.copy()
            env["TRELLIS_INSTALL_BASE"] = str(install_base)
            env["TRELLIS_BIN_DIR"] = str(bin_dir)

            # Switch to v0.8.0 (has both trellis-cli and trellis-server)
            use_v1 = subprocess.run(
                [str(INSTALLER), "--use", "v0.8.0"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(use_v1.returncode, 0, msg=use_v1.stderr)
            self.assertEqual((bin_dir / "trellis-cli").resolve(), (v1_dir / "trellis-cli").resolve())
            self.assertEqual((bin_dir / "trellis-server").resolve(), (v1_dir / "trellis-server").resolve())

            # List shows v0.8.0 active
            listed = subprocess.run(
                [str(INSTALLER), "--list"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(listed.returncode, 0, msg=listed.stderr)
            self.assertIn("v0.8.0", listed.stdout)
            self.assertIn("(active)", listed.stdout)

            # Switch to v0.8.1 (removes stale trellis-server symlink)
            use_v2 = subprocess.run(
                [str(INSTALLER), "--use", "0.8.1"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(use_v2.returncode, 0, msg=use_v2.stderr)
            self.assertEqual((bin_dir / "trellis-cli").resolve(), (v2_dir / "trellis-cli").resolve())
            self.assertFalse((bin_dir / "trellis-server").exists())

            # Remove active v0.8.1 cleans up symlink and directory
            removed = subprocess.run(
                [str(INSTALLER), "--remove", "v0.8.1"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(removed.returncode, 0, msg=removed.stderr)
            self.assertFalse(v2_dir.exists())
            self.assertFalse((bin_dir / "trellis-cli").exists())

    def test_trellis_run_models_home_precedence_and_xdg_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fake_home = tmp / "home"
            hf_home = tmp / "hf_cache"
            models_home = tmp / "zerog_models"
            xdg_data = tmp / "xdg_data"
            xdg_trellis = xdg_data / "zerog" / "models" / "trellis"
            xdg_trellis.mkdir(parents=True)
            default_trellis = fake_home / ".local" / "share" / "zerog" / "models" / "trellis"

            sample_in = tmp / "input.png"
            sample_in.write_bytes(b"PNG")
            fake_cli = tmp / "fake-trellis-cli"
            fake_cli.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$*\"\n", encoding="utf-8")
            fake_cli.chmod(0o755)

            base_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(fake_home),
                "ZEROG_TRELLIS_BIN": str(fake_cli),
                # HF_HOME is strictly for Hugging Face / llama.cpp and must be ignored by trellis-run.
                "HF_HOME": str(hf_home),
            }

            # 1) ZEROG_TRELLIS_MODELS_DIR beats ZEROG_MODELS_HOME and XDG_DATA_HOME
            res_explicit = subprocess.run(
                [str(RUN_SCRIPT), "--input", str(sample_in), "--output", str(tmp / "o1.glb"), "--dry-run"],
                capture_output=True,
                text=True,
                env={
                    **base_env,
                    "ZEROG_TRELLIS_MODELS_DIR": "/explicit/trellis",
                    "ZEROG_MODELS_HOME": str(models_home),
                    "XDG_DATA_HOME": str(xdg_data),
                },
                check=False,
            )
            self.assertEqual(res_explicit.returncode, 0, res_explicit.stderr)
            self.assertIn("--models /explicit/trellis", res_explicit.stdout)

            # 2) ZEROG_MODELS_HOME resolves to $ZEROG_MODELS_HOME/trellis in --dry-run even if XDG dir exists
            res_models_dry = subprocess.run(
                [str(RUN_SCRIPT), "--input", str(sample_in), "--output", str(tmp / "o2.glb"), "--dry-run"],
                capture_output=True,
                text=True,
                env={**base_env, "ZEROG_MODELS_HOME": str(models_home), "XDG_DATA_HOME": str(xdg_data)},
                check=False,
            )
            self.assertEqual(res_models_dry.returncode, 0, res_models_dry.stderr)
            self.assertIn(f"--models {models_home}/trellis", res_models_dry.stdout)

            # 3) At runtime (not --dry-run), fall back to XDG dir if $ZEROG_MODELS_HOME/trellis doesn't exist
            res_runtime_fallback = subprocess.run(
                [str(RUN_SCRIPT), "--input", str(sample_in), "--output", str(tmp / "o3.glb")],
                capture_output=True,
                text=True,
                env={**base_env, "ZEROG_MODELS_HOME": str(models_home), "XDG_DATA_HOME": str(xdg_data)},
                check=False,
            )
            self.assertEqual(res_runtime_fallback.returncode, 0, res_runtime_fallback.stderr)
            self.assertIn(f"--models {xdg_trellis}", res_runtime_fallback.stdout)

            # 4) Once $ZEROG_MODELS_HOME/trellis exists, runtime uses it
            models_trellis = models_home / "trellis"
            models_trellis.mkdir(parents=True)
            res_runtime_present = subprocess.run(
                [str(RUN_SCRIPT), "--input", str(sample_in), "--output", str(tmp / "o4.glb")],
                capture_output=True,
                text=True,
                env={**base_env, "ZEROG_MODELS_HOME": str(models_home), "XDG_DATA_HOME": str(xdg_data)},
                check=False,
            )
            self.assertEqual(res_runtime_present.returncode, 0, res_runtime_present.stderr)
            self.assertIn(f"--models {models_trellis}", res_runtime_present.stdout)

            # 5) Without ZEROG_TRELLIS_MODELS_DIR or ZEROG_MODELS_HOME, HF_HOME is ignored; use XDG_DATA_HOME then ~/.local/share
            res_xdg = subprocess.run(
                [str(RUN_SCRIPT), "--input", str(sample_in), "--output", str(tmp / "o5.glb"), "--dry-run"],
                capture_output=True,
                text=True,
                env={**base_env, "XDG_DATA_HOME": str(xdg_data)},
                check=False,
            )
            self.assertEqual(res_xdg.returncode, 0, res_xdg.stderr)
            self.assertIn(f"--models {xdg_trellis}", res_xdg.stdout)

            res_default = subprocess.run(
                [str(RUN_SCRIPT), "--input", str(sample_in), "--output", str(tmp / "o6.glb"), "--dry-run"],
                capture_output=True,
                text=True,
                env=base_env,
                check=False,
            )
            self.assertEqual(res_default.returncode, 0, res_default.stderr)
            self.assertIn(f"--models {default_trellis}", res_default.stdout)


if __name__ == "__main__":
    unittest.main()
