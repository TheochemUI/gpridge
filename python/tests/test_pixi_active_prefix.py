"""Shared native build tasks use the selected Pixi environment's libraries."""

import os
from pathlib import Path
import subprocess
import tempfile
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[2]


class ActivePrefixTest(unittest.TestCase):
    def test_scalapack_build_selects_the_active_environment(self):
        data = tomllib.loads((ROOT / "pixi.toml").read_text())
        command = data["feature"]["scalapack"]["tasks"]["build-scalapack-real"]["cmd"]
        with tempfile.TemporaryDirectory(prefix="native prefix ") as temporary:
            workspace = Path(temporary)
            binaries = workspace / "bin"
            binaries.mkdir()
            python = binaries / "python"
            python.write_text(
                "#!/bin/sh\n"
                'if [ "$1" = "-c" ]; then\n'
                '  case "$2" in\n'
                '    *vesin*) printf "%s\\n" "$CONDA_PREFIX/vesin/lib" ;;\n'
                '    *) printf "%s\\n" "$CONDA_PREFIX/lib/cmake/Torch" ;;\n'
                "  esac\n"
                "fi\n"
            )
            python.chmod(0o700)
            meson = binaries / "meson"
            meson.write_text(
                "#!/bin/sh\n"
                'printf "%s\\n" "$LD_LIBRARY_PATH" "$PKG_CONFIG_PATH" "$CMAKE_PREFIX_PATH"\n'
                "exit 42\n"
            )
            meson.chmod(0o700)
            for name in ("scalapack", "gpu-scalapack"):
                with self.subTest(environment=name):
                    prefix = workspace / ".pixi" / "envs" / name
                    env = os.environ | {
                        "PATH": str(binaries) + os.pathsep + os.environ["PATH"],
                        "PIXI_PROJECT_ROOT": str(workspace),
                        "CONDA_PREFIX": str(prefix),
                        "LD_LIBRARY_PATH": "/preserved/lib",
                        "PKG_CONFIG_PATH": "/preserved/pkgconfig",
                        "CMAKE_PREFIX_PATH": "/preserved/cmake",
                    }
                    result = subprocess.run(
                        ["bash", "-c", command],
                        cwd=workspace,
                        env=env,
                        text=True,
                        capture_output=True,
                    )
                    self.assertEqual(result.returncode, 42, result.stderr)
                    library, pkgconfig, cmake = result.stdout.splitlines()
                    self.assertEqual(
                        library.split(os.pathsep),
                        [
                            str(prefix / "vesin/lib"),
                            str(prefix / "lib"),
                            "/preserved/lib",
                        ],
                    )
                    self.assertEqual(
                        pkgconfig.split(os.pathsep),
                        [str(prefix / "lib/pkgconfig"), "/preserved/pkgconfig"],
                    )
                    self.assertEqual(
                        cmake.split(os.pathsep),
                        [str(prefix / "lib/cmake/Torch"), "/preserved/cmake"],
                    )

    def test_pixi_manifest_sympy_comment_matches_dependencies(self):
        manifest_path = ROOT / "pixi.toml"
        with manifest_path.open("rb") as handle:
            data = tomllib.load(handle)
        self.assertIn("sympy", data["dependencies"])
        raw = manifest_path.read_text(encoding="utf-8")
        self.assertNotIn("SymPy is not a workspace dependency", raw)


if __name__ == "__main__":
    unittest.main()
