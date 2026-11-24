"""The environment executor header works beside backend implementation details."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = r"""
namespace gpr::linalg::detail {}
#include "gpr/linalg/EnvironmentGpuExecutor.h"
#include <type_traits>
using Executor = gpr::linalg::EnvironmentGpuExecutor;
using Signature = void (Executor::*)(
    const gpr::detail::EnvironmentPairBatch&, std::span<double>) const;
static_assert(std::is_same_v<decltype(&Executor::assemble), Signature>);
"""


class EnvironmentGpuHeaderTest(unittest.TestCase):
    def test_backend_details_do_not_hide_the_environment_batch(self):
        default_cxx = shutil.which("g++") or shutil.which("c++") or "c++"
        compiler = shlex.split(os.environ.get("CXX", default_cxx))
        result = subprocess.run(
            [
                *compiler,
                "-std=c++20",
                "-fsyntax-only",
                "-I",
                str(ROOT),
                "-x",
                "c++",
                "-",
            ],
            input=SOURCE,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
