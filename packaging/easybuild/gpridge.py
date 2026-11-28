##
# Copyright (c) gpridge developers
#
# EasyBuild is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation v2.
#
# EasyBuild is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with EasyBuild.  If not, see <http://www.gnu.org/licenses/>.
##
"""
EasyBuild support for GPRidge.

@author: Rohit Goswami
"""

import json
import os
import re
import shlex

import easybuild.tools.environment as env
from easybuild.easyblocks.generic.mesonninja import MesonNinja
from easybuild.easyblocks.generic.pythonpackage import det_pylibdir
from easybuild.framework.easyconfig import CUSTOM
from easybuild.tools.build_log import EasyBuildError
from easybuild.tools.filetools import read_file, which
from easybuild.tools.run import run_shell_cmd
from easybuild.tools.systemtools import get_shared_lib_ext


class EB_gpridge(MesonNinja):
    """Build and validate GPRidge with Meson and Ninja."""

    @staticmethod
    def extra_options(extra_vars=None):
        """Define custom easyconfig parameters for GPRidge."""
        extra_vars = MesonNinja.extra_options(extra_vars)
        extra_vars.update(
            {
                "python_bindings": [
                    None,
                    "Whether Python bindings are installed; autodetected from configopts when unset",
                    CUSTOM,
                ],
                "test_num_processes": [
                    4,
                    "Maximum number of concurrent Meson tests",
                    CUSTOM,
                ],
            }
        )
        return extra_vars

    def _python_bindings_enabled(self):
        """Determine whether the configured build installs Python bindings."""
        configured = self.cfg["python_bindings"]
        if configured is not None:
            return configured
        return (
            re.search(
                r"(?:^|\s)-Dwith_python=(?:true|enabled)(?:\s|$)",
                self.cfg["configopts"],
            )
            is not None
        )

    def _precompile_cargo_tests(self):
        """Warm Cargo test builds so their Meson execution timeouts only cover execution."""
        intro_tests = os.path.join(os.getcwd(), "meson-info", "intro-tests.json")
        if not os.path.isfile(intro_tests):
            raise EasyBuildError(
                "Meson test introspection file not found: %s", intro_tests
            )

        seen = set()
        for test in json.loads(read_file(intro_tests)):
            test_cmd = test.get("cmd", [])
            if (
                len(test_cmd) < 2
                or os.path.basename(test_cmd[0]) != "cargo"
                or test_cmd[1] != "test"
            ):
                continue

            compile_cmd = list(test_cmd)
            if "--no-run" not in compile_cmd:
                compile_cmd.insert(2, "--no-run")
            if "--locked" not in compile_cmd:
                compile_cmd.insert(3, "--locked")

            work_dir = test.get("workdir") or os.getcwd()
            command_key = (tuple(compile_cmd), work_dir)
            if command_key in seen:
                continue
            seen.add(command_key)

            test_env = [
                shlex.quote("%s=%s" % (key, value))
                for key, value in sorted(test.get("env", {}).items())
            ]
            cmd = " ".join(
                ["env"] + test_env + [shlex.quote(arg) for arg in compile_cmd]
            )
            if self.cfg["pretestopts"].strip():
                cmd = "%s %s" % (self.cfg["pretestopts"], cmd)
            run_shell_cmd(cmd, work_dir=work_dir)

    def test_step(self):
        """Run the complete registered Meson suite in a bounded one-thread environment."""
        test_num_processes = self.cfg["test_num_processes"]
        if not isinstance(test_num_processes, int) or test_num_processes < 1:
            raise EasyBuildError("'test_num_processes' must be a positive integer")

        for variable in [
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        ]:
            env.setvar(variable, "1")
        # Required here. An EasyBuild HDF5 module and the headers
        # recorded at build time can disagree, and H5check_version
        # then aborts the suite.
        env.setvar("HDF5_DISABLE_VERSION_CHECK", "1")

        self._precompile_cargo_tests()
        if not self.cfg["runtest"]:
            self.cfg["runtest"] = (
                "meson test --no-rebuild --print-errorlogs --num-processes %s"
                % test_num_processes
            )
        return super().test_step()

    def _check_c_abi(self):
        """Check the installed C header and library against the source ABI ledger."""
        checker = os.path.join(self.start_dir, "scripts", "check_c_abi.py")
        symbols = os.path.join(self.start_dir, "abi", "gpr_optim_c.symbols")
        header = os.path.join(
            self.installdir, "include", "gpr", "capi", "gpr_optim_c.h"
        )
        library = os.path.join(
            self.installdir, "lib", "libgpr_optim.%s" % get_shared_lib_ext()
        )
        for path in [checker, symbols]:
            if not os.path.isfile(path):
                raise EasyBuildError("GPRidge ABI check input not found: %s", path)

        python = which("python3")
        nm = which("nm")
        if not python or not nm:
            raise EasyBuildError("GPRidge ABI validation requires python3 and nm")
        cmd = " ".join(
            shlex.quote(arg) for arg in [python, checker, header, symbols, library, nm]
        )
        run_shell_cmd(cmd)

    def sanity_check_step(self):
        """Check the installed native interfaces, drivers, ABI, and optional Python bindings."""
        shlib_ext = get_shared_lib_ext()
        custom_paths = {
            "files": [
                "bin/gprd",
                "bin/gprn",
                "include/gpr/capi/gpr_optim_c.h",
                "include/gpr_optim/AtomicDimer.h",
                "lib/cmake/gpr_optim/gpr_optimConfig.cmake",
                "lib/cmake/gpr_optim/gpr_optimConfigVersion.cmake",
                "lib/libgpr_optim.%s" % shlib_ext,
                "lib/pkgconfig/gpr_optim.pc",
            ],
            "dirs": [],
        }
        custom_commands = [
            "gprd --help",
            "gprn --help",
            "pkg-config --exists gpr_optim",
        ]
        if self._python_bindings_enabled():
            custom_paths["dirs"].append(os.path.join(det_pylibdir(), "gpr_optim"))
            custom_commands.append(
                "python -c 'import gpr_optim; print(gpr_optim.__version__)'"
            )

        super().sanity_check_step(
            custom_paths=custom_paths, custom_commands=custom_commands
        )
        self._check_c_abi()
