#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Import and initialize the custom easyblock as the upstream suite does."""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import easybuild.tools.options as eboptions
from easybuild.framework.easyblock import EasyBlock
from easybuild.framework.easyconfig.easyconfig import EasyConfig
from easybuild.tools import config
from easybuild.tools.config import GENERAL_CLASS
from easybuild.tools.options import set_tmpdir


class GPRidgeEasyblockTest(unittest.TestCase):
    """Exercise the import and initialization paths used by EasyBuild tests."""

    @classmethod
    def setUpClass(cls):
        """Initialize the EasyBuild test configuration."""
        options = eboptions.parse_options(args=[])
        config.init(options.options, options.get_options_by_section("config"))
        config.init_build_options(
            build_options={
                "accept_eula_for": [".*"],
                "suffix_modules_path": GENERAL_CLASS,
                "valid_module_classes": config.module_classes(),
                "valid_stops": [step[0] for step in EasyBlock.get_steps()],
            }
        )
        set_tmpdir()

    def test_import_and_init(self):
        """Import EB_gpridge and initialize it from a minimal easyconfig."""
        easyblock_path = Path(__file__).with_name("gpridge.py")
        spec = importlib.util.spec_from_file_location(
            "gpridge_easyblock", easyblock_path
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        easyconfig = """\
easyblock = 'EB_gpridge'
name = 'gpridge'
version = '0'
homepage = 'https://example.invalid'
description = 'GPRidge easyblock initialization test.'
toolchain = SYSTEM
sources = []
"""
        handle, path = tempfile.mkstemp(prefix="gpridge-easyblock-", suffix=".eb")
        try:
            with os.fdopen(handle, "w") as stream:
                stream.write(easyconfig)
            app = module.EB_gpridge(
                EasyConfig(path, extra_options=module.EB_gpridge.extra_options())
            )
            self.assertIsInstance(app, module.EB_gpridge)
            self.assertEqual(app.cfg["test_num_processes"], 4)
            app.close_log()
            os.remove(app.logfile)
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
