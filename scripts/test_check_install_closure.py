#!/usr/bin/env python3
"""Regression tests for the install-closure checker."""

from check_install_closure import shims_installed


def test_commented_install_subdir_is_ignored() -> None:
    assert not shims_installed(
        "# install_subdir('include/gpr_optim', install_dir: get_option('includedir'))"
    )


def test_uncommented_install_subdir_is_detected() -> None:
    assert shims_installed(
        "install_subdir('include/gpr_optim', install_dir: get_option('includedir'))"
    )
