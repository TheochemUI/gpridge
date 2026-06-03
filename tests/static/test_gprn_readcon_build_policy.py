import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _rgpot_parent_block() -> str:
    meson = (ROOT / "meson.build").read_text()
    return meson.split("_rgpot_opts = [", 1)[1].split(
        "rgpot_proj = subproject('rgpot'", 1
    )[0]


def test_readcon_input_support_does_not_select_rgpot_provider_backends():
    """CON file I/O is independent from expensive optional potential providers."""
    block = _rgpot_parent_block()

    assert "get_option('use_readcon')" not in block


def test_rgpot_provider_backends_are_explicit_meson_options():
    options = (ROOT / "meson_options.txt").read_text()
    block = _rgpot_parent_block()

    assert "option('use_rgpot_xtb'" in options
    assert "option('use_rgpot_metatomic'" in options
    assert "get_option('use_rgpot_xtb')" in block
    assert "get_option('use_rgpot_metatomic')" in block
    assert "'with_xtb=true'" in block
    assert "'with_metatomic=true'" in block


def test_scalapack_gprn_lj_smoke_depends_on_readcon_tooling_only():
    pixi = tomllib.loads((ROOT / "pixi.toml").read_text())
    scalapack_tasks = pixi["feature"]["scalapack"]["tasks"]

    assert scalapack_tasks["smoke-gprn-lj"]["depends-on"] == ["install-cbindgen"]
    install_cmd = scalapack_tasks["install-cbindgen"]["cmd"]
    assert install_cmd == "bash scripts/install_cbindgen_pixi.sh"
    install_script = (ROOT / "scripts/install_cbindgen_pixi.sh").read_text()
    assert "command -v cbindgen" in install_script
    assert '${HOME}/.cargo/bin/cbindgen' in install_script

    script = (ROOT / "scripts/setup_gprn_external.sh").read_text()
    assert "-Duse_readcon=true" in script
    assert 'enable_xtb="${GPR_GPRN_ENABLE_XTB:-0}"' in script
    assert 'enable_metatomic="${GPR_GPRN_ENABLE_METATOMIC:-0}"' in script
    assert '-Duse_rgpot_xtb="$(meson_bool "$enable_xtb")"' in script
    assert '-Duse_rgpot_metatomic="$(meson_bool "$enable_metatomic")"' in script
    assert "libz.so.1" in script
    assert "scripts/write_torch_native_file.py" in script


def test_gprn_integration_smoke_does_not_skip_no_readcon_binaries():
    smoke = (ROOT / "tests/integration/test_gprn_smoke.py").read_text()

    assert "requires -Duse_readcon=true" not in smoke
    assert "built without readcon support" not in smoke


def test_metatomic_vesin_fallback_exports_runtime_path():
    rgpot_meson = (ROOT / "subprojects/rgpot/meson.build").read_text()
    vesin_block = rgpot_meson.split(
        "    # vesin neighbor list library", 1
    )[1].split("    _args += ['-DRGPOT_HAS_METATOMIC=TRUE']", 1)[0]

    assert "_vesin_libdir" in vesin_block
    assert "'-Wl,-rpath,' + _vesin_libdir" in vesin_block
