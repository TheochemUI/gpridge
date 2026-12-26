from pathlib import Path
import tomllib


def test_build_slate_task_owns_cargo_rustflags():
    repo = Path(__file__).resolve().parents[2]
    data = tomllib.loads((repo / "pixi.toml").read_text())

    command = data["feature"]["scalapack"]["tasks"]["build-slate"]["cmd"]

    cargo_home_export = 'export CARGO_HOME="$PIXI_PROJECT_ROOT/.pixi/cargo-isolated"'
    rustflags_export = "export CARGO_ENCODED_RUSTFLAGS="
    meson_setup = "meson setup build-slate-real"
    assert cargo_home_export in command
    assert command.index(cargo_home_export) < command.index(meson_setup)
    assert rustflags_export in command
    assert command.index(rustflags_export) < command.index(meson_setup)
    assert "-Duse_rgmin=enabled" in command


def test_build_scalapack_real_task_skips_slate_and_owns_cargo():
    repo = Path(__file__).resolve().parents[2]
    data = tomllib.loads((repo / "pixi.toml").read_text())

    command = data["feature"]["scalapack"]["tasks"]["build-scalapack-real"]["cmd"]

    cargo_home_export = 'export CARGO_HOME="$PIXI_PROJECT_ROOT/.pixi/cargo-isolated"'
    rustflags_export = "export CARGO_ENCODED_RUSTFLAGS="
    assert cargo_home_export in command
    assert "meson setup" in command
    assert command.index(cargo_home_export) < command.index("meson setup")
    assert rustflags_export in command
    assert command.index(rustflags_export) < command.index("meson setup")
    assert "build-scalapack-real" in command
    assert "-Dlinalg_backend=scalapack" in command
    assert "build-slate-prefix" not in command
    assert "SLATE_ROOT" not in command
    assert "ninja -C build-scalapack-real" in command
    assert "gprd gprn" in command
    assert "-Duse_rgmin=enabled" in command
    assert "SLURM_CPUS_PER_TASK" in command
    assert "${HOME}/.cargo/bin" in command
    meson = (repo / "meson.build").read_text()
    for package in ("linkcell", "minimage"):
        assert f"{package}_dep = dependency(\n    '{package}'," in meson
        assert f"gpridge_deps += {package}_dep" in meson
    assert "get_variable('vesin_dep')" not in meson
    assert "get_variable('vesin_int')" not in meson
    assert "has_variable" not in meson
    assert "find_library(\n        'vesin'" not in meson
    assert "find_library('vesin'" not in meson


def test_campaign_meson_setups_enable_rgmin():
    repo = Path(__file__).resolve().parents[2]
    needle = "-Duse_rgmin=enabled"
    scripts = [
        repo / "scripts/bench_scalapack_real_scaling.sh",
        repo / "scripts/bench_scalapack_real_omp.sh",
        repo / "scripts/bench_scalapack_real_mim.sh",
    ]
    for path in scripts:
        text = path.read_text()
        assert needle in text, path
