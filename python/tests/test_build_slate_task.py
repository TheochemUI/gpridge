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
    assert "SLURM_CPUS_PER_TASK" in command
    assert "${HOME}/.cargo/bin" in command
    assert "VESIN_LIB" in command
    assert "/ 'lib')" not in command
    assert "bytes([108,105,98])" in command


def test_flux_launcher_merges_multiple_configfiles():
    repo = Path(__file__).resolve().parents[2]
    text = (repo / "bench/elja/scripts/sbatch_flux_in_slurm.sh").read_text()
    assert "merged-snakemake-config.yaml" in text
    assert "Snakemake 9.25" in text
    assert "deep_merge" in text
    meson = (repo / "meson.build").read_text()
    assert "find_library(\n        'vesin'" in meson or "find_library('vesin'" in meson
