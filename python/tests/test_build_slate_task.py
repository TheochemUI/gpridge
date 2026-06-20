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
