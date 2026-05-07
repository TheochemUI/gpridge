import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_scalapack_cutlass_env_composes_real_petmad_stack():
    pixi = tomllib.loads((ROOT / "pixi.toml").read_text())

    env = pixi["environments"]["scalapack-cutlass"]

    assert env["solve-group"] == "default"
    assert set(env["features"]) == {"scalapack", "cutlass"}


def test_real_scalapack_bench_accepts_cutlass_and_gprd_extra_args():
    script = (ROOT / "scripts/bench_scalapack_real_scaling.sh").read_text()

    assert "GPR_SCALAPACK_EXTRA_MESON_ARGS" in script
    assert '"${extra_meson_args[@]}"' in script
    assert "GPR_SCALAPACK_GPRD_EXTRA_ARGS" in script
    assert '"${GPRD_EXTRA_ARGS[@]}"' in script


def test_cutlass_petmad_task_uses_shell_driver_for_defaults():
    pixi = tomllib.loads((ROOT / "pixi.toml").read_text())

    cmd = pixi["feature"]["cutlass"]["tasks"]["bench-cutlass-rff-petmad"]["cmd"]

    assert cmd == "bash scripts/bench_cutlass_rff_petmad.sh"


def test_cutlass_petmad_default_feature_count_uses_quality_scale():
    script = (ROOT / "scripts/bench_cutlass_rff_petmad.sh").read_text()

    assert "GPR_CUTLASS_RFF_FEATURES:=512" in script
    assert "GPR_CUTLASS_RFF_FEATURES:=64" not in script
    assert "GPR_CUTLASS_REQUIRE_ACTIVE_RFF:=0" in script


def test_capnp_loader_keeps_cpp_linker_with_cutlass_enabled():
    meson = (ROOT / "meson.build").read_text()
    capnp_block = meson.split("capnp_fileloader = library(", 1)[1].split(
        "if get_option('with_tests')", 1
    )[0]

    assert "link_language: 'cpp'" in capnp_block


def test_real_drivers_keep_cpp_linker_with_cutlass_enabled():
    meson = (ROOT / "meson.build").read_text()

    for target in ("gprd", "gprn"):
        block = meson.split(f"'{target}',", 1)[1].split(")", 1)[0]
        assert "link_language: 'cpp'" in block


def test_benchmarks_keep_cpp_linker_with_cutlass_enabled():
    meson = (ROOT / "benchmarks/meson.build").read_text()

    for target in (
        "bench_distance",
        "bench_sexpatcf",
        "bench_scg_curvature",
        "bench_laplace_vs_bma",
    ):
        block = meson.split(f"'{target}',", 1)[1].split(")", 1)[0]
        assert "link_language: 'cpp'" in block
