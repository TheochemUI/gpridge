from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _cutlass_option_block() -> str:
    meson = (ROOT / "meson.build").read_text()
    return meson.split("if get_option('use_cutlass')", 1)[1].split(
        "# MPI link gate.", 1
    )[0]


def test_cutlass_build_does_not_link_cuda_into_core_library():
    block = _cutlass_option_block()

    assert "gpr_optim_deps += dependency('cuda'" not in block
    assert "gpr_optim_deps += gpulite_dep" in block
    assert "gpr_optim_sources += gpr_optim_cutlass_sources" not in (
        ROOT / "meson.build"
    ).read_text()


def test_cutlass_build_uses_lazy_plugin_library():
    block = _cutlass_option_block()

    assert "shared_library(" in block
    assert "'gpr_cutlass_gemm'" in block
    assert "gpr/linalg/CutlassGemm.cpp" in block
    assert "gpr/linalg/CutlassGemm.cu" in block
    assert "link_language: 'cpp'" in block


def test_cutlass_facade_uses_gpulite_runtime_loader():
    cutlass = (ROOT / "gpr/linalg/CutlassGemm.cpp").read_text()

    assert "#include <gpulite/gpulite.hpp>" in cutlass
    assert "#include <cuda_runtime_api.h>" not in cutlass
    assert "CUDART_INSTANCE.loaded()" in cutlass
    assert "CUDART_INSTANCE.cudaGetDeviceCount" in cutlass
    assert "cudaGetDeviceCount(&" not in cutlass.replace(
        "CUDART_INSTANCE.cudaGetDeviceCount(&", ""
    )


def test_rff_cutlass_path_is_gated_by_local_mpi_rank_capacity():
    header = (ROOT / "gpr/linalg/CutlassGemm.h").read_text()
    rff = (ROOT / "gpr/ml/RFFModel.cpp").read_text()
    compact_rff = "".join(rff.split())

    assert "availableForLocalRank" in header
    assert "MPI_Comm_split_type" in rff
    assert "MPI_COMM_TYPE_SHARED" in rff
    assert "availableForLocalRank(mpi_local_rank,mpi_local_nprocs)" in compact_rff
    assert "linalg::cutlass::available()" not in rff


def test_cutlass_docs_record_gpulite_and_no_rank_replication_policy():
    design = (
        ROOT / "docs/orgmode/design/cutlass_rff_kernelinverse.org"
    ).read_text()
    howto = (ROOT / "docs/orgmode/howto_gpneb.org").read_text()

    assert "availableForLocalRank" in design
    assert "gpulite" in design
    assert "replicating multiple ranks onto one device" in design
    assert "hard =libcudart= dependency" in howto
    assert "replicating ranks onto one GPU" in howto


def test_cutlass_petmad_bench_can_require_active_cutlass_backend():
    script = (ROOT / "scripts/bench_cutlass_rff_petmad.sh").read_text()
    gpr = (ROOT / "gpr/ml/GaussianProcessRegression.cpp").read_text()
    rff = (ROOT / "gpr/ml/RFFModel.h").read_text()

    assert "GPR_CUTLASS_REQUIRE_ACTIVE_RFF:=0" in script
    assert "RFF layered predict: built D_rff=" in script
    assert "CUTLASS PET-MAD benchmark did not exercise active RFF" in script
    assert "GPR_CUTLASS_REQUIRE_BACKEND:=0" in script
    assert "backend=cutlass" in script
    assert "CUTLASS PET-MAD benchmark did not use CUTLASS backend" in script
    assert "normalEquationBackendName" in rff
    assert '<< ", backend="' in gpr
