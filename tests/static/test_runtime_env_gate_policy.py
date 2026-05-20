from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


PRODUCTION_SOURCES = [
    ROOT / "gpr",
    ROOT / "managers",
    ROOT / "structures",
    ROOT / "python/gpr_optim",
]


def _source_files():
    for base in PRODUCTION_SOURCES:
        for suffix in ("*.cpp", "*.h", "*.inl", "*.py"):
            yield from base.rglob(suffix)


def test_runtime_code_does_not_branch_on_process_environment():
    offenders = []
    for path in _source_files():
        text = path.read_text()
        if "std::getenv(" in text or "getenv(" in text or "os.getenv(" in text:
            offenders.append(path.relative_to(ROOT).as_posix())

    assert offenders == []


def test_env_replacements_are_public_parameters():
    structures = (ROOT / "structures/Structures.h").read_text()
    schema = (ROOT / "schema/gprd_params.capnp").read_text()
    loader = (ROOT / "managers/io/CapnProtoManager.cpp").read_text()
    bindings = (ROOT / "python/gpr_optim/_core.cpp").read_text()
    stubs = (ROOT / "python/gpr_optim/_core.pyi").read_text()
    api = (ROOT / "python/gpr_optim/_api.py").read_text()
    gp = (ROOT / "gpr/ml/GaussianProcessRegression.cpp").read_text()

    expected = {
        "laplace_skip_scg_threshold": "skipScgThreshold @6 :Float64 = 0.0;",
        "use_training_geometry_handle": "useTrainingGeometryHandle @7 :Bool = true;",
        "profile_predict_mean": "profilePredictMean @8 :Bool = false;",
        "profile_energy_split": "profileEnergySplit @9 :Bool = false;",
        "profile_gradient_split": "profileGradientSplit @10 :Bool = false;",
        "log_training_geometry": "logTrainingGeometry @11 :Bool = false;",
        "log_rank_block_cholesky": "logRankBlockCholesky @12 :Bool = false;",
    }
    for snake, capnp_line in expected.items():
        assert snake in structures
        assert snake in bindings
        assert snake in stubs
        assert f'"{snake}"' in api
        assert capnp_line in schema

    for getter in (
        "getSkipScgThreshold",
        "getUseTrainingGeometryHandle",
        "getProfilePredictMean",
        "getProfileEnergySplit",
        "getProfileGradientSplit",
        "getLogTrainingGeometry",
        "getLogRankBlockCholesky",
    ):
        assert getter in loader

    gp_flat = " ".join(gp.split())
    for member in (
        "laplace_skip_scg_threshold_ = parameters.laplace_skip_scg_threshold.value",
        "use_training_geometry_handle_ = parameters.use_training_geometry_handle.value",
        "profile_predict_mean_ = parameters.profile_predict_mean.value",
        "profile_energy_split_ = parameters.profile_energy_split.value",
        "profile_gradient_split_ = parameters.profile_gradient_split.value",
        "log_training_geometry_ = parameters.log_training_geometry.value",
        "log_rank_block_cholesky_ = parameters.log_rank_block_cholesky.value",
    ):
        assert member in gp_flat


def test_debug_and_linalg_env_replacements_are_public_parameters():
    structures = (ROOT / "structures/Structures.h").read_text()
    schema = (ROOT / "schema/gprd_params.capnp").read_text()
    loader = (ROOT / "managers/io/CapnProtoManager.cpp").read_text()
    bindings = (ROOT / "python/gpr_optim/_core.cpp").read_text()
    stubs = (ROOT / "python/gpr_optim/_core.pyi").read_text()
    api = (ROOT / "python/gpr_optim/_api.py").read_text()

    expected = {
        "profile_dimer_times": "profileDimerTimes @10 :Bool = false;",
        "scalapack_block_size": "scalapackBlockSize @0 :Int32 = 0;",
        "scalapack_nprow": "scalapackNprow @1 :Int32 = 0;",
        "cutlass_plugin_path": 'cutlassPluginPath @2 :Text = "";',
    }
    for snake, capnp_line in expected.items():
        assert snake in structures
        assert snake in bindings
        assert snake in stubs
        assert f'"{snake}"' in api
        assert capnp_line in schema

    for getter in (
        "getProfileDimerTimes",
        "getScalapackBlockSize",
        "getScalapackNprow",
        "getCutlassPluginPath",
    ):
        assert getter in loader
