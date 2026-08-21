#!/usr/bin/env python3
"""Create, verify, and score provenance-pinned benchmark campaigns."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

CAMPAIGN_SCHEMA = "gpr-optim-campaign-v3"
HERMES_FINAL5_BENCHMARK = "hermes-gprd-500-final5"
HERMES_CONTROLLER_SELECTION_SCHEMA = "gpr-optim-hermes-controller-selection-v1"
HERMES_FACTORIAL_SELECTION_SCHEMA = "gpr-optim-hermes-factorial-selection-v2"
HERMES_ADMISSION_SELECTION_SCHEMA = "gpr-optim-hermes-admission-selection-v1"
HERMES_SERVING_SELECTION_SCHEMA = "gpr-optim-hermes-serving-selection-v1"
HERMES_CLAIM_SELECTION_SCHEMA = "gpr-optim-hermes-claim-selection-v1"
HERMES_CALIBRATION_SELECTION_SCHEMA = "gpr-optim-hermes-calibration-selection-v2"
HERMES_APPROXIMATION_SELECTION_SCHEMA = (
    "gpr-optim-hermes-approximation-selection-v1"
)
HERMES_SPIN_COUNTS = (("singlet", 265), ("doublet", 235))
HERMES_FIXTURE_FILES = ("pos.con", "direction.dat", "params.bin")
HERMES_FINAL5_ALLOCATION_CPUS = 128
HERMES_FINAL5_THREADS_PER_CELL = 8
HERMES_FINAL5_CONCURRENT_CELLS = (
    HERMES_FINAL5_ALLOCATION_CPUS // HERMES_FINAL5_THREADS_PER_CELL
)
HERMES_FINAL5_CELL_WALL_SECONDS = 14000
HERMES_FINAL5_BOARD_SIZE = sum(count for _, count in HERMES_SPIN_COUNTS)
HERMES_FINAL5_SHARD_COUNT = (
    HERMES_FINAL5_BOARD_SIZE + HERMES_FINAL5_CONCURRENT_CELLS - 1
) // HERMES_FINAL5_CONCURRENT_CELLS
HERMES_CONTROLLERS = {
    "published-classic": "false",
    "corrected-trust": "true",
}
HERMES_MODEL_PRIORS = {
    "constant": "false",
    "zbl": "true",
}
HERMES_AMPLITUDE_POLICIES = {
    "published-ceiling": "true",
    "prior-only": "false",
}
HERMES_ORACLE_ADMISSION_POLICIES = {
    "append-all": "false",
    "information-gate": "true",
}
HERMES_GP_BACKENDS = {
    "dense-cholesky": "false",
    "hssvd": "true",
}
HERMES_MEASURED_RFF_FEATURES = 1500
HERMES_APPROXIMATION_LEVELS = {
    "exact": 0,
    "rff-measured-1500": HERMES_MEASURED_RFF_FEATURES,
}
HERMES_SURROGATE_CLAIM_POLICIES = {
    "recovered-gated": "true",
    "unconditional": "false",
}
HERMES_VARIANCE_CALIBRATION_POLICIES = {
    "uncalibrated": {"enabled": "false", "policy": "none"},
    "loo": {"enabled": "true", "policy": "row-median"},
    "geometry-block": {"enabled": "true", "policy": "geometry-block"},
}
HERMES_FINAL5_HISTORICAL_OPTION_SEMANTICS = {
    "--dimer-surrogate-claim-gate": {
        "recorded_value": "false",
        "effective_value": "true",
    }
}
HERMES_FACTORIAL_ARMS = {
    f"{model_prior}--{amplitude_policy}--{controller}": {
        "model_prior": model_prior,
        "amplitude_policy": amplitude_policy,
        "controller": controller,
    }
    for model_prior in HERMES_MODEL_PRIORS
    for amplitude_policy in HERMES_AMPLITUDE_POLICIES
    for controller in HERMES_CONTROLLERS
}
HERMES_SERVING_ARMS = {
    f"{gp_backend}--{admission_policy}": {
        "gp_backend": gp_backend,
        "admission_policy": admission_policy,
        "variance_calibration": "uncalibrated",
    }
    for gp_backend in HERMES_GP_BACKENDS
    for admission_policy in HERMES_ORACLE_ADMISSION_POLICIES
}
HERMES_CONTROLLER_SELECTION_LABELS = (
    "singlet/067",
    "doublet/050",
    "doublet/102",
    "doublet/087",
    "singlet/132",
    "singlet/224",
    "singlet/256",
    "doublet/168",
    "singlet/086",
    "singlet/054",
    "singlet/134",
    "singlet/138",
    "singlet/158",
    "singlet/163",
)
HERMES_FINAL5_CONTROLLER_OPTIONS = ("--dimer-outer-trust-rejection",)
HERMES_FINAL5_REQUIRED_RUNTIME_ARTIFACTS = (
    "libgpr_optim",
    "container_image",
)
HERMES_FINAL5_OPTIONAL_RUNTIME_ARTIFACTS = ("oracle_overlay",)
HERMES_FINAL5_REQUIRED_BUILD_FEATURES = (
    "use_capnp",
    "use_readcon",
    "use_rgpot_nwchem",
)
HERMES_FINAL5_ENVIRONMENT = {
    "OMP_NUM_THREADS": str(HERMES_FINAL5_THREADS_PER_CELL),
    "OPENBLAS_NUM_THREADS": str(HERMES_FINAL5_THREADS_PER_CELL),
    "MKL_NUM_THREADS": str(HERMES_FINAL5_THREADS_PER_CELL),
    "OMP_DYNAMIC": "false",
    "MKL_DYNAMIC": "false",
}
HERMES_FINAL5_FIXED_OPTIONS = {
    "--potential": "nwchem",
    "--nwchem-basis": "3-21G",
    "--nwchem-theory": "scf",
    "--nwchem-charge": "0",
    "--nwchem-maxiter": "200",
    # 1e-8 is twenty thousand times finer than the 0.01 eV/A dimer force
    # tolerance can resolve, and it buys nothing the search can use. It
    # does cost cells: the engine converges the energy SCF and then fails
    # inside the gradient module, errquits, and MPI_ABORTs from within
    # task_gradient, taking the whole cell. singlet/038 resists every
    # solver control tried against that abort -- nr, diis at 10 and 20,
    # maxsub, tol2e, levelshift, six hundred iterations, an atomic guess
    # -- and converges at 1e-6.
    "--nwchem-scf-thresh": "1e-6",
    "--uncertainty-mode": "map",
    "--hyperparameter-mode": "scg",
    "--hyperparameter-objective": "nlml",
    "--gp-learn-noise": "false",
    "--variance-accept-tau": "0",
    "--variance-accept-tau-relative": "0",
    "--gp-model-profile": "gprd_zbl",
    "--gp-zbl-prior-mean": "true",
    "--gp-full-refits": "true",
    "--gp-warm-start-max-iter": "0",
    "--gp-hssvd": "true",
    "--gp-loo-variance-calibration": "true",
    "--gp-variance-calibration-policy": "row-median",
    "--gp-hssvd-objective-contractions": "true",
    "--gp-hssvd-dual-chop-tol": "1e-6",
    "--gp-hssvd-dual-randomized-sketch": "0",
    "--gp-hssvd-dual-lapack-rrr": "false",
    "--gp-hssvd-local-active-set-size": "0",
    "--gp-hssvd-local-posterior-active-set-size": "0",
    "--gp-no-output-norm": "true",
    "--gp-published-magn-ceiling": "true",
    "--gp-lengthscale-floor": "0",
    "--gp-barrier-floor": "0",
    "--gp-robust-magn-seed": "false",
    "--gp-refresh-signal-prior": "false",
    "--gp-hdf5-trace": "false",
    "--use-psis-laplace": "false",
    "--use-psis-deterministic": "true",
    "--use-delta-method": "false",
    "--rff-features": "0",
    "--dimer-walk-mode": "classic",
    "--dimer-surrogate-claim-gate": "true",
    "--dimer-deep-rescue": "false",
    "--dimer-adaptive-depth": "false",
    "--dimer-inner-stagnation-tol": "0",
    "--dimer-monotone-threshold": "false",
    "--dimer-published-force-metric": "true",
    "--dimer-adaptive-es-threshold": "true",
    "--dimer-es-dist-metric": "emd",
    "--dimer-tolerance-divisor": "10",
    "--dimer-classic-excursion-bound": "false",
    "--dimer-oracle-admission-gate": "true",
    "--dimer-max-energy": "10",
    "--dimer-local-active-set": "false",
    "--dimer-acquisition": "false",
    "--dimer-acquisition-progress": "false",
    "--dimer-riemannian-min-mode": "false",
    "--dimer-prune": "false",
    "--dimer-data-distance-frac": "0",
    "--dimer-data-distance-interatomic": "false",
    "--dimer-measure-distance-frac": "0",
    "--dimer-excursion-radius-frac": "0",
    "--dimer-excursion-tau": "-1",
    "--dimer-hssvd-analytic-curvature": "true",
    "--dimer-imspe-soft-threshold": "0",
    "--dimer-imspe-history-size": "0",
    "--dimer-pre-oracle-emd-near-skip": "false",
    "--eval-image1-each-phase": "false",
    "--theta-shift-skip-tol": "0",
    "--theta-shift-skip-auto": "false",
}
HERMES_FINAL5_INPUT_DEFINED_OPTIONS = (
    "--dimer-inner-max-iter",
    "--dimer-init-rotations",
    "--convergence-force-norm",
    "--curvature-mode",
    "--actdist-fro",
    "--evict-frozen",
    "--nn-frozen",
    "--radius-only",
)
HERMES_FINAL5_CELL_OPTIONS = (
    "--pos",
    "--orient",
    "--config",
    "--nwchem-multiplicity",
    "--nwchem-scf-type",
)
HERMES_FINAL5_ABSENT_OPTIONS = {
    "--device": "inactive because FINAL5 fixes the NWChem potential",
    "--model": "inactive because FINAL5 fixes the NWChem potential",
    "--nwchem-dft-xc": "inactive because FINAL5 fixes the SCF theory",
    "--nwchem-dft-energy-convergence": ("inactive because FINAL5 fixes the SCF theory"),
    "--dimer-miscalibration-tolerance": (
        "inactive because FINAL5 disables adaptive depth"
    ),
    "--dimer-honesty-scale": ("alias inactive because FINAL5 disables adaptive depth"),
}
GPRD_NONCAMPAIGN_OPTIONS = (
    "--help",
    "--version",
    "--report-level",
    "--profile-dimer-times",
    "--profile-energy-split",
    "--profile-gradient-split",
)
HERMES_SPIN_RECIPES = {
    "singlet": {"multiplicity": "1", "scf_type": "rhf"},
    "doublet": {"multiplicity": "2", "scf_type": "uhf"},
}
HERMES_FINAL5_CELL_POLICY = {
    "fixture_root": "/opt/fixtures",
    "fixture_files": {
        "--pos": "pos.con",
        "--orient": "direction.dat",
        "--config": "params.bin",
    },
    "spin_recipes": {
        spin: {"count": count, **HERMES_SPIN_RECIPES[spin]}
        for spin, count in HERMES_SPIN_COUNTS
    },
}
REQUIRED_BUILD_FIELDS = (
    "compiler",
    "linker",
    "configured_features",
    "runtime_libraries",
)


def hermes_final5_argv(
    controller: str,
    model_prior: str = "zbl",
    amplitude_policy: str = "published-ceiling",
    admission_policy: str = "information-gate",
    gp_backend: str = "hssvd",
    claim_policy: str = "recovered-gated",
    variance_calibration: str = "loo",
    approximation: str = "exact",
) -> list[str]:
    if controller not in HERMES_CONTROLLERS:
        raise ValueError(f"unknown Hermes controller: {controller}")
    if model_prior not in HERMES_MODEL_PRIORS:
        raise ValueError(f"unknown Hermes model prior: {model_prior}")
    if amplitude_policy not in HERMES_AMPLITUDE_POLICIES:
        raise ValueError(f"unknown Hermes amplitude policy: {amplitude_policy}")
    if admission_policy not in HERMES_ORACLE_ADMISSION_POLICIES:
        raise ValueError(f"unknown Hermes oracle admission policy: {admission_policy}")
    if gp_backend not in HERMES_GP_BACKENDS:
        raise ValueError(f"unknown Hermes GP backend: {gp_backend}")
    if claim_policy not in HERMES_SURROGATE_CLAIM_POLICIES:
        raise ValueError(f"unknown Hermes surrogate claim policy: {claim_policy}")
    if variance_calibration not in HERMES_VARIANCE_CALIBRATION_POLICIES:
        raise ValueError(
            f"unknown Hermes variance calibration policy: {variance_calibration}"
        )
    if approximation not in HERMES_APPROXIMATION_LEVELS:
        raise ValueError(f"unknown Hermes approximation policy: {approximation}")
    argv = ["gprd"]
    for option, value in HERMES_FINAL5_FIXED_OPTIONS.items():
        if option == "--gp-zbl-prior-mean":
            value = HERMES_MODEL_PRIORS[model_prior]
        elif option == "--gp-published-magn-ceiling":
            value = HERMES_AMPLITUDE_POLICIES[amplitude_policy]
        elif option == "--dimer-oracle-admission-gate":
            value = HERMES_ORACLE_ADMISSION_POLICIES[admission_policy]
        elif option == "--gp-hssvd":
            value = HERMES_GP_BACKENDS[gp_backend]
        elif option == "--gp-loo-variance-calibration":
            value = HERMES_VARIANCE_CALIBRATION_POLICIES[variance_calibration][
                "enabled"
            ]
        elif option == "--gp-variance-calibration-policy":
            value = HERMES_VARIANCE_CALIBRATION_POLICIES[variance_calibration][
                "policy"
            ]
        elif option == "--dimer-surrogate-claim-gate":
            value = HERMES_SURROGATE_CLAIM_POLICIES[claim_policy]
        elif option == "--rff-features":
            value = str(HERMES_APPROXIMATION_LEVELS[approximation])
        argv.extend((option, value))
        if option == "--dimer-walk-mode":
            argv.extend(
                (
                    "--dimer-outer-trust-rejection",
                    HERMES_CONTROLLERS[controller],
                )
            )
    return argv


def hermes_final5_cell_argv(
    controller: str,
    cell: str,
    model_prior: str = "zbl",
    amplitude_policy: str = "published-ceiling",
    admission_policy: str = "information-gate",
    gp_backend: str = "hssvd",
    claim_policy: str = "recovered-gated",
    variance_calibration: str = "loo",
    approximation: str = "exact",
) -> list[str]:
    if cell not in expected_hermes_labels():
        raise ValueError(f"invalid Hermes cell: {cell}")
    spin, _, _ = cell.partition("/")
    recipe = HERMES_FINAL5_CELL_POLICY["spin_recipes"][spin]
    fixture_root = Path(HERMES_FINAL5_CELL_POLICY["fixture_root"]) / cell
    argv = ["gprd"]
    for option, filename in HERMES_FINAL5_CELL_POLICY["fixture_files"].items():
        argv.extend((option, str(fixture_root / filename)))
    argv.extend(
        (
            "--nwchem-multiplicity",
            str(recipe["multiplicity"]),
            "--nwchem-scf-type",
            str(recipe["scf_type"]),
        )
    )
    argv.extend(
        hermes_final5_argv(
            controller,
            model_prior,
            amplitude_policy,
            admission_policy,
            gp_backend,
            claim_policy,
            variance_calibration,
            approximation,
        )[1:]
    )
    return argv


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_record(path: Path | str) -> dict[str, Any]:
    artifact = Path(path).resolve(strict=True)
    if not artifact.is_file():
        raise ValueError(f"campaign artifact is not a file: {artifact}")
    return {
        "path": str(artifact),
        "size": artifact.stat().st_size,
        "sha256": sha256_file(artifact),
    }


def _runtime_artifact_records(
    runtime_artifacts: Mapping[str, Path | str],
) -> dict[str, dict[str, Any]]:
    names = {str(name) for name in runtime_artifacts}
    required = set(HERMES_FINAL5_REQUIRED_RUNTIME_ARTIFACTS)
    allowed = required | set(HERMES_FINAL5_OPTIONAL_RUNTIME_ARTIFACTS)
    missing = sorted(required - names)
    unexpected = sorted(names - allowed)
    if missing:
        raise ValueError("missing runtime artifacts: " + ", ".join(missing))
    if unexpected:
        raise ValueError("unexpected runtime artifacts: " + ", ".join(unexpected))
    return {name: artifact_record(runtime_artifacts[name]) for name in sorted(names)}


def _validate_runtime_artifact_records(value: Any) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("campaign manifest has no runtime artifact records")
    names = {str(name) for name in value}
    required = set(HERMES_FINAL5_REQUIRED_RUNTIME_ARTIFACTS)
    allowed = required | set(HERMES_FINAL5_OPTIONAL_RUNTIME_ARTIFACTS)
    if not required.issubset(names) or not names.issubset(allowed):
        raise ValueError("campaign manifest runtime artifact set mismatch")
    for name in sorted(names):
        record = value.get(name)
        _validate_artifact_record(record, f"runtime artifact {name}")


def _validate_artifact_record(value: Any, kind: str) -> None:
    if not isinstance(value, Mapping):
        raise ValueError(f"invalid {kind} record")
    path = value.get("path")
    size = value.get("size")
    digest = value.get("sha256")
    digest_characters = hashlib.sha256().digest_size * 2
    digest_pattern = re.compile(rf"[0-9a-f]{{{digest_characters}}}")
    if not isinstance(path, str) or not path:
        raise ValueError(f"invalid {kind} path")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ValueError(f"invalid {kind} size")
    if not isinstance(digest, str) or digest_pattern.fullmatch(digest) is None:
        raise ValueError(f"invalid {kind} digest")


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    return sha256_bytes(_canonical_json(manifest))


def expected_hermes_labels() -> tuple[str, ...]:
    return tuple(
        f"{spin}/{index:03d}"
        for spin, count in HERMES_SPIN_COUNTS
        for index in range(count)
    )


def build_hermes_input_manifest(fixtures_root: Path | str) -> dict[str, Any]:
    root = Path(fixtures_root).resolve(strict=True)
    systems: dict[str, dict[str, Any]] = {}
    for label in expected_hermes_labels():
        files: dict[str, Any] = {}
        for name in HERMES_FIXTURE_FILES:
            path = root / label / name
            if not path.is_file():
                raise ValueError(f"missing Hermes fixture: {label}/{name}")
            files[name] = {
                "path": f"{label}/{name}",
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        systems[label] = files
    return {
        "schema": "gpr-optim-hermes-inputs-v1",
        "benchmark": HERMES_FINAL5_BENCHMARK,
        "systems": systems,
    }


def _require_mapping_fields(
    value: Mapping[str, Any], fields: Iterable[str], kind: str
) -> None:
    missing = [field for field in fields if value.get(field) in (None, "")]
    if missing:
        raise ValueError(f"{kind} is missing: {', '.join(missing)}")


def _option_value(argv: Sequence[str], option: str) -> str:
    positions = [index for index, value in enumerate(argv) if value == option]
    if len(positions) != 1:
        raise ValueError(f"campaign argv must name {option} exactly once")
    position = positions[0]
    if position + 1 >= len(argv):
        raise ValueError(f"campaign argv has no value for {option}")
    return str(argv[position + 1])


def _validate_final5_contract(
    controller: str,
    argv: Sequence[str],
    environment: Mapping[str, Any],
    resources: Mapping[str, Any],
    model_prior: str = "zbl",
    amplitude_policy: str = "published-ceiling",
    admission_policy: str = "information-gate",
    gp_backend: str = "hssvd",
    claim_policy: str = "recovered-gated",
    variance_calibration: str = "loo",
    approximation: str = "exact",
) -> None:
    if controller not in HERMES_CONTROLLERS:
        raise ValueError(f"unknown Hermes controller: {controller}")
    if model_prior not in HERMES_MODEL_PRIORS:
        raise ValueError(f"unknown Hermes model prior: {model_prior}")
    if amplitude_policy not in HERMES_AMPLITUDE_POLICIES:
        raise ValueError(f"unknown Hermes amplitude policy: {amplitude_policy}")
    if admission_policy not in HERMES_ORACLE_ADMISSION_POLICIES:
        raise ValueError(f"unknown Hermes oracle admission policy: {admission_policy}")
    if gp_backend not in HERMES_GP_BACKENDS:
        raise ValueError(f"unknown Hermes GP backend: {gp_backend}")
    if claim_policy not in HERMES_SURROGATE_CLAIM_POLICIES:
        raise ValueError(f"unknown Hermes surrogate claim policy: {claim_policy}")
    if variance_calibration not in HERMES_VARIANCE_CALIBRATION_POLICIES:
        raise ValueError(
            f"unknown Hermes variance calibration policy: {variance_calibration}"
        )
    if approximation not in HERMES_APPROXIMATION_LEVELS:
        raise ValueError(f"unknown Hermes approximation policy: {approximation}")

    for option, required in HERMES_FINAL5_FIXED_OPTIONS.items():
        if option == "--gp-zbl-prior-mean":
            required = HERMES_MODEL_PRIORS[model_prior]
        elif option == "--gp-published-magn-ceiling":
            required = HERMES_AMPLITUDE_POLICIES[amplitude_policy]
        elif option == "--dimer-oracle-admission-gate":
            required = HERMES_ORACLE_ADMISSION_POLICIES[admission_policy]
        elif option == "--gp-hssvd":
            required = HERMES_GP_BACKENDS[gp_backend]
        elif option == "--gp-loo-variance-calibration":
            required = HERMES_VARIANCE_CALIBRATION_POLICIES[variance_calibration][
                "enabled"
            ]
        elif option == "--gp-variance-calibration-policy":
            required = HERMES_VARIANCE_CALIBRATION_POLICIES[variance_calibration][
                "policy"
            ]
        elif option == "--dimer-surrogate-claim-gate":
            required = HERMES_SURROGATE_CLAIM_POLICIES[claim_policy]
        elif option == "--rff-features":
            required = str(HERMES_APPROXIMATION_LEVELS[approximation])
        actual = _option_value(argv, option)
        if actual != required:
            raise ValueError(f"FINAL5 requires {option}={required}, received {actual}")
    for option in HERMES_FINAL5_INPUT_DEFINED_OPTIONS:
        if option in argv:
            raise ValueError(
                f"FINAL5 requires {option} to remain defined by params.bin"
            )
    outer_rejection = _option_value(argv, "--dimer-outer-trust-rejection")
    if outer_rejection != HERMES_CONTROLLERS[controller]:
        raise ValueError("controller and --dimer-outer-trust-rejection disagree")
    if list(argv) != hermes_final5_argv(
        controller,
        model_prior,
        amplitude_policy,
        admission_policy,
        gp_backend,
        claim_policy,
        variance_calibration,
        approximation,
    ):
        raise ValueError("FINAL5 campaign argv does not match canonical argv")

    try:
        allocation_cpus = int(resources["allocation_cpus"])
        threads_per_cell = int(resources["threads_per_cell"])
        concurrent_cells = int(resources["concurrent_cells"])
        cell_wall_seconds = int(resources["cell_wall_seconds"])
        shard_count = int(resources["shard_count"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid FINAL5 resource record") from error
    if allocation_cpus != HERMES_FINAL5_ALLOCATION_CPUS:
        raise ValueError("FINAL5 allocation_cpus must match the 128-CPU contract")
    if threads_per_cell != HERMES_FINAL5_THREADS_PER_CELL:
        raise ValueError("FINAL5 threads_per_cell must match the eight-thread contract")
    if concurrent_cells != HERMES_FINAL5_CONCURRENT_CELLS:
        raise ValueError("FINAL5 concurrent_cells must consume the allocation exactly")
    if concurrent_cells * threads_per_cell != allocation_cpus:
        raise ValueError("FINAL5 cell resources oversubscribe the allocation")
    if cell_wall_seconds != HERMES_FINAL5_CELL_WALL_SECONDS:
        raise ValueError("FINAL5 cell_wall_seconds must match the measured protocol")
    if shard_count != HERMES_FINAL5_SHARD_COUNT:
        raise ValueError("FINAL5 shard_count must cover one concurrent cell wave")
    _require_mapping_fields(resources, ("scheduler", "host"), "resources")

    for key, required in HERMES_FINAL5_ENVIRONMENT.items():
        actual = str(environment.get(key, "")).lower()
        if actual != required:
            raise ValueError(
                f"FINAL5 environment requires {key}={required}, received "
                f"{environment.get(key)!r}"
            )


def _validate_final5_cell_policy(cell_policy: Any) -> None:
    if cell_policy != HERMES_FINAL5_CELL_POLICY:
        raise ValueError("FINAL5 cell command policy mismatch")


def _validate_historical_option_semantics(value: Any) -> None:
    if value != HERMES_FINAL5_HISTORICAL_OPTION_SEMANTICS:
        raise ValueError("FINAL5 historical option semantics mismatch")


def _validate_final5_build(build: Any) -> None:
    if not isinstance(build, Mapping):
        raise ValueError("campaign manifest has no build metadata")
    _require_mapping_fields(build, REQUIRED_BUILD_FIELDS, "build metadata")
    configured_features = build.get("configured_features")
    if not isinstance(configured_features, Mapping):
        raise ValueError("build configured_features is not a mapping")
    for feature in HERMES_FINAL5_REQUIRED_BUILD_FEATURES:
        if configured_features.get(feature) is not True:
            raise ValueError(f"FINAL5 build requires {feature}=true")


def build_campaign_manifest(
    *,
    benchmark: str,
    controller: str,
    source: Mapping[str, Any],
    executable: Path | str,
    runtime_artifacts: Mapping[str, Path | str],
    input_manifest: Path | str,
    scorer: Path | str,
    argv: Sequence[str],
    environment: Mapping[str, Any],
    resources: Mapping[str, Any],
    build: Mapping[str, Any],
) -> dict[str, Any]:
    if benchmark != HERMES_FINAL5_BENCHMARK:
        raise ValueError(f"unsupported strict campaign benchmark: {benchmark}")
    _require_mapping_fields(source, ("revision", "dirty", "patch_sha256"), "source")
    digest_characters = hashlib.sha256().digest_size * 2
    if len(str(source["patch_sha256"])) != digest_characters:
        raise ValueError("source patch_sha256 is not a SHA-256 digest")
    _validate_final5_build(build)
    if not argv:
        raise ValueError("campaign argv is empty")
    _validate_final5_contract(controller, argv, environment, resources)

    return {
        "schema": CAMPAIGN_SCHEMA,
        "benchmark": benchmark,
        "controller": controller,
        "historical_option_semantics": copy.deepcopy(
            HERMES_FINAL5_HISTORICAL_OPTION_SEMANTICS
        ),
        "source": dict(source),
        "executable": artifact_record(executable),
        "runtime_artifacts": _runtime_artifact_records(runtime_artifacts),
        "inputs": artifact_record(input_manifest),
        "scorer": artifact_record(scorer),
        "argv": [str(value) for value in argv],
        "cell_policy": copy.deepcopy(HERMES_FINAL5_CELL_POLICY),
        "environment": {str(key): str(value) for key, value in environment.items()},
        "resources": dict(resources),
        "build": dict(build),
    }


def _manifest_factor_levels(manifest: Mapping[str, Any]) -> tuple[str, str]:
    factorial = manifest.get("factorial")
    if factorial is None:
        return "zbl", "published-ceiling"
    if not isinstance(factorial, Mapping):
        raise ValueError("campaign factorial record is not a mapping")
    controller = str(manifest.get("controller", ""))
    model_prior = str(factorial.get("model_prior", ""))
    amplitude_policy = str(factorial.get("amplitude_policy", ""))
    expected = {
        "model_prior": model_prior,
        "amplitude_policy": amplitude_policy,
        "controller": controller,
    }
    if dict(factorial) != expected:
        raise ValueError("campaign factorial record mismatch")
    if model_prior not in HERMES_MODEL_PRIORS:
        raise ValueError(f"unknown Hermes model prior: {model_prior}")
    if amplitude_policy not in HERMES_AMPLITUDE_POLICIES:
        raise ValueError(f"unknown Hermes amplitude policy: {amplitude_policy}")
    return model_prior, amplitude_policy


def _manifest_model_prior(manifest: Mapping[str, Any]) -> str:
    return _manifest_factor_levels(manifest)[0]


def _manifest_amplitude_policy(manifest: Mapping[str, Any]) -> str:
    return _manifest_factor_levels(manifest)[1]


def _manifest_admission_policy(manifest: Mapping[str, Any]) -> str:
    serving = manifest.get("serving")
    if serving is not None:
        return _manifest_serving_levels(manifest)[1]
    policy = str(manifest.get("admission_policy", "information-gate"))
    if policy not in HERMES_ORACLE_ADMISSION_POLICIES:
        raise ValueError(f"unknown Hermes oracle admission policy: {policy}")
    return policy


def _manifest_serving_levels(manifest: Mapping[str, Any]) -> tuple[str, str, str]:
    serving = manifest.get("serving")
    if serving is None:
        return "hssvd", _manifest_admission_policy(manifest), "loo"
    if not isinstance(serving, Mapping):
        raise ValueError("campaign serving record is not a mapping")
    gp_backend = str(serving.get("gp_backend", ""))
    admission_policy = str(serving.get("admission_policy", ""))
    variance_calibration = str(serving.get("variance_calibration", ""))
    expected = {
        "gp_backend": gp_backend,
        "admission_policy": admission_policy,
        "variance_calibration": variance_calibration,
    }
    if dict(serving) != expected:
        raise ValueError("campaign serving record mismatch")
    if gp_backend not in HERMES_GP_BACKENDS:
        raise ValueError(f"unknown Hermes GP backend: {gp_backend}")
    if admission_policy not in HERMES_ORACLE_ADMISSION_POLICIES:
        raise ValueError(f"unknown Hermes oracle admission policy: {admission_policy}")
    if variance_calibration != "uncalibrated":
        raise ValueError(
            "Hermes serving comparisons require uncalibrated posterior variance"
        )
    return gp_backend, admission_policy, variance_calibration


def _manifest_gp_backend(manifest: Mapping[str, Any]) -> str:
    return _manifest_serving_levels(manifest)[0]


def _manifest_claim_policy(manifest: Mapping[str, Any]) -> str:
    policy = str(manifest.get("claim_policy", "recovered-gated"))
    if policy not in HERMES_SURROGATE_CLAIM_POLICIES:
        raise ValueError(f"unknown Hermes surrogate claim policy: {policy}")
    return policy


def _manifest_variance_calibration(manifest: Mapping[str, Any]) -> str:
    if "serving" in manifest:
        if "variance_calibration" in manifest:
            raise ValueError(
                "campaign cannot combine serving and variance-calibration records"
            )
        return _manifest_serving_levels(manifest)[2]
    policy = str(manifest.get("variance_calibration", "loo"))
    if policy not in HERMES_VARIANCE_CALIBRATION_POLICIES:
        raise ValueError(f"unknown Hermes variance calibration policy: {policy}")
    return policy


def _manifest_approximation(manifest: Mapping[str, Any]) -> str:
    approximation = str(manifest.get("approximation", "exact"))
    if approximation not in HERMES_APPROXIMATION_LEVELS:
        raise ValueError(f"unknown Hermes approximation policy: {approximation}")
    return approximation


def build_hermes_factorial_manifest(
    base_manifest: Mapping[str, Any], model_prior: str, amplitude_policy: str
) -> dict[str, Any]:
    if "factorial" in base_manifest:
        raise ValueError("factorial manifest must derive from a FINAL5 base")
    controller = str(base_manifest.get("controller", ""))
    _validate_selection_manifest(base_manifest, controller)
    if model_prior not in HERMES_MODEL_PRIORS:
        raise ValueError(f"unknown Hermes model prior: {model_prior}")
    if amplitude_policy not in HERMES_AMPLITUDE_POLICIES:
        raise ValueError(f"unknown Hermes amplitude policy: {amplitude_policy}")

    manifest = copy.deepcopy(dict(base_manifest))
    manifest["argv"] = hermes_final5_argv(controller, model_prior, amplitude_policy)
    manifest["factorial"] = {
        "model_prior": model_prior,
        "amplitude_policy": amplitude_policy,
        "controller": controller,
    }
    _validate_selection_manifest(
        manifest,
        controller,
        model_prior=model_prior,
        amplitude_policy=amplitude_policy,
    )
    return manifest


def build_hermes_admission_manifest(
    base_manifest: Mapping[str, Any], admission_policy: str
) -> dict[str, Any]:
    if "admission_policy" in base_manifest:
        raise ValueError("admission manifest must derive from an unfactored base")
    controller = str(base_manifest.get("controller", ""))
    model_prior = _manifest_model_prior(base_manifest)
    amplitude_policy = _manifest_amplitude_policy(base_manifest)
    _validate_selection_manifest(
        base_manifest,
        controller,
        model_prior=model_prior,
        amplitude_policy=amplitude_policy,
    )
    if admission_policy not in HERMES_ORACLE_ADMISSION_POLICIES:
        raise ValueError(f"unknown Hermes oracle admission policy: {admission_policy}")

    manifest = copy.deepcopy(dict(base_manifest))
    manifest["argv"] = hermes_final5_argv(
        controller, model_prior, amplitude_policy, admission_policy
    )
    manifest["admission_policy"] = admission_policy
    _validate_selection_manifest(
        manifest,
        controller,
        model_prior=model_prior,
        amplitude_policy=amplitude_policy,
        admission_policy=admission_policy,
    )
    return manifest


def build_hermes_serving_manifest(
    base_manifest: Mapping[str, Any], gp_backend: str, admission_policy: str
) -> dict[str, Any]:
    if "serving" in base_manifest or "admission_policy" in base_manifest:
        raise ValueError("serving manifest must derive from an unfactored base")
    controller = str(base_manifest.get("controller", ""))
    model_prior = _manifest_model_prior(base_manifest)
    amplitude_policy = _manifest_amplitude_policy(base_manifest)
    _validate_selection_manifest(
        base_manifest,
        controller,
        model_prior=model_prior,
        amplitude_policy=amplitude_policy,
    )
    if gp_backend not in HERMES_GP_BACKENDS:
        raise ValueError(f"unknown Hermes GP backend: {gp_backend}")
    if admission_policy not in HERMES_ORACLE_ADMISSION_POLICIES:
        raise ValueError(f"unknown Hermes oracle admission policy: {admission_policy}")

    manifest = copy.deepcopy(dict(base_manifest))
    manifest["argv"] = hermes_final5_argv(
        controller,
        model_prior,
        amplitude_policy,
        admission_policy,
        gp_backend,
        variance_calibration="uncalibrated",
    )
    manifest["serving"] = {
        "gp_backend": gp_backend,
        "admission_policy": admission_policy,
        "variance_calibration": "uncalibrated",
    }
    _validate_selection_manifest(
        manifest,
        controller,
        model_prior=model_prior,
        amplitude_policy=amplitude_policy,
        admission_policy=admission_policy,
        gp_backend=gp_backend,
        variance_calibration="uncalibrated",
    )
    return manifest


def build_hermes_approximation_manifest(
    base_manifest: Mapping[str, Any], approximation: str
) -> dict[str, Any]:
    if "approximation" in base_manifest:
        raise ValueError("approximation manifest must derive from an unfactored base")
    controller = str(base_manifest.get("controller", ""))
    model_prior = _manifest_model_prior(base_manifest)
    amplitude_policy = _manifest_amplitude_policy(base_manifest)
    admission_policy = _manifest_admission_policy(base_manifest)
    gp_backend = _manifest_gp_backend(base_manifest)
    claim_policy = _manifest_claim_policy(base_manifest)
    variance_calibration = _manifest_variance_calibration(base_manifest)
    _validate_selection_manifest(
        base_manifest,
        controller,
        model_prior=model_prior,
        amplitude_policy=amplitude_policy,
        admission_policy=admission_policy,
        gp_backend=gp_backend,
        claim_policy=claim_policy,
        variance_calibration=variance_calibration,
    )
    if approximation not in HERMES_APPROXIMATION_LEVELS:
        raise ValueError(f"unknown Hermes approximation policy: {approximation}")

    manifest = copy.deepcopy(dict(base_manifest))
    manifest["argv"] = hermes_final5_argv(
        controller,
        model_prior,
        amplitude_policy,
        admission_policy,
        gp_backend,
        claim_policy,
        variance_calibration,
        approximation,
    )
    manifest["approximation"] = approximation
    _validate_selection_manifest(
        manifest,
        controller,
        model_prior=model_prior,
        amplitude_policy=amplitude_policy,
        admission_policy=admission_policy,
        gp_backend=gp_backend,
        claim_policy=claim_policy,
        variance_calibration=variance_calibration,
        approximation=approximation,
    )
    return manifest


def build_hermes_claim_manifest(
    base_manifest: Mapping[str, Any], claim_policy: str
) -> dict[str, Any]:
    if "claim_policy" in base_manifest:
        raise ValueError("claim manifest must derive from an unfactored base")
    controller = str(base_manifest.get("controller", ""))
    model_prior = _manifest_model_prior(base_manifest)
    amplitude_policy = _manifest_amplitude_policy(base_manifest)
    admission_policy = _manifest_admission_policy(base_manifest)
    gp_backend = _manifest_gp_backend(base_manifest)
    variance_calibration = _manifest_variance_calibration(base_manifest)
    _validate_selection_manifest(
        base_manifest,
        controller,
        model_prior=model_prior,
        amplitude_policy=amplitude_policy,
        admission_policy=admission_policy,
        gp_backend=gp_backend,
        variance_calibration=variance_calibration,
    )
    if claim_policy not in HERMES_SURROGATE_CLAIM_POLICIES:
        raise ValueError(f"unknown Hermes surrogate claim policy: {claim_policy}")

    manifest = copy.deepcopy(dict(base_manifest))
    manifest["argv"] = hermes_final5_argv(
        controller,
        model_prior,
        amplitude_policy,
        admission_policy,
        gp_backend,
        claim_policy,
        variance_calibration,
    )
    manifest["claim_policy"] = claim_policy
    _validate_selection_manifest(
        manifest,
        controller,
        model_prior=model_prior,
        amplitude_policy=amplitude_policy,
        admission_policy=admission_policy,
        gp_backend=gp_backend,
        claim_policy=claim_policy,
        variance_calibration=variance_calibration,
    )
    return manifest


def build_hermes_calibration_manifest(
    base_manifest: Mapping[str, Any], variance_calibration: str
) -> dict[str, Any]:
    if "variance_calibration" in base_manifest or "serving" in base_manifest:
        raise ValueError(
            "variance-calibration manifest must derive from an unfactored base"
        )
    controller = str(base_manifest.get("controller", ""))
    model_prior = _manifest_model_prior(base_manifest)
    amplitude_policy = _manifest_amplitude_policy(base_manifest)
    admission_policy = _manifest_admission_policy(base_manifest)
    gp_backend = _manifest_gp_backend(base_manifest)
    claim_policy = _manifest_claim_policy(base_manifest)
    _validate_selection_manifest(
        base_manifest,
        controller,
        model_prior=model_prior,
        amplitude_policy=amplitude_policy,
        admission_policy=admission_policy,
        gp_backend=gp_backend,
        claim_policy=claim_policy,
    )
    if gp_backend != "hssvd":
        raise ValueError("variance calibration requires the HS-SVD backend")
    if variance_calibration not in HERMES_VARIANCE_CALIBRATION_POLICIES:
        raise ValueError(
            f"unknown Hermes variance calibration policy: {variance_calibration}"
        )

    manifest = copy.deepcopy(dict(base_manifest))
    manifest["argv"] = hermes_final5_argv(
        controller,
        model_prior,
        amplitude_policy,
        admission_policy,
        gp_backend,
        claim_policy,
        variance_calibration,
    )
    manifest["variance_calibration"] = variance_calibration
    _validate_selection_manifest(
        manifest,
        controller,
        model_prior=model_prior,
        amplitude_policy=amplitude_policy,
        admission_policy=admission_policy,
        gp_backend=gp_backend,
        claim_policy=claim_policy,
        variance_calibration=variance_calibration,
    )
    return manifest


def verify_campaign_manifest(
    manifest: Mapping[str, Any],
    executable: Path | str,
    runtime_artifacts: Mapping[str, Path | str],
    *,
    expected_controller: str | None = None,
) -> str:
    if manifest.get("schema") != CAMPAIGN_SCHEMA:
        raise ValueError("campaign manifest schema mismatch")
    if manifest.get("benchmark") != HERMES_FINAL5_BENCHMARK:
        raise ValueError("campaign benchmark mismatch")
    if (
        expected_controller is not None
        and manifest.get("controller") != expected_controller
    ):
        raise ValueError("campaign controller mismatch")
    _validate_final5_contract(
        str(manifest.get("controller", "")),
        list(manifest.get("argv", [])),
        dict(manifest.get("environment", {})),
        dict(manifest.get("resources", {})),
        _manifest_model_prior(manifest),
        _manifest_amplitude_policy(manifest),
        _manifest_admission_policy(manifest),
        _manifest_gp_backend(manifest),
        _manifest_claim_policy(manifest),
        _manifest_variance_calibration(manifest),
        _manifest_approximation(manifest),
    )
    _validate_final5_cell_policy(manifest.get("cell_policy"))
    _validate_historical_option_semantics(manifest.get("historical_option_semantics"))
    _validate_final5_build(manifest.get("build"))
    executable_record = manifest.get("executable")
    if not isinstance(executable_record, Mapping):
        raise ValueError("campaign manifest has no executable record")
    actual = artifact_record(executable)
    if actual["sha256"] != executable_record.get("sha256"):
        raise ValueError("executable digest mismatch")
    if actual["size"] != executable_record.get("size"):
        raise ValueError("executable size mismatch")
    expected_runtime = manifest.get("runtime_artifacts")
    _validate_runtime_artifact_records(expected_runtime)
    assert isinstance(expected_runtime, Mapping)
    if {str(name) for name in runtime_artifacts} != set(expected_runtime):
        raise ValueError("runtime artifact set mismatch")
    actual_runtime = _runtime_artifact_records(runtime_artifacts)
    for name, actual_record in actual_runtime.items():
        expected_record = expected_runtime.get(name)
        if not isinstance(expected_record, Mapping):
            raise ValueError(f"invalid runtime artifact record: {name}")
        if actual_record["sha256"] != expected_record.get("sha256"):
            raise ValueError(f"runtime artifact digest mismatch: {name}")
        if actual_record["size"] != expected_record.get("size"):
            raise ValueError(f"runtime artifact size mismatch: {name}")
    return manifest_sha256(manifest)


def final5_shell_argv(manifest: Mapping[str, Any]) -> str:
    if manifest.get("schema") != CAMPAIGN_SCHEMA:
        raise ValueError("campaign manifest schema mismatch")
    if manifest.get("benchmark") != HERMES_FINAL5_BENCHMARK:
        raise ValueError("campaign benchmark mismatch")
    _validate_runtime_artifact_records(manifest.get("runtime_artifacts"))
    _validate_historical_option_semantics(manifest.get("historical_option_semantics"))
    raw_argv = manifest.get("argv")
    if not isinstance(raw_argv, Sequence) or isinstance(raw_argv, (str, bytes)):
        raise ValueError("campaign argv is not a sequence")
    argv = [str(token) for token in raw_argv]
    if not argv or Path(argv[0]).name != "gprd":
        raise ValueError("campaign argv must name the gprd executable")
    shell_word = re.compile(r"[A-Za-z0-9_+./=-]+")
    flags = argv[1:]
    if any(shell_word.fullmatch(token) is None for token in flags):
        raise ValueError("campaign argv contains a non-shell-safe token")
    _validate_final5_contract(
        str(manifest.get("controller", "")),
        argv,
        dict(manifest.get("environment", {})),
        dict(manifest.get("resources", {})),
        _manifest_model_prior(manifest),
        _manifest_amplitude_policy(manifest),
        _manifest_admission_policy(manifest),
        _manifest_gp_backend(manifest),
        _manifest_claim_policy(manifest),
        _manifest_variance_calibration(manifest),
        _manifest_approximation(manifest),
    )
    _validate_final5_cell_policy(manifest.get("cell_policy"))
    return " ".join(flags)


def final5_cell_shell_argv(manifest: Mapping[str, Any], cell: str) -> str:
    final5_shell_argv(manifest)
    argv = hermes_final5_cell_argv(
        str(manifest.get("controller", "")),
        cell,
        _manifest_model_prior(manifest),
        _manifest_amplitude_policy(manifest),
        _manifest_admission_policy(manifest),
        _manifest_gp_backend(manifest),
        _manifest_claim_policy(manifest),
        _manifest_variance_calibration(manifest),
        _manifest_approximation(manifest),
    )
    shell_word = re.compile(r"[A-Za-z0-9_+./=-]+")
    flags = argv[1:]
    if any(shell_word.fullmatch(token) is None for token in flags):
        raise ValueError("campaign cell argv contains a non-shell-safe token")
    return " ".join(flags)


def final5_launch_plan(manifest: Mapping[str, Any]) -> tuple[int, int, int, int]:
    final5_shell_argv(manifest)
    resources = dict(manifest.get("resources", {}))
    return (
        int(resources["threads_per_cell"]),
        int(resources["concurrent_cells"]),
        int(resources["cell_wall_seconds"]),
        int(resources["shard_count"]),
    )


def score_hermes_campaign(
    manifest: Mapping[str, Any], rows: Iterable[Mapping[str, Any]]
) -> dict[str, Any]:
    if manifest.get("schema") != CAMPAIGN_SCHEMA:
        raise ValueError("campaign manifest schema mismatch")
    if manifest.get("benchmark") != HERMES_FINAL5_BENCHMARK:
        raise ValueError("campaign benchmark mismatch")
    executable = manifest.get("executable")
    if not isinstance(executable, Mapping) or not executable.get("sha256"):
        raise ValueError("campaign manifest has no executable digest")
    _validate_runtime_artifact_records(manifest.get("runtime_artifacts"))
    _validate_historical_option_semantics(manifest.get("historical_option_semantics"))
    raw_argv = manifest.get("argv")
    if not isinstance(raw_argv, Sequence) or isinstance(raw_argv, (str, bytes)):
        raise ValueError("campaign argv is not a sequence")
    _validate_final5_contract(
        str(manifest.get("controller", "")),
        [str(token) for token in raw_argv],
        dict(manifest.get("environment", {})),
        dict(manifest.get("resources", {})),
        _manifest_model_prior(manifest),
        _manifest_amplitude_policy(manifest),
        _manifest_admission_policy(manifest),
        _manifest_gp_backend(manifest),
        _manifest_claim_policy(manifest),
        _manifest_variance_calibration(manifest),
        _manifest_approximation(manifest),
    )
    _validate_final5_cell_policy(manifest.get("cell_policy"))

    expected_manifest = manifest_sha256(manifest)
    expected_executable = str(executable["sha256"])
    indexed: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        cell = str(row.get("cell", ""))
        if not cell:
            raise ValueError("Hermes result row has no cell")
        if cell in indexed:
            raise ValueError(f"duplicate Hermes cell: {cell}")
        indexed[cell] = row

    expected = set(expected_hermes_labels())
    observed = set(indexed)
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing:
        raise ValueError("missing Hermes cells: " + ", ".join(missing))
    if extra:
        raise ValueError("unexpected Hermes cells: " + ", ".join(extra))

    for cell in expected_hermes_labels():
        row = indexed[cell]
        if str(row.get("manifest_sha256")) != expected_manifest:
            raise ValueError(f"manifest digest mismatch for {cell}")
        if str(row.get("executable_sha256")) != expected_executable:
            raise ValueError(f"executable digest mismatch for {cell}")
        if int(row.get("rc", -1)) != 0 or int(row.get("conv", 0)) != 1:
            raise ValueError(f"nonconverged Hermes cell: {cell}")

    cell_count = len(expected)
    score = {
        "schema": CAMPAIGN_SCHEMA,
        "benchmark": HERMES_FINAL5_BENCHMARK,
        "controller": manifest.get("controller"),
        "manifest_sha256": expected_manifest,
        "executable_sha256": expected_executable,
        "cells": cell_count,
        "converged": cell_count,
        "accepted": True,
    }
    factorial = manifest.get("factorial")
    if factorial is not None:
        score["factorial"] = dict(factorial)
    if "admission_policy" in manifest:
        score["admission_policy"] = _manifest_admission_policy(manifest)
    if "serving" in manifest:
        score["serving"] = dict(manifest["serving"])
    if "claim_policy" in manifest:
        score["claim_policy"] = _manifest_claim_policy(manifest)
    if "variance_calibration" in manifest:
        score["variance_calibration"] = _manifest_variance_calibration(manifest)
    if "approximation" in manifest:
        score["approximation"] = _manifest_approximation(manifest)
    return score


def _validate_selection_manifest(
    manifest: Mapping[str, Any],
    controller: str,
    *,
    model_prior: str = "zbl",
    amplitude_policy: str = "published-ceiling",
    admission_policy: str = "information-gate",
    gp_backend: str = "hssvd",
    claim_policy: str = "recovered-gated",
    variance_calibration: str = "loo",
    approximation: str = "exact",
) -> None:
    if manifest.get("schema") != CAMPAIGN_SCHEMA:
        raise ValueError("campaign manifest schema mismatch")
    if manifest.get("benchmark") != HERMES_FINAL5_BENCHMARK:
        raise ValueError("campaign benchmark mismatch")
    if manifest.get("controller") != controller:
        raise ValueError(f"selection manifest controller mismatch: {controller}")

    source = manifest.get("source")
    if not isinstance(source, Mapping):
        raise ValueError("campaign manifest has no source record")
    _require_mapping_fields(source, ("revision", "dirty", "patch_sha256"), "source")
    digest_characters = hashlib.sha256().digest_size * 2
    if (
        re.fullmatch(rf"[0-9a-f]{{{digest_characters}}}", str(source["patch_sha256"]))
        is None
    ):
        raise ValueError("source patch_sha256 is not a SHA-256 digest")

    _validate_artifact_record(manifest.get("executable"), "executable")
    _validate_runtime_artifact_records(manifest.get("runtime_artifacts"))
    _validate_artifact_record(manifest.get("inputs"), "input manifest")
    _validate_artifact_record(manifest.get("scorer"), "scorer")

    _validate_final5_build(manifest.get("build"))

    raw_argv = manifest.get("argv")
    if not isinstance(raw_argv, Sequence) or isinstance(raw_argv, (str, bytes)):
        raise ValueError("campaign argv is not a sequence")
    _validate_final5_contract(
        controller,
        [str(token) for token in raw_argv],
        dict(manifest.get("environment", {})),
        dict(manifest.get("resources", {})),
        model_prior,
        amplitude_policy,
        admission_policy,
        gp_backend,
        claim_policy,
        variance_calibration,
        approximation,
    )
    _validate_final5_cell_policy(manifest.get("cell_policy"))
    _validate_historical_option_semantics(manifest.get("historical_option_semantics"))


def _controller_neutral_manifest(
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    neutral = copy.deepcopy(dict(manifest))
    neutral.pop("controller", None)
    argv = list(neutral["argv"])
    option = HERMES_FINAL5_CONTROLLER_OPTIONS[0]
    option_index = argv.index(option)
    argv[option_index + 1] = None
    neutral["argv"] = argv
    return neutral


def _result_integer(
    row: Mapping[str, Any], key: str, cell: str, *, nullable: bool = False
) -> int | None:
    raw_value = row.get(key)
    if nullable and raw_value == "NA":
        return None
    if isinstance(raw_value, bool):
        raise ValueError(f"invalid {key} for selection cell {cell}")
    try:
        value = int(str(raw_value))
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid {key} for selection cell {cell}") from error
    if str(value) != str(raw_value) or value < 0:
        raise ValueError(f"invalid {key} for selection cell {cell}")
    return value


def _selection_arm_summary(
    manifest: Mapping[str, Any], rows: Iterable[Mapping[str, Any]]
) -> dict[str, Any]:
    expected_manifest = manifest_sha256(manifest)
    executable = manifest["executable"]
    assert isinstance(executable, Mapping)
    expected_executable = str(executable["sha256"])
    indexed: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        cell = str(row.get("cell", ""))
        if not cell:
            raise ValueError("Hermes selection result row has no cell")
        if cell in indexed:
            raise ValueError(f"duplicate selection cell: {cell}")
        indexed[cell] = row

    expected = set(HERMES_CONTROLLER_SELECTION_LABELS)
    observed = set(indexed)
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing:
        raise ValueError("missing selection cells: " + ", ".join(missing))
    if extra:
        raise ValueError("unexpected selection cells: " + ", ".join(extra))

    valid_cells: list[str] = []
    oracle_calls = 0
    wall_seconds = 0
    for cell in HERMES_CONTROLLER_SELECTION_LABELS:
        row = indexed[cell]
        if str(row.get("manifest_sha256")) != expected_manifest:
            raise ValueError(f"manifest digest mismatch for {cell}")
        if str(row.get("executable_sha256")) != expected_executable:
            raise ValueError(f"executable digest mismatch for {cell}")
        return_code = _result_integer(row, "rc", cell)
        converged = _result_integer(row, "conv", cell)
        if converged not in (0, 1):
            raise ValueError(f"invalid conv for selection cell {cell}")
        evaluations = _result_integer(row, "evals", cell, nullable=True)
        seconds = _result_integer(row, "secs", cell)
        assert return_code is not None
        assert converged is not None
        assert seconds is not None
        if return_code == 0 and converged == 1:
            if evaluations is None:
                raise ValueError(f"invalid evals for selection cell {cell}")
            valid_cells.append(cell)
            oracle_calls += evaluations
            wall_seconds += seconds

    return {
        "manifest_sha256": expected_manifest,
        "executable_sha256": expected_executable,
        "cells": len(HERMES_CONTROLLER_SELECTION_LABELS),
        "valid": len(valid_cells),
        "valid_cells": valid_cells,
        "oracle_calls": oracle_calls,
        "wall_seconds": wall_seconds,
    }


def select_hermes_controller(
    published_manifest: Mapping[str, Any],
    published_rows: Iterable[Mapping[str, Any]],
    corrected_manifest: Mapping[str, Any],
    corrected_rows: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    published_controller = "published-classic"
    corrected_controller = "corrected-trust"
    _validate_selection_manifest(published_manifest, published_controller)
    _validate_selection_manifest(corrected_manifest, corrected_controller)
    if _controller_neutral_manifest(published_manifest) != _controller_neutral_manifest(
        corrected_manifest
    ):
        raise ValueError("controller manifests differ beyond the controller option")

    arms = {
        published_controller: _selection_arm_summary(
            published_manifest, published_rows
        ),
        corrected_controller: _selection_arm_summary(
            corrected_manifest, corrected_rows
        ),
    }
    published = arms[published_controller]
    corrected = arms[corrected_controller]

    winner: str | None
    if published["valid"] != corrected["valid"]:
        winner = (
            published_controller
            if published["valid"] > corrected["valid"]
            else corrected_controller
        )
        decision = "valid-convergence"
    elif published["valid_cells"] != corrected["valid_cells"]:
        winner = None
        decision = "incomparable-valid-cell-sets"
    elif published["oracle_calls"] != corrected["oracle_calls"]:
        winner = (
            published_controller
            if published["oracle_calls"] < corrected["oracle_calls"]
            else corrected_controller
        )
        decision = "oracle-calls"
    elif published["wall_seconds"] != corrected["wall_seconds"]:
        winner = (
            published_controller
            if published["wall_seconds"] < corrected["wall_seconds"]
            else corrected_controller
        )
        decision = "wall-time"
    else:
        winner = None
        decision = "exact-tie"

    return {
        "schema": HERMES_CONTROLLER_SELECTION_SCHEMA,
        "benchmark": HERMES_FINAL5_BENCHMARK,
        "selection_cells": list(HERMES_CONTROLLER_SELECTION_LABELS),
        "arms": arms,
        "winner": winner,
        "decision": decision,
    }


def _factor_neutral_manifest(
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    neutral = copy.deepcopy(dict(manifest))
    neutral.pop("controller", None)
    neutral.pop("factorial", None)
    argv = list(neutral["argv"])
    for option in (
        "--gp-zbl-prior-mean",
        "--gp-published-magn-ceiling",
        "--dimer-outer-trust-rejection",
    ):
        option_index = argv.index(option)
        argv[option_index + 1] = None
    neutral["argv"] = argv
    return neutral


def _admission_neutral_manifest(
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    neutral = copy.deepcopy(dict(manifest))
    neutral.pop("admission_policy", None)
    argv = list(neutral["argv"])
    option_index = argv.index("--dimer-oracle-admission-gate")
    argv[option_index + 1] = None
    neutral["argv"] = argv
    return neutral


def _serving_neutral_manifest(
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    neutral = copy.deepcopy(dict(manifest))
    neutral.pop("serving", None)
    argv = list(neutral["argv"])
    for option in ("--gp-hssvd", "--dimer-oracle-admission-gate"):
        option_index = argv.index(option)
        argv[option_index + 1] = None
    neutral["argv"] = argv
    return neutral


def _approximation_neutral_manifest(
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    neutral = copy.deepcopy(dict(manifest))
    neutral.pop("approximation", None)
    argv = list(neutral["argv"])
    option_index = argv.index("--rff-features")
    argv[option_index + 1] = None
    neutral["argv"] = argv
    return neutral


def _claim_neutral_manifest(
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    neutral = copy.deepcopy(dict(manifest))
    neutral.pop("claim_policy", None)
    argv = list(neutral["argv"])
    option_index = argv.index("--dimer-surrogate-claim-gate")
    argv[option_index + 1] = None
    neutral["argv"] = argv
    return neutral


def _calibration_neutral_manifest(
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    neutral = copy.deepcopy(dict(manifest))
    neutral.pop("variance_calibration", None)
    argv = list(neutral["argv"])
    option_index = argv.index("--gp-loo-variance-calibration")
    argv[option_index + 1] = None
    policy_option_index = argv.index("--gp-variance-calibration-policy")
    argv[policy_option_index + 1] = None
    neutral["argv"] = argv
    return neutral


def _paired_validity_contrast(
    from_level: str,
    from_summary: Mapping[str, Any],
    to_level: str,
    to_summary: Mapping[str, Any],
) -> dict[str, Any]:
    from_valid = set(from_summary["valid_cells"])
    to_valid = set(to_summary["valid_cells"])
    return {
        "from": from_level,
        "to": to_level,
        "gains": [
            cell
            for cell in HERMES_CONTROLLER_SELECTION_LABELS
            if cell not in from_valid and cell in to_valid
        ],
        "losses": [
            cell
            for cell in HERMES_CONTROLLER_SELECTION_LABELS
            if cell in from_valid and cell not in to_valid
        ],
        "both_valid": [
            cell
            for cell in HERMES_CONTROLLER_SELECTION_LABELS
            if cell in from_valid and cell in to_valid
        ],
        "both_invalid": [
            cell
            for cell in HERMES_CONTROLLER_SELECTION_LABELS
            if cell not in from_valid and cell not in to_valid
        ],
    }


def _select_factorial_winner(
    summaries: Mapping[str, Mapping[str, Any]],
) -> tuple[str | None, str]:
    most_valid = max(summary["valid"] for summary in summaries.values())
    contenders = [
        arm for arm, summary in summaries.items() if summary["valid"] == most_valid
    ]
    if len(contenders) == 1:
        return contenders[0], "valid-convergence"

    valid_cell_sets = {tuple(summaries[arm]["valid_cells"]) for arm in contenders}
    if len(valid_cell_sets) != 1:
        return None, "incomparable-valid-cell-sets"

    fewest_calls = min(summaries[arm]["oracle_calls"] for arm in contenders)
    call_contenders = [
        arm for arm in contenders if summaries[arm]["oracle_calls"] == fewest_calls
    ]
    if len(call_contenders) == 1:
        return call_contenders[0], "oracle-calls"

    least_wall = min(summaries[arm]["wall_seconds"] for arm in call_contenders)
    wall_contenders = [
        arm for arm in call_contenders if summaries[arm]["wall_seconds"] == least_wall
    ]
    if len(wall_contenders) == 1:
        return wall_contenders[0], "wall-time"
    return None, "exact-tie"


def select_hermes_factorial(
    arms: Mapping[str, tuple[Mapping[str, Any], Iterable[Mapping[str, Any]]]],
) -> dict[str, Any]:
    expected_arms = set(HERMES_FACTORIAL_ARMS)
    observed_arms = set(arms)
    if observed_arms != expected_arms:
        missing = sorted(expected_arms - observed_arms)
        extra = sorted(observed_arms - expected_arms)
        details = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if extra:
            details.append("unexpected " + ", ".join(extra))
        raise ValueError("invalid Hermes factorial arms: " + "; ".join(details))

    neutral_reference: dict[str, Any] | None = None
    summaries: dict[str, dict[str, Any]] = {}
    for arm, factors in HERMES_FACTORIAL_ARMS.items():
        manifest, rows = arms[arm]
        if manifest.get("factorial") != factors:
            raise ValueError(f"factorial record mismatch for arm {arm}")
        controller = factors["controller"]
        model_prior = factors["model_prior"]
        amplitude_policy = factors["amplitude_policy"]
        _validate_selection_manifest(
            manifest,
            controller,
            model_prior=model_prior,
            amplitude_policy=amplitude_policy,
        )
        neutral = _factor_neutral_manifest(manifest)
        if neutral_reference is None:
            neutral_reference = neutral
        elif neutral != neutral_reference:
            raise ValueError("factorial manifests differ beyond the factors")
        summaries[arm] = _selection_arm_summary(manifest, rows)

    model_contrasts = {}
    for amplitude_policy in HERMES_AMPLITUDE_POLICIES:
        for controller in HERMES_CONTROLLERS:
            constant = summaries[f"constant--{amplitude_policy}--{controller}"]
            zbl = summaries[f"zbl--{amplitude_policy}--{controller}"]
            model_contrasts[f"{amplitude_policy}--{controller}"] = (
                _paired_validity_contrast("constant", constant, "zbl", zbl)
            )

    controller_contrasts = {}
    for model_prior in HERMES_MODEL_PRIORS:
        for amplitude_policy in HERMES_AMPLITUDE_POLICIES:
            classic = summaries[f"{model_prior}--{amplitude_policy}--published-classic"]
            trust = summaries[f"{model_prior}--{amplitude_policy}--corrected-trust"]
            controller_contrasts[f"{model_prior}--{amplitude_policy}"] = (
                _paired_validity_contrast(
                    "published-classic", classic, "corrected-trust", trust
                )
            )

    amplitude_contrasts = {}
    for model_prior in HERMES_MODEL_PRIORS:
        for controller in HERMES_CONTROLLERS:
            published = summaries[f"{model_prior}--published-ceiling--{controller}"]
            prior_only = summaries[f"{model_prior}--prior-only--{controller}"]
            amplitude_contrasts[f"{model_prior}--{controller}"] = (
                _paired_validity_contrast(
                    "published-ceiling", published, "prior-only", prior_only
                )
            )

    winner, decision = _select_factorial_winner(summaries)
    return {
        "schema": HERMES_FACTORIAL_SELECTION_SCHEMA,
        "benchmark": HERMES_FINAL5_BENCHMARK,
        "selection_cells": list(HERMES_CONTROLLER_SELECTION_LABELS),
        "arms": summaries,
        "contrasts": {
            "model_prior": model_contrasts,
            "controller": controller_contrasts,
            "amplitude_policy": amplitude_contrasts,
        },
        "winner": winner,
        "decision": decision,
    }


def select_hermes_admission(
    arms: Mapping[str, tuple[Mapping[str, Any], Iterable[Mapping[str, Any]]]],
) -> dict[str, Any]:
    expected_arms = set(HERMES_ORACLE_ADMISSION_POLICIES)
    observed_arms = set(arms)
    if observed_arms != expected_arms:
        missing = sorted(expected_arms - observed_arms)
        extra = sorted(observed_arms - expected_arms)
        details = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if extra:
            details.append("unexpected " + ", ".join(extra))
        raise ValueError("invalid Hermes admission arms: " + "; ".join(details))

    neutral_reference: dict[str, Any] | None = None
    for admission_policy in HERMES_ORACLE_ADMISSION_POLICIES:
        manifest, _ = arms[admission_policy]
        if manifest.get("admission_policy") != admission_policy:
            raise ValueError(
                f"admission policy record mismatch for arm {admission_policy}"
            )
        controller = str(manifest.get("controller", ""))
        _validate_selection_manifest(
            manifest,
            controller,
            model_prior=_manifest_model_prior(manifest),
            amplitude_policy=_manifest_amplitude_policy(manifest),
            admission_policy=admission_policy,
        )
        neutral = _admission_neutral_manifest(manifest)
        if neutral_reference is None:
            neutral_reference = neutral
        elif neutral != neutral_reference:
            raise ValueError("admission manifests differ beyond admission policy")

    summaries = {
        admission_policy: _selection_arm_summary(*arms[admission_policy])
        for admission_policy in HERMES_ORACLE_ADMISSION_POLICIES
    }
    append_all = summaries["append-all"]
    information_gate = summaries["information-gate"]
    winner, decision = _select_factorial_winner(summaries)
    return {
        "schema": HERMES_ADMISSION_SELECTION_SCHEMA,
        "benchmark": HERMES_FINAL5_BENCHMARK,
        "selection_cells": list(HERMES_CONTROLLER_SELECTION_LABELS),
        "arms": summaries,
        "contrast": _paired_validity_contrast(
            "append-all", append_all, "information-gate", information_gate
        ),
        "winner": winner,
        "decision": decision,
    }


def select_hermes_claim_policy(
    arms: Mapping[str, tuple[Mapping[str, Any], Iterable[Mapping[str, Any]]]],
) -> dict[str, Any]:
    expected_arms = set(HERMES_SURROGATE_CLAIM_POLICIES)
    observed_arms = set(arms)
    if observed_arms != expected_arms:
        missing = sorted(expected_arms - observed_arms)
        extra = sorted(observed_arms - expected_arms)
        details = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if extra:
            details.append("unexpected " + ", ".join(extra))
        raise ValueError("invalid Hermes claim-policy arms: " + "; ".join(details))

    neutral_reference: dict[str, Any] | None = None
    for claim_policy in HERMES_SURROGATE_CLAIM_POLICIES:
        manifest, _ = arms[claim_policy]
        if manifest.get("claim_policy") != claim_policy:
            raise ValueError(f"claim policy record mismatch for arm {claim_policy}")
        controller = str(manifest.get("controller", ""))
        _validate_selection_manifest(
            manifest,
            controller,
            model_prior=_manifest_model_prior(manifest),
            amplitude_policy=_manifest_amplitude_policy(manifest),
            admission_policy=_manifest_admission_policy(manifest),
            gp_backend=_manifest_gp_backend(manifest),
            claim_policy=claim_policy,
            variance_calibration=_manifest_variance_calibration(manifest),
        )
        neutral = _claim_neutral_manifest(manifest)
        if neutral_reference is None:
            neutral_reference = neutral
        elif neutral != neutral_reference:
            raise ValueError("claim manifests differ beyond claim policy")

    summaries = {
        claim_policy: _selection_arm_summary(*arms[claim_policy])
        for claim_policy in HERMES_SURROGATE_CLAIM_POLICIES
    }
    recovered = summaries["recovered-gated"]
    unconditional = summaries["unconditional"]
    winner, decision = _select_factorial_winner(summaries)
    return {
        "schema": HERMES_CLAIM_SELECTION_SCHEMA,
        "benchmark": HERMES_FINAL5_BENCHMARK,
        "selection_cells": list(HERMES_CONTROLLER_SELECTION_LABELS),
        "arms": summaries,
        "contrast": _paired_validity_contrast(
            "recovered-gated", recovered, "unconditional", unconditional
        ),
        "winner": winner,
        "decision": decision,
    }


def select_hermes_variance_calibration(
    arms: Mapping[str, tuple[Mapping[str, Any], Iterable[Mapping[str, Any]]]],
) -> dict[str, Any]:
    expected_arms = set(HERMES_VARIANCE_CALIBRATION_POLICIES)
    observed_arms = set(arms)
    if observed_arms != expected_arms:
        missing = sorted(expected_arms - observed_arms)
        extra = sorted(observed_arms - expected_arms)
        details = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if extra:
            details.append("unexpected " + ", ".join(extra))
        raise ValueError(
            "invalid Hermes variance-calibration arms: " + "; ".join(details)
        )

    neutral_reference: dict[str, Any] | None = None
    for variance_calibration in HERMES_VARIANCE_CALIBRATION_POLICIES:
        manifest, _ = arms[variance_calibration]
        if manifest.get("variance_calibration") != variance_calibration:
            raise ValueError(
                f"variance calibration record mismatch for arm {variance_calibration}"
            )
        controller = str(manifest.get("controller", ""))
        gp_backend = _manifest_gp_backend(manifest)
        if gp_backend != "hssvd":
            raise ValueError("variance calibration requires the HS-SVD backend")
        _validate_selection_manifest(
            manifest,
            controller,
            model_prior=_manifest_model_prior(manifest),
            amplitude_policy=_manifest_amplitude_policy(manifest),
            admission_policy=_manifest_admission_policy(manifest),
            gp_backend=gp_backend,
            claim_policy=_manifest_claim_policy(manifest),
            variance_calibration=variance_calibration,
        )
        neutral = _calibration_neutral_manifest(manifest)
        if neutral_reference is None:
            neutral_reference = neutral
        elif neutral != neutral_reference:
            raise ValueError(
                "variance calibration manifests differ beyond variance calibration"
            )

    summaries = {
        variance_calibration: _selection_arm_summary(*arms[variance_calibration])
        for variance_calibration in HERMES_VARIANCE_CALIBRATION_POLICIES
    }
    uncalibrated = summaries["uncalibrated"]
    loo = summaries["loo"]
    geometry_block = summaries["geometry-block"]
    winner, decision = _select_factorial_winner(summaries)
    contrasts = {
        "uncalibrated-to-loo": _paired_validity_contrast(
            "uncalibrated", uncalibrated, "loo", loo
        ),
        "uncalibrated-to-geometry-block": _paired_validity_contrast(
            "uncalibrated", uncalibrated, "geometry-block", geometry_block
        ),
        "loo-to-geometry-block": _paired_validity_contrast(
            "loo", loo, "geometry-block", geometry_block
        ),
    }
    return {
        "schema": HERMES_CALIBRATION_SELECTION_SCHEMA,
        "benchmark": HERMES_FINAL5_BENCHMARK,
        "selection_cells": list(HERMES_CONTROLLER_SELECTION_LABELS),
        "arms": summaries,
        "contrast": contrasts["uncalibrated-to-loo"],
        "contrasts": contrasts,
        "winner": winner,
        "decision": decision,
    }


def select_hermes_serving(
    arms: Mapping[str, tuple[Mapping[str, Any], Iterable[Mapping[str, Any]]]],
) -> dict[str, Any]:
    expected_arms = set(HERMES_SERVING_ARMS)
    observed_arms = set(arms)
    if observed_arms != expected_arms:
        missing = sorted(expected_arms - observed_arms)
        extra = sorted(observed_arms - expected_arms)
        details = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if extra:
            details.append("unexpected " + ", ".join(extra))
        raise ValueError("invalid Hermes serving arms: " + "; ".join(details))

    neutral_reference: dict[str, Any] | None = None
    summaries: dict[str, dict[str, Any]] = {}
    for arm, factors in HERMES_SERVING_ARMS.items():
        manifest, rows = arms[arm]
        if manifest.get("serving") != factors:
            raise ValueError(f"serving record mismatch for arm {arm}")
        controller = str(manifest.get("controller", ""))
        _validate_selection_manifest(
            manifest,
            controller,
            model_prior=_manifest_model_prior(manifest),
            amplitude_policy=_manifest_amplitude_policy(manifest),
            admission_policy=factors["admission_policy"],
            gp_backend=factors["gp_backend"],
            variance_calibration=factors["variance_calibration"],
        )
        neutral = _serving_neutral_manifest(manifest)
        if neutral_reference is None:
            neutral_reference = neutral
        elif neutral != neutral_reference:
            raise ValueError("serving manifests differ beyond serving policy")
        summaries[arm] = _selection_arm_summary(manifest, rows)

    backend_contrasts = {}
    for admission_policy in HERMES_ORACLE_ADMISSION_POLICIES:
        dense = summaries[f"dense-cholesky--{admission_policy}"]
        hssvd = summaries[f"hssvd--{admission_policy}"]
        backend_contrasts[admission_policy] = _paired_validity_contrast(
            "dense-cholesky", dense, "hssvd", hssvd
        )

    admission_contrasts = {}
    for gp_backend in HERMES_GP_BACKENDS:
        append_all = summaries[f"{gp_backend}--append-all"]
        information_gate = summaries[f"{gp_backend}--information-gate"]
        admission_contrasts[gp_backend] = _paired_validity_contrast(
            "append-all", append_all, "information-gate", information_gate
        )

    winner, decision = _select_factorial_winner(summaries)
    return {
        "schema": HERMES_SERVING_SELECTION_SCHEMA,
        "benchmark": HERMES_FINAL5_BENCHMARK,
        "selection_cells": list(HERMES_CONTROLLER_SELECTION_LABELS),
        "arms": summaries,
        "contrasts": {
            "gp_backend": backend_contrasts,
            "admission_policy": admission_contrasts,
        },
        "winner": winner,
        "decision": decision,
    }


def select_hermes_approximation(
    arms: Mapping[str, tuple[Mapping[str, Any], Iterable[Mapping[str, Any]]]],
) -> dict[str, Any]:
    expected_arms = set(HERMES_APPROXIMATION_LEVELS)
    observed_arms = set(arms)
    if observed_arms != expected_arms:
        missing = sorted(expected_arms - observed_arms)
        extra = sorted(observed_arms - expected_arms)
        details = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if extra:
            details.append("unexpected " + ", ".join(extra))
        raise ValueError("invalid Hermes approximation arms: " + "; ".join(details))

    neutral_reference: dict[str, Any] | None = None
    summaries: dict[str, dict[str, Any]] = {}
    for approximation in HERMES_APPROXIMATION_LEVELS:
        manifest, rows = arms[approximation]
        if manifest.get("approximation") != approximation:
            raise ValueError(
                f"approximation record mismatch for arm {approximation}"
            )
        controller = str(manifest.get("controller", ""))
        _validate_selection_manifest(
            manifest,
            controller,
            model_prior=_manifest_model_prior(manifest),
            amplitude_policy=_manifest_amplitude_policy(manifest),
            admission_policy=_manifest_admission_policy(manifest),
            gp_backend=_manifest_gp_backend(manifest),
            claim_policy=_manifest_claim_policy(manifest),
            variance_calibration=_manifest_variance_calibration(manifest),
            approximation=approximation,
        )
        neutral = _approximation_neutral_manifest(manifest)
        if neutral_reference is None:
            neutral_reference = neutral
        elif neutral != neutral_reference:
            raise ValueError(
                "approximation manifests differ beyond approximation policy"
            )
        summaries[approximation] = _selection_arm_summary(manifest, rows)

    exact = summaries["exact"]
    rff = summaries["rff-measured-1500"]
    winner, decision = _select_factorial_winner(summaries)
    return {
        "schema": HERMES_APPROXIMATION_SELECTION_SCHEMA,
        "benchmark": HERMES_FINAL5_BENCHMARK,
        "selection_cells": list(HERMES_CONTROLLER_SELECTION_LABELS),
        "arms": summaries,
        "contrast": _paired_validity_contrast(
            "exact", exact, "rff-measured-1500", rff
        ),
        "winner": winner,
        "decision": decision,
    }


def parse_hermes_result_lines(paths: Iterable[Path | str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path_like in paths:
        path = Path(path_like)
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                fields = line.split()
                if not fields or "/" not in fields[0]:
                    continue
                row: dict[str, Any] = {"cell": fields[0]}
                for field in fields[1:]:
                    if "=" not in field:
                        continue
                    key, value = field.split("=", 1)
                    row[key] = value
                required = (
                    "rc",
                    "conv",
                    "manifest_sha256",
                    "executable_sha256",
                )
                missing = [key for key in required if key not in row]
                if missing:
                    raise ValueError(
                        f"{path}:{line_number}: missing " + ", ".join(missing)
                    )
                rows.append(row)
    return rows


def capture_source_state(source_root: Path | str) -> dict[str, Any]:
    root = Path(source_root).resolve(strict=True)

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(root), *args])

    revision = git("rev-parse", "HEAD").decode().strip()
    status = git("status", "--porcelain=v1", "--untracked-files=normal")
    untracked = [line for line in status.decode().splitlines() if line.startswith("??")]
    if untracked:
        raise ValueError(
            "source tree has untracked files that a tracked patch cannot encode: "
            + ", ".join(line[3:] for line in untracked)
        )
    patch = git("diff", "--binary", "HEAD")
    return {
        "revision": revision,
        "dirty": bool(patch),
        "patch_sha256": sha256_bytes(patch),
    }


def capture_build_metadata(
    build_dir: Path | str, executable: Path | str
) -> dict[str, Any]:
    build_root = Path(build_dir).resolve(strict=True)
    meson_info = build_root / "meson-info"

    def read_json(name: str, fallback: Any) -> Any:
        path = meson_info / name
        return (
            json.loads(path.read_text(encoding="utf-8")) if path.is_file() else fallback
        )

    runtime = subprocess.run(
        ["ldd", str(Path(executable).resolve(strict=True))],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    loader = subprocess.run(
        ["ldd", "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    build_options = read_json("intro-buildoptions.json", [])
    configured_features = {
        str(option.get("name")): option.get("value")
        for option in build_options
        if isinstance(option, Mapping) and "name" in option
    }
    return {
        "compiler": read_json("intro-compilers.json", {"status": "unavailable"}),
        "linker": loader[0] if loader else "unavailable",
        "configured_features": configured_features,
        "runtime_libraries": runtime,
    }


def _read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path | str, value: Any) -> None:
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _named_paths(values: Sequence[str]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for value in values:
        name, separator, raw_path = value.partition("=")
        if not separator or not name or not raw_path:
            raise ValueError("runtime artifact must have the form NAME=PATH")
        if name in paths:
            raise ValueError(f"duplicate runtime artifact: {name}")
        paths[name] = Path(raw_path)
    return paths


def _create_command(args: argparse.Namespace) -> int:
    environment = {key: os.environ.get(key, "") for key in HERMES_FINAL5_ENVIRONMENT}
    build = (
        _read_json(args.build_metadata)
        if args.build_metadata is not None
        else capture_build_metadata(args.build_dir, args.executable)
    )
    manifest = build_campaign_manifest(
        benchmark=args.benchmark,
        controller=args.controller,
        source=capture_source_state(args.source_root),
        executable=args.executable,
        runtime_artifacts=_named_paths(args.runtime_artifact),
        input_manifest=args.input_manifest,
        scorer=Path(__file__),
        argv=hermes_final5_argv(args.controller),
        environment=environment,
        resources={
            "scheduler": args.scheduler,
            "host": args.host,
            "allocation_cpus": args.allocation_cpus,
            "threads_per_cell": args.threads_per_cell,
            "concurrent_cells": args.concurrent_cells,
            "cell_wall_seconds": args.cell_wall_seconds,
            "shard_count": args.shard_count,
        },
        build=build,
    )
    _write_json(args.output, manifest)
    print(manifest_sha256(manifest))
    return 0


def _verify_command(args: argparse.Namespace) -> int:
    manifest = _read_json(args.manifest)
    print(
        verify_campaign_manifest(
            manifest,
            args.executable,
            _named_paths(args.runtime_artifact),
            expected_controller=args.expected_controller,
        )
    )
    return 0


def _emit_argv_command(args: argparse.Namespace) -> int:
    manifest = _read_json(args.manifest)
    if (
        args.expected_controller is not None
        and manifest.get("controller") != args.expected_controller
    ):
        raise ValueError("campaign controller mismatch")
    print(final5_shell_argv(manifest))
    return 0


def _emit_cell_argv_command(args: argparse.Namespace) -> int:
    manifest = _read_json(args.manifest)
    if (
        args.expected_controller is not None
        and manifest.get("controller") != args.expected_controller
    ):
        raise ValueError("campaign controller mismatch")
    print(final5_cell_shell_argv(manifest, args.cell))
    return 0


def _emit_launch_plan_command(args: argparse.Namespace) -> int:
    manifest = _read_json(args.manifest)
    if (
        args.expected_controller is not None
        and manifest.get("controller") != args.expected_controller
    ):
        raise ValueError("campaign controller mismatch")
    print(*final5_launch_plan(manifest))
    return 0


def _score_command(args: argparse.Namespace) -> int:
    manifest = _read_json(args.manifest)
    score = score_hermes_campaign(manifest, parse_hermes_result_lines(args.results))
    _write_json(args.output, score)
    print(json.dumps(score, sort_keys=True))
    return 0


def _select_controller_command(args: argparse.Namespace) -> int:
    selection = select_hermes_controller(
        _read_json(args.published_manifest),
        parse_hermes_result_lines(args.published_results),
        _read_json(args.corrected_manifest),
        parse_hermes_result_lines(args.corrected_results),
    )
    _write_json(args.output, selection)
    print(json.dumps(selection, sort_keys=True))
    return 0


def _factor_manifest_command(args: argparse.Namespace) -> int:
    manifest = build_hermes_factorial_manifest(
        _read_json(args.base_manifest), args.model_prior, args.amplitude_policy
    )
    _write_json(args.output, manifest)
    print(manifest_sha256(manifest))
    return 0


def _select_factorial_command(args: argparse.Namespace) -> int:
    manifests = _named_paths(args.arm_manifest)
    results = _named_paths(args.arm_results)
    if set(manifests) != set(results):
        raise ValueError("factorial manifest and result arm sets differ")
    selection = select_hermes_factorial(
        {
            arm: (
                _read_json(manifest_path),
                parse_hermes_result_lines([results[arm]]),
            )
            for arm, manifest_path in manifests.items()
        }
    )
    _write_json(args.output, selection)
    print(json.dumps(selection, sort_keys=True))
    return 0


def _factor_admission_command(args: argparse.Namespace) -> int:
    manifest = build_hermes_admission_manifest(
        _read_json(args.base_manifest), args.admission_policy
    )
    _write_json(args.output, manifest)
    print(manifest_sha256(manifest))
    return 0


def _select_admission_command(args: argparse.Namespace) -> int:
    manifests = _named_paths(args.arm_manifest)
    results = _named_paths(args.arm_results)
    if set(manifests) != set(results):
        raise ValueError("admission manifest and result arm sets differ")
    selection = select_hermes_admission(
        {
            arm: (
                _read_json(manifest_path),
                parse_hermes_result_lines([results[arm]]),
            )
            for arm, manifest_path in manifests.items()
        }
    )
    _write_json(args.output, selection)
    print(json.dumps(selection, sort_keys=True))
    return 0


def _factor_serving_command(args: argparse.Namespace) -> int:
    manifest = build_hermes_serving_manifest(
        _read_json(args.base_manifest), args.gp_backend, args.admission_policy
    )
    _write_json(args.output, manifest)
    print(manifest_sha256(manifest))
    return 0


def _select_serving_command(args: argparse.Namespace) -> int:
    manifests = _named_paths(args.arm_manifest)
    results = _named_paths(args.arm_results)
    if set(manifests) != set(results):
        raise ValueError("serving manifest and result arm sets differ")
    selection = select_hermes_serving(
        {
            arm: (
                _read_json(manifest_path),
                parse_hermes_result_lines([results[arm]]),
            )
            for arm, manifest_path in manifests.items()
        }
    )
    _write_json(args.output, selection)
    print(json.dumps(selection, sort_keys=True))
    return 0


def _factor_approximation_command(args: argparse.Namespace) -> int:
    manifest = build_hermes_approximation_manifest(
        _read_json(args.base_manifest), args.approximation
    )
    _write_json(args.output, manifest)
    print(manifest_sha256(manifest))
    return 0


def _select_approximation_command(args: argparse.Namespace) -> int:
    manifests = _named_paths(args.arm_manifest)
    results = _named_paths(args.arm_results)
    if set(manifests) != set(results):
        raise ValueError("approximation manifest and result arm sets differ")
    selection = select_hermes_approximation(
        {
            arm: (
                _read_json(manifest_path),
                parse_hermes_result_lines([results[arm]]),
            )
            for arm, manifest_path in manifests.items()
        }
    )
    _write_json(args.output, selection)
    print(json.dumps(selection, sort_keys=True))
    return 0


def _factor_claim_command(args: argparse.Namespace) -> int:
    manifest = build_hermes_claim_manifest(
        _read_json(args.base_manifest), args.claim_policy
    )
    _write_json(args.output, manifest)
    print(manifest_sha256(manifest))
    return 0


def _select_claim_command(args: argparse.Namespace) -> int:
    manifests = _named_paths(args.arm_manifest)
    results = _named_paths(args.arm_results)
    if set(manifests) != set(results):
        raise ValueError("claim manifest and result arm sets differ")
    selection = select_hermes_claim_policy(
        {
            arm: (
                _read_json(manifest_path),
                parse_hermes_result_lines([results[arm]]),
            )
            for arm, manifest_path in manifests.items()
        }
    )
    _write_json(args.output, selection)
    print(json.dumps(selection, sort_keys=True))
    return 0


def _factor_calibration_command(args: argparse.Namespace) -> int:
    manifest = build_hermes_calibration_manifest(
        _read_json(args.base_manifest), args.variance_calibration
    )
    _write_json(args.output, manifest)
    print(manifest_sha256(manifest))
    return 0


def _select_calibration_command(args: argparse.Namespace) -> int:
    manifests = _named_paths(args.arm_manifest)
    results = _named_paths(args.arm_results)
    if set(manifests) != set(results):
        raise ValueError("calibration manifest and result arm sets differ")
    selection = select_hermes_variance_calibration(
        {
            arm: (
                _read_json(manifest_path),
                parse_hermes_result_lines([results[arm]]),
            )
            for arm, manifest_path in manifests.items()
        }
    )
    _write_json(args.output, selection)
    print(json.dumps(selection, sort_keys=True))
    return 0


def _inputs_command(args: argparse.Namespace) -> int:
    manifest = build_hermes_input_manifest(args.fixtures_root)
    _write_json(args.output, manifest)
    print(manifest_sha256(manifest))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser("create", help="create a strict campaign manifest")
    create.add_argument("--benchmark", default=HERMES_FINAL5_BENCHMARK)
    create.add_argument(
        "--controller", required=True, choices=sorted(HERMES_CONTROLLERS)
    )
    create.add_argument("--source-root", type=Path, required=True)
    build_source = create.add_mutually_exclusive_group(required=True)
    build_source.add_argument("--build-dir", type=Path)
    build_source.add_argument("--build-metadata", type=Path)
    create.add_argument("--executable", type=Path, required=True)
    create.add_argument(
        "--runtime-artifact",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="runtime overlay or container image to pin",
    )
    create.add_argument("--input-manifest", type=Path, required=True)
    create.add_argument("--scheduler", required=True)
    create.add_argument("--host", required=True)
    create.add_argument(
        "--allocation-cpus", type=int, default=HERMES_FINAL5_ALLOCATION_CPUS
    )
    create.add_argument(
        "--threads-per-cell", type=int, default=HERMES_FINAL5_THREADS_PER_CELL
    )
    create.add_argument(
        "--concurrent-cells", type=int, default=HERMES_FINAL5_CONCURRENT_CELLS
    )
    create.add_argument(
        "--cell-wall-seconds", type=int, default=HERMES_FINAL5_CELL_WALL_SECONDS
    )
    create.add_argument("--shard-count", type=int, default=HERMES_FINAL5_SHARD_COUNT)
    create.add_argument("--output", type=Path, required=True)
    create.set_defaults(handler=_create_command)

    verify = commands.add_parser("verify", help="verify a manifest and executable")
    verify.add_argument("--manifest", type=Path, required=True)
    verify.add_argument("--executable", type=Path, required=True)
    verify.add_argument(
        "--runtime-artifact",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="runtime overlay or container image to verify",
    )
    verify.add_argument("--expected-controller", choices=sorted(HERMES_CONTROLLERS))
    verify.set_defaults(handler=_verify_command)

    emit_argv = commands.add_parser(
        "emit-argv", help="emit the validated FINAL5 policy as shell words"
    )
    emit_argv.add_argument("--manifest", type=Path, required=True)
    emit_argv.add_argument("--expected-controller", choices=sorted(HERMES_CONTROLLERS))
    emit_argv.set_defaults(handler=_emit_argv_command)

    emit_cell_argv = commands.add_parser(
        "emit-cell-argv",
        help="emit a validated FINAL5 cell command as shell words",
    )
    emit_cell_argv.add_argument("--manifest", type=Path, required=True)
    emit_cell_argv.add_argument("--cell", required=True)
    emit_cell_argv.add_argument(
        "--expected-controller", choices=sorted(HERMES_CONTROLLERS)
    )
    emit_cell_argv.set_defaults(handler=_emit_cell_argv_command)

    emit_launch_plan = commands.add_parser(
        "emit-launch-plan",
        help="emit the validated FINAL5 thread, concurrency, timeout, and shard plan",
    )
    emit_launch_plan.add_argument("--manifest", type=Path, required=True)
    emit_launch_plan.add_argument(
        "--expected-controller", choices=sorted(HERMES_CONTROLLERS)
    )
    emit_launch_plan.set_defaults(handler=_emit_launch_plan_command)

    inputs = commands.add_parser(
        "inputs-hermes", help="hash the complete Hermes fixture board"
    )
    inputs.add_argument("--fixtures-root", type=Path, required=True)
    inputs.add_argument("--output", type=Path, required=True)
    inputs.set_defaults(handler=_inputs_command)

    score = commands.add_parser("score-hermes", help="score an exact Hermes board")
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--results", type=Path, nargs="+", required=True)
    score.add_argument("--output", type=Path, required=True)
    score.set_defaults(handler=_score_command)

    select_controller = commands.add_parser(
        "select-hermes-controller",
        help="select a controller from the exact paired Hermes board",
    )
    select_controller.add_argument("--published-manifest", type=Path, required=True)
    select_controller.add_argument(
        "--published-results", type=Path, nargs="+", required=True
    )
    select_controller.add_argument("--corrected-manifest", type=Path, required=True)
    select_controller.add_argument(
        "--corrected-results", type=Path, nargs="+", required=True
    )
    select_controller.add_argument("--output", type=Path, required=True)
    select_controller.set_defaults(handler=_select_controller_command)

    factor_manifest = commands.add_parser(
        "factor-hermes-manifest",
        help="derive a model/prior-amplitude arm from a strict FINAL5 manifest",
    )
    factor_manifest.add_argument("--base-manifest", type=Path, required=True)
    factor_manifest.add_argument(
        "--model-prior", required=True, choices=sorted(HERMES_MODEL_PRIORS)
    )
    factor_manifest.add_argument(
        "--amplitude-policy",
        required=True,
        choices=sorted(HERMES_AMPLITUDE_POLICIES),
    )
    factor_manifest.add_argument("--output", type=Path, required=True)
    factor_manifest.set_defaults(handler=_factor_manifest_command)

    select_factorial = commands.add_parser(
        "select-hermes-factorial",
        help="select a model/amplitude/controller arm from the paired Hermes board",
    )
    select_factorial.add_argument(
        "--arm-manifest",
        action="append",
        default=[],
        metavar="ARM=PATH",
        help="factorial arm manifest; provide every declared arm",
    )
    select_factorial.add_argument(
        "--arm-results",
        action="append",
        default=[],
        metavar="ARM=PATH",
        help="factorial arm result file; provide every declared arm",
    )
    select_factorial.add_argument("--output", type=Path, required=True)
    select_factorial.set_defaults(handler=_select_factorial_command)

    factor_admission = commands.add_parser(
        "factor-hermes-admission",
        help="derive an oracle-admission arm from a selected FINAL5 manifest",
    )
    factor_admission.add_argument("--base-manifest", type=Path, required=True)
    factor_admission.add_argument(
        "--admission-policy",
        required=True,
        choices=sorted(HERMES_ORACLE_ADMISSION_POLICIES),
    )
    factor_admission.add_argument("--output", type=Path, required=True)
    factor_admission.set_defaults(handler=_factor_admission_command)

    select_admission = commands.add_parser(
        "select-hermes-admission",
        help="select an oracle-admission policy from the paired Hermes board",
    )
    select_admission.add_argument(
        "--arm-manifest",
        action="append",
        default=[],
        metavar="ARM=PATH",
        help="admission arm manifest; provide every declared arm",
    )
    select_admission.add_argument(
        "--arm-results",
        action="append",
        default=[],
        metavar="ARM=PATH",
        help="admission arm result file; provide every declared arm",
    )
    select_admission.add_argument("--output", type=Path, required=True)
    select_admission.set_defaults(handler=_select_admission_command)

    factor_serving = commands.add_parser(
        "factor-hermes-serving",
        help="derive a GP-backend/oracle-admission arm from a selected manifest",
    )
    factor_serving.add_argument("--base-manifest", type=Path, required=True)
    factor_serving.add_argument(
        "--gp-backend", required=True, choices=sorted(HERMES_GP_BACKENDS)
    )
    factor_serving.add_argument(
        "--admission-policy",
        required=True,
        choices=sorted(HERMES_ORACLE_ADMISSION_POLICIES),
    )
    factor_serving.add_argument("--output", type=Path, required=True)
    factor_serving.set_defaults(handler=_factor_serving_command)

    select_serving = commands.add_parser(
        "select-hermes-serving",
        help="select a GP serving policy from the crossed paired Hermes board",
    )
    select_serving.add_argument(
        "--arm-manifest",
        action="append",
        default=[],
        metavar="ARM=PATH",
        help="serving arm manifest; provide every declared arm",
    )
    select_serving.add_argument(
        "--arm-results",
        action="append",
        default=[],
        metavar="ARM=PATH",
        help="serving arm result file; provide every declared arm",
    )
    select_serving.add_argument("--output", type=Path, required=True)
    select_serving.set_defaults(handler=_select_serving_command)

    factor_approximation = commands.add_parser(
        "factor-hermes-approximation",
        help="derive an exact or measured-RFF arm from a selected manifest",
    )
    factor_approximation.add_argument("--base-manifest", type=Path, required=True)
    factor_approximation.add_argument(
        "--approximation",
        required=True,
        choices=sorted(HERMES_APPROXIMATION_LEVELS),
    )
    factor_approximation.add_argument("--output", type=Path, required=True)
    factor_approximation.set_defaults(handler=_factor_approximation_command)

    select_approximation = commands.add_parser(
        "select-hermes-approximation",
        help="select exact or measured RFF from a paired Hermes board",
    )
    select_approximation.add_argument(
        "--arm-manifest",
        action="append",
        default=[],
        metavar="ARM=PATH",
        help="approximation arm manifest; provide every declared arm",
    )
    select_approximation.add_argument(
        "--arm-results",
        action="append",
        default=[],
        metavar="ARM=PATH",
        help="approximation arm result file; provide every declared arm",
    )
    select_approximation.add_argument("--output", type=Path, required=True)
    select_approximation.set_defaults(handler=_select_approximation_command)

    factor_claim = commands.add_parser(
        "factor-hermes-claim",
        help="derive a surrogate-claim policy arm from a selected manifest",
    )
    factor_claim.add_argument("--base-manifest", type=Path, required=True)
    factor_claim.add_argument(
        "--claim-policy",
        required=True,
        choices=sorted(HERMES_SURROGATE_CLAIM_POLICIES),
    )
    factor_claim.add_argument("--output", type=Path, required=True)
    factor_claim.set_defaults(handler=_factor_claim_command)

    select_claim = commands.add_parser(
        "select-hermes-claim",
        help="select a surrogate-claim policy from the paired Hermes board",
    )
    select_claim.add_argument(
        "--arm-manifest",
        action="append",
        default=[],
        metavar="ARM=PATH",
        help="claim-policy arm manifest; provide every declared arm",
    )
    select_claim.add_argument(
        "--arm-results",
        action="append",
        default=[],
        metavar="ARM=PATH",
        help="claim-policy arm result file; provide every declared arm",
    )
    select_claim.add_argument("--output", type=Path, required=True)
    select_claim.set_defaults(handler=_select_claim_command)

    factor_calibration = commands.add_parser(
        "factor-hermes-calibration",
        help="derive a variance-calibration arm from a selected HS-SVD manifest",
    )
    factor_calibration.add_argument("--base-manifest", type=Path, required=True)
    factor_calibration.add_argument(
        "--variance-calibration",
        required=True,
        choices=sorted(HERMES_VARIANCE_CALIBRATION_POLICIES),
    )
    factor_calibration.add_argument("--output", type=Path, required=True)
    factor_calibration.set_defaults(handler=_factor_calibration_command)

    select_calibration = commands.add_parser(
        "select-hermes-calibration",
        help="select a variance-calibration policy from the paired Hermes board",
    )
    select_calibration.add_argument(
        "--arm-manifest",
        action="append",
        default=[],
        metavar="ARM=PATH",
        help="calibration arm manifest; provide every declared arm",
    )
    select_calibration.add_argument(
        "--arm-results",
        action="append",
        default=[],
        metavar="ARM=PATH",
        help="calibration arm result file; provide every declared arm",
    )
    select_calibration.add_argument("--output", type=Path, required=True)
    select_calibration.set_defaults(handler=_select_calibration_command)
    return parser


def main() -> int:
    args = _parser().parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
