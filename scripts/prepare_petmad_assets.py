#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tomllib


PETMAD_MODEL = "pet-mad"
PETMAD_SIZE = "s"
PETMAD_VERSION = "1.5.0"
PETMAD_MODEL_FILE = f"{PETMAD_MODEL}-{PETMAD_SIZE}-v{PETMAD_VERSION}.pt"


def default_petmad_assets(root: Path) -> dict[str, Path]:
    base = root / "bench_data" / "petmad"
    return {
        "pos": base / "d016_pos.con",
        "orient": base / "d016_direction.dat",
        "config": base / "d016_params.bin",
        "model": base / PETMAD_MODEL_FILE,
    }


def _populate_problem_group(cfg, problem) -> None:
    problem.actdistFro = cfg.get("actdistFro", 0.0)
    problem.dimerSep = cfg.get("dimerSep", 0.0)
    problem.methodRot = cfg.get("methodRot", "lbfgs")
    problem.methodTrans = cfg.get("methodTrans", "lbfgs")
    problem.divisorTdimerGP = cfg.get("divisorTdimerGP", 0)
    problem.midpointMaxDisp = cfg.get("midpointMaxDisp", 0.0)
    problem.ratioAtLimit = cfg.get("ratioAtLimit", 0.0)
    problem.finalConvergenceForce = cfg.get("finalConvergenceForce", 0.01)
    problem.convergenceForceNorm = cfg.get("convergenceForceNorm", "l2Norm")

    if "paramTrans" in cfg:
        params = cfg["paramTrans"]
        problem.paramTrans.stepLength = params.get("stepLength", 0.0)
        problem.paramTrans.maxStepLength = params.get("maxStepLength", 0.0)
        problem.paramTrans.rotremThresh = params.get("rotremThresh", 1.0e-6)

    if "initialRotations" in cfg:
        rotations = cfg["initialRotations"]
        problem.initialRotations.maxIterations = rotations.get("maxIterations", 0)
        problem.initialRotations.useGpr = rotations.get("useGpr", True)
        problem.initialRotations.convergenceAngle = rotations.get(
            "convergenceAngle", 0.0
        )

    if "relaxation" in cfg:
        relax_cfg = cfg["relaxation"]
        relax = problem.relaxation
        relax.maxOuterIterations = relax_cfg.get("maxOuterIterations", 0)
        relax.maxInnerIterations = relax_cfg.get("maxInnerIterations", 0)
        relax.maxRotationIterations = relax_cfg.get("maxRotationIterations", 0)
        relax.assumeManyIterations = relax_cfg.get("assumeManyIterations", False)
        relax.useGprForInitialTranslation = relax_cfg.get(
            "useGprForInitialTranslation", True
        )
        relax.warmupFromInitialLocation = relax_cfg.get(
            "num_bigiter_initloc", relax_cfg.get("numBigiterInitloc", 0)
        )
        relax.warmupFromInitHyperparameters = relax_cfg.get(
            "num_bigiter_initparam", relax_cfg.get("numBigiterInitparam", 0)
        )
        if "convergence" in relax_cfg:
            conv = relax_cfg["convergence"]
            relax.convergence.force = conv.get("force", 0.0)
            relax.convergence.angle = conv.get("angle", 0.0)


def _populate_optimizer(cfg, optimizer) -> None:
    optimizer.algorithm = cfg.get("algorithm", "scg")
    optimizer.checkDerivative = cfg.get("checkDerivative", False)
    optimizer.maxIter = cfg.get("maxIter", 0)
    optimizer.tolFunc = cfg.get("tolFunc", 0.0)
    optimizer.tolSol = cfg.get("tolSol", 0.0)

    # Farthest-point-sampling subset for each hyperparameter fit. Zero leaves
    # the library default; the published Hermes comparison pins 10 on EMD, and
    # neither field existed in the schema before, so a params.bin could not
    # carry that configuration.
    optimizer.fpsHistory = cfg.get("fpsHistory", 0)
    if "fpsMetric" in cfg:
        optimizer.fpsMetric = cfg["fpsMetric"]

    if optimizer.algorithm == "scg" and "scg" in cfg:
        scg = optimizer.init("scg")
        scg.lambdaLimit = cfg["scg"].get("lambdaLimit", 1.0e20)
        setattr(scg, "lambda", cfg["scg"].get("lambda", 0.0))
    elif optimizer.algorithm == "adam" and "adam" in cfg:
        adam = optimizer.init("adam")
        adam_cfg = cfg["adam"]
        adam.lr = adam_cfg.get("lr", 0.001)
        adam.lrd = adam_cfg.get("lrd", 0.999)
        adam.b1 = adam_cfg.get("b1", 0.9)
        adam.b2 = adam_cfg.get("b2", 0.999)
        adam.eps = adam_cfg.get("eps", 1.0e-8)
        adam.weightDecay = adam_cfg.get("weightDecay", 0.0)
        adam.amsgrad = adam_cfg.get("amsgrad", False)


def populate_message_from_toml(config: dict, schema_module):
    params = schema_module.InputParameters.new_message()

    if "cellDimensions" in config:
        dims = config["cellDimensions"]
        values = params.init("cellDimensions", len(dims))
        for index, dim in enumerate(dims):
            values[index] = dim

    if "runSelector" in config:
        selector_cfg = config["runSelector"]
        params.runSelector.iDist = selector_cfg.get("iDist", 0)
        params.runSelector.iRun = selector_cfg.get("iRun", 0)
        if "sepDists" in selector_cfg:
            sep_dists = selector_cfg["sepDists"]
            values = params.runSelector.init("sepDists", len(sep_dists))
            for index, dist in enumerate(sep_dists):
                values[index] = dist

    if "gpr" in config:
        gpr_cfg = config["gpr"]
        params.gpr.gpSigma2 = gpr_cfg.get("gpSigma2", 0.0)
        params.gpr.jitterSigma2 = gpr_cfg.get("jitterSigma2", 0.0)
        params.gpr.noiseSigma2 = gpr_cfg.get("noiseSigma2", 0.0)
        params.gpr.useAlphaKPredictMean = gpr_cfg.get("useAlphaKPredictMean", True)
        params.gpr.useAlphaKLaplaceMean = gpr_cfg.get("useAlphaKLaplaceMean", True)
        if "prior" in gpr_cfg:
            prior = gpr_cfg["prior"]
            params.gpr.prior.mu = prior.get("mu", 0.0)
            params.gpr.prior.nu = prior.get("nu", 0.0)
            params.gpr.prior.s2 = prior.get("s2", 0.0)

    if "early_stopping" in config:
        early = config["early_stopping"]
        params.earlyStopping.distMetric = early.get("dist_metric", "emd")
        params.earlyStopping.threshold = early.get("threshold", 1.2)
        params.earlyStopping.useAdaptiveThreshold = early.get(
            "use_adaptive_threshold", False
        )
        params.earlyStopping.adaptiveA = early.get("adaptive_A", 1.3)
        params.earlyStopping.adaptiveFloor = early.get("adaptive_floor", 0.25)
        params.earlyStopping.tMin = early.get("t_min", 0.15)
        params.earlyStopping.deltaExplore = early.get("delta_explore", 0.35)
        params.earlyStopping.halfLife = early.get("half_life", 50)

    if "pruning" in config:
        pruning = config["pruning"]
        params.pruning.usePrune = pruning.get("usePrune", False)
        params.pruning.pruneBegin = pruning.get("pruneBegin", 0)
        params.pruning.pruneNVals = pruning.get("pruneNVals", 0)
        params.pruning.pruneThreshold = pruning.get("pruneThreshold", 0.0)

    if "debug" in config:
        debug_cfg = config["debug"]
        debug = params.debug
        debug.reportLevel = debug_cfg.get("reportLevel", 0)
        debug.debugLevel = debug_cfg.get("debugLevel", 0)
        debug.debugOutDir = debug_cfg.get("debugOutDir", "")
        debug.debugPosFile = debug_cfg.get("debugPosFile", "")
        debug.debugEnergyFile = debug_cfg.get("debugEnergyFile", "")
        debug.debugGradFile = debug_cfg.get("debugGradFile", "")
        debug.debugOutExt = debug_cfg.get("debugOutExt", ".dat")
        debug.debugOffsetMidPoint = debug_cfg.get("debugOffsetMidPoint", 0.0)
        debug.debugDy = debug_cfg.get("debugDy", 0.1)
        debug.debugDz = debug_cfg.get("debugDz", 0.1)

    if "problem" in config:
        _populate_problem_group(config["problem"], params.problem)
    if "optimizer" in config:
        _populate_optimizer(config["optimizer"], params.optimizer)

    return params


def write_capnp_params(config_toml: Path, schema_path: Path, output_path: Path) -> None:
    import capnp

    schema_module = capnp.load(str(schema_path))
    with config_toml.open("rb") as handle:
        config = tomllib.load(handle)

    message = populate_message_from_toml(config, schema_module)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        message.write(handle)


def export_upet_model(output_path: Path) -> None:
    import upet

    output_path.parent.mkdir(parents=True, exist_ok=True)
    upet.save_upet(
        model=PETMAD_MODEL,
        size=PETMAD_SIZE,
        version=PETMAD_VERSION,
        output=str(output_path),
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(
    output_dir: Path,
    assets: dict[str, Path],
    config_toml: Path,
    schema_path: Path,
) -> Path:
    manifest_path = output_dir / "manifest.json"
    manifest = {
        "config_toml": str(config_toml),
        "schema": str(schema_path),
        "model": {
            "name": PETMAD_MODEL,
            "size": PETMAD_SIZE,
            "version": PETMAD_VERSION,
            "file": str(assets["model"]),
        },
        "assets": {},
    }
    for key, path in assets.items():
        manifest["assets"][key] = {
            "path": str(path),
            "exists": path.exists(),
            "sha256": sha256(path) if path.exists() else None,
            "size_bytes": path.stat().st_size if path.exists() else None,
        }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def prepare_petmad_assets(
    root: Path,
    output_dir: Path,
    config_toml: Path,
    schema_path: Path,
    prepare_config: bool,
    prepare_model: bool,
) -> dict[str, Path]:
    assets = default_petmad_assets(root)
    if output_dir != assets["config"].parent:
        assets = {
            "pos": output_dir / assets["pos"].name,
            "orient": output_dir / assets["orient"].name,
            "config": output_dir / assets["config"].name,
            "model": output_dir / assets["model"].name,
        }

    for key in ("pos", "orient"):
        if not assets[key].exists():
            raise FileNotFoundError(
                f"Missing committed PET-MAD source asset: {assets[key]}"
            )

    if prepare_config:
        write_capnp_params(config_toml, schema_path, assets["config"])
    if prepare_model:
        export_upet_model(assets["model"])

    write_manifest(output_dir, assets, config_toml, schema_path)
    return assets


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    defaults = default_petmad_assets(root)
    parser = argparse.ArgumentParser(
        description="Prepare reproducible PET-MAD benchmark assets."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=defaults["config"].parent,
        help="Directory containing PET-MAD benchmark assets.",
    )
    parser.add_argument(
        "--config-toml",
        type=Path,
        default=root / "bench_data" / "petmad" / "d016_params.toml",
        help="TOML source used to regenerate the Cap'n Proto config.",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=root / "schema" / "gprd_params.capnp",
        help="Cap'n Proto schema file.",
    )
    parser.add_argument(
        "--skip-config",
        action="store_true",
        help="Do not regenerate d016_params.bin.",
    )
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="Do not fetch and export the PET-MAD TorchScript model.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    assets = prepare_petmad_assets(
        root=root,
        output_dir=args.output_dir,
        config_toml=args.config_toml,
        schema_path=args.schema,
        prepare_config=not args.skip_config,
        prepare_model=not args.skip_model,
    )
    for key, path in assets.items():
        print(f"{key}: {path}")
    print(f"manifest: {args.output_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
