#!/usr/bin/env python3
"""Convert eOn config.ini [GPR Dimer] and [Optimizer] into gpridge config.toml.

When the ``rgconf`` Python package is installed, values come from
``rgconf.resolve_ini_detailed`` on the ``eonLegacyIni`` profile. Otherwise
a standard-library ``configparser`` fallback resolves the same keys. Keys
the job file omits keep the historical gpridge dimer defaults this script
has always emitted, which are not the schema defaults.
"""

import argparse
import configparser
import math
import sys
from pathlib import Path

try:
    import rgconf
except ImportError:
    rgconf = None

_USER = {"explicitlySet", "layeredOverride", "mutatedMidRun"}

_LEGACY_DIMER_KEYS = {
    "active_radius": "saddleSearch.gprDimer.activeRadiusAngstrom",
    "dimer_separation": "saddleSearch.gprDimer.dimerSepAngstrom",
    "rotation_opt_method": "saddleSearch.gprDimer.rotationOptMethod",
    "translation_opt_method": "saddleSearch.gprDimer.translationOptMethod",
    "divisor_t_dimer": "saddleSearch.gprDimer.divisorT",
    "max_midpoint_displacement": "saddleSearch.gprDimer.midpointMaxDispAngstrom",
    "ratio_at_limit": "saddleSearch.gprDimer.ratioAtLimit",
    "convex_region_step_size": "saddleSearch.gprDimer.convStepAngstrom",
    "max_step_size": "saddleSearch.gprDimer.maxStepAngstrom",
    "rotation_removal_projection_threshold": "saddleSearch.gprDimer.rotremThreshold",
    "max_initial_rotation_iterations": "saddleSearch.gprDimer.initialRotationMaxIterations",
    "nogp_initial_rotations": "saddleSearch.gprDimer.nogpInitialRotations",
    "converged_angle": "saddleSearch.gprDimer.initialRotationConvergenceAngleRad",
    "max_outer_iterations": "saddleSearch.gprDimer.maxOuterIterations",
    "max_inner_iterations": "saddleSearch.gprDimer.maxInnerIterations",
    "max_relaxation_rotation_iterations": "saddleSearch.gprDimer.relaxationMaxRotationIterations",
    "has_many_iterations": "saddleSearch.gprDimer.hasManyIterations",
    "relaxation_converged_angle": "saddleSearch.gprDimer.relaxationConvergedAngleRad",
    "gpr_noise_variance": "saddleSearch.gprDimer.gp.likelihoodNoiseVariance",
    "gpr_jitter_variance": "saddleSearch.gprDimer.gp.jitterVariance",
    "gpr_variance": "saddleSearch.gprDimer.gp.covarianceNoiseVariance",
    "prior_mean": "saddleSearch.gprDimer.gp.priorMean",
    "prior_degrees_of_freedom": "saddleSearch.gprDimer.gp.priorNu",
    "prior_variance": "saddleSearch.gprDimer.gp.priorVariance",
    "opt_max_iterations": "saddleSearch.gprDimer.gp.maxIterations",
    "opt_tol_func": "saddleSearch.gprDimer.gp.functionTolerance",
    "opt_tol_sol": "saddleSearch.gprDimer.gp.solutionTolerance",
    "scg_lambda_limit": "saddleSearch.gprDimer.gp.lambdaLimit",
    "scg_lambda_init": "saddleSearch.gprDimer.scgLambdaInit",
    "es_dist_metric": "saddleSearch.gprDimer.esDistMetric",
    "es_threshold": "saddleSearch.gprDimer.esThreshold",
    "use_prune": "saddleSearch.gprDimer.usePrune",
    "start_prune_at": "saddleSearch.gprDimer.pruneBegin",
    "nprune_vals": "saddleSearch.gprDimer.pruneMaxVals",
    "prune_threshold": "saddleSearch.gprDimer.pruneThreshold",
    "report_level": "saddleSearch.gprDimer.reportLevel",
    "debug_level": "saddleSearch.gprDimer.debugLevel",
}


def _resolve_fields_stdlib(text: str) -> dict:
    cp = configparser.ConfigParser()
    cp.read_string(text)
    fields: dict = {}
    if "GPR Dimer" in cp:
        for key, raw in cp["GPR Dimer"].items():
            canonical = _LEGACY_DIMER_KEYS.get(key.lower())
            if canonical is not None:
                val: object = raw
                if key.lower() == "nogp_initial_rotations":
                    val = raw.strip().lower() in {"1", "true", "yes", "on"}
                fields[canonical] = {"status": "explicitlySet", "value": val}
    if "Optimizer" in cp and "converged_force" in cp["Optimizer"]:
        fields["optimizer.convergence.forceToleranceEvPerAngstrom"] = {
            "status": "explicitlySet",
            "value": cp["Optimizer"]["converged_force"],
        }
    return fields


def _explicit(fields: dict, *keys: str):
    for key in keys:
        slot = fields.get(key)
        if not isinstance(slot, dict):
            continue
        if slot.get("status") not in _USER:
            continue
        value = slot.get("value")
        if value is None:
            continue
        return value
    return None


def _number(value, default: str) -> str:
    if value is None:
        return default
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        if math.isnan(value):
            return "nan"
        if value.is_integer() and abs(value) < 2**53:
            return str(int(value))
        return format(value, ".12g")
    return str(value)


def _bool(value, default: str) -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return "true" if value.lower() in {"1", "true", "yes", "on"} else "false"
    return "true" if value else "false"


def _quote(value, default: str) -> str:
    text = default if value is None else str(value)
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _dimer(fields: dict, name: str):
    return _explicit(fields, f"saddleSearch.gprDimer.{name}")


def _gp(fields: dict, name: str):
    return _explicit(
        fields,
        f"saddleSearch.gprDimer.gp.{name}",
        f"surrogateGp.{name}",
    )


def convert(ini_path: str, con_path: str | None = None) -> str:
    text = Path(ini_path).read_text(encoding="utf-8")
    if rgconf is not None:
        detailed = rgconf.resolve_ini_detailed("eonLegacyIni", text, ini_path)
        fields = detailed.get("fields")
        if not isinstance(fields, dict):
            raise RuntimeError("rgconf detailed envelope has no fields object")
    else:
        fields = _resolve_fields_stdlib(text)

    cell = [25.0, 0, 0, 0, 25.0, 0, 0, 0, 25.0]
    if con_path:
        with open(con_path) as handle:
            lines = handle.readlines()
            parts = lines[2].split()
            if len(parts) >= 3:
                cell = [
                    float(parts[0]),
                    0,
                    0,
                    0,
                    float(parts[1]),
                    0,
                    0,
                    0,
                    float(parts[2]),
                ]

    cell_str = "[" + ", ".join(f"{v}" for v in cell) + "]"

    # gpr_noise_variance is likelihood noise and gpr_variance is covariance
    # noise. This dimer file stores them crossed: gpSigma2 gets the noise
    # variance and noiseSigma2 gets the covariance variance.
    nogp = _dimer(fields, "nogpInitialRotations")
    if nogp is None:
        use_gpr = "false"
    else:
        use_gpr = "false" if nogp else "true"

    # methodRot / methodTrans stay "lbfgs" unless the dimer keys are set.
    # optimizer.method is the eOn minimizer, not those two dimer axes.
    rotation = _dimer(fields, "rotationOptMethod")
    translation = _dimer(fields, "translationOptMethod")

    lines = []
    lines.append("# Generated from eOn config.ini")
    lines.append(f"cellDimensions = {cell_str}")
    lines.append("")
    lines.append("[runSelector]")
    lines.append("iDist = 0")
    lines.append("iRun = 0")
    lines.append("sepDists = [0.02, 0.3, 1.0, 3.0]")
    lines.append("")
    lines.append("[problem]")
    lines.append(
        f"actdistFro = {_number(_dimer(fields, 'activeRadiusAngstrom'), '30.3')}"
    )
    lines.append(f"dimerSep = {_number(_dimer(fields, 'dimerSepAngstrom'), '0.01')}")
    lines.append(f"methodRot = {_quote(rotation, 'lbfgs')}")
    lines.append(f"methodTrans = {_quote(translation, 'lbfgs')}")
    lines.append(
        "finalConvergenceForce = "
        + _number(
            _explicit(fields, "optimizer.convergence.forceToleranceEvPerAngstrom"),
            "0.01",
        )
    )
    lines.append(f"divisorTdimerGP = {_number(_dimer(fields, 'divisorT'), '10')}")
    lines.append(
        "midpointMaxDisp = " + _number(_dimer(fields, "midpointMaxDispAngstrom"), "0.5")
    )
    lines.append(
        f"ratioAtLimit = {_number(_dimer(fields, 'ratioAtLimit'), '0.666666666667')}"
    )
    lines.append("")
    lines.append("[problem.paramTrans]")
    lines.append(f"stepLength = {_number(_dimer(fields, 'convStepAngstrom'), '0.1')}")
    lines.append(
        f"maxStepLength = {_number(_dimer(fields, 'maxStepAngstrom'), '0.05')}"
    )
    lines.append(f"rotremThresh = {_number(_dimer(fields, 'rotremThreshold'), 'inf')}")
    lines.append("")
    lines.append("[problem.initialRotations]")
    lines.append(
        "maxIterations = "
        + _number(_dimer(fields, "initialRotationMaxIterations"), "6")
    )
    lines.append(f"useGpr = {use_gpr}")
    lines.append(
        "convergenceAngle = "
        + _number(_dimer(fields, "initialRotationConvergenceAngleRad"), "0.0873")
    )
    lines.append("")
    lines.append("[problem.relaxation]")
    lines.append(
        "maxOuterIterations = " + _number(_dimer(fields, "maxOuterIterations"), "300")
    )
    lines.append(
        "maxInnerIterations = " + _number(_dimer(fields, "maxInnerIterations"), "200")
    )
    lines.append(
        "maxRotationIterations = "
        + _number(_dimer(fields, "relaxationMaxRotationIterations"), "10")
    )
    lines.append(
        "assumeManyIterations = " + _bool(_dimer(fields, "hasManyIterations"), "true")
    )
    lines.append("useGprForInitialTranslation = true")
    lines.append("")
    lines.append("[problem.relaxation.convergence]")
    lines.append(
        "angle = " + _number(_dimer(fields, "relaxationConvergedAngleRad"), "0.01")
    )
    lines.append("force = 0.001")
    lines.append("")
    lines.append("[gpr]")
    lines.append(
        "gpSigma2 = " + _number(_gp(fields, "likelihoodNoiseVariance"), "1e-5")
    )
    lines.append("jitterSigma2 = " + _number(_gp(fields, "jitterVariance"), "0"))
    lines.append(
        "noiseSigma2 = " + _number(_gp(fields, "covarianceNoiseVariance"), "1e-7")
    )
    lines.append("")
    lines.append("[gpr.prior]")
    lines.append(f"mu = {_number(_gp(fields, 'priorMean'), '0.0')}")
    lines.append(f"nu = {_number(_gp(fields, 'priorNu'), '20.0')}")
    lines.append(f"s2 = {_number(_gp(fields, 'priorVariance'), '1.0')}")
    lines.append("")
    lines.append("[optimizer]")
    # Both historical branches emitted scg, including a non-scg method name.
    lines.append('algorithm = "scg"')
    lines.append("checkDerivative = false")
    lines.append(f"maxIter = {_number(_gp(fields, 'maxIterations'), '400')}")
    lines.append(f"tolFunc = {_number(_gp(fields, 'functionTolerance'), '1e-3')}")
    lines.append(f"tolSol = {_number(_gp(fields, 'solutionTolerance'), '1e-3')}")
    lines.append("")
    lines.append("[optimizer.scg]")
    lines.append(f"lambdaLimit = {_number(_gp(fields, 'lambdaLimit'), '1e16')}")
    lines.append(f"lambda = {_number(_dimer(fields, 'scgLambdaInit'), '100')}")
    lines.append('curvatureMode = "exact"')
    lines.append("")
    lines.append("[early_stopping]")
    lines.append(f"dist_metric = {_quote(_dimer(fields, 'esDistMetric'), 'emd')}")
    lines.append(f"threshold = {_number(_dimer(fields, 'esThreshold'), '1.2')}")
    lines.append("")
    lines.append("[pruning]")
    lines.append(f"usePrune = {_bool(_dimer(fields, 'usePrune'), 'false')}")
    lines.append(f"pruneBegin = {_number(_dimer(fields, 'pruneBegin'), '10')}")
    lines.append(f"pruneNVals = {_number(_dimer(fields, 'pruneMaxVals'), '4')}")
    lines.append(f"pruneThreshold = {_number(_dimer(fields, 'pruneThreshold'), '0.5')}")
    lines.append("")
    lines.append("[debug]")
    lines.append(f"reportLevel = {_number(_dimer(fields, 'reportLevel'), '2')}")
    lines.append(f"debugLevel = {_number(_dimer(fields, 'debugLevel'), '0')}")
    lines.append('debugOutDir = "output"')
    lines.append('debugPosFile = "position"')
    lines.append('debugEnergyFile = "energy"')
    lines.append('debugGradFile = "gradient"')
    lines.append('debugOutExt = "dat"')
    lines.append("debugOffsetMidPoint = 3.0")
    lines.append("debugDy = 0.1")
    lines.append("debugDz = 0.1")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Convert eOn config.ini to gpridge TOML")
    ap.add_argument("ini", help="Path to eOn config.ini")
    ap.add_argument(
        "-o", "--output", default="-", help="Output TOML path (- for stdout)"
    )
    ap.add_argument("--con", default=None, help="Path to pos.con for cell dimensions")
    args = ap.parse_args()

    toml_str = convert(args.ini, args.con)
    if args.output == "-":
        sys.stdout.write(toml_str)
    else:
        with open(args.output, "w") as handle:
            handle.write(toml_str)
