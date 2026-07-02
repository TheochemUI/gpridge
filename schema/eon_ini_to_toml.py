#!/usr/bin/env python3
"""Convert eOn config.ini [GPR Dimer] section to gpr_optim config.toml."""

import argparse
import configparser
import sys


def convert(ini_path: str, con_path: str | None = None) -> str:
    cp = configparser.ConfigParser()
    cp.read(ini_path)
    g = dict(cp["GPR Dimer"]) if "GPR Dimer" in cp else {}
    o = dict(cp["Optimizer"]) if "Optimizer" in cp else {}

    # Cell dimensions from .con file if provided
    cell = [25.0, 0, 0, 0, 25.0, 0, 0, 0, 25.0]
    if con_path:
        with open(con_path) as f:
            lines = f.readlines()
            # Line 3 (0-indexed line 2) has box dimensions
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
    lines.append(f"actdistFro = {g.get('active_radius', '30.3')}")
    lines.append(f"dimerSep = {g.get('dimer_separation', '0.01')}")
    lines.append('methodRot = "lbfgs"')
    lines.append('methodTrans = "lbfgs"')
    lines.append(f"finalConvergenceForce = {o.get('converged_force', '0.01')}")
    lines.append(f"divisorTdimerGP = {g.get('divisor_t_dimer', '10')}")
    lines.append(f"midpointMaxDisp = {g.get('max_midpoint_displacement', '0.5')}")
    lines.append(f"ratioAtLimit = {g.get('ratio_at_limit', '0.666666666667')}")
    lines.append("")
    lines.append("[problem.paramTrans]")
    lines.append(f"stepLength = {g.get('convex_region_step_size', '0.1')}")
    lines.append(f"maxStepLength = {g.get('max_step_size', '0.05')}")
    rr = g.get("rotation_removal_projection_threshold", "inf")
    lines.append(f"rotremThresh = {rr}")
    lines.append("")
    lines.append("[problem.initialRotations]")
    lines.append(f"maxIterations = {g.get('max_initial_rotation_iterations', '6')}")
    nogp = g.get("nogp_initial_rotations", "true").lower()
    use_gpr = "false" if nogp == "true" else "true"
    lines.append(f"useGpr = {use_gpr}")
    lines.append(f"convergenceAngle = {g.get('converged_angle', '0.0873')}")
    lines.append("")
    lines.append("[problem.relaxation]")
    lines.append(f"maxOuterIterations = {g.get('max_outer_iterations', '300')}")
    lines.append(f"maxInnerIterations = {g.get('max_inner_iterations', '200')}")
    lines.append(
        f"maxRotationIterations = {g.get('max_relaxation_rotation_iterations', '10')}"
    )
    hmi = g.get("has_many_iterations", "true").lower()
    lines.append(f"assumeManyIterations = {hmi}")
    lines.append("useGprForInitialTranslation = true")
    lines.append("")
    lines.append("[problem.relaxation.convergence]")
    lines.append(f"angle = {g.get('relaxation_converged_angle', '0.01')}")
    lines.append("force = 0.001")
    lines.append("")
    lines.append("[gpr]")
    lines.append(f"gpSigma2 = {g.get('gpr_noise_variance', '1e-5')}")
    lines.append(f"jitterSigma2 = {g.get('gpr_jitter_variance', '0')}")
    lines.append(f"noiseSigma2 = {g.get('gpr_variance', '1e-7')}")
    lines.append("")
    lines.append("[gpr.prior]")
    lines.append(f"mu = {g.get('prior_mean', '0.0')}")
    lines.append(f"nu = {g.get('prior_degrees_of_freedom', '20.0')}")
    lines.append(f"s2 = {g.get('prior_variance', '1.0')}")
    lines.append("")
    lines.append("[optimizer]")
    opt_method = g.get("hyperparameter_opt_method", "SCG_opt").lower()
    if "scg" in opt_method:
        lines.append('algorithm = "scg"')
    else:
        lines.append('algorithm = "scg"')
    lines.append("checkDerivative = false")
    lines.append(f"maxIter = {g.get('opt_max_iterations', '400')}")
    lines.append(f"tolFunc = {g.get('opt_tol_func', '1e-3')}")
    lines.append(f"tolSol = {g.get('opt_tol_sol', '1e-3')}")
    lines.append("")
    lines.append("[optimizer.scg]")
    lines.append(f"lambdaLimit = {g.get('scg_lambda_limit', '1e16')}")
    lines.append(f"lambda = {g.get('scg_lambda_init', '100')}")
    lines.append('curvatureMode = "exact"')
    lines.append("")
    lines.append("[early_stopping]")
    lines.append(f'dist_metric = "{g.get("es_dist_metric", "emd")}"')
    lines.append(f"threshold = {g.get('es_threshold', '1.2')}")
    lines.append("")
    lines.append("[pruning]")
    lines.append(f"usePrune = {g.get('use_prune', 'false')}")
    lines.append(f"pruneBegin = {g.get('start_prune_at', '10')}")
    lines.append(f"pruneNVals = {g.get('nprune_vals', '4')}")
    lines.append(f"pruneThreshold = {g.get('prune_threshold', '0.5')}")
    lines.append("")
    lines.append("[debug]")
    lines.append(f"reportLevel = {g.get('report_level', '2')}")
    lines.append(f"debugLevel = {g.get('debug_level', '0')}")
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
    ap = argparse.ArgumentParser(description="Convert eOn config.ini to gpr_optim TOML")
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
        with open(args.output, "w") as f:
            f.write(toml_str)
