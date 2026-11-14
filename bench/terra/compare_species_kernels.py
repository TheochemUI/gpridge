#!/usr/bin/env python3
"""Compare pair typing and species-resolved covariance on held-out oracle rows.

All models use the same split, measured Cartesian gradients, fixed observation
noise, and training-only scale estimates. SOAP and the pair kernel are also
combined additively; their signal variances are fitted by marginal likelihood.
"""

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

from ase.data import covalent_radii
import h5py
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from gp_environment_types import environment_types, reactive_atoms
from gp_species_kernel import (
    inverse_distance_features,
    pair_kernel_block,
    soap_with_jacobians,
    species_kernel_block,
)


def kernel_matrix(count, block_size, block):
    matrix = np.empty((count * block_size, count * block_size))
    for i in range(count):
        left = slice(i * block_size, (i + 1) * block_size)
        for j in range(i + 1):
            right = slice(j * block_size, (j + 1) * block_size)
            values = block(i, j)
            matrix[left, right] = values
            matrix[right, left] = values.T
    return matrix


def leave_one_out_scores(covariance, targets, block_size):
    """Predictive scores at fixed fitted hyperparameters and energy mean.

    Block LOO removes a whole geometry, including its Cartesian gradients.
    Scalar LOO removes one observation channel and retains the other channels.
    """
    if len(targets) % block_size:
        raise ValueError("LOO channels must contain complete geometry blocks")
    factor = cho_factor(covariance, lower=True)
    alpha = cho_solve(factor, targets)
    precision = cho_solve(factor, np.eye(len(targets)))
    diagonal = np.diag(precision)
    scalar_nll = 0.5 * np.sum(
        np.log(2 * np.pi) - np.log(diagonal) + alpha**2 / diagonal
    )
    residuals = np.empty_like(targets)
    block_nll = 0.0
    for start in range(0, len(targets), block_size):
        block = slice(start, start + block_size)
        local_factor = cho_factor(precision[block, block], lower=True)
        residuals[block] = cho_solve(local_factor, alpha[block])
        block_nll += (
            0.5 * block_size * np.log(2 * np.pi)
            - np.log(np.diag(local_factor[0])).sum()
            + 0.5 * alpha[block].dot(residuals[block])
        )
    errors = residuals.reshape(-1, block_size)
    return {
        "scalar_loo_nlpd": float(scalar_nll),
        "block_loo_nlpd": float(block_nll),
        "block_loo_energy_rmse_eV": float(np.sqrt(np.mean(errors[:, 0] ** 2))),
        "block_loo_force_rmse_eV_per_A": float(np.sqrt(np.mean(errors[:, 1:] ** 2))),
    }


def fit_components(matrices, targets, train_rows, test_rows, block_size, noise):
    train = np.array(
        [row * block_size + c for row in train_rows for c in range(block_size)]
    )
    test = np.array(
        [row * block_size + c for row in test_rows for c in range(block_size)]
    )
    mean = float(targets[train_rows, 0].mean())
    centered = targets.copy()
    centered[:, 0] -= mean
    y = centered.ravel()[train]
    components = [matrix[np.ix_(train, train)] for matrix in matrices]
    for matrix in components:
        if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-12):
            raise ValueError("training covariance is not symmetric")
    energy_variance = max(float(np.var(targets[train_rows, 0])), noise)

    def objective(log_variances, active):
        variances = np.zeros(len(components))
        variances[list(active)] = np.exp(log_variances)
        covariance = sum(v * k for v, k in zip(variances, components))
        covariance.flat[:: len(y) + 1] += noise
        factor = cho_factor(covariance, lower=True)
        alpha = cho_solve(factor, y)
        value = (
            0.5 * y.dot(alpha)
            + np.log(np.diag(factor[0])).sum()
            + 0.5 * len(y) * np.log(2 * np.pi)
        )
        inverse = cho_solve(factor, np.eye(len(y)))
        contraction = inverse - np.outer(alpha, alpha)
        gradient = np.array(
            [0.5 * variances[i] * np.sum(contraction * components[i]) for i in active]
        )
        return float(value), gradient

    candidates = []
    for size in range(1, len(components) + 1):
        for active in combinations(range(len(components)), size):
            initial = np.full(size, np.log(energy_variance / size))
            result = minimize(
                objective,
                initial,
                args=(active,),
                method="L-BFGS-B",
                jac=True,
                bounds=[(np.log(energy_variance) - 16, np.log(energy_variance) + 16)]
                * size,
                options={"maxiter": 100, "ftol": 1e-10},
            )
            candidates.append((result, active))
    # Component weights may be exactly zero. Evaluating the boundary faces
    # keeps each constituent model inside the additive covariance family.
    result, active = min(candidates, key=lambda item: item[0].fun)
    variances = np.zeros(len(components))
    variances[list(active)] = np.exp(result.x)
    covariance = sum(v * k for v, k in zip(variances, components))
    covariance.flat[:: len(y) + 1] += noise
    alpha = cho_solve(cho_factor(covariance, lower=True), y)
    cross = sum(v * k[np.ix_(test, train)] for v, k in zip(variances, matrices))
    prediction = (cross @ alpha).reshape(len(test_rows), block_size)
    error = prediction - centered[test_rows]
    gradient_dimension = block_size - 1
    atom_dimension = 3 if gradient_dimension % 3 == 0 else gradient_dimension
    return {
        "nlml": float(result.fun),
        "optimizer_success": bool(result.success),
        **leave_one_out_scores(covariance, y, block_size),
        "optimizer_message": str(result.message),
        "signal_variances": variances.tolist(),
        "energy_rmse_eV": float(np.sqrt(np.mean(error[:, 0] ** 2))),
        "force_rmse_eV_per_A": float(np.sqrt(np.mean(error[:, 1:] ** 2))),
        "maximum_atomic_force_error_eV_per_A": float(
            np.linalg.norm(
                error[:, 1:].reshape(len(test_rows), -1, atom_dimension), axis=-1
            ).max()
        ),
    }


def _con_io():
    import con_io

    return con_io


def _install_con_io() -> None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        nested = parent / "scripts" / "con_io.py"
        if nested.is_file():
            folder = str(nested.parent)
            if folder not in sys.path:
                sys.path.insert(0, folder)
            return
    raise ImportError("scripts/con_io.py was not found")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("band", type=Path)
    parser.add_argument("reactant", type=Path)
    parser.add_argument("product", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--split", choices=("random", "chronological"), default="chronological"
    )
    parser.add_argument("--max-rows", type=int, default=64)
    parser.add_argument("--noise-variance", type=float, default=2e-4)
    parser.add_argument(
        "--species-ablation",
        action="store_true",
        help="compare SOAP with no species, neighbor species, and central species",
    )
    args = parser.parse_args()
    _install_con_io()
    io = _con_io()
    endpoints = [io.read_structure(args.reactant), io.read_structure(args.product)]
    with h5py.File(args.band) as h:
        n = int(h["training/n_rows"][0])
        dof = int(h["training/dof"][0])
        positions = np.asarray(h["training/positions"]).reshape(n, dof)
        gradients = np.asarray(h["training/gradients"]).reshape(n, dof)
        energies = np.asarray(h["training/energies"]).ravel()
    rows = np.unique(np.linspace(0, n - 1, min(n, args.max_rows), dtype=int))
    positions, gradients, energies = positions[rows], gradients[rows], energies[rows]
    count = len(rows)
    order = np.arange(count)
    if args.split == "random":
        order = np.random.default_rng(42).permutation(order)
    train = np.sort(order[: 2 * count // 3])
    test = np.sort(order[2 * count // 3 :])
    frames = []
    for row in positions:
        frame = endpoints[0].copy()
        frame.positions = row.reshape(-1, 3)
        frames.append(frame)
    numbers = endpoints[0].numbers
    values, jacobian, pairs = inverse_distance_features(frames)
    soap, soap_jacobian = soap_with_jacobians(frames)
    ablations = {}
    if args.species_ablation:
        untyped_frames = [frame.copy() for frame in frames]
        for frame in untyped_frames:
            frame.numbers = np.ones(len(frame), dtype=int)
        untyped, untyped_jacobian = soap_with_jacobians(untyped_frames)
        untyped_numbers = np.ones(len(numbers), dtype=int)
        for name, features, derivatives, central_types in (
            ("soap_without_species", untyped, untyped_jacobian, untyped_numbers),
            ("soap_neighbor_species", soap, soap_jacobian, untyped_numbers),
            ("soap_center_and_neighbor_species", soap, soap_jacobian, numbers),
        ):
            environments = features[train].reshape(-1, features.shape[-1])
            distances = np.linalg.norm(
                environments[:, None] - environments[None, :], axis=-1
            )
            positive = distances[distances > 1e-10]
            scale = float(np.median(positive)) if len(positive) else 1.0
            ablations[name] = (features, derivatives, central_types, scale)
    changed = set(reactive_atoms(endpoints))
    reactive_roles = [(int(z), atom in changed) for atom, z in enumerate(numbers)]
    roles = sorted(set(reactive_roles))
    groupings = {
        "element_pairs": numbers,
        "reactive_pairs": np.array([roles.index(role) for role in reactive_roles]),
        "environment_pairs": environment_types(endpoints)[0],
    }
    targets = np.column_stack((energies, gradients))
    block_size = dof + 1
    report = {
        "band": str(args.band),
        "split": args.split,
        "source_rows": n,
        "train_rows": rows[train].tolist(),
        "test_rows": rows[test].tolist(),
        "noise_variance": args.noise_variance,
        "models": {},
        "loo_convention": "fixed fitted hyperparameters and energy mean",
        "pair_kernel_convention": "native Sexpat exp(-sum(delta_phi/length)^2)",
    }
    soap_scales = {}
    for z in sorted(set(numbers)):
        environments = soap[train][:, numbers == z].reshape(-1, soap.shape[-1])
        distances = np.linalg.norm(
            environments[:, None] - environments[None, :], axis=-1
        )
        positive = distances[distances > 1e-10]
        soap_scales[int(z)] = float(np.median(positive)) if len(positive) else 1.0
    for multiplier in (0.5, 1.0, 2.0):
        matrices = {}
        for name, types in groupings.items():
            groups = [tuple(sorted((int(types[a]), int(types[b])))) for a, b in pairs]
            scales = np.empty(len(pairs))
            for group in set(groups):
                indices = [i for i, item in enumerate(groups) if item == group]
                scale = float(np.sqrt(np.var(values[train][:, indices], axis=0).sum()))
                if scale <= 0:
                    a, b = pairs[indices[0]]
                    scale = 1.0 / (
                        covalent_radii[numbers[a]] + covalent_radii[numbers[b]]
                    )
                scales[indices] = multiplier * scale
            matrix = kernel_matrix(
                count,
                block_size,
                lambda i, j: pair_kernel_block(
                    values[i], jacobian[i], values[j], jacobian[j], scales
                ),
            )
            normalization = float(np.diag(matrix)[::block_size][train].mean())
            matrices[name] = matrix / normalization
        active_soap_scales = {z: multiplier * scale for z, scale in soap_scales.items()}
        soap_matrix = kernel_matrix(
            count,
            block_size,
            lambda i, j: species_kernel_block(
                soap[i],
                soap_jacobian[i],
                numbers,
                soap[j],
                soap_jacobian[j],
                numbers,
                active_soap_scales,
            ),
        )
        soap_matrix /= float(np.diag(soap_matrix)[::block_size][train].mean())
        models = {name: [matrix] for name, matrix in matrices.items()}
        models["species_soap"] = [soap_matrix]
        models["environment_pairs_plus_species_soap"] = [
            matrices["environment_pairs"],
            soap_matrix,
        ]
        for name, (features, derivatives, central_types, scale) in ablations.items():
            scales = {int(z): multiplier * scale for z in central_types}
            matrix = kernel_matrix(
                count,
                block_size,
                lambda i, j: species_kernel_block(
                    features[i],
                    derivatives[i],
                    central_types,
                    features[j],
                    derivatives[j],
                    central_types,
                    scales,
                ),
            )
            matrix /= float(np.diag(matrix)[::block_size][train].mean())
            models[name] = [matrix]
        for name, components in models.items():
            result = fit_components(
                components, targets, train, test, block_size, args.noise_variance
            )
            result["length_scale_multiplier"] = multiplier
            report["models"].setdefault(name, []).append(result)
            print(json.dumps({"model": name, **result}), flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    report["selected_by_training_nlml"] = {
        name: min(results, key=lambda result: result["nlml"])
        for name, results in report["models"].items()
    }
    selected = report["selected_by_training_nlml"]
    baseline = selected["environment_pairs"]
    report["soap_beats_environment_pairs"] = {
        name: bool(
            candidate["optimizer_success"]
            and baseline["optimizer_success"]
            and candidate["nlml"] < baseline["nlml"]
            and candidate["block_loo_nlpd"] < baseline["block_loo_nlpd"]
        )
        for name, candidate in selected.items()
        if "soap" in name
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
