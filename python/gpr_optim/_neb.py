# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""High-level GP-NEB driver for ASE workflows.

Wraps gpr_optim._core.gp_neb so the user can write ASE-native code:

    from ase.io import read
    from ase.optimize import BFGS
    from metatomic.torch.ase_calculator import MetatomicCalculator
    from gpr_optim.neb import gp_neb_from_ase

    reactant = read('reactant.con')
    product  = read('product.con')
    petmad   = MetatomicCalculator('pet-mad-s-v1.5.0.pt')

    # Minimise endpoints on the same PES first (NEB requires minima)
    for atoms in (reactant, product):
        atoms.calc = petmad
        BFGS(atoms).run(fmax=0.05, steps=500)

    result = gp_neb_from_ase(
        reactant, product, calculator=petmad,
        n_images=8,
        uncertainty_mode='laplace-slice',
        use_psis_laplace=True,
        use_delta_method=True,
        rff_features=512,
        converged_force=0.05,
        max_outer_iter=50,
    )
    print(result.barrier_energy, 'eV in', result.oracle_calls, 'oracle calls')
    for atoms in result.images:
        print(atoms.get_positions(), atoms.info['energy'])

The wrapper hides the (positions -> (E, G)) oracle plumbing and the
GPNEBConfig flag mapping; you pass strings and kwargs, you get back a
list of ASE Atoms with the relaxed chain energies attached.
"""
from __future__ import annotations

import numpy as np


def _resolve_uncertainty_mode(label: str):
    from gpr_optim._core import UncertaintyMode
    table = {
        "map": UncertaintyMode.MAP,
        "bma": UncertaintyMode.BMA,
        "laplace": UncertaintyMode.LAPLACE,
        "laplace-slice": UncertaintyMode.LAPLACE_SLICE,
        "laplace_slice": UncertaintyMode.LAPLACE_SLICE,
        "eb": UncertaintyMode.EB,
        "svgd": UncertaintyMode.SVGD,
    }
    if label not in table:
        raise ValueError(
            f"unknown uncertainty_mode {label!r}; valid: {sorted(table)}"
        )
    return table[label]


def _resolve_hopt_mode(label: str):
    from gpr_optim._core import HyperparameterOptimizationMode
    table = {
        "scg": HyperparameterOptimizationMode.SCG,
        "inla": HyperparameterOptimizationMode.INLA,
    }
    if label not in table:
        raise ValueError(
            f"unknown hyperparameter_mode {label!r}; valid: {sorted(table)}"
        )
    return table[label]


def _make_ase_oracle(template_atoms, calculator):
    """Build a `(positions: 1D ndarray) -> (energy, gradient)` callback.

    `template_atoms` supplies the atomic numbers + cell + pbc for each
    oracle call; only the per-call positions vary. `calculator` is any
    ASE-style Calculator (MetatomicCalculator, EMT, custom).
    """
    template = template_atoms.copy()
    n_atoms = len(template)

    def oracle(positions_flat):
        atoms = template.copy()
        atoms.set_positions(np.asarray(positions_flat, dtype=np.float64)
                             .reshape(n_atoms, 3))
        atoms.calc = calculator
        e = float(atoms.get_potential_energy())
        forces = atoms.get_forces().copy()  # ndarray (N, 3)
        # NEB oracle expects gradients = -forces, flat
        return e, (-forces).reshape(-1).astype(np.float64)

    return oracle


def gp_neb_from_ase(
    reactant_atoms,
    product_atoms,
    calculator,
    n_images=8,
    *,
    uncertainty_mode="map",
    use_psis_laplace=False,
    use_psis_deterministic=True,
    use_delta_method=False,
    rff_features=0,
    hyperparameter_mode="scg",
    converged_force=0.05,
    max_outer_iter=50,
    max_inner_iter_gp=50,
    inner_conv_tol=1e-3,
    inner_step_size=0.01,
    spring_constant=0.1,
    climbing_image=True,
    use_idpp=True,
    seed=42,
    verbose=True,
):
    """Run GP-NEB on an ASE-style (reactant, product, calculator) triple.

    Parameters
    ----------
    reactant_atoms, product_atoms : ase.Atoms
        Endpoints. Must already be minimised on the same PES the
        ``calculator`` returns; otherwise NEB cannot converge because
        the endpoint gradients are non-zero.
    calculator : ase.calculators.Calculator
        Inner force/energy provider. The GP-NEB driver wraps this as
        the oracle and decides when to invoke it (only when GP variance
        is high or the inner relaxation converges).
    n_images : int
        Intermediate images (excluding the two endpoints).
    uncertainty_mode : {'map', 'bma', 'laplace', 'laplace-slice', 'eb', 'svgd'}
        Layered chain mode. ``'map'`` is the cheapest (no calibrated
        variance); ``'laplace-slice'`` is the headline arm.
    use_psis_laplace, use_delta_method, rff_features : layered-chain flags
        Active only when ``uncertainty_mode == 'laplace-slice'``.

    Returns
    -------
    NEBResult
        Object with ``.converged`` (bool), ``.barrier_energy`` (eV),
        ``.oracle_calls`` (int), ``.outer_iterations`` (int), and
        ``.images`` (list[ase.Atoms]) for the relaxed path.
    """
    from gpr_optim._core import gp_neb, GPNEBConfig, NEBMode

    if len(reactant_atoms) != len(product_atoms):
        raise ValueError(
            f"reactant and product atom counts differ: "
            f"{len(reactant_atoms)} vs {len(product_atoms)}"
        )

    cfg = GPNEBConfig()
    cfg.mode = NEBMode.GP_AIE
    cfg.conv_tol = float(converged_force)
    cfg.max_outer_iter = int(max_outer_iter)
    cfg.max_inner_iter_gp = int(max_inner_iter_gp)
    cfg.inner_conv_tol = float(inner_conv_tol)
    cfg.inner_step_size = float(inner_step_size)
    cfg.spring_constant = float(spring_constant)
    cfg.climbing_image = bool(climbing_image)
    cfg.use_idpp = bool(use_idpp)
    cfg.n_atoms = len(reactant_atoms)
    cfg.seed = int(seed)
    cfg.verbose = bool(verbose)
    cfg.uncertainty_mode = _resolve_uncertainty_mode(uncertainty_mode)
    cfg.use_psis_laplace = bool(use_psis_laplace)
    cfg.use_psis_deterministic = bool(use_psis_deterministic)
    cfg.use_delta_method = bool(use_delta_method)
    cfg.rff_features = int(rff_features)
    cfg.hyperparameter_mode = _resolve_hopt_mode(hyperparameter_mode)

    oracle = _make_ase_oracle(reactant_atoms, calculator)

    R_initial = reactant_atoms.get_positions().reshape(-1).astype(np.float64)
    R_final = product_atoms.get_positions().reshape(-1).astype(np.float64)

    raw_result = gp_neb(oracle, R_initial, R_final, n_images, cfg)

    # Repackage as ASE-friendly result.
    template = reactant_atoms.copy()
    images = []
    n = raw_result.path.num_images() if raw_result.path is not None else 0
    energies = raw_result.image_energies()
    for i in range(n):
        atoms = template.copy()
        positions = raw_result.image_positions(i)
        atoms.set_positions(positions.reshape(-1, 3))
        atoms.info["image_index"] = i
        atoms.info["energy"] = float(energies[i])
        atoms.info["is_endpoint"] = (i == 0 or i == n - 1)
        atoms.info["is_climbing"] = (i == int(raw_result.max_energy_image))
        images.append(atoms)

    return NEBResult(
        converged=bool(raw_result.converged),
        oracle_calls=int(raw_result.oracle_calls),
        outer_iterations=int(raw_result.outer_iterations),
        max_energy_image=int(raw_result.max_energy_image),
        barrier_energy=float(raw_result.barrier_energy),
        images=images,
        max_force_history=list(raw_result.max_force_history),
    )


class NEBResult:
    """ASE-friendly view of a GPNEBResult."""

    __slots__ = (
        "converged",
        "oracle_calls",
        "outer_iterations",
        "max_energy_image",
        "barrier_energy",
        "images",
        "max_force_history",
    )

    def __init__(self, *, converged, oracle_calls, outer_iterations,
                 max_energy_image, barrier_energy, images,
                 max_force_history):
        self.converged = converged
        self.oracle_calls = oracle_calls
        self.outer_iterations = outer_iterations
        self.max_energy_image = max_energy_image
        self.barrier_energy = barrier_energy
        self.images = images
        self.max_force_history = max_force_history

    def __repr__(self):
        return (
            f"NEBResult(converged={self.converged}, "
            f"oracle_calls={self.oracle_calls}, "
            f"barrier_energy={self.barrier_energy:.4f} eV, "
            f"outer_iterations={self.outer_iterations}, "
            f"n_images={len(self.images)})"
        )
