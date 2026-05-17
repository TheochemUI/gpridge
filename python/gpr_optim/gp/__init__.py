# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""GaussianProcess: the first-class GP surrogate object.

Everything in gpr_optim builds from `GaussianProcess`. It is:

  - an *ASE Calculator* -- ``atoms.calc = gp`` works directly, returning
    GP-predicted energies and forces. Variance is exposed via
    ``gp.get_variance(atoms)`` for uncertainty-aware drivers.

  - a *trainable model* -- ``gp.fit(atoms_list)`` accumulates
    observations and refits theta; ``gp.add_observation(atoms)`` is
    the per-step appender used by NEB / Dimer drivers between
    inner-loop iterations.

  - a *handoff token* -- pass the same `GaussianProcess` instance to
    `GPNEB` and then to `GPDimer` to chain warm-started searches.
    The GP carries its accumulated observations + fitted theta + the
    layered-chain config; downstream drivers don't re-train cold.

Example::

    from ase.io import read
    from metatomic.torch.ase_calculator import MetatomicCalculator
    from gpr_optim.gp import GaussianProcess
    from gpr_optim.surrogate import LayeredChain

    petmad = MetatomicCalculator('pet-mad-s-v1.5.0.pt')
    gp = GaussianProcess(
        chain=LayeredChain.laplace_slice().delta().rff(512),
    )

    # Use directly as an ASE Calculator (after at least one fit())
    initial_atoms.calc = petmad
    initial_atoms.get_potential_energy()        # oracle eval
    gp.fit_from_atoms([initial_atoms])          # seed the GP

    test_atoms.calc = gp
    e_pred = test_atoms.get_potential_energy()  # GP prediction
    f_pred = test_atoms.get_forces()
    var = gp.get_variance(test_atoms)

    # Drive with NEB
    from gpr_optim.neb import GPNEB
    neb = GPNEB(images, oracle=petmad, gp=gp)
    neb.run(fmax=0.05)

    # Pass SAME gp to Dimer for warm-started refinement
    from gpr_optim.dimer import GPDimer
    saddle = neb.images[neb.max_energy_image]
    dimer = GPDimer(saddle, oracle=petmad, gp=gp)
    dimer.run(fmax=0.01)
"""
from gpr_optim.gp._model import GaussianProcess, Prediction

__all__ = ["GaussianProcess", "Prediction"]
