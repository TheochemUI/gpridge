# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""GaussianProcess: the first-class GP surrogate object.

Everything in gpr_optim builds from ``GaussianProcess``. It is:

  - an *ASE Calculator* -- ``atoms.calc = gp`` works directly, returning
    GP-predicted energies and forces. Variance is exposed via
    ``gp.predict_with_uncertainty(atoms)`` or ``gp.uncertainty(atoms)``
    for acquisition and trust logic.

  - a *trainable model* -- ``gp.observe(atoms)`` appends one evaluated
    structure, and ``gp.fit(atoms_list)`` can accumulate a short list
    and refit theta in one call. NEB / Dimer drivers use the same appender
    between
    inner-loop iterations.

  - a *handoff token* -- pass the same ``GaussianProcess`` instance to
    ``GPNEB`` and then to ``GPDimer`` to chain warm-started searches.
    The GP carries its accumulated observations + fitted theta + the
    layered-chain config; downstream drivers don't re-train cold.

Example::

    from metatomic.torch.ase_calculator import MetatomicCalculator
    from gpr_optim.gp import GaussianProcess

    petmad = MetatomicCalculator("model.pt")  # an exported model file
    gp = GaussianProcess(
        uncertainty='laplace',
        psis=True,
        psis_deterministic=True,
        use_delta=True,
        rff_features=512,
        hyperparameters='inla',
    )

    # Use directly as an ASE Calculator (after at least one fit())
    initial_atoms.calc = petmad
    initial_atoms.get_potential_energy()        # oracle eval
    gp.fit([initial_atoms])                     # seed the GP

    test_atoms.calc = gp
    e_pred = test_atoms.get_potential_energy()  # GP prediction
    f_pred = test_atoms.get_forces()
    pred = gp.predict_with_uncertainty(test_atoms)

    # Drive with NEB. Omitting model_profile leaves the library profile.
    # This example names extended to keep the chain above.
    from gpr_optim.neb import GPNEB
    neb = GPNEB(images, oracle=petmad, gp=gp, model_profile="extended")
    neb.run(fmax=0.05)

    # Pass SAME gp to Dimer for warm-started refinement
    from gpr_optim.dimer import GPDimer
    saddle = neb.images[neb.max_energy_image]
    dimer = GPDimer(saddle, oracle=petmad, gp=gp, model_profile="extended")
    dimer.run(fmax=0.01)
"""

from gpr_optim.gp._model import (
    FitDiagnostics,
    GaussianProcess,
    NoiseReport,
    Prediction,
    TrainingSet,
)

__all__ = [
    "FitDiagnostics",
    "GaussianProcess",
    "NoiseReport",
    "Prediction",
    "TrainingSet",
]
