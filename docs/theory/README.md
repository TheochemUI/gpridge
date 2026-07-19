# Theory

The model layer in `gpr_optim` rests on four formal results, each checked by
an executable SymPy script under `scripts/` without approximation or finite
differences. Read them in order: the joint kernel fixes what the surrogate
models, the geodesic prior fixes where it carries support, the tangent
projection fixes what the optimizer is allowed to do with the result, and
the switched ZBL prior mean fixes what the surrogate reverts to once a query
geometry leaves every training point behind.

- [The joint energy-force Gaussian process](../orgmode/theory/joint_energy_force_gp.org)
  -- why energy and every Cartesian force component are differential
  observations of one latent scalar function, why that makes the predicted
  force field conservative without a penalty term, and how the production
  `SexpatCF` kernel instantiates this over per-pairtype inverse distances.
- [The soft geodesic heat-kernel prior](../orgmode/theory/soft_geodesic_heat_kernel.org)
  -- an additive spectral heat-kernel term that encodes position along a
  reference reaction path, built as an explicit finite feature map so it
  stays positive semi-definite by construction, ending in the
  evidence-selected mixing weight and a scale-free diffusion time.
- [The Riemannian tangent projection](../orgmode/theory/riemannian_tangent_projection.org)
  -- the orthogonal projector onto the internal-coordinate tangent space,
  the excursion decomposition of a Cartesian step, and the exact condition
  under which the dimer's force-inversion step commutes with that
  projection.
- [The switched ZBL residual prior mean](../orgmode/theory/switched_zbl_prior_mean.org)
  -- a C^2 quintic switch that confines the ZBL screened-Coulomb residual
  mean to the Pauli-repulsion compression region, leaving it exactly zero on
  real bonding so extrapolation reverts to a compression wall rather than a
  flat, eV-scale-biased mean. Enabled with `--gp-zbl-prior-mean` (see
  [cli_reference.md](../cli_reference.md)).

These pages are the org-mode source for the Sphinx theory section
(`docs/source/theory/`, built with `pixi run -e docs docbld`); GitHub
renders the `.org` files directly if you would rather read them without a
Sphinx build.
