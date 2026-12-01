# Gaussian-process helpers for spectral instantons

spectral-instanton computes the orbit, fluctuation determinant, and rate.
It can use the installed GPRidge library to fit the residual energy and
gradient around a quadratic saddle expansion. Its kinetic and fluctuation
solvers consume the resulting GP curvature. See the
[SciMap project map](https://scimap.rgoswami.me/) for the solver and its
other potential providers.

## Use GPRidge as the curvature provider

Build spectral-instanton with its `gpridge` feature. In the solver's TOML
configuration, set `pes.kind` to `"gpridge"` and `pes.capi` to the path
of the installed `libgpridge`. Supply the true oracle and the saddle
Hessian in the same configuration. GPRidge receives Cartesian energies
and gradients. The backend supplies a dense Hessian with
`gpr_model_predict_hessian` or a Hessian-vector product with
`gpr_model_predict_hessian_action_checked`. See the
{doc}`installed native packages guide </howto/native_packages>` for the
library and compiler setup.

The base Python package provides **experimental** GP helpers for clients
that already have orbit geometries and oracle evaluations. Importing
`gpridge.instanton` emits a warning because these Python APIs may change.

| Helper | Role |
|---|---|
| `gpridge.instanton.manifold_ef.ManifoldEnergyForce` | Fit a joint energy and force model with analytic derivatives |
| `gpridge.instanton.gate.Gate` | Fit the residual around a quadratic saddle model and track oracle calls |
| `gpridge.instanton.cokriging` | Combine energy, gradient, and Hessian information in a GP |
| `gpridge.instanton.circle_hess.PathHessianGP` | Fit an even periodic Hessian surrogate from samples on an orbit |

```python :requires gpridge
from gpridge.instanton.circle_hess import PathHessianGP
from gpridge.instanton.gate import Gate
from gpridge.instanton.manifold_ef import ManifoldEnergyForce
```

## Reproduce the archived study

The malonaldehyde and CBE results are kept with their input records under
`bench/instanton_gp`. The
[frozen study checkout](https://github.com/TheochemUI/gpridge/blob/f7c91799893510a2f79e491224419e0b2ce5811e/docs/instanton_active_learning.md)
contains the methods, drivers, and reproduction commands. The individual
results record the revision used for each run.
