With the dimer's analytic-curvature option on, a mode just installed from
the posterior-mean spectrum still reports that mode's Ritz value. After
the orientation leaves the mode, `AtomicDimer::calculateCurvature` takes
`v^T H_mu v` from
`GaussianProcessRegression::calculateExactDirectionalCurvature` when
`KernelOperator::meanCurvature()` is `Exact`. A `Pullback` whose chart
provides `CoordinateChart::directionalJacobian` is Exact, and so is a
`ConditionedKernel` of `GeodesicHeat`. A mean that is not Exact uses the
posterior-mean Hessian action and logs that once per search. The exact
value contracts the direction once, through the HS-SVD product first for a
spectral model, and does not assemble a dense Hessian. A Laplace, SVGD, or
BMA mean is a mixture, so its exact curvature is refused and the dimer uses
that mixture's Hessian action. The forward difference
of the image gradients is no longer that curvature. No C symbol or struct
changes, so the C ABI stays 1.19.
