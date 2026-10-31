The GP dimer no longer re-measures the terminal Hessian after small surrogate
moves. When the measured terminal rotation completes its expansion without a
negative curvature, the dimer keeps that Hessian; a later stencil refusal
within one dimer separation of the same midpoint stops the relaxation as
`MeasuredIndexZero`, and `gprd` leaves the point by the partitioned
rational-function refinement it already uses for higher-order midpoints.
Before, each 1e-3 A move restarted a complete expansion at two oracle calls
per direction until the phase budget ran out.
