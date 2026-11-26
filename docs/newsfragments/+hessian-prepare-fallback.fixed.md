A sum or conditioned kernel now prepares a mean Hessian only when every kernel
inside it has a preparation of its own. A composition that contains a kernel
without an analytic Hessian, such as the Matern 5/2 kernel or a correction with
no Hessian, goes back to the posterior's probe and finite-difference fallback
instead of refusing the Hessian. A sum with a chart whose curvature is refused
still refuses, through the probe.
