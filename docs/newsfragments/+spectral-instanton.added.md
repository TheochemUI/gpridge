`python/gpr_optim/instanton` and the drivers in `bench/instanton_gp` add a spectral instanton for thermal rate constants.
The orbit is a cosine series, solved by Newton's method on the projected Galerkin residual at Clenshaw-Curtis nodes, and ln κ comes from five-point Hessians through a dense Hill section.
A Sexpat surrogate can supply the Newton curvature, while every trial step is evaluated with true gradients at every node.
`bench/instanton_gp/run10_case.py` certifies ln κ of malonaldehyde with GFN2-xTB at 100 K against the error budget of a half-ring bead instanton (`bench/instanton_gp/reference_ladder.py`).
The wheel does not install the package.
