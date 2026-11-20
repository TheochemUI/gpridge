Composable kernel and prior algebra: kernel sums, products, scales, active
coordinates, per-species masks, warps, feature pullbacks, inverse distances,
Reynolds-averaged permutation invariance and image-summed periodization, prior
means from constants, linear surfaces, rgpot backends and callback potentials,
prior kernels that add to the trained covariance, two-level Kennedy-O'Hagan
co-kriging, and product-of-experts and Bayesian committee merges. The C ABI
1.15 exposes them, with Python, R, Rust, Julia and Fortran wrappers, and
`gprn` and `gprd` take `--prior-merge` for an rgpot residual prior mean.
