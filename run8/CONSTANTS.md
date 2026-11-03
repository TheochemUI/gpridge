# Constants

The grid rule and the Gram update are the same at every mode count. Nothing is chosen for malonaldehyde.

| quantity | value | where it comes from |
|---|---|---|
| rate tolerance η | 10⁻⁶ | Relative accuracy required of κ, and the true Galerkin residual. |
| unit roundoff u | 2⁻⁵² | IEEE-754 binary64. |
| condition ceiling | η / u | Trefethen and Bau, Lecture 12. The nugget is the shift that puts κ₂ on this ceiling. |
| nugget eigenvalues | 20 matvecs | The nugget only has to land on that ceiling. Twenty products of the Cholesky factor locate the extreme eigenvalues for that placement. Iterating to unit roundoff repeats the product and does not move the rate. |
| Hill grid | nq = 4K, section modes = K | `hill_log_ratio` keeps Fourier indices \|n\| ≤ nq/4, and those indices couple through the DFT of W(τ) out to frequency nq/2, the Nyquist frequency of the grid. nq/4 ≥ K puts every path mode inside the section. The same expression at every K. A doubling of the grid at fixed section is the quadrature-tail test, not a second rule. |
| length update | one factor at the accepted length, plus trials at e^{±1/2} | A full length search runs only if a trial raises the log marginal by at least 1 (Kass and Raftery, JASA 1995). If the geometries are unchanged, the Gram is unchanged and only the weights are resolved. |
| force gate | η / ‖w‖₂ | Independent bead errors. The Clenshaw–Curtis weights make this η/‖w‖₂ rather than η/√n. An approximation is eligible only if its force error is inside this gate. |
| local window | kernel correlation ≥ e^{-1} | One feature length of the fitted Sexpat kernel. |
| inducing cover | every geometry within one feature length of an inducing point | The same length. On the K=14 orbit the cover has one point. |
| Kronecker probe | K_{ij,ab} ≈ s_{ij} B_{ab} | s is the energy entry. The relative Frobenius residual is the part of the joint Gram that does not factor along the bead index. |
| electronic Hessian step | L (6u)^{1/3} | Central differences of an analytic gradient. L is the median nearest-neighbour distance. |
| cosine amplitude | root of the one-mode instanton equation | Expand by e, then bisect to the electronic step. |
| mirror | least-RMSD element-preserving involution of ± the unstable mode | Identical nuclei. |
