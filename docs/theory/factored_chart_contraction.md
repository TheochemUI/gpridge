# Conditional chart gradients

The conditional GP covariance is

\[
S=C_{qq}-C_{aq}^{T}C_{aa}^{-1}C_{aq}.
\]

The anchor covariance includes its fixed noise. With
\(W=C_{aa}^{-1}C_{aq}\) and \(T=[-W;I]\), its differential is
\(dS=T^{T}(dK)T\). The likelihood derivative is
\(\frac12\langle T\,\operatorname{sym}(Q)T^{T},K_\theta\rangle_F\).
The weight \(Q\) can be indefinite. The implementation forms factors
\(L=T\operatorname{sym}(Q)\) and \(R=T\), then contracts their rows.
The matrix notation groups anchor and query channels; the row accessor
maps them to the stored channel-major order.

## Differential blocks

For a geometry pair, let \(\delta=z_i-z_j\), \(a=\ell^{-2}\),
\(s=a\|\delta\|^2\), and \(k=m\exp(-s/2)\). Split each factor into its
energy row \(e\) and Cartesian gradient rows \(G\). Project the latter
through the chart Jacobian: \(H_L=J_iG_L\), \(H_R=J_jG_R\).
Define \(p=H_L^T\delta\), \(z=H_R^T\delta\), and

\[
E=e_L e_R^T,\quad X=e_Lz,\quad Y=p^Te_R^T,\quad
F=\langle H_L,H_R\rangle_F,\quad O=p^Tz.
\]

The log-magnitude contraction is
\(k[E+a(X-Y+F)-a^2O]\). The log-length contraction is
\(k[sE+a(s-2)(X-Y+F)-a^2(s-4)O]\).
These identities retain the full affine metric and every force channel.
Only affine charts use this path; other charts use the general contraction.

## Arithmetic and storage

Products and chart projections use binary64 arithmetic. Inner products and
row sums retain a TwoSum correction. Scaling proceeds from the weight inward,
including \(k(a(ax))\), so forming \(a^2\) alone cannot erase a representable term.
Rows are accumulated in geometry order. Each row belongs to one MPI rank,
including executions with idle ranks or split communicators.

For normal operations with no overflow, let \(u=2^{-53}\) and
\(\gamma_n=nu/(1-nu)\). A product chain has relative error bounded by
\(\gamma_n\). A matrix product entry has an absolute error bound proportional
to its sum of absolute products. This permits cancellation of the exact entry.
Errors in projected factors must be included when bounding the final contraction.

For exact TwoSum residuals, rounding the accumulated correction contributes
at most \(\gamma_n^2\sum_i|v_i|\). Rounded scalar products add their own error.
The pair budget is \([u+(1+u)\gamma_n^2]\sum_i|x_i y_i|\);
rounding the final sum adds another rounding step.
These bounds assume normal intermediates and no overflow. Separate exact
binary64 certificates cover the documented subnormal examples.
The certificates treat the computed kernel value as an input; they do not
certify the platform exponential, linear solve, or nonlinear optimizer.

For \(N\) geometries, \(D\) Cartesian coordinates, chart rank \(r\),
\(q\) query channels and \(P\) ranks, the contraction uses
\(O(N^2rq/P+N(D+1)q^2/P)\) arithmetic.
Projected factor buffers use \(O((N/P+B)(r+1)q)\) storage with batch size
\(B=16\), plus temporary factors. The anchor solve, stored projection weights,
likelihood weight and chart geometry retain their storage requirements.

## Verification

Run `python scripts/check_factored_chart_contraction.py` with SymPy and Sollya
installed. It derives the Schur differential and both parameter derivatives,
then requires all 49 rounding certificates. Sollya's
[binary64 rounding operation](https://www.sollya.org/sollya-8.0/help.php?name=round)
includes subnormals.

From `proofs/lean`, run `lake build GprOptim` and `lake env lean Audit.lean`.
The Lean identities cover arbitrary finite matrix dimensions, indefinite
weights, the channel permutation, rank ownership and absolute error summation.
The C++ suites compare dense transport, finite differences, cancellation,
subnormal terms and distributed execution. Molecular acceptance additionally
requires the Baker and Birkholz results, measured walltime and force-call counts.
