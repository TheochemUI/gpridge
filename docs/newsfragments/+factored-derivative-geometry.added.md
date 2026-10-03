Streamed training-kernel geometry blocks are rebuilt from factored features:
the inverse distances `Q` and their Jacobians per coordinate `J_n` give every
pair-type distance derivative block as three small matrix products
(`d12 = -2 J_n J_m^T`, `d1 = 2 c_n 1^T - 2 J_n Q^T`, `d2 = 2 1 c_m^T - 2 Q J_m^T`),
each of rank at most the pair count plus one, instead of a walk over atom pairs
or a dense cache of order n_conf^2 D^2. Derivation in
`scripts/derive_factored_geometry.py`; the factored and walked blocks agree to
1e-10 in `FactoredBlockDerivativesMatchTheWalkedGeometry`.
