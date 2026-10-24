`--neb-band-engine dest-rgsaddle-ode12r` and `dest-rgsaddle-ode12r-exp`
run rgsaddle's ODE12r band stepper (Makri, Ortner and Kermode, J. Chem.
Phys. 150, 094109, 2019): forward Euler on the projected band force with
an embedded second-order error estimate, residual-controlled acceptance
and an adaptive step, one band evaluation per trial whether or not the
trial is kept. The `-exp` variant applies the per-image exponential
metric of Packwood et al. (J. Chem. Phys. 144, 164109, 2016) inside the
band projection, as Eq. (9) and (10) of the Makri paper write it, through
`rgsaddle_band_set_exp_precon` (rgsaddle ABI minor 22), with the energy
scale estimated on the first step. That band relaxes to the minimum
energy path of the metric's geometry, on which the Euclidean
perpendicular force does not vanish, so the inner relaxation converges
on the metric residual the library reports (Eq. (11) of the paper)
instead of the surrogate perpendicular force. Both need the library
path, from `--rgsaddle-library` or, when the flag is absent, from the
`RGSADDLE_LIBRARY` environment variable.
