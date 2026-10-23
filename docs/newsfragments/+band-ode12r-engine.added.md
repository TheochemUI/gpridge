`--neb-band-engine dest-rgsaddle-ode12r` and `dest-rgsaddle-ode12r-exp`
run rgsaddle's ODE12r band stepper (Makri, Ortner and Kermode, J. Chem.
Phys. 150, 094109, 2019): forward Euler on the projected band force with
an embedded second-order error estimate, residual-controlled acceptance
and an adaptive step, one band evaluation per trial whether or not the
trial is kept. The `-exp` variant installs the per-image exponential
metric of Packwood et al. (J. Chem. Phys. 144, 164109, 2016) through
`rgsaddle_band_set_exp_precon` (rgsaddle ABI minor 22), with the energy
scale estimated from the band force on the first step. Both need the
library path, from `--rgsaddle-library` or, when the flag is absent,
from the `RGSADDLE_LIBRARY` environment variable.
