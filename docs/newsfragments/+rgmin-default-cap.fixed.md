RgminLbfgs, RgminScg, INLA and non-inertial RgminOpt sessions request no global
step cap by default through negative `maxmove` in the pinned rgmin 0.5.2.
Inertial RgminOpt sessions keep their $\log(2)$ cap. RgminOpt, the dimer
stepper and the L-BFGS band engine clear rgmin's default per-atom displacement
cap; each retains its own optimizer-specific bound.
