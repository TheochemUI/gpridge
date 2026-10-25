The hyperparameter minimizers (RgminLbfgs, RgminScg, the RgminOpt session and
the INLA refinement) ask rgmin 0.5.1 for no step cap at all through a negative
control maxmove, and the RgminOpt session and the L-BFGS band engine also clear
the per-atom displacement cap of 0.2 that rgmin installs on every Cartesian
session. Hyperparameters are not atoms, and the band engine applies its own cap
from its options, so both keep their earlier steps.
