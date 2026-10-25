The rgmin 0.5.0 sessions behind the hyperparameter fit and the L-BFGS band
engine clear the per-atom displacement cap of 0.2 that rgmin now installs on
every Cartesian session. Hyperparameters are not atoms, and the band engine
applies its own cap from its options, so both keep their earlier steps.
