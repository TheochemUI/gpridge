The Python package exports `__version__` and a `GPRidgeError` exception
hierarchy; exceptions raised in `_core` are translated into it, and
`NotTrainedError` remains a `ValueError`. `GPNEB` and `GPDimer` accept
`logfile` and `trajectory` and offer `attach`, as ASE optimizers do, with one
step per oracle call.
