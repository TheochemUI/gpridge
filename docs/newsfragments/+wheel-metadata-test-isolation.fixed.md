The wheel metadata test now resolves its Python build prerequisites outside the
checkout, fails clearly when they or Linux patchelf are unavailable, and runs
once against a built wheel while coverage and cibuildwheel avoid redundant
rebuilds.
