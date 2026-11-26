The wheel metadata test now resolves its Python build prerequisites outside the
checkout, fails clearly when they or Linux patchelf are unavailable, and reads
the wheel named by `GPRIDGE_TEST_WHEEL`. CI builds that wheel once into
`wheelhouse/` and passes it in; without the variable the test builds a single
wheel itself. Coverage and cibuildwheel avoid redundant rebuilds.
