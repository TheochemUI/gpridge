Configuring with `-Duse_rgmin=disabled` compiles again. That build also
passes `-Duse_anneal=disabled`, because the anneal stage needs rgmin. The
builtin SCG fit still records when the exact NLML Hessian-vector product
was unavailable, and the SCG product checks keep their final-parameter
tolerance. `test_rgmin_disabled_compiles` recompiles the guarded sources
of an rgmin build with rgmin off, so the other arm of each `USE_RGMIN`
guard is compiled by the default test suite too. Checks that pin the
rgmin minimizer, including harmonic-prefactor convergence and an
unchanged-subset fit skip, are compiled only with rgmin.
`GprnCliTest.AnnealStageIsCompiledByDefault` follows `-DUSE_ANNEAL`, so an
auto anneal stage that was compiled still runs that check.
