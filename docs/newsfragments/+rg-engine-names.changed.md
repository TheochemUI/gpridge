The rgmin and rgsaddle backed engines are named `rg-` throughout where
they were `dest-`. The `--neb-band-engine` values are `rg-lbfgs`,
`rg-fire`, `rg-saddle`, `rg-saddle-rtr`, `rg-saddle-ode12r` and
`rg-saddle-ode12r-exp`; the option and configuration key
`dest-minmode-dimer` / `dest_minmode_dimer` is `rg-minmode-dimer` /
`rg_minmode_dimer`, with the Cap'n Proto field `rgMinmodeDimer` at the
same ordinal; the Python `BandEngineKind` members are `RgLbfgs`,
`RgFire`, `Rgsaddle`, `RgsaddleRtr`, `RgsaddleOde12r` and
`RgsaddleOde12rExp`; the C++ classes are `RgLbfgsEngine`,
`RgFireEngine`, `RgsaddleBandEngine`, `RgsaddleClient`, `RgMinMode`,
`RgSellaMin`, `RgSellaSaddle` and `RgEonNebEngine`, and the test
targets `test_rg_lbfgs_engine`, `test_rg_fire_engine`,
`test_rgsaddle_client`, `test_rg_eon_neb_engine` and
`test_rg_dimer_rotation`. The old names are not accepted.
