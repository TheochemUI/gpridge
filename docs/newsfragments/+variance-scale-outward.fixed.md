The energy-variance interval gate and the bordered noise report scale
training-unit endpoints by `y_scale^2` times the calibration factor in the
working type (`WorkingReal`) instead of a native `long double`, which is
binary64 on some platforms and never rounded outward there. The scale is
enclosed with one working step on each side and each endpoint is pushed
outward to binary64. `StableBasisND::borderedNoiseReport(sigma2, scale)`
returns the scaled report and decides `certified` from the scaled endpoints,
`floored` rounded down and `certificate_gap` rounded up, so a one-ulp gap that
survives in training units is no longer certified when it collapses under the
multiply.
