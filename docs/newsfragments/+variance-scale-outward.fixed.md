The energy-variance interval gate scales training-unit endpoints by
`y_scale^2` times the calibration factor, and the bordered noise report by
`y_scale^2` alone, in the working type (`WorkingReal`) instead of a native
`long double`, which is binary64 on some platforms and never rounded outward
there. The scale is enclosed with one working step on each side and each
endpoint is pushed outward to binary64.
`StableBasisND::borderedNoiseReport(sigma2, y_scale, calibration)` returns the
scaled report and decides `certified` from the scaled endpoints, `floored`
rounded down and `certificate_gap` rounded up, so a one-ulp gap that survives
in training units is no longer certified when it collapses under the
multiply.
