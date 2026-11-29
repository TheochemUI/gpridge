`gpr::bo::ScalarGaussianProcess::fit(x, y, noise_variances)` takes one noise
variance per observation row and adds it to that row's diagonal entry, and
`fit(x, y, noise_variance)` keeps the shared form. `predict` returns the
standard deviation of the latent function, and the new `predictObservation`
adds the noise variance of a new run. `noiseVariance()` and
`observationNoiseVariances()` read the stored values.
