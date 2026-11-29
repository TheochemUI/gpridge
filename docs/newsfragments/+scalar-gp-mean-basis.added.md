`gpr::bo::ScalarGaussianProcess::setMeanBasis` sets a mean
`m(x) = phi(x)^T beta` from caller-supplied basis functions. `fit` estimates
`beta` by generalized least squares together with the process, and `predict`
adds the variance term from the uncertainty of `beta`. `meanCoefficients()`
and `meanCoefficientCovariance()` return the estimate and its covariance. The
zero mean stays the default, and `setUsePriorMean(true)` is the constant
basis.
