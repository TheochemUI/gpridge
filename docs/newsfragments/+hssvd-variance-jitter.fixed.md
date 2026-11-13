HS-SVD now conditions the posterior variance and covariance on the jitter as well as on the likelihood variance, at the MAP hyperparameters and in each component of the Laplace and EB mixtures.
Its posterior mean and the dense solver already did.
Before, the variance described a posterior with less noise than the mean.
With a jitter of 1e-6, the HS-SVD variance at a query fell short of the dense one by up to 0.77% at a likelihood variance of 1e-4 and by up to 47.5% at 1e-6.
