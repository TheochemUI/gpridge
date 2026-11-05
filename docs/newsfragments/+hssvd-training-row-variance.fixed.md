With the HS-SVD solver and the default `Predictive` variance convention, the variance at a training configuration now includes the likelihood variance.
The dense solver includes it there, as HS-SVD does at every other point.
Before, HS-SVD reported the latent variance alone there.
