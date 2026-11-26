The Bayesian-model-averaging grid builds each hyperparameter point's
kernel one at a time. The grid fit ran those builds from an OpenMP loop
while they set the model's length scale and noise, which raced under
`-Duse_openmp=true`. The factorizations and likelihoods of the grid points
still run in parallel, and the threaded result equals the serial one.
