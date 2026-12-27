Random Fourier feature predictions share one feature matrix per geometry.
Rank-local solvers batch its energy and gradient columns, with verified
solutions on cuSOLVER. The covariance is symmetric and its diagonal uses
the same exact dot products as the marginal variances.
