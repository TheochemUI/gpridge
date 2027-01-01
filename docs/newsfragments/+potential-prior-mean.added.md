Both drivers accept `--gp-prior-mean-potential NAME[:PARAMETERS]`.
The Gaussian process fits the residual energy and gradient and adds the
rgpot mean back at prediction. The drivers count the check against the
oracle and report prior evaluations separately. ABI 2.1 adds
`gpr_set_prior_mean_potential` and `gpr_model_set_prior_mean_potential`.
