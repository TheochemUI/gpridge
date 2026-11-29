`gpr::bo::ParameterSearchConfig::noisy_objective` makes the incumbent of
`gpr::bo::ParameterSearch` the smallest posterior mean at the evaluated
points instead of the smallest observed loss, the plug-in form of expected
improvement for a noisy oracle. A single lucky run then does not capture the
search, an evaluated point can be proposed again as a replicate, and `best()`
reports the posterior mean.
