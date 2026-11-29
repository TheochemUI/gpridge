`gpr::bo::ParameterBound` gains `integer`, `allowed_values` and `categorical`.
`gpr::bo::minimize` rounds candidates to the lattice of such axes inside the
acquisition, never evaluates a lattice point twice, and stops when a small
lattice is exhausted. An allowed-values list, such as the divisors of a core
count, is ordered by position; a categorical list is compared for equality
through the new categorical flags of `ScaledEuclideanDistance`, which
`ScalarLikelihoodData` and `ScalarSurrogate` carry as well. `unitToParameter`,
`parameterToUnit`, `snapUnit`, `isDiscrete` and `validateBound` expose the
mapping.
