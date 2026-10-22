GP-NEB builds internal-coordinate charts only for image models with enough
observations to predict. An unchanged anchor and coordinate definition reuse
the chart across neighborhood refreshes, avoiding duplicate SVDs while keeping
the same primitive coordinates, periodic cell and local covariance.
