`gpr::bo::ParameterObservation` gains a `constraint` value, feasible at or
below zero. `gpr::bo::ParameterSearch` fits a second scalar GP to it and
multiplies expected improvement by the probability of feasibility; before a
feasible loss exists it proposes by that probability alone. A run without a
loss is recorded with a non-finite loss and a positive constraint.
`predictFeasibility()` returns the probability, and
`probabilityOfFeasibility` and `constrainedExpectedImprovementForMinimum`
are the scalar formulas. The feasibility model is a regression on the
constraint value or on -1/+1 labels, not a classification likelihood.
