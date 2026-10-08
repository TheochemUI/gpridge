MAP hyperparameter fits compute gradients when the optimizer requests them.
A value-only line-search trial retains its covariance factor for a subsequent
gradient request. Rejected trials avoid the inverse and derivative contractions;
accepted steps retain the same objective, gradient, and evaluation budget.
