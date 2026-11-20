A prepared posterior-mean Hessian that returns no action, or whose action
returns false, is no longer replaced by a Cartesian difference of predicted
gradients. Callers that have no prepared contraction still use that
difference.
