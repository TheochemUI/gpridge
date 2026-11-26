A prepared posterior-mean Hessian that returns no action, or whose action
returns false, is no longer replaced by a Cartesian difference of predicted
gradients. A kernel that does not implement an analytic Hessian is not a
prepared contraction, and its mean still uses that difference.
