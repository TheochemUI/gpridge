Minimization now accepts curvature seeding only with BFGS, whose
positive-curvature update defines a descent model. Saddle searches reject a
BFGS curvature seed so it cannot overwrite their negative mode. Secant
consistency checks now use the quadratic Hessian installed on the trained GP.
