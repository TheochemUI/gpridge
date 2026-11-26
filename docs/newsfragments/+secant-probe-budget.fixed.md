The secant consistency probe is an oracle call like any other. GPNEB measures
it through the band evaluator, so an oracle that refuses it counts toward the
consecutive-failure bound and leaves the probe unbought instead of ending the
search with an error, the dimer skips it once its oracle budget is spent, and
a probe that was not delivered is not counted as a Hessian-vector product.
