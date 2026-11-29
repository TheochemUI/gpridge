A seeded dimer that refits its hyperparameters on its own search footprint
no longer moves the length scales those rows do not resolve. The rows of a
footprint can lie a few thousandths of an angstrom apart; fitting a length
scale on them moved it by an order of magnitude on the priors alone, and
the surrogate's curvature at the search became the prior mean's (a
saddle search on a ZBL prior went from one negative mode to more than one
hundred and stopped converging). A length scale now moves only when the fit
rows' inverse-distance features of its pair type span at least one length
scale.
