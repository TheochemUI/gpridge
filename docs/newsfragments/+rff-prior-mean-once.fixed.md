The random-feature replacement fits the residual of every prior mean that is
added back at prediction, not only the ZBL one. With the Morse prior or the
secant quadratic mean active and ZBL off, the prior used to be counted in both
the features and the prediction, and the validation copy used to ignore the
Morse and secant priors.
