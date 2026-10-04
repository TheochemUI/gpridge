GP hyperparameter fits use approximate Wolfe acceptance when objective rounding
obscures a decrease near stationarity. Both slope conditions and the configured
gradient stopping criterion remain required. The relative value window is
`1e-6`, following Hager and Zhang (2005, equations 4.1--4.3).
