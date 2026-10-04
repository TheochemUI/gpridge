GP hyperparameter fits use approximate Wolfe acceptance when objective rounding
obscures a decrease near stationarity. The additional acceptance path requires
both slope conditions; gradient stopping retains the configured criterion. The relative value window is
`1e-6`, following Hager and Zhang (2005, equations 4.1--4.3).
