The one-probe secant (Barzilai-Borwein) stationarity model is back for the
marginal-likelihood objective. Its removal, made so that leave-one-out refits
would run, sent every NLML refit through the exact-Hessian probes and their
dense full-spectrum kernel rebuild (factorisations of 24 to 34 s instead of a
fraction of a second on 17_claisen and 16_h2po4_anion, and the OOM killer at
17 and 41 GB). Leave-one-out objectives keep the refit.
