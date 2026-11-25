The mean-Hessian dispatch takes the random-feature route before any
uncertainty-mode arm, the same order the predictive mean uses. A model
whose exact solve was replaced by random features no longer contracts the
Laplace, SVGD or BMA factors it dropped, which disagreed with the mean by
a few percent. The mixture and chart arms run only when the mean does.
