`gpr::bo::ParameterSearch` is an ask-and-tell parameter search: `observe`
records an evaluated parameter vector, with its noise variance when known,
and `propose(q)` returns up to `q` vectors to evaluate together. The batch is
built with the constant liar heuristic, with the incumbent as the lie.
`best()`, `predict()` and `hyperparameters()` read the state.
`ParameterSearchConfig` gains `radial`, `fit_hyperparameters` and
`fit_starts` for it.
