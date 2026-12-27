A single integer all-reduce synchronizes the training geometry and
factorization status across ranks. Independent flags share one word.
Rank-local evaluation bypasses the collective.
