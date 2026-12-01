# Archived instanton study

This directory contains the inputs and recorded outputs of the GPRidge
active-learning study. spectral-instanton is the solver for new work. The
GPRidge package supplies the Gaussian-process helpers.

The [frozen study checkout](https://github.com/TheochemUI/gpridge/tree/f7c91799893510a2f79e491224419e0b2ce5811e/bench/instanton_gp)
contains the original runners and solver tests. Reproduce those records
from a separate checkout of that revision.

```bash
git worktree add --detach ../gpridge-instanton-study f7c91799893510a2f79e491224419e0b2ce5811e
cd ../gpridge-instanton-study
```

Follow the reproduction commands in `docs/instanton_active_learning.md`
in that checkout.
