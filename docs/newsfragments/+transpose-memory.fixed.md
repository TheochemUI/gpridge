The transposed Cholesky factor used by the reproducible back substitutions no
longer holds a second copy of the factor's share in flight: tiles move between
each pair of ranks in batches of at most 128 MiB, so the workspace is the
transpose plus two batches. A solve at n = 93000 on four ranks of a 188 GB node,
which paged to swap until it was cancelled, now fits. Before the transpose or
the inverse is allocated, it is compared with the rank's share of the node's
available memory, and a shortfall stops the run with the memory needed and
available per rank instead of an OOM kill.
Invalidating the cached factor, transpose or inverse returns its storage, so a
refactorization no longer holds the previous factor and transpose beside the new
covariance.
