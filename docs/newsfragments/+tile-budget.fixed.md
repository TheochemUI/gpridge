The distributed factor, inverse and triangular solves use one tile order.
The thread budget applies to independent tiles, with one BLAS thread per
product. Archived configuration names preserve their cache invalidation
and use the same default tile size and worker count.
