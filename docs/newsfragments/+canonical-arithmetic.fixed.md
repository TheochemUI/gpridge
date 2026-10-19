Canonical tile products, Gram products, Cholesky factors and triangular solves
use a private compiled Eigen library. Application decompositions retain their
configured BLAS and LAPACK backend. Supported 64-by-64 products use wider vector
lanes while preserving the compiled kernel's accumulation order. Partial tiles
and unsupported processors use compiled Eigen.
