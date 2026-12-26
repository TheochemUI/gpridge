The rgsafemath norm and angle adapters accept matrices and strided views.
Contiguous double inputs pass directly to the kernels when their orders
agree. Mismatched matrix shapes return NaN for angles, and row norms reject
overflowing buffer sizes.
