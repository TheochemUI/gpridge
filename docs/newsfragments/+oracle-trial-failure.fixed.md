A failed oracle evaluation at a trial geometry no longer ends `gprd` or `gprn`.
A raised error (CuH2 "two atoms occupy the same position", a CPMD SCF that does
not converge) or a non-finite energy or force at a proposed geometry is a
rejected trial: no training row is kept, the dimer returns to its accepted
midpoint with a shorter next step, and the band restores its measured images
and halves its step bound. GP-OIE stencil and certificate targets the oracle
refuses stay unmeasured and are not requested again. A failure at the start
geometry or a band endpoint, or more than eight failures in a row, stops the run
with a message naming it.
