The terminal saddle check requires a resolved negative mode and a positive
lower bound for its vibrational complement.
Directional error bounds retain coupling between candidate negative modes, so
error on a stiffer mode cannot mask a resolved second negative direction.
An unresolved Cartesian stencil returns failure.

When the positive bound is unresolved, a second comparison uses the weak
block's eigenbasis and the same measured gradients.
The transformed error envelope includes every coupling to the resolved
complement and an allowance for the rotation's Gram defect.
The larger valid lower bound determines whether the positive restriction
is resolved, conditional on the measured finite-difference error estimates.
