# Upstream requests

## Spectral band in rgsaddle

gpridge's double-ended searches relax images through the rgsaddle C API
(`bandCreate`, `bandStep`, `bandSetPositions` in
`gpr/neb/RgsaddleBandEngine.h`). That API takes a discrete chain. It has
no Chebyshev or Fourier coefficient vector for the path.

A spectral string, in the sense of a path stored as series coefficients
and updated in that basis, is a path algorithm. E, Ren and Vanden-Eijnden
(J. Chem. Phys. 126, 164103, 2007) and Ren (Commun. Math. Sci. 1, 2003)
are string methods; the second raises the tangent order and still advances
nodes. Implementing either inside gpridge would duplicate rgsaddle.

The truncation check in `docs/dev/spectral-notes.md` is why this is a
request rather than a missing piece of the current searches. On a 2 Å
path with a saddle localized as a Gaussian of height 0.8 Å and width 0.03
in the path parameter, 18 Chebyshev modes (the publication image count)
leave 0.203 Å of error, and 0.01 Å needs degree 42. A series of that
length does not shorten the 18-image band. Sheppard, Terrell and Henkelman
(J. Chem. Phys. 128, 134106, 2008) already find the saddle with a climbing
image and a short chain.

If rgsaddle grows a coefficient representation, the useful shape is a
single band object that every gpridge double-ended search can bind the way
it binds `RgsaddleBandEngine` today, not a per-cell option.
