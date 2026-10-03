A refused climbing-image index certificate now runs the standalone GP-dimer
search (the gprd algorithm of the ChemPhysChem set) from the displaced image on
the shared session: dimer relaxed on the surrogate, one oracle row at the
midpoint per phase, refit, until the true force at the midpoint passes the
tolerance. The band's own MMF burst was tried first and gave up after two
phases on 16_h2po4 and 17_claisen: its path leash, alignment abort and
"measured force regressed past the seed" handback are contracts for a burst
that returns to a band, not for a search that has to leave an index-two point.
A converged escape replaces the climbing image, re-checks the band midpoint
certificate, and re-runs the index certificate; the band restart from the
moved image is the fallback. The dimer parameter builder fills translation
step, separation and rotation settings from the canonical gprd defaults when
the GP setup left them at zero (a zero step made every phase a period-one
cycle at the seed). `runIndexEscapeGpDimer` is public and unit-tested on a
double-well internal-coordinate surface: from the refused index-two point the
dimer reaches the adjacent index-one saddle within 50 oracle rows and the
saddle then certifies.
The escape dimer carries two bounds of its own: a force-converged midpoint
above the refused point's energy is not accepted (the saddle sought lies below
it), and a measured midpoint whose shortest interatomic distance falls below the
dimer's `ratio_at_limit` times the seed's aborts the search (the canonical gprd
bound, previously unimplemented; on 10_tetrazine the unbounded search slid into
a repulsive wall, 300 phases to 336 eV/A). The degenerate-probe cap now applies
to standalone searches, not only to bursts with an alignment reference. The
escape logs the surrogate's force residual and variance at its own seed row.
The dimer's initial-rotation refit no longer re-seeds the hyperparameters of an
attached session GP: the default re-seed discarded the band's fitted theta, and
three capped SCG steps from gprd's seed ran the likelihood noise from 0.027 to
0.55 to 9.8 per phase on 10_tetrazine, flattening the surrogate until it
reported convergence at the seed while the oracle measured 0.29 eV/A there
(the same re-seed sat behind the band burst's -9944 eV/A^2 HS-SVD curvature
on 16_h2po4). Attached models warm-start every refit.
The dimer no longer cuts training energies by its midpoint energy when the
model is attached (a session GP fitted on absolute energies) or carries a ZBL
prior mean (absolute by construction). The cut, a gprd convention for its
self-owned model, left the attached band model a constant of tens of eV to
absorb: on 10_tetrazine the surrogate gradient at the escape seed fell from
0.29 to 0.006 eV/A after the cut and the search reported convergence where the
oracle measured 0.29 eV/A; the same cut sat behind the band burst's -9944
eV/A^2 HS-SVD curvature on 16_h2po4.
The escape dimer no longer accepts a force-converged midpoint with two negative
surrogate curvatures: in escape mode the full HS-SVD subspace spectrum is
solved at every mode estimate, and such a point steps to the surrogate minimum
along the second negative mode (bracketed by doubling steps, within the
surrogate's own trust) and continues; the dimer condition alone accepts any
stationary point of index one or more (the toy escape returned to its
index-two anchor). When the surrogate cannot move the dimer from a measured
point whose force is above tolerance (its learned noise absorbs the misfit at
its own row), the dimer translates once on the measured force instead of
re-measuring the same point (10_tetrazine: six such steps, then a certified
saddle at 250 rows). The unit test runs a bounded escape and checks its
contracts; the saddle-reaching toy is kept as a disabled long test.
The second-mode step is taken at most once per search and at most one dimer
translation step long: the surrogate's second curvature on a soft torsional
mode flips sign between phases (06_cycbut: seven alternating steps of 0.05 A on
a -0.1 eV/A^2 mode, and a 0.32 A jump into another conformer basin before the
cap); the oracle Lanczos certificate decides the index.
