Activating frozen atoms no longer aborts when every frozen atom is already
active. With all frozen atoms inside the activation distance from the start
the inactive set is empty, and `ProblemSetUp::activateFrozenAtoms` asserted
that it never is; the call now reports no change. A dimer search on a system
with fixed atoms close to the moving ones stopped at that assertion.
