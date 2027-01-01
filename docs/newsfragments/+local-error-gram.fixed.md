For nearly coincident observations the local GP can lose the sign of a
conditional variance. It checks the joint covariance and uses rgsafemath
to form the Gram matrix of the prediction errors. An inconsistent prior
still fails the check.
