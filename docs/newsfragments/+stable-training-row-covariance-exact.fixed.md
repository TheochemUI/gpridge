With `--stable-posterior-variance`, the covariance form of the HS-SVD
training-row latent identity now accumulates the diagonal exactly, as the
diagonal form does, and refuses a value that is not finite and nonnegative
within roundoff. It used to subtract in binary64 and floor a negative result
to 0 through the certificate, which hid a variance that should have been
refused.
