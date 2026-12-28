CusolverInverse now checks every solution component against the original
symmetric matrix with rgsafemath. cuSOLVER reuses a resident factor for the
solve and corrections. An inconclusive verification raises an error.
