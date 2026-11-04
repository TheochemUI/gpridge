`test_kernel_properties` compares the derivative blocks of the squared-exponential, Matérn 5/2 and Sexpat kernels with finite differences.
`-Dwith_fuzzers=true` builds a libFuzzer target with Clang for each configuration file format, `.toml` and Cap'n Proto.
A Python test compares the dense GP posterior with scikit-learn and the HS-SVD posterior with the dense one, and a CI job runs the kernel and parser tests and both fuzzers under AddressSanitizer and UndefinedBehaviorSanitizer.
