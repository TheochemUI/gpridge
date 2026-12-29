`gpr::linalg::orthonormalComplement` returns the zero-column complement before indexing trailing rows, avoiding undefined null-pointer arithmetic when the input already spans the space.
