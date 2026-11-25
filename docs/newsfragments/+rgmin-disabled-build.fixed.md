Configuring with `-Duse_rgmin=disabled` compiles again. The builtin SCG fit
still records when the exact NLML Hessian-vector product was unavailable,
and the SCG product checks keep their final-parameter tolerance.
