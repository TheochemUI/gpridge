Python bindings now read NumPy arrays by logical element. A transposed,
sliced, or Fortran-ordered view of positions, forces, a cell, atomic
numbers, or a parameter array was walked as a packed buffer, which returned
the wrong values and could read past the allocation when a stride was negative.
