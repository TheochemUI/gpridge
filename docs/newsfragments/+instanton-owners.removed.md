Breaking change of the experimental quantum-path headers.

The line-integral band, the open arc, the family rate, the spectral factors and the frozen-midpoint action leave `gpr/quantum`. Each one now has a successor in the Rust crate rginstanton. The how-to "Where the instanton units went" lists the old name and the new name. The C interface of that crate exposes the fixed-energy solve as `rginstanton_lineb_solve`. The other successors are Rust functions.

The Gaussian-process algebra stays in gpridge. Recorded measurements in `bench/quantum/evidence` stay where they are.
