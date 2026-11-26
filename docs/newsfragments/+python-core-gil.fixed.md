The Python `_core` extension now retains the GIL on free-threaded CPython with
all supported nanobind versions, preventing its shared mutable state from
being advertised as GIL-independent.
