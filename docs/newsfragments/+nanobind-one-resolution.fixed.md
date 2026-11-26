The Python extension and the GIL probe use the nanobind imported by the
interpreter that builds _core. A missing import fails configuration instead
of falling back to the vendored headers, and the probe fails when its
version or headers differ from the ones linked into _core.
