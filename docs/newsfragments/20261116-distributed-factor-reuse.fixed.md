Reuse an owned ScaLAPACK training factor and its inverse diagonal when only
the observed targets change. Geometry, kernel, likelihood variance, jitter,
nugget and ownership checks protect reuse; participating ranks agree on the
decision collectively.
