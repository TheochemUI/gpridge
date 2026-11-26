HS-SVD predicted variance keeps an uncertified entry at `+inf` when it is
converted to physical units. The conversion multiplied by
`y_scale^2 * calibration`, which underflows to 0 for an output scale below
about 1e-162, so an uncertified entry became `inf * 0 = NaN` and every finite
entry was flushed to 0 though its physical value is representable. When that
factor is not a finite normal binary64, each entry is now scaled as
`((v * y_scale) * y_scale) * calibration`; otherwise the conversion is the
previous product, bit for bit.
