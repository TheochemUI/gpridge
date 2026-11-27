`gprn --sidpp true` and `gprn --sidpp-geodesic true` now seed the band on
their own. Both were read only when `--idpp true` was also given, so either
flag alone left the band at the linear interpolation; the same holds for
`sidpp = true` and `sidpp_geodesic = true` in the `[band]` table of a run
file. `--idpp true` with no `--sidpp` still selects the sequential variant,
and a run with none of the three flags still starts from the linear band.
