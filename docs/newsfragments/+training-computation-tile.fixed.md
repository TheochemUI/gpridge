GP training under the reproducible selection, and every SLATE build,
computes on the 64-row automatic tile (or the configured block) instead of
the observation stride, which put a 5600-row SLATE trainstep on 7-row
tiles. The ScaLAPACK library routines keep the stride. Appending rows to a
cached factor whose order ends inside a tile rebuilds that tile instead of
refusing the append.
