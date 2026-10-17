The unified configuration schema carries `schemaVersion` (version 2), and
readers refuse a newer message. `LinearAlgebra` gains `mode`, `threads` and
`trainingProductLibrary`, set from a `[linalg]` TOML table (`mode`,
`threads`, `training_product`) and applied by `gprn --config` as
`--linalg-mode`, `--linalg-threads` and `--training-product-library`. The
suite checks every field ordinal against `schema/*.capnp.ordinals`.
