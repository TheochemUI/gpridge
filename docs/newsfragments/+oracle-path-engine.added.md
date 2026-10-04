Add `--oracle-path engine|direct` (default `direct`), `--potential-library` and
`--engine-dir` to `gprn` and `gprd`. With `engine` the potential is reached
through its rgpot engine plugin instead of the backend compiled into the
binary; `uma` and `omol` map to `libuma_engine.so`. Rank 0 prints the library,
engine ABI version, params arm and model digest, and the tracking run records
them.
