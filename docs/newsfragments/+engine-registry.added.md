Add the engine registry (`pot::resolveEngine`, `pot::openEngine`): one table
from a `--potential` name to an rgpot engine library and the capnp params
message it reads (`UmaParams` for `uma` and `omol`, `MetatomicParams`,
`BuiltinParams` for the xtb family, lj, cuh2 and mopac). The library comes from
an explicit path, else the table's name under an engine directory or
`$RGPOT_ENGINE_PATH`, else the loader's own search.
