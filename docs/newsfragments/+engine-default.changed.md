`gprn` and `gprd` reach UMA (`--potential uma|omol`) through the rgpot engine
plugin by default. `--oracle-path direct` selects the compiled-in backend and
stays available for one release; potentials without a generic engine keep it.
The engine library is found without a flag next to a packaged runtime's install
prefix, in a development build tree, or through `$RGPOT_ENGINE_PATH`,
`--engine-dir` and `--potential-library`; when it is missing the run stops with
an error naming every place searched. Both drivers print and record the oracle
path each run used.
