Add `pot::EnginePotential`, a potential reached through an rgpot engine plugin
(the versioned `rgpot_engine_*` C function table). It loads the library with
`RTLD_LOCAL`, checks the ABI version, maps the three-valued status onto
`pot::EngineError`, exposes the optional batch, model-state and hint entry
points, and adapts to `PotentialWrapper` with the engine variance on the force
noise channel. `NestedEngineOracle` now delegates to it.
