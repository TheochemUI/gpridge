Add an opt-in seeded GP string, `--nebmode gp_string`, on the existing
GP-NEB surrogate, trust radius, contact domain, acquisition score, climbing
image and saddle polish. The `freezing` schedule gives each seeded node a
turn; the `growing` compatibility schedule works outside-in on the same
fixed-count seed. A refused step reports `GPNEBStopReason::Refused`,
`GPNEBResult::stop_diagnostic`, and a `Refusal:` line in `gprn`.

Expose `StringStyle`, `GPNEBStopReason.Refused`, `GPNEBResult.stop_diagnostic`
and `GPNEBConfig.string_*` in Python. The C++ result layout is now version 2,
so `gprn` and `gprd` binaries built against an old header are refused.
