`gpr_dimer_config_defaults` and an unflagged `gprd` now read one parameter block, `applyGprdDimerDefaults`.
The C search starts from that block, so the method names, the noise channels and the iteration limits cannot drift from the CLI.
