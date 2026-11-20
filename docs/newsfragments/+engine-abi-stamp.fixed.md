The engine plugins built here (`libgpr_engine`, `libcpmd_engine`,
`libcp2k_engine` and `liblammps_engine`) export `rgpot_engine_abi_stamp` with
the stamp of the rgpot engine header they are compiled against. The engine
loader of the pinned rgpot refuses a plugin without that symbol.
