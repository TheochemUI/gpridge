The engine plugins built here (`libgpr_engine`, `libcpmd_engine`,
`libcp2k_engine` and `liblammps_engine`) export `rgpot_engine_abi_stamp` with
the stamp of the rgpot engine header they are compiled against. The engine
loader of the pinned rgpot serves a plugin without that symbol as 1.0,
layout revision 1, without the later optional symbols.
