A UMA model package exported on an AVX-512 host no longer dies with an illegal
instruction at its first force call on a host without AVX-512 (AMD EPYC). The
drivers and the engine registry read the `AOTI_CPU_ISA` field of the package
metadata, compare it with CPUID, and refuse a package the host cannot execute
with a message naming the package, its ISA and the missing extensions.
