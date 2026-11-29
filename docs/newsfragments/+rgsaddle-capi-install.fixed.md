The default build installs librgsaddle next to libgpr_optim, and a wheel
installs it in the package. Bofill opens that copy from the directory of
the loaded library before it tries the build tree. An override or
`RGSADDLE_LIBRARY` still wins. The shared-library suffix follows the host.
