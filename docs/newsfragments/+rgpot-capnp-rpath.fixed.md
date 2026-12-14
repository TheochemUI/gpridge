An installed librgpot records the Cap'n Proto rpc library directory on its runpath, so gprn and gprd still start after install when that library is outside the default linker path.
