Pytest prefers an installed gpr_optim when one is already on sys.path. The
version test names the imported file when that metadata is missing, and the
wheel test builds one wheel and checks its single METADATA record.
