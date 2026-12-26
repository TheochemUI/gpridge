Fix a crash on the first optimizer call from a Python extension linked
against the shared library. The rgmin, rgpot, readcon-core and readcon-db
checks cache the result of each library's compatibility check in one
thread-safe initializer.
