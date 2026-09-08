`gprn` builds again without readcon-db: the training-set hand-off block in `main_neb.cpp` referenced the observation archive outside its `USE_READCON_DB` guard.
