Dimer restarts read seed observations on rank zero and broadcast them to the
MPI process group. This avoids archive lock contention across nodes and gives
every rank the same initial training data.
