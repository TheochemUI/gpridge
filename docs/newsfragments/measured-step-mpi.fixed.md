Measured climbing-image steps, band recovery and saddle polishing evaluate
each requested position on one MPI rank and share the result across the
search communicator. Oracle session restarts propagate to every rank before
value collectives.
