Dimer restarts read seed observations on rank zero and broadcast the rows to
all participating ranks. A single reader avoids archive lock contention across
nodes and gives every rank the same observations.
