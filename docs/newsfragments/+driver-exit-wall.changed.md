gprn and gprd spend about one second less per run. Ranks launched on one
node leave Open MPI's libfabric BTL unopened (its close sleeps for a second
in MPI_Finalize), every band rank loads its potential at the start of the
search, and only the reporting rank hashes the model, on a worker thread
beside the engine load.
