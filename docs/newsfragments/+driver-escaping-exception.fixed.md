An exception that escapes `gprn` or `gprd` no longer aborts the process
through `std::terminate` with a core dump and, on most launchers, no message.
The driver prints `gprn: error: <message>` (or `gprd:`) and exits with status 1;
on more than one rank it ends the job through `MPI_Abort`, since the other
ranks may wait in a collective the failing rank never reaches.
