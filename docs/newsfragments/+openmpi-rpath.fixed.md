The ScaLAPACK EasyBuild recipe retains the module search paths when
Open MPI selects new dynamic tags. The drivers and shared library now
use the standard EasyBuild runtime library search path (RPATH) check.
