GFN2Pool starts each worker in a fresh process, so a tblite evaluation does not stop on the parent's OpenMP lock.
