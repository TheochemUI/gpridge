Full and appended GP bases share one status, eigenvalue, and eigenvector
broadcast. Both split large matrices into chunks that fit the MPI count.
The separate distributed eigensolver remains available through the backend.
Environment variables leave the reduction order fixed.
