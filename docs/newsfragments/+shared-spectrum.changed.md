Full and appended GP bases share one status, eigenvalue and eigenvector
broadcast. Both split large matrices into chunks that fit the MPI count.
The separate distributed eigensolver remains available through the backend.
The environment cannot change the reduction order.
