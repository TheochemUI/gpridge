Native band searches release their search state before finalizing MPI and
run process exit handlers. CUDA profiling buffers can therefore be written
when the process exits.
