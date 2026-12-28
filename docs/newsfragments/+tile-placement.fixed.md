OpenMP builds use the application's thread places for kernel loops and
persistent tile workers, including when TBB is also linked. A bound primary
thread no longer confines those workers to one core.
