Require mimalloc 3.5.3 for optional allocation. Its startup handling permits the early `free(NULL)` calls made by glibc 2.44 during C++ locale initialization.
