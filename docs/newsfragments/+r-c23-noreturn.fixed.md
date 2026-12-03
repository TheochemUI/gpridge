The R package places R's `NORET` attribute before `static`, so `R CMD INSTALL` compiles `src/gpridge.c` when the compiler defaults to C23 (`[[noreturn]]`), as GCC 15 and R 4.5 do.
