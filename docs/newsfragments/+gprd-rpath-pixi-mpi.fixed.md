`gprd` no longer embeds `/usr/lib` ahead of the pixi OpenMPI in `DT_RPATH`, so `libmpi.so.40` resolves to the environment copy without `LD_PRELOAD`.
