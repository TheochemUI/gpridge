Concurrent callers of the tile pool keep their own pending operations.
A busy pool leaves the second caller's work on that thread. Repeated joins
on a completed operation cannot join another caller's work.
