CUDA prediction products reuse pinned host and device storage per caller
thread. Each batch transfers its operands and offsets together, then returns
the results through a private stream. Changing the CUDA device releases the
storage on its owning device. The exact product accumulation is unchanged.
