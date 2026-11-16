Retain the owned distributed inverse across gradient evaluations at the same
training factor. A changed factor invalidates it, and backend work counters
report actual inverse builds.
