A Python wheel now contains the linkcell and minimage libraries. Without them
`potential_from_name("lj", "")` and the other named potentials of rgpot stopped
at the first energy because the neighbour search had no library to load.
