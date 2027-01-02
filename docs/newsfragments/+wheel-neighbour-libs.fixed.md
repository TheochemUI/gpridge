A Python wheel now contains the linkcell and minimage libraries, and an
editable install has them next to the extension module. Without them
`potential_from_name("lj", "")` and the other named potentials of rgpot stopped
at the first energy because the neighbour search had no library to load.
