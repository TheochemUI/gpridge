A build with `use_rgpot_uma` or `use_rgpot_metatomic` and the RPC arm compiles
rgpot's `potserv` again: the server includes `MetatomicPot.hpp`, and the rgpot
wrap now patches its targets to carry the torch, metatensor and metatomic
headers the engine targets already use. A full `ninja` succeeds in the
scalapack environments, and `rgpot_potserv_builds` fails when it does not.
