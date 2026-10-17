SLATE task teams are capped at the rank's share of its CPU affinity mask:
the mask divided among the ranks of the node that share it. Unbound ranks
on one node no longer run more spinning task workers than CPUs, which
stalled repeated factorizations at six ranks on eight CPUs.
