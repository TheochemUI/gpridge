Dest L-BFGS (`DestLbfgsEngine`) now emits the one-shot
`[gpneb] WARNING: max_move=... exceeds 0.2 A` on the first band step
when `max_move` is past the L-BFGS quadratic-model trust region.
