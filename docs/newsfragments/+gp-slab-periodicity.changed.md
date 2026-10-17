`gpr_optim.gp.GaussianProcess` accepts partly periodic cells, such as a slab
with `pbc=(True, True, False)`, where it raised `NotImplementedError`. It
passes `atoms.pbc` to the core as `cell_periodic`, and the core takes the
minimum image along the periodic axes only, in training and in prediction.
Only the cell vectors of the periodic axes must stay fixed between
observations.
