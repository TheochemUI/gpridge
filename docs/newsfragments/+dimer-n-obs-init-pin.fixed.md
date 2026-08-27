`AtomicDimer::initialize` pins `N_obs_init` to the pre-burst
observation count so the EMD trust bound uses the starting
`all_obs` slice, not the growing probe set.
