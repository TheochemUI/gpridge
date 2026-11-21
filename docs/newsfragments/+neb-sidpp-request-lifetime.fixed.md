NEB searches now consume a pending SIDPP request even when argument validation
rejects the search, and an explicit periodic-band initializer takes precedence
over the thread-local request. `GPR_PERIODIC_BAND_SIDPP` builds the sequential
IDPP path instead of leaving the band linear.
