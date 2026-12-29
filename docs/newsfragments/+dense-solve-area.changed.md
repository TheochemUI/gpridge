Use the GPU for eligible host-resident triangular solves with at least 64
rows and 6144 right-hand-side entries. The existing 64-column and 512-row
cutoffs still apply. Factorization and resident solves retain their cutoffs.
