The exact-curvature probes of the hyperparameter objective now use the HS-SVD
basis the posterior is fitted with before falling back to a full-spectrum
rebuild of the dense noisy kernel. The rebuild materialised the kernel, its
symmetrised copy and a complete eigenvector matrix for every refit; on a
16-image, 14-atom band with 200 rows (8600 joint rows) that took `gprn` to
17 GB and the OOM killer (17_claisen).
