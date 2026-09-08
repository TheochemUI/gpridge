Climbing-image-only GP-OIE now spends one oracle row where it moves the search
instead of three or four per outer iteration. A geometric trust-radius stop
evaluates the frontier image (the only observation that moves the
distance-to-data bound) rather than re-evaluating the climbing image within
0.03 A of rows it already has; the true-force convergence stencil buys the two
neighbours of the climbing image, not every interior image; and h-refinement at
the ridge is driven by the surrogate midpoint certificate, with the
chord-discretization report recorded for the verdict and forcing a pass only
under `--band-leak-bound` or the measured band tier. On 04_ch3o the search
alone converges in 62 calls; the four refinement passes cost 137 more and left
the band under-resolved.
