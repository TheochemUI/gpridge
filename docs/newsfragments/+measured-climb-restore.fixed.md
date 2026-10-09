GP-NEB restores the retained climbing image's measured energy and gradient
together with its band geometry and climbing marker. The convergence check
applies the path energy ceiling and reuses measurements at the retained
geometry. Missing neighboring measurements still require oracle calls.
An unconverged restore restarts the outer loop so force decisions use the
restored geometry.
