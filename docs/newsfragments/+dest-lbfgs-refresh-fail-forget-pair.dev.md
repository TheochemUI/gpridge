Dest L-BFGS forgets the pair it just pushed when host
`stepPositions` is non-finite or the planted refresh fails, so the
next `search_direction` does not reuse curvature from a rejected
apply.
