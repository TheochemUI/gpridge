Dest L-BFGS forgets the pair it just pushed when dest
`search_direction` or the dest-atom clip fails, so a retry at the
same geometry cannot push the same `(s, y)` twice.
