`--gp-ls-seed-chemical-floor` floors each pair type's length-scale seed and
the MAP prior's per-pair anchor at the covalent descriptor scale 1/r_bond
(off by default, for the A/B). The measured seed is a pair type's
inverse-distance spread over the rows; with three rows a spectator pair that
barely moves seeds at 0.003-0.008 A^-1 (h2po4, Claisen at outer 0) where the
fitted values sit at 0.1-0.3, and a pair that does not move at all already
falls back to the chemical scale, so the measured rule had a cliff between
"static" and "barely moving". The MAP anchor rho0 is floored the same way so
the prior does not pull a barely moving pair back to its collapsed spread.
