A force contradiction is no longer erased when the energy of the same rows
cannot be judged. When `gpr_model_rows_agree_checked` (and every binding's
`rows_agree`) finds a predicted energy or energy variance that is not
finite, but the running total plus the force evidence already reaches one
nat, the rows are now `GPR_ROWS_CONTRADICTED` with that total instead of
`GPR_ROWS_UNMEASURABLE`. Below one nat the call stays unmeasurable and leaves
the total and the rgmin curvature record unchanged; nothing is charged or
discarded until both the force and the energy leg are judged.
