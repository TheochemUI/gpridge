A dimer oracle row that is coalesced into its nearest EMD representative now
counts as a degenerate probe. Coalescing reset the counter, so the
degenerate-probe handback never armed and a burst could bounce on one
representative for hundreds of outer iterations (16_h2po4_anion: 148
coalesced rows at a force of 0.06-0.12 eV/A) instead of handing back.
