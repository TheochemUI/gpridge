End a dimer search that cannot progress instead of spinning. A caller's
oracle-call budget (`AtomicDimer::setMaxOracleCalls`) stops the search
unconverged with the new `OracleBudget` termination reason; a dimer separation
that is not positive ends the search at once with `InvalidParameters`, since the
two images then coincide and every curvature is 0/0; and a run of 30
consecutive probes that add no distinct observation ends any search, not only a
burst, with `DegenerateProbe`.
