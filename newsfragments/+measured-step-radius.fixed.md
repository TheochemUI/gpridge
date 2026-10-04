Keep the measured climbing-image step radius after a step that removes less than
a tenth of the force above tolerance. The step is accepted and the image moves,
but the full radius is no longer restored, which repeated the same sequence of
rejected halvings from a point that had not moved and held a climbing image
just above tolerance for hundreds of oracle calls.
