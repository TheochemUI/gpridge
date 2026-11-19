The design-variance accumulation in `StableBasisND::rangeVarianceFromDesign`
and the kernel assembly bound now run in the working type (`WorkingReal`)
instead of a native `long double`, so they keep their extra precision where
`long double` is binary64. The directed margin on the bordered factor's
`eps_K` now counts the rounded operations inside its inline `eps_pos` and
`eps_qr` terms as well as the four additions that combine them.
