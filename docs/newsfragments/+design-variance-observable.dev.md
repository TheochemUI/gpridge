"Design variance forms the cross covariance in the working type" adds six
queries in the range of the training design, where the variance is near the
floored noise and rounding k* to binary64 moves it by about 1e-10 of its
value. It checks that the binary64 variances of an evaluation with a binary64
k* differ from the pinned ones for some query, so the pin fails for an
implementation that rounds k* first under double-double as well as x87; the
previous queries differed only in the working-type value, which the final
round-up hid for double-double.
