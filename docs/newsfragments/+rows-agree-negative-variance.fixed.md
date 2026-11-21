`gpr_model_rows_agree_checked` (and every binding's `rows_agree`) reads a
negative predicted energy variance as a zero spread, as it already read a
negative force variance, instead of reporting the rows
`GPR_ROWS_UNMEASURABLE`. The energy and the forces of a row are now judged
from one posterior prediction instead of two.
