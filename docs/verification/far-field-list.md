# Far-field list

## Results

The radial far-field list is opt-in only, and the direct loop remains the default distance evaluation at every atom count that the code can see.
We find that the radial list is slower than the direct loop at every size measured in [`docs/verification/far-field-ladder.txt`](https://github.com/TheochemUI/gpridge/blob/main/docs/verification/far-field-ladder.txt).
That log is one session on one machine, and the boot id recorded at the start is the boot id recorded at the end.
The program that wrote the log is not in this repository, so the measurement cannot be repeated from the tree.
We record the relative error of the list against the direct loop at each measured size in that log.
At 63 atoms the relative error is 7.665408e-04.
At 215 atoms the relative error is 3.163430e-05.
At 511 atoms the relative error is 1.272479e-04.
At 999 atoms the relative error is 1.745882e-04.
At 1727 atoms the relative error is 1.921723e-04.
At 4095 atoms the relative error is 2.026688e-04.
At 7999 atoms the relative error is 2.044098e-04.
At 8000 atoms the relative error is 9.448348e-04.
At 16000 atoms the relative error is 2.621504e-03.
At 32000 atoms the relative error is 1.385597e-03.
Nothing above 32000 atoms was measured, so the list is never selected from the atom count.
