`--gp-fps-history N` exposes the size of the farthest-point subset the
hyperparameter optimizer fits on (0 = every row). The canonical gprd value of
10, grown adaptively to at most 30, applied to the band model as well: a
300-row surrogate had its theta refitted on 10 rows every outer iteration,
which is where the per-outer theta swings of 0.2 to 1.2 nats on 03_h2co come
from. The adaptive growth no longer overflows when the history is already at
or beyond its cap.
