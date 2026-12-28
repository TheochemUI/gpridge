All dense backends use the same rgsafemath inner product for Hessian traces.
The GPU driver avoids two matrix transfers per trace. A distributed search
computes the trace once and shares the rounded result across ranks.
