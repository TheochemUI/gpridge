The Baker driver takes the endpoint energy and geometry from the same
accepted rgsaddle sample. It counts surface calls, including the initial
mode estimate, and propagates exceptions raised in the energy callback.
The native library requires rgsaddle 3.6.0 (ABI 2.85 or later in major 2)
for accepted samples and the bounded IRC launch correction.
