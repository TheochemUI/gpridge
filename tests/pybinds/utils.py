from __future__ import annotations
import re
import numpy as np


def np_to_vec3str(a_np):
    if isinstance(a_np, np.ndarray):
        a_str = re.sub("[(),array\\[\\]]", "", np.array_repr(a_np, precision=6))
        # Strip to equate 0 and 0.
        return ' '.join([f"{x:.8}".strip('.') for x in a_str.split()])
    else:
        return f'{float(a_np)}'


def npv3_eqv(*, npv, v3r):
    retcode = str(v3r) == np_to_vec3str(npv)
    if retcode:
        return retcode
    else:
        print(f" np: {np_to_vec3str(npv)}\n v3r: {str(v3r)}")
        return retcode
