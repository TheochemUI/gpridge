from __future__ import annotations
import re
from typing import TypeVar

import numpy as np
import numpy.typing as npt

T1 = TypeVar("T1", bound=npt.NBitBase)


def np_to_vec3str(a_np: np.floating[T1]) -> str:
    a_str = re.sub("[(),array\\[\\]]", "", np.array_repr(a_np))
    # Strip to equate 0 and 0.
    return ' '.join([x.strip('.') for x in a_str.split()])


def npv3_eqv(a_np: np.floating[T1], a_v3r) -> str:
    # Swap to work with (a_np, a_v3r) and (a_v3r, a_np)
    if not isinstance(a_np, np.ndarray):
        tmp = a_np
        a_np = a_v3r
        a_v3r = tmp
    retcode = str(a_v3r) == np_to_vec3str(a_np)
    if retcode:
        return retcode
    else:
        print(f" np: {np_to_vec3str(a_np)}\n v3r: {str(a_v3r)}")
        return retcode
