import re
import numpy as np


def np_to_vec3str(a_np):
    return re.sub('[(),array\[\]]', "", np.array_repr(a_np))


def np_vec3sr_equiv(a_np, a_v3r):
    return str(a_v3r) == np_to_vec3str(a_np)
