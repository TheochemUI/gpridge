"""Named arrays as JSON.

json writes each float as its repr, the shortest decimal that reads back
as the same double, so a load returns every saved element bit for bit.
"""

from __future__ import annotations

import json

import numpy as np


def save(path, named):
    with open(path, "w") as handle:
        json.dump({name: np.asarray(a).tolist() for name, a in named.items()}, handle)
        handle.write("\n")


def load(path):
    with open(path) as handle:
        return {name: np.asarray(a) for name, a in json.load(handle).items()}
