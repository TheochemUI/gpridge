# SPDX-License-Identifier: MIT
"""GFN2-xTB energies and gradients through tblite.

``raw`` returns the tblite energy and gradient at the library default
accuracy of 1.0. It does not form a finite difference. ``step`` is stored
for a caller that builds a Hessian elsewhere. The run 8 driver passes the
step derived from the tblite gradient check of 10^{-6} Eh/Bohr.
"""

from __future__ import annotations

import os

import numpy as np

AMU = 1822.8885
MASS = {"H": 1.00794 * AMU, "D": 2.01410177811 * AMU, "C": 12.0107 * AMU, "O": 15.9994 * AMU}
ZNUM = {"H": 1, "D": 1, "C": 6, "O": 8}


class GFN2:
    def __init__(self, symbols, uhf=0, step=None, accuracy=1.0):
        self.symbols = list(symbols)
        self.numbers = np.array([ZNUM[s] for s in self.symbols], dtype=np.int32)
        masses = []
        for symbol in self.symbols:
            masses.extend([MASS[symbol]] * 3)
        self.masses = np.asarray(masses, dtype=np.float64)
        self.uhf = int(uhf)
        self.step = None if step is None else float(step)
        # tblite's SCC accuracy. The default 1.0 leaves a gradient that
        # still moves when the threshold is tightened; callers that need a
        # stable Hessian set a tighter value.
        self.accuracy = float(accuracy)
        self._calc = None

    def raw(self, x, deriv):
        from tblite.interface import Calculator

        x = np.asarray(x, dtype=np.float64).reshape(-1, len(self.symbols), 3)
        energy = np.empty(x.shape[0])
        grad = np.zeros((x.shape[0], x.shape[1] * 3))
        saved = os.dup(1)
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1)
        try:
            for i, frame in enumerate(x):
                calc = Calculator("GFN2-xTB", self.numbers, frame, charge=0.0, uhf=self.uhf)
                calc.set("accuracy", self.accuracy)
                result = calc.singlepoint()
                energy[i] = float(result.get("energy"))
                if deriv >= 1:
                    grad[i] = np.asarray(result.get("gradient"), dtype=np.float64).reshape(-1)
        finally:
            os.dup2(saved, 1)
            os.close(saved)
            os.close(null)
        if deriv < 1:
            return energy, None, None
        return energy, grad, None
