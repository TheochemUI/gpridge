# SPDX-License-Identifier: MIT
"""GFN2-xTB energies and gradients through tblite.

``raw`` returns the tblite energy and gradient at the requested SCC
accuracy (library default 1.0). It does not form a finite difference.
``step`` is stored for a caller that builds a Hessian elsewhere.

tblite stops the SCF when the energy change falls below 1e-6 * accuracy
Hartree and the density change below 2e-5 * accuracy (xtb_singlepoint in
tblite/xtb/singlepoint.f90). The default accuracy is 1.
"""

from __future__ import annotations

import os

import numpy as np

AMU = 1822.8885
MASS = {
    "H": 1.00794 * AMU,
    "D": 2.01410177811 * AMU,
    "C": 12.0107 * AMU,
    "O": 15.9994 * AMU,
}
ZNUM = {"H": 1, "D": 1, "C": 6, "O": 8}
# Hartree per unit of tblite accuracy in the SCF energy test.
TBLITE_ENERGY_CONVERGENCE = 1.0e-6


def scf_accuracy(kappa_tol, beta):
    """tblite accuracy for a relative tolerance ``kappa_tol`` on kappa.

    ln kappa contains -beta <E - E_ts> over the orbit, so an SCF energy error
    eps at the images moves ln kappa by up to beta * eps. The accuracy whose
    energy threshold gives beta * eps = kappa_tol is returned.
    """
    if not kappa_tol > 0.0 or not beta > 0.0:
        raise ValueError("kappa_tol and beta must be positive")
    return float(kappa_tol) / (float(beta) * TBLITE_ENERGY_CONVERGENCE)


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
                calc = Calculator(
                    "GFN2-xTB", self.numbers, frame, charge=0.0, uhf=self.uhf
                )
                calc.set("accuracy", self.accuracy)
                # Fortran buffers the SCF table past the dup2 window above.
                calc.set("verbosity", 0)
                result = calc.singlepoint()
                energy[i] = float(result.get("energy"))
                if deriv >= 1:
                    grad[i] = np.asarray(
                        result.get("gradient"), dtype=np.float64
                    ).reshape(-1)
        finally:
            os.dup2(saved, 1)
            os.close(saved)
            os.close(null)
        if deriv < 1:
            return energy, None, None
        return energy, grad, None


_WORKER = None


def _pool_init(symbols, uhf, accuracy):
    global _WORKER
    _WORKER = GFN2(symbols, uhf=uhf, accuracy=accuracy)


def _pool_eval(frames):
    return _WORKER.raw(frames, 1)[:2]


class GFN2Pool:
    """``GFN2.raw`` spread over worker processes, one thread each.

    Frames are independent single points, so the result is the serial
    result in the same order. Workers are spawned, not forked: a forked
    tblite runtime waits on the parent's OpenMP lock. Used for reference
    and probe batches; the timed searches call ``GFN2.raw`` in one process.
    """

    def __init__(self, symbols, uhf=0, accuracy=1.0, workers=None):
        import multiprocessing as mp

        self.symbols = list(symbols)
        self.masses = GFN2(self.symbols).masses
        self.accuracy = float(accuracy)
        self.workers = int(workers or len(os.sched_getaffinity(0)))
        self.calls = 0
        ctx = mp.get_context("spawn")
        self._pool = ctx.Pool(
            self.workers,
            initializer=_pool_init,
            initargs=(self.symbols, int(uhf), self.accuracy),
        )

    def raw(self, x, deriv):
        x = np.asarray(x, dtype=np.float64).reshape(-1, len(self.symbols) * 3)
        n = x.shape[0]
        self.calls += n
        # multiprocessing.Pool.map's default split: four chunks per worker.
        size = max(1, -(-n // (4 * self.workers)))
        chunks = [x[i : i + size] for i in range(0, n, size)]
        out = self._pool.map(_pool_eval, chunks)
        energy = np.concatenate([o[0] for o in out])
        grad = np.concatenate([o[1] for o in out])
        if deriv < 1:
            return energy, None, None
        return energy, grad, None

    def close(self):
        self._pool.close()
        self._pool.join()
