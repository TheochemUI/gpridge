# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Layered-chain configuration for the GP surrogate.

``Surrogate`` is an immutable fluent builder describing which arm of the
layered chain (MAP / +PSIS-Laplace / +INLA-Delta / +RFF) the underlying
GP uses. Compose it with ``.delta()``, ``.rff(D)``, ``.psis()`` and
``.with_hyperparameter_mode('inla')``. Pass the result to
:class:`~gpr_optim.gp.GaussianProcess` as ``surrogate=``.

Example::

    Surrogate.map()
    Surrogate.map().hssvd()
    Surrogate.laplace_slice()
    Surrogate.laplace_slice().delta()
    Surrogate.laplace_slice().delta().rff(512)
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Surrogate:
    """Immutable, hashable layered-chain config.

    Build one with :meth:`map` or :meth:`laplace_slice` and refine it with
    the chain modifiers, each of which returns a new object. The fields
    below are the stored settings.
    """

    uncertainty_mode: str = "map"
    """Posterior arm, one of ``"map"``, ``"bma"``, ``"laplace"``,
    ``"laplace-slice"``, ``"eb"`` or ``"svgd"``. The factories set it."""
    use_psis_laplace: bool = False
    """Apply Pareto-smoothed importance sampling to the Laplace slice."""
    use_psis_deterministic: bool = True
    """Use the deterministic grid for the PSIS draw."""
    use_delta_method: bool = False
    """Add the alpha-K Hessian Laplace variance correction."""
    delta_uh_min_diag: float = 1e-6
    """Conditioning gate of the delta correction. The correction is switched
    off when ``min(diag(U_H))`` falls below this value. Zero or negative
    disables the gate. The default matches the C++ side."""
    delta_max_ratio: float = 100.0
    """Cap of the per-query delta variance as a multiple of the signal
    variance. Zero or negative disables the cap. The default matches the
    C++ side."""
    rff_features: int = 0
    """Number of random Fourier features. 0 keeps the exact kernel and -1
    selects the count against held-out data (``"auto"``)."""
    rff_force_tol_fraction: float = 0.0
    """Share of the force tolerance that the automatic selection may spend.
    0 derives the share from the gradient noise. Used only when
    ``rff_features`` is -1."""
    hyperparameter_mode: str = "scg"
    """Hyperparameter optimiser, ``"scg"`` (scaled conjugate gradient) or
    ``"inla"``."""
    use_hssvd_backend: bool = False
    """Use the HS-SVD stable-basis solver path."""
    disable_output_normalization: bool = False
    """Skip the output normalisation of the training energies."""

    # ---- Factory entrypoints -------------------------------------------

    @classmethod
    def map(cls) -> "Surrogate":
        """Maximum a posteriori fit, the default surrogate."""
        return cls(uncertainty_mode="map")

    @classmethod
    def laplace_slice(cls, *, deterministic: bool = True) -> "Surrogate":
        """Laplace-slice posterior with PSIS smoothing enabled.

        ``deterministic`` selects the deterministic PSIS grid.
        """
        return cls(
            uncertainty_mode="laplace-slice",
            use_psis_laplace=True,
            use_psis_deterministic=bool(deterministic),
        )

    # ---- Chain modifiers ----------------------------------------------

    def delta(
        self,
        *,
        uh_min_diag: float | None = None,
        max_ratio: float | None = None,
    ) -> "Surrogate":
        """Enable the alpha-K Hessian Laplace variance correction.

        ``uh_min_diag`` and ``max_ratio`` set the conditioning gate
        and per-query magnitude cap on the correction; defaults match
        the C++ defaults (1e-6, 100.0). Pass <= 0 to disable each
        guard. The defaults are usually sufficient; tighten them
        (e.g. uh_min_diag=1e-4) on small-N NEB chains where the
        Hessian is very poorly conditioned.
        """
        if self.uncertainty_mode != "laplace-slice":
            raise ValueError("delta() requires Surrogate.laplace_slice() base")
        kwargs = {"use_delta_method": True}
        if uh_min_diag is not None:
            kwargs["delta_uh_min_diag"] = float(uh_min_diag)
        if max_ratio is not None:
            kwargs["delta_max_ratio"] = float(max_ratio)
        return replace(self, **kwargs)

    def psis(self, *, deterministic: bool = True) -> "Surrogate":
        """Enable PSIS on the Laplace slice; needs a ``laplace_slice`` base.

        Raises ``ValueError`` on any other base.
        """
        if self.uncertainty_mode != "laplace-slice":
            raise ValueError("psis() requires Surrogate.laplace_slice() base")
        return replace(
            self, use_psis_laplace=True, use_psis_deterministic=bool(deterministic)
        )

    def rff(
        self, n_features: int | str, force_tol_fraction: float = 0.0
    ) -> "Surrogate":
        """Fix the feature count, or pass ``"auto"`` to select it.

        ``"auto"`` (stored as -1) doubles the count until the held-out
        random-feature posterior matches the exact GP. A positive count
        still requires a Laplace-slice surrogate. ``force_tol_fraction``
        is the share of the 0.0514221 eV/Å force tolerance the automatic
        rule may spend; 0 derives that share from the gradient noise.

        Raises ``ValueError`` for a negative count, a string other than
        ``"auto"``, a positive count on a base other than
        ``laplace_slice``, or a fraction outside [0, 1).
        """
        if isinstance(n_features, bool):
            raise ValueError(
                "rff features must be a non-negative int or 'auto'"
            )
        automatic = n_features == "auto"
        if not automatic and isinstance(n_features, str):
            raise ValueError(
                "rff features must be a non-negative int or 'auto'"
            )
        count = -1 if automatic else int(n_features)
        if not automatic and count < 0:
            raise ValueError(f"rff features must be >= 0, got {count}")
        if count > 0 and self.uncertainty_mode != "laplace-slice":
            raise ValueError("rff() requires Surrogate.laplace_slice() base")
        fraction = float(force_tol_fraction)
        if not 0.0 <= fraction < 1.0:
            raise ValueError(
                "rff_force_tol_fraction must be in [0, 1), "
                f"got {force_tol_fraction}"
            )
        return replace(
            self, rff_features=count, rff_force_tol_fraction=fraction
        )

    def with_hyperparameter_mode(self, mode: str) -> "Surrogate":
        """Select the hyperparameter optimiser, ``"scg"`` or ``"inla"``.

        Raises ``ValueError`` for any other name.
        """
        if mode not in ("scg", "inla"):
            raise ValueError(f"unknown hyperparameter_mode {mode!r}")
        return replace(self, hyperparameter_mode=mode)

    def hssvd(self, *, no_output_norm: bool = True) -> "Surrogate":
        """Enable the HS-SVD stable-basis solver path."""
        return replace(
            self,
            use_hssvd_backend=True,
            disable_output_normalization=bool(no_output_norm),
        )

    # ---- Introspection -------------------------------------------------

    @property
    def label(self) -> str:
        """Short name of the chain, such as ``"lapslice+psis+delta"``."""
        if self.uncertainty_mode == "map":
            parts = ["map"]
            if self.rff_features < 0:
                parts.append("rffauto")
            if self.use_hssvd_backend:
                parts.append("hssvd")
            if self.disable_output_normalization:
                parts.append("nonorm")
            return "+".join(parts)
        if self.uncertainty_mode == "laplace-slice":
            parts = ["lapslice"]
            if self.use_psis_laplace:
                parts.append("psis")
            if self.use_delta_method:
                parts.append("delta")
            if self.rff_features < 0:
                parts.append("rffauto")
            elif self.rff_features:
                parts.append(f"rff{self.rff_features}")
            if self.use_hssvd_backend:
                parts.append("hssvd")
            if self.disable_output_normalization:
                parts.append("nonorm")
            return "+".join(parts)
        label = self.uncertainty_mode
        if self.rff_features < 0:
            label += "+rffauto"
        if self.use_hssvd_backend:
            label += "+hssvd"
            if self.disable_output_normalization:
                label += "+nonorm"
        return label

    def __repr__(self) -> str:
        return f"Surrogate({self.label!r})"

    # ---- Internal: project onto bound C++ enums -----------------------

    def _apply_to_neb_config(self, cfg) -> None:
        """Populate a ``gpr_optim._core.GPNEBConfig`` instance."""
        umode_map, hopt_map = self._enum_tables()
        cfg.uncertainty_mode = umode_map[self.uncertainty_mode]
        cfg.use_psis_laplace = self.use_psis_laplace
        cfg.use_psis_deterministic = self.use_psis_deterministic
        cfg.use_delta_method = self.use_delta_method
        cfg.rff_features = self.rff_features
        cfg.rff_force_tol_fraction = self.rff_force_tol_fraction
        # These fields ship with the in-tree _core module; a missing
        # attribute means a stale compiled extension whose silent
        # acceptance would drop the requested solver configuration.
        cfg.use_hssvd_solver = self.use_hssvd_backend
        cfg.disable_output_normalization = self.disable_output_normalization
        cfg.hyperparameter_mode = hopt_map[self.hyperparameter_mode]

    def _apply_to_gpr_model(self, gp) -> None:
        """Apply the layered chain to a fresh GaussianProcessRegression."""
        umode_map, hopt_map = self._enum_tables()
        gp.set_uncertainty_mode(umode_map[self.uncertainty_mode])
        gp.set_use_psis_laplace(self.use_psis_laplace)
        gp.set_use_psis_deterministic_grid(self.use_psis_deterministic)
        gp.set_use_delta_method(self.use_delta_method)
        # DELTA robustness knobs only carry meaning when DELTA itself
        # is enabled. The setters ship with the in-tree _core module;
        # a stale compiled extension raises AttributeError here rather
        # than silently dropping the guard configuration.
        if self.use_delta_method:
            gp.set_delta_uh_min_diag(self.delta_uh_min_diag)
            gp.set_delta_max_ratio(self.delta_max_ratio)
        if self.rff_features < 0:
            gp.enable_rff_feature_selection(self.rff_force_tol_fraction)
        else:
            gp.set_rff_features_requested(self.rff_features)
        gp.set_hssvd_backend(self.use_hssvd_backend)
        gp.set_disable_output_normalization(self.disable_output_normalization)
        gp.set_hyperparameter_optimization_mode(hopt_map[self.hyperparameter_mode])

    @staticmethod
    def _enum_tables():
        from gpr_optim._core import (
            HyperparameterOptimizationMode,
            UncertaintyMode,
        )

        return (
            {
                "map": UncertaintyMode.MAP,
                "bma": UncertaintyMode.BMA,
                "laplace": UncertaintyMode.LAPLACE,
                "laplace-slice": UncertaintyMode.LAPLACE_SLICE,
                "eb": UncertaintyMode.EB,
                "svgd": UncertaintyMode.SVGD,
            },
            {
                "scg": HyperparameterOptimizationMode.SCG,
                "inla": HyperparameterOptimizationMode.INLA,
            },
        )
