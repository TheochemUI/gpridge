"""ASV benchmarks for HPC scaling optimizations.

Exercises the thread-parallel paths added in feat/hpcTweaks:
- trace_cholesky_solve vs trace_product performance
- SexpatCF gradient kernel OpenMP scaling
- ARDGridSearch OpenMP scaling
- BayesianModelAveraging OpenMP scaling

All benchmarks are parametrized over thread count to verify scaling behavior.
"""

import os
from pathlib import Path

import numpy as np

import gpr_optim


# ---------------------------------------------------------------------------
# Thread control helpers
# ---------------------------------------------------------------------------


def _set_threads(n_threads):
    """Set OpenMP thread count for this process."""
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    # Also set for Eigen's internal parallelism
    os.environ["EIGEN_NUM_THREADS"] = str(n_threads)


# ---------------------------------------------------------------------------
# Shared data generation
# ---------------------------------------------------------------------------

INPUT_DIR = Path(__file__).resolve().parent.parent / "input"


def _read_data_file(path):
    """Parse a gpr_optim data file (name rows cols values...)."""
    with open(path) as f:
        content = f.read()
    lines = [line.split("%")[0].strip() for line in content.split("\n")]
    tokens = " ".join(lines).split()
    result, i = {}, 0
    while i < len(tokens):
        name = tokens[i]
        try:
            rows, cols = int(tokens[i + 1]), int(tokens[i + 2])
        except (IndexError, ValueError):
            i += 1
            continue
        i += 3
        data = []
        while len(data) < rows * cols and i < len(tokens):
            try:
                data.append(float(tokens[i]))
                i += 1
            except ValueError:
                break
        result[name] = np.array(data).reshape(rows, cols)
    return result


def _make_cuh2_config():
    """Build CuH2 configuration for benchmarks."""
    conf = _read_data_file(INPUT_DIR / "CuH2-init_PES_point.dat")["conf"]
    N_atoms = conf.shape[0]

    cfg = gpr_optim.AtomsConfiguration()
    cfg.positions = conf[:, :3].flatten().reshape(1, -1)
    cfg.is_frozen = conf[:, 3].astype(np.uint8).reshape(1, -1)
    cfg.id = conf[:, 4].astype(np.uint32).reshape(1, -1)

    atnrs = np.full((1, N_atoms), 29, dtype=np.int32)
    atnrs[0, -2:] = 1
    cfg.atomic_nrs = atnrs

    atom_types = np.ones(N_atoms, dtype=np.uint32)
    atom_types[-2:] = 0

    return cfg, atom_types, N_atoms, conf


def _generate_synthetic_obs(n_obs, n_dims=6, seed=42):
    """Generate synthetic GP observations for benchmarking.

    Returns (R, E, G) arrays suitable for GP training without needing
    an actual potential.
    """
    rng = np.random.default_rng(seed)

    # Random positions
    R = rng.standard_normal((n_obs, n_dims))

    # Synthetic energies (quadratic bowl + noise)
    E = 0.5 * np.sum(R**2, axis=1, keepdims=True) + 0.01 * rng.standard_normal(
        (n_obs, 1)
    )

    # Synthetic gradients (gradient of quadratic + noise)
    G = R + 0.01 * rng.standard_normal((n_obs, n_dims))

    return R, E, G


# ---------------------------------------------------------------------------
# Benchmarks: Gradient computation scaling
# ---------------------------------------------------------------------------


class TimeGradientComputation:
    """Benchmark gradient computation with different thread counts.

    The gradient computation includes:
    - Covariance matrix derivative assembly (SexpatCF)
    - trace_cholesky_solve for each hyperparameter

    Parametrized by (n_obs, n_threads) to measure both scaling dimensions.
    """

    params = ([10, 20, 40], [1, 2, 4, 8])
    param_names = ["n_obs", "n_threads"]
    timeout = 300

    def setup(self, n_obs, n_threads):
        _set_threads(n_threads)

        cfg, atom_types, N_atoms, conf = _make_cuh2_config()
        R, E, G = _generate_synthetic_obs(n_obs, n_dims=6)

        self.obs = gpr_optim.Observation()
        self.obs.R = R
        self.obs.E = E
        self.obs.G = G

        self.cfg = cfg
        gpr_optim.initialize_atoms_config(
            self.cfg,
            atom_types,
            R[:1],
            actdist_fro=5.0,
            n_atom_types=2,
        )

        self.gpr_params = gpr_optim.default_gpr_parameters()
        self.gpr_params.update(
            {
                "cell_dimensions": np.array(
                    [15.3456, 0, 0, 0, 21.702, 0, 0, 0, 100.0]
                ),
                "gp_sigma2": 1e-8,
                "sigma2": 1e-8,
                "actdist_fro": 5,
            }
        )

        # Pre-initialize GP to isolate gradient timing
        self.gp = gpr_optim.GaussianProcessRegression()
        self.gp.initialize(self.gpr_params, self.cfg)
        self.gp.set_hyperparameters(self.obs, self.cfg)

    def time_gradient(self, n_obs, n_threads):
        """Time a single gradient evaluation."""
        _set_threads(n_threads)
        # Trigger gradient computation via optimize with max_iter=1
        self.gp.optimize(self.obs, max_iter=1)


class TimeARDGridSearch:
    """Benchmark ARD grid search with different thread counts.

    ARDGridSearch evaluates n_ls_per_dim * n_noise independent kernel
    configurations. With OpenMP, these parallelize across threads.
    """

    params = ([1, 2, 4, 8],)
    param_names = ["n_threads"]
    timeout = 120

    def setup(self, n_threads):
        _set_threads(n_threads)

        # Generate synthetic data for grid search
        n_obs = 20
        R, E, G = _generate_synthetic_obs(n_obs, n_dims=6)

        # Flatten to joint y vector (energy + gradients)
        self.y = np.concatenate([E.flatten(), G.flatten()])

        # Simple RBF kernel builder for benchmarking
        def kernel_builder(lengthscales, noise):
            ls = np.array(lengthscales)
            n = len(self.y)
            # Simple isotropic RBF for benchmark purposes
            K = np.eye(n) * (1.0 + noise)
            return K

        self.kernel_builder = kernel_builder

    def time_grid_search(self, n_threads):
        """Time a 5x5 grid search."""
        _set_threads(n_threads)
        searcher = gpr_optim.ARDGridSearch(
            n_ls_per_dim=5,
            n_noise=5,
            n_refine=0,
            log_ls_min=-1,
            log_ls_max=1,
            log_noise_min=-8,
            log_noise_max=-4,
        )
        searcher.searchGP(self.y, self.kernel_builder, n_pairtypes=1)


class TimeBMAFit:
    """Benchmark Bayesian Model Averaging fit with different thread counts.

    BMA evaluates grid_params.size() independent model fits, which
    parallelize with OpenMP.
    """

    params = ([1, 2, 4, 8],)
    param_names = ["n_threads"]
    timeout = 120

    def setup(self, n_threads):
        _set_threads(n_threads)

        n_obs = 20
        R, E, G = _generate_synthetic_obs(n_obs, n_dims=6)
        self.y = np.concatenate([E.flatten(), G.flatten()])

        # Kernel builder returning (K_XX, K_cross, k_diag) tuple
        def kernel_builder(ls, noise):
            n = len(self.y)
            K_XX = np.eye(n) * (1.0 + noise)
            K_cross = np.eye(n) * 0.5
            k_diag = np.ones(n)
            return K_XX, K_cross, k_diag

        self.kernel_builder = kernel_builder

        self.bma = gpr_optim.BayesianModelAveraging()
        self.bma.setGrid(
            log_ls_min=-1,
            log_ls_max=1,
            n_ls=5,
            log_noise_min=-8,
            log_noise_max=-4,
            n_noise=5,
        )

    def time_bma_fit(self, n_threads):
        """Time BMA fit over 5x5=25 model configurations."""
        _set_threads(n_threads)
        self.bma.fit(self.y, self.kernel_builder, use_tp=False)


# ---------------------------------------------------------------------------
# Track benchmarks for regression detection
# ---------------------------------------------------------------------------


class TrackGradientScaling:
    """Track parallel efficiency of gradient computation.

    Reports speedup ratio (time_1thread / time_Nthreads) to detect
    scaling regressions.
    """

    params = ([2, 4, 8],)
    param_names = ["n_threads"]
    timeout = 300

    def setup(self, n_threads):
        cfg, atom_types, N_atoms, conf = _make_cuh2_config()
        R, E, G = _generate_synthetic_obs(20, n_dims=6)

        self.obs = gpr_optim.Observation()
        self.obs.R = R
        self.obs.E = E
        self.obs.G = G

        self.cfg = cfg
        gpr_optim.initialize_atoms_config(
            self.cfg, atom_types, R[:1], actdist_fro=5.0, n_atom_types=2
        )

        self.gpr_params = gpr_optim.default_gpr_parameters()
        self.gpr_params.update(
            {
                "cell_dimensions": np.array(
                    [15.3456, 0, 0, 0, 21.702, 0, 0, 0, 100.0]
                ),
                "gp_sigma2": 1e-8,
                "sigma2": 1e-8,
                "actdist_fro": 5,
            }
        )

    def _time_gradient(self, n_threads):
        """Helper to time gradient with given thread count."""
        import time

        _set_threads(n_threads)
        gp = gpr_optim.GaussianProcessRegression()
        gp.initialize(self.gpr_params, self.cfg)
        gp.set_hyperparameters(self.obs, self.cfg)

        start = time.perf_counter()
        gp.optimize(self.obs, max_iter=5)
        return time.perf_counter() - start

    def track_speedup(self, n_threads):
        """Track speedup ratio vs single-threaded baseline."""
        t1 = self._time_gradient(1)
        tn = self._time_gradient(n_threads)
        return t1 / tn if tn > 0 else 0.0

    track_speedup.unit = "x speedup"


# ---------------------------------------------------------------------------
# Benchmarks: Distance computation
# ---------------------------------------------------------------------------


class TimeDistanceComputation:
    """Benchmark distance computation for cache locality analysis.

    The distance computation iterates over atom pairs (j, i) and observation
    pairs (n, m). This benchmark measures whether Hilbert-ordered atom
    iteration improves cache hit rates.
    """

    params = ([10, 20, 40, 80], [6, 12, 24])
    param_names = ["n_obs", "n_atoms"]
    timeout = 120

    def setup(self, n_obs, n_atoms):
        import numpy as np

        rng = np.random.default_rng(42)

        # Generate random atom positions (n_obs configurations, each with n_atoms)
        self.R = rng.standard_normal((n_obs, n_atoms * 3))

        # Build minimal conf_info
        self.cfg = gpr_optim.AtomsConfiguration()
        self.cfg.positions = self.R[0:1]
        self.cfg.is_frozen = np.zeros((1, n_atoms), dtype=np.uint8)
        self.cfg.id = np.arange(n_atoms, dtype=np.uint32).reshape(1, -1)
        self.cfg.atomic_nrs = np.ones((1, n_atoms), dtype=np.int32)

        # All atoms moving, single type
        atom_types = np.zeros(n_atoms, dtype=np.uint32)
        gpr_optim.initialize_atoms_config(
            self.cfg, atom_types, self.R[:1], actdist_fro=5.0, n_atom_types=1
        )

        self.lengthscale = np.array([1.0])
        self.n_obs = n_obs

    def time_dist_at(self, n_obs, n_atoms):
        """Time dist_at computation."""
        dist = gpr_optim.Distance()
        result = np.zeros((self.n_obs, self.n_obs))
        dist.dist_at(self.R, self.R, self.cfg, self.lengthscale, result)


class TrackDistanceScaling:
    """Track how distance computation scales with problem size.

    Reports time per observation pair to detect scaling regressions.
    """

    params = ([20, 40, 80],)
    param_names = ["n_obs"]
    timeout = 120

    def setup(self, n_obs):
        import numpy as np

        rng = np.random.default_rng(42)
        n_atoms = 12  # Fixed atom count

        self.R = rng.standard_normal((n_obs, n_atoms * 3))

        self.cfg = gpr_optim.AtomsConfiguration()
        self.cfg.positions = self.R[0:1]
        self.cfg.is_frozen = np.zeros((1, n_atoms), dtype=np.uint8)
        self.cfg.id = np.arange(n_atoms, dtype=np.uint32).reshape(1, -1)
        self.cfg.atomic_nrs = np.ones((1, n_atoms), dtype=np.int32)

        atom_types = np.zeros(n_atoms, dtype=np.uint32)
        gpr_optim.initialize_atoms_config(
            self.cfg, atom_types, self.R[:1], actdist_fro=5.0, n_atom_types=1
        )

        self.lengthscale = np.array([1.0])
        self.n_obs = n_obs

    def track_time_per_pair(self, n_obs):
        """Track time per observation pair (n^2 scaling check)."""
        import time

        dist = gpr_optim.Distance()
        result = np.zeros((self.n_obs, self.n_obs))

        start = time.perf_counter()
        dist.dist_at(self.R, self.R, self.cfg, self.lengthscale, result)
        elapsed = time.perf_counter() - start

        n_pairs = self.n_obs * self.n_obs
        return elapsed / n_pairs * 1e6  # microseconds per pair

    track_time_per_pair.unit = "us/pair"
