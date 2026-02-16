"""ASV benchmarks for GPR dimer saddle-point search (CuH2 system).

Exercises the full GPR pipeline: covariance matrix construction, Cholesky
decomposition, hyperparameter optimization (SCG/ADAM), and GP prediction
through the AtomicDimer search on a 218-atom CuH2 system with the pypotlib
EAM potential.

Also includes standalone GP training benchmarks parametrized over the number
of observations to reveal the O(N^3) covariance-matrix scaling bottleneck.
"""

from pathlib import Path

import numpy as np

import gpr_optim


# ---------------------------------------------------------------------------
# Shared helpers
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


def _make_atoms_config():
    """Build the 218-atom CuH2 AtomsConfiguration from input files."""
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


def _make_potential(conf, N_atoms):
    """Create the CuH2 ASE potential callback."""
    from ase import Atoms
    from pypotlib import cpot
    from pypotlib.ase_adapters import PyPotLibCalc

    symbols = ["Cu"] * (N_atoms - 2) + ["H", "H"]
    cell = [15.3456, 21.702, 100.0]
    ase_atoms = Atoms(
        symbols=symbols,
        positions=conf[:, :3],
        cell=cell,
        pbc=True,
    )
    ase_atoms.calc = PyPotLibCalc(cpot.CuH2Pot())
    return gpr_optim.ase_potential(ase_atoms)


def _base_params():
    """Return parameter dict matching input/input.dat."""
    params = gpr_optim.default_parameters()
    params.update(
        {
            "dimer_sep": 0.01,
            "T_dimer": 0.01,
            "method_rot": "LBFGS_alg",
            "method_trans": "LBFGS_alg",
            "param_trans": np.array([0.1, 0.1]),
            "T_anglerot_init": 0.0873,
            "num_iter_initrot": 6,
            "T_anglerot_gp": 0.01,
            "num_iter_rot_gp": 10,
            "divisor_T_dimer_gp": 10,
            "disp_max": 0.5,
            "ratio_at_limit": 2.0 / 3.0,
            "num_bigiter": 300,
            "num_iter": 1000,
            "islarge_num_iter": 1,
            "actdist_fro": 5,
            "cell_dimensions": np.array([15.3456, 0, 0, 0, 21.702, 0, 0, 0, 100.0]),
            "gp_sigma2": 1e-8,
            "sigma2": 1e-8,
            "prior_nu": 20,
            "prior_s2": 1,
            "start_prune_at": 8,
            "nprune_vals": 3,
            "prune_threshold": 0.3,
            "max_iter": 400,
            "tolerance_func": 1e-4,
            "tolerance_sol": 1e-4,
            "lambda_limit": 1e20,
            "lambda": 10.0,
            "report_level": 0,
        }
    )
    return params


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


class TimeDimerSearch:
    """Full GPR dimer saddle-point search on CuH2 (218 atoms, 2 moving).

    Exercises the complete pipeline: covariance matrix construction,
    Cholesky decomposition, SCG hyperparameter optimization, and GP
    prediction.  Uses dist_sp=0.02 (close to saddle point, ~7 force
    calls, 2 outer iterations) for a fast but representative benchmark.
    """

    timeout = 120

    def setup(self):
        self.cfg, self.atom_types, self.N_atoms, self.conf = _make_atoms_config()
        self.pot_fn = _make_potential(self.conf, self.N_atoms)

        orients = _read_data_file(INPUT_DIR / "orients_CuH2.dat")
        self.orient_init = orients["orient_init"]
        orient_start = orients["orient_start"]

        displaced = _read_data_file(INPUT_DIR / "displacedH2.dat")
        R_sp = displaced["R_sp"]

        self.R_init = R_sp + 0.02 * orient_start
        self.params = _base_params()

    def time_search(self):
        cfg, atom_types = _make_atoms_config()[:2]
        gpr_optim.initialize_atoms_config(
            cfg, atom_types, self.R_init, actdist_fro=5.0, n_atom_types=2
        )

        init_obs = gpr_optim.Observation()
        init_obs.clear()

        mid_obs = gpr_optim.Observation()
        mid_obs.R = self.R_init.copy()

        gpr_optim.run_dimer(
            self.params,
            init_obs,
            mid_obs,
            self.orient_init,
            cfg,
            self.pot_fn,
        )


class TimeDimerSearchADAM:
    """GPR dimer search using ADAM optimizer instead of SCG.

    Same CuH2 system but with ADAM hyperparameter optimization to compare
    optimizer performance.
    """

    timeout = 300

    def setup(self):
        self.cfg, self.atom_types, self.N_atoms, self.conf = _make_atoms_config()
        self.pot_fn = _make_potential(self.conf, self.N_atoms)

        orients = _read_data_file(INPUT_DIR / "orients_CuH2.dat")
        self.orient_init = orients["orient_init"]
        orient_start = orients["orient_start"]

        displaced = _read_data_file(INPUT_DIR / "displacedH2.dat")
        R_sp = displaced["R_sp"]

        self.R_init = R_sp + 0.02 * orient_start
        self.params = _base_params()
        self.params["optimization_alg"] = "ADAM_opt"

    def time_search_adam(self):
        cfg, atom_types = _make_atoms_config()[:2]
        gpr_optim.initialize_atoms_config(
            cfg, atom_types, self.R_init, actdist_fro=5.0, n_atom_types=2
        )

        init_obs = gpr_optim.Observation()
        init_obs.clear()

        mid_obs = gpr_optim.Observation()
        mid_obs.R = self.R_init.copy()

        gpr_optim.run_dimer(
            self.params,
            init_obs,
            mid_obs,
            self.orient_init,
            cfg,
            self.pot_fn,
        )


class PeakRSSMemory:
    """Track peak memory usage of a full dimer search."""

    timeout = 120

    def setup(self):
        self.cfg, self.atom_types, self.N_atoms, self.conf = _make_atoms_config()
        self.pot_fn = _make_potential(self.conf, self.N_atoms)

        orients = _read_data_file(INPUT_DIR / "orients_CuH2.dat")
        self.orient_init = orients["orient_init"]
        orient_start = orients["orient_start"]

        displaced = _read_data_file(INPUT_DIR / "displacedH2.dat")
        R_sp = displaced["R_sp"]

        self.R_init = R_sp + 0.02 * orient_start
        self.params = _base_params()

    def peakmem_dimer_search(self):
        cfg, atom_types = _make_atoms_config()[:2]
        gpr_optim.initialize_atoms_config(
            cfg, atom_types, self.R_init, actdist_fro=5.0, n_atom_types=2
        )

        init_obs = gpr_optim.Observation()
        init_obs.clear()

        mid_obs = gpr_optim.Observation()
        mid_obs.R = self.R_init.copy()

        gpr_optim.run_dimer(
            self.params,
            init_obs,
            mid_obs,
            self.orient_init,
            cfg,
            self.pot_fn,
        )


# ---------------------------------------------------------------------------
# Standalone GP training benchmarks
# ---------------------------------------------------------------------------


def _generate_md_frames(atoms, n_frames, temperature=1500, timestep=1.0, seed=42):
    """Run short Langevin MD on *atoms* and collect frames.

    Only moves non-frozen atoms.  Returns arrays suitable for GP training:
    R (n_frames, D), E (n_frames, 1), G (n_frames, D) where D = 3*n_moving.
    """
    from ase.md.langevin import Langevin
    from ase import units
    from ase.constraints import FixAtoms
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    rng = np.random.default_rng(seed)

    # Identify moving atoms (last 2 = H)
    frozen_mask = np.array(atoms.get_tags(), dtype=bool)
    moving_idx = np.where(~frozen_mask)[0]

    # Fix Cu atoms
    atoms.set_constraint(FixAtoms(indices=np.where(frozen_mask)[0].tolist()))

    # Initialize velocities
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature, rng=rng)

    # Collect reference energy for relative energies
    E_ref = atoms.get_potential_energy()

    dyn = Langevin(
        atoms,
        timestep=timestep * units.fs,
        temperature_K=temperature,
        friction=0.01,
        rng=rng,
    )

    Rs, Es, Gs = [], [], []
    interval = 20  # collect every 20 steps for decorrelation
    total_steps = n_frames * interval

    step = [0]

    def _collect():
        step[0] += 1
        if step[0] % interval != 0 or len(Rs) >= n_frames:
            return
        pos = atoms.get_positions()[moving_idx].flatten()
        e = atoms.get_potential_energy() - E_ref
        f = atoms.get_forces()[moving_idx].flatten()
        Rs.append(pos)
        Es.append(e)
        Gs.append(-f)  # gradient = -force

    dyn.attach(_collect)
    dyn.run(total_steps)

    return (
        np.array(Rs[:n_frames]),
        np.array(Es[:n_frames]).reshape(-1, 1),
        np.array(Gs[:n_frames]),
    )


class TimeGPTraining:
    """Standalone GP training on CuH2 observations (2 moving H, D=6).

    Parametrized over the number of observations to reveal the O(N^3)
    covariance matrix scaling.  Covariance matrix size is (7*n_obs)^2
    for joint energy+force with D=6:
      n_obs=5 -> 35x35,  n_obs=10 -> 70x70,
      n_obs=20 -> 140x140,  n_obs=40 -> 280x280.
    """

    params = [5, 10, 20, 40]
    param_names = ["n_obs"]
    timeout = 300

    def setup(self, n_obs):
        from ase import Atoms
        from pypotlib import cpot
        from pypotlib.ase_adapters import PyPotLibCalc

        cfg_data, atom_types, N_atoms, conf = _make_atoms_config()

        # Build ASE Atoms for MD
        symbols = ["Cu"] * (N_atoms - 2) + ["H", "H"]
        cell = [15.3456, 21.702, 100.0]
        atoms = Atoms(
            symbols=symbols,
            positions=conf[:, :3],
            cell=cell,
            pbc=True,
        )
        atoms.calc = PyPotLibCalc(cpot.CuH2Pot())

        # Tag frozen atoms (Cu = frozen, H = moving)
        tags = conf[:, 3].astype(int).tolist()
        atoms.set_tags(tags)

        # Generate MD frames
        R, E, G = _generate_md_frames(atoms, n_obs)

        self.obs = gpr_optim.Observation()
        self.obs.R = R
        self.obs.E = E
        self.obs.G = G

        # Build atoms config for GP
        self.cfg = cfg_data
        gpr_optim.initialize_atoms_config(
            self.cfg,
            atom_types,
            R[:1],  # R_init from first frame
            actdist_fro=5.0,
            n_atom_types=2,
        )

        self.gpr_params = gpr_optim.default_gpr_parameters()
        self.gpr_params.update(
            {
                "cell_dimensions": np.array([15.3456, 0, 0, 0, 21.702, 0, 0, 0, 100.0]),
                "gp_sigma2": 1e-8,
                "sigma2": 1e-8,
                "prior_nu": 20,
                "prior_s2": 1,
                "actdist_fro": 5,
            }
        )

    def time_gp_train(self, n_obs):
        gp = gpr_optim.GaussianProcessRegression()
        gp.initialize(self.gpr_params, self.cfg)
        gp.set_hyperparameters(self.obs, self.cfg)
        gp.optimize(self.obs)
