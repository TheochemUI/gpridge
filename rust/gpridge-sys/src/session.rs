// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

//! Owning runtime session for the gpridge curvature engine (`rgpot_engine_*` ABI).
//!
//! Loads `libgpr_engine.so` directly (or resolves it alongside `libgpridge.so`)
//! and drives the saddle-quadratic residual Gaussian process, phase/hint
//! transitions, checked Hessian / Hessian-action / prediction-support queries,
//! and operation accounting through the generic engine C ABI.

use std::ffi::{c_char, c_int, c_long, c_void};
use std::fmt;
use std::path::Path;
use std::ptr::NonNull;

use libloading::{Library, Symbol};

use crate as raw;

/// Where the Hill fluctuation Hessians come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HillPolicy {
    /// The oracle answers second derivatives in the Hill phase.
    True,
    /// The GP mean Hessian plus reference Hessian answers after incorporating
    /// the Hill energies and gradients.
    Gp,
}

/// Evaluation phase of the curvature engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GprPhase {
    Saddle,
    Orbit,
    Hill,
    Surrogate,
}

/// Operation counts reported by the owning gpridge engine session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpStats {
    pub true_energy_calls: u64,
    pub true_gradient_calls: u64,
    pub true_hessian_calls: u64,
    /// Dense posterior Hessian matrices.
    pub gp_hessians: u64,
    /// Energies and gradients answered by the surrogate in `GprPhase::Surrogate`.
    pub gp_predictions: u64,
    pub fits: u64,
    pub observations: u64,
    /// Refits that appended rows at fixed hyperparameters (see
    /// [`GprCurvatureEngineSession::set_training`]); `fits` counts the full ones.
    pub fixed_appends: u64,
}

/// One directional Hessian-vector product with operation accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct HessianAction {
    pub value: Vec<f64>,
    pub ops: u64,
    pub scale: f64,
}

/// Typed errors returned by the gpridge curvature engine session.
#[derive(Debug, Clone, PartialEq)]
pub enum GprEngineError {
    Value(String),
    Runtime(String),
    OutsidePredictionSupport(Vec<f64>),
}

impl fmt::Display for GprEngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Value(msg) | Self::Runtime(msg) => f.write_str(msg),
            Self::OutsidePredictionSupport(point) => {
                write!(
                    f,
                    "gpridge prediction query is outside kernel support: {point:?}"
                )
            }
        }
    }
}

impl std::error::Error for GprEngineError {}

type ModelConfigDefaultsFn = unsafe extern "C" fn() -> raw::gpr_model_config_t;
type EngineAbiVersionFn = unsafe extern "C" fn() -> c_int;
type EngineAbiStampFn = unsafe extern "C" fn() -> raw::RgpotEngineAbiStamp;
type EngineAbiCompatibleFn = unsafe extern "C" fn(*const raw::RgpotEngineAbiStamp) -> c_int;
type EngineCreateFn =
    unsafe extern "C" fn(*const c_void, usize, *mut c_char, usize) -> *mut raw::RgpotEnginePot;
type EngineDestroyFn = unsafe extern "C" fn(*mut raw::RgpotEnginePot);
type EngineSetCallbacksFn =
    unsafe extern "C" fn(*mut raw::RgpotEnginePot, *const raw::RgpotEngineCallbacks) -> c_int;
type EngineModelStateFn =
    unsafe extern "C" fn(*const raw::RgpotEnginePot) -> std::os::raw::c_ulonglong;
type EngineForceBatchFn = unsafe extern "C" fn(
    *mut raw::RgpotEnginePot,
    c_long,
    c_long,
    *const f64,
    *const c_int,
    *mut f64,
    *mut f64,
    *mut f64,
    *const f64,
    raw::rgpot_engine_coord_transform,
    *mut c_void,
) -> c_int;
type EngineHessianCheckedFn = unsafe extern "C" fn(
    *mut raw::RgpotEnginePot,
    c_long,
    *const f64,
    usize,
    *const c_int,
    *mut f64,
    usize,
    *const f64,
) -> c_int;
type EngineHessianActionCheckedFn = unsafe extern "C" fn(
    *mut raw::RgpotEnginePot,
    c_long,
    *const f64,
    usize,
    *const c_int,
    *const f64,
    usize,
    *mut f64,
    usize,
    *const f64,
    *mut std::os::raw::c_ulonglong,
    *mut f64,
) -> c_int;
type EnginePredictionSupportedCheckedFn = unsafe extern "C" fn(
    *mut raw::RgpotEnginePot,
    c_long,
    *const f64,
    usize,
    *const c_int,
    *const f64,
    *mut c_int,
) -> c_int;
type EnginePredictVarianceCheckedFn = unsafe extern "C" fn(
    *mut raw::RgpotEnginePot,
    c_long,
    c_long,
    *const f64,
    usize,
    *const c_int,
    *mut f64,
    usize,
    *mut f64,
    usize,
    *const f64,
) -> c_int;
type EngineGprStatsFn =
    unsafe extern "C" fn(*const raw::RgpotEnginePot, *mut raw::RgpotEngineGprStats) -> c_int;
type EngineLastErrorFn =
    unsafe extern "C" fn(*const raw::RgpotEnginePot, *mut c_char, usize) -> usize;
type EngineHintFn = unsafe extern "C" fn(
    *mut raw::RgpotEnginePot,
    *const c_void,
    usize,
    *mut c_char,
    usize,
) -> c_int;

struct NativeEngineBackend {
    _lib: Library,
    _aux_lib: Option<Library>,
    pot: NonNull<raw::RgpotEnginePot>,
    destroy: EngineDestroyFn,
    model_state: EngineModelStateFn,
    force_batch: EngineForceBatchFn,
    hessian_checked: EngineHessianCheckedFn,
    hessian_action_checked: EngineHessianActionCheckedFn,
    prediction_supported_checked: EnginePredictionSupportedCheckedFn,
    predict_variance_checked: EnginePredictVarianceCheckedFn,
    gpr_stats: EngineGprStatsFn,
    last_error: EngineLastErrorFn,
    hint: EngineHintFn,
}

unsafe impl Send for NativeEngineBackend {}

impl Drop for NativeEngineBackend {
    fn drop(&mut self) {
        unsafe {
            (self.destroy)(self.pot.as_ptr());
        }
    }
}

/// Owning gpridge curvature engine session.
pub struct GprCurvatureEngineSession {
    eng: NativeEngineBackend,
    n_atoms: usize,
    n_dof: usize,
    atomic_nrs: Vec<c_int>,
    policy: HillPolicy,
    phase: GprPhase,
}

unsafe fn sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, GprEngineError> {
    let s: Symbol<T> = unsafe { lib.get(name) }
        .map_err(|e| GprEngineError::Runtime(format!("{}: {e}", String::from_utf8_lossy(name))))?;
    Ok(*s)
}

unsafe fn opt_sym<T: Copy>(lib: &Library, name: &[u8]) -> Option<T> {
    unsafe { lib.get::<T>(name) }.ok().map(|s| *s)
}

fn text_of_c_chars(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .map(|&c| c as u8)
        .take_while(|&b| b != 0)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn mul_extent(n: usize, d: usize) -> Option<usize> {
    n.checked_mul(d)
}

unsafe extern "C" fn dummy_oracle(
    _ctx: *mut c_void,
    _n_atoms: c_long,
    _positions: *const f64,
    _atomic_nrs: *const c_int,
    _forces: *mut f64,
    _energy: *mut f64,
    _box: *const f64,
) -> c_int {
    raw::RGPOT_ENGINE_ERR_UNSUPPORTED as c_int
}

struct NativeEngineInit<'a> {
    n_atoms: usize,
    x_ts: &'a [f64],
    e_ts: f64,
    h_ts: &'a [f64],
    atomic_numbers: Option<&'a [i32]>,
    policy: HillPolicy,
    cfg: &'a raw::gpr_model_config_t,
}

impl GprCurvatureEngineSession {
    /// Open a gpridge curvature engine session from `library_path` (`libgpr_engine.so`
    /// or `libgpridge.so` next to `libgpr_engine.so`) with the saddle quadratic
    /// reference `(x_ts, e_ts, h_ts)`.
    pub fn open(
        library_path: &Path,
        x_ts: &[f64],
        e_ts: f64,
        h_ts: &[f64],
        policy: HillPolicy,
        configure: impl FnOnce(&mut raw::gpr_model_config_t),
    ) -> Result<Self, GprEngineError> {
        Self::open_with_atomic_numbers(library_path, x_ts, e_ts, h_ts, None, policy, configure)
    }

    /// Open a gpridge curvature engine session with optional per-atom atomic numbers
    /// for multi-species Cartesian systems (`x_ts.len() == 3 * atomic_numbers.len()`).
    pub fn open_with_atomic_numbers(
        library_path: &Path,
        x_ts: &[f64],
        e_ts: f64,
        h_ts: &[f64],
        atomic_numbers: Option<&[i32]>,
        policy: HillPolicy,
        configure: impl FnOnce(&mut raw::gpr_model_config_t),
    ) -> Result<Self, GprEngineError> {
        let n_dof = x_ts.len();
        let Some(hessian_len) = mul_extent(n_dof, n_dof) else {
            return Err(GprEngineError::Value(
                "saddle: n_dof must be positive and h_ts n_dof^2".to_string(),
            ));
        };
        if n_dof == 0 || h_ts.len() != hessian_len {
            return Err(GprEngineError::Value(
                "saddle: n_dof must be positive and h_ts n_dof^2".to_string(),
            ));
        }
        if !e_ts.is_finite()
            || x_ts.iter().any(|v| !v.is_finite())
            || h_ts.iter().any(|v| !v.is_finite())
        {
            return Err(GprEngineError::Value(
                "saddle: x_ts, e_ts, and h_ts must be finite".to_string(),
            ));
        }
        // Direct Cartesian systems (`n_dof >= 6` and `n_dof % 3 == 0`) map `n_dof`
        // directly onto `n_dof / 3` atoms. Non-Cartesian or sub-dimer coordinate
        // spaces embed `n_dof` into `ceil(n_dof / 3)` displaced 3-vectors plus
        // four non-coplanar frozen anchor atoms (`n_atoms = n_dof.div_ceil(3) + 4`).
        let direct_cartesian = n_dof >= 6 && n_dof % 3 == 0;
        let n_atoms = if direct_cartesian {
            n_dof / 3
        } else {
            n_dof.div_ceil(3) + 4
        };
        if let Some(z) = atomic_numbers {
            if !direct_cartesian || z.len() != n_atoms {
                return Err(GprEngineError::Value(
                    "atomic_numbers requires n_dof == 3 * n_atoms with n_atoms >= 2".to_string(),
                ));
            }
            if z.iter().any(|&zi| zi <= 0) {
                return Err(GprEngineError::Value(
                    "atomic_numbers must all be positive".to_string(),
                ));
            }
        }
        let atomic_nrs: Vec<c_int> = match atomic_numbers {
            Some(z) => z.iter().map(|&zi| zi as c_int).collect(),
            None => vec![1 as c_int; n_atoms],
        };

        let lib = unsafe { Library::new(library_path) }.map_err(|e| {
            GprEngineError::Runtime(format!("gpridge library {}: {e}", library_path.display()))
        })?;

        let has_direct_engine = unsafe {
            opt_sym::<EngineHessianActionCheckedFn>(&lib, b"rgpot_engine_hessian_action_checked\0")
        }
        .is_some();

        let (mut cfg, sibling_optim_lib) = if let Some(defaults_fn) =
            unsafe { opt_sym::<ModelConfigDefaultsFn>(&lib, b"gpr_model_config_defaults\0") }
        {
            (unsafe { defaults_fn() }, None)
        } else if let Some(parent) = library_path.parent() {
            let optim_name = if cfg!(target_os = "macos") {
                "libgpridge.dylib"
            } else {
                "libgpridge.so"
            };
            let optim_path = parent.join(optim_name);
            if !optim_path.is_file() {
                return Err(GprEngineError::Runtime(format!(
                    "{}: does not export gpr_model_config_defaults and sibling {} was not found",
                    library_path.display(),
                    optim_path.display()
                )));
            }
            let optim_lib = unsafe { Library::new(&optim_path) }.map_err(|e| {
                GprEngineError::Runtime(format!("gpridge library {}: {e}", optim_path.display()))
            })?;
            let defaults_fn: ModelConfigDefaultsFn =
                unsafe { sym(&optim_lib, b"gpr_model_config_defaults\0") }?;
            (unsafe { defaults_fn() }, Some(optim_lib))
        } else {
            return Err(GprEngineError::Runtime(format!(
                "{}: does not export gpr_model_config_defaults",
                library_path.display()
            )));
        };
        configure(&mut cfg);
        if !(cfg.sigma2.is_finite() && cfg.sigma2 > 0.0)
            || !(cfg.jitter_sigma2.is_finite() && cfg.jitter_sigma2 >= 0.0)
            || !(cfg.magn_sigma2.is_finite() && cfg.magn_sigma2 >= 0.0)
            || !(cfg.const_sigma2.is_finite() && cfg.const_sigma2 >= 0.0)
            || !cfg.prior_mu.is_finite()
            || !cfg.prior_nu.is_finite()
            || !cfg.prior_s2.is_finite()
            || !(cfg.tol_func.is_finite() && cfg.tol_func > 0.0)
            || !(cfg.tol_sol.is_finite() && cfg.tol_sol > 0.0)
            || !cfg.tp_hyperprior_a.is_finite()
            || !cfg.tp_hyperprior_b.is_finite()
        {
            return Err(GprEngineError::Value(
                "gpr engine: residual prior hyperparameters must be finite".to_string(),
            ));
        }
        // RgpotEngineGprResidualPrior has no use_hssvd_backend field. The engine
        // copies every other header field onto gpr_model_config_defaults(), so
        // CHOLESKY and any other value would be ignored and the model would stay
        // on HS-SVD. Reject those values here. DEFAULT (0) and HSSVD (1) both
        // select that solver. set_training(fixed_refits) is the path that
        // switches a live model to Cholesky.
        let backend = cfg.use_hssvd_backend;
        if backend != raw::gpr_hssvd_backend_t_GPR_HSSVD_BACKEND_DEFAULT as c_int
            && backend != raw::gpr_hssvd_backend_t_GPR_HSSVD_BACKEND_HSSVD as c_int
        {
            return Err(GprEngineError::Value(
                "gpr engine: use_hssvd_backend is not carried by the residual-prior ABI blob; only HS-SVD (0 or 1) is available".to_string(),
            ));
        }

        let init = NativeEngineInit {
            n_atoms,
            x_ts,
            e_ts,
            h_ts,
            atomic_numbers,
            policy,
            cfg: &cfg,
        };

        if has_direct_engine {
            let eng = Self::open_native_engine(lib, sibling_optim_lib, &init)?;
            return Ok(Self {
                eng,
                n_atoms,
                n_dof,
                atomic_nrs,
                policy,
                phase: GprPhase::Saddle,
            });
        }

        if let Some(parent) = library_path.parent() {
            let sibling_name = if cfg!(target_os = "macos") {
                "libgpr_engine.dylib"
            } else {
                "libgpr_engine.so"
            };
            let sibling = parent.join(sibling_name);
            if sibling.is_file() {
                let eng_lib = unsafe { Library::new(&sibling) }.map_err(|e| {
                    GprEngineError::Runtime(format!("gpridge engine {}: {e}", sibling.display()))
                })?;
                let eng = Self::open_native_engine(eng_lib, Some(lib), &init)?;
                return Ok(Self {
                    eng,
                    n_atoms,
                    n_dof,
                    atomic_nrs,
                    policy,
                    phase: GprPhase::Saddle,
                });
            }
        }

        Err(GprEngineError::Runtime(format!(
            "{}: neither exports rgpot_engine_hessian_action_checked nor has a sibling libgpr_engine",
            library_path.display()
        )))
    }

    fn open_native_engine(
        lib: Library,
        aux_lib: Option<Library>,
        init: &NativeEngineInit<'_>,
    ) -> Result<NativeEngineBackend, GprEngineError> {
        let n_atoms = init.n_atoms;
        let x_ts = init.x_ts;
        let e_ts = init.e_ts;
        let h_ts = init.h_ts;
        let atomic_numbers = init.atomic_numbers;
        let policy = init.policy;
        let cfg = init.cfg;
        unsafe {
            let abi_version: EngineAbiVersionFn = sym(&lib, b"rgpot_engine_abi_version\0")?;
            let found = abi_version();
            if found != raw::RGPOT_ENGINE_ABI_VERSION as c_int {
                return Err(GprEngineError::Runtime(format!(
                    "rgpot engine ABI version {found}, expected {}",
                    raw::RGPOT_ENGINE_ABI_VERSION
                )));
            }
            let abi_stamp: EngineAbiStampFn = sym(&lib, b"rgpot_engine_abi_stamp\0")?;
            let abi_compatible: EngineAbiCompatibleFn =
                sym(&lib, b"rgpot_engine_abi_compatible\0")?;
            let expected_stamp = raw::RgpotEngineAbiStamp {
                abi_major: raw::RGPOT_ENGINE_ABI_VERSION as u16,
                abi_minor: raw::RGPOT_ENGINE_ABI_MINOR as u16,
                layout_revision: raw::RGPOT_ENGINE_ABI_LAYOUT_REVISION as u16,
            };
            let loaded_stamp = abi_stamp();
            if abi_compatible(&expected_stamp) == 0 {
                return Err(GprEngineError::Runtime(format!(
                    "rgpot engine ABI stamp {}.{}.{} is incompatible with host {}.{}.{}",
                    loaded_stamp.abi_major,
                    loaded_stamp.abi_minor,
                    loaded_stamp.layout_revision,
                    expected_stamp.abi_major,
                    expected_stamp.abi_minor,
                    expected_stamp.layout_revision,
                )));
            }
            let create: EngineCreateFn = sym(&lib, b"rgpot_engine_create\0")?;
            let destroy: EngineDestroyFn = sym(&lib, b"rgpot_engine_destroy\0")?;
            let set_callbacks: EngineSetCallbacksFn = sym(&lib, b"rgpot_engine_set_callbacks\0")?;
            let model_state: EngineModelStateFn = sym(&lib, b"rgpot_engine_model_state\0")?;
            let force_batch: EngineForceBatchFn = sym(&lib, b"rgpot_engine_force_batch\0")?;
            let hessian_checked: EngineHessianCheckedFn =
                sym(&lib, b"rgpot_engine_hessian_checked\0")?;
            let hessian_action_checked: EngineHessianActionCheckedFn =
                sym(&lib, b"rgpot_engine_hessian_action_checked\0")?;
            let prediction_supported_checked: EnginePredictionSupportedCheckedFn =
                sym(&lib, b"rgpot_engine_prediction_supported_checked\0")?;
            let predict_variance_checked: EnginePredictVarianceCheckedFn =
                sym(&lib, b"rgpot_engine_predict_variance_checked\0")?;
            let gpr_stats: EngineGprStatsFn = sym(&lib, b"rgpot_engine_gpr_stats\0")?;
            let last_error: EngineLastErrorFn = sym(&lib, b"rgpot_engine_last_error\0")?;
            let hint: EngineHintFn = sym(&lib, b"rgpot_engine_hint\0")?;

            let hdr = raw::RgpotEngineGprResidualPrior {
                magic: raw::RGPOT_ENGINE_GPR_RESIDUAL_PRIOR_MAGIC,
                version: raw::RGPOT_ENGINE_GPR_RESIDUAL_PRIOR_VERSION,
                n_atoms: n_atoms as c_long,
                n_coords: x_ts.len() as c_long,
                hill_policy: match policy {
                    HillPolicy::True => {
                        raw::rgpot_engine_gpr_hill_policy_RGPOT_GPR_HILL_TRUE as c_int
                    }
                    HillPolicy::Gp => raw::rgpot_engine_gpr_hill_policy_RGPOT_GPR_HILL_GP as c_int,
                },
                has_gradient: 0,
                has_atomic_nrs: i32::from(atomic_numbers.is_some()),
                reference_energy: e_ts,
                sigma2: cfg.sigma2,
                jitter_sigma2: cfg.jitter_sigma2,
                magn_sigma2: cfg.magn_sigma2,
                const_sigma2: cfg.const_sigma2,
                prior_mu: cfg.prior_mu,
                prior_nu: cfg.prior_nu,
                prior_s2: cfg.prior_s2,
                optim_alg: cfg.optim_alg as c_int,
                max_iter: cfg.max_iter,
                tol_func: cfg.tol_func,
                tol_sol: cfg.tol_sol,
                report_level: cfg.report_level,
                tp_hyperprior_a: cfg.tp_hyperprior_a,
                tp_hyperprior_b: cfg.tp_hyperprior_b,
                use_zbl_prior_mean: cfg.use_zbl_prior_mean,
                use_ff_prior_mean: cfg.use_ff_prior_mean,
            };

            let hdr_size = std::mem::size_of::<raw::RgpotEngineGprResidualPrior>();
            let x_bytes = std::mem::size_of_val(x_ts);
            let h_bytes = std::mem::size_of_val(h_ts);
            let doubles_bytes = x_bytes + h_bytes;
            let z_bytes = atomic_numbers.map_or(0, std::mem::size_of_val);
            let total_bytes = hdr_size + doubles_bytes + z_bytes;
            let mut aligned = vec![0u64; total_bytes.div_ceil(8)];
            let buf_ptr = aligned.as_mut_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(
                (&hdr as *const raw::RgpotEngineGprResidualPrior).cast::<u8>(),
                buf_ptr,
                hdr_size,
            );
            std::ptr::copy_nonoverlapping(
                x_ts.as_ptr().cast::<u8>(),
                buf_ptr.add(hdr_size),
                x_bytes,
            );
            std::ptr::copy_nonoverlapping(
                h_ts.as_ptr().cast::<u8>(),
                buf_ptr.add(hdr_size + x_bytes),
                h_bytes,
            );
            if let Some(z) = atomic_numbers {
                let z_c: Vec<c_int> = z.iter().map(|&zi| zi as c_int).collect();
                std::ptr::copy_nonoverlapping(
                    z_c.as_ptr().cast::<u8>(),
                    buf_ptr.add(hdr_size + doubles_bytes),
                    z_bytes,
                );
            }

            let mut errbuf = vec![0 as c_char; 1024];
            let raw_pot = create(
                buf_ptr.cast::<c_void>(),
                total_bytes,
                errbuf.as_mut_ptr(),
                errbuf.len(),
            );
            let Some(pot) = NonNull::new(raw_pot) else {
                return Err(GprEngineError::Runtime(text_of_c_chars(&errbuf)));
            };

            let callbacks = raw::RgpotEngineCallbacks {
                ctx: std::ptr::null_mut(),
                oracle: Some(dummy_oracle),
                on_acquire: None,
                on_model_update: None,
            };
            let cb_rc = set_callbacks(pot.as_ptr(), &callbacks);
            if cb_rc != 0 {
                destroy(pot.as_ptr());
                return Err(GprEngineError::Runtime(format!(
                    "rgpot_engine_set_callbacks failed with status {cb_rc}"
                )));
            }

            Ok(NativeEngineBackend {
                _lib: lib,
                _aux_lib: aux_lib,
                pot,
                destroy,
                model_state,
                force_batch,
                hessian_checked,
                hessian_action_checked,
                prediction_supported_checked,
                predict_variance_checked,
                gpr_stats,
                last_error,
                hint,
            })
        }
    }

    pub fn n_dof(&self) -> usize {
        self.n_dof
    }

    pub fn policy(&self) -> HillPolicy {
        self.policy
    }

    pub fn phase(&self) -> GprPhase {
        self.phase
    }

    pub fn set_phase(&mut self, phase: GprPhase) -> Result<(), GprEngineError> {
        Self::send_phase_hint(&mut self.eng, phase, self.n_dof)?;
        self.phase = phase;
        Ok(())
    }

    fn send_phase_hint(
        eng: &mut NativeEngineBackend,
        phase: GprPhase,
        n_dof: usize,
    ) -> Result<(), GprEngineError> {
        let hint = raw::RgpotEngineGprHint {
            magic: raw::RGPOT_ENGINE_GPR_HINT_MAGIC,
            version: raw::RGPOT_ENGINE_GPR_HINT_VERSION,
            kind: raw::rgpot_engine_gpr_hint_kind_RGPOT_ENGINE_GPR_HINT_SET_PHASE as c_int,
            phase: match phase {
                GprPhase::Saddle => raw::rgpot_engine_gpr_phase_RGPOT_GPR_PHASE_SADDLE as c_int,
                GprPhase::Orbit => raw::rgpot_engine_gpr_phase_RGPOT_GPR_PHASE_ORBIT as c_int,
                GprPhase::Hill => raw::rgpot_engine_gpr_phase_RGPOT_GPR_PHASE_HILL as c_int,
                GprPhase::Surrogate => {
                    raw::rgpot_engine_gpr_phase_RGPOT_GPR_PHASE_SURROGATE as c_int
                }
            },
            n_points: 0,
            n_coords: n_dof as c_long,
        };
        let mut errbuf = vec![0 as c_char; 512];
        let rc = unsafe {
            (eng.hint)(
                eng.pot.as_ptr(),
                (&hint as *const raw::RgpotEngineGprHint).cast::<c_void>(),
                std::mem::size_of::<raw::RgpotEngineGprHint>(),
                errbuf.as_mut_ptr(),
                errbuf.len(),
            )
        };
        if rc != raw::RGPOT_ENGINE_OK as c_int {
            return Err(GprEngineError::Runtime(text_of_c_chars(&errbuf)));
        }
        Ok(())
    }

    pub fn model_state(&self) -> u64 {
        unsafe { (self.eng.model_state)(self.eng.pot.as_ptr()) }
    }

    /// Trigger an explicit hyperparameter/posterior fit if new observations are pending.
    pub fn fit(&mut self) -> Result<(), GprEngineError> {
        let hint = raw::RgpotEngineGprHint {
            magic: raw::RGPOT_ENGINE_GPR_HINT_MAGIC,
            version: raw::RGPOT_ENGINE_GPR_HINT_VERSION,
            kind: raw::rgpot_engine_gpr_hint_kind_RGPOT_ENGINE_GPR_HINT_INCORPORATE as c_int,
            phase: 0,
            n_points: 0,
            n_coords: self.n_dof as c_long,
        };
        let mut errbuf = vec![0 as c_char; 512];
        let rc = unsafe {
            (self.eng.hint)(
                self.eng.pot.as_ptr(),
                (&hint as *const raw::RgpotEngineGprHint).cast::<c_void>(),
                std::mem::size_of::<raw::RgpotEngineGprHint>(),
                errbuf.as_mut_ptr(),
                errbuf.len(),
            )
        };
        if rc == raw::RGPOT_ENGINE_ERR_INVALID as c_int {
            return Err(GprEngineError::Value(text_of_c_chars(&errbuf)));
        }
        if rc != raw::RGPOT_ENGINE_OK as c_int {
            return Err(GprEngineError::Runtime(text_of_c_chars(&errbuf)));
        }
        Ok(())
    }

    /// Predict posterior variances of the energy (`n`) and gradient (`n * n_dof`).
    pub fn predict_variance(
        &mut self,
        xs: &[f64],
        n: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), GprEngineError> {
        let d = self.n_dof;
        let Some(nd) = mul_extent(n, d) else {
            return Err(GprEngineError::Value(
                "predict_variance: geometry batch length".to_string(),
            ));
        };
        if xs.len() != nd {
            return Err(GprEngineError::Value(
                "predict_variance: geometry batch length".to_string(),
            ));
        }
        if xs.iter().any(|v| !v.is_finite()) {
            return Err(GprEngineError::Runtime(
                "predict_variance: a geometry is not finite".to_string(),
            ));
        }
        let mut var_e = vec![0.0; n];
        let mut var_g = vec![0.0; nd];
        let rc = unsafe {
            (self.eng.predict_variance_checked)(
                self.eng.pot.as_ptr(),
                n as c_long,
                self.n_atoms as c_long,
                xs.as_ptr(),
                xs.len(),
                self.atomic_nrs.as_ptr(),
                var_e.as_mut_ptr(),
                var_e.len(),
                var_g.as_mut_ptr(),
                var_g.len(),
                std::ptr::null(),
            )
        };
        if rc == raw::RGPOT_ENGINE_ERR_INVALID as c_int {
            return Err(GprEngineError::Value(Self::native_error(&self.eng)));
        }
        if rc != raw::RGPOT_ENGINE_OK as c_int {
            return Err(GprEngineError::Runtime(Self::native_error(&self.eng)));
        }
        if var_e.iter().chain(&var_g).any(|v| !v.is_finite() || *v < 0.0) {
            return Err(GprEngineError::Runtime(
                "predict_variance: gpridge returned a negative or non-finite variance".to_string(),
            ));
        }
        Ok((var_e, var_g))
    }

    /// Incorporate `n` observations (positions `xs`, energies `energy`, gradients `gradient`).
    pub fn learn_points(
        &mut self,
        xs: &[f64],
        n: usize,
        energy: &[f64],
        gradient: &[f64],
    ) -> Result<(), GprEngineError> {
        let d = self.n_dof;
        let Some(nd) = mul_extent(n, d) else {
            return Err(GprEngineError::Value(
                "gpridge learn_points buffer length mismatch".to_string(),
            ));
        };
        if xs.len() < nd || energy.len() < n || gradient.len() < nd {
            return Err(GprEngineError::Value(
                "gpridge learn_points buffer length mismatch".to_string(),
            ));
        }
        if xs[..nd].iter().any(|v| !v.is_finite())
            || energy[..n].iter().any(|v| !v.is_finite())
            || gradient[..nd].iter().any(|v| !v.is_finite())
        {
            return Err(GprEngineError::Value(
                "gpridge learn_points requires finite coordinates, energies, and gradients"
                    .to_string(),
            ));
        }
        let hint = raw::RgpotEngineGprHint {
            magic: raw::RGPOT_ENGINE_GPR_HINT_MAGIC,
            version: raw::RGPOT_ENGINE_GPR_HINT_VERSION,
            kind: raw::rgpot_engine_gpr_hint_kind_RGPOT_ENGINE_GPR_HINT_LEARN_POINTS as c_int,
            phase: 0,
            n_points: n as c_long,
            n_coords: d as c_long,
        };
        let hdr_size = std::mem::size_of::<raw::RgpotEngineGprHint>();
        let Some(doubles) = nd.checked_mul(2).and_then(|v| v.checked_add(n)) else {
            return Err(GprEngineError::Value(
                "gpridge learn_points buffer length mismatch".to_string(),
            ));
        };
        let Some(total_bytes) = doubles
            .checked_mul(std::mem::size_of::<f64>())
            .and_then(|payload| hdr_size.checked_add(payload))
        else {
            return Err(GprEngineError::Value(
                "gpridge learn_points buffer length mismatch".to_string(),
            ));
        };
        let mut aligned = vec![0u64; total_bytes.div_ceil(8)];
        unsafe {
            let ptr = aligned.as_mut_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(
                (&hint as *const raw::RgpotEngineGprHint).cast::<u8>(),
                ptr,
                hdr_size,
            );
            let f_ptr = ptr.add(hdr_size).cast::<f64>();
            let Some(energy_off) = nd.checked_add(n) else {
                return Err(GprEngineError::Value(
                    "gpridge learn_points buffer length mismatch".to_string(),
                ));
            };
            std::ptr::copy_nonoverlapping(xs.as_ptr(), f_ptr, nd);
            std::ptr::copy_nonoverlapping(energy.as_ptr(), f_ptr.add(nd), n);
            std::ptr::copy_nonoverlapping(gradient.as_ptr(), f_ptr.add(energy_off), nd);
            let mut errbuf = vec![0 as c_char; 512];
            let rc = (self.eng.hint)(
                self.eng.pot.as_ptr(),
                ptr.cast::<c_void>(),
                total_bytes,
                errbuf.as_mut_ptr(),
                errbuf.len(),
            );
            if rc == raw::RGPOT_ENGINE_ERR_INVALID as c_int {
                return Err(GprEngineError::Value(text_of_c_chars(&errbuf)));
            }
            if rc != raw::RGPOT_ENGINE_OK as c_int {
                return Err(GprEngineError::Runtime(text_of_c_chars(&errbuf)));
            }
        }
        Ok(())
    }

    /// Evaluate the posterior-mean Hessian plus reference Hessian at `x`.
    pub fn hessian(&mut self, x: &[f64]) -> Result<Vec<f64>, GprEngineError> {
        let d = self.n_dof;
        if x.len() != d {
            return Err(GprEngineError::Value("gpridge hessian length".to_string()));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(GprEngineError::Value(
                "gpridge hessian requires finite coordinates".to_string(),
            ));
        }
        let mut h = vec![0.0; d * d];
        let rc = unsafe {
            (self.eng.hessian_checked)(
                self.eng.pot.as_ptr(),
                self.n_atoms as c_long,
                x.as_ptr(),
                x.len(),
                self.atomic_nrs.as_ptr(),
                h.as_mut_ptr(),
                h.len(),
                std::ptr::null(),
            )
        };
        if rc == raw::RGPOT_ENGINE_ERR_INVALID as c_int {
            return Err(GprEngineError::Value(Self::native_error(&self.eng)));
        }
        if rc != raw::RGPOT_ENGINE_OK as c_int {
            return Err(GprEngineError::Runtime(Self::native_error(&self.eng)));
        }
        if h.iter().any(|v| !v.is_finite()) {
            return Err(GprEngineError::Runtime(
                "hessian: gpridge returned a non-finite Hessian".to_string(),
            ));
        }
        Ok(h)
    }

    /// Predict surrogate energies and gradients for `n` geometries.
    pub fn predict(
        &mut self,
        xs: &[f64],
        n: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), GprEngineError> {
        let d = self.n_dof;
        let Some(nd) = mul_extent(n, d) else {
            return Err(GprEngineError::Value("gpridge predict length".to_string()));
        };
        if xs.len() < nd {
            return Err(GprEngineError::Value("gpridge predict length".to_string()));
        }
        if xs[..nd].iter().any(|v| !v.is_finite()) {
            return Err(GprEngineError::Value(
                "gpridge predict requires finite coordinates".to_string(),
            ));
        }
        // Allocate before the surrogate phase switch. A capacity panic after
        // send_phase_hint skips the restore and leaves the engine in Surrogate
        // while self.phase stays unchanged.
        let mut e = vec![0.0; n];
        let mut forces = vec![0.0; nd];
        let n_atoms = self.n_atoms;
        let saved_phase = self.phase;
        if saved_phase != GprPhase::Surrogate {
            Self::send_phase_hint(&mut self.eng, GprPhase::Surrogate, d)?;
        }
        let result = (|| {
            if n > 0 {
                let rc = unsafe {
                    (self.eng.force_batch)(
                        self.eng.pot.as_ptr(),
                        n as c_long,
                        n_atoms as c_long,
                        xs.as_ptr(),
                        self.atomic_nrs.as_ptr(),
                        forces.as_mut_ptr(),
                        e.as_mut_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        None,
                        std::ptr::null_mut(),
                    )
                };
                if rc == raw::RGPOT_ENGINE_ERR_INVALID as c_int {
                    return Err(GprEngineError::Value(Self::native_error(&self.eng)));
                }
                if rc != raw::RGPOT_ENGINE_OK as c_int {
                    return Err(GprEngineError::Runtime(Self::native_error(&self.eng)));
                }
            }
            let g: Vec<f64> = forces.into_iter().map(|f| -f).collect();
            if e.iter().chain(&g).any(|v| !v.is_finite()) {
                return Err(GprEngineError::Runtime(
                    "predict: gpridge returned a non-finite energy or gradient".to_string(),
                ));
            }
            Ok((e, g))
        })();
        let restore_res = if saved_phase != GprPhase::Surrogate {
            Self::send_phase_hint(&mut self.eng, saved_phase, d)
        } else {
            Ok(())
        };
        match (result, restore_res) {
            (Ok(out), Ok(())) => Ok(out),
            (Err(err), Ok(())) => Err(err),
            (Ok(_), Err(restore_err)) => Err(restore_err),
            (Err(err), Err(restore_err)) => Err(GprEngineError::Runtime(format!(
                "{err}; phase restore also failed: {restore_err}"
            ))),
        }
    }

    /// Evaluate one checked Hessian-vector product with operation accounting.
    pub fn hessian_action(
        &mut self,
        x: &[f64],
        v: &[f64],
    ) -> Result<HessianAction, GprEngineError> {
        let d = self.n_dof;
        if x.len() != d || v.len() != d {
            return Err(GprEngineError::Value(
                "gpridge directional length".to_string(),
            ));
        }
        if x.iter().any(|val| !val.is_finite()) || v.iter().any(|val| !val.is_finite()) {
            return Err(GprEngineError::Value(
                "gpridge hessian_action requires finite coordinates and direction".to_string(),
            ));
        }
        let mut hv = vec![0.0; d];
        let mut ops: std::os::raw::c_ulonglong = 0;
        let mut scale = 0.0_f64;
        let rc = unsafe {
            (self.eng.hessian_action_checked)(
                self.eng.pot.as_ptr(),
                self.n_atoms as c_long,
                x.as_ptr(),
                x.len(),
                self.atomic_nrs.as_ptr(),
                v.as_ptr(),
                v.len(),
                hv.as_mut_ptr(),
                hv.len(),
                std::ptr::null(),
                &mut ops,
                &mut scale,
            )
        };
        if rc == raw::RGPOT_ENGINE_ERR_OUTSIDE_SUPPORT as c_int {
            return Err(GprEngineError::OutsidePredictionSupport(x.to_vec()));
        }
        if rc == raw::RGPOT_ENGINE_ERR_INVALID as c_int {
            return Err(GprEngineError::Value(Self::native_error(&self.eng)));
        }
        if rc != raw::RGPOT_ENGINE_OK as c_int {
            return Err(GprEngineError::Runtime(Self::native_error(&self.eng)));
        }
        if !scale.is_finite() || hv.iter().any(|v| !v.is_finite()) {
            return Err(GprEngineError::Runtime(
                "hessian_action: gpridge returned a non-finite Hessian action".to_string(),
            ));
        }
        Ok(HessianAction {
            value: hv,
            ops,
            scale,
        })
    }

    /// Query whether `x` is within the trained kernel's prediction support.
    pub fn prediction_supported(&mut self, x: &[f64]) -> Result<bool, GprEngineError> {
        let d = self.n_dof;
        if x.len() != d {
            return Err(GprEngineError::Value(
                "gpridge prediction_supported length".to_string(),
            ));
        }
        if x.iter().any(|val| !val.is_finite()) {
            return Err(GprEngineError::Value(
                "gpridge prediction_supported requires finite coordinates".to_string(),
            ));
        }
        let mut supported: c_int = 0;
        let rc = unsafe {
            (self.eng.prediction_supported_checked)(
                self.eng.pot.as_ptr(),
                self.n_atoms as c_long,
                x.as_ptr(),
                x.len(),
                self.atomic_nrs.as_ptr(),
                std::ptr::null(),
                &mut supported,
            )
        };
        if rc == raw::RGPOT_ENGINE_ERR_INVALID as c_int {
            return Err(GprEngineError::Value(Self::native_error(&self.eng)));
        }
        if rc != raw::RGPOT_ENGINE_OK as c_int {
            return Err(GprEngineError::Runtime(Self::native_error(&self.eng)));
        }
        Ok(supported != 0)
    }

    /// Train later full fits on the most recent `window` observations (all of
    /// them at zero). With `fixed_refits` the session selects the Cholesky
    /// posterior and, after the first full fit, appends later observations at
    /// the fitted hyperparameters, falling back to a full fit where the
    /// posterior cannot be extended. Takes effect at the next fit.
    pub fn set_training(
        &mut self,
        window: usize,
        fixed_refits: bool,
    ) -> Result<(), GprEngineError> {
        let window = c_long::try_from(window).map_err(|_| {
            GprEngineError::Value(format!("training window {window} exceeds c_long"))
        })?;
        let hint = raw::RgpotEngineGprHint {
            magic: raw::RGPOT_ENGINE_GPR_HINT_MAGIC,
            version: raw::RGPOT_ENGINE_GPR_HINT_VERSION,
            kind: raw::rgpot_engine_gpr_hint_kind_RGPOT_ENGINE_GPR_HINT_SET_TRAINING as c_int,
            phase: c_int::from(fixed_refits),
            n_points: window,
            n_coords: self.n_dof as c_long,
        };
        let mut errbuf = vec![0 as c_char; 512];
        let rc = unsafe {
            (self.eng.hint)(
                self.eng.pot.as_ptr(),
                (&hint as *const raw::RgpotEngineGprHint).cast::<c_void>(),
                std::mem::size_of::<raw::RgpotEngineGprHint>(),
                errbuf.as_mut_ptr(),
                errbuf.len(),
            )
        };
        if rc == raw::RGPOT_ENGINE_ERR_INVALID as c_int {
            return Err(GprEngineError::Value(text_of_c_chars(&errbuf)));
        }
        if rc != raw::RGPOT_ENGINE_OK as c_int {
            return Err(GprEngineError::Runtime(text_of_c_chars(&errbuf)));
        }
        Ok(())
    }

    /// Record `n` true evaluations of degree `deriv` (0, 1 or 2) performed by the host.
    pub fn record_true_calls(&mut self, n: u64, deriv: u8) -> Result<(), GprEngineError> {
        let hint = raw::RgpotEngineGprHint {
            magic: raw::RGPOT_ENGINE_GPR_HINT_MAGIC,
            version: raw::RGPOT_ENGINE_GPR_HINT_VERSION,
            kind: raw::rgpot_engine_gpr_hint_kind_RGPOT_ENGINE_GPR_HINT_RECORD_TRUE_CALLS as c_int,
            phase: deriv as c_int,
            n_points: n as c_long,
            n_coords: self.n_dof as c_long,
        };
        let mut errbuf = vec![0 as c_char; 512];
        let rc = unsafe {
            (self.eng.hint)(
                self.eng.pot.as_ptr(),
                (&hint as *const raw::RgpotEngineGprHint).cast::<c_void>(),
                std::mem::size_of::<raw::RgpotEngineGprHint>(),
                errbuf.as_mut_ptr(),
                errbuf.len(),
            )
        };
        if rc != raw::RGPOT_ENGINE_OK as c_int {
            return Err(GprEngineError::Runtime(text_of_c_chars(&errbuf)));
        }
        Ok(())
    }

    /// Read the operation counters accumulated by the engine session.
    pub fn stats(&self) -> Result<GpStats, GprEngineError> {
        let mut raw_stats = raw::RgpotEngineGprStats {
            struct_size: std::mem::size_of::<raw::RgpotEngineGprStats>(),
            true_energy_calls: 0,
            true_gradient_calls: 0,
            true_hessian_calls: 0,
            gp_hessians: 0,
            gp_predictions: 0,
            fits: 0,
            observations: 0,
            fixed_appends: 0,
        };
        let rc = unsafe { (self.eng.gpr_stats)(self.eng.pot.as_ptr(), &mut raw_stats) };
        if rc != raw::RGPOT_ENGINE_OK as c_int {
            return Err(GprEngineError::Runtime(format!(
                "rgpot_engine_gpr_stats failed with status {rc}"
            )));
        }
        Ok(GpStats {
            true_energy_calls: raw_stats.true_energy_calls,
            true_gradient_calls: raw_stats.true_gradient_calls,
            true_hessian_calls: raw_stats.true_hessian_calls,
            gp_hessians: raw_stats.gp_hessians,
            gp_predictions: raw_stats.gp_predictions,
            fits: raw_stats.fits,
            observations: raw_stats.observations,
            fixed_appends: raw_stats.fixed_appends,
        })
    }

    fn native_error(eng: &NativeEngineBackend) -> String {
        let mut buf = vec![0 as c_char; 1024];
        let len = unsafe { (eng.last_error)(eng.pot.as_ptr(), buf.as_mut_ptr(), buf.len()) };
        if len == 0 {
            "gpridge engine: no message".to_string()
        } else {
            text_of_c_chars(&buf)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

    static REAL_DESTROY: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());
    static DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn counting_destroy(pot: *mut raw::RgpotEnginePot) {
        DESTROY_CALLS.fetch_add(1, Ordering::SeqCst);
        let ptr = REAL_DESTROY.load(Ordering::SeqCst);
        if !ptr.is_null() {
            let f: EngineDestroyFn = unsafe { std::mem::transmute(ptr) };
            unsafe { f(pot) };
        }
    }

    unsafe extern "C" fn stub_force_nan_energy(
        _pot: *mut raw::RgpotEnginePot,
        n_systems: c_long,
        _n_atoms: c_long,
        _positions: *const f64,
        _atomic_nrs: *const c_int,
        forces: *mut f64,
        energies: *mut f64,
        _variances: *mut f64,
        _boxes: *const f64,
        _transform: raw::rgpot_engine_coord_transform,
        _user: *mut c_void,
    ) -> c_int {
        unsafe {
            for i in 0..(n_systems as usize) {
                *energies.add(i) = f64::NAN;
                *forces.add(i) = 1.0;
            }
        }
        raw::RGPOT_ENGINE_OK as c_int
    }

    unsafe extern "C" fn stub_force_nan_gradient(
        _pot: *mut raw::RgpotEnginePot,
        n_systems: c_long,
        _n_atoms: c_long,
        _positions: *const f64,
        _atomic_nrs: *const c_int,
        forces: *mut f64,
        energies: *mut f64,
        _variances: *mut f64,
        _boxes: *const f64,
        _transform: raw::rgpot_engine_coord_transform,
        _user: *mut c_void,
    ) -> c_int {
        unsafe {
            for i in 0..(n_systems as usize) {
                *energies.add(i) = 1.0;
                *forces.add(i) = f64::NAN;
            }
        }
        raw::RGPOT_ENGINE_OK as c_int
    }

    unsafe extern "C" fn stub_hessian_nan(
        _pot: *mut raw::RgpotEnginePot,
        _n_atoms: c_long,
        _positions: *const f64,
        _positions_len: usize,
        _atomic_nrs: *const c_int,
        hessian_out: *mut f64,
        hessian_len: usize,
        _box: *const f64,
    ) -> c_int {
        unsafe {
            for i in 0..hessian_len {
                *hessian_out.add(i) = f64::NAN;
            }
        }
        raw::RGPOT_ENGINE_OK as c_int
    }

    unsafe extern "C" fn stub_action_nan_hv(
        _pot: *mut raw::RgpotEnginePot,
        _n_atoms: c_long,
        _positions: *const f64,
        _positions_len: usize,
        _atomic_nrs: *const c_int,
        _direction: *const f64,
        _direction_len: usize,
        hv_out: *mut f64,
        hv_len: usize,
        _box: *const f64,
        ops_out: *mut std::os::raw::c_ulonglong,
        scale_out: *mut f64,
    ) -> c_int {
        unsafe {
            for i in 0..hv_len {
                *hv_out.add(i) = f64::NAN;
            }
            *ops_out = 3;
            *scale_out = 1.0;
        }
        raw::RGPOT_ENGINE_OK as c_int
    }

    unsafe extern "C" fn stub_action_nan_scale(
        _pot: *mut raw::RgpotEnginePot,
        _n_atoms: c_long,
        _positions: *const f64,
        _positions_len: usize,
        _atomic_nrs: *const c_int,
        _direction: *const f64,
        _direction_len: usize,
        hv_out: *mut f64,
        hv_len: usize,
        _box: *const f64,
        ops_out: *mut std::os::raw::c_ulonglong,
        scale_out: *mut f64,
    ) -> c_int {
        unsafe {
            for i in 0..hv_len {
                *hv_out.add(i) = 1.0;
            }
            *ops_out = 3;
            *scale_out = f64::INFINITY;
        }
        raw::RGPOT_ENGINE_OK as c_int
    }

    unsafe extern "C" fn stub_var_nan_e(
        _pot: *mut raw::RgpotEnginePot,
        _n_systems: c_long,
        _n_atoms: c_long,
        _positions: *const f64,
        _positions_len: usize,
        _atomic_nrs: *const c_int,
        var_e_out: *mut f64,
        _var_e_len: usize,
        var_g_out: *mut f64,
        _var_g_len: usize,
        _boxes: *const f64,
    ) -> c_int {
        unsafe {
            *var_e_out = f64::NAN;
            *var_g_out = 0.0;
        }
        raw::RGPOT_ENGINE_OK as c_int
    }

    unsafe extern "C" fn stub_var_neg_g(
        _pot: *mut raw::RgpotEnginePot,
        _n_systems: c_long,
        _n_atoms: c_long,
        _positions: *const f64,
        _positions_len: usize,
        _atomic_nrs: *const c_int,
        var_e_out: *mut f64,
        _var_e_len: usize,
        var_g_out: *mut f64,
        _var_g_len: usize,
        _boxes: *const f64,
    ) -> c_int {
        unsafe {
            *var_e_out = 1.0;
            *var_g_out = -0.1;
        }
        raw::RGPOT_ENGINE_OK as c_int
    }

    unsafe extern "C" fn stub_var_zero(
        _pot: *mut raw::RgpotEnginePot,
        _n_systems: c_long,
        _n_atoms: c_long,
        _positions: *const f64,
        _positions_len: usize,
        _atomic_nrs: *const c_int,
        var_e_out: *mut f64,
        _var_e_len: usize,
        var_g_out: *mut f64,
        _var_g_len: usize,
        _boxes: *const f64,
    ) -> c_int {
        unsafe {
            *var_e_out = 0.0;
            *var_g_out = 0.0;
        }
        raw::RGPOT_ENGINE_OK as c_int
    }

    unsafe extern "C" fn stub_last_error_empty(
        _pot: *const raw::RgpotEnginePot,
        _buf: *mut c_char,
        _len: usize,
    ) -> usize {
        0
    }

    #[test]
    fn display_and_c_char_helpers_format_messages() {
        assert_eq!(GprEngineError::Value("bad-val".into()).to_string(), "bad-val");
        assert_eq!(
            GprEngineError::Runtime("bad-rt".into()).to_string(),
            "bad-rt"
        );
        let out_msg = GprEngineError::OutsidePredictionSupport(vec![1.25, -0.5]).to_string();
        assert!(out_msg.contains("outside kernel support"));
        assert!(out_msg.contains("1.25"));
        let chars = [b'a' as c_char, b'b' as c_char, 0, b'c' as c_char];
        assert_eq!(text_of_c_chars(&chars), "ab");
    }

    #[test]
    fn drop_and_checked_output_guards_and_error_branches() {
        let dir = std::env::var("GPRIDGE_LIBDIR")
            .expect("GPRIDGE_LIBDIR must point to the directory containing libgpr_engine");
        let suffix = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let lib_path = PathBuf::from(&dir).join(format!("libgpr_engine.{suffix}"));

        // Verify Drop::drop calls the native destroy hook.
        {
            let mut s = GprCurvatureEngineSession::open(
                &lib_path,
                &[0.0],
                0.0,
                &[-2.0],
                HillPolicy::Gp,
                |_| {},
            )
            .expect("open for drop test");
            REAL_DESTROY.store(s.eng.destroy as *mut (), Ordering::SeqCst);
            DESTROY_CALLS.store(0, Ordering::SeqCst);
            s.eng.destroy = counting_destroy;
        }
        assert_eq!(DESTROY_CALLS.load(Ordering::SeqCst), 1);

        // Verify finite-output checks in session.rs for predict, hessian,
        // hessian_action, and predict_variance.
        let mut s =
            GprCurvatureEngineSession::open(&lib_path, &[0.0], 0.0, &[-2.0], HillPolicy::Gp, |_| {})
                .expect("open 1D session");
        let real_force = s.eng.force_batch;
        let real_hess = s.eng.hessian_checked;
        let real_action = s.eng.hessian_action_checked;
        let real_var = s.eng.predict_variance_checked;
        let real_last_err = s.eng.last_error;

        s.eng.force_batch = stub_force_nan_energy;
        assert_eq!(
            s.predict(&[0.0], 1),
            Err(GprEngineError::Runtime(
                "predict: gpridge returned a non-finite energy or gradient".to_string()
            ))
        );
        s.eng.force_batch = stub_force_nan_gradient;
        assert_eq!(
            s.predict(&[0.0], 1),
            Err(GprEngineError::Runtime(
                "predict: gpridge returned a non-finite energy or gradient".to_string()
            ))
        );
        s.eng.force_batch = real_force;

        s.eng.hessian_checked = stub_hessian_nan;
        assert_eq!(
            s.hessian(&[0.0]),
            Err(GprEngineError::Runtime(
                "hessian: gpridge returned a non-finite Hessian".to_string()
            ))
        );
        s.eng.hessian_checked = real_hess;

        s.eng.hessian_action_checked = stub_action_nan_hv;
        assert_eq!(
            s.hessian_action(&[0.0], &[1.0]),
            Err(GprEngineError::Runtime(
                "hessian_action: gpridge returned a non-finite Hessian action".to_string()
            ))
        );
        s.eng.hessian_action_checked = stub_action_nan_scale;
        assert_eq!(
            s.hessian_action(&[0.0], &[1.0]),
            Err(GprEngineError::Runtime(
                "hessian_action: gpridge returned a non-finite Hessian action".to_string()
            ))
        );
        s.eng.hessian_action_checked = real_action;

        s.eng.predict_variance_checked = stub_var_nan_e;
        assert_eq!(
            s.predict_variance(&[0.0], 1),
            Err(GprEngineError::Runtime(
                "predict_variance: gpridge returned a negative or non-finite variance".to_string()
            ))
        );
        s.eng.predict_variance_checked = stub_var_neg_g;
        assert_eq!(
            s.predict_variance(&[0.0], 1),
            Err(GprEngineError::Runtime(
                "predict_variance: gpridge returned a negative or non-finite variance".to_string()
            ))
        );
        s.eng.predict_variance_checked = stub_var_zero;
        assert_eq!(s.predict_variance(&[0.0], 1), Ok((vec![0.0], vec![0.0])));
        s.eng.predict_variance_checked = real_var;

        s.eng.last_error = stub_last_error_empty;
        assert_eq!(
            GprCurvatureEngineSession::native_error(&s.eng),
            "gpridge engine: no message"
        );
        s.eng.last_error = real_last_err;

        // Verify phase restoration when predict is called from Saddle phase:
        // after predict returns, the native engine must be back in Saddle phase
        // (where force_batch without Surrogate phase calls dummy_oracle -> UNSUPPORTED).
        let mut s_phase =
            GprCurvatureEngineSession::open(&lib_path, &[0.0], 0.0, &[-2.0], HillPolicy::True, |_| {})
                .expect("open 1D session with HillPolicy::True");
        assert_eq!(s_phase.policy(), HillPolicy::True);
        assert_eq!(s_phase.phase(), GprPhase::Saddle);
        let _ = s_phase.predict(&[0.0], 1).expect("predict in Saddle phase");
        assert_eq!(s_phase.phase(), GprPhase::Saddle);
        let mut e_raw = 0.0_f64;
        let mut f_raw = [0.0_f64; 15];
        let raw_rc = unsafe {
            (s_phase.eng.force_batch)(
                s_phase.eng.pot.as_ptr(),
                1,
                s_phase.n_atoms as c_long,
                [0.0_f64].as_ptr(),
                s_phase.atomic_nrs.as_ptr(),
                f_raw.as_mut_ptr(),
                &mut e_raw,
                std::ptr::null_mut(),
                std::ptr::null(),
                None,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(raw_rc, raw::RGPOT_ENGINE_ERR_UNSUPPORTED as c_int);
    }

    #[test]
    fn open_and_method_input_validation_rejects_invalid_arguments() {
        let dir = std::env::var("GPRIDGE_LIBDIR")
            .expect("GPRIDGE_LIBDIR must point to the directory containing libgpr_engine");
        let suffix = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let lib_path = PathBuf::from(&dir).join(format!("libgpr_engine.{suffix}"));

        // open_with_atomic_numbers dimension, finiteness, and atomic_numbers checks.
        assert!(matches!(
            GprCurvatureEngineSession::open(&lib_path, &[], 0.0, &[], HillPolicy::Gp, |_| {}),
            Err(GprEngineError::Value(_))
        ));
        assert!(matches!(
            GprCurvatureEngineSession::open(
                &lib_path,
                &[0.0; 3],
                0.0,
                &[0.0; 6],
                HillPolicy::Gp,
                |_| {},
            ),
            Err(GprEngineError::Value(_))
        ));
        assert!(matches!(
            GprCurvatureEngineSession::open(
                &lib_path,
                &[0.0],
                f64::NAN,
                &[-2.0],
                HillPolicy::Gp,
                |_| {},
            ),
            Err(GprEngineError::Value(_))
        ));
        assert!(matches!(
            GprCurvatureEngineSession::open(
                &lib_path,
                &[f64::NAN],
                0.0,
                &[-2.0],
                HillPolicy::Gp,
                |_| {},
            ),
            Err(GprEngineError::Value(_))
        ));
        assert!(matches!(
            GprCurvatureEngineSession::open(
                &lib_path,
                &[0.0],
                0.0,
                &[f64::NAN],
                HillPolicy::Gp,
                |_| {},
            ),
            Err(GprEngineError::Value(_))
        ));
        // Non-Cartesian 3D (3 < 6) rejects atomic_numbers; 7D (7 >= 6, 7 % 3 != 0) embeds cleanly.
        assert!(matches!(
            GprCurvatureEngineSession::open_with_atomic_numbers(
                &lib_path,
                &[0.0; 3],
                0.0,
                &[0.0; 9],
                Some(&[1]),
                HillPolicy::Gp,
                |_| {},
            ),
            Err(GprEngineError::Value(_))
        ));
        let s7 = GprCurvatureEngineSession::open(
            &lib_path,
            &[0.0; 7],
            0.0,
            &[0.0; 49],
            HillPolicy::Gp,
            |_| {},
        )
        .expect("open 7D non-Cartesian");
        assert_eq!(s7.n_dof(), 7);
        assert!(matches!(
            GprCurvatureEngineSession::open_with_atomic_numbers(
                &lib_path,
                &[0.0; 6],
                0.0,
                &[0.0; 36],
                Some(&[1]),
                HillPolicy::Gp,
                |_| {},
            ),
            Err(GprEngineError::Value(_))
        ));
        assert!(matches!(
            GprCurvatureEngineSession::open_with_atomic_numbers(
                &lib_path,
                &[0.0; 6],
                0.0,
                &[0.0; 36],
                Some(&[1, 0]),
                HillPolicy::Gp,
                |_| {},
            ),
            Err(GprEngineError::Value(_))
        ));
        assert!(matches!(
            GprCurvatureEngineSession::open_with_atomic_numbers(
                &lib_path,
                &[0.0; 6],
                0.0,
                &[0.0; 36],
                Some(&[1, -2]),
                HillPolicy::Gp,
                |_| {},
            ),
            Err(GprEngineError::Value(_))
        ));

        // Boundary-valid zero variance hyperparameters succeed.
        GprCurvatureEngineSession::open(&lib_path, &[0.0], 0.0, &[-2.0], HillPolicy::Gp, |cfg| {
            cfg.jitter_sigma2 = 0.0;
            cfg.magn_sigma2 = 0.0;
            cfg.const_sigma2 = 0.0;
        })
        .expect("zero jitter/magn/const sigma2 allowed");

        // All 19 invalid hyperparameter configurations must return GprEngineError::Value.
        let bad_configs: [fn(&mut raw::gpr_model_config_t); 19] = [
            |c| c.sigma2 = f64::NAN,
            |c| c.sigma2 = 0.0,
            |c| c.sigma2 = -1.0,
            |c| c.jitter_sigma2 = f64::NAN,
            |c| c.jitter_sigma2 = -1.0,
            |c| c.magn_sigma2 = f64::NAN,
            |c| c.magn_sigma2 = -1.0,
            |c| c.const_sigma2 = f64::NAN,
            |c| c.const_sigma2 = -1.0,
            |c| c.prior_mu = f64::NAN,
            |c| c.prior_nu = f64::NAN,
            |c| c.prior_s2 = f64::NAN,
            |c| c.tol_func = f64::NAN,
            |c| c.tol_func = 0.0,
            |c| c.tol_func = -1.0,
            |c| c.tol_sol = f64::NAN,
            |c| c.tol_sol = 0.0,
            |c| c.tol_sol = -1.0,
            |c| c.tp_hyperprior_a = f64::NAN,
        ];
        for bad in bad_configs {
            let res = GprCurvatureEngineSession::open(
                &lib_path,
                &[0.0],
                0.0,
                &[-2.0],
                HillPolicy::Gp,
                bad,
            );
            assert!(matches!(res, Err(GprEngineError::Value(_))));
        }
        assert!(matches!(
            GprCurvatureEngineSession::open(&lib_path, &[0.0], 0.0, &[-2.0], HillPolicy::Gp, |c| {
                c.tp_hyperprior_b = f64::NAN;
            }),
            Err(GprEngineError::Value(_))
        ));

        // 3D session (d = 3) with n = 2 (n * d = 6 != n + d = 5 and != n / d = 0)
        // for learn_points, predict, predict_variance, hessian, and hessian_action.
        let mut s3 = GprCurvatureEngineSession::open(
            &lib_path,
            &[0.0; 3],
            0.0,
            &[-2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 6.0],
            HillPolicy::Gp,
            |_| {},
        )
        .expect("open 3D session");

        assert_eq!(
            s3.learn_points(&[0.0; 5], 2, &[0.0; 2], &[0.0; 6]),
            Err(GprEngineError::Value(
                "gpridge learn_points buffer length mismatch".to_string()
            ))
        );
        assert_eq!(
            s3.learn_points(&[0.0; 6], 2, &[0.0; 1], &[0.0; 6]),
            Err(GprEngineError::Value(
                "gpridge learn_points buffer length mismatch".to_string()
            ))
        );
        assert_eq!(
            s3.learn_points(&[0.0; 6], 2, &[0.0; 2], &[0.0; 5]),
            Err(GprEngineError::Value(
                "gpridge learn_points buffer length mismatch".to_string()
            ))
        );
        let mut xs_nan = [0.1, 0.0, 0.0, -0.1, 0.0, 0.0];
        xs_nan[5] = f64::NAN;
        assert_eq!(
            s3.learn_points(&xs_nan, 2, &[0.0; 2], &[0.0; 6]),
            Err(GprEngineError::Value(
                "gpridge learn_points requires finite coordinates, energies, and gradients"
                    .to_string()
            ))
        );
        assert_eq!(
            s3.learn_points(&[0.0; 6], 2, &[0.0, f64::NAN], &[0.0; 6]),
            Err(GprEngineError::Value(
                "gpridge learn_points requires finite coordinates, energies, and gradients"
                    .to_string()
            ))
        );
        let mut gs_nan = [0.0; 6];
        gs_nan[5] = f64::NAN;
        assert_eq!(
            s3.learn_points(&[0.0; 6], 2, &[0.0; 2], &gs_nan),
            Err(GprEngineError::Value(
                "gpridge learn_points requires finite coordinates, energies, and gradients"
                    .to_string()
            ))
        );

        assert_eq!(
            s3.predict(&[0.0; 5], 2),
            Err(GprEngineError::Value("gpridge predict length".to_string()))
        );
        assert_eq!(
            s3.predict(&xs_nan, 2),
            Err(GprEngineError::Value(
                "gpridge predict requires finite coordinates".to_string()
            ))
        );
        assert_eq!(
            s3.predict_variance(&[0.0; 5], 2),
            Err(GprEngineError::Value(
                "predict_variance: geometry batch length".to_string()
            ))
        );
        assert_eq!(
            s3.predict_variance(&xs_nan, 2),
            Err(GprEngineError::Runtime(
                "predict_variance: a geometry is not finite".to_string()
            ))
        );
        assert_eq!(
            s3.hessian(&[0.0; 2]),
            Err(GprEngineError::Value("gpridge hessian length".to_string()))
        );
        assert_eq!(
            s3.hessian_action(&[0.0; 4], &[1.0; 3]),
            Err(GprEngineError::Value(
                "gpridge directional length".to_string()
            ))
        );
        assert_eq!(
            s3.hessian_action(&[0.0; 3], &[1.0; 4]),
            Err(GprEngineError::Value(
                "gpridge directional length".to_string()
            ))
        );

        let libm = Path::new("/lib/x86_64-linux-gnu/libm.so.6");
        if libm.is_file() {
            let err =
                GprCurvatureEngineSession::open(libm, &[0.0], 0.0, &[-2.0], HillPolicy::Gp, |_| {})
                    .err()
                    .expect("libm is not a gpridge library");
            assert!(
                err.to_string()
                    .contains("does not export gpr_model_config_defaults and sibling"),
                "unexpected error for libm: {err}"
            );
        }
        assert_eq!(
            s3.hessian_action(&[0.0, 0.0, f64::NAN], &[1.0; 3]),
            Err(GprEngineError::Value(
                "gpridge hessian_action requires finite coordinates and direction".to_string()
            ))
        );
        assert_eq!(
            s3.hessian_action(&[0.0; 3], &[1.0, 1.0, f64::NAN]),
            Err(GprEngineError::Value(
                "gpridge hessian_action requires finite coordinates and direction".to_string()
            ))
        );

        // Degenerate 1-point embedded observation at x_ts triggers RGPOT_ENGINE_ERR_INVALID
        // from C++ fit(), mapped to GprEngineError::Value in fit, predict, predict_variance,
        // hessian, hessian_action, and prediction_supported.
        let mut s_deg =
            GprCurvatureEngineSession::open(&lib_path, &[0.0], 0.0, &[-2.0], HillPolicy::Gp, |_| {})
                .expect("open degenerate 1D session");
        // Untrained predict_variance returns Runtime.
        assert!(matches!(
            s_deg.predict_variance(&[0.0], 1),
            Err(GprEngineError::Runtime(_))
        ));
        s_deg
            .learn_points(&[0.0], 1, &[0.0], &[0.0])
            .expect("learn single point at x_ts");
        let fit_err = s_deg.fit().expect_err("degenerate fit fails");
        assert!(matches!(fit_err, GprEngineError::Value(ref msg) if msg.contains("spread")));
        assert!(matches!(
            s_deg.predict(&[0.05], 1),
            Err(GprEngineError::Value(_))
        ));
        assert!(matches!(
            s_deg.predict_variance(&[0.05], 1),
            Err(GprEngineError::Value(_))
        ));
        assert!(matches!(
            s_deg.hessian(&[0.05]),
            Err(GprEngineError::Value(_))
        ));
        assert!(matches!(
            s_deg.hessian_action(&[0.05], &[1.0]),
            Err(GprEngineError::Value(_))
        ));
        assert!(matches!(
            s_deg.prediction_supported(&[0.05]),
            Err(GprEngineError::Value(_))
        ));
    }
}
