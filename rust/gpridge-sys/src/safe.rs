//! Safe, idiomatic Rust wrappers over the raw `gpridge_c.h` bindings.

use std::ffi::{CStr, CString};
use std::fmt;
use std::os::raw::{c_char, c_int, c_long, c_void};
use std::ptr;

use crate as raw;

/// Error returned when a `libgpridge` C call fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub status: i32,
    pub status_name: String,
    pub message: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.message.is_empty() {
            write!(f, "{} ({})", self.status_name, self.status)
        } else {
            write!(f, "{}: {}", self.status_name, self.message)
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

unsafe fn cstr_to_string(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

fn check(status: c_int) -> Result<()> {
    if status == raw::GPR_SUCCESS {
        Ok(())
    } else {
        unsafe {
            Err(Error {
                status,
                status_name: cstr_to_string(raw::gpr_status_name(status)),
                message: cstr_to_string(raw::gpr_last_error_message()),
            })
        }
    }
}

fn last_error_err() -> Error {
    unsafe {
        let status = raw::gpr_last_status();
        Error {
            status,
            status_name: cstr_to_string(raw::gpr_status_name(status)),
            message: cstr_to_string(raw::gpr_last_error_message()),
        }
    }
}

fn invalid_arg(message: &str) -> Error {
    Error {
        status: raw::GPR_ERR_INVALID_ARG,
        status_name: "GPR_ERR_INVALID_ARG".to_owned(),
        message: message.to_owned(),
    }
}

fn dim_to_usize(val: i32, name: &str) -> Result<usize> {
    usize::try_from(val).map_err(|_| invalid_arg(&format!("{name} must be non-negative")))
}

fn long_to_usize(val: c_long, name: &str) -> Result<usize> {
    usize::try_from(val).map_err(|_| invalid_arg(&format!("{name} must be non-negative")))
}

fn len_to_i32(len: usize, name: &str) -> Result<i32> {
    i32::try_from(len).map_err(|_| invalid_arg(&format!("{name} length exceeds c_int::MAX")))
}

fn to_cstring(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error {
        status: raw::GPR_ERR_INVALID_ARG,
        status_name: "GPR_ERR_INVALID_ARG".to_owned(),
        message: "string contains an interior NUL byte".to_owned(),
    })
}

pub fn abi_check() -> Result<()> {
    unsafe {
        check(raw::gpr_abi_check(
            raw::GPR_C_ABI_MAJOR as c_int,
            raw::GPR_C_ABI_MINOR as c_int,
        ))
    }
}

pub fn version() -> String {
    unsafe { cstr_to_string(raw::gpr_version()) }
}

pub fn build_report() -> String {
    unsafe { cstr_to_string(raw::gpr_build_report()) }
}

pub fn tile_threads() -> i32 {
    unsafe { raw::gpr_tile_threads() }
}

pub fn set_tile_threads(threads: i32) -> Result<()> {
    unsafe { check(raw::gpr_set_tile_threads(threads)) }
}

pub fn neb_request_rgmin_method(name: &str) -> Result<()> {
    let c = to_cstring(name)?;
    unsafe { check(raw::gpr_neb_request_rgmin_method(c.as_ptr())) }
}

pub fn neb_request_restart(path: &str) -> Result<()> {
    let c = to_cstring(path)?;
    unsafe { check(raw::gpr_neb_request_restart(c.as_ptr())) }
}

pub fn version_components() -> (i32, i32, i32) {
    let (mut maj, mut min, mut pat) = (0, 0, 0);
    unsafe { raw::gpr_version_components(&mut maj, &mut min, &mut pat) };
    (maj, min, pat)
}

pub fn abi_version() -> (i32, i32) {
    let (mut maj, mut min) = (0, 0);
    unsafe { raw::gpr_abi_version(&mut maj, &mut min) };
    (maj, min)
}

pub fn last_error() -> String {
    unsafe { cstr_to_string(raw::gpr_last_error()) }
}

pub fn last_error_message() -> String {
    unsafe { cstr_to_string(raw::gpr_last_error_message()) }
}

pub fn last_error_copy(capacity: usize) -> (usize, String) {
    if capacity == 0 {
        let len = unsafe { raw::gpr_last_error_copy(ptr::null_mut(), 0) };
        return (len, String::new());
    }
    let mut buf = vec![0u8; capacity];
    let len = unsafe { raw::gpr_last_error_copy(buf.as_mut_ptr() as *mut c_char, capacity) };
    let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let text = String::from_utf8_lossy(&buf[..nul]).into_owned();
    (len, text)
}

pub fn last_status() -> i32 {
    unsafe { raw::gpr_last_status() }
}

pub fn status_name(status: i32) -> String {
    unsafe { cstr_to_string(raw::gpr_status_name(status)) }
}

pub fn atoms_config_defaults() -> raw::gpr_atoms_config_t {
    unsafe { raw::gpr_atoms_config_defaults() }
}

pub fn atoms_simple(n_atoms: i32) -> raw::gpr_atoms_config_t {
    unsafe { raw::gpr_atoms_simple(n_atoms) }
}

pub fn model_config_defaults() -> raw::gpr_model_config_t {
    unsafe { raw::gpr_model_config_defaults() }
}

pub fn dimer_config_defaults() -> raw::gpr_dimer_config_t {
    unsafe { raw::gpr_dimer_config_defaults() }
}

pub fn neb_config_defaults() -> raw::gpr_neb_config_t {
    unsafe { raw::gpr_neb_config_defaults() }
}

pub fn local_band_config_defaults() -> raw::gpr_local_band_config_t {
    unsafe { raw::gpr_local_band_config_defaults() }
}

pub fn periodic_band_config_defaults() -> raw::gpr_periodic_band_config_t {
    unsafe { raw::gpr_periodic_band_config_defaults() }
}

pub fn minimize_config_defaults() -> raw::gpr_minimize_config_t {
    unsafe { raw::gpr_minimize_config_defaults() }
}

pub fn ocineb_config_defaults() -> raw::gpr_ocineb_config_t {
    unsafe { raw::gpr_ocineb_config_defaults() }
}

pub fn dimer_report_default() -> raw::gpr_dimer_report_t {
    let mut r: raw::gpr_dimer_report_t = unsafe { std::mem::zeroed() };
    r.struct_size = std::mem::size_of::<raw::gpr_dimer_report_t>();
    r
}

pub fn neb_report_default() -> raw::gpr_neb_report_t {
    let mut r: raw::gpr_neb_report_t = unsafe { std::mem::zeroed() };
    r.struct_size = std::mem::size_of::<raw::gpr_neb_report_t>();
    r
}

pub fn marginal_likelihood_report_default() -> raw::gpr_marginal_likelihood_report_t {
    unsafe { std::mem::zeroed() }
}

pub fn bq_fit_report_default() -> raw::gpr_bq_fit_report_t {
    unsafe { std::mem::zeroed() }
}

pub fn calibration_report_default() -> raw::gpr_calibration_report_t {
    unsafe { std::mem::zeroed() }
}

/// Kernel family used by scalar Gaussian-process Bayesian quadrature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BqKernel {
    SquaredExponential,
    Matern32Product,
    Matern52Product,
    Matern32Isotropic,
    Matern52Isotropic,
}

impl BqKernel {
    fn as_raw(self) -> raw::gpr_bq_kernel_t {
        match self {
            Self::SquaredExponential => raw::gpr_bq_kernel_t_GPR_BQ_KERNEL_SE,
            Self::Matern32Product => raw::gpr_bq_kernel_t_GPR_BQ_KERNEL_MATERN32_PRODUCT,
            Self::Matern52Product => raw::gpr_bq_kernel_t_GPR_BQ_KERNEL_MATERN52_PRODUCT,
            Self::Matern32Isotropic => raw::gpr_bq_kernel_t_GPR_BQ_KERNEL_MATERN32_ISOTROPIC,
            Self::Matern52Isotropic => raw::gpr_bq_kernel_t_GPR_BQ_KERNEL_MATERN52_ISOTROPIC,
        }
    }

    fn from_raw(value: raw::gpr_bq_kernel_t) -> Self {
        match value {
            raw::gpr_bq_kernel_t_GPR_BQ_KERNEL_MATERN32_PRODUCT => Self::Matern32Product,
            raw::gpr_bq_kernel_t_GPR_BQ_KERNEL_MATERN52_PRODUCT => Self::Matern52Product,
            raw::gpr_bq_kernel_t_GPR_BQ_KERNEL_MATERN32_ISOTROPIC => Self::Matern32Isotropic,
            raw::gpr_bq_kernel_t_GPR_BQ_KERNEL_MATERN52_ISOTROPIC => Self::Matern52Isotropic,
            _ => Self::SquaredExponential,
        }
    }
}

/// Hyperparameter treatment used by Bayesian quadrature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BqHyperMode {
    Fixed,
    MarginalLikelihood,
    Map,
    TpMarginal,
    Marginalized,
}

impl BqHyperMode {
    fn as_raw(self) -> raw::gpr_bq_hyper_mode_t {
        match self {
            Self::Fixed => raw::gpr_bq_hyper_mode_t_GPR_BQ_HYPER_FIXED,
            Self::MarginalLikelihood => raw::gpr_bq_hyper_mode_t_GPR_BQ_HYPER_ML,
            Self::Map => raw::gpr_bq_hyper_mode_t_GPR_BQ_HYPER_MAP,
            Self::TpMarginal => raw::gpr_bq_hyper_mode_t_GPR_BQ_HYPER_TP_MARGINAL,
            Self::Marginalized => raw::gpr_bq_hyper_mode_t_GPR_BQ_HYPER_MARGINALIZED,
        }
    }

    fn from_raw(value: raw::gpr_bq_hyper_mode_t) -> Self {
        match value {
            raw::gpr_bq_hyper_mode_t_GPR_BQ_HYPER_FIXED => Self::Fixed,
            raw::gpr_bq_hyper_mode_t_GPR_BQ_HYPER_ML => Self::MarginalLikelihood,
            raw::gpr_bq_hyper_mode_t_GPR_BQ_HYPER_MAP => Self::Map,
            raw::gpr_bq_hyper_mode_t_GPR_BQ_HYPER_TP_MARGINAL => Self::TpMarginal,
            _ => Self::Marginalized,
        }
    }
}

/// Bayes-Sard mean model of a Bayesian quadrature handle. `FollowConfig` keeps
/// the `use_prior_mean` switch: constant when set, none otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BqBasis {
    FollowConfig,
    None,
    Constant,
    Affine,
}

impl BqBasis {
    fn as_raw(self) -> i32 {
        match self {
            Self::FollowConfig => raw::gpr_bq_basis_t_GPR_BQ_BASIS_FOLLOW_CONFIG as i32,
            Self::None => raw::gpr_bq_basis_t_GPR_BQ_BASIS_NONE as i32,
            Self::Constant => raw::gpr_bq_basis_t_GPR_BQ_BASIS_CONSTANT as i32,
            Self::Affine => raw::gpr_bq_basis_t_GPR_BQ_BASIS_AFFINE as i32,
        }
    }

    fn from_raw(value: i32) -> Result<Self> {
        match value {
            v if v == raw::gpr_bq_basis_t_GPR_BQ_BASIS_FOLLOW_CONFIG as i32 => {
                Ok(Self::FollowConfig)
            }
            v if v == raw::gpr_bq_basis_t_GPR_BQ_BASIS_NONE as i32 => Ok(Self::None),
            v if v == raw::gpr_bq_basis_t_GPR_BQ_BASIS_CONSTANT as i32 => Ok(Self::Constant),
            v if v == raw::gpr_bq_basis_t_GPR_BQ_BASIS_AFFINE as i32 => Ok(Self::Affine),
            other => Err(invalid_arg(&format!("unknown BQ basis value {other}"))),
        }
    }
}

/// Safe, owned form of `gpr_bq_config_t`.
#[derive(Debug, Clone, PartialEq)]
pub struct BqConfig {
    pub dimension: i32,
    pub kernel: BqKernel,
    pub ard: bool,
    pub hyper_mode: BqHyperMode,
    pub magn_sigma2: f64,
    pub lengthscale: f64,
    pub extra_sigma2: f64,
    pub optimize_extra_sigma2: bool,
    pub jitter_sigma2: f64,
    pub kappa_max: f64,
    pub use_prior_mean: bool,
    pub ls_prior_mu: f64,
    pub ls_prior_s2: f64,
    pub ls_prior_nu: f64,
    pub tp_hyperprior_a: f64,
    pub tp_hyperprior_b: f64,
    pub quad_nodes: i32,
    pub gl_max_panels: i32,
    pub max_iter: i32,
    pub tol_func: f64,
    pub tol_sol: f64,
    pub report_level: i32,
    pub interpolate_candidate_noise: bool,
}

impl BqConfig {
    fn as_raw(&self) -> raw::gpr_bq_config_t {
        raw::gpr_bq_config_t {
            dimension: self.dimension,
            kernel: self.kernel.as_raw(),
            ard: i32::from(self.ard),
            hyper_mode: self.hyper_mode.as_raw(),
            magn_sigma2: self.magn_sigma2,
            lengthscale: self.lengthscale,
            extra_sigma2: self.extra_sigma2,
            optimize_extra_sigma2: i32::from(self.optimize_extra_sigma2),
            jitter_sigma2: self.jitter_sigma2,
            kappa_max: self.kappa_max,
            use_prior_mean: i32::from(self.use_prior_mean),
            ls_prior_mu: self.ls_prior_mu,
            ls_prior_s2: self.ls_prior_s2,
            ls_prior_nu: self.ls_prior_nu,
            tp_hyperprior_a: self.tp_hyperprior_a,
            tp_hyperprior_b: self.tp_hyperprior_b,
            quad_nodes: self.quad_nodes,
            gl_max_panels: self.gl_max_panels,
            max_iter: self.max_iter,
            tol_func: self.tol_func,
            tol_sol: self.tol_sol,
            report_level: self.report_level,
            interpolate_candidate_noise: i32::from(self.interpolate_candidate_noise),
        }
    }
}

impl Default for BqConfig {
    fn default() -> Self {
        let c = unsafe { raw::gpr_bq_config_defaults() };
        Self {
            dimension: c.dimension,
            kernel: BqKernel::from_raw(c.kernel),
            ard: c.ard != 0,
            hyper_mode: BqHyperMode::from_raw(c.hyper_mode),
            magn_sigma2: c.magn_sigma2,
            lengthscale: c.lengthscale,
            extra_sigma2: c.extra_sigma2,
            optimize_extra_sigma2: c.optimize_extra_sigma2 != 0,
            jitter_sigma2: c.jitter_sigma2,
            kappa_max: c.kappa_max,
            use_prior_mean: c.use_prior_mean != 0,
            ls_prior_mu: c.ls_prior_mu,
            ls_prior_s2: c.ls_prior_s2,
            ls_prior_nu: c.ls_prior_nu,
            tp_hyperprior_a: c.tp_hyperprior_a,
            tp_hyperprior_b: c.tp_hyperprior_b,
            quad_nodes: c.quad_nodes,
            gl_max_panels: c.gl_max_panels,
            max_iter: c.max_iter,
            tol_func: c.tol_func,
            tol_sol: c.tol_sol,
            report_level: c.report_level,
            interpolate_candidate_noise: c.interpolate_candidate_noise != 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BqIntegral {
    pub mean: f64,
    pub variance: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BqCumulative {
    /// One entry per upper limit.
    pub mean: Vec<f64>,
    /// Row-major `mean.len() x mean.len()` covariance matrix.
    pub covariance: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct BqLooScores {
    pub summary: raw::gpr_calibration_report_t,
    pub z_scores: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BqCandidateSelection {
    pub indices: Vec<i32>,
    pub reductions: Vec<f64>,
}

/// RAII wrapper for `gpr_bq_t`.
///
/// A call that builds a posterior (`train`, `train_bounded`, `append`,
/// `fit_hyperparameters`, and on a trained model `set_lengthscales`,
/// `set_magn_sigma2`, `set_extra_sigma2` and `set_basis`) returns an `Error`
/// whose `status` is `GPR_ERR_CHOLESKY` when the covariance does not factor
/// and `GPR_ERR_OPTIMIZER` when hyperparameter inference fails; the model
/// keeps its previous state.
pub struct BayesianQuadrature {
    ptr: raw::gpr_bq_t,
}

// Distinct handles have no shared mutable state. Error text is thread-local and
// copied into `Error` before each safe call returns.
unsafe impl Send for BayesianQuadrature {}

impl BayesianQuadrature {
    pub fn new(config: &BqConfig) -> Result<Self> {
        let config = config.as_raw();
        let ptr = unsafe { raw::gpr_bq_create(&config) };
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn new_1d(kernel: BqKernel, hyper_mode: BqHyperMode) -> Result<Self> {
        Self::new(&BqConfig {
            dimension: 1,
            kernel,
            hyper_mode,
            ..BqConfig::default()
        })
    }

    pub fn new_nd(
        dimension: usize,
        kernel: BqKernel,
        ard: bool,
        hyper_mode: BqHyperMode,
    ) -> Result<Self> {
        Self::new(&BqConfig {
            dimension: len_to_i32(dimension, "dimension")?,
            kernel,
            ard,
            hyper_mode,
            ..BqConfig::default()
        })
    }

    pub fn as_ptr(&self) -> raw::gpr_bq_t {
        self.ptr
    }

    pub fn reset(&mut self, config: &BqConfig) -> Result<()> {
        let config = config.as_raw();
        check(unsafe { raw::gpr_bq_reset(self.ptr, &config) })
    }

    pub fn dimension(&self) -> i32 {
        unsafe { raw::gpr_bq_dimension(self.ptr) }
    }

    pub fn n_observations(&self) -> i32 {
        unsafe { raw::gpr_bq_n_observations(self.ptr) }
    }

    pub fn n_lengthscales(&self) -> i32 {
        unsafe { raw::gpr_bq_n_lengthscales(self.ptr) }
    }

    fn matrix_shape(&self, values: &[f64], rows: i32, name: &str) -> Result<(usize, i32)> {
        let rows = dim_to_usize(rows, name)?;
        let dims = dim_to_usize(self.dimension(), "dimension")?;
        let expected = rows
            .checked_mul(dims)
            .ok_or_else(|| invalid_arg(&format!("{name} * dimension overflows")))?;
        if values.len() != expected {
            return Err(invalid_arg(&format!(
                "{name} buffer must contain exactly {expected} values"
            )));
        }
        Ok((rows, len_to_i32(dims, "dimension")?))
    }

    /// Train with one noise variance per observation (heteroscedastic noise).
    pub fn train(&mut self, x: &[f64], y: &[f64], noise_var: &[f64], n_obs: i32) -> Result<()> {
        let (rows, dims) = self.matrix_shape(x, n_obs, "n_obs")?;
        if y.len() != rows || noise_var.len() != rows {
            return Err(invalid_arg(
                "y and noise_var must each contain one value per observation",
            ));
        }
        check(unsafe {
            raw::gpr_bq_train_checked(
                self.ptr,
                x.as_ptr(),
                x.len(),
                y.as_ptr(),
                y.len(),
                noise_var.as_ptr(),
                noise_var.len(),
                n_obs,
                dims,
            )
        })
    }

    pub fn train_1d(&mut self, x: &[f64], y: &[f64], noise_var: &[f64]) -> Result<()> {
        if self.dimension() != 1 {
            return Err(invalid_arg("train_1d requires a one-dimensional model"));
        }
        self.train(x, y, noise_var, len_to_i32(x.len(), "observations")?)
    }

    /// Train on an explicit integration box. `lower[d] < upper[d]`, and every
    /// training coordinate lies in the closed interval.
    pub fn train_bounded(
        &mut self,
        x: &[f64],
        y: &[f64],
        noise_var: &[f64],
        lower: &[f64],
        upper: &[f64],
        n_obs: i32,
    ) -> Result<()> {
        let (rows, dims) = self.matrix_shape(x, n_obs, "n_obs")?;
        if y.len() != rows || noise_var.len() != rows {
            return Err(invalid_arg(
                "y and noise_var must each contain one value per observation",
            ));
        }
        if self.bounds_dimension(lower, upper)? != dims {
            return Err(invalid_arg("bounds dimension does not match the design"));
        }
        check(unsafe {
            raw::gpr_bq_train_bounded_checked(
                self.ptr,
                x.as_ptr(),
                x.len(),
                y.as_ptr(),
                y.len(),
                noise_var.as_ptr(),
                noise_var.len(),
                lower.as_ptr(),
                lower.len(),
                upper.as_ptr(),
                upper.len(),
                n_obs,
                dims,
            )
        })
    }

    pub fn train_bounded_1d(
        &mut self,
        x: &[f64],
        y: &[f64],
        noise_var: &[f64],
        lower: f64,
        upper: f64,
    ) -> Result<()> {
        if self.dimension() != 1 {
            return Err(invalid_arg(
                "train_bounded_1d requires a one-dimensional model",
            ));
        }
        self.train_bounded(
            x,
            y,
            noise_var,
            &[lower],
            &[upper],
            len_to_i32(x.len(), "observations")?,
        )
    }

    pub fn append(
        &mut self,
        x: &[f64],
        y: &[f64],
        noise_var: &[f64],
        n_new: i32,
        refit: bool,
    ) -> Result<()> {
        let (rows, dims) = self.matrix_shape(x, n_new, "n_new")?;
        if y.len() != rows || noise_var.len() != rows {
            return Err(invalid_arg(
                "y and noise_var must each contain one value per new observation",
            ));
        }
        check(unsafe {
            raw::gpr_bq_append_checked(
                self.ptr,
                x.as_ptr(),
                x.len(),
                y.as_ptr(),
                y.len(),
                noise_var.as_ptr(),
                noise_var.len(),
                n_new,
                dims,
                i32::from(refit),
            )
        })
    }

    pub fn fit_hyperparameters(
        &mut self,
        mode: BqHyperMode,
    ) -> Result<(raw::gpr_bq_fit_report_t, Vec<f64>)> {
        let count = dim_to_usize(self.n_lengthscales(), "n_lengthscales")?;
        let mut report = bq_fit_report_default();
        let mut lengthscales = vec![0.0; count];
        check(unsafe {
            raw::gpr_bq_fit_hyperparameters_checked(
                self.ptr,
                mode.as_raw(),
                &mut report,
                lengthscales.as_mut_ptr(),
                lengthscales.len(),
            )
        })?;
        Ok((report, lengthscales))
    }

    pub fn lengthscales(&self) -> Result<Vec<f64>> {
        let count = dim_to_usize(self.n_lengthscales(), "n_lengthscales")?;
        let mut out = vec![0.0; count];
        check(unsafe {
            raw::gpr_bq_get_lengthscales_checked(self.ptr, out.as_mut_ptr(), out.len())
        })?;
        Ok(out)
    }

    pub fn set_lengthscales(&mut self, values: &[f64]) -> Result<()> {
        check(unsafe {
            raw::gpr_bq_set_lengthscales_checked(self.ptr, values.as_ptr(), values.len())
        })
    }

    pub fn magn_sigma2(&self) -> Result<f64> {
        let mut out = 0.0;
        check(unsafe { raw::gpr_bq_get_magn_sigma2(self.ptr, &mut out) })?;
        Ok(out)
    }

    pub fn set_magn_sigma2(&mut self, value: f64) -> Result<()> {
        check(unsafe { raw::gpr_bq_set_magn_sigma2(self.ptr, value) })
    }

    pub fn extra_sigma2(&self) -> Result<f64> {
        let mut out = 0.0;
        check(unsafe { raw::gpr_bq_get_extra_sigma2(self.ptr, &mut out) })?;
        Ok(out)
    }

    pub fn set_extra_sigma2(&mut self, value: f64) -> Result<()> {
        check(unsafe { raw::gpr_bq_set_extra_sigma2(self.ptr, value) })
    }

    pub fn predict_batch(
        &self,
        queries: &[f64],
        n_queries: i32,
        with_variance: bool,
    ) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
        let (rows, dims) = self.matrix_shape(queries, n_queries, "n_queries")?;
        let mut mean = vec![0.0; rows];
        let mut variance = with_variance.then(|| vec![0.0; rows]);
        let (var_ptr, var_len) = variance
            .as_mut()
            .map_or((ptr::null_mut(), 0), |v| (v.as_mut_ptr(), v.len()));
        check(unsafe {
            raw::gpr_bq_predict_batch_checked(
                self.ptr,
                queries.as_ptr(),
                queries.len(),
                mean.as_mut_ptr(),
                mean.len(),
                var_ptr,
                var_len,
                n_queries,
                dims,
            )
        })?;
        Ok((mean, variance))
    }

    fn bounds_dimension(&self, lower: &[f64], upper: &[f64]) -> Result<i32> {
        let dims = dim_to_usize(self.dimension(), "dimension")?;
        if lower.len() != dims || upper.len() != dims {
            return Err(invalid_arg(
                "lower and upper must each match the model dimension",
            ));
        }
        len_to_i32(dims, "dimension")
    }

    pub fn kernel_mean(
        &self,
        lower: &[f64],
        upper: &[f64],
        points: &[f64],
        n_points: i32,
    ) -> Result<Vec<f64>> {
        let dims = self.bounds_dimension(lower, upper)?;
        let (rows, _) = self.matrix_shape(points, n_points, "n_points")?;
        let mut out = vec![0.0; rows];
        check(unsafe {
            raw::gpr_bq_kernel_mean_checked(
                self.ptr,
                lower.as_ptr(),
                lower.len(),
                upper.as_ptr(),
                upper.len(),
                points.as_ptr(),
                points.len(),
                n_points,
                dims,
                out.as_mut_ptr(),
                out.len(),
            )
        })?;
        Ok(out)
    }

    pub fn kernel_mean_training(&self, lower: &[f64], upper: &[f64]) -> Result<Vec<f64>> {
        let dims = self.bounds_dimension(lower, upper)?;
        let count = dim_to_usize(self.n_observations(), "n_observations")?;
        let mut out = vec![0.0; count];
        check(unsafe {
            raw::gpr_bq_kernel_mean_checked(
                self.ptr,
                lower.as_ptr(),
                lower.len(),
                upper.as_ptr(),
                upper.len(),
                ptr::null(),
                0,
                len_to_i32(count, "observations")?,
                dims,
                out.as_mut_ptr(),
                out.len(),
            )
        })?;
        Ok(out)
    }

    pub fn kernel_double_integral(&self, lower: &[f64], upper: &[f64]) -> Result<f64> {
        let dims = self.bounds_dimension(lower, upper)?;
        let mut out = 0.0;
        check(unsafe {
            raw::gpr_bq_kernel_double_integral_checked(
                self.ptr,
                lower.as_ptr(),
                lower.len(),
                upper.as_ptr(),
                upper.len(),
                dims,
                &mut out,
            )
        })?;
        Ok(out)
    }

    pub fn integrate(&self, lower: &[f64], upper: &[f64]) -> Result<BqIntegral> {
        let dims = self.bounds_dimension(lower, upper)?;
        let (mut mean, mut variance) = (0.0, 0.0);
        check(unsafe {
            raw::gpr_bq_integrate_checked(
                self.ptr,
                lower.as_ptr(),
                lower.len(),
                upper.as_ptr(),
                upper.len(),
                dims,
                &mut mean,
                &mut variance,
            )
        })?;
        Ok(BqIntegral { mean, variance })
    }

    pub fn integrate_1d(&self, lower: f64, upper: f64) -> Result<BqIntegral> {
        if self.dimension() != 1 {
            return Err(invalid_arg("integrate_1d requires a one-dimensional model"));
        }
        self.integrate(&[lower], &[upper])
    }

    pub fn integrate_report(
        &self,
        lower: &[f64],
        upper: &[f64],
    ) -> Result<raw::gpr_bq_integral_report_t> {
        let dims = self.bounds_dimension(lower, upper)?;
        let mut report = unsafe { std::mem::zeroed() };
        check(unsafe {
            raw::gpr_bq_integrate_report_checked(
                self.ptr,
                lower.as_ptr(),
                lower.len(),
                upper.as_ptr(),
                upper.len(),
                dims,
                &mut report,
            )
        })?;
        Ok(report)
    }

    pub fn set_basis(&self, basis: BqBasis) -> Result<()> {
        check(unsafe { raw::gpr_bq_set_basis(self.ptr, basis.as_raw()) })
    }

    pub fn basis(&self) -> Result<BqBasis> {
        let mut basis = 0;
        check(unsafe { raw::gpr_bq_get_basis(self.ptr, &mut basis) })?;
        BqBasis::from_raw(basis)
    }

    pub fn integrate_measure(
        &self,
        kind: i32,
        lower: &[f64],
        upper: &[f64],
        mean: &[f64],
        covariance: &[f64],
    ) -> Result<(f64, f64, f64)> {
        let dims = if kind == raw::gpr_bq_measure_kind_t_GPR_BQ_MEASURE_GAUSSIAN as i32 {
            mean.len() as i32
        } else {
            lower.len() as i32
        };
        let (mut integral, mut variance, mut mass) = (0.0, 0.0, 0.0);
        check(unsafe {
            raw::gpr_bq_integrate_measure_checked(
                self.ptr,
                kind,
                lower.as_ptr(),
                lower.len(),
                upper.as_ptr(),
                upper.len(),
                mean.as_ptr(),
                mean.len(),
                covariance.as_ptr(),
                covariance.len(),
                dims,
                &mut integral,
                &mut variance,
                &mut mass,
            )
        })?;
        Ok((integral, variance, mass))
    }

    pub fn integrate_uncertainty(
        &self,
        kind: i32,
        lower: &[f64],
        upper: &[f64],
        mean: &[f64],
        covariance: &[f64],
    ) -> Result<raw::gpr_bq_uncertainty_t> {
        let dims = if kind == raw::gpr_bq_measure_kind_t_GPR_BQ_MEASURE_GAUSSIAN as i32 {
            mean.len() as i32
        } else {
            lower.len() as i32
        };
        let mut report = unsafe { std::mem::zeroed() };
        check(unsafe {
            raw::gpr_bq_integrate_uncertainty_checked(
                self.ptr,
                kind,
                lower.as_ptr(),
                lower.len(),
                upper.as_ptr(),
                upper.len(),
                mean.as_ptr(),
                mean.len(),
                covariance.as_ptr(),
                covariance.len(),
                dims,
                &mut report,
            )
        })?;
        Ok(report)
    }

    pub fn integrate_cumulative(
        &self,
        lower: &[f64],
        upper_limits: &[f64],
        n_limits: i32,
    ) -> Result<BqCumulative> {
        let dims = dim_to_usize(self.dimension(), "dimension")?;
        if lower.len() != dims {
            return Err(invalid_arg("lower must match the model dimension"));
        }
        let limits = dim_to_usize(n_limits, "n_limits")?;
        let expected = limits
            .checked_mul(dims)
            .ok_or_else(|| invalid_arg("n_limits * dimension overflows"))?;
        if upper_limits.len() != expected {
            return Err(invalid_arg(
                "upper_limits must contain n_limits rows of model dimension",
            ));
        }
        let covariance_len = limits
            .checked_mul(limits)
            .ok_or_else(|| invalid_arg("cumulative covariance size overflows"))?;
        let mut mean = vec![0.0; limits];
        let mut covariance = vec![0.0; covariance_len];
        check(unsafe {
            raw::gpr_bq_integrate_cumulative_checked(
                self.ptr,
                lower.as_ptr(),
                lower.len(),
                upper_limits.as_ptr(),
                upper_limits.len(),
                n_limits,
                len_to_i32(dims, "dimension")?,
                mean.as_mut_ptr(),
                mean.len(),
                covariance.as_mut_ptr(),
                covariance.len(),
            )
        })?;
        Ok(BqCumulative { mean, covariance })
    }

    pub fn integrate_cumulative_1d(
        &self,
        lower: f64,
        upper_limits: &[f64],
    ) -> Result<BqCumulative> {
        if self.dimension() != 1 {
            return Err(invalid_arg(
                "integrate_cumulative_1d requires a one-dimensional model",
            ));
        }
        self.integrate_cumulative(
            &[lower],
            upper_limits,
            len_to_i32(upper_limits.len(), "limits")?,
        )
    }

    pub fn sample_cumulative(
        &self,
        lower: &[f64],
        upper_limits: &[f64],
        n_limits: i32,
        n_draws: i32,
        seed: u64,
    ) -> Result<Vec<f64>> {
        let dims = dim_to_usize(self.dimension(), "dimension")?;
        let limits = dim_to_usize(n_limits, "n_limits")?;
        let draws = dim_to_usize(n_draws, "n_draws")?;
        let limits_extent = limits
            .checked_mul(dims)
            .ok_or_else(|| invalid_arg("n_limits * dimension overflows"))?;
        if lower.len() != dims || upper_limits.len() != limits_extent {
            return Err(invalid_arg(
                "cumulative bounds do not match n_limits and model dimension",
            ));
        }
        let mut out = vec![
            0.0;
            limits
                .checked_mul(draws)
                .ok_or_else(|| invalid_arg("sample output size overflows"))?
        ];
        check(unsafe {
            raw::gpr_bq_sample_cumulative_checked(
                self.ptr,
                lower.as_ptr(),
                lower.len(),
                upper_limits.as_ptr(),
                upper_limits.len(),
                n_limits,
                len_to_i32(dims, "dimension")?,
                n_draws,
                seed,
                out.as_mut_ptr(),
                out.len(),
            )
        })?;
        Ok(out)
    }

    pub fn sample_cumulative_1d(
        &self,
        lower: f64,
        upper_limits: &[f64],
        n_draws: i32,
        seed: u64,
    ) -> Result<Vec<f64>> {
        if self.dimension() != 1 {
            return Err(invalid_arg(
                "sample_cumulative_1d requires a one-dimensional model",
            ));
        }
        self.sample_cumulative(
            &[lower],
            upper_limits,
            len_to_i32(upper_limits.len(), "limits")?,
            n_draws,
            seed,
        )
    }

    /// Score candidates using model-configured noise (including interpolation
    /// when enabled) for `None`, or the supplied per-candidate override.
    pub fn candidate_variance_reduction(
        &self,
        lower: &[f64],
        upper: &[f64],
        candidates: &[f64],
        n_candidates: i32,
        candidate_noise: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        let dims = self.bounds_dimension(lower, upper)?;
        let (rows, _) = self.matrix_shape(candidates, n_candidates, "n_candidates")?;
        if candidate_noise.is_some_and(|noise| noise.len() != rows) {
            return Err(invalid_arg(
                "candidate noise override must contain one value per candidate",
            ));
        }
        let (noise_ptr, noise_len) =
            candidate_noise.map_or((ptr::null(), 0), |v| (v.as_ptr(), v.len()));
        let mut out = vec![0.0; rows];
        check(unsafe {
            raw::gpr_bq_candidate_variance_reduction_checked(
                self.ptr,
                lower.as_ptr(),
                lower.len(),
                upper.as_ptr(),
                upper.len(),
                candidates.as_ptr(),
                candidates.len(),
                noise_ptr,
                noise_len,
                n_candidates,
                dims,
                out.as_mut_ptr(),
                out.len(),
            )
        })?;
        Ok(out)
    }

    pub fn candidate_variance_reduction_1d(
        &self,
        lower: f64,
        upper: f64,
        candidates: &[f64],
        candidate_noise: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        if self.dimension() != 1 {
            return Err(invalid_arg(
                "candidate_variance_reduction_1d requires a one-dimensional model",
            ));
        }
        self.candidate_variance_reduction(
            &[lower],
            &[upper],
            candidates,
            len_to_i32(candidates.len(), "candidates")?,
            candidate_noise,
        )
    }

    /// Select a batch using model-configured noise (including interpolation
    /// when enabled) for `None`, or the supplied per-candidate override.
    pub fn select_batch_candidates(
        &self,
        lower: &[f64],
        upper: &[f64],
        candidates: &[f64],
        n_candidates: i32,
        candidate_noise: Option<&[f64]>,
        batch_size: i32,
    ) -> Result<BqCandidateSelection> {
        let dims = self.bounds_dimension(lower, upper)?;
        let (rows, _) = self.matrix_shape(candidates, n_candidates, "n_candidates")?;
        if candidate_noise.is_some_and(|noise| noise.len() != rows) {
            return Err(invalid_arg(
                "candidate noise override must contain one value per candidate",
            ));
        }
        let batch = dim_to_usize(batch_size, "batch_size")?;
        if batch > rows {
            return Err(invalid_arg("batch_size exceeds n_candidates"));
        }
        let (noise_ptr, noise_len) =
            candidate_noise.map_or((ptr::null(), 0), |v| (v.as_ptr(), v.len()));
        let mut indices = vec![0; batch];
        let mut reductions = vec![0.0; batch];
        check(unsafe {
            raw::gpr_bq_select_batch_candidates_checked(
                self.ptr,
                lower.as_ptr(),
                lower.len(),
                upper.as_ptr(),
                upper.len(),
                candidates.as_ptr(),
                candidates.len(),
                noise_ptr,
                noise_len,
                n_candidates,
                dims,
                batch_size,
                indices.as_mut_ptr(),
                indices.len(),
                reductions.as_mut_ptr(),
                reductions.len(),
            )
        })?;
        Ok(BqCandidateSelection {
            indices,
            reductions,
        })
    }

    pub fn calibrate_loo(&self, nominal_probability: f64) -> Result<raw::gpr_calibration_report_t> {
        let mut report = calibration_report_default();
        check(unsafe {
            raw::gpr_bq_calibrate_loo_checked(self.ptr, nominal_probability, &mut report)
        })?;
        Ok(report)
    }

    pub fn calibrate_loo_scores(&self, nominal_probability: f64) -> Result<BqLooScores> {
        let count = dim_to_usize(self.n_observations(), "n_observations")?;
        let mut report: raw::gpr_bq_loo_report_t = unsafe { std::mem::zeroed() };
        let mut z_scores = vec![0.0; count];
        check(unsafe {
            raw::gpr_bq_calibrate_loo_scores_checked(
                self.ptr,
                nominal_probability,
                &mut report,
                z_scores.as_mut_ptr(),
                z_scores.len(),
            )
        })?;
        let written = report.z_score_count.min(z_scores.len());
        z_scores.truncate(written);
        Ok(BqLooScores {
            summary: report.summary,
            z_scores,
        })
    }
}

impl Drop for BayesianQuadrature {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { raw::gpr_bq_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// Defaults of `gpr_fes_config_t` (squared exponential, shared length scale).
pub fn fes_config_defaults() -> Result<raw::gpr_fes_config_t> {
    let mut config: raw::gpr_fes_config_t = unsafe { std::mem::zeroed() };
    check(unsafe {
        raw::gpr_fes_config_init(&mut config, std::mem::size_of::<raw::gpr_fes_config_t>())
    })?;
    Ok(config)
}

/// Defaults of `gpr_fes_rate_config_t`; `beta` starts at 0 and must be set
/// before a rate call.
pub fn fes_rate_config_defaults() -> Result<raw::gpr_fes_rate_config_t> {
    let mut config: raw::gpr_fes_rate_config_t = unsafe { std::mem::zeroed() };
    check(unsafe {
        raw::gpr_fes_rate_config_init(
            &mut config,
            std::mem::size_of::<raw::gpr_fes_rate_config_t>(),
        )
    })?;
    Ok(config)
}

/// Noise variances from relative sample weights (an approximation; see
/// `gpr_fes_noise_from_weights_checked`).
pub fn fes_noise_from_weights(
    weights: &[f64],
    reference_variance: f64,
    min_relative_weight: f64,
) -> Result<Vec<f64>> {
    let mut noise = vec![0.0; weights.len()];
    check(unsafe {
        raw::gpr_fes_noise_from_weights_checked(
            weights.as_ptr(),
            weights.len(),
            reference_variance,
            min_relative_weight,
            noise.as_mut_ptr(),
            noise.len(),
            len_to_i32(weights.len(), "weights")?,
        )
    })?;
    Ok(noise)
}

/// Observed gradients of F: row-major `n_obs x dimension` values and noise
/// variances, and one presence flag per row.
pub struct FesGradients<'a> {
    pub grad_f: &'a [f64],
    pub noise_var: &'a [f64],
    pub present: &'a [bool],
}

/// Owner of a `gpr_fes_t`, a Gaussian process over a free energy on
/// collective variables. Arrays are row-major, one row per point.
pub struct FreeEnergySurrogate {
    ptr: raw::gpr_fes_t,
}

unsafe impl Send for FreeEnergySurrogate {}

impl FreeEnergySurrogate {
    /// `grad_noise_var` holds one variance per coordinate added to each
    /// observed gradient component; `None` lets the library divide the value
    /// noise by the squared spread of the training points along each
    /// coordinate.
    pub fn new(
        dimension: i32,
        model_config: &raw::gpr_model_config_t,
        config: &raw::gpr_fes_config_t,
        grad_noise_var: Option<&[f64]>,
    ) -> Result<Self> {
        let (noise_ptr, noise_len) = match grad_noise_var {
            Some(noise) => (noise.as_ptr(), noise.len()),
            None => (std::ptr::null(), 0),
        };
        let ptr = unsafe {
            raw::gpr_fes_create(dimension, model_config, config, noise_ptr, noise_len)
        };
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn as_ptr(&self) -> raw::gpr_fes_t {
        self.ptr
    }

    pub fn dimension(&self) -> i32 {
        unsafe { raw::gpr_fes_dimension(self.ptr) }
    }

    pub fn n_observations(&self) -> i32 {
        unsafe { raw::gpr_fes_n_observations(self.ptr) }
    }

    pub fn train(
        &mut self,
        s: &[f64],
        f: &[f64],
        f_noise_var: Option<&[f64]>,
        gradients: Option<FesGradients<'_>>,
    ) -> Result<()> {
        let n_obs = len_to_i32(f.len(), "F")?;
        let (noise_ptr, noise_len) =
            f_noise_var.map_or((ptr::null(), 0), |v| (v.as_ptr(), v.len()));
        let flags: Vec<u8> = gradients
            .as_ref()
            .map_or_else(Vec::new, |g| g.present.iter().map(|&p| u8::from(p)).collect());
        let (grad_ptr, grad_len, grad_noise_ptr, grad_noise_len, flag_ptr) = match &gradients {
            Some(g) => (
                g.grad_f.as_ptr(),
                g.grad_f.len(),
                g.noise_var.as_ptr(),
                g.noise_var.len(),
                flags.as_ptr(),
            ),
            None => (ptr::null(), 0, ptr::null(), 0, ptr::null()),
        };
        check(unsafe {
            raw::gpr_fes_train_checked(
                self.ptr,
                s.as_ptr(),
                s.len(),
                f.as_ptr(),
                f.len(),
                noise_ptr,
                noise_len,
                grad_ptr,
                grad_len,
                grad_noise_ptr,
                grad_noise_len,
                flag_ptr,
                flags.len(),
                n_obs,
                self.dimension(),
            )
        })
    }

    /// Posterior mean of F, its gradient and the latent variance of F.
    pub fn predict(
        &self,
        s_query: &[f64],
        n_queries: i32,
        with_gradient: bool,
        with_variance: bool,
    ) -> Result<(Vec<f64>, Option<Vec<f64>>, Option<Vec<f64>>)> {
        let rows = dim_to_usize(n_queries, "n_queries")?;
        let dims = dim_to_usize(self.dimension(), "dimension")?;
        let mut mean = vec![0.0; rows];
        let mut gradient = with_gradient.then(|| vec![0.0; rows * dims]);
        let mut variance = with_variance.then(|| vec![0.0; rows]);
        let (grad_ptr, grad_len) = gradient
            .as_mut()
            .map_or((ptr::null_mut(), 0), |v| (v.as_mut_ptr(), v.len()));
        let (var_ptr, var_len) = variance
            .as_mut()
            .map_or((ptr::null_mut(), 0), |v| (v.as_mut_ptr(), v.len()));
        check(unsafe {
            raw::gpr_fes_predict_batch_checked(
                self.ptr,
                s_query.as_ptr(),
                s_query.len(),
                mean.as_mut_ptr(),
                mean.len(),
                grad_ptr,
                grad_len,
                var_ptr,
                var_len,
                n_queries,
                self.dimension(),
            )
        })?;
        Ok((mean, gradient, variance))
    }

    /// `diffusion` holds the diagonal of the diffusion tensor, one entry per
    /// collective variable.
    pub fn rate_path(
        &self,
        path: &[f64],
        n_path: i32,
        reactant_index: i32,
        product_index: i32,
        diffusion: &[f64],
        config: &raw::gpr_fes_rate_config_t,
    ) -> Result<raw::gpr_fes_rate_report_t> {
        let mut report: raw::gpr_fes_rate_report_t = unsafe { std::mem::zeroed() };
        report.struct_size = std::mem::size_of::<raw::gpr_fes_rate_report_t>();
        check(unsafe {
            raw::gpr_fes_rate_path_checked(
                self.ptr,
                path.as_ptr(),
                path.len(),
                n_path,
                self.dimension(),
                reactant_index,
                product_index,
                diffusion.as_ptr(),
                diffusion.len(),
                config,
                &mut report,
            )
        })?;
        Ok(report)
    }
}

impl Drop for FreeEnergySurrogate {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { raw::gpr_fes_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// RAII wrapper for `gpr_atoms_t`.
pub struct Atoms {
    ptr: raw::gpr_atoms_t,
}

impl Atoms {
    pub fn simple(n_atoms: i32) -> Result<Self> {
        let ptr = unsafe { raw::gpr_atoms_create_simple(n_atoms) };
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn create(config: &raw::gpr_atoms_config_t) -> Result<Self> {
        let ptr = unsafe { raw::gpr_atoms_create(config) };
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn as_ptr(&self) -> raw::gpr_atoms_t {
        self.ptr
    }

    pub fn n_moving(&self) -> i32 {
        unsafe { raw::gpr_atoms_n_moving(self.ptr) }
    }

    pub fn n_pairtypes(&self) -> i32 {
        unsafe { raw::gpr_atoms_n_pairtypes(self.ptr) }
    }
}

impl Drop for Atoms {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { raw::gpr_atoms_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// RAII wrapper for `gpr_potential_t`.
pub struct Potential {
    ptr: raw::gpr_potential_t,
}

impl Potential {
    /// Wrap a raw C `gpr_force_fn`.
    ///
    /// # Safety
    /// `user_data` must remain valid for the lifetime of the returned `Potential`.
    pub unsafe fn from_force_raw(
        fn_ptr: raw::gpr_force_fn,
        user_data: *mut c_void,
    ) -> Result<Self> {
        let ptr = raw::gpr_potential_from_force(fn_ptr, user_data);
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr })
        }
    }

    /// Wrap a raw C `gpr_force_with_uncertainty_fn`.
    ///
    /// # Safety
    /// `user_data` must remain valid for the lifetime of the returned `Potential`.
    pub unsafe fn from_force_with_uncertainty_raw(
        fn_ptr: raw::gpr_force_with_uncertainty_fn,
        user_data: *mut c_void,
    ) -> Result<Self> {
        let ptr = raw::gpr_potential_from_force_with_uncertainty(fn_ptr, user_data);
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn as_ptr(&self) -> raw::gpr_potential_t {
        self.ptr
    }

    /// A potential named in the registry. `parameters` is key=value text.
    /// An unknown name or an engine that fails to load is an error.
    pub fn from_name(name: &str, parameters: &str) -> Result<Self> {
        let name = to_cstring(name)?;
        let parameters = to_cstring(parameters)?;
        let ptr = unsafe { raw::gpr_potential_from_name(name.as_ptr(), parameters.as_ptr()) };
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn force(
        &self,
        n_atoms: c_long,
        positions: &[f64],
        atomic_nrs: &[i32],
        forces: &mut [f64],
        box_cell: Option<&[f64; 9]>,
    ) -> Result<(f64, f64)> {
        let n = long_to_usize(n_atoms, "n_atoms")?;
        let n_coords = n
            .checked_mul(3)
            .ok_or_else(|| invalid_arg("n_atoms * 3 overflows"))?;
        if positions.len() < n_coords || forces.len() < n_coords || atomic_nrs.len() < n {
            return Err(invalid_arg("buffer length smaller than n_atoms"));
        }
        let mut energy = 0.0f64;
        let mut energy_noise_rms = 0.0f64;
        let zero_box = [0.0f64; 9];
        let box_ptr = box_cell.unwrap_or(&zero_box).as_ptr();
        check(unsafe {
            raw::gpr_potential_force(
                self.ptr,
                n_atoms,
                positions.as_ptr(),
                atomic_nrs.as_ptr(),
                forces.as_mut_ptr(),
                &mut energy,
                &mut energy_noise_rms,
                box_ptr,
            )
        })?;
        Ok((energy, energy_noise_rms))
    }

    pub fn force_with_uncertainty(
        &self,
        n_atoms: c_long,
        positions: &[f64],
        atomic_nrs: &[i32],
        forces: &mut [f64],
        box_cell: Option<&[f64; 9]>,
    ) -> Result<(f64, f64, f64)> {
        let n = long_to_usize(n_atoms, "n_atoms")?;
        let n_coords = n
            .checked_mul(3)
            .ok_or_else(|| invalid_arg("n_atoms * 3 overflows"))?;
        if positions.len() < n_coords || forces.len() < n_coords || atomic_nrs.len() < n {
            return Err(invalid_arg("buffer length smaller than n_atoms"));
        }
        let mut energy = 0.0f64;
        let mut energy_noise_rms = 0.0f64;
        let mut force_noise_rms = 0.0f64;
        let zero_box = [0.0f64; 9];
        let box_ptr = box_cell.unwrap_or(&zero_box).as_ptr();
        check(unsafe {
            raw::gpr_potential_force_with_uncertainty(
                self.ptr,
                n_atoms,
                positions.as_ptr(),
                atomic_nrs.as_ptr(),
                forces.as_mut_ptr(),
                &mut energy,
                &mut energy_noise_rms,
                &mut force_noise_rms,
                box_ptr,
            )
        })?;
        Ok((energy, energy_noise_rms, force_noise_rms))
    }
}

impl Drop for Potential {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { raw::gpr_potential_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// RAII wrapper for `gpr_model_t`.
pub struct Model {
    ptr: raw::gpr_model_t,
}

impl Model {
    pub fn create(model_type: raw::gpr_model_type_t) -> Result<Self> {
        let ptr = unsafe { raw::gpr_model_create(model_type) };
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn as_ptr(&self) -> raw::gpr_model_t {
        self.ptr
    }

    pub fn model_type(&self) -> raw::gpr_model_type_t {
        unsafe { raw::gpr_model_type(self.ptr) }
    }

    pub fn init(&mut self, config: &raw::gpr_model_config_t, atoms: &Atoms) -> Result<()> {
        check(unsafe { raw::gpr_model_init(self.ptr, config, atoms.as_ptr()) })
    }

    pub fn train(
        &mut self,
        r: &[f64],
        e: &[f64],
        g: &[f64],
        n_obs: i32,
        n_coords: i32,
    ) -> Result<()> {
        check(unsafe {
            raw::gpr_model_train_checked(
                self.ptr,
                r.as_ptr(),
                r.len(),
                e.as_ptr(),
                e.len(),
                g.as_ptr(),
                g.len(),
                n_obs,
                n_coords,
            )
        })
    }

    pub fn update(
        &mut self,
        r_new: &[f64],
        e_new: &[f64],
        g_new: &[f64],
        n_new: i32,
        n_coords: i32,
    ) -> Result<()> {
        check(unsafe {
            raw::gpr_model_update_checked(
                self.ptr,
                r_new.as_ptr(),
                r_new.len(),
                e_new.as_ptr(),
                e_new.len(),
                g_new.as_ptr(),
                g_new.len(),
                n_new,
                n_coords,
            )
        })
    }

    pub fn train_marginal_likelihood(
        &mut self,
        r: &[f64],
        e: &[f64],
        g: &[f64],
        n_obs: i32,
        n_coords: i32,
    ) -> Result<(raw::gpr_marginal_likelihood_report_t, Vec<f64>)> {
        let no = dim_to_usize(n_obs, "n_obs")?;
        let nc = dim_to_usize(n_coords, "n_coords")?;
        let needed = no
            .checked_mul(nc)
            .ok_or_else(|| invalid_arg("n_obs * n_coords overflows"))?;
        if r.len() != needed || e.len() != no || g.len() != needed {
            return Err(invalid_arg(
                "buffer lengths must exactly match n_obs and n_obs * n_coords",
            ));
        }
        let n_ls = self.n_lengthscales();
        if n_ls < 0 {
            return Err(last_error_err());
        }
        let n_ls_usize = dim_to_usize(n_ls, "n_lengthscales")?;
        let mut report = marginal_likelihood_report_default();
        let mut lengthscales = vec![0.0f64; n_ls_usize];
        check(unsafe {
            raw::gpr_model_train_marginal_likelihood_checked(
                self.ptr,
                r.as_ptr(),
                r.len(),
                e.as_ptr(),
                e.len(),
                g.as_ptr(),
                g.len(),
                n_obs,
                n_coords,
                &mut report,
                lengthscales.as_mut_ptr(),
                lengthscales.len(),
            )
        })?;
        Ok((report, lengthscales))
    }

    pub fn append_fixed(
        &mut self,
        r_new: &[f64],
        e_new: &[f64],
        g_new: &[f64],
        n_new: i32,
        n_coords: i32,
    ) -> Result<()> {
        let nn = dim_to_usize(n_new, "n_new")?;
        let nc = dim_to_usize(n_coords, "n_coords")?;
        let needed = nn
            .checked_mul(nc)
            .ok_or_else(|| invalid_arg("n_new * n_coords overflows"))?;
        if r_new.len() != needed || e_new.len() != nn || g_new.len() != needed {
            return Err(invalid_arg(
                "buffer lengths must exactly match n_new and n_new * n_coords",
            ));
        }
        check(unsafe {
            raw::gpr_model_append_fixed_checked(
                self.ptr,
                r_new.as_ptr(),
                r_new.len(),
                e_new.as_ptr(),
                e_new.len(),
                g_new.as_ptr(),
                g_new.len(),
                n_new,
                n_coords,
            )
        })
    }

    pub fn calibrate_forces(
        &self,
        r_holdout: &[f64],
        g_true: &[f64],
        n_holdout: i32,
        n_coords: i32,
        nominal_probability: f64,
    ) -> Result<raw::gpr_calibration_report_t> {
        let nh = dim_to_usize(n_holdout, "n_holdout")?;
        let nc = dim_to_usize(n_coords, "n_coords")?;
        let needed = nh
            .checked_mul(nc)
            .ok_or_else(|| invalid_arg("n_holdout * n_coords overflows"))?;
        if r_holdout.len() != needed || g_true.len() != needed {
            return Err(invalid_arg(
                "buffer lengths must exactly match n_holdout * n_coords",
            ));
        }
        let mut report = calibration_report_default();
        check(unsafe {
            raw::gpr_model_calibrate_forces_checked(
                self.ptr,
                r_holdout.as_ptr(),
                r_holdout.len(),
                g_true.as_ptr(),
                g_true.len(),
                n_holdout,
                n_coords,
                nominal_probability,
                &mut report,
            )
        })?;
        Ok(report)
    }

    pub fn calibrate_loo(&self, nominal_probability: f64) -> Result<raw::gpr_calibration_report_t> {
        let mut report = calibration_report_default();
        check(unsafe {
            raw::gpr_model_calibrate_loo_checked(self.ptr, nominal_probability, &mut report)
        })?;
        Ok(report)
    }

    pub fn predict(&self, r_query: &[f64]) -> Result<(f64, Vec<f64>)> {
        let n_coords = r_query.len() as i32;
        let mut energy = 0.0f64;
        let mut grad = vec![0.0f64; r_query.len()];
        check(unsafe {
            raw::gpr_model_predict_checked(
                self.ptr,
                r_query.as_ptr(),
                r_query.len(),
                &mut energy,
                grad.as_mut_ptr(),
                grad.len(),
                n_coords,
            )
        })?;
        Ok((energy, grad))
    }

    pub fn predict_variance(&self, r_query: &[f64]) -> Result<(f64, Vec<f64>)> {
        let n_coords = r_query.len() as i32;
        let mut var_e = 0.0f64;
        let mut var_g = vec![0.0f64; r_query.len()];
        check(unsafe {
            raw::gpr_model_predict_variance_checked(
                self.ptr,
                r_query.as_ptr(),
                r_query.len(),
                &mut var_e,
                var_g.as_mut_ptr(),
                var_g.len(),
                n_coords,
            )
        })?;
        Ok((var_e, var_g))
    }

    pub fn predict_full(&self, r_query: &[f64]) -> Result<(f64, Vec<f64>, f64, Vec<f64>)> {
        let n_coords = r_query.len() as i32;
        let mut e = 0.0f64;
        let mut g = vec![0.0f64; r_query.len()];
        let mut ve = 0.0f64;
        let mut vg = vec![0.0f64; r_query.len()];
        check(unsafe {
            raw::gpr_model_predict_full_checked(
                self.ptr,
                r_query.as_ptr(),
                r_query.len(),
                &mut e,
                g.as_mut_ptr(),
                g.len(),
                &mut ve,
                vg.as_mut_ptr(),
                vg.len(),
                n_coords,
            )
        })?;
        Ok((e, g, ve, vg))
    }

    pub fn predict_batch(
        &self,
        r_queries: &[f64],
        n_queries: i32,
        n_coords: i32,
        with_variance: bool,
    ) -> Result<(Vec<f64>, Vec<f64>, Option<Vec<f64>>, Option<Vec<f64>>)> {
        let nq = dim_to_usize(n_queries, "n_queries")?;
        let nc = dim_to_usize(n_coords, "n_coords")?;
        let needed = nq
            .checked_mul(nc)
            .ok_or_else(|| invalid_arg("n_queries * n_coords overflows"))?;
        let mut e_out = vec![0.0f64; nq];
        let mut g_out = vec![0.0f64; needed];
        if with_variance {
            let mut ve_out = vec![0.0f64; nq];
            let mut vg_out = vec![0.0f64; needed];
            check(unsafe {
                raw::gpr_model_predict_batch_checked(
                    self.ptr,
                    r_queries.as_ptr(),
                    r_queries.len(),
                    e_out.as_mut_ptr(),
                    e_out.len(),
                    g_out.as_mut_ptr(),
                    g_out.len(),
                    ve_out.as_mut_ptr(),
                    ve_out.len(),
                    vg_out.as_mut_ptr(),
                    vg_out.len(),
                    n_queries,
                    n_coords,
                )
            })?;
            Ok((e_out, g_out, Some(ve_out), Some(vg_out)))
        } else {
            check(unsafe {
                raw::gpr_model_predict_batch_checked(
                    self.ptr,
                    r_queries.as_ptr(),
                    r_queries.len(),
                    e_out.as_mut_ptr(),
                    e_out.len(),
                    g_out.as_mut_ptr(),
                    g_out.len(),
                    ptr::null_mut(),
                    0,
                    ptr::null_mut(),
                    0,
                    n_queries,
                    n_coords,
                )
            })?;
            Ok((e_out, g_out, None, None))
        }
    }

    pub fn predict_hessian(&self, r_query: &[f64]) -> Result<Vec<f64>> {
        let n_coords = len_to_i32(r_query.len(), "r_query")?;
        let h_len = r_query
            .len()
            .checked_mul(r_query.len())
            .ok_or_else(|| invalid_arg("hessian buffer size overflows"))?;
        let mut h = vec![0.0f64; h_len];
        check(unsafe {
            raw::gpr_model_predict_hessian_checked(
                self.ptr,
                r_query.as_ptr(),
                r_query.len(),
                h.as_mut_ptr(),
                h.len(),
                n_coords,
            )
        })?;
        Ok(h)
    }

    pub fn predict_hessian_unchecked(&self, r_query: &[f64]) -> Result<Vec<f64>> {
        let n_coords = len_to_i32(r_query.len(), "r_query")?;
        let h_len = r_query
            .len()
            .checked_mul(r_query.len())
            .ok_or_else(|| invalid_arg("hessian buffer size overflows"))?;
        let mut h = vec![0.0f64; h_len];
        check(unsafe {
            raw::gpr_model_predict_hessian(self.ptr, r_query.as_ptr(), h.as_mut_ptr(), n_coords)
        })?;
        Ok(h)
    }

    /// The direction `v` must have the same length as `r_query`. A longer
    /// slice is not passed through: the checked C call accepts any buffer
    /// at least `n_coords` long and would multiply only the leading entries.
    pub fn predict_hessian_action(&self, r_query: &[f64], v: &[f64]) -> Result<Vec<f64>> {
        if r_query.is_empty() || v.len() != r_query.len() {
            return Err(invalid_arg("direction length mismatch"));
        }
        let n_coords = len_to_i32(r_query.len(), "r_query")?;
        let mut hv = vec![0.0f64; r_query.len()];
        check(unsafe {
            raw::gpr_model_predict_hessian_action_checked(
                self.ptr,
                r_query.as_ptr(),
                r_query.len(),
                v.as_ptr(),
                v.len(),
                hv.as_mut_ptr(),
                hv.len(),
                n_coords,
            )
        })?;
        Ok(hv)
    }

    /// Certified `[lower, upper]` energy-variance enclosures for the
    /// contiguous `n_queries * n_coords` array `r_queries`.
    pub fn predict_energy_variance_interval(
        &self,
        r_queries: &[f64],
        n_coords: i32,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let width = dim_to_usize(n_coords, "n_coords")?;
        if width == 0 || r_queries.len() % width != 0 {
            return Err(invalid_arg(
                "r_queries length must be a positive multiple of n_coords",
            ));
        }
        let n_queries = len_to_i32(r_queries.len() / width, "n_queries")?;
        let mut lower = vec![0.0f64; r_queries.len() / width];
        let mut upper = vec![0.0f64; r_queries.len() / width];
        check(unsafe {
            raw::gpr_model_predict_energy_variance_interval_checked(
                self.ptr,
                r_queries.as_ptr(),
                r_queries.len(),
                n_queries,
                n_coords,
                lower.as_mut_ptr(),
                lower.len(),
                upper.as_mut_ptr(),
                upper.len(),
            )
        })?;
        Ok((lower, upper))
    }

    /// Condition-floored noise and certificate gap of the trained model.
    pub fn noise_floor_report(&self) -> Result<raw::gpr_noise_floor_report_t> {
        let mut out: raw::gpr_noise_floor_report_t = unsafe { std::mem::zeroed() };
        check(unsafe { raw::gpr_model_get_noise_floor_report(self.ptr, &mut out) })?;
        Ok(out)
    }

    pub fn prediction_supported(&self, r_query: &[f64]) -> Result<bool> {
        let mut supported: c_int = 0;
        check(unsafe {
            raw::gpr_model_prediction_supported_checked(
                self.ptr,
                r_query.as_ptr(),
                r_query.len(),
                r_query.len() as i32,
                &mut supported,
            )
        })?;
        Ok(supported != 0)
    }

    pub fn prediction_factors(
        &self,
        r_query: &[f64],
        capacity: i32,
    ) -> Result<(f64, f64, f64, Vec<f64>, Vec<f64>)> {
        let cap = dim_to_usize(capacity, "capacity")?;
        let n_coords = len_to_i32(r_query.len(), "r_query")?;
        let mut energy = 0.0f64;
        let mut scale = 0.0f64;
        let mut mean = 0.0f64;
        let mut order: c_int = 0;
        let mut kstar = vec![0.0f64; cap];
        let mut weights = vec![0.0f64; cap];
        check(unsafe {
            raw::gpr_model_prediction_factors(
                self.ptr,
                r_query.as_ptr(),
                n_coords,
                &mut energy,
                &mut scale,
                &mut mean,
                kstar.as_mut_ptr(),
                weights.as_mut_ptr(),
                capacity,
                &mut order,
            )
        })?;
        let n = dim_to_usize(order, "order")?;
        kstar.truncate(n);
        weights.truncate(n);
        Ok((energy, scale, mean, kstar, weights))
    }

    /// Optimizer iterations of the last train: rgmin's SCG steps plus the
    /// L-BFGS fallback steps that finish a stalled rgmin SCG fit.
    pub fn fit_iterations(&self) -> i32 {
        unsafe { raw::gpr_model_fit_iterations(self.ptr) }
    }

    pub fn fit_restarts(&self) -> Result<i32> {
        let mut out = 0i32;
        check(unsafe { raw::gpr_model_fit_restarts(self.ptr, &mut out) })?;
        Ok(out)
    }

    /// Why the last train stopped: "budget" when an rgmin fit exhausts its
    /// iteration budget, "library" when it does not, "restored scg point"
    /// when a rejected L-BFGS fallback restores the SCG point, "wall-clock
    /// limit" when the wall is already spent, "non-finite marginal
    /// likelihood" when a failed fit keeps a non-finite input marginal
    /// likelihood, "unset" before any train, and "missing" for a NULL handle.
    pub fn fit_stop_reason(&self) -> String {
        unsafe { cstr_to_string(raw::gpr_model_fit_stop_reason(self.ptr)) }
    }

    /// The fit that was kept: whether it failed, the stop reason, the last
    /// raw marginal likelihood and the length scales.
    pub fn fit_kept(&self) -> Result<(bool, String, f64, Vec<f64>)> {
        let n = self.n_lengthscales();
        let mut scales = vec![0.0f64; if n > 0 { n as usize } else { 0 }];
        let mut failed: c_int = 0;
        let mut reason: *const c_char = ptr::null();
        let mut likelihood = 0.0f64;
        let scales_ptr = if scales.is_empty() {
            ptr::null_mut()
        } else {
            scales.as_mut_ptr()
        };
        check(unsafe {
            raw::gpr_model_fit_kept(
                self.ptr, &mut failed, &mut reason, &mut likelihood, scales_ptr, n,
            )
        })?;
        Ok((
            failed != 0,
            unsafe { cstr_to_string(reason) },
            likelihood,
            scales,
        ))
    }

    pub fn n_lengthscales(&self) -> i32 {
        unsafe { raw::gpr_model_n_lengthscales(self.ptr) }
    }

    pub fn lengthscales(&self) -> Result<Vec<f64>> {
        let n = self.n_lengthscales();
        if n < 0 {
            return Err(last_error_err());
        }
        let mut out = vec![0.0f64; n as usize];
        // A zero-length Vec has no buffer. A dummy keeps
        // gpr_model_get_lengthscales able to reject an uninitialised model.
        let mut dummy = 0.0f64;
        let ptr = if n == 0 {
            ptr::addr_of_mut!(dummy)
        } else {
            out.as_mut_ptr()
        };
        check(unsafe { raw::gpr_model_get_lengthscales(self.ptr, ptr) })?;
        Ok(out)
    }

    pub fn set_lengthscales(&mut self, values: &[f64]) -> Result<()> {
        check(unsafe {
            raw::gpr_model_set_lengthscales(self.ptr, values.as_ptr(), values.len() as i32)
        })
    }

    pub fn magn_sigma2(&self) -> Result<f64> {
        let mut out = 0.0f64;
        check(unsafe { raw::gpr_model_get_magn_sigma2(self.ptr, &mut out) })?;
        Ok(out)
    }

    pub fn set_magn_sigma2(&mut self, value: f64) -> Result<()> {
        check(unsafe { raw::gpr_model_set_magn_sigma2(self.ptr, value) })
    }

    pub fn sigma2(&self) -> Result<f64> {
        let mut out = 0.0f64;
        check(unsafe { raw::gpr_model_get_sigma2(self.ptr, &mut out) })?;
        Ok(out)
    }

    pub fn set_sigma2(&mut self, value: f64) -> Result<()> {
        check(unsafe { raw::gpr_model_set_sigma2(self.ptr, value) })
    }

    pub fn set_rff_features(&mut self, n_features: i32, force_tol_fraction: f64) -> Result<()> {
        check(unsafe { raw::gpr_model_set_rff_features(self.ptr, n_features, force_tol_fraction) })
    }

    pub fn rff_selection(&self) -> Result<raw::gpr_rff_selection_t> {
        let mut out: raw::gpr_rff_selection_t = unsafe { std::mem::zeroed() };
        check(unsafe { raw::gpr_model_get_rff_selection(self.ptr, &mut out) })?;
        Ok(out)
    }

    pub fn set_rigid_null_deflation(&mut self, enabled: bool) -> Result<()> {
        check(unsafe {
            raw::gpr_model_set_rigid_null_deflation(self.ptr, if enabled { 1 } else { 0 })
        })
    }

    pub fn rigid_null_deflation(&self) -> Result<bool> {
        let mut out: c_int = 0;
        check(unsafe { raw::gpr_model_get_rigid_null_deflation(self.ptr, &mut out) })?;
        Ok(out != 0)
    }

    /// Observations the hyperparameter fit uses at most (ABI 1.29); 0 is
    /// every one, and the fit is then independent of their order.
    pub fn set_fit_rows(&mut self, rows: i32) -> Result<()> {
        check(unsafe { raw::gpr_model_set_fit_rows(self.ptr, rows) })
    }

    pub fn fit_rows(&self) -> Result<i32> {
        let mut out: c_int = 0;
        check(unsafe { raw::gpr_model_get_fit_rows(self.ptr, &mut out) })?;
        Ok(out)
    }

    /// Rgpot potential used as the residual prior mean. Empty clears it.
    pub fn set_prior_mean_potential(&mut self, spec: &str) -> Result<()> {
        let c = to_cstring(spec)?;
        check(unsafe { raw::gpr_model_set_prior_mean_potential(self.ptr, c.as_ptr()) })
    }

    pub fn jitter(&self) -> Result<f64> {
        let mut out = 0.0f64;
        check(unsafe { raw::gpr_model_get_jitter(self.ptr, &mut out) })?;
        Ok(out)
    }

    pub fn set_hssvd_backend(&mut self, enabled: bool) -> Result<()> {
        let selection = if enabled {
            raw::gpr_hssvd_backend_t_GPR_HSSVD_BACKEND_HSSVD
        } else {
            raw::gpr_hssvd_backend_t_GPR_HSSVD_BACKEND_CHOLESKY
        };
        check(unsafe {
            raw::gpr_model_set_hssvd_backend(self.ptr, selection as i32)
        })
    }

    pub fn hssvd_backend(&self) -> Result<bool> {
        let mut out = 0i32;
        check(unsafe { raw::gpr_model_get_hssvd_backend(self.ptr, &mut out) })?;
        Ok(out != raw::gpr_hssvd_backend_t_GPR_HSSVD_BACKEND_CHOLESKY as i32)
    }

    pub fn n_observations(&self) -> i32 {
        unsafe { raw::gpr_model_n_observations(self.ptr) }
    }

    pub fn alpha(&self, capacity: i32) -> Result<Vec<f64>> {
        let cap = dim_to_usize(capacity, "capacity")?;
        let mut out = vec![0.0f64; cap];
        check(unsafe { raw::gpr_model_get_alpha(self.ptr, out.as_mut_ptr(), capacity) })?;
        Ok(out)
    }

    pub fn tp_prefactor(&self) -> Result<f64> {
        let mut out = 0.0f64;
        check(unsafe { raw::gpr_model_tp_prefactor(self.ptr, &mut out) })?;
        Ok(out)
    }

    pub fn train_unchecked(
        &mut self,
        r: &[f64],
        e: &[f64],
        g: &[f64],
        n_obs: i32,
        n_coords: i32,
    ) -> Result<()> {
        let no = dim_to_usize(n_obs, "n_obs")?;
        let nc = dim_to_usize(n_coords, "n_coords")?;
        let needed = no
            .checked_mul(nc)
            .ok_or_else(|| invalid_arg("n_obs * n_coords overflows"))?;
        if r.len() < needed || e.len() < no || g.len() < needed {
            return Err(invalid_arg("buffer length smaller than n_obs * n_coords"));
        }
        check(unsafe {
            raw::gpr_model_train(
                self.ptr,
                r.as_ptr(),
                e.as_ptr(),
                g.as_ptr(),
                n_obs,
                n_coords,
            )
        })
    }

    pub fn update_unchecked(
        &mut self,
        r_new: &[f64],
        e_new: &[f64],
        g_new: &[f64],
        n_new: i32,
        n_coords: i32,
    ) -> Result<()> {
        let nn = dim_to_usize(n_new, "n_new")?;
        let nc = dim_to_usize(n_coords, "n_coords")?;
        let needed = nn
            .checked_mul(nc)
            .ok_or_else(|| invalid_arg("n_new * n_coords overflows"))?;
        if r_new.len() < needed || e_new.len() < nn || g_new.len() < needed {
            return Err(invalid_arg("buffer length smaller than n_new * n_coords"));
        }
        check(unsafe {
            raw::gpr_model_update(
                self.ptr,
                r_new.as_ptr(),
                e_new.as_ptr(),
                g_new.as_ptr(),
                n_new,
                n_coords,
            )
        })
    }

    pub fn predict_unchecked(&self, r_query: &[f64]) -> Result<(f64, Vec<f64>)> {
        let n_coords = r_query.len() as i32;
        let mut energy = 0.0f64;
        let mut grad = vec![0.0f64; r_query.len()];
        check(unsafe {
            raw::gpr_model_predict(
                self.ptr,
                r_query.as_ptr(),
                &mut energy,
                grad.as_mut_ptr(),
                n_coords,
            )
        })?;
        Ok((energy, grad))
    }

    pub fn predict_variance_unchecked(&self, r_query: &[f64]) -> Result<(f64, Vec<f64>)> {
        let n_coords = r_query.len() as i32;
        let mut ve = 0.0f64;
        let mut vg = vec![0.0f64; r_query.len()];
        check(unsafe {
            raw::gpr_model_predict_variance(
                self.ptr,
                r_query.as_ptr(),
                &mut ve,
                vg.as_mut_ptr(),
                n_coords,
            )
        })?;
        Ok((ve, vg))
    }

    pub fn predict_full_unchecked(
        &self,
        r_query: &[f64],
    ) -> Result<(f64, Vec<f64>, f64, Vec<f64>)> {
        let n_coords = r_query.len() as i32;
        let mut e = 0.0f64;
        let mut g = vec![0.0f64; r_query.len()];
        let mut ve = 0.0f64;
        let mut vg = vec![0.0f64; r_query.len()];
        check(unsafe {
            raw::gpr_model_predict_full(
                self.ptr,
                r_query.as_ptr(),
                &mut e,
                g.as_mut_ptr(),
                &mut ve,
                vg.as_mut_ptr(),
                n_coords,
            )
        })?;
        Ok((e, g, ve, vg))
    }

    pub fn predict_batch_unchecked(
        &self,
        r_queries: &[f64],
        n_queries: i32,
        n_coords: i32,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let nq = dim_to_usize(n_queries, "n_queries")?;
        let nc = dim_to_usize(n_coords, "n_coords")?;
        let needed = nq
            .checked_mul(nc)
            .ok_or_else(|| invalid_arg("n_queries * n_coords overflows"))?;
        if r_queries.len() < needed {
            return Err(invalid_arg(
                "r_queries length smaller than n_queries * n_coords",
            ));
        }
        let mut e_out = vec![0.0f64; nq];
        let mut g_out = vec![0.0f64; needed];
        let mut ve_out = vec![0.0f64; nq];
        let mut vg_out = vec![0.0f64; needed];
        check(unsafe {
            raw::gpr_model_predict_batch(
                self.ptr,
                r_queries.as_ptr(),
                e_out.as_mut_ptr(),
                g_out.as_mut_ptr(),
                ve_out.as_mut_ptr(),
                vg_out.as_mut_ptr(),
                n_queries,
                n_coords,
            )
        })?;
        Ok((e_out, g_out, ve_out, vg_out))
    }

    pub fn predict_hessian_action_unchecked(&self, r_query: &[f64], v: &[f64]) -> Result<Vec<f64>> {
        let n_coords = r_query.len() as i32;
        if v.len() != r_query.len() {
            return Err(Error {
                status: raw::GPR_ERR_INVALID_ARG,
                status_name: "GPR_ERR_INVALID_ARG".to_owned(),
                message: "direction length mismatch".to_owned(),
            });
        }
        let mut hv = vec![0.0f64; r_query.len()];
        check(unsafe {
            raw::gpr_model_predict_hessian_action(
                self.ptr,
                r_query.as_ptr(),
                v.as_ptr(),
                hv.as_mut_ptr(),
                n_coords,
            )
        })?;
        Ok(hv)
    }

    pub fn predict_energy_variance_interval_unchecked(
        &self,
        r_queries: &[f64],
        n_coords: i32,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let width = dim_to_usize(n_coords, "n_coords")?;
        if width == 0 || r_queries.len() % width != 0 {
            return Err(invalid_arg(
                "r_queries length must be a positive multiple of n_coords",
            ));
        }
        let n_queries = len_to_i32(r_queries.len() / width, "n_queries")?;
        let mut lower = vec![0.0f64; r_queries.len() / width];
        let mut upper = vec![0.0f64; r_queries.len() / width];
        check(unsafe {
            raw::gpr_model_predict_energy_variance_interval(
                self.ptr,
                r_queries.as_ptr(),
                n_queries,
                n_coords,
                lower.as_mut_ptr(),
                upper.as_mut_ptr(),
            )
        })?;
        Ok((lower, upper))
    }

    pub fn prediction_supported_unchecked(&self, r_query: &[f64]) -> Result<bool> {
        let mut supported: c_int = 0;
        check(unsafe {
            raw::gpr_model_prediction_supported(
                self.ptr,
                r_query.as_ptr(),
                r_query.len() as i32,
                &mut supported,
            )
        })?;
        Ok(supported != 0)
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { raw::gpr_model_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// RAII wrapper for `gpr_neb_t`.
pub struct NebResult {
    ptr: raw::gpr_neb_t,
}

impl NebResult {
    fn from_raw(ptr: raw::gpr_neb_t) -> Result<Self> {
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn as_ptr(&self) -> raw::gpr_neb_t {
        self.ptr
    }

    pub fn converged(&self) -> bool {
        unsafe { raw::gpr_neb_result_converged(self.ptr) != 0 }
    }

    pub fn convergence_status(&self) -> raw::gpr_neb_status_t {
        unsafe { raw::gpr_neb_result_convergence_status(self.ptr) as raw::gpr_neb_status_t }
    }

    pub fn oracle_calls(&self) -> i32 {
        unsafe { raw::gpr_neb_result_oracle_calls(self.ptr) }
    }

    pub fn outer_iterations(&self) -> i32 {
        unsafe { raw::gpr_neb_result_outer_iterations(self.ptr) }
    }

    pub fn barrier(&self) -> f64 {
        unsafe { raw::gpr_neb_result_barrier(self.ptr) }
    }

    pub fn max_energy_image(&self) -> i32 {
        unsafe { raw::gpr_neb_result_max_energy_image(self.ptr) }
    }

    pub fn n_images(&self) -> i32 {
        unsafe { raw::gpr_neb_result_n_images(self.ptr) }
    }

    pub fn image_positions(&self, image_idx: i32, n_coords: i32) -> Result<Vec<f64>> {
        let nc = dim_to_usize(n_coords, "n_coords")?;
        let mut out = vec![0.0f64; nc];
        check(unsafe {
            raw::gpr_neb_result_image_positions(self.ptr, image_idx, out.as_mut_ptr(), n_coords)
        })?;
        Ok(out)
    }

    pub fn image_energy(&self, image_idx: i32) -> Result<f64> {
        let mut out = 0.0f64;
        check(unsafe { raw::gpr_neb_result_image_energy(self.ptr, image_idx, &mut out) })?;
        Ok(out)
    }

    pub fn all_energies(&self) -> Result<Vec<f64>> {
        let n = self.n_images();
        let mut out = vec![0.0f64; n.max(0) as usize];
        check(unsafe { raw::gpr_neb_result_all_energies(self.ptr, out.as_mut_ptr(), n) })?;
        Ok(out)
    }

    pub fn report(&self) -> Result<raw::gpr_neb_report_t> {
        let mut rep = neb_report_default();
        check(unsafe { raw::gpr_neb_result_report(self.ptr, &mut rep) })?;
        Ok(rep)
    }
}

impl Drop for NebResult {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { raw::gpr_neb_result_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

pub fn neb_request_index_certificate(enable: bool, step: f64) -> Result<()> {
    check(unsafe { raw::gpr_neb_request_index_certificate(if enable { 1 } else { 0 }, step) })
}

pub fn neb_request_sidpp(enable: bool) -> Result<()> {
    check(unsafe { raw::gpr_neb_request_sidpp(if enable { 1 } else { 0 }) })
}

pub fn neb_request_vibrational_stencil(mode: i32) -> Result<()> {
    check(unsafe { raw::gpr_neb_request_vibrational_stencil(mode) })
}

pub fn minimize_request_max_inner_steps(max_inner_steps: i32) -> Result<()> {
    check(unsafe { raw::gpr_minimize_request_max_inner_steps(max_inner_steps) })
}

pub fn dimer_search_report(
    pot: &Potential,
    atoms: &Atoms,
    r_init: &[f64],
    orient_init: &[f64],
    config: &raw::gpr_dimer_config_t,
    report: &mut raw::gpr_dimer_report_t,
) -> Result<(Vec<f64>, f64, Vec<f64>)> {
    if report.struct_size == 0 {
        report.struct_size = std::mem::size_of::<raw::gpr_dimer_report_t>();
    }
    let mut r_saddle = vec![0.0f64; r_init.len()];
    let mut orient_out = vec![0.0f64; r_init.len()];
    let mut e_saddle = 0.0f64;
    check(unsafe {
        raw::gpr_dimer_search_report(
            pot.as_ptr(),
            atoms.as_ptr(),
            r_init.as_ptr(),
            orient_init.as_ptr(),
            config,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
            r_saddle.as_mut_ptr(),
            &mut e_saddle,
            orient_out.as_mut_ptr(),
            report,
        )
    })?;
    Ok((r_saddle, e_saddle, orient_out))
}

/// Defaults of `gpr_training_config_t`: no bound and no row callback (ABI 1.28).
pub fn training_config_defaults() -> raw::gpr_training_config_t {
    unsafe { raw::gpr_training_config_defaults() }
}

/// `dimer_search_report` with a training-set bound and a user row selection
/// (ABI 1.28). `training` may be `None`, which is the report search.
pub fn dimer_search_training(
    pot: &Potential,
    atoms: &Atoms,
    r_init: &[f64],
    orient_init: &[f64],
    config: &raw::gpr_dimer_config_t,
    training: Option<&raw::gpr_training_config_t>,
    report: &mut raw::gpr_dimer_report_t,
) -> Result<(Vec<f64>, f64, Vec<f64>)> {
    if report.struct_size == 0 {
        report.struct_size = std::mem::size_of::<raw::gpr_dimer_report_t>();
    }
    let mut r_saddle = vec![0.0f64; r_init.len()];
    let mut orient_out = vec![0.0f64; r_init.len()];
    let mut e_saddle = 0.0f64;
    let training_ptr = match training {
        Some(bound) => bound as *const raw::gpr_training_config_t,
        None => ptr::null(),
    };
    check(unsafe {
        raw::gpr_dimer_search_training(
            pot.as_ptr(),
            atoms.as_ptr(),
            r_init.as_ptr(),
            orient_init.as_ptr(),
            config,
            training_ptr,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
            r_saddle.as_mut_ptr(),
            &mut e_saddle,
            orient_out.as_mut_ptr(),
            report,
        )
    })?;
    Ok((r_saddle, e_saddle, orient_out))
}

pub fn dimer_search_potential(
    pot: &Potential,
    atoms: &Atoms,
    r_init: &[f64],
    orient_init: &[f64],
    config: &raw::gpr_dimer_config_t,
) -> Result<(Vec<f64>, f64, Vec<f64>, f64, i32, i32)> {
    let mut r_saddle = vec![0.0f64; r_init.len()];
    let mut orient_out = vec![0.0f64; r_init.len()];
    let mut e_saddle = 0.0f64;
    let mut curvature = 0.0f64;
    let mut n_force_calls = 0;
    let mut n_gp_calls = 0;
    check(unsafe {
        raw::gpr_dimer_search_potential(
            pot.as_ptr(),
            atoms.as_ptr(),
            r_init.as_ptr(),
            orient_init.as_ptr(),
            config,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
            r_saddle.as_mut_ptr(),
            &mut e_saddle,
            orient_out.as_mut_ptr(),
            &mut curvature,
            &mut n_force_calls,
            &mut n_gp_calls,
        )
    })?;
    Ok((
        r_saddle,
        e_saddle,
        orient_out,
        curvature,
        n_force_calls,
        n_gp_calls,
    ))
}

/// Safe wrapper over `gpr_neb_search_potential`.
pub fn neb_search_potential(
    pot: &Potential,
    atomic_nrs: &[i32],
    box_cell: Option<&[f64; 9]>,
    r_initial: &[f64],
    r_final: &[f64],
    n_images: i32,
    config: &raw::gpr_neb_config_t,
) -> Result<NebResult> {
    let ptr = unsafe {
        raw::gpr_neb_search_potential(
            pot.as_ptr(),
            atomic_nrs.as_ptr(),
            box_cell.map_or(ptr::null(), |b| b.as_ptr()),
            r_initial.as_ptr(),
            r_final.as_ptr(),
            r_initial.len() as i32,
            n_images,
            config,
        )
    };
    NebResult::from_raw(ptr)
}

/// Safe wrapper over `gpr_neb_search_gp_potential`.
pub fn neb_search_gp_potential(
    pot: &Potential,
    atoms: &Atoms,
    box_cell: Option<&[f64; 9]>,
    model: Option<&raw::gpr_model_config_t>,
    r_initial: &[f64],
    r_final: &[f64],
    n_images: i32,
    config: &raw::gpr_neb_config_t,
) -> Result<NebResult> {
    let ptr = unsafe {
        raw::gpr_neb_search_gp_potential(
            pot.as_ptr(),
            atoms.as_ptr(),
            box_cell.map_or(ptr::null(), |b| b.as_ptr()),
            model.map_or(ptr::null(), |m| m),
            r_initial.as_ptr(),
            r_final.as_ptr(),
            r_initial.len() as i32,
            n_images,
            config,
        )
    };
    NebResult::from_raw(ptr)
}

/// Safe wrapper over `gpr_neb_search_local_potential`.
pub fn neb_search_local_potential(
    pot: &Potential,
    atomic_nrs: Option<&[i32]>,
    box_cell: Option<&[f64; 9]>,
    atoms: Option<&Atoms>,
    r_initial: &[f64],
    r_final: &[f64],
    n_images: i32,
    config: Option<&raw::gpr_neb_config_t>,
    local: Option<&raw::gpr_local_band_config_t>,
) -> Result<NebResult> {
    let ptr = unsafe {
        raw::gpr_neb_search_local_potential(
            pot.as_ptr(),
            atomic_nrs.map_or(ptr::null(), |z| z.as_ptr()),
            box_cell.map_or(ptr::null(), |b| b.as_ptr()),
            atoms.map_or(ptr::null_mut(), |a| a.as_ptr()),
            r_initial.as_ptr(),
            r_final.as_ptr(),
            r_initial.len() as i32,
            n_images,
            config.map_or(ptr::null(), |c| c),
            local.map_or(ptr::null(), |l| l),
        )
    };
    NebResult::from_raw(ptr)
}

/// Safe wrapper over `gpr_neb_search_periodic_potential`.
pub fn neb_search_periodic_potential(
    pot: &Potential,
    atomic_nrs: Option<&[i32]>,
    box_cell: Option<&[f64; 9]>,
    atoms: Option<&Atoms>,
    r_initial: &[f64],
    r_final: &[f64],
    n_images: i32,
    periodic: Option<&raw::gpr_periodic_band_config_t>,
    local: Option<&raw::gpr_local_band_config_t>,
) -> Result<NebResult> {
    let ptr = unsafe {
        raw::gpr_neb_search_periodic_potential(
            pot.as_ptr(),
            atomic_nrs.map_or(ptr::null(), |z| z.as_ptr()),
            box_cell.map_or(ptr::null(), |b| b.as_ptr()),
            atoms.map_or(ptr::null_mut(), |a| a.as_ptr()),
            r_initial.as_ptr(),
            r_final.as_ptr(),
            r_initial.len() as i32,
            n_images,
            periodic.map_or(ptr::null(), |p| p),
            local.map_or(ptr::null(), |l| l),
        )
    };
    NebResult::from_raw(ptr)
}

pub fn potential_lj(x: &[f64], n_atoms: i32, epsilon: f64, sigma: f64) -> Result<(f64, Vec<f64>)> {
    let n = dim_to_usize(n_atoms, "n_atoms")?;
    let n_coords = n
        .checked_mul(3)
        .ok_or_else(|| invalid_arg("n_atoms * 3 overflows"))?;
    if x.len() < n_coords {
        return Err(invalid_arg("x length smaller than 3 * n_atoms"));
    }
    let mut e = 0.0f64;
    let mut g = vec![0.0f64; n_coords];
    check(unsafe {
        raw::gpr_potential_lj(x.as_ptr(), n_atoms, epsilon, sigma, &mut e, g.as_mut_ptr())
    })?;
    Ok((e, g))
}

pub fn potential_muller_brown(xy: &[f64; 2]) -> Result<(f64, [f64; 2])> {
    let mut e = 0.0f64;
    let mut g = [0.0f64; 2];
    check(unsafe { raw::gpr_potential_muller_brown(xy.as_ptr(), &mut e, g.as_mut_ptr()) })?;
    Ok((e, g))
}

pub fn potential_leps(r: &[f64; 2]) -> Result<(f64, [f64; 2])> {
    let mut e = 0.0f64;
    let mut g = [0.0f64; 2];
    check(unsafe { raw::gpr_potential_leps(r.as_ptr(), &mut e, g.as_mut_ptr()) })?;
    Ok((e, g))
}

pub fn backend_name() -> String {
    unsafe { cstr_to_string(raw::gpr_backend_name()) }
}

pub fn backend_requires_mpi() -> bool {
    unsafe { raw::gpr_backend_requires_mpi() != 0 }
}

pub fn mpi_initialized() -> bool {
    unsafe { raw::gpr_mpi_initialized() != 0 }
}

pub fn mpi_world_rank() -> i32 {
    unsafe { raw::gpr_mpi_world_rank() }
}

pub fn mpi_world_size() -> i32 {
    unsafe { raw::gpr_mpi_world_size() }
}

pub fn omp_max_threads() -> i32 {
    unsafe { raw::gpr_omp_max_threads() }
}

pub fn set_linalg_threads(threads: i32) -> Result<()> {
    check(unsafe { raw::gpr_set_linalg_threads(threads) })
}

pub fn set_training_product(spec: &str) -> Result<()> {
    let c = to_cstring(spec)?;
    check(unsafe { raw::gpr_set_training_product(c.as_ptr()) })
}

/// Thread-local rgpot potential used as the residual prior mean.
pub fn set_prior_mean_potential(spec: &str) -> Result<()> {
    let c = to_cstring(spec)?;
    check(unsafe { raw::gpr_set_prior_mean_potential(c.as_ptr()) })
}

pub fn training_product_configured() -> bool {
    unsafe { raw::gpr_training_product_configured() != 0 }
}

pub fn check_model_package(path: &str) -> Result<()> {
    let c = to_cstring(path)?;
    check(unsafe { raw::gpr_check_model_package(c.as_ptr()) })
}

pub fn train_phase_reset() {
    unsafe { raw::gpr_train_phase_reset() };
}

pub fn train_phase_read() -> (f64, f64, f64, f64, f64) {
    let (mut f, mut s, mut e, mut k, mut h) = (0.0, 0.0, 0.0, 0.0, 0.0);
    unsafe { raw::gpr_train_phase_read(&mut f, &mut s, &mut e, &mut k, &mut h) };
    (f, s, e, k, h)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TrainPhaseLeaves {
    pub setup_s: f64,
    pub descriptor_s: f64,
    pub posterior_s: f64,
    pub subset_s: f64,
    pub objective_s: f64,
    pub condition_s: f64,
    pub cache_s: f64,
    pub curvature_s: f64,
    pub energy_s: f64,
    pub schedule_s: f64,
}

pub fn train_phase_read_leaves() -> TrainPhaseLeaves {
    let mut out = TrainPhaseLeaves::default();
    unsafe {
        raw::gpr_train_phase_read_leaves(
            &mut out.setup_s,
            &mut out.descriptor_s,
            &mut out.posterior_s,
            &mut out.subset_s,
            &mut out.objective_s,
            &mut out.condition_s,
            &mut out.cache_s,
            &mut out.curvature_s,
            &mut out.energy_s,
            &mut out.schedule_s,
        );
    }
    out
}

/// Safe wrapper over `gpr_minimize` using a raw oracle function pointer.
///
/// # Safety
/// `oracle` and `user_data` must follow the `gpr_oracle_fn` contract.
pub unsafe fn minimize_raw(
    oracle: raw::gpr_oracle_fn,
    user_data: *mut c_void,
    r_init: &[f64],
    atoms: &Atoms,
    config: &raw::gpr_minimize_config_t,
) -> Result<(Vec<f64>, f64, Vec<f64>, bool, i32)> {
    let n_coords = r_init.len() as i32;
    let mut r_final = vec![0.0f64; r_init.len()];
    let mut g_final = vec![0.0f64; r_init.len()];
    let mut e_final = 0.0f64;
    let mut converged: c_int = 0;
    let mut n_calls: c_int = 0;
    check(raw::gpr_minimize(
        oracle,
        user_data,
        r_init.as_ptr(),
        n_coords,
        atoms.as_ptr(),
        config,
        r_final.as_mut_ptr(),
        &mut e_final,
        g_final.as_mut_ptr(),
        &mut converged,
        &mut n_calls,
    ))?;
    Ok((r_final, e_final, g_final, converged != 0, n_calls))
}

/// gp_minimize on a potential handle. The gradient is the negative of the force.
pub fn minimize_potential(
    pot: &Potential,
    atomic_nrs: &[i32],
    box_cell: &[f64],
    r_init: &[f64],
    atoms: &Atoms,
    config: &raw::gpr_minimize_config_t,
) -> Result<(Vec<f64>, f64, Vec<f64>, bool, i32)> {
    let n_coords = r_init.len() as i32;
    let mut r_final = vec![0.0f64; r_init.len()];
    let mut g_final = vec![0.0f64; r_init.len()];
    let mut e_final = 0.0f64;
    let mut converged: c_int = 0;
    let mut n_calls: c_int = 0;
    check(unsafe {
        raw::gpr_minimize_potential(
            pot.as_ptr(),
            atomic_nrs.as_ptr(),
            box_cell.as_ptr(),
            r_init.as_ptr(),
            n_coords,
            atoms.as_ptr(),
            config,
            r_final.as_mut_ptr(),
            &mut e_final,
            g_final.as_mut_ptr(),
            &mut converged,
            &mut n_calls,
        )
    })?;
    Ok((r_final, e_final, g_final, converged != 0, n_calls))
}

/// # Safety
/// `force_fn` and `user_data` must follow the `gpr_force_fn` contract.
pub unsafe fn dimer_search_raw(
    force_fn: raw::gpr_force_fn,
    user_data: *mut c_void,
    atoms: &Atoms,
    r_init: &[f64],
    orient_init: &[f64],
    config: &raw::gpr_dimer_config_t,
) -> Result<(Vec<f64>, f64, Vec<f64>, f64, i32, i32)> {
    let mut r_saddle = vec![0.0f64; r_init.len()];
    let mut orient_out = vec![0.0f64; r_init.len()];
    let mut e_saddle = 0.0f64;
    let mut curvature = 0.0f64;
    let mut n_force_calls = 0;
    let mut n_gp_calls = 0;
    check(raw::gpr_dimer_search(
        force_fn,
        user_data,
        atoms.as_ptr(),
        r_init.as_ptr(),
        orient_init.as_ptr(),
        config,
        ptr::null(),
        ptr::null(),
        ptr::null(),
        0,
        r_saddle.as_mut_ptr(),
        &mut e_saddle,
        orient_out.as_mut_ptr(),
        &mut curvature,
        &mut n_force_calls,
        &mut n_gp_calls,
    ))?;
    Ok((
        r_saddle,
        e_saddle,
        orient_out,
        curvature,
        n_force_calls,
        n_gp_calls,
    ))
}

/// # Safety
/// `oracle` and `user_data` must follow the `gpr_oracle_fn` contract.
pub unsafe fn neb_search_raw(
    oracle: raw::gpr_oracle_fn,
    user_data: *mut c_void,
    r_initial: &[f64],
    r_final: &[f64],
    n_images: i32,
    config: &raw::gpr_neb_config_t,
) -> Result<NebResult> {
    NebResult::from_raw(raw::gpr_neb_search(
        oracle,
        user_data,
        r_initial.as_ptr(),
        r_final.as_ptr(),
        r_initial.len() as i32,
        n_images,
        config,
    ))
}

/// # Safety
/// `oracle` and `user_data` must follow the `gpr_oracle_fn` contract.
pub unsafe fn neb_search_gp_raw(
    oracle: raw::gpr_oracle_fn,
    user_data: *mut c_void,
    atoms: &Atoms,
    model: Option<&raw::gpr_model_config_t>,
    r_initial: &[f64],
    r_final: &[f64],
    n_images: i32,
    config: &raw::gpr_neb_config_t,
) -> Result<NebResult> {
    NebResult::from_raw(raw::gpr_neb_search_gp(
        oracle,
        user_data,
        atoms.as_ptr(),
        model.map_or(ptr::null(), |m| m),
        r_initial.as_ptr(),
        r_final.as_ptr(),
        r_initial.len() as i32,
        n_images,
        config,
    ))
}

/// # Safety
/// `oracle` and `user_data` must follow the `gpr_oracle_fn` contract.
pub unsafe fn neb_search_local_raw(
    oracle: raw::gpr_oracle_fn,
    user_data: *mut c_void,
    atoms: Option<&Atoms>,
    box_cell: Option<&[f64; 9]>,
    r_initial: &[f64],
    r_final: &[f64],
    n_images: i32,
    config: Option<&raw::gpr_neb_config_t>,
    local: Option<&raw::gpr_local_band_config_t>,
) -> Result<NebResult> {
    NebResult::from_raw(raw::gpr_neb_search_local(
        oracle,
        user_data,
        atoms.map_or(ptr::null_mut(), |a| a.as_ptr()),
        box_cell.map_or(ptr::null(), |b| b.as_ptr()),
        r_initial.as_ptr(),
        r_final.as_ptr(),
        r_initial.len() as i32,
        n_images,
        config.map_or(ptr::null(), |c| c),
        local.map_or(ptr::null(), |l| l),
    ))
}

/// # Safety
/// `oracle` and `user_data` must follow the `gpr_oracle_fn` contract.
pub unsafe fn neb_search_periodic_raw(
    oracle: raw::gpr_oracle_fn,
    user_data: *mut c_void,
    atoms: Option<&Atoms>,
    box_cell: Option<&[f64; 9]>,
    r_initial: &[f64],
    r_final: &[f64],
    n_images: i32,
    periodic: Option<&raw::gpr_periodic_band_config_t>,
    local: Option<&raw::gpr_local_band_config_t>,
) -> Result<NebResult> {
    NebResult::from_raw(raw::gpr_neb_search_periodic(
        oracle,
        user_data,
        atoms.map_or(ptr::null_mut(), |a| a.as_ptr()),
        box_cell.map_or(ptr::null(), |b| b.as_ptr()),
        r_initial.as_ptr(),
        r_final.as_ptr(),
        r_initial.len() as i32,
        n_images,
        periodic.map_or(ptr::null(), |p| p),
        local.map_or(ptr::null(), |l| l),
    ))
}

/// # Safety
/// `oracle` and `user_data` must follow the `gpr_oracle_fn` contract.
pub unsafe fn ocineb_search_raw(
    oracle: raw::gpr_oracle_fn,
    user_data: *mut c_void,
    atoms: &Atoms,
    model: Option<&raw::gpr_model_config_t>,
    r_initial: &[f64],
    r_final: &[f64],
    n_images: i32,
    config: &raw::gpr_neb_config_t,
    oci: Option<&raw::gpr_ocineb_config_t>,
) -> Result<NebResult> {
    NebResult::from_raw(raw::gpr_ocineb_search(
        oracle,
        user_data,
        atoms.as_ptr(),
        model.map_or(ptr::null(), |m| m),
        r_initial.as_ptr(),
        r_final.as_ptr(),
        r_initial.len() as i32,
        n_images,
        config,
        oci.map_or(ptr::null(), |o| o),
    ))
}

/// # Safety
/// `user_data` must point to a valid `gpr_lj_params_t`.
pub unsafe fn oracle_lj(positions: &[f64], params: &raw::gpr_lj_params_t) -> (f64, Vec<f64>) {
    let mut e = 0.0f64;
    let mut g = vec![0.0f64; positions.len()];
    raw::gpr_oracle_lj(
        positions.len() as i32,
        positions.as_ptr(),
        &mut e,
        g.as_mut_ptr(),
        (params as *const raw::gpr_lj_params_t) as *mut c_void,
    );
    (e, g)
}

pub fn oracle_muller_brown(positions: &[f64; 2]) -> (f64, [f64; 2]) {
    let mut e = 0.0f64;
    let mut g = [0.0f64; 2];
    unsafe {
        raw::gpr_oracle_muller_brown(
            2,
            positions.as_ptr(),
            &mut e,
            g.as_mut_ptr(),
            ptr::null_mut(),
        );
    }
    (e, g)
}

pub fn oracle_leps(positions: &[f64; 2]) -> (f64, [f64; 2]) {
    let mut e = 0.0f64;
    let mut g = [0.0f64; 2];
    unsafe {
        raw::gpr_oracle_leps(
            2,
            positions.as_ptr(),
            &mut e,
            g.as_mut_ptr(),
            ptr::null_mut(),
        );
    }
    (e, g)
}

// ----- Posterior-mean derivatives and harmonic prefactors (ABI 1.20) -----

pub fn derivative_options_defaults() -> raw::gpr_derivative_options_t {
    unsafe { raw::gpr_derivative_options_defaults() }
}

pub fn derivative_report_default() -> raw::gpr_derivative_report_t {
    let mut r: raw::gpr_derivative_report_t = unsafe { std::mem::zeroed() };
    r.struct_size = std::mem::size_of::<raw::gpr_derivative_report_t>();
    r
}

pub fn htst_options_defaults() -> raw::gpr_htst_options_t {
    unsafe { raw::gpr_htst_options_defaults() }
}

pub fn htst_half_default() -> raw::gpr_htst_half_t {
    let mut h: raw::gpr_htst_half_t = unsafe { std::mem::zeroed() };
    h.struct_size = std::mem::size_of::<raw::gpr_htst_half_t>();
    h
}

fn options_ptr(options: Option<&raw::gpr_derivative_options_t>) -> *const raw::gpr_derivative_options_t {
    options.map_or(ptr::null(), |o| o)
}

fn htst_options_ptr(options: Option<&raw::gpr_htst_options_t>) -> *const raw::gpr_htst_options_t {
    options.map_or(ptr::null(), |o| o)
}

/// Rows of `r` as points of `n_coords` coordinates: (n_points, n_coords).
fn point_rows(r: &[f64], n_coords: i32) -> Result<(usize, usize)> {
    let width = dim_to_usize(n_coords, "n_coords")?;
    if width == 0 || r.is_empty() || r.len() % width != 0 {
        return Err(invalid_arg("points must be a positive multiple of n_coords"));
    }
    Ok((r.len() / width, width))
}

/// Doubles in the joint energy-gradient covariance of `n_points` rows.
fn joint_covariance_len(n_points: usize, width: usize) -> Result<usize> {
    width
        .checked_add(1)
        .and_then(|channels| channels.checked_mul(n_points))
        .and_then(|order| order.checked_mul(order))
        .ok_or_else(|| invalid_arg("joint covariance extent overflows"))
}

fn block_count(v: &[f64], n_points: usize, width: usize, name: &str) -> Result<usize> {
    let per_point = n_points
        .checked_mul(width)
        .ok_or_else(|| invalid_arg("n_points * n_coords overflows"))?;
    if per_point == 0 || v.is_empty() || v.len() % per_point != 0 {
        return Err(invalid_arg(&format!(
            "{name} must hold the same number of vectors at every point"
        )));
    }
    Ok(v.len() / per_point)
}

fn masses_parts(masses: Option<&[f64]>) -> Result<(*const f64, usize, c_int)> {
    match masses {
        Some(m) => Ok((m.as_ptr(), m.len(), len_to_i32(m.len(), "masses")?)),
        None => Ok((ptr::null(), 0, 0)),
    }
}

/// Posterior energy and gradient after `Model::condition_fixed`.
#[derive(Debug, Clone, PartialEq)]
pub struct ConditionedPrediction {
    pub energy: Vec<f64>,
    pub gradient: Vec<f64>,
    pub energy_variance: Vec<f64>,
    pub gradient_variance: Vec<f64>,
}

/// One HTST half with its per-mode frequencies and measured flags, each
/// `half.n_coords` long.
#[derive(Clone, Debug)]
pub struct HtstHalf {
    pub half: raw::gpr_htst_half_t,
    pub frequencies: Vec<f64>,
    pub measured: Vec<i32>,
}

impl Model {
    /// Posterior-mean Hessians at the points of `r`, point-major and
    /// row-major, with the six rigid residual norms per point when asked.
    /// `report` is written on success and on `GPR_ERR_OUT_OF_SUPPORT`.
    pub fn mean_hessian_batch(
        &self,
        options: Option<&raw::gpr_derivative_options_t>,
        r: &[f64],
        n_coords: i32,
        residuals: bool,
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
        let (np, nc) = point_rows(r, n_coords)?;
        let mut h = vec![0.0f64; np * nc * nc];
        let mut res = if residuals { Some(vec![0.0f64; np * 6]) } else { None };
        let (res_ptr, res_len) = res
            .as_mut()
            .map_or((ptr::null_mut(), 0), |v| (v.as_mut_ptr(), v.len()));
        check(unsafe {
            raw::gpr_model_mean_hessian_batch_checked(
                self.ptr,
                options_ptr(options),
                r.as_ptr(),
                r.len(),
                len_to_i32(np, "n_points")?,
                n_coords,
                h.as_mut_ptr(),
                h.len(),
                res_ptr,
                res_len,
                report,
            )
        })?;
        Ok((h, res))
    }

    pub fn mean_hessian_batch_unchecked(
        &self,
        options: Option<&raw::gpr_derivative_options_t>,
        r: &[f64],
        n_coords: i32,
        residuals: bool,
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
        let (np, nc) = point_rows(r, n_coords)?;
        let mut h = vec![0.0f64; np * nc * nc];
        let mut res = if residuals { Some(vec![0.0f64; np * 6]) } else { None };
        let res_ptr = res.as_mut().map_or(ptr::null_mut(), |v| v.as_mut_ptr());
        check(unsafe {
            raw::gpr_model_mean_hessian_batch(
                self.ptr,
                options_ptr(options),
                r.as_ptr(),
                len_to_i32(np, "n_points")?,
                n_coords,
                h.as_mut_ptr(),
                res_ptr,
                report,
            )
        })?;
        Ok((h, res))
    }

    /// H(x_b) v for the k vectors of each point: `v` holds n_points blocks
    /// of k rows of n_coords; the result has the same layout.
    pub fn mean_hessian_action_batch(
        &self,
        options: Option<&raw::gpr_derivative_options_t>,
        r: &[f64],
        n_coords: i32,
        v: &[f64],
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<Vec<f64>> {
        let (np, nc) = point_rows(r, n_coords)?;
        let k = block_count(v, np, nc, "v")?;
        let mut hv = vec![0.0f64; v.len()];
        check(unsafe {
            raw::gpr_model_mean_hessian_action_batch_checked(
                self.ptr,
                options_ptr(options),
                r.as_ptr(),
                r.len(),
                len_to_i32(np, "n_points")?,
                n_coords,
                v.as_ptr(),
                v.len(),
                len_to_i32(k, "n_vectors")?,
                hv.as_mut_ptr(),
                hv.len(),
                report,
            )
        })?;
        Ok(hv)
    }

    pub fn mean_hessian_action_batch_unchecked(
        &self,
        options: Option<&raw::gpr_derivative_options_t>,
        r: &[f64],
        n_coords: i32,
        v: &[f64],
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<Vec<f64>> {
        let (np, nc) = point_rows(r, n_coords)?;
        let k = block_count(v, np, nc, "v")?;
        let mut hv = vec![0.0f64; v.len()];
        check(unsafe {
            raw::gpr_model_mean_hessian_action_batch(
                self.ptr,
                options_ptr(options),
                r.as_ptr(),
                len_to_i32(np, "n_points")?,
                n_coords,
                v.as_ptr(),
                len_to_i32(k, "n_vectors")?,
                hv.as_mut_ptr(),
                report,
            )
        })?;
        Ok(hv)
    }

    /// Posterior covariance of v_i^T H w_j: one (n_left n_right)^2 matrix
    /// per point. A probabilistic estimate, not a bound.
    pub fn hessian_bilinear_covariance(
        &self,
        options: Option<&raw::gpr_derivative_options_t>,
        r: &[f64],
        n_coords: i32,
        v: &[f64],
        w: &[f64],
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<Vec<f64>> {
        let (np, nc) = point_rows(r, n_coords)?;
        let kl = block_count(v, np, nc, "v")?;
        let kr = block_count(w, np, nc, "w")?;
        let pairs = kl * kr;
        let mut cov = vec![0.0f64; np * pairs * pairs];
        check(unsafe {
            raw::gpr_model_hessian_bilinear_covariance_checked(
                self.ptr,
                options_ptr(options),
                r.as_ptr(),
                r.len(),
                len_to_i32(np, "n_points")?,
                n_coords,
                v.as_ptr(),
                v.len(),
                len_to_i32(kl, "n_left")?,
                w.as_ptr(),
                w.len(),
                len_to_i32(kr, "n_right")?,
                cov.as_mut_ptr(),
                cov.len(),
                report,
            )
        })?;
        Ok(cov)
    }

    pub fn hessian_bilinear_covariance_unchecked(
        &self,
        options: Option<&raw::gpr_derivative_options_t>,
        r: &[f64],
        n_coords: i32,
        v: &[f64],
        w: &[f64],
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<Vec<f64>> {
        let (np, nc) = point_rows(r, n_coords)?;
        let kl = block_count(v, np, nc, "v")?;
        let kr = block_count(w, np, nc, "w")?;
        let pairs = kl * kr;
        let mut cov = vec![0.0f64; np * pairs * pairs];
        check(unsafe {
            raw::gpr_model_hessian_bilinear_covariance(
                self.ptr,
                options_ptr(options),
                r.as_ptr(),
                len_to_i32(np, "n_points")?,
                n_coords,
                v.as_ptr(),
                len_to_i32(kl, "n_left")?,
                w.as_ptr(),
                len_to_i32(kr, "n_right")?,
                cov.as_mut_ptr(),
                report,
            )
        })?;
        Ok(cov)
    }

    /// Posterior variance of tr(A dH), one symmetric n_coords x n_coords A
    /// per point. A probabilistic estimate.
    pub fn hessian_trace_variance(
        &self,
        options: Option<&raw::gpr_derivative_options_t>,
        r: &[f64],
        n_coords: i32,
        a: &[f64],
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<Vec<f64>> {
        let (np, nc) = point_rows(r, n_coords)?;
        if a.len() != np * nc * nc {
            return Err(invalid_arg("a must hold one n_coords^2 matrix per point"));
        }
        let mut var = vec![0.0f64; np];
        check(unsafe {
            raw::gpr_model_hessian_trace_variance_checked(
                self.ptr,
                options_ptr(options),
                r.as_ptr(),
                r.len(),
                len_to_i32(np, "n_points")?,
                n_coords,
                a.as_ptr(),
                a.len(),
                var.as_mut_ptr(),
                var.len(),
                report,
            )
        })?;
        Ok(var)
    }

    pub fn hessian_trace_variance_unchecked(
        &self,
        options: Option<&raw::gpr_derivative_options_t>,
        r: &[f64],
        n_coords: i32,
        a: &[f64],
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<Vec<f64>> {
        let (np, nc) = point_rows(r, n_coords)?;
        if a.len() != np * nc * nc {
            return Err(invalid_arg("a must hold one n_coords^2 matrix per point"));
        }
        let mut var = vec![0.0f64; np];
        check(unsafe {
            raw::gpr_model_hessian_trace_variance(
                self.ptr,
                options_ptr(options),
                r.as_ptr(),
                len_to_i32(np, "n_points")?,
                n_coords,
                a.as_ptr(),
                var.as_mut_ptr(),
                report,
            )
        })?;
        Ok(var)
    }

    /// Posterior variance of the energy (n_points) and of each gradient
    /// component (n_points * n_coords).
    pub fn posterior_variance_batch(
        &self,
        options: Option<&raw::gpr_derivative_options_t>,
        r: &[f64],
        n_coords: i32,
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let (np, _) = point_rows(r, n_coords)?;
        let mut var_e = vec![0.0f64; np];
        let mut var_g = vec![0.0f64; r.len()];
        check(unsafe {
            raw::gpr_model_posterior_variance_batch_checked(
                self.ptr,
                options_ptr(options),
                r.as_ptr(),
                r.len(),
                len_to_i32(np, "n_points")?,
                n_coords,
                var_e.as_mut_ptr(),
                var_e.len(),
                var_g.as_mut_ptr(),
                var_g.len(),
                report,
            )
        })?;
        Ok((var_e, var_g))
    }

    pub fn posterior_variance_batch_unchecked(
        &self,
        options: Option<&raw::gpr_derivative_options_t>,
        r: &[f64],
        n_coords: i32,
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let (np, _) = point_rows(r, n_coords)?;
        let mut var_e = vec![0.0f64; np];
        let mut var_g = vec![0.0f64; r.len()];
        check(unsafe {
            raw::gpr_model_posterior_variance_batch(
                self.ptr,
                options_ptr(options),
                r.as_ptr(),
                len_to_i32(np, "n_points")?,
                n_coords,
                var_e.as_mut_ptr(),
                var_g.as_mut_ptr(),
                report,
            )
        })?;
        Ok((var_e, var_g))
    }

    /// Joint latent posterior covariance of the energy and gradient channels
    /// over the rows of `r`: row-major, order `n_points * (1 + n_coords)`,
    /// every energy first and then each gradient column. It carries no
    /// observation noise and no calibration, so its diagonal is not
    /// `posterior_variance_batch`.
    pub fn posterior_covariance_batch(
        &self,
        options: Option<&raw::gpr_derivative_options_t>,
        r: &[f64],
        n_coords: i32,
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<Vec<f64>> {
        let (np, width) = point_rows(r, n_coords)?;
        let mut cov = vec![0.0f64; joint_covariance_len(np, width)?];
        check(unsafe {
            raw::gpr_model_posterior_covariance_batch_checked(
                self.ptr,
                options_ptr(options),
                r.as_ptr(),
                r.len(),
                len_to_i32(np, "n_points")?,
                n_coords,
                cov.as_mut_ptr(),
                cov.len(),
                report,
            )
        })?;
        Ok(cov)
    }

    pub fn posterior_covariance_batch_unchecked(
        &self,
        options: Option<&raw::gpr_derivative_options_t>,
        r: &[f64],
        n_coords: i32,
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<Vec<f64>> {
        let (np, width) = point_rows(r, n_coords)?;
        let mut cov = vec![0.0f64; joint_covariance_len(np, width)?];
        check(unsafe {
            raw::gpr_model_posterior_covariance_batch(
                self.ptr,
                options_ptr(options),
                r.as_ptr(),
                len_to_i32(np, "n_points")?,
                n_coords,
                cov.as_mut_ptr(),
                report,
            )
        })?;
        Ok(cov)
    }

    /// Condition on oracle rows (`r_new`, `e_new`, `g_new` = dE/dR) at the
    /// current hyperparameters, then predict at the points of `r_query`.
    #[allow(clippy::too_many_arguments)]
    pub fn condition_fixed(
        &mut self,
        options: Option<&raw::gpr_derivative_options_t>,
        r_new: &[f64],
        e_new: &[f64],
        g_new: &[f64],
        r_query: &[f64],
        n_coords: i32,
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<ConditionedPrediction> {
        let (n_new, _) = point_rows(r_new, n_coords)?;
        let (nq, _) = point_rows(r_query, n_coords)?;
        let mut out = ConditionedPrediction {
            energy: vec![0.0; nq],
            gradient: vec![0.0; r_query.len()],
            energy_variance: vec![0.0; nq],
            gradient_variance: vec![0.0; r_query.len()],
        };
        check(unsafe {
            raw::gpr_model_condition_fixed_checked(
                self.ptr,
                options_ptr(options),
                r_new.as_ptr(),
                r_new.len(),
                e_new.as_ptr(),
                e_new.len(),
                g_new.as_ptr(),
                g_new.len(),
                len_to_i32(n_new, "n_new")?,
                r_query.as_ptr(),
                r_query.len(),
                len_to_i32(nq, "n_query")?,
                n_coords,
                out.energy.as_mut_ptr(),
                out.energy.len(),
                out.gradient.as_mut_ptr(),
                out.gradient.len(),
                out.energy_variance.as_mut_ptr(),
                out.energy_variance.len(),
                out.gradient_variance.as_mut_ptr(),
                out.gradient_variance.len(),
                report,
            )
        })?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn condition_fixed_unchecked(
        &mut self,
        options: Option<&raw::gpr_derivative_options_t>,
        r_new: &[f64],
        e_new: &[f64],
        g_new: &[f64],
        r_query: &[f64],
        n_coords: i32,
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<ConditionedPrediction> {
        let (n_new, _) = point_rows(r_new, n_coords)?;
        let (nq, _) = point_rows(r_query, n_coords)?;
        if e_new.len() != n_new || g_new.len() != r_new.len() {
            return Err(invalid_arg("e_new and g_new must match r_new"));
        }
        let mut out = ConditionedPrediction {
            energy: vec![0.0; nq],
            gradient: vec![0.0; r_query.len()],
            energy_variance: vec![0.0; nq],
            gradient_variance: vec![0.0; r_query.len()],
        };
        check(unsafe {
            raw::gpr_model_condition_fixed(
                self.ptr,
                options_ptr(options),
                r_new.as_ptr(),
                e_new.as_ptr(),
                g_new.as_ptr(),
                len_to_i32(n_new, "n_new")?,
                r_query.as_ptr(),
                len_to_i32(nq, "n_query")?,
                n_coords,
                out.energy.as_mut_ptr(),
                out.gradient.as_mut_ptr(),
                out.energy_variance.as_mut_ptr(),
                out.gradient_variance.as_mut_ptr(),
                report,
            )
        })?;
        Ok(out)
    }

    /// Condition on a fixed point (`r_new`, `e_new`, `g_new` = dE/dR) with an
    /// optional exact Hessian `h_new`, then predict at `r_query`.
    #[allow(clippy::too_many_arguments)]
    pub fn condition_fixed_hessian(
        &mut self,
        options: Option<&raw::gpr_derivative_options_t>,
        r_new: &[f64],
        e_new: &[f64],
        g_new: &[f64],
        h_new: Option<&[f64]>,
        r_query: &[f64],
        n_coords: i32,
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<ConditionedPrediction> {
        let (n_new, _) = point_rows(r_new, n_coords)?;
        let (nq, _) = point_rows(r_query, n_coords)?;
        let (h_ptr, h_len) = h_new.map_or((ptr::null(), 0), |h| (h.as_ptr(), h.len()));
        let mut out = ConditionedPrediction {
            energy: vec![0.0; nq],
            gradient: vec![0.0; r_query.len()],
            energy_variance: vec![0.0; nq],
            gradient_variance: vec![0.0; r_query.len()],
        };
        check(unsafe {
            raw::gpr_model_condition_fixed_hessian_checked(
                self.ptr,
                options_ptr(options),
                r_new.as_ptr(),
                r_new.len(),
                e_new.as_ptr(),
                e_new.len(),
                g_new.as_ptr(),
                g_new.len(),
                len_to_i32(n_new, "n_new")?,
                h_ptr,
                h_len,
                None,
                ptr::null_mut(),
                r_query.as_ptr(),
                r_query.len(),
                len_to_i32(nq, "n_query")?,
                n_coords,
                out.energy.as_mut_ptr(),
                out.energy.len(),
                out.gradient.as_mut_ptr(),
                out.gradient.len(),
                out.energy_variance.as_mut_ptr(),
                out.energy_variance.len(),
                out.gradient_variance.as_mut_ptr(),
                out.gradient_variance.len(),
                report,
            )
        })?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn condition_fixed_hessian_unchecked(
        &mut self,
        options: Option<&raw::gpr_derivative_options_t>,
        r_new: &[f64],
        e_new: &[f64],
        g_new: &[f64],
        h_new: Option<&[f64]>,
        r_query: &[f64],
        n_coords: i32,
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<ConditionedPrediction> {
        let (n_new, nc) = point_rows(r_new, n_coords)?;
        let (nq, _) = point_rows(r_query, n_coords)?;
        if e_new.len() != n_new || g_new.len() != r_new.len() {
            return Err(invalid_arg("e_new and g_new must match r_new"));
        }
        if let Some(h) = h_new {
            if h.len() != nc * nc {
                return Err(invalid_arg("h_new must be n_coords^2 long"));
            }
        }
        let h_ptr = h_new.map_or(ptr::null(), |h| h.as_ptr());
        let mut out = ConditionedPrediction {
            energy: vec![0.0; nq],
            gradient: vec![0.0; r_query.len()],
            energy_variance: vec![0.0; nq],
            gradient_variance: vec![0.0; r_query.len()],
        };
        check(unsafe {
            raw::gpr_model_condition_fixed_hessian(
                self.ptr,
                options_ptr(options),
                r_new.as_ptr(),
                e_new.as_ptr(),
                g_new.as_ptr(),
                len_to_i32(n_new, "n_new")?,
                h_ptr,
                None,
                ptr::null_mut(),
                r_query.as_ptr(),
                len_to_i32(nq, "n_query")?,
                n_coords,
                out.energy.as_mut_ptr(),
                out.gradient.as_mut_ptr(),
                out.energy_variance.as_mut_ptr(),
                out.gradient_variance.as_mut_ptr(),
                report,
            )
        })?;
        Ok(out)
    }

    /// Condition on a fixed point (`r_new`, `e_new`, `g_new` = dE/dR) with a
    /// Hessian-vector-product closure `hvp(direction) -> H * direction`, then
    /// predict at `r_query`.
    #[allow(clippy::too_many_arguments)]
    pub fn condition_fixed_hvp(
        &mut self,
        options: Option<&raw::gpr_derivative_options_t>,
        r_new: &[f64],
        e_new: &[f64],
        g_new: &[f64],
        hvp: &mut dyn FnMut(&[f64]) -> Vec<f64>,
        r_query: &[f64],
        n_coords: i32,
        report: &mut raw::gpr_derivative_report_t,
    ) -> Result<ConditionedPrediction> {
        let (n_new, _) = point_rows(r_new, n_coords)?;
        let (nq, _) = point_rows(r_query, n_coords)?;
        let mut state = ClosureHvp { f: hvp };
        let mut out = ConditionedPrediction {
            energy: vec![0.0; nq],
            gradient: vec![0.0; r_query.len()],
            energy_variance: vec![0.0; nq],
            gradient_variance: vec![0.0; r_query.len()],
        };
        check(unsafe {
            raw::gpr_model_condition_fixed_hessian_checked(
                self.ptr,
                options_ptr(options),
                r_new.as_ptr(),
                r_new.len(),
                e_new.as_ptr(),
                e_new.len(),
                g_new.as_ptr(),
                g_new.len(),
                len_to_i32(n_new, "n_new")?,
                ptr::null(),
                0,
                Some(closure_hvp_trampoline),
                &mut state as *mut ClosureHvp<'_> as *mut c_void,
                r_query.as_ptr(),
                r_query.len(),
                len_to_i32(nq, "n_query")?,
                n_coords,
                out.energy.as_mut_ptr(),
                out.energy.len(),
                out.gradient.as_mut_ptr(),
                out.gradient.len(),
                out.energy_variance.as_mut_ptr(),
                out.energy_variance.len(),
                out.gradient_variance.as_mut_ptr(),
                out.gradient_variance.len(),
                report,
            )
        })?;
        Ok(out)
    }
}

struct ClosureHvp<'a> {
    f: &'a mut dyn FnMut(&[f64]) -> Vec<f64>,
}

unsafe extern "C" fn closure_hvp_trampoline(
    n_coords: c_int,
    _positions: *const f64,
    vector: *const f64,
    hv_out: *mut f64,
    user_data: *mut c_void,
) {
    let n = n_coords.max(0) as usize;
    let state = &mut *(user_data as *mut ClosureHvp<'_>);
    let v = std::slice::from_raw_parts(vector, n);
    let out = std::slice::from_raw_parts_mut(hv_out, n);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (state.f)(v))) {
        Ok(hv) if hv.len() == n => out.copy_from_slice(&hv),
        _ => out.fill(f64::NAN),
    }
}

/// The HTST half of a caller's row-major Hessian `h` at `x`.
pub fn htst_half_from_hessian(
    options: Option<&raw::gpr_htst_options_t>,
    masses: Option<&[f64]>,
    h: &[f64],
    x: &[f64],
    kind: raw::gpr_htst_kind_t,
) -> Result<HtstHalf> {
    let n = len_to_i32(x.len(), "x")?;
    let (m_ptr, m_len, n_masses) = masses_parts(masses)?;
    let mut out = HtstHalf {
        half: htst_half_default(),
        frequencies: vec![0.0; x.len()],
        measured: Vec::new(),
    };
    check(unsafe {
        raw::gpr_htst_half_from_hessian_checked(
            htst_options_ptr(options),
            m_ptr,
            m_len,
            n_masses,
            h.as_ptr(),
            h.len(),
            x.as_ptr(),
            x.len(),
            n,
            kind as c_int,
            out.frequencies.as_mut_ptr(),
            out.frequencies.len(),
            &mut out.half,
        )
    })?;
    Ok(out)
}

pub fn htst_half_from_hessian_unchecked(
    options: Option<&raw::gpr_htst_options_t>,
    masses: Option<&[f64]>,
    h: &[f64],
    x: &[f64],
    kind: raw::gpr_htst_kind_t,
) -> Result<HtstHalf> {
    if h.len() != x.len() * x.len() {
        return Err(invalid_arg("h must be x.len()^2 long"));
    }
    let n = len_to_i32(x.len(), "x")?;
    let (m_ptr, _, n_masses) = masses_parts(masses)?;
    let mut out = HtstHalf {
        half: htst_half_default(),
        frequencies: vec![0.0; x.len()],
        measured: Vec::new(),
    };
    check(unsafe {
        raw::gpr_htst_half_from_hessian(
            htst_options_ptr(options),
            m_ptr,
            n_masses,
            h.as_ptr(),
            x.as_ptr(),
            n,
            kind as c_int,
            out.frequencies.as_mut_ptr(),
            &mut out.half,
        )
    })?;
    Ok(out)
}

/// The HTST half at `x` from a trained model and a raw oracle.
///
/// # Safety
/// `oracle` and `user_data` must follow the `gpr_oracle_fn` contract.
pub unsafe fn htst_half_raw(
    model: Option<&Model>,
    oracle: raw::gpr_oracle_fn,
    user_data: *mut c_void,
    options: Option<&raw::gpr_htst_options_t>,
    masses: Option<&[f64]>,
    x: &[f64],
    kind: raw::gpr_htst_kind_t,
) -> Result<HtstHalf> {
    let n = len_to_i32(x.len(), "x")?;
    let (m_ptr, m_len, n_masses) = masses_parts(masses)?;
    let mut out = HtstHalf {
        half: htst_half_default(),
        frequencies: vec![0.0; x.len()],
        measured: vec![0; x.len()],
    };
    check(raw::gpr_htst_half_checked(
        model.map_or(ptr::null_mut(), |m| m.as_ptr()),
        oracle,
        user_data,
        htst_options_ptr(options),
        m_ptr,
        m_len,
        n_masses,
        x.as_ptr(),
        x.len(),
        n,
        kind as c_int,
        out.frequencies.as_mut_ptr(),
        out.frequencies.len(),
        out.measured.as_mut_ptr(),
        out.measured.len(),
        &mut out.half,
    ))?;
    Ok(out)
}

/// # Safety
/// `oracle` and `user_data` must follow the `gpr_oracle_fn` contract.
pub unsafe fn htst_half_raw_unchecked(
    model: Option<&Model>,
    oracle: raw::gpr_oracle_fn,
    user_data: *mut c_void,
    options: Option<&raw::gpr_htst_options_t>,
    masses: Option<&[f64]>,
    x: &[f64],
    kind: raw::gpr_htst_kind_t,
) -> Result<HtstHalf> {
    let n = len_to_i32(x.len(), "x")?;
    let (m_ptr, _, n_masses) = masses_parts(masses)?;
    let mut out = HtstHalf {
        half: htst_half_default(),
        frequencies: vec![0.0; x.len()],
        measured: vec![0; x.len()],
    };
    check(raw::gpr_htst_half(
        model.map_or(ptr::null_mut(), |m| m.as_ptr()),
        oracle,
        user_data,
        htst_options_ptr(options),
        m_ptr,
        n_masses,
        x.as_ptr(),
        n,
        kind as c_int,
        out.frequencies.as_mut_ptr(),
        out.measured.as_mut_ptr(),
        &mut out.half,
    ))?;
    Ok(out)
}

struct ClosureOracle<'a> {
    f: &'a mut dyn FnMut(&[f64]) -> (f64, Vec<f64>),
}

unsafe extern "C" fn closure_oracle_trampoline(
    n_coords: c_int,
    positions: *const f64,
    energy: *mut f64,
    gradient: *mut f64,
    user_data: *mut c_void,
) {
    let n = n_coords.max(0) as usize;
    let state = &mut *(user_data as *mut ClosureOracle<'_>);
    let x = std::slice::from_raw_parts(positions, n);
    let g = std::slice::from_raw_parts_mut(gradient, n);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (state.f)(x))) {
        Ok((e, grad)) if grad.len() == n => {
            *energy = e;
            g.copy_from_slice(&grad);
        }
        _ => {
            // A non-finite value is how the C API learns the oracle failed.
            *energy = f64::NAN;
            g.fill(f64::NAN);
        }
    }
}

/// The HTST half at `x` with a Rust closure as the oracle: it returns the
/// energy and gradient dE/dx. A panic or a wrong-length gradient fails the
/// call with `GPR_ERR_ORACLE`. `oracle` may be `None` in SURROGATE mode.
pub fn htst_half(
    model: Option<&Model>,
    oracle: Option<&mut dyn FnMut(&[f64]) -> (f64, Vec<f64>)>,
    options: Option<&raw::gpr_htst_options_t>,
    masses: Option<&[f64]>,
    x: &[f64],
    kind: raw::gpr_htst_kind_t,
) -> Result<HtstHalf> {
    match oracle {
        Some(f) => {
            let mut state = ClosureOracle { f };
            unsafe {
                htst_half_raw(
                    model,
                    Some(closure_oracle_trampoline),
                    &mut state as *mut ClosureOracle<'_> as *mut c_void,
                    options,
                    masses,
                    x,
                    kind,
                )
            }
        }
        None => unsafe { htst_half_raw(model, None, ptr::null_mut(), options, masses, x, kind) },
    }
}

/// ln nu = minimum.ln_sum - saddle.ln_sum and its spread.
pub fn htst_ln_prefactor(
    minimum: &raw::gpr_htst_half_t,
    saddle: &raw::gpr_htst_half_t,
) -> Result<(f64, f64)> {
    let mut ln_nu = 0.0f64;
    let mut ln_nu_std = 0.0f64;
    check(unsafe { raw::gpr_htst_ln_prefactor(minimum, saddle, &mut ln_nu, &mut ln_nu_std) })?;
    Ok((ln_nu, ln_nu_std))
}

/// Opt the searches started on this thread into prefactor halves.
/// Searches stay off until this call. `None` sets enabled and SURROGATE.
pub fn request_prefactor(
    options: Option<&raw::gpr_htst_options_t>,
    masses: Option<&[f64]>,
) -> Result<()> {
    let (m_ptr, _, n_masses) = masses_parts(masses)?;
    check(unsafe { raw::gpr_request_prefactor(htst_options_ptr(options), m_ptr, n_masses) })
}

/// A half of the last search on this thread; `n_coords` is the search's
/// moving coordinates.
pub fn search_prefactor(point: raw::gpr_htst_point_t, n_coords: i32) -> Result<HtstHalf> {
    let nc = dim_to_usize(n_coords, "n_coords")?;
    let mut out = HtstHalf {
        half: htst_half_default(),
        frequencies: vec![0.0; nc],
        measured: vec![0; nc],
    };
    check(unsafe {
        raw::gpr_search_prefactor_checked(
            point as c_int,
            &mut out.half,
            out.frequencies.as_mut_ptr(),
            out.frequencies.len(),
            out.measured.as_mut_ptr(),
            out.measured.len(),
            n_coords,
        )
    })?;
    Ok(out)
}

pub fn search_prefactor_unchecked(point: raw::gpr_htst_point_t, n_coords: i32) -> Result<HtstHalf> {
    let nc = dim_to_usize(n_coords, "n_coords")?;
    let mut out = HtstHalf {
        half: htst_half_default(),
        frequencies: vec![0.0; nc],
        measured: vec![0; nc],
    };
    check(unsafe {
        raw::gpr_search_prefactor(
            point as c_int,
            &mut out.half,
            out.frequencies.as_mut_ptr(),
            out.measured.as_mut_ptr(),
            n_coords,
        )
    })?;
    Ok(out)
}

impl NebResult {
    /// A half of this GP NEB result; `n_coords` is the band's moving
    /// coordinates.
    pub fn prefactor(&self, point: raw::gpr_htst_point_t, n_coords: i32) -> Result<HtstHalf> {
        let nc = dim_to_usize(n_coords, "n_coords")?;
        let mut out = HtstHalf {
            half: htst_half_default(),
            frequencies: vec![0.0; nc],
            measured: vec![0; nc],
        };
        check(unsafe {
            raw::gpr_neb_result_prefactor_checked(
                self.ptr,
                point as c_int,
                &mut out.half,
                out.frequencies.as_mut_ptr(),
                out.frequencies.len(),
                out.measured.as_mut_ptr(),
                out.measured.len(),
                n_coords,
            )
        })?;
        Ok(out)
    }

    pub fn prefactor_unchecked(&self, point: raw::gpr_htst_point_t, n_coords: i32) -> Result<HtstHalf> {
        let nc = dim_to_usize(n_coords, "n_coords")?;
        let mut out = HtstHalf {
            half: htst_half_default(),
            frequencies: vec![0.0; nc],
            measured: vec![0; nc],
        };
        check(unsafe {
            raw::gpr_neb_result_prefactor(
                self.ptr,
                point as c_int,
                &mut out.half,
                out.frequencies.as_mut_ptr(),
                out.measured.as_mut_ptr(),
                n_coords,
            )
        })?;
        Ok(out)
    }
}

/// Kind of a continuous parameter-search axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsearchAxis {
    Linear,
    Log,
    Integer,
}

impl PsearchAxis {
    fn as_raw(self) -> c_int {
        match self {
            Self::Linear => raw::gpr_psearch_axis_t_GPR_PSEARCH_AXIS_LINEAR as c_int,
            Self::Log => raw::gpr_psearch_axis_t_GPR_PSEARCH_AXIS_LOG as c_int,
            Self::Integer => raw::gpr_psearch_axis_t_GPR_PSEARCH_AXIS_INTEGER as c_int,
        }
    }
}

/// Hyperparameters of a [`ScalarSurrogate`].
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarHyperparameters {
    pub length_scales: Vec<f64>,
    pub signal_variance: f64,
    pub noise_variance: f64,
}

/// Owner of a `gpr_sgp_t`, a scalar Gaussian process for a noisy oracle.
/// Arrays are row-major, one row per point.
pub struct ScalarSurrogate {
    ptr: raw::gpr_sgp_t,
    dimension: i32,
}

unsafe impl Send for ScalarSurrogate {}

impl ScalarSurrogate {
    pub fn new(dimension: i32, kernel: BqKernel) -> Result<Self> {
        let ptr = unsafe { raw::gpr_sgp_create(dimension, kernel.as_raw() as c_int) };
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr, dimension })
        }
    }

    pub fn as_ptr(&self) -> raw::gpr_sgp_t {
        self.ptr
    }

    pub fn dimension(&self) -> i32 {
        self.dimension
    }

    pub fn n_observations(&self) -> i32 {
        unsafe { raw::gpr_sgp_n_observations(self.ptr) }
    }

    pub fn set_kernel(&mut self, kernel: BqKernel) -> Result<()> {
        check(unsafe { raw::gpr_sgp_set_kernel(self.ptr, kernel.as_raw() as c_int) })
    }

    pub fn set_mean_basis(&mut self, basis: BqBasis) -> Result<()> {
        check(unsafe { raw::gpr_sgp_set_mean_basis(self.ptr, basis.as_raw()) })
    }

    pub fn set_hyperparameters(&mut self, hyper: &ScalarHyperparameters) -> Result<()> {
        check(unsafe {
            raw::gpr_sgp_set_hyperparameters_checked(
                self.ptr,
                hyper.length_scales.as_ptr(),
                hyper.length_scales.len(),
                hyper.signal_variance,
                hyper.noise_variance,
            )
        })
    }

    pub fn hyperparameters(&self) -> Result<ScalarHyperparameters> {
        let mut out = ScalarHyperparameters {
            length_scales: vec![0.0; self.dimension.max(0) as usize],
            signal_variance: 0.0,
            noise_variance: 0.0,
        };
        check(unsafe {
            raw::gpr_sgp_get_hyperparameters_checked(
                self.ptr,
                out.length_scales.as_mut_ptr(),
                out.length_scales.len(),
                &mut out.signal_variance,
                &mut out.noise_variance,
            )
        })?;
        Ok(out)
    }

    /// Append rows. `noise_var` is `None` for rows that share the noise
    /// variance hyperparameter.
    pub fn observe(&mut self, x: &[f64], y: &[f64], noise_var: Option<&[f64]>) -> Result<()> {
        let n_obs = len_to_i32(y.len(), "y")?;
        let (noise_ptr, noise_len) = noise_var.map_or((ptr::null(), 0), |v| (v.as_ptr(), v.len()));
        check(unsafe {
            raw::gpr_sgp_observe_checked(
                self.ptr,
                x.as_ptr(),
                x.len(),
                y.as_ptr(),
                y.len(),
                noise_ptr,
                noise_len,
                n_obs,
                self.dimension,
            )
        })
    }

    /// Condition on the rows and return the log marginal likelihood. With
    /// `n_starts` the hyperparameters are fitted first from that many starts.
    pub fn fit(&mut self, n_starts: Option<i32>) -> Result<f64> {
        let mut likelihood = 0.0;
        check(unsafe {
            raw::gpr_sgp_fit_checked(
                self.ptr,
                c_int::from(n_starts.is_some()),
                n_starts.unwrap_or(0),
                &mut likelihood,
            )
        })?;
        Ok(likelihood)
    }

    /// Mean and standard deviation at each query row. A `query_noise_var`
    /// of zero gives the latent standard deviation.
    pub fn predict(&self, x_queries: &[f64], query_noise_var: f64) -> Result<(Vec<f64>, Vec<f64>)> {
        let width = self.dimension.max(1) as usize;
        let n_queries = len_to_i32(x_queries.len() / width, "x_queries")?;
        let mut mean = vec![0.0; n_queries.max(0) as usize];
        let mut std = vec![0.0; n_queries.max(0) as usize];
        check(unsafe {
            raw::gpr_sgp_predict_checked(
                self.ptr,
                x_queries.as_ptr(),
                x_queries.len(),
                n_queries,
                self.dimension,
                query_noise_var,
                mean.as_mut_ptr(),
                mean.len(),
                std.as_mut_ptr(),
                std.len(),
            )
        })?;
        Ok((mean, std))
    }

    /// Decrease in latent predictive variance at `query` from separately
    /// reducing each observed row's noise variance (ABI 1.27).
    pub fn noise_reduction(&self, query: &[f64], reductions: &[f64]) -> Result<Vec<f64>> {
        let mut gains = vec![0.0; reductions.len()];
        check(unsafe {
            raw::gpr_sgp_noise_reduction_checked(
                self.ptr,
                query.as_ptr(),
                query.len(),
                reductions.as_ptr(),
                reductions.len(),
                gains.as_mut_ptr(),
                gains.len(),
            )
        })?;
        Ok(gains)
    }
}

impl Drop for ScalarSurrogate {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { raw::gpr_sgp_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// Standard deviations of the errors of the values given to
/// [`HessianSurrogate::observe`]. Zero means exact.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HessianNoise {
    pub energy: f64,
    pub gradient: f64,
    pub hessian: f64,
}

/// Posterior of a [`HessianSurrogate`], one geometry after another.
#[derive(Debug, Clone, PartialEq)]
pub struct HessianPrediction {
    pub energy: Vec<f64>,
    pub gradient: Vec<f64>,
    /// Symmetric `n_coords` x `n_coords` matrices.
    pub hessian: Vec<f64>,
    pub energy_std: Vec<f64>,
}

/// Owner of a `gpr_hgp_t`, a molecular Gaussian process that learns
/// energies, gradients and Hessians (ABI 1.30). Arrays are row-major, one
/// row per geometry.
pub struct HessianSurrogate {
    ptr: raw::gpr_hgp_t,
    n_coords: i32,
}

unsafe impl Send for HessianSurrogate {}

impl HessianSurrogate {
    /// `atom_types` holds one label per atom, such as the atomic number.
    pub fn new(atom_types: &[i32]) -> Result<Self> {
        let n_coords = len_to_i32(3 * atom_types.len(), "atom_types")?;
        let ptr = unsafe { raw::gpr_hgp_create(atom_types.as_ptr(), atom_types.len()) };
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr, n_coords })
        }
    }

    pub fn as_ptr(&self) -> raw::gpr_hgp_t {
        self.ptr
    }

    pub fn n_coords(&self) -> i32 {
        self.n_coords
    }

    pub fn n_observations(&self) -> i32 {
        unsafe { raw::gpr_hgp_n_observations(self.ptr) }
    }

    /// Length scales, one per pair of atom types, and the signal variance.
    pub fn hyperparameters(&self) -> Result<(Vec<f64>, f64)> {
        let mut count: c_int = 0;
        let mut signal = 0.0;
        check(unsafe {
            raw::gpr_hgp_get_hyperparameters_checked(
                self.ptr,
                ptr::null_mut(),
                0,
                &mut count,
                &mut signal,
            )
        })?;
        let mut scales = vec![0.0; count.max(0) as usize];
        check(unsafe {
            raw::gpr_hgp_get_hyperparameters_checked(
                self.ptr,
                scales.as_mut_ptr(),
                scales.len(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        })?;
        Ok((scales, signal))
    }

    /// Append geometries, all with a Hessian or all without.
    pub fn observe(
        &mut self,
        positions: &[f64],
        energies: &[f64],
        gradients: &[f64],
        hessians: Option<&[f64]>,
        noise: HessianNoise,
    ) -> Result<()> {
        let n_obs = len_to_i32(energies.len(), "energies")?;
        let (hessian_ptr, hessian_len) =
            hessians.map_or((ptr::null(), 0), |h| (h.as_ptr(), h.len()));
        check(unsafe {
            raw::gpr_hgp_observe_checked(
                self.ptr,
                positions.as_ptr(),
                positions.len(),
                energies.as_ptr(),
                energies.len(),
                gradients.as_ptr(),
                gradients.len(),
                hessian_ptr,
                hessian_len,
                n_obs,
                self.n_coords,
                noise.energy,
                noise.gradient,
                noise.hessian,
            )
        })
    }

    /// Condition on the geometries and return the log marginal likelihood.
    /// With `optimize` the length scales are fitted first.
    pub fn fit(&mut self, optimize: bool) -> Result<f64> {
        let mut likelihood = 0.0;
        check(unsafe {
            raw::gpr_hgp_fit_checked(self.ptr, c_int::from(optimize), &mut likelihood)
        })?;
        Ok(likelihood)
    }

    /// Posterior mean with its derivatives, and the energy's deviation.
    pub fn predict(&self, positions: &[f64]) -> Result<HessianPrediction> {
        let width = self.n_coords as usize;
        let points = positions.len() / width;
        let n_points = len_to_i32(points, "positions")?;
        let mut out = HessianPrediction {
            energy: vec![0.0; points],
            gradient: vec![0.0; points * width],
            hessian: vec![0.0; points * width * width],
            energy_std: vec![0.0; points],
        };
        check(unsafe {
            raw::gpr_hgp_predict_checked(
                self.ptr,
                positions.as_ptr(),
                positions.len(),
                n_points,
                self.n_coords,
                out.energy.as_mut_ptr(),
                out.energy.len(),
                out.gradient.as_mut_ptr(),
                out.gradient.len(),
                out.hessian.as_mut_ptr(),
                out.hessian.len(),
                out.energy_std.as_mut_ptr(),
                out.energy_std.len(),
            )
        })?;
        Ok(out)
    }
}

impl Drop for HessianSurrogate {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { raw::gpr_hgp_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// Owner of a `gpr_psearch_t`: ask-and-tell minimization over a box.
pub struct ParameterSearch {
    ptr: raw::gpr_psearch_t,
    dimension: i32,
}

unsafe impl Send for ParameterSearch {}

impl ParameterSearch {
    /// `axis_kind` is `None` for linear axes.
    pub fn new(
        lower: &[f64],
        upper: &[f64],
        axis_kind: Option<&[PsearchAxis]>,
        kernel: BqKernel,
        noisy: bool,
    ) -> Result<Self> {
        let dimension = len_to_i32(lower.len(), "lower")?;
        let kinds: Vec<c_int> =
            axis_kind.map_or_else(Vec::new, |k| k.iter().map(|a| a.as_raw()).collect());
        let (kind_ptr, kind_len) = if axis_kind.is_some() {
            (kinds.as_ptr(), kinds.len())
        } else {
            (ptr::null(), 0)
        };
        let ptr = unsafe {
            raw::gpr_psearch_create(
                lower.as_ptr(),
                lower.len(),
                upper.as_ptr(),
                upper.len(),
                kind_ptr,
                kind_len,
                dimension,
                kernel.as_raw() as c_int,
                c_int::from(noisy),
            )
        };
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr, dimension })
        }
    }

    pub fn as_ptr(&self) -> raw::gpr_psearch_t {
        self.ptr
    }

    pub fn dimension(&self) -> i32 {
        self.dimension
    }

    pub fn set_allowed_values(&mut self, axis: i32, values: &[f64], categorical: bool) -> Result<()> {
        check(unsafe {
            raw::gpr_psearch_set_allowed_values_checked(
                self.ptr,
                axis,
                values.as_ptr(),
                values.len(),
                c_int::from(categorical),
            )
        })
    }

    /// Report evaluated rows. `noise_var` and `constraint` are `None` when
    /// not supplied; a constraint is feasible at or below zero.
    pub fn observe(
        &mut self,
        x: &[f64],
        y: &[f64],
        noise_var: Option<&[f64]>,
        constraint: Option<&[f64]>,
    ) -> Result<()> {
        let n_obs = len_to_i32(y.len(), "y")?;
        let (noise_ptr, noise_len) = noise_var.map_or((ptr::null(), 0), |v| (v.as_ptr(), v.len()));
        let (constraint_ptr, constraint_len) =
            constraint.map_or((ptr::null(), 0), |v| (v.as_ptr(), v.len()));
        check(unsafe {
            raw::gpr_psearch_observe_checked(
                self.ptr,
                x.as_ptr(),
                x.len(),
                y.as_ptr(),
                y.len(),
                noise_ptr,
                noise_len,
                constraint_ptr,
                constraint_len,
                n_obs,
                self.dimension,
            )
        })
    }

    /// Up to `q` rows to evaluate next, row-major.
    pub fn propose(&mut self, q: i32) -> Result<Vec<f64>> {
        let width = self.dimension.max(0) as usize;
        let mut out = vec![0.0; q.max(0) as usize * width];
        let mut proposed: c_int = 0;
        check(unsafe {
            raw::gpr_psearch_propose_checked(
                self.ptr,
                q,
                out.as_mut_ptr(),
                out.len(),
                self.dimension,
                &mut proposed,
            )
        })?;
        out.truncate(proposed.max(0) as usize * width);
        Ok(out)
    }

    /// The incumbent parameters and its loss (the posterior mean for a
    /// noisy search).
    pub fn best(&mut self) -> Result<(Vec<f64>, f64)> {
        let mut x = vec![0.0; self.dimension.max(0) as usize];
        let mut loss = 0.0;
        check(unsafe {
            raw::gpr_psearch_best_checked(self.ptr, x.as_mut_ptr(), x.len(), &mut loss)
        })?;
        Ok((x, loss))
    }
}

impl Drop for ParameterSearch {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { raw::gpr_psearch_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}
