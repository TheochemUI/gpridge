//! Safe, idiomatic Rust wrappers over the raw `gpr_optim_c.h` bindings.

use std::ffi::{CStr, CString};
use std::fmt;
use std::os::raw::{c_char, c_int, c_long, c_void};
use std::ptr;

use crate as raw;

/// Error returned when a `libgpr_optim` C call fails.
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

pub use abi_check as check_abi;

pub fn version() -> String {
    unsafe { cstr_to_string(raw::gpr_version()) }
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
            raw::gpr_model_predict_hessian(self.ptr, r_query.as_ptr(), h.as_mut_ptr(), n_coords)
        })?;
        Ok(h)
    }

    pub fn predict_hessian_action(&self, r_query: &[f64], v: &[f64]) -> Result<Vec<f64>> {
        let n_coords = r_query.len() as i32;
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

    /// Optimizer iterations of the last train: with rgmin the SCG steps plus
    /// the L-BFGS fallback steps, with the builtin SCG the SCG steps only.
    pub fn fit_iterations(&self) -> i32 {
        unsafe { raw::gpr_model_fit_iterations(self.ptr) }
    }

    pub fn fit_restarts(&self) -> Result<i32> {
        let mut out = 0i32;
        check(unsafe { raw::gpr_model_fit_restarts(self.ptr, &mut out) })?;
        Ok(out)
    }

    pub fn fit_stop_reason(&self) -> String {
        unsafe { cstr_to_string(raw::gpr_model_fit_stop_reason(self.ptr)) }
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
        if n > 0 {
            check(unsafe { raw::gpr_model_get_lengthscales(self.ptr, out.as_mut_ptr()) })?;
        }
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

    pub fn jitter(&self) -> Result<f64> {
        let mut out = 0.0f64;
        check(unsafe { raw::gpr_model_get_jitter(self.ptr, &mut out) })?;
        Ok(out)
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

pub fn set_linalg_mode(mode: &str) -> Result<()> {
    let c = to_cstring(mode)?;
    check(unsafe { raw::gpr_set_linalg_mode(c.as_ptr()) })
}

pub fn linalg_mode() -> String {
    unsafe { cstr_to_string(raw::gpr_linalg_mode()) }
}

pub fn set_linalg_threads(threads: i32) -> Result<()> {
    check(unsafe { raw::gpr_set_linalg_threads(threads) })
}

pub fn set_library_serial(enabled: bool) -> Result<()> {
    check(unsafe { raw::gpr_set_library_serial(if enabled { 1 } else { 0 }) })
}

pub fn set_training_product(spec: &str) -> Result<()> {
    let c = to_cstring(spec)?;
    check(unsafe { raw::gpr_set_training_product(c.as_ptr()) })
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

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ExpertMergeRule {
    Poe = 0,
    Gpoe = 1,
    Bcm = 2,
    Rbcm = 3,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum KohKernel {
    SquaredExponential = 0,
    Matern52 = 1,
}

pub struct KernelExpr {
    ptr: raw::gpr_kernel_t,
}

impl KernelExpr {
    fn from_raw(ptr: raw::gpr_kernel_t) -> Result<Self> {
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn as_ptr(&self) -> raw::gpr_kernel_t {
        self.ptr
    }

    pub fn squared_exponential(lengths: &[f64], variance: f64) -> Result<Self> {
        let n = len_to_i32(lengths.len(), "lengths")?;
        Self::from_raw(unsafe { raw::gpr_kernel_squared_exponential(lengths.as_ptr(), n, variance) })
    }

    pub fn matern52(lengths: &[f64], variance: f64) -> Result<Self> {
        let n = len_to_i32(lengths.len(), "lengths")?;
        Self::from_raw(unsafe { raw::gpr_kernel_matern52(lengths.as_ptr(), n, variance) })
    }

    pub fn constant(variance: f64, dimension: i32) -> Result<Self> {
        Self::from_raw(unsafe { raw::gpr_kernel_constant(variance, dimension) })
    }

    pub fn linear(variances: &[f64], offset: Option<&[f64]>) -> Result<Self> {
        let n = len_to_i32(variances.len(), "variances")?;
        if let Some(off) = offset {
            if off.len() != variances.len() {
                return Err(invalid_arg("offset length disagrees with variances"));
            }
        }
        let off_ptr = offset.map_or(ptr::null(), |o| o.as_ptr());
        Self::from_raw(unsafe { raw::gpr_kernel_linear(variances.as_ptr(), off_ptr, n) })
    }

    pub fn sum(&self, other: &Self) -> Result<Self> {
        Self::from_raw(unsafe { raw::gpr_kernel_sum(self.ptr, other.ptr) })
    }

    pub fn product(&self, other: &Self) -> Result<Self> {
        Self::from_raw(unsafe { raw::gpr_kernel_product(self.ptr, other.ptr) })
    }

    pub fn scale(&self, factor: f64) -> Result<Self> {
        Self::from_raw(unsafe { raw::gpr_kernel_scale(factor, self.ptr) })
    }

    pub fn active_dims(&self, dims: &[i32], ambient_dim: i32) -> Result<Self> {
        let n = len_to_i32(dims.len(), "dims")?;
        Self::from_raw(unsafe { raw::gpr_kernel_active_dims(self.ptr, dims.as_ptr(), n, ambient_dim) })
    }

    pub fn species_active_dims(&self, atoms: &Atoms, atomic_number: i32) -> Result<Self> {
        Self::from_raw(unsafe {
            raw::gpr_kernel_species_active_dims(self.ptr, atoms.as_ptr(), atomic_number)
        })
    }

    /// # Safety
    /// `warp` and `user` must stay valid for all evaluations of the returned kernel.
    pub unsafe fn warp_raw(&self, warp: raw::gpr_warp_fn, user: *mut c_void) -> Result<Self> {
        Self::from_raw(raw::gpr_kernel_warp(self.ptr, warp, user))
    }

    /// # Safety
    /// `feature` and `user` must stay valid for all evaluations of the returned kernel.
    pub unsafe fn change_of_variables_raw(
        &self,
        n_in: i32,
        n_feat: i32,
        feature: raw::gpr_feature_fn,
        user: *mut c_void,
    ) -> Result<Self> {
        Self::from_raw(raw::gpr_kernel_change_of_variables(
            self.ptr, n_in, n_feat, feature, user,
        ))
    }

    pub fn inverse_distance(&self, atoms: &Atoms) -> Result<Self> {
        Self::from_raw(unsafe { raw::gpr_kernel_inverse_distance(self.ptr, atoms.as_ptr()) })
    }

    pub fn invariant_swap(&self, i: i32, j: i32, dimension: i32) -> Result<Self> {
        Self::from_raw(unsafe { raw::gpr_kernel_invariant_swap(self.ptr, i, j, dimension) })
    }

    pub fn periodize(&self, shifts: &[f64], n_shifts: i32, dimension: i32) -> Result<Self> {
        if n_shifts <= 0 || dimension <= 0 {
            return Err(invalid_arg("n_shifts and dimension must be positive"));
        }
        let needed = (n_shifts as usize)
            .checked_mul(dimension as usize)
            .ok_or_else(|| invalid_arg("shifts shape overflows"))?;
        if shifts.len() != needed {
            return Err(invalid_arg("shifts length must equal n_shifts * dimension"));
        }
        Self::from_raw(unsafe {
            raw::gpr_kernel_periodize(self.ptr, shifts.as_ptr(), shifts.len(), n_shifts, dimension)
        })
    }

    pub fn covariance(
        &self,
        left: &[f64],
        n_left: i32,
        right: &[f64],
        n_right: i32,
        n_cols: i32,
        left_channel: i32,
        right_channel: i32,
    ) -> Result<Vec<f64>> {
        if n_left < 0 || n_right < 0 || n_cols <= 0 {
            return Err(invalid_arg("covariance dimensions must be valid"));
        }
        let out_len = (n_left as usize)
            .checked_mul(n_right as usize)
            .ok_or_else(|| invalid_arg("covariance output size overflows"))?;
        let mut out = vec![0.0f64; out_len];
        check(unsafe {
            raw::gpr_kernel_covariance_checked(
                self.ptr,
                left.as_ptr(),
                left.len(),
                n_left,
                right.as_ptr(),
                right.len(),
                n_right,
                n_cols,
                left_channel,
                right_channel,
                out.as_mut_ptr(),
                out.len(),
            )
        })?;
        Ok(out)
    }
}

impl Drop for KernelExpr {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { raw::gpr_kernel_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct PriorExpr {
    ptr: raw::gpr_prior_t,
}

impl PriorExpr {
    fn from_raw(ptr: raw::gpr_prior_t) -> Result<Self> {
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn as_ptr(&self) -> raw::gpr_prior_t {
        self.ptr
    }

    pub fn mean_constant(value: f64) -> Result<Self> {
        Self::from_raw(unsafe { raw::gpr_prior_mean_constant(value) })
    }

    pub fn mean_linear(slope: &[f64], intercept: f64) -> Result<Self> {
        let n = len_to_i32(slope.len(), "slope")?;
        Self::from_raw(unsafe { raw::gpr_prior_mean_linear(slope.as_ptr(), n, intercept) })
    }

    pub fn mean_rgpot(backend: &str, scale: f64) -> Result<Self> {
        let c_name = to_cstring(backend)?;
        Self::from_raw(unsafe { raw::gpr_prior_mean_rgpot(c_name.as_ptr(), scale) })
    }

    pub fn mean_potential(pot: &Potential, atoms: &Atoms, scale: f64) -> Result<Self> {
        Self::from_raw(unsafe {
            raw::gpr_prior_mean_potential(pot.as_ptr(), atoms.as_ptr(), scale)
        })
    }

    pub fn multifidelity(rho: f64, low: &KernelExpr, delta: &KernelExpr) -> Result<Self> {
        Self::from_raw(unsafe { raw::gpr_prior_multifidelity(rho, low.as_ptr(), delta.as_ptr()) })
    }

    pub fn with_kernel(&self, kernel: &KernelExpr) -> Result<Self> {
        Self::from_raw(unsafe { raw::gpr_prior_with_kernel(self.ptr, kernel.as_ptr()) })
    }

    pub fn multifidelity_covariance(
        &self,
        left_fidelity: i32,
        right_fidelity: i32,
        left: &[f64],
        n_left: i32,
        right: &[f64],
        n_right: i32,
        n_cols: i32,
        left_channel: i32,
        right_channel: i32,
    ) -> Result<Vec<f64>> {
        if n_left < 0 || n_right < 0 || n_cols <= 0 {
            return Err(invalid_arg("covariance dimensions invalid"));
        }
        let out_len = (n_left as usize)
            .checked_mul(n_right as usize)
            .ok_or_else(|| invalid_arg("output size overflows"))?;
        let mut out = vec![0.0f64; out_len];
        check(unsafe {
            raw::gpr_prior_multifidelity_covariance_checked(
                self.ptr,
                left_fidelity,
                right_fidelity,
                left.as_ptr(),
                left.len(),
                n_left,
                right.as_ptr(),
                right.len(),
                n_right,
                n_cols,
                left_channel,
                right_channel,
                out.as_mut_ptr(),
                out.len(),
            )
        })?;
        Ok(out)
    }
}

impl Drop for PriorExpr {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { raw::gpr_prior_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

impl Model {
    pub fn set_prior(&mut self, prior: &PriorExpr) -> Result<()> {
        check(unsafe { raw::gpr_model_set_prior(self.ptr, prior.as_ptr()) })
    }

    pub fn set_prior_merge(&mut self, name: &str) -> Result<()> {
        let c_name = to_cstring(name)?;
        check(unsafe { raw::gpr_model_set_prior_merge(self.ptr, c_name.as_ptr()) })
    }
}

pub fn merge_experts(
    rule: ExpertMergeRule,
    means: &[f64],
    variances: &[f64],
    beta: Option<&[f64]>,
    prior_mean: f64,
    prior_variance: f64,
) -> Result<(f64, f64)> {
    let n = len_to_i32(means.len(), "means")?;
    let (beta_ptr, beta_len) = beta.map_or((ptr::null(), 0), |b| (b.as_ptr(), b.len()));
    let mut m = 0.0f64;
    let mut v = 0.0f64;
    check(unsafe {
        raw::gpr_prior_merge_experts_checked(
            rule as c_int,
            means.as_ptr(),
            means.len(),
            variances.as_ptr(),
            variances.len(),
            beta_ptr,
            beta_len,
            n,
            prior_mean,
            prior_variance,
            &mut m,
            &mut v,
        )
    })?;
    Ok((m, v))
}

pub fn learn_expert_weights(
    targets: &[f64],
    expert_means: &[f64],
    expert_variances: &[f64],
    n_obs: i32,
    n_experts: i32,
) -> Result<Vec<f64>> {
    if n_experts <= 0 {
        return Err(invalid_arg("n_experts must be positive"));
    }
    let mut out = vec![0.0f64; n_experts as usize];
    check(unsafe {
        raw::gpr_prior_learn_expert_weights_checked(
            targets.as_ptr(),
            targets.len(),
            expert_means.as_ptr(),
            expert_means.len(),
            expert_variances.as_ptr(),
            expert_variances.len(),
            n_obs,
            n_experts,
            out.as_mut_ptr(),
            out.len(),
        )
    }        )?;
    Ok(out)
}

/// Total prior-surface evaluations, counted separately from target-oracle
/// calls (gpr_prior_evaluations).
pub fn prior_evaluations() -> i64 {
    unsafe { raw::gpr_prior_evaluations() as i64 }
}

pub struct KohModel {
    ptr: raw::gpr_koh_t,
}

impl KohModel {
    pub fn new(
        low_kernel: KohKernel,
        discrepancy_kernel: KohKernel,
        ard: bool,
        learn_rho: bool,
        learn_noise: bool,
        rho: f64,
        low_noise_var: f64,
        high_noise_var: f64,
    ) -> Result<Self> {
        let ptr = unsafe {
            raw::gpr_koh_create(
                low_kernel as c_int,
                discrepancy_kernel as c_int,
                i32::from(ard),
                i32::from(learn_rho),
                i32::from(learn_noise),
                rho,
                low_noise_var,
                high_noise_var,
            )
        };
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr })
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fit_scalar(
        &self,
        x_low: &[f64],
        e_low: &[f64],
        n_low: i32,
        x_high: &[f64],
        e_high: &[f64],
        n_high: i32,
        n_dims: i32,
        optimize: bool,
    ) -> Result<()> {
        check(unsafe {
            raw::gpr_koh_fit_checked(
                self.ptr,
                x_low.as_ptr(),
                x_low.len(),
                e_low.as_ptr(),
                e_low.len(),
                ptr::null(),
                0,
                n_low,
                x_high.as_ptr(),
                x_high.len(),
                e_high.as_ptr(),
                e_high.len(),
                ptr::null(),
                0,
                n_high,
                n_dims,
                i32::from(optimize),
            )
        })
    }

    pub fn fit_surface_scalar(
        &self,
        low_prior: &PriorExpr,
        atoms: Option<&Atoms>,
        x_high: &[f64],
        e_high: &[f64],
        n_high: i32,
        n_dims: i32,
        optimize: bool,
    ) -> Result<()> {
        check(unsafe {
            raw::gpr_koh_fit_surface_checked(
                self.ptr,
                low_prior.as_ptr(),
                atoms.map_or(ptr::null_mut(), |a| a.as_ptr()),
                x_high.as_ptr(),
                x_high.len(),
                e_high.as_ptr(),
                e_high.len(),
                ptr::null(),
                0,
                n_high,
                n_dims,
                i32::from(optimize),
            )
        })
    }

    pub fn predict_scalar(&self, queries: &[f64], n_queries: i32, n_dims: i32) -> Result<(Vec<f64>, Vec<f64>)> {
        if n_queries < 0 || n_dims <= 0 {
            return Err(invalid_arg("invalid query dimensions"));
        }
        let nq = n_queries as usize;
        let mut mean = vec![0.0f64; nq];
        let mut var = vec![0.0f64; nq];
        check(unsafe {
            raw::gpr_koh_predict_checked(
                self.ptr,
                queries.as_ptr(),
                queries.len(),
                n_queries,
                n_dims,
                mean.as_mut_ptr(),
                mean.len(),
                var.as_mut_ptr(),
                var.len(),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                0,
            )
        })?;
        Ok((mean, var))
    }

    pub fn rho(&self) -> Result<f64> {
        let mut r = 0.0f64;
        check(unsafe { raw::gpr_koh_get_rho(self.ptr, &mut r) })?;
        Ok(r)
    }
}

impl Drop for KohModel {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { raw::gpr_koh_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct Committee {
    ptr: raw::gpr_committee_t,
}

impl Committee {
    pub fn new(rule: ExpertMergeRule, weights: Option<&[f64]>) -> Result<Self> {
        let (w_ptr, w_len, n_w) = match weights {
            Some(w) => (w.as_ptr(), w.len(), len_to_i32(w.len(), "weights")?),
            None => (ptr::null(), 0, 0),
        };
        let ptr = unsafe { raw::gpr_committee_create(rule as c_int, w_ptr, w_len, n_w) };
        if ptr.is_null() {
            Err(last_error_err())
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn add_model(&mut self, model: &Model) -> Result<()> {
        check(unsafe { raw::gpr_committee_add_model(self.ptr, model.ptr) })
    }

    pub fn predict(&self, query: &[f64]) -> Result<(f64, f64, Vec<f64>, Vec<f64>)> {
        let n_dims = len_to_i32(query.len(), "query")?;
        let mut e = 0.0f64;
        let mut ev = 0.0f64;
        let mut g = vec![0.0f64; query.len()];
        let mut gv = vec![0.0f64; query.len()];
        check(unsafe {
            raw::gpr_committee_predict_checked(
                self.ptr,
                query.as_ptr(),
                query.len(),
                n_dims,
                &mut e,
                &mut ev,
                g.as_mut_ptr(),
                g.len(),
                gv.as_mut_ptr(),
                gv.len(),
            )
        })?;
        Ok((e, ev, g, gv))
    }
}

impl Drop for Committee {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { raw::gpr_committee_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}
