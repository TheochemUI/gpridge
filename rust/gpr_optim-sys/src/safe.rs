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

pub fn calibration_report_default() -> raw::gpr_calibration_report_t {
    unsafe { std::mem::zeroed() }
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

/// Whether a fitted posterior explains measured rows (`gpr_rows_verdict_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowsVerdict {
    Unmeasurable,
    Consistent,
    Contradicted,
}

/// Verdict of `Model::rows_agree` with the evidence against the posterior in nats.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowsAgreement {
    pub verdict: RowsVerdict,
    pub evidence_nats: f64,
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

    pub fn train_warm(
        &mut self,
        r: &[f64],
        e: &[f64],
        g: &[f64],
        n_obs: i32,
        n_coords: i32,
    ) -> Result<()> {
        check(unsafe {
            raw::gpr_model_train_warm_checked(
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

    /// Judge measured rows (positions, energies and gradients) against the
    /// posterior. The evidence of every judged row accumulates in the model
    /// until the next fit, and the returned `evidence_nats` is the running
    /// total. It is a refit heuristic that bounds no action or rate.
    pub fn rows_agree(
        &mut self,
        r: &[f64],
        e: &[f64],
        g: &[f64],
        n_rows: i32,
        n_coords: i32,
        force_norm: raw::gpr_conv_norm_t,
    ) -> Result<RowsAgreement> {
        let mut verdict: c_int = 0;
        let mut evidence_nats = 0.0f64;
        check(unsafe {
            raw::gpr_model_rows_agree_checked(
                self.ptr,
                r.as_ptr(),
                r.len(),
                e.as_ptr(),
                e.len(),
                g.as_ptr(),
                g.len(),
                n_rows,
                n_coords,
                force_norm as c_int,
                &mut verdict,
                &mut evidence_nats,
            )
        })?;
        let verdict = match raw::gpr_rows_verdict_t::try_from(verdict) {
            Ok(raw::gpr_rows_verdict_t_GPR_ROWS_UNMEASURABLE) => RowsVerdict::Unmeasurable,
            Ok(raw::gpr_rows_verdict_t_GPR_ROWS_CONSISTENT) => RowsVerdict::Consistent,
            Ok(raw::gpr_rows_verdict_t_GPR_ROWS_CONTRADICTED) => RowsVerdict::Contradicted,
            _ => {
                return Err(Error {
                    status: raw::GPR_ERR_INTERNAL,
                    status_name: "GPR_ERR_INTERNAL".to_owned(),
                    message: format!("library returned the unknown rows verdict {verdict}"),
                })
            }
        };
        Ok(RowsAgreement {
            verdict,
            evidence_nats,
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

    pub fn fit_iterations(&self) -> i32 {
        unsafe { raw::gpr_model_fit_iterations(self.ptr) }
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
