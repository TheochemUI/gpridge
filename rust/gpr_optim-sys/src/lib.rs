//! FFI bindings to the gpr_optim C API and generic rgpot engine session.
//!
//! The handles are opaque. The declarations are generated from `gpr_optim_c.h`
//! and `rgpot_engine_c_abi.h` by bindgen when this crate is built.

#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(dead_code)]
#![allow(clippy::all)]

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

#[cfg(feature = "link")]
pub mod safe;

#[cfg(feature = "runtime")]
pub mod session;
