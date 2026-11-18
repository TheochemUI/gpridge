//! FFI bindings to the gpr_optim C API.
//!
//! The handles are opaque. The functions are generated from `gpr_optim_c.h`
//! by bindgen when this crate is built, and they link the installed
//! `libgpr_optim`.

#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(dead_code)]
#![allow(clippy::all)]

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

pub mod safe;
