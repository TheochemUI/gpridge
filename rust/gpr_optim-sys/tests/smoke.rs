use std::ffi::CStr;

#[test]
fn version_matches_the_loaded_library() {
    unsafe {
        let version = CStr::from_ptr(gpr_optim_sys::gpr_version());
        let text = version.to_str().expect("version is utf-8");
        assert!(
            text.starts_with("0."),
            "unexpected gpr_version() {text:?}"
        );
        let status = gpr_optim_sys::gpr_abi_check(
            gpr_optim_sys::GPR_C_ABI_MAJOR as i32,
            gpr_optim_sys::GPR_C_ABI_MINOR as i32,
        );
        assert_eq!(status, 0, "gpr_abi_check failed: {status}");
    }
}
