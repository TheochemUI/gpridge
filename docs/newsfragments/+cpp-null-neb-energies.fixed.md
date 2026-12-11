`gpr::capi::NebResult::all_energies` calls `gpr_neb_result_all_energies` when the result reports no images. A null result throws `GPR_ERR_NULL_HANDLE`.
