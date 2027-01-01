// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

//! Consolidated integration test binary for `gpridge-sys`.
//!
//! Runs every `libgpridge` test sequentially on the main thread so ScaLAPACK
//! builds using `MPI_THREAD_FUNNELED` and tests exercising process-global C API
//! settings (`set_linalg_threads`, `train_phase_reset`, `request_prefactor`)
//! never contend across worker threads.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::process::ExitCode;

mod bayesian_quadrature;
mod bq_api_coverage;
mod capi_parity;
mod free_energy_surrogate;
mod hessian_surrogate;
mod prefactor;
mod scalar_surrogate;
mod smoke;
mod uninitialised_lengthscales;

struct TestCase {
    name: &'static str,
    run: fn(),
}

const TESTS: &[TestCase] = &[
    TestCase {
        name: "bayesian_quadrature::one_dimensional_constructor_uses_safe_defaults",
        run: bayesian_quadrature::one_dimensional_constructor_uses_safe_defaults,
    },
    TestCase {
        name: "bayesian_quadrature::heteroscedastic_training_integration_and_loo_scores",
        run: bayesian_quadrature::heteroscedastic_training_integration_and_loo_scores,
    },
    TestCase {
        name:
            "bayesian_quadrature::cumulative_1d_convenience_and_seeded_sampling_are_deterministic",
        run: bayesian_quadrature::cumulative_1d_convenience_and_seeded_sampling_are_deterministic,
    },
    TestCase {
        name: "bayesian_quadrature::runtime_integral_and_sample_shape_match_the_c_reference",
        run: bayesian_quadrature::runtime_integral_and_sample_shape_match_the_c_reference,
    },
    TestCase {
        name: "bayesian_quadrature::cumulative_nd_and_candidate_noise_interpolation_or_override",
        run: bayesian_quadrature::cumulative_nd_and_candidate_noise_interpolation_or_override,
    },
    TestCase {
        name:
            "bayesian_quadrature::explicit_box_matches_the_inferred_box_when_endpoints_are_present",
        run: bayesian_quadrature::explicit_box_matches_the_inferred_box_when_endpoints_are_present,
    },
    TestCase {
        name: "bq_api_coverage::construction_and_handle_queries",
        run: bq_api_coverage::construction_and_handle_queries,
    },
    TestCase {
        name: "bq_api_coverage::prediction_matches_the_single_observation_closed_form",
        run: bq_api_coverage::prediction_matches_the_single_observation_closed_form,
    },
    TestCase {
        name: "bq_api_coverage::kernel_mean_and_double_integral_match_erf_closed_forms",
        run: bq_api_coverage::kernel_mean_and_double_integral_match_erf_closed_forms,
    },
    TestCase {
        name: "bq_api_coverage::hyperparameter_setters_and_getters_keep_closed_form_values",
        run: bq_api_coverage::hyperparameter_setters_and_getters_keep_closed_form_values,
    },
    TestCase {
        name: "bq_api_coverage::signal_variance_keeps_trained_ard_lengthscales",
        run: bq_api_coverage::signal_variance_keeps_trained_ard_lengthscales,
    },
    TestCase {
        name: "bq_api_coverage::reset_drops_observations_and_applies_the_new_configuration",
        run: bq_api_coverage::reset_drops_observations_and_applies_the_new_configuration,
    },
    TestCase {
        name: "bq_api_coverage::basis_selection_round_trips_and_returns_the_enum",
        run: bq_api_coverage::basis_selection_round_trips_and_returns_the_enum,
    },
    TestCase {
        name: "bq_api_coverage::measures_integrate_a_constant_exactly_with_the_constant_basis",
        run: bq_api_coverage::measures_integrate_a_constant_exactly_with_the_constant_basis,
    },
    TestCase {
        name: "bq_api_coverage::affine_basis_integrates_an_affine_function_exactly",
        run: bq_api_coverage::affine_basis_integrates_an_affine_function_exactly,
    },
    TestCase {
        name: "bq_api_coverage::append_and_fit_hyperparameters_report_their_results",
        run: bq_api_coverage::append_and_fit_hyperparameters_report_their_results,
    },
    TestCase {
        name: "bq_api_coverage::batch_selection_agrees_with_candidate_reductions",
        run: bq_api_coverage::batch_selection_agrees_with_candidate_reductions,
    },
    TestCase {
        name: "bq_api_coverage::cumulative_loo_and_integrals_are_reachable",
        run: bq_api_coverage::cumulative_loo_and_integrals_are_reachable,
    },
    TestCase {
        name: "bq_api_coverage::explicit_box_is_stored_and_checked_for_appended_rows",
        run: bq_api_coverage::explicit_box_is_stored_and_checked_for_appended_rows,
    },
    TestCase {
        name: "capi_parity::use_hssvd_backend_reaches_the_c_api_as_a_gpr_hssvd_backend_t",
        run: capi_parity::use_hssvd_backend_reaches_the_c_api_as_a_gpr_hssvd_backend_t,
    },
    TestCase {
        name: "capi_parity::abi_1_12_model_hvp_support_rff_and_conditioning",
        run: capi_parity::abi_1_12_model_hvp_support_rff_and_conditioning,
    },
    TestCase {
        name: "capi_parity::potential_with_uncertainty_uncertified_stop_and_minimize",
        run: capi_parity::potential_with_uncertainty_uncertified_stop_and_minimize,
    },
    TestCase {
        name: "capi_parity::safe_wrappers_reject_undersized_and_negative_dims",
        run: capi_parity::safe_wrappers_reject_undersized_and_negative_dims,
    },
    #[cfg(feature = "runtime")]
    TestCase {
        name:
            "capi_parity::residual_session_embedding_invariance_training_gradients_and_validation",
        run: capi_parity::residual_session_embedding_invariance_training_gradients_and_validation,
    },
    TestCase {
        name: "free_energy_surrogate::surrogate_predicts_the_double_well",
        run: free_energy_surrogate::surrogate_predicts_the_double_well,
    },
    TestCase {
        name: "free_energy_surrogate::rate_is_seeded_and_refuses_a_path_without_a_saddle",
        run: free_energy_surrogate::rate_is_seeded_and_refuses_a_path_without_a_saddle,
    },
    TestCase {
        name: "free_energy_surrogate::noise_from_weights_and_invalid_construction",
        run: free_energy_surrogate::noise_from_weights_and_invalid_construction,
    },
    TestCase {
        name: "hessian_surrogate::surrogate_learns_a_hessian",
        run: hessian_surrogate::surrogate_learns_a_hessian,
    },
    TestCase {
        name: "prefactor::abi_1_20_mean_hessians_actions_and_uncertainty",
        run: prefactor::abi_1_20_mean_hessians_actions_and_uncertainty,
    },
    TestCase {
        name: "prefactor::abi_1_20_condition_fixed_matches_the_new_row",
        run: prefactor::abi_1_20_condition_fixed_matches_the_new_row,
    },
    TestCase {
        name: "prefactor::abi_1_20_refined_half_matches_the_measured_hessian",
        run: prefactor::abi_1_20_refined_half_matches_the_measured_hessian,
    },
    TestCase {
        name: "prefactor::abi_1_20_searches_report_their_halves",
        run: prefactor::abi_1_20_searches_report_their_halves,
    },
    TestCase {
        name: "scalar_surrogate::surrogate_observes_row_noise_and_predicts",
        run: scalar_surrogate::surrogate_observes_row_noise_and_predicts,
    },
    TestCase {
        name: "scalar_surrogate::search_proposes_on_listed_axes",
        run: scalar_surrogate::search_proposes_on_listed_axes,
    },
    TestCase {
        name: "smoke::version_matches_the_loaded_library",
        run: smoke::version_matches_the_loaded_library,
    },
    #[cfg(feature = "runtime")]
    TestCase {
        name: "smoke::curvature_session_matches_dense_hessian_and_reports_counts",
        run: smoke::curvature_session_matches_dense_hessian_and_reports_counts,
    },
    #[cfg(feature = "runtime")]
    TestCase {
        name: "smoke::training_window_and_fixed_refits_shape_the_session_fits",
        run: smoke::training_window_and_fixed_refits_shape_the_session_fits,
    },
    TestCase {
        name: "uninitialised_lengthscales::uninitialised_model_lengthscales_are_invalid",
        run: uninitialised_lengthscales::uninitialised_model_lengthscales_are_invalid,
    },
];

fn main() -> ExitCode {
    let mut list_only = false;
    let mut exact = false;
    let mut ignored_only = false;
    let mut quiet = false;
    let mut filters: Vec<String> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--list" => list_only = true,
            "--exact" => exact = true,
            "--ignored" => ignored_only = true,
            "--quiet" | "-q" => quiet = true,
            "--nocapture" | "--show-output" | "--include-ignored" | "--" => {}
            "--format" | "--test-threads" | "--color" | "--skip" => {
                let _ = args.next();
            }
            s if s.starts_with("--format=")
                || s.starts_with("--test-threads=")
                || s.starts_with("--color=")
                || s.starts_with("--skip=") => {}
            other if !other.starts_with('-') => filters.push(other.to_string()),
            _ => {}
        }
    }

    let selected: Vec<&TestCase> = TESTS
        .iter()
        .filter(|tc| {
            if ignored_only {
                return false;
            }
            if filters.is_empty() {
                return true;
            }
            filters.iter().any(|f| {
                if exact {
                    tc.name == f
                } else {
                    tc.name.contains(f.as_str())
                }
            })
        })
        .collect();

    if list_only {
        for tc in &selected {
            println!("{}: test", tc.name);
        }
        return ExitCode::SUCCESS;
    }

    let filtered_out = TESTS.len() - selected.len();
    println!("\nrunning {} tests", selected.len());
    let mut passed = 0usize;
    let mut failed: Vec<&'static str> = Vec::new();

    for tc in &selected {
        let outcome = catch_unwind(AssertUnwindSafe(tc.run));
        match outcome {
            Ok(()) => {
                passed += 1;
                if !quiet {
                    println!("test {} ... ok", tc.name);
                }
            }
            Err(_) => {
                failed.push(tc.name);
                println!("test {} ... FAILED", tc.name);
            }
        }
    }

    if !failed.is_empty() {
        println!("\nfailures:");
        for name in &failed {
            println!("    {name}");
        }
    }

    let verdict = if failed.is_empty() { "ok" } else { "FAILED" };
    println!(
        "\ntest result: {verdict}. {passed} passed; {} failed; 0 ignored; 0 measured; {filtered_out} filtered out\n",
        failed.len()
    );

    if failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
