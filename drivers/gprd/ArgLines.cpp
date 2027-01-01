// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "drivers/ArgumentLines.h"
#include "drivers/gprd/Gprd.h"
#include "drivers/gprd/ResolvedRun.h"

namespace gprd::driver {

std::vector<std::string> cliArgLines(const CliArgs& a)
{
    gpr::cli::ArgumentLines add;
    gpr::cli::recordSharedArguments(add, a);
    add("actdist_fro", a.actdist_fro);
    add("curvature_mode", a.curvature_mode);
    add("dimer_energy_floor", a.dimer_energy_floor);
    add("dimer_hssvd_analytic_curvature", a.dimer_hssvd_analytic_curvature);
    add("dimer_imspe_history_size", a.dimer_imspe_history_size);
    add("dimer_imspe_soft_threshold", a.dimer_imspe_soft_threshold);
    add("dimer_index_frequency_resolution", a.dimer_index_frequency_resolution);
    add("dimer_index_recovery", a.dimer_index_recovery);
    add("dimer_pre_oracle_emd_near_skip", a.dimer_pre_oracle_emd_near_skip);
    add("dimer_project_rotations", a.dimer_project_rotations);
    add("eval_image1_each_phase", a.eval_image1_each_phase);
    add("force_stop_certificate", a.force_stop_certificate);
    add("gp_dimer_trace", a.gp_dimer_trace);
    add("gp_fit_check_gradient", a.gp_fit_check_gradient);
    add("gp_fit_full_data", a.gp_fit_full_data);
    add("gp_fit_only", a.gp_fit_only);
    add("gp_fit_warm_start", a.gp_fit_warm_start);
    add("gp_initial_log_move_whole_session",
        a.gp_initial_log_move_whole_session);
    add("gp_ls_seed_chemical_floor", a.gp_ls_seed_chemical_floor);
    add("gp_max_observations", a.gp_max_observations);
    add("gp_seed_archive", a.gp_seed_archive);
    add("gp_seed_noise", a.gp_seed_noise);
    add("learn_noise", a.learn_noise);
    add("max_outer_iterations", a.max_outer_iterations);
    add("oracle_stencil_noise", a.oracle_stencil_noise);
    add("orient_file", a.orient_file);
    add("pos_file", a.pos_file);
    add("potential_set", a.potential_set);
    add("preset", a.preset);
    add("profile_dimer_times", a.profile_dimer_times);
    add("report_level", a.report_level);
    add("report_level_provided", a.report_level_provided);
    add("rff_features", a.rff_features);
    add("robust_nu", a.robust_nu);
    add("skip_unchanged_subset_fit", a.skip_unchanged_subset_fit);
    add("subset_failure_escalation", a.subset_failure_escalation);
    add("uncertainty_aware_rotation", a.uncertainty_aware_rotation);
    add("use_hssvd", a.use_hssvd);
    add("use_sella_internal", a.use_sella_internal);
    add("vibrational_stencil_set", a.vibrational_stencil_set);
    add("weak_mode_continuations", a.weak_mode_continuations);
    return std::move(add).sorted();
}

}  // namespace gprd::driver
