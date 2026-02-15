#include <nanobind/nanobind.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/function.h>

#include "gpr/AtomicDimer.h"
#include "gpr/Enums.h"
#include "gpr/potentials/PotentialWrapper.h"
#include "structures/Structures.h"
#include "backend/Macros.h"

namespace nb = nanobind;
using namespace nb::literals;

// Helper: copy from a numpy-compatible object into a C array
template <typename T, std::size_t N>
static void copy_array_from_py(T (&dst)[N], nb::handle src) {
    auto arr = nb::cast<nb::ndarray<const T, nb::numpy>>(src);
    if (arr.size() != N)
        throw nb::value_error(("Expected array of size " + std::to_string(N)).c_str());
    const T* ptr = arr.data();
    for (std::size_t i = 0; i < N; ++i)
        dst[i] = ptr[i];
}

// Build InputParameters from a Python dict
static gpr::InputParameters make_input_parameters(nb::dict d) {
    gpr::InputParameters p;

    for (auto [key_obj, val_obj] : d) {
        std::string key = nb::cast<std::string>(key_obj);

        // int fields
        if (key == "i_dist") { p.i_dist.value = nb::cast<int>(val_obj); }
        else if (key == "i_run") { p.i_run.value = nb::cast<int>(val_obj); }
        else if (key == "actdist_fro") { p.actdist_fro.value = nb::cast<int>(val_obj); }
        else if (key == "eval_image1") { p.eval_image1.value = nb::cast<int>(val_obj); }
        else if (key == "initrot_nogp") { p.initrot_nogp.value = nb::cast<int>(val_obj); }
        else if (key == "num_iter_initrot") { p.num_iter_initrot.value = nb::cast<int>(val_obj); }
        else if (key == "num_iter_rot_gp") { p.num_iter_rot_gp.value = nb::cast<int>(val_obj); }
        else if (key == "divisor_T_dimer_gp") { p.divisor_T_dimer_gp.value = nb::cast<int>(val_obj); }
        else if (key == "num_bigiter_initloc") { p.num_bigiter_initloc.value = nb::cast<int>(val_obj); }
        else if (key == "num_bigiter_initparam") { p.num_bigiter_initparam.value = nb::cast<int>(val_obj); }
        else if (key == "num_bigiter") { p.num_bigiter.value = nb::cast<int>(val_obj); }
        else if (key == "num_iter") { p.num_iter.value = nb::cast<int>(val_obj); }
        else if (key == "islarge_num_iter") { p.islarge_num_iter.value = nb::cast<int>(val_obj); }
        else if (key == "debug_level") { p.debug_level.value = nb::cast<int>(val_obj); }
        else if (key == "report_level") { p.report_level.value = nb::cast<int>(val_obj); }
        else if (key == "max_iter") { p.max_iter.value = nb::cast<int>(val_obj); }
        else if (key == "start_prune_at") { p.start_prune_at.value = nb::cast<int>(val_obj); }
        else if (key == "nprune_vals") { p.nprune_vals.value = nb::cast<int>(val_obj); }
        else if (key == "fps_history") { p.fps_history.value = nb::cast<int>(val_obj); }
        // double fields
        else if (key == "dimer_sep") { p.dimer_sep.value = nb::cast<double>(val_obj); }
        else if (key == "T_dimer") { p.T_dimer.value = nb::cast<double>(val_obj); }
        else if (key == "T_anglerot_init") { p.T_anglerot_init.value = nb::cast<double>(val_obj); }
        else if (key == "T_anglerot_gp") { p.T_anglerot_gp.value = nb::cast<double>(val_obj); }
        else if (key == "disp_max") { p.disp_max.value = nb::cast<double>(val_obj); }
        else if (key == "ratio_at_limit") { p.ratio_at_limit.value = nb::cast<double>(val_obj); }
        else if (key == "gp_sigma2") { p.gp_sigma2.value = nb::cast<double>(val_obj); }
        else if (key == "jitter_sigma2") { p.jitter_sigma2.value = nb::cast<double>(val_obj); }
        else if (key == "sigma2") { p.sigma2.value = nb::cast<double>(val_obj); }
        else if (key == "magnSigma2") { p.magnSigma2.value = nb::cast<double>(val_obj); }
        else if (key == "constSigma2") { p.constSigma2.value = nb::cast<double>(val_obj); }
        else if (key == "prior_mu") { p.prior_mu.value = nb::cast<double>(val_obj); }
        else if (key == "prior_nu") { p.prior_nu.value = nb::cast<double>(val_obj); }
        else if (key == "prior_s2") { p.prior_s2.value = nb::cast<double>(val_obj); }
        else if (key == "es_threshold") { p.es_threshold.value = nb::cast<double>(val_obj); }
        else if (key == "tolerance_func") { p.tolerance_func.value = nb::cast<double>(val_obj); }
        else if (key == "tolerance_sol") { p.tolerance_sol.value = nb::cast<double>(val_obj); }
        else if (key == "lambda_limit") { p.lambda_limit.value = nb::cast<double>(val_obj); }
        else if (key == "lambda") { p.lambda.value = nb::cast<double>(val_obj); }
        else if (key == "learning_rate") { p.learning_rate.value = nb::cast<double>(val_obj); }
        else if (key == "learning_rate_decay") { p.learning_rate_decay.value = nb::cast<double>(val_obj); }
        else if (key == "beta1") { p.beta1.value = nb::cast<double>(val_obj); }
        else if (key == "beta2") { p.beta2.value = nb::cast<double>(val_obj); }
        else if (key == "epsilon") { p.epsilon.value = nb::cast<double>(val_obj); }
        else if (key == "weight_decay") { p.weight_decay.value = nb::cast<double>(val_obj); }
        else if (key == "prune_threshold") { p.prune_threshold.value = nb::cast<double>(val_obj); }
        else if (key == "debug_offset_from_mid_point") { p.debug_offset_from_mid_point.value = nb::cast<double>(val_obj); }
        else if (key == "debug_dy") { p.debug_dy.value = nb::cast<double>(val_obj); }
        else if (key == "debug_dz") { p.debug_dz.value = nb::cast<double>(val_obj); }
        else if (key == "rotation_removal_projection_threshold") { p.rotation_removal_projection_threshold.value = nb::cast<double>(val_obj); }
        else if (key == "E_init") { p.E_init.value = nb::cast<double>(val_obj); }
        // bool fields
        else if (key == "use_prune") { p.use_prune.value = nb::cast<bool>(val_obj); }
        else if (key == "amsgrad") { p.amsgrad.value = nb::cast<bool>(val_obj); }
        // string fields
        else if (key == "method_rot") { p.method_rot.value = nb::cast<std::string>(val_obj); }
        else if (key == "method_trans") { p.method_trans.value = nb::cast<std::string>(val_obj); }
        else if (key == "load_file") { p.load_file.value = nb::cast<std::string>(val_obj); }
        else if (key == "save_file") { p.save_file.value = nb::cast<std::string>(val_obj); }
        else if (key == "optimization_alg") { p.optimization_alg.value = nb::cast<std::string>(val_obj); }
        else if (key == "debug_output_dir") { p.debug_output_dir.value = nb::cast<std::string>(val_obj); }
        else if (key == "debug_output_file_R") { p.debug_output_file_R.value = nb::cast<std::string>(val_obj); }
        else if (key == "debug_output_file_E") { p.debug_output_file_E.value = nb::cast<std::string>(val_obj); }
        else if (key == "debug_output_file_G") { p.debug_output_file_G.value = nb::cast<std::string>(val_obj); }
        else if (key == "debug_output_file_extension") { p.debug_output_file_extension.value = nb::cast<std::string>(val_obj); }
        else if (key == "pot_general") { p.pot_general.value = nb::cast<std::string>(val_obj); }
        else if (key == "check_derivative") { p.check_derivative.value = nb::cast<std::string>(val_obj); }
        else if (key == "rot_opt") { p.rot_opt.value = nb::cast<std::string>(val_obj); }
        // array fields
        else if (key == "R_init") { copy_array_from_py(p.R_init.value, val_obj); }
        else if (key == "G_init") { copy_array_from_py(p.G_init.value, val_obj); }
        else if (key == "orient_init") { copy_array_from_py(p.orient_init.value, val_obj); }
        else if (key == "param_trans") { copy_array_from_py(p.param_trans.value, val_obj); }
        else if (key == "dist_sp") { copy_array_from_py(p.dist_sp.value, val_obj); }
        else if (key == "cell_dimensions") { copy_array_from_py(p.cell_dimensions.value, val_obj); }
        // enum fields
        else if (key == "es_dist_metric") {
            p.es_dist_metric.value = nb::cast<DistanceMetricType>(val_obj);
        }
        else if (key == "fps_metric") {
            p.fps_metric.value = nb::cast<DistanceMetricType>(val_obj);
        }
        else {
            throw nb::value_error(("Unknown parameter key: " + key).c_str());
        }
    }
    return p;
}

NB_MODULE(_core, m) {
    m.doc() = "Python bindings for gpr_optim atomic dimer saddle point searches";

    // --- Enums ---
    nb::enum_<DistanceMetricType>(m, "DistanceMetricType")
        .value("MAX_1D_LOG", DistanceMetricType::MAX_1D_LOG)
        .value("RMSD", DistanceMetricType::RMSD)
        .value("EMD", DistanceMetricType::EMD);

    nb::enum_<DebugLevels>(m, "DebugLevels")
        .value("DEBUG_L0", DEBUG_L0)
        .value("DEBUG_L1", DEBUG_L1)
        .value("DEBUG_L2", DEBUG_L2)
        .value("DEBUG_L3", DEBUG_L3);

    nb::enum_<OptimizationAlgorithms>(m, "OptimizationAlgorithms")
        .value("SCG_opt", SCG_opt)
        .value("ADAM_opt", ADAM_opt);

    nb::enum_<FrozenAndMovingAtoms>(m, "FrozenAndMovingAtoms")
        .value("MOVING_ATOM", MOVING_ATOM)
        .value("FROZEN_ATOM", FROZEN_ATOM);

    // --- Observation ---
    nb::class_<gpr::Observation>(m, "Observation")
        .def(nb::init<>())
        .def_rw("R", &gpr::Observation::R)
        .def_rw("E", &gpr::Observation::E)
        .def_rw("G", &gpr::Observation::G)
        .def("clear", &gpr::Observation::clear);

    // --- AtomsConfiguration ---
    nb::class_<gpr::AtomsConfiguration>(m, "AtomsConfiguration")
        .def(nb::init<>())
        .def_rw("positions", &gpr::AtomsConfiguration::positions)
        .def_rw("is_frozen", &gpr::AtomsConfiguration::is_frozen)
        .def_rw("id", &gpr::AtomsConfiguration::id)
        .def_rw("atomic_nrs", &gpr::AtomsConfiguration::atomicNrs)
        .def("clear", &gpr::AtomsConfiguration::clear)
        .def("count_moving_atoms", &gpr::AtomsConfiguration::countMovingAtoms);

    // --- InputParameters converter ---
    m.def("_make_input_parameters", &make_input_parameters,
          "d"_a,
          "Create InputParameters from a dict of key-value pairs.\n"
          "Unknown keys raise ValueError.");

    // --- PotentialWrapper ---
    nb::class_<pot::PotentialWrapper>(m, "PotentialWrapper")
        .def("__init__", [](pot::PotentialWrapper* self, nb::callable fn) {
            // Wrap the Python callable into the C++ ForceFn signature.
            // Python signature: fn(positions: (N,3), atomic_numbers: (N,),
            //                      forces: (N,3), box: (3,3)) -> energy: float
            // The forces array is writable; Python writes directly into the
            // C++ buffer.
            auto force_fn = [fn = nb::object(fn)](
                long N, const double* R, const int* atomicNrs,
                double* F, double* U, double* /*variance*/,
                const double* box) {
                nb::gil_scoped_acquire gil;

                // Wrap raw pointers as numpy arrays (zero-copy)
                size_t n = static_cast<size_t>(N);
                size_t shape_n3[] = {n, 3};
                size_t shape_n[]  = {n};
                size_t shape_33[] = {3, 3};

                // positions: (N, 3) read-only
                auto pos = nb::ndarray<nb::numpy, const double>(
                    R, 2, shape_n3);

                // atomic_numbers: (N,) read-only
                auto atnrs = nb::ndarray<nb::numpy, const int>(
                    atomicNrs, 1, shape_n);

                // forces: (N, 3) writable
                auto forces = nb::ndarray<nb::numpy, double>(
                    F, 2, shape_n3);

                // box: (3, 3) read-only
                auto box_arr = nb::ndarray<nb::numpy, const double>(
                    box, 2, shape_33);

                nb::object result = fn(pos, atnrs, forces, box_arr);
                double energy = nb::cast<double>(result);

                if (U) *U = energy;
            };

            new (self) pot::PotentialWrapper(std::move(force_fn));
        }, "fn"_a,
        "Create a PotentialWrapper from a Python callable.\n\n"
        "The callable signature is:\n"
        "  fn(positions: ndarray[N,3], atomic_numbers: ndarray[N],\n"
        "     forces: ndarray[N,3], box: ndarray[3,3]) -> float\n\n"
        "The forces array is writable; write forces directly into it.\n"
        "Return the total energy as a float.");

    // --- AtomicDimer ---
    nb::class_<atmd::AtomicDimer>(m, "AtomicDimer")
        .def(nb::init<>())
        .def("initialize", &atmd::AtomicDimer::initialize,
             "parameters"_a, "initial_data"_a, "middle_point"_a,
             "initial_orientation"_a, "atoms_config"_a)
        .def("execute", [](atmd::AtomicDimer& self, pot::PotentialWrapper& pot) {
            nb::gil_scoped_release release;
            self.execute(pot);
        }, "potential"_a,
        "Run the atomic dimer optimization. Releases the GIL during computation.")
        .def("get_final_force_at_mid_point", &atmd::AtomicDimer::getFinalForceAtMidPoint)
        .def("get_final_coord_of_mid_point", &atmd::AtomicDimer::getFinalCoordOfMidPoint)
        .def("get_total_force_calls", &atmd::AtomicDimer::getTotalForceCalls)
        .def("get_total_gpr_force_calls", &atmd::AtomicDimer::getTotalGPRForceCalls)
        .def("get_iterations", &atmd::AtomicDimer::getIterations)
        .def("get_final_energy", &atmd::AtomicDimer::getFinalEnergy)
        .def("get_final_curvature", &atmd::AtomicDimer::getFinalCurvature)
        .def_rw("atoms_config", &atmd::AtomicDimer::atoms_config);
}
