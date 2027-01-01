#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include <stdlib.h>
#include <unistd.h>

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>
#include <nanobind/trampoline.h>

#include "backend/Macros.h"
#include "gpr/AbiReport.h"
#include "gpr/AtomicDimer.h"
#include "gpr/Enums.h"
#include "gpr/ParameterDefaults.h"
#include "gpr/RuntimeManifest.h"
#include "gpr/auxiliary/Distance.h"
#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/capi/SeededSearch.h"
#include "gpr/capi/gpridge.hpp"
#include "gpr/capi/gpridge_c.h"
#include "gpr/capi/minimize_request.hpp"
#include "gpr/capi/neb_request.hpp"
#include "gpr/linalg/LinalgThreads.h"
#include "gpr/linalg/TrainingProduct.h"
#include "gpr/ml/ARDGridSearch.h"
#include "gpr/ml/BayesianModelAveraging.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/ml/PosteriorDerivatives.h"
#include "gpr/ml/StudentTProcessRegression.h"
#include "gpr/neb/AcquisitionStrategy.h"
#include "gpr/neb/BandLayout.h"
#include "gpr/neb/GPNEB.h"
#include "gpr/neb/NEBPath.h"
#include "gpr/neb/OCINEBController.h"
#include "gpr/neb/PeriodicBand.h"
#include "gpr/neb/RgsaddleClient.h"
#include "gpr/neb/Session.h"
#include "gpr/optimization/GPMinimizer.h"
#include "gpr/optimization/HarmonicPrefactor.h"
#include "gpr/policy/TrainingPolicy.h"
#include "gpr/potentials/AotiPackageIsa.h"
#include "gpr/potentials/GprMeanPotential.h"
#include "gpr/potentials/PotentialWrapper.h"
#include "gpr/prior/PriorBase.h"
#include "gpr/prior/PriorGaussian.h"
#include "gpr/prior/PriorLogNormal.h"
#include "gpr/prior/PriorLogUnif.h"
#include "gpr/prior/PriorSqrtt.h"
#include "gpr/prior/PriorT.h"
#include "gpr/prior/PriorUnif.h"
#include "gpr_sbom_digest.h"
#include "managers/io/GpState.h"
#include "rgpot/Potential.hpp"
#include "structures/Structures.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

// Discard drops the weight vector and leaves the fitted rows in place. The
// C++ predict path rebuilds from those rows. An empty weight vector is an
// untrained model only when nothing has been fitted. Callers that read the
// posterior go through that rebuild. They do not treat an empty weight
// vector as final.
bool fittedPosteriorCanPredict(const gpr::GaussianProcessRegression &model) {
  return model.getAlpha().size() > 0 || model.fullFitObservationCount() > 0;
}

} // namespace

struct PolicyState {
  std::string kind;
  std::string role;
  int iteration = 0;
  int oracle_calls = 0;
  int training_size = 0;
  int hyperparameter_refits = 0;
  int image_index = -1;
  double posterior_variance = std::numeric_limits<double>::quiet_NaN();
  double force_variance = std::numeric_limits<double>::quiet_NaN();
  double trust_radius = std::numeric_limits<double>::quiet_NaN();
  double distance_to_training = std::numeric_limits<double>::quiet_NaN();
  bool engine_would_call_oracle = true;
  bool engine_would_retrain = true;
  bool engine_would_rebuild_factor = true;
  bool within_trust = false;
  bool surrogate_proposes_stop = false;
  Eigen::VectorXd positions;
  Eigen::VectorXd hyperparameters;
};

struct PolicyCandidate {
  Eigen::VectorXd positions;
  double energy = 0.0;
  Eigen::VectorXd gradient;
  double posterior_variance = std::numeric_limits<double>::quiet_NaN();
};

namespace {

const char *search_kind_name(gpr::policy::SearchKind kind) {
  switch (kind) {
  case gpr::policy::SearchKind::Minimize:
    return "minimize";
  case gpr::policy::SearchKind::Neb:
    return "neb";
  case gpr::policy::SearchKind::OciNeb:
    return "oci_neb";
  case gpr::policy::SearchKind::Dimer:
    return "dimer";
  }
  return "minimize";
}

const char *oracle_role_name(gpr::policy::OracleRole role) {
  switch (role) {
  case gpr::policy::OracleRole::Unspecified:
    return "unspecified";
  case gpr::policy::OracleRole::InitialDesign:
    return "initial_design";
  case gpr::policy::OracleRole::Acquisition:
    return "acquisition";
  case gpr::policy::OracleRole::TrustExit:
    return "trust_exit";
  case gpr::policy::OracleRole::ConvergenceCheck:
    return "convergence_check";
  case gpr::policy::OracleRole::DimerMidpoint:
    return "dimer_midpoint";
  }
  return "unspecified";
}

PolicyState view_state(const gpr::policy::SearchState &state) {
  PolicyState view;
  view.kind = search_kind_name(state.kind);
  view.role = oracle_role_name(state.role);
  view.iteration = state.iteration;
  view.oracle_calls = state.oracle_calls;
  view.training_size = state.training_size;
  view.hyperparameter_refits = state.hyperparameter_refits;
  view.image_index = state.image_index;
  view.posterior_variance = state.posterior_variance;
  view.force_variance = state.force_variance;
  view.trust_radius = state.trust_radius;
  view.distance_to_training = state.distance_to_training;
  view.engine_would_call_oracle = state.engine_would_call_oracle;
  view.engine_would_retrain = state.engine_would_retrain;
  view.engine_would_rebuild_factor = state.engine_would_rebuild_factor;
  view.within_trust = state.within_trust;
  view.surrogate_proposes_stop = state.surrogate_proposes_stop;
  if (state.positions != nullptr && state.n_coords > 0) {
    view.positions =
        Eigen::Map<const Eigen::VectorXd>(state.positions, state.n_coords);
  }
  if (state.gp != nullptr)
    view.hyperparameters = state.gp->packInlaHyperparameters();
  return view;
}

std::string take_python_error(nb::python_error &error) {
  const std::string message(error.what());
  error.restore();
  PyErr_Clear();
  return message;
}

std::vector<int> indices_from_python(nb::object value, const char *name) {
  if (!PySequence_Check(value.ptr()) || PyUnicode_Check(value.ptr())) {
    throw std::invalid_argument(std::string(name) +
                                " must return a sequence of indices");
  }
  const Py_ssize_t n = PySequence_Size(value.ptr());
  if (n < 0) {
    PyErr_Clear();
    throw std::invalid_argument(std::string(name) +
                                " must return a sequence of indices");
  }
  std::vector<int> indices;
  indices.reserve(static_cast<std::size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    nb::object item = nb::steal(PySequence_GetItem(value.ptr(), i));
    if (!item.is_valid() || PyBool_Check(item.ptr()) ||
        !PyLong_Check(item.ptr())) {
      throw std::invalid_argument(std::string(name) +
                                  " must return a sequence of indices");
    }
    indices.push_back(nb::cast<int>(item));
  }
  return indices;
}

class PythonTrainingPolicy : public gpr::policy::TrainingPolicy {
public:
  explicit PythonTrainingPolicy(nb::object policy)
      : policy_(std::move(policy)) {
    const bool any = nb::hasattr(policy_, "should_call_oracle") ||
                     nb::hasattr(policy_, "select_training_points") ||
                     nb::hasattr(policy_, "should_retrain_hyperparameters") ||
                     nb::hasattr(policy_, "should_rebuild_factor") ||
                     nb::hasattr(policy_, "retain_training_rows");
    if (!any) {
      throw std::invalid_argument(
          "training policy must define should_call_oracle, "
          "select_training_points, should_retrain_hyperparameters, "
          "should_rebuild_factor, or retain_training_rows");
    }
  }

  bool
  should_call_oracle(const gpr::policy::SearchState &state) const override {
    nb::gil_scoped_acquire gil;
    if (!nb::hasattr(policy_, "should_call_oracle"))
      return state.engine_would_call_oracle;
    try {
      nb::object value = policy_.attr("should_call_oracle")(view_state(state));
      if (!PyBool_Check(value.ptr())) {
        throw std::invalid_argument("should_call_oracle must return a bool");
      }
      return nb::cast<bool>(value);
    } catch (nb::python_error &error) {
      throw std::invalid_argument("should_call_oracle: " +
                                  take_python_error(error));
    }
  }

  std::vector<int> select_training_points(
      const std::vector<gpr::policy::CandidatePoint> &candidates,
      const std::vector<Eigen::VectorXd> &current_set) const override {
    nb::gil_scoped_acquire gil;
    if (!nb::hasattr(policy_, "select_training_points"))
      return gpr::policy::TrainingPolicy::select_training_points(candidates,
                                                                 current_set);
    nb::list py_candidates;
    for (const gpr::policy::CandidatePoint &candidate : candidates) {
      PolicyCandidate item;
      item.positions = candidate.positions;
      item.energy = candidate.energy;
      item.gradient = candidate.gradient;
      item.posterior_variance = candidate.posterior_variance;
      py_candidates.append(item);
    }
    nb::list py_current;
    for (const Eigen::VectorXd &row : current_set)
      py_current.append(row);
    try {
      nb::object value =
          policy_.attr("select_training_points")(py_candidates, py_current);
      return indices_from_python(value, "select_training_points");
    } catch (nb::python_error &error) {
      throw std::invalid_argument("select_training_points: " +
                                  take_python_error(error));
    } catch (const std::invalid_argument &) {
      throw;
    }
  }

  bool should_retrain_hyperparameters(
      const gpr::policy::SearchState &state) const override {
    nb::gil_scoped_acquire gil;
    if (!nb::hasattr(policy_, "should_retrain_hyperparameters"))
      return state.engine_would_retrain;
    try {
      nb::object value =
          policy_.attr("should_retrain_hyperparameters")(view_state(state));
      if (!PyBool_Check(value.ptr())) {
        throw std::invalid_argument(
            "should_retrain_hyperparameters must return a bool");
      }
      return nb::cast<bool>(value);
    } catch (nb::python_error &error) {
      throw std::invalid_argument("should_retrain_hyperparameters: " +
                                  take_python_error(error));
    }
  }

  bool
  should_rebuild_factor(const gpr::policy::SearchState &state) const override {
    nb::gil_scoped_acquire gil;
    if (!nb::hasattr(policy_, "should_rebuild_factor"))
      return state.engine_would_rebuild_factor;
    try {
      nb::object value =
          policy_.attr("should_rebuild_factor")(view_state(state));
      if (!PyBool_Check(value.ptr())) {
        throw std::invalid_argument("should_rebuild_factor must return a bool");
      }
      return nb::cast<bool>(value);
    } catch (nb::python_error &error) {
      throw std::invalid_argument("should_rebuild_factor: " +
                                  take_python_error(error));
    }
  }

  std::vector<int> retain_training_rows(
      const std::vector<Eigen::VectorXd> &rows) const override {
    nb::gil_scoped_acquire gil;
    if (!nb::hasattr(policy_, "retain_training_rows"))
      return gpr::policy::TrainingPolicy::retain_training_rows(rows);
    nb::list py_rows;
    for (const Eigen::VectorXd &row : rows)
      py_rows.append(row);
    try {
      nb::object value = policy_.attr("retain_training_rows")(py_rows);
      return indices_from_python(value, "retain_training_rows");
    } catch (nb::python_error &error) {
      throw std::invalid_argument("retain_training_rows: " +
                                  take_python_error(error));
    } catch (const std::invalid_argument &) {
      throw;
    }
  }

  void disarm_for_interpreter_shutdown() noexcept { (void)policy_.release(); }

private:
  nb::object policy_;
};

[[nodiscard]] inline bool python_runtime_is_finalizing() noexcept {
#if PY_VERSION_HEX >= 0x030D0000
  return Py_IsFinalizing() != 0;
#else
  return _Py_IsFinalizing() != 0;
#endif
}

// The dimer can drop this owner from execute(), which releases the GIL, or
// during/after interpreter finalization (module GC or C++ static teardown).
struct ReleasePythonPolicy {
  void operator()(PythonTrainingPolicy *policy) const noexcept {
    if (policy == nullptr)
      return;
    if (!Py_IsInitialized()) {
      policy->disarm_for_interpreter_shutdown();
      delete policy;
      return;
    }
    if (PyGILState_Check() != 0) {
      delete policy;
      return;
    }
    if (python_runtime_is_finalizing()) {
      policy->disarm_for_interpreter_shutdown();
      delete policy;
      return;
    }
    nb::gil_scoped_acquire gil;
    delete policy;
  }
};

std::optional<PythonTrainingPolicy> hold_policy(nb::object policy) {
  if (policy.is_none())
    return std::nullopt;
  return std::optional<PythonTrainingPolicy>(std::move(policy));
}

} // namespace
[[noreturn]] static void raise_bq_create_failure();

struct PyBayesianQuadrature {
  gpr_bq_t ptr = nullptr;
  explicit PyBayesianQuadrature(const gpr_bq_config_t &config)
      : ptr(gpr_bq_create(&config)) {
    if (!ptr)
      raise_bq_create_failure();
  }
  ~PyBayesianQuadrature() { gpr_bq_destroy(ptr); }
  PyBayesianQuadrature(const PyBayesianQuadrature &) = delete;
  PyBayesianQuadrature &operator=(const PyBayesianQuadrature &) = delete;
};

[[noreturn]] static void raise_fes_create_failure();

struct PyFreeEnergySurrogate {
  gpr_fes_t ptr = nullptr;
  PyFreeEnergySurrogate(int dimension, const gpr_model_config_t &model,
                        const gpr_fes_config_t &config,
                        const double *grad_noise_var, size_t grad_noise_var_len)
      : ptr(gpr_fes_create(dimension, &model, &config, grad_noise_var,
                           grad_noise_var_len)) {
    if (!ptr)
      raise_fes_create_failure();
  }
  ~PyFreeEnergySurrogate() { gpr_fes_destroy(ptr); }
  PyFreeEnergySurrogate(const PyFreeEnergySurrogate &) = delete;
  PyFreeEnergySurrogate &operator=(const PyFreeEnergySurrogate &) = delete;
};

struct OracleFailure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Raise the named class from gpridge.errors (a GPRidgeError subclass).
// Call with the GIL held.
[[noreturn]] static void raise_gpridge(const char *cls,
                                       const std::string &message) {
  nb::object type = nb::module_::import_("gpridge.errors").attr(cls);
  PyErr_SetString(type.ptr(), message.c_str());
  throw nb::python_error();
}

// The C API refuses a Hessian query whose length is not the trained width
// before any product. The mean-Hessian operator is built at that width, so
// a shorter or longer vector reaches an Eigen product of incompatible
// shapes (an assertion abort when they are checked, an out-of-bounds read
// when they are not).
static void
require_trained_coordinate_count(const gpr::GaussianProcessRegression &model,
                                 Eigen::Index n_coords) {
  const Eigen::Index trained = model.fittedObservations().R.cols();
  if (trained > 0 && n_coords != trained)
    raise_gpridge("InvalidArgumentError", "n_coords mismatch with training");
}

static void raise_for_c_status(int status,
                               const std::string &override_msg = {}) {
  if (status == GPR_SUCCESS)
    return;
  const std::string msg =
      !override_msg.empty()
          ? override_msg
          : std::string(gpr_last_error_message() ? gpr_last_error_message()
                                                 : gpr_status_name(status));
  const char *cls = "InternalError";
  switch (status) {
  case GPR_ERR_NULL_HANDLE:
    cls = "NullHandleError";
    break;
  case GPR_ERR_INVALID_ARG:
    cls = "InvalidArgumentError";
    break;
  case GPR_ERR_NOT_TRAINED:
    cls = "NotTrainedError";
    break;
  case GPR_ERR_ALLOC:
    cls = "AllocationError";
    break;
  case GPR_ERR_CHOLESKY:
    cls = "CholeskyError";
    break;
  case GPR_ERR_OPTIMIZER:
    cls = "OptimizerError";
    break;
  case GPR_ERR_NOT_CONVERGED:
    cls = "NotConvergedError";
    break;
  case GPR_ERR_SIZE_LIMIT:
    cls = "SizeLimitError";
    break;
  case GPR_ERR_ORACLE:
    cls = "OracleError";
    break;
  case GPR_ERR_UNSUPPORTED:
    cls = "UnsupportedError";
    break;
  case GPR_ERR_ABI:
    cls = "ABIError";
    break;
  case GPR_ERR_OUT_OF_SUPPORT:
    cls = "OutOfSupportError";
    break;
  case GPR_ERR_UNIT_MISMATCH:
    cls = "UnitMismatchError";
    break;
  default:
    cls = "InternalError";
    break;
  }
  raise_gpridge(cls, msg);
}

// gpr_bq_create returns NULL and leaves the status and message behind; a
// configuration it rejects is the caller's error, not an internal one.
[[noreturn]] static void raise_bq_create_failure() {
  const int status = gpr_last_status();
  raise_for_c_status(status == GPR_SUCCESS ? GPR_ERR_INVALID_ARG : status);
  raise_gpridge("InternalError", "gpr_bq_create failed");
}

// Owner of a gpr_sgp_t. The constructor throws through
// raise_handle_create_failure when the C call returns NULL.
[[noreturn]] static void raise_handle_create_failure(const char *what);

struct PyScalarSurrogate {
  gpr_sgp_t ptr = nullptr;
  int dimension = 0;
  PyScalarSurrogate(int dimension_, int kernel)
      : ptr(gpr_sgp_create(dimension_, kernel)), dimension(dimension_) {
    if (!ptr)
      raise_handle_create_failure("gpr_sgp_create failed");
  }
  ~PyScalarSurrogate() { gpr_sgp_destroy(ptr); }
  PyScalarSurrogate(const PyScalarSurrogate &) = delete;
  PyScalarSurrogate &operator=(const PyScalarSurrogate &) = delete;
};

// Owner of a gpr_hgp_t.
struct PyHessianSurrogate {
  gpr_hgp_t ptr = nullptr;
  int n_coords = 0;
  explicit PyHessianSurrogate(const std::vector<int> &atom_types)
      : ptr(gpr_hgp_create(atom_types.data(), atom_types.size())),
        n_coords(3 * static_cast<int>(atom_types.size())) {
    if (!ptr)
      raise_handle_create_failure("gpr_hgp_create failed");
  }
  ~PyHessianSurrogate() { gpr_hgp_destroy(ptr); }
  PyHessianSurrogate(const PyHessianSurrogate &) = delete;
  PyHessianSurrogate &operator=(const PyHessianSurrogate &) = delete;
};

// Owner of a gpr_psearch_t.
struct PyParameterSearch {
  gpr_psearch_t ptr = nullptr;
  int dimension = 0;
  PyParameterSearch(const Eigen::VectorXd &lower, const Eigen::VectorXd &upper,
                    const std::vector<int> &axis_kind, bool has_axis_kind,
                    int kernel, bool noisy)
      : ptr(gpr_psearch_create(
            lower.data(), lower.size(), upper.data(), upper.size(),
            has_axis_kind ? axis_kind.data() : nullptr,
            has_axis_kind ? axis_kind.size() : 0,
            static_cast<int>(lower.size()), kernel, noisy ? 1 : 0)),
        dimension(static_cast<int>(lower.size())) {
    if (!ptr)
      raise_handle_create_failure("gpr_psearch_create failed");
  }
  ~PyParameterSearch() { gpr_psearch_destroy(ptr); }
  PyParameterSearch(const PyParameterSearch &) = delete;
  PyParameterSearch &operator=(const PyParameterSearch &) = delete;
};

[[noreturn]] static void raise_handle_create_failure(const char *what) {
  const int status = gpr_last_status();
  raise_for_c_status(status == GPR_SUCCESS ? GPR_ERR_INVALID_ARG : status);
  raise_gpridge("InternalError", what);
}

[[noreturn]] static void raise_fes_create_failure() {
  const int status = gpr_last_status();
  raise_for_c_status(status == GPR_SUCCESS ? GPR_ERR_INVALID_ARG : status);
  raise_gpridge("InternalError", "gpr_fes_create failed");
}

// C++ exceptions escaping a binding become gpridge.errors classes under
// the rules status_from_exception (gpr/capi/gpridge_c.cpp) applies to C
// callers. out_of_range, overflow_error and range_error keep nanobind's
// IndexError, OverflowError and ValueError.
static void translate_gpridge_exception(const std::exception_ptr &p, void *) {
  const char *cls = nullptr;
  std::string what;
  try {
    std::rethrow_exception(p);
  } catch (const OracleFailure &e) {
    cls = "OracleError";
    what = e.what();
  } catch (const std::bad_alloc &e) {
    cls = "AllocationError";
    what = e.what();
  } catch (const std::length_error &e) {
    cls = "SizeLimitError";
    what = e.what();
  } catch (const std::out_of_range &) {
    throw;
  } catch (const std::invalid_argument &e) {
    cls = "InvalidArgumentError";
    what = e.what();
  } catch (const std::domain_error &e) {
    cls = "InvalidArgumentError";
    what = e.what();
  } catch (const std::overflow_error &) {
    throw;
  } catch (const std::range_error &) {
    throw;
  } catch (const std::exception &e) {
    cls = "InternalError";
    what = e.what();
  }
  nb::object type;
  try {
    type = nb::module_::import_("gpridge.errors").attr(cls);
  } catch (nb::python_error &) {
    // Without the Python side, leave the exception to nanobind's default.
    std::rethrow_exception(p);
  }
  PyErr_SetString(type.ptr(), what.c_str());
}

// An image index outside [0, n_images) raises IndexError. NEBPath::image and
// the force accessors index a vector without a check.
static void check_image_index(int i, int n_images) {
  if (i < 0 || i >= n_images)
    throw std::out_of_range("image index " + std::to_string(i) +
                            " out of range for a path of " +
                            std::to_string(n_images) + " images");
}

// Cast one value of a parameter dict. A value of the wrong type raises
// InvalidArgumentError naming the key, the expected type and the type given,
// where nanobind alone would surface std::bad_cast as an InternalError.
template <typename T>
static T cast_param(const std::string &key, nb::handle value,
                    const char *expected) {
  try {
    return nb::cast<T>(value);
  } catch (const nb::cast_error &) {
    raise_gpridge("InvalidArgumentError",
                  "parameter '" + key + "': expected " + expected + ", got " +
                      std::string(nb::type_name(value.type()).c_str()));
  }
}

// A null stride pointer is DLPack's packed C order. A dimension of length 1
// may carry any stride.
template <typename T>
static bool
ndarray_is_c_contiguous(const nb::ndarray<const T, nb::numpy> &arr) {
  const int64_t *strides = arr.stride_ptr();
  if (strides == nullptr || arr.ndim() == 0)
    return true;
  int64_t expect = 1;
  for (size_t axis = arr.ndim(); axis-- > 0;) {
    if (arr.shape(axis) > 1 && strides[axis] != expect)
      return false;
    expect *= static_cast<int64_t>(arr.shape(axis));
  }
  return true;
}

// data()[i] is element i only for a packed C-order buffer. A transpose, a
// slice, or a reversed view has another stride, and a negative stride makes
// a linear read step off the allocation.
template <typename T>
static void copy_ndarray_packed(const nb::ndarray<const T, nb::numpy> &arr,
                                T *dst) {
  const size_t n = arr.size();
  if (n == 0)
    return;
  if (ndarray_is_c_contiguous(arr)) {
    std::copy_n(arr.data(), n, dst);
    return;
  }
  const size_t ndim = arr.ndim();
  std::vector<size_t> index(ndim, 0);
  const T *base = arr.data();
  for (size_t item = 0; item < n; ++item) {
    int64_t offset = 0;
    for (size_t axis = 0; axis < ndim; ++axis)
      offset += static_cast<int64_t>(index[axis]) * arr.stride(axis);
    dst[item] = base[offset];
    for (size_t axis = ndim; axis-- > 0;) {
      if (++index[axis] < arr.shape(axis))
        break;
      index[axis] = 0;
    }
  }
}

// storage owns a copy when arr is not packed. The returned pointer is
// arr.data() otherwise, so arr must outlive it.
template <typename T>
static const T *
borrow_ndarray_packed(const nb::ndarray<const T, nb::numpy> &arr,
                      std::vector<T> &storage) {
  if (ndarray_is_c_contiguous(arr))
    return arr.size() == 0 ? nullptr : arr.data();
  storage.resize(arr.size());
  copy_ndarray_packed(arr, storage.data());
  return storage.data();
}

// Helper: copy from a numpy-compatible object into a C array
template <typename T, std::size_t N>
static void copy_array_from_py(const std::string &key, T (&dst)[N],
                               nb::handle src) {
  nb::ndarray<const T, nb::numpy> arr;
  try {
    arr = nb::cast<nb::ndarray<const T, nb::numpy>>(src);
  } catch (const nb::cast_error &) {
    raise_gpridge("InvalidArgumentError",
                  "parameter '" + key + "': expected an array of " +
                      std::to_string(N) + " numbers, got " +
                      std::string(nb::type_name(src.type()).c_str()));
  }
  if (arr.size() != N)
    raise_gpridge("InvalidArgumentError", "parameter '" + key +
                                              "': expected array of size " +
                                              std::to_string(N) + ", got " +
                                              std::to_string(arr.size()));
  copy_ndarray_packed(arr, dst);
}

// Build InputParameters from a Python dict (internal helper, not exposed)
static gpr::InputParameters make_input_parameters(nb::dict d) {
  gpr::InputParameters p;

  for (auto [key_obj, val_obj] : d) {
    if (!nb::isinstance<nb::str>(key_obj))
      raise_gpridge("InvalidArgumentError",
                    "parameter keys must be str, got " +
                        std::string(nb::type_name(key_obj.type()).c_str()));
    std::string key = nb::cast<std::string>(key_obj);

    // int fields
    if (key == "i_dist") {
      p.i_dist.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "i_run") {
      p.i_run.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "actdist_fro") {
      p.actdist_fro.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "eval_image1") {
      p.eval_image1.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "initrot_nogp") {
      p.initrot_nogp.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "num_iter_initrot") {
      p.num_iter_initrot.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "num_iter_rot_gp") {
      p.num_iter_rot_gp.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "divisor_T_dimer_gp") {
      p.divisor_T_dimer_gp.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "num_bigiter_initloc") {
      p.num_bigiter_initloc.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "num_bigiter_initparam") {
      p.num_bigiter_initparam.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "num_bigiter") {
      p.num_bigiter.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "num_iter") {
      p.num_iter.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "islarge_num_iter") {
      p.islarge_num_iter.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "es_half_life") {
      p.es_half_life.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "debug_level") {
      p.debug_level.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "report_level") {
      p.report_level.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "max_iter") {
      p.max_iter.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "start_prune_at") {
      p.start_prune_at.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "nprune_vals") {
      p.nprune_vals.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "fps_history") {
      p.fps_history.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "scalapack_block_size") {
      p.scalapack_block_size.value = cast_param<int>(key, val_obj, "int");
    } else if (key == "convergence_force_norm") {
      const int norm = cast_param<int>(key, val_obj, "int");
      if (norm < 0 || norm > 2)
        raise_gpridge("InvalidArgumentError",
                      "parameter 'convergence_force_norm': expected 0 (L2), 1 "
                      "(LINF) or 2 (MAX_FORCE_ON_ATOM), got " +
                          std::to_string(norm));
      p.convergence_force_norm.value = norm;
    } else if (key == "scalapack_nprow") {
      p.scalapack_nprow.value = cast_param<int>(key, val_obj, "int");
    }
    // double fields
    else if (key == "dimer_sep") {
      p.dimer_sep.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "T_dimer") {
      p.T_dimer.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "T_anglerot_init") {
      p.T_anglerot_init.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "T_anglerot_gp") {
      p.T_anglerot_gp.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "disp_max") {
      p.disp_max.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "ratio_at_limit") {
      p.ratio_at_limit.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "gp_sigma2") {
      p.gp_sigma2.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "jitter_sigma2") {
      p.jitter_sigma2.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "sigma2") {
      p.sigma2.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "magnSigma2") {
      p.magnSigma2.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "constSigma2") {
      p.constSigma2.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "prior_mu") {
      p.prior_mu.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "prior_nu") {
      p.prior_nu.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "prior_s2") {
      p.prior_s2.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "es_threshold") {
      p.es_threshold.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "es_adaptive_A") {
      p.es_adaptive_A.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "es_adaptive_floor") {
      p.es_adaptive_floor.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "es_t_min") {
      p.es_t_min.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "es_delta_explore") {
      p.es_delta_explore.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "tolerance_func") {
      p.tolerance_func.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "tolerance_sol") {
      p.tolerance_sol.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "lambda_limit") {
      p.lambda_limit.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "lambda") {
      p.lambda.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "learning_rate") {
      p.learning_rate.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "learning_rate_decay") {
      p.learning_rate_decay.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "beta1") {
      p.beta1.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "beta2") {
      p.beta2.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "epsilon") {
      p.epsilon.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "weight_decay") {
      p.weight_decay.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "prune_threshold") {
      p.prune_threshold.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "debug_offset_from_mid_point") {
      p.debug_offset_from_mid_point.value =
          cast_param<double>(key, val_obj, "float");
    } else if (key == "debug_dy") {
      p.debug_dy.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "debug_dz") {
      p.debug_dz.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "rotation_removal_projection_threshold") {
      p.rotation_removal_projection_threshold.value =
          cast_param<double>(key, val_obj, "float");
    } else if (key == "E_init") {
      p.E_init.value = cast_param<double>(key, val_obj, "float");
    } else if (key == "laplace_skip_scg_threshold") {
      p.laplace_skip_scg_threshold.value =
          cast_param<double>(key, val_obj, "float");
    }
    // bool fields
    else if (key == "use_prune") {
      p.use_prune.value = cast_param<bool>(key, val_obj, "bool");
    } else if (key == "es_use_adaptive_threshold") {
      p.es_use_adaptive_threshold.value =
          cast_param<bool>(key, val_obj, "bool");
    } else if (key == "use_alpha_k_predict_mean") {
      p.use_alpha_k_predict_mean.value = cast_param<bool>(key, val_obj, "bool");
    } else if (key == "use_alpha_k_laplace_mean") {
      p.use_alpha_k_laplace_mean.value = cast_param<bool>(key, val_obj, "bool");
    } else if (key == "use_training_geometry_handle") {
      p.use_training_geometry_handle.value =
          cast_param<bool>(key, val_obj, "bool");
    } else if (key == "profile_predict_mean") {
      p.profile_predict_mean.value = cast_param<bool>(key, val_obj, "bool");
    } else if (key == "profile_energy_split") {
      p.profile_energy_split.value = cast_param<bool>(key, val_obj, "bool");
    } else if (key == "profile_gradient_split") {
      p.profile_gradient_split.value = cast_param<bool>(key, val_obj, "bool");
    } else if (key == "profile_dimer_times") {
      p.profile_dimer_times.value = cast_param<bool>(key, val_obj, "bool");
    } else if (key == "use_sella_internal") {
      p.use_sella_internal.value = cast_param<bool>(key, val_obj, "bool");
    } else if (key == "log_training_geometry") {
      p.log_training_geometry.value = cast_param<bool>(key, val_obj, "bool");
    } else if (key == "log_rank_block_cholesky") {
      p.log_rank_block_cholesky.value = cast_param<bool>(key, val_obj, "bool");
    } else if (key == "use_rigid_null_deflation") {
      p.use_rigid_null_deflation.value = cast_param<bool>(key, val_obj, "bool");
    } else if (key == "amsgrad") {
      p.amsgrad.value = cast_param<bool>(key, val_obj, "bool");
    }
    // string fields
    else if (key == "method_rot") {
      p.method_rot.value = cast_param<std::string>(key, val_obj, "str");
    } else if (key == "method_trans") {
      p.method_trans.value = cast_param<std::string>(key, val_obj, "str");
    } else if (key == "load_file") {
      p.load_file.value = cast_param<std::string>(key, val_obj, "str");
    } else if (key == "save_file") {
      p.save_file.value = cast_param<std::string>(key, val_obj, "str");
    } else if (key == "optimization_alg") {
      p.optimization_alg.value = cast_param<std::string>(key, val_obj, "str");
    } else if (key == "debug_output_dir") {
      p.debug_output_dir.value = cast_param<std::string>(key, val_obj, "str");
    } else if (key == "debug_output_file_R") {
      p.debug_output_file_R.value =
          cast_param<std::string>(key, val_obj, "str");
    } else if (key == "debug_output_file_E") {
      p.debug_output_file_E.value =
          cast_param<std::string>(key, val_obj, "str");
    } else if (key == "debug_output_file_G") {
      p.debug_output_file_G.value =
          cast_param<std::string>(key, val_obj, "str");
    } else if (key == "debug_output_file_extension") {
      p.debug_output_file_extension.value =
          cast_param<std::string>(key, val_obj, "str");
    } else if (key == "pot_general") {
      p.pot_general.value = cast_param<std::string>(key, val_obj, "str");
    } else if (key == "check_derivative") {
      p.check_derivative.value = cast_param<std::string>(key, val_obj, "str");
    } else if (key == "rot_opt") {
      p.rot_opt.value = cast_param<std::string>(key, val_obj, "str");
    } else if (key == "curvature_mode") {
      p.curvature_mode.value = cast_param<std::string>(key, val_obj, "str");
    } else if (key == "cutlass_plugin_path") {
      p.cutlass_plugin_path.value =
          cast_param<std::string>(key, val_obj, "str");
    }
    // array fields
    else if (key == "R_init") {
      copy_array_from_py(key, p.R_init.value, val_obj);
    } else if (key == "G_init") {
      copy_array_from_py(key, p.G_init.value, val_obj);
    } else if (key == "orient_init") {
      copy_array_from_py(key, p.orient_init.value, val_obj);
    } else if (key == "param_trans") {
      copy_array_from_py(key, p.param_trans.value, val_obj);
    } else if (key == "dist_sp") {
      copy_array_from_py(key, p.dist_sp.value, val_obj);
    } else if (key == "cell_dimensions") {
      copy_array_from_py(key, p.cell_dimensions.value, val_obj);
    } else if (key == "cell_periodic") {
      copy_array_from_py(key, p.cell_periodic.value, val_obj);
    }
    // enum fields
    else if (key == "es_dist_metric") {
      p.es_dist_metric.value =
          cast_param<DistanceMetricType>(key, val_obj, "DistanceMetric");
    } else if (key == "fps_metric") {
      p.fps_metric.value =
          cast_param<DistanceMetricType>(key, val_obj, "DistanceMetric");
    } else {
      raise_gpridge("InvalidArgumentError", "Unknown parameter key: " + key);
    }
  }
  return p;
}

// Validate a parameter dict without returning InputParameters to Python.
// Throws on unknown keys or type mismatches.
static void validate_parameters(nb::dict d) { make_input_parameters(d); }

// The dimer settings gprd runs with, as a parameter dict. A dict built from
// default_parameters() alone leaves the dimer separation, rotation and
// translation methods and every tolerance at zero.
static nb::dict canonical_dimer_parameters(int report_level) {
  gpr::InputParameters p;
  gpr::CanonicalDimerDefaultOptions options;
  options.report_level = report_level;
  gpr::applyCanonicalReadconDimerDefaults(p, options);
  nb::object np = nb::module_::import_("numpy");
  auto array = [&np](std::initializer_list<double> v) {
    return np.attr("array")(nb::cast(std::vector<double>(v)));
  };
  nb::dict d;
  d["dimer_sep"] = p.dimer_sep.value;
  // Published Student-t prior parameters (mu = 0, nu = 20, s2 = 1).
  // initialize() copies this triple onto the Student-t magnitude, Gaussian
  // length-scale, and log-normal priors; data-bearing setHyperparameters()
  // later replaces Student-t s2 with target_variance and Gaussian s2 with
  // seed_length_scale_^2.
  d["prior_mu"] = p.prior_mu.value;
  d["prior_nu"] = p.prior_nu.value;
  d["prior_s2"] = p.prior_s2.value;
  d["method_rot"] = p.method_rot.value;
  d["method_trans"] = p.method_trans.value;
  d["param_trans"] = array({p.param_trans.value[0], p.param_trans.value[1]});
  d["T_dimer"] = p.T_dimer.value;
  d["T_anglerot_init"] = p.T_anglerot_init.value;
  d["num_iter_initrot"] = p.num_iter_initrot.value;
  d["T_anglerot_gp"] = p.T_anglerot_gp.value;
  d["divisor_T_dimer_gp"] = p.divisor_T_dimer_gp.value;
  d["disp_max"] = p.disp_max.value;
  d["ratio_at_limit"] = p.ratio_at_limit.value;
  d["num_bigiter"] = p.num_bigiter.value;
  d["num_iter"] = p.num_iter.value;
  d["islarge_num_iter"] = p.islarge_num_iter.value;
  d["dist_sp"] = array({p.dist_sp.value[0], p.dist_sp.value[1],
                        p.dist_sp.value[2], p.dist_sp.value[3]});
  d["report_level"] = p.report_level.value;
  d["actdist_fro"] = p.actdist_fro.value;
  d["es_dist_metric"] = p.es_dist_metric.value;
  d["fps_metric"] = p.fps_metric.value;
  d["fps_history"] = p.fps_history.value;
  d["rot_opt"] = p.rot_opt.value;
  d["use_prune"] = p.use_prune.value;
  d["start_prune_at"] = p.start_prune_at.value;
  d["nprune_vals"] = p.nprune_vals.value;
  d["prune_threshold"] = p.prune_threshold.value;
  d["rotation_removal_projection_threshold"] =
      p.rotation_removal_projection_threshold.value;
  return d;
}

// rgpot-style Python callable: (positions, atmtypes, cell) ->
// (energy, forces[, energy_variance[, force_noise_rms]]).
struct PyRgPotAdapter {
  nb::object pot;

  std::tuple<double, rgpot::types::AtomMatrix, double, double>
  operator()(const rgpot::types::AtomMatrix &positions,
             const std::vector<int> &atmtypes,
             const std::array<std::array<double, 3>, 3> &cell) const {
    nb::gil_scoped_acquire gil;

    const size_t n = positions.rows();
    size_t shape_n3[] = {n, 3};
    size_t shape_n[] = {n};
    size_t shape_33[] = {3, 3};

    auto pos =
        nb::ndarray<nb::numpy, const double>(positions.data(), 2, shape_n3);
    auto atnrs = nb::ndarray<nb::numpy, const int>(atmtypes.data(), 1, shape_n);

    double cell_flat[9];
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        cell_flat[r * 3 + c] =
            cell[static_cast<size_t>(r)][static_cast<size_t>(c)];
      }
    }
    auto box_arr = nb::ndarray<nb::numpy, const double>(cell_flat, 2, shape_33);

    nb::object result = pot(pos, atnrs, box_arr);
    const size_t arity = nb::len(result);
    if (arity < 2 || arity > 4)
      throw nb::value_error(
          "from_rgpot: callable must return (energy, forces) or "
          "(energy, forces, energy_variance) or "
          "(energy, forces, energy_variance, force_noise_rms)");

    const double energy = nb::cast<double>(result[0]);
    auto forces_nd = nb::cast<nb::ndarray<const double, nb::numpy>>(result[1]);
    if (forces_nd.ndim() != 2 || forces_nd.shape(0) != n ||
        forces_nd.shape(1) != 3)
      throw nb::value_error("from_rgpot: forces must have shape (N, 3)");

    rgpot::types::AtomMatrix forces(n, 3);
    copy_ndarray_packed(forces_nd, forces.data());

    const double energy_variance =
        arity >= 3 ? nb::cast<double>(result[2]) : 0.0;
    const double force_noise_rms =
        arity >= 4 ? nb::cast<double>(result[3]) : 0.0;
    return {energy, std::move(forces), energy_variance, force_noise_rms};
  }
};

// Nanobind trampoline + shared_ptr holder for virtual rgpot::PotentialBase.
// rgpot does not publish its own Python types; this registers the C++ base
// so from_rgpot can accept a real PotentialBase without a second PES API.
class PyPotentialBase : public rgpot::PotentialBase {
public:
  // NB_TRAMPOLINE already emits `using NBBase::NBBase;`, so naming the
  // inheriting constructors here as well redeclares them.
  NB_TRAMPOLINE(rgpot::PotentialBase, 1);

  std::tuple<double, rgpot::types::AtomMatrix, double>
  operator()(const rgpot::types::AtomMatrix &positions,
             const std::vector<int> &atmtypes,
             const std::array<std::array<double, 3>, 3> &box) override {
    NB_OVERRIDE_PURE_NAME("__call__", operator(), positions, atmtypes, box);
  }
};

class ConstantPotentialBase final : public rgpot::PotentialBase {
public:
  ConstantPotentialBase() : PotentialBase(rgpot::PotType::UNKNOWN) {}

  std::tuple<double, rgpot::types::AtomMatrix, double>
  operator()(const rgpot::types::AtomMatrix &positions,
             const std::vector<int> &,
             const std::array<std::array<double, 3>, 3> &) override {
    rgpot::types::AtomMatrix forces(positions.rows(), 3);
    std::fill(forces.data(), forces.data() + forces.size(), 2.0);
    return {3.5, std::move(forces), 0.125};
  }
};

using OwnedForcesMatrix =
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;

static std::pair<double, OwnedForcesMatrix>
call_wrapper_force(pot::PotentialWrapper &pot,
                   nb::ndarray<const double, nb::numpy> positions,
                   nb::ndarray<const int, nb::numpy> atomic_numbers,
                   nb::ndarray<const double, nb::numpy> box) {
  if (positions.ndim() != 2 || positions.shape(0) == 0 ||
      positions.shape(1) != 3)
    raise_gpridge("InvalidArgumentError",
                  "positions must have shape (N, 3) with N > 0");
  const size_t n = positions.shape(0);
  if (atomic_numbers.ndim() != 1 || atomic_numbers.shape(0) != n)
    raise_gpridge("InvalidArgumentError",
                  "atomic_numbers must have shape (N,)");
  if (box.size() != 9)
    raise_gpridge("InvalidArgumentError", "box must have 9 elements");
  std::vector<double> positions_packed, box_packed;
  std::vector<int> atomic_numbers_packed;
  const double *positions_ptr =
      borrow_ndarray_packed(positions, positions_packed);
  const int *atomic_numbers_ptr =
      borrow_ndarray_packed(atomic_numbers, atomic_numbers_packed);
  const double *box_ptr = borrow_ndarray_packed(box, box_packed);
  OwnedForcesMatrix forces =
      OwnedForcesMatrix::Zero(static_cast<Eigen::Index>(n), 3);
  double energy = 0.0;
  pot.force(static_cast<long>(n), positions_ptr, atomic_numbers_ptr,
            forces.data(), &energy, nullptr, box_ptr);
  if (!std::isfinite(energy) || !forces.allFinite())
    throw OracleFailure("oracle returned non-finite energy or forces");
  return {energy, std::move(forces)};
}

static std::tuple<double, OwnedForcesMatrix, double, double>
call_wrapper_force_with_uncertainty(
    pot::PotentialWrapper &pot, nb::ndarray<const double, nb::numpy> positions,
    nb::ndarray<const int, nb::numpy> atomic_numbers,
    nb::ndarray<const double, nb::numpy> box) {
  if (positions.ndim() != 2 || positions.shape(0) == 0 ||
      positions.shape(1) != 3)
    raise_gpridge("InvalidArgumentError",
                  "positions must have shape (N, 3) with N > 0");
  const size_t n = positions.shape(0);
  if (atomic_numbers.ndim() != 1 || atomic_numbers.shape(0) != n)
    raise_gpridge("InvalidArgumentError",
                  "atomic_numbers must have shape (N,)");
  if (box.size() != 9)
    raise_gpridge("InvalidArgumentError", "box must have 9 elements");
  std::vector<double> positions_packed, box_packed;
  std::vector<int> atomic_numbers_packed;
  const double *positions_ptr =
      borrow_ndarray_packed(positions, positions_packed);
  const int *atomic_numbers_ptr =
      borrow_ndarray_packed(atomic_numbers, atomic_numbers_packed);
  const double *box_ptr = borrow_ndarray_packed(box, box_packed);
  OwnedForcesMatrix forces =
      OwnedForcesMatrix::Zero(static_cast<Eigen::Index>(n), 3);
  double energy = 0.0;
  double energy_noise_rms = 0.0;
  double force_noise_rms = 0.0;
  pot.forceWithUncertainty(static_cast<long>(n), positions_ptr,
                           atomic_numbers_ptr, forces.data(), &energy,
                           &energy_noise_rms, &force_noise_rms, box_ptr);
  if (!std::isfinite(energy) || !forces.allFinite())
    throw OracleFailure("oracle returned non-finite energy or forces");
  return {energy, std::move(forces), energy_noise_rms, force_noise_rms};
}

static std::tuple<double, OwnedForcesMatrix, double>
call_rgpot_gp(pot::GprMeanPotential &pot,
              nb::ndarray<const double, nb::numpy> positions,
              nb::ndarray<const int, nb::numpy> atomic_numbers,
              nb::ndarray<const double, nb::numpy> box) {
  if (positions.ndim() != 2 || positions.shape(0) == 0 ||
      positions.shape(1) != 3)
    raise_gpridge("InvalidArgumentError",
                  "positions must have shape (N, 3) with N > 0");
  const size_t n = positions.shape(0);
  if (atomic_numbers.ndim() != 1 || atomic_numbers.shape(0) != n)
    raise_gpridge("InvalidArgumentError",
                  "atomic_numbers must have shape (N,)");
  if (box.size() != 9)
    raise_gpridge("InvalidArgumentError", "box must have 9 elements");
  rgpot::types::AtomMatrix rg_positions(n, 3);
  std::vector<int> rg_atomic_numbers(n);
  std::array<std::array<double, 3>, 3> rg_box{};
  copy_ndarray_packed(positions, rg_positions.data());
  copy_ndarray_packed(atomic_numbers, rg_atomic_numbers.data());
  copy_ndarray_packed(box, rg_box.front().data());
  auto [energy, rg_forces, variance] = static_cast<rgpot::PotentialBase &>(pot)(
      rg_positions, rg_atomic_numbers, rg_box);
  OwnedForcesMatrix forces(static_cast<Eigen::Index>(n), 3);
  std::copy_n(rg_forces.data(), 3 * n, forces.data());
  if (!std::isfinite(energy) || !std::isfinite(variance) || !forces.allFinite())
    throw OracleFailure("GP surface returned a non-finite result");
  return {energy, std::move(forces), variance};
}

// Fully initialize an AtomsConfiguration's internal structures.
// This mirrors initializeAtomsConfiguration() in main.cpp.
static void
initialize_atoms_config(gpr::AtomsConfiguration &atoms_config,
                        nb::ndarray<const gpr::Index_t, nb::numpy> atom_types,
                        const gpr::Coord &R_init, double actdist_fro,
                        int n_atom_types) {
  aux::ProblemSetUp problem_setup;
  Eigen::Index N = atoms_config.is_frozen.size();

  if (static_cast<Eigen::Index>(atom_types.size()) != N)
    raise_gpridge("InvalidArgumentError",
                  "atom_types length (" + std::to_string(atom_types.size()) +
                      ") != number of atoms (" + std::to_string(N) + ")");

  // The type numbers index the pair matrix, so every one of them is checked
  // before anything is written.
  std::vector<gpr::Index_t> atom_types_packed;
  const gpr::Index_t *atom_types_ptr =
      borrow_ndarray_packed(atom_types, atom_types_packed);
  for (Eigen::Index i = 0; i < N; ++i)
    if (atom_types_ptr[i] >= static_cast<gpr::Index_t>(n_atom_types))
      raise_gpridge("InvalidArgumentError",
                    "atom_types[" + std::to_string(i) + "] is " +
                        std::to_string(atom_types_ptr[i]) +
                        ", but n_atom_types is " +
                        std::to_string(n_atom_types));

  // Set per-atom type field
  atoms_config.type.resize(1, N);
  for (Eigen::Index i = 0; i < N; ++i)
    atoms_config.type(0, i) = atom_types_ptr[i];

  gpr::Index_t n_mov = atoms_config.countMovingAtoms();
  gpr::Index_t n_fro = static_cast<gpr::Index_t>(N) - n_mov;

  // A later call rebuilds both frozen sets from the current positions.
  // Atoms an earlier call left active are dropped first. With no frozen
  // atoms the inactive set is cleared too: a non-empty one anchors rigid
  // motion, so the call would not match a fresh configuration. A fresh
  // object already holds that set empty, and clearing it does not change
  // a first call. resize(0) is not used: it leaves a 1x0 matrix.
  atoms_config.atoms_froz_active.clear();
  atoms_config.atoms_mov.resize(n_mov);
  if (n_fro > 0)
    atoms_config.atoms_froz_inactive.resize(n_fro);
  else
    atoms_config.atoms_froz_inactive.clear();

  // Distribute atoms into moving / frozen-inactive sets
  gpr::Index_t counter_m = 0, counter_f = 0;
  for (Eigen::Index n = 0; n < N; ++n) {
    if (*(atoms_config.is_frozen.data() + n) == MOVING_ATOM) {
      gpr::coord::set(
          atoms_config.atoms_mov.positions, 0, counter_m,
          gpr::coord::at(atoms_config.positions, static_cast<gpr::Index_t>(n)));
      atoms_config.atoms_mov.type(0, counter_m) = atoms_config.type(0, n);
      ++counter_m;
    } else {
      gpr::coord::set(
          atoms_config.atoms_froz_inactive.positions, 0, counter_f,
          gpr::coord::at(atoms_config.positions, static_cast<gpr::Index_t>(n)));
      atoms_config.atoms_froz_inactive.type(0, counter_f) =
          atoms_config.type(0, n);
      ++counter_f;
    }
  }

  // Pairtype matrix (n_types x n_types), initialised to EMPTY (-1)
  atoms_config.pairtype.resize(n_atom_types, n_atom_types);
  atoms_config.pairtype.setConstant(EMPTY);
  atoms_config.n_pt = 0;

  // Set pairtypes for moving+moving pairs
  problem_setup.setPairtypeForMovingAtoms(
      atoms_config.atoms_mov.type, atoms_config.n_pt, atoms_config.pairtype);

  // Activate frozen atoms within activation distance
  if (n_fro > 0) {
    problem_setup.activateFrozenAtoms(R_init, actdist_fro, atoms_config);
    // Default policy: hold the active set at the radius-seeded size via the
    // nearest-neighbour rule (no-op for molecular systems or when nn_frozen /
    // eviction were set explicitly on the configuration before this call).
    atoms_config.seedNearestNeighbourFromActive();
  }
}

using CAtomsPtr = std::unique_ptr<gpr_atoms_s, decltype(&gpr_atoms_destroy)>;
using CPotentialPtr =
    std::unique_ptr<gpr_potential_s, decltype(&gpr_potential_destroy)>;
using CNebResultPtr =
    std::unique_ptr<gpr_neb_s, decltype(&gpr_neb_result_destroy)>;

static gpr_neb_config_t to_c_neb_config(const gpr::neb::GPNEBConfig &cfg) {
  gpr_neb_config_t c = gpr_neb_config_defaults();
  c.mode = static_cast<gpr_neb_mode_t>(cfg.mode);
  c.conv_tol = cfg.conv_tol;
  c.max_outer_iter = cfg.max_outer_iter;
  c.max_inner_iter = cfg.max_inner_iter;
  c.inner_step_size = cfg.inner_step_size;
  c.spring_constant = cfg.spring_constant;
  c.climbing_image = cfg.climbing_image ? 1 : 0;
  c.ci_activation_tol = cfg.ci_activation_tol;
  c.n_atoms = cfg.n_atoms;
  c.use_idpp = cfg.use_idpp ? 1 : 0;
  c.acquisition = static_cast<gpr_acquisition_t>(cfg.acquisition);
  c.ucb_kappa = cfg.ucb_kappa;
  c.evals_per_iter = cfg.evals_per_iter;
  c.use_triplet = cfg.use_triplet ? 1 : 0;
  c.seed = cfg.seed;
  c.verbose = cfg.verbose ? 1 : 0;
  c.uncertainty_mode =
      static_cast<gpr_uncertainty_mode_t>(cfg.uncertainty_mode);
  c.use_psis_laplace = cfg.use_psis_laplace ? 1 : 0;
  c.use_psis_deterministic = cfg.use_psis_deterministic ? 1 : 0;
  c.use_delta_method = cfg.use_delta_method ? 1 : 0;
  c.use_zbl_prior_mean = cfg.use_zbl_prior_mean ? 1 : 0;
  c.rff_features = cfg.rff_features;
  c.hyperparameter_mode =
      static_cast<gpr_hyperparameter_mode_t>(cfg.hyperparameter_mode);
  c.hyperparameter_objective =
      static_cast<gpr_hyperparameter_objective_t>(cfg.hyperparameter_objective);
  c.max_inner_iter_gp = cfg.max_inner_iter_gp;
  c.inner_conv_tol = cfg.inner_conv_tol;
  c.trust_metric = static_cast<gpr_distance_metric_t>(cfg.trust_metric);
  c.use_adaptive_trust = cfg.use_adaptive_trust ? 1 : 0;
  c.trust_radius = cfg.trust_radius;
  c.trust_adaptive_A = cfg.trust_adaptive_A;
  c.trust_adaptive_floor = cfg.trust_adaptive_floor;
  c.trust_t_min = cfg.trust_t_min;
  c.trust_delta_explore = cfg.trust_delta_explore;
  c.trust_half_life = cfg.trust_half_life;
  c.trust_ratio_at_limit = cfg.trust_ratio_at_limit;
  c.scalapack_block_size = cfg.scalapack_block_size;
  c.scalapack_nprow = cfg.scalapack_nprow;
  c.lbfgs_max_move = cfg.lbfgs_max_move;
  c.lbfgs_memory = cfg.lbfgs_memory;
  c.lbfgs_inverse_curvature = cfg.lbfgs_inverse_curvature;
  c.lbfgs_finite_difference = cfg.lbfgs_finite_difference;
  c.lbfgs_auto_scale = cfg.lbfgs_auto_scale ? 1 : 0;
  c.lbfgs_angle_reset = cfg.lbfgs_angle_reset ? 1 : 0;
  c.lbfgs_distance_reset = cfg.lbfgs_distance_reset ? 1 : 0;
  c.reparam_period = cfg.reparam_period;
  c.reparam_tol = cfg.reparam_tol;
  c.use_ff_prior_mean = cfg.use_ff_prior_mean ? 1 : 0;
  return c;
}

static CAtomsPtr make_c_atoms_from_config(const gpr::AtomsConfiguration &cfg) {
  const Eigen::Index n_pos = cfg.positions.size();
  const Eigen::Index n_froz = cfg.is_frozen.size();
  const int n_total =
      static_cast<int>(n_froz > 0 ? n_froz : (n_pos > 0 ? n_pos / 3 : 0));
  if (n_total <= 0)
    raise_gpridge("InvalidArgumentError",
                  "atoms_config must describe at least one atom");
  std::vector<int> frozen(static_cast<size_t>(n_total), 0);
  if (cfg.is_frozen.size() == n_total) {
    for (int i = 0; i < n_total; ++i)
      frozen[static_cast<size_t>(i)] =
          cfg.is_frozen(0, i) == FROZEN_ATOM ? 1 : 0;
  }
  std::vector<int> types(static_cast<size_t>(n_total), 0);
  if (cfg.type.size() == n_total) {
    for (int i = 0; i < n_total; ++i)
      types[static_cast<size_t>(i)] = static_cast<int>(cfg.type(0, i));
  }
  std::vector<int> atnrs(static_cast<size_t>(n_total), 1);
  bool has_atnrs = false;
  if (cfg.atomicNrs.size() == n_total) {
    has_atnrs = true;
    for (int i = 0; i < n_total; ++i)
      atnrs[static_cast<size_t>(i)] = static_cast<int>(cfg.atomicNrs(0, i));
  }
  std::vector<double> pos(static_cast<size_t>(3 * n_total), 0.0);
  bool has_pos = false;
  if (cfg.positions.size() == 3 * n_total) {
    has_pos = true;
    std::memcpy(pos.data(), cfg.positions.data(),
                static_cast<size_t>(3 * n_total) * sizeof(double));
  }
  gpr_atoms_config_t ac = gpr_atoms_config_defaults();
  ac.n_atoms_total = n_total;
  ac.is_frozen = frozen.data();
  ac.atom_types = types.data();
  ac.atomic_nrs = has_atnrs ? atnrs.data() : nullptr;
  ac.positions = has_pos ? pos.data() : nullptr;
  gpr_atoms_t raw = gpr_atoms_create(&ac);
  if (!raw)
    raise_for_c_status(gpr_last_status());
  return CAtomsPtr(raw, &gpr_atoms_destroy);
}

struct PyCOracleCtx {
  nb::callable fn;
  std::exception_ptr exc;
  std::string message;
};

static void py_c_oracle_trampoline(int n_coords, const double *positions,
                                   double *energy, double *gradient,
                                   void *user_data) {
  auto *ctx = static_cast<PyCOracleCtx *>(user_data);
  if (ctx->exc || !ctx->message.empty() || n_coords <= 0) {
    *energy = std::numeric_limits<double>::quiet_NaN();
    return;
  }
  try {
    nb::gil_scoped_acquire acquire;
    Eigen::Map<const Eigen::VectorXd> pos_vec(positions, n_coords);
    auto out = nb::cast<std::pair<double, Eigen::VectorXd>>(ctx->fn(pos_vec));
    if (out.second.size() != n_coords)
      throw std::invalid_argument("oracle gradient length mismatch");
    *energy = out.first;
    std::memcpy(gradient, out.second.data(),
                static_cast<size_t>(n_coords) * sizeof(double));
  } catch (const std::exception &e) {
    ctx->message = e.what();
    ctx->exc = std::current_exception();
    *energy = std::numeric_limits<double>::quiet_NaN();
  } catch (...) {
    ctx->message = "oracle callback failed";
    ctx->exc = std::current_exception();
    *energy = std::numeric_limits<double>::quiet_NaN();
  }
}

struct PyCPotCtx {
  pot::PotentialWrapper *wrapper = nullptr;
  std::exception_ptr exc;
  std::string message;
};

static void py_c_pot_trampoline(long n_atoms, const double *R,
                                const int *atomic_nrs, double *F,
                                double *energy, double *energy_noise_rms,
                                double *force_noise_rms, const double *box,
                                void *user_data) {
  auto *ctx = static_cast<PyCPotCtx *>(user_data);
  if (!ctx || !ctx->wrapper || ctx->exc || !ctx->message.empty() ||
      n_atoms <= 0) {
    if (energy)
      *energy = std::numeric_limits<double>::quiet_NaN();
    return;
  }
  try {
    ctx->wrapper->forceWithUncertainty(n_atoms, R, atomic_nrs, F, energy,
                                       energy_noise_rms, force_noise_rms, box);
  } catch (const std::exception &e) {
    ctx->message = e.what();
    ctx->exc = std::current_exception();
    if (energy)
      *energy = std::numeric_limits<double>::quiet_NaN();
  } catch (...) {
    ctx->message = "potential callback failed";
    ctx->exc = std::current_exception();
    if (energy)
      *energy = std::numeric_limits<double>::quiet_NaN();
  }
}

// Copy the result's own halves before the C handle is destroyed. The
// probe's n_coords is the vibrational length, which is shorter than the
// caller's coordinate count when atoms are frozen.
static void copy_c_prefactors(gpr_neb_t handle, gpr::neb::GPNEBResult &out) {
  for (int point = GPR_HTST_REACTANT; point <= GPR_HTST_PRODUCT; ++point) {
    gpr_htst_half_t half{};
    half.struct_size = sizeof(half);
    const int probe =
        gpr_neb_result_prefactor(handle, point, &half, nullptr, nullptr, 0);
    if (probe == GPR_ERR_UNSUPPORTED)
      continue;
    if (probe != GPR_SUCCESS)
      raise_for_c_status(probe);
    const int m = half.n_coords;
    if (m <= 0)
      continue;
    std::vector<double> frequencies(static_cast<size_t>(m));
    std::vector<int> measured(static_cast<size_t>(m));
    const int rc = gpr_neb_result_prefactor_checked(
        handle, point, &half, frequencies.data(), frequencies.size(),
        measured.data(), measured.size(), m);
    if (rc != GPR_SUCCESS)
      raise_for_c_status(rc);
    gpr::htst::Half core;
    core.status = static_cast<gpr::htst::Status>(half.status);
    core.kind = static_cast<gpr::htst::Kind>(half.kind);
    core.source = static_cast<gpr::htst::Source>(half.source);
    core.n_coords = half.n_coords;
    core.n_projected = half.n_projected;
    core.n_modes = half.n_modes;
    core.n_negative = half.n_negative;
    core.ln_sum = half.ln_sum;
    core.ln_sum_std = half.ln_sum_std;
    core.imaginary_frequency = half.imaginary_frequency;
    core.omega_scale = half.omega_scale;
    core.oracle_calls = half.oracle_calls;
    core.n_measured = half.n_measured;
    core.converged = half.converged != 0;
    core.frequencies = Eigen::Map<const Eigen::VectorXd>(
        frequencies.data(), static_cast<Eigen::Index>(frequencies.size()));
    core.measured = measured;
    if (core.status == gpr::htst::Status::Unavailable) {
      const char *err = gpr_last_error();
      if (err && *err)
        core.message = err;
    }
    out.harmonic_halves[static_cast<size_t>(point)] = std::move(core);
  }
}

static gpr::neb::GPNEBResult neb_result_from_c(gpr_neb_t raw_handle,
                                               int n_coords) {
  CNebResultPtr holder(raw_handle, &gpr_neb_result_destroy);
  gpr_neb_report_t rep{};
  rep.struct_size = sizeof(rep);
  const int rep_rc = gpr_neb_result_report(holder.get(), &rep);
  if (rep_rc != GPR_SUCCESS)
    raise_for_c_status(rep_rc);

  const int n_images = gpr_neb_result_n_images(holder.get());
  if (n_images < 0)
    raise_for_c_status(gpr_last_status());

  gpr::neb::GPNEBResult out;
  out.converged = rep.converged != 0;
  switch (rep.convergence_status) {
  case GPR_NEB_FORCE_TOLERANCE:
    out.convergence_status = gpr::neb::GPNEBConvergenceStatus::ForceTolerance;
    break;
  case GPR_NEB_MODEL_NOISE_FLOOR:
    out.convergence_status = gpr::neb::GPNEBConvergenceStatus::ModelNoiseFloor;
    break;
  default:
    out.convergence_status = gpr::neb::GPNEBConvergenceStatus::NotConverged;
    break;
  }
  out.stop_reason = out.converged ? gpr::neb::GPNEBStopReason::Converged
                                  : gpr::neb::GPNEBStopReason::Unspecified;
  out.oracle_calls = static_cast<int>(rep.oracle_calls);
  out.oracle_calls_outer = static_cast<int>(rep.oracle_calls_to_convergence);
  out.oracle_calls_validation =
      static_cast<int>(rep.oracle_calls - rep.oracle_calls_to_convergence);
  out.hyperparameter_refits = static_cast<int>(rep.hyperparameter_refits);
  out.outer_iterations = static_cast<int>(rep.outer_iterations);
  out.max_energy_image = rep.max_energy_image;
  out.barrier_energy = rep.barrier;
  out.reverse_barrier_energy = rep.reverse_barrier;
  out.force_stop_certified = rep.certified != 0;
  out.index_negative = rep.index;
  out.force_stop_certificate_calls = static_cast<int>(rep.n_certificate_calls);
  out.prior_observations = rep.prior_observations;
  const gpr::capi::NebPosteriorFactorizations solvers =
      gpr::capi::neb_posterior_factorizations(holder.get());
  out.hssvd_factorizations = solvers.hssvd;
  out.cholesky_factorizations = solvers.cholesky;

  if (n_images > 0 && n_coords > 0) {
    std::vector<double> energies(static_cast<size_t>(n_images), 0.0);
    const int e_rc =
        gpr_neb_result_all_energies(holder.get(), energies.data(), n_images);
    if (e_rc != GPR_SUCCESS)
      raise_for_c_status(e_rc);

    gpr::EigenMatrix M(n_images, n_coords);
    std::vector<double> pos(static_cast<size_t>(n_coords), 0.0);
    for (int i = 0; i < n_images; ++i) {
      const int p_rc =
          gpr_neb_result_image_positions(holder.get(), i, pos.data(), n_coords);
      if (p_rc != GPR_SUCCESS)
        raise_for_c_status(p_rc);
      for (int j = 0; j < n_coords; ++j)
        M(i, j) = pos[static_cast<size_t>(j)];
    }
    out.path = std::make_unique<gpr::neb::NEBPath>(M);
    for (int i = 0; i < n_images; ++i) {
      out.path->image(i).energy = energies[static_cast<size_t>(i)];
      out.path->image(i).evaluated = true;
    }
  }
  copy_c_prefactors(holder.get(), out);
  return out;
}

static std::array<double, 9> extract_box_9(nb::handle box_obj) {
  std::array<double, 9> arr{};
  auto nd = nb::cast<nb::ndarray<const double, nb::numpy>>(box_obj);
  if (nd.size() != 9)
    raise_gpridge("InvalidArgumentError", "box must have 9 elements");
  copy_ndarray_packed(nd, arr.data());
  return arr;
}

namespace {

namespace posterior = gpr::posterior;
namespace htst = gpr::htst;

using RowMatrix =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Blocks = nb::ndarray<const double, nb::numpy, nb::ndim<3>, nb::c_contig,
                           nb::device::cpu>;
using BlocksOut = nb::ndarray<nb::numpy, double, nb::ndim<3>>;

enum class HtstPoint {
  Reactant = GPR_HTST_REACTANT,
  Transition = GPR_HTST_TRANSITION,
  Product = GPR_HTST_PRODUCT,
};

// gpr_htst_options_t with typed fields; defaults come from the C library.
struct HtstOptions {
  bool enabled = true;
  htst::Mode mode = htst::Mode::Refined;
  bool project_translation = true;
  bool project_rotation = true;
  int max_measured = 0;
  double omega_scale = 1.0;
  double tolerance = 1e-3;
  double fd_step = 1e-3;
  double variance_step = 0.0;

  HtstOptions() {
    const gpr_htst_options_t d = gpr_htst_options_defaults();
    enabled = d.enabled != 0;
    mode = static_cast<htst::Mode>(d.mode);
    project_translation = d.project_translation != 0;
    project_rotation = d.project_rotation != 0;
    max_measured = d.max_measured;
    omega_scale = d.omega_scale;
    tolerance = d.tolerance;
    fd_step = d.fd_step;
    variance_step = d.variance_step;
  }

  gpr_htst_options_t c() const {
    gpr_htst_options_t out = gpr_htst_options_defaults();
    out.enabled = enabled ? 1 : 0;
    out.mode = static_cast<int>(mode);
    out.project_translation = project_translation ? 1 : 0;
    out.project_rotation = project_rotation ? 1 : 0;
    out.max_measured = max_measured;
    out.omega_scale = omega_scale;
    out.tolerance = tolerance;
    out.fd_step = fd_step;
    out.variance_step = variance_step;
    return out;
  }

  htst::Options core(const std::optional<Eigen::VectorXd> &masses) const {
    htst::Options out;
    if (masses)
      out.masses = *masses;
    out.project_translation = project_translation;
    out.project_rotation = project_rotation;
    out.omega_scale = omega_scale;
    out.tolerance = tolerance;
    out.max_measured = max_measured;
    out.fd_step = fd_step;
    out.variance_step = variance_step > 0.0 ? variance_step : 0.0;
    return out;
  }
};

std::vector<Eigen::MatrixXd> split_blocks(const Blocks &blocks,
                                          Eigen::Index n_points,
                                          Eigen::Index n_coords,
                                          const char *name) {
  if (static_cast<Eigen::Index>(blocks.shape(0)) != n_points ||
      static_cast<Eigen::Index>(blocks.shape(2)) != n_coords ||
      blocks.shape(1) == 0)
    raise_gpridge("InvalidArgumentError",
                  std::string(name) +
                      " must have shape (n_points, k, n_coords) with k > 0");
  const Eigen::Index rows = static_cast<Eigen::Index>(blocks.shape(1));
  std::vector<Eigen::MatrixXd> out;
  out.reserve(static_cast<std::size_t>(n_points));
  for (Eigen::Index b = 0; b < n_points; ++b)
    out.emplace_back(Eigen::Map<const RowMatrix>(
        blocks.data() + b * rows * n_coords, rows, n_coords));
  return out;
}

BlocksOut stack_blocks(const std::vector<Eigen::MatrixXd> &blocks) {
  const std::size_t n = blocks.size();
  const std::size_t rows = n ? static_cast<std::size_t>(blocks[0].rows()) : 0;
  const std::size_t cols = n ? static_cast<std::size_t>(blocks[0].cols()) : 0;
  auto *data = new double[std::max<std::size_t>(n * rows * cols, 1)];
  for (std::size_t b = 0; b < n; ++b)
    Eigen::Map<RowMatrix>(data + b * rows * cols,
                          static_cast<Eigen::Index>(rows),
                          static_cast<Eigen::Index>(cols)) = blocks[b];
  nb::capsule owner(
      data, [](void *p) noexcept { delete[] static_cast<double *>(p); });
  return BlocksOut(data, {n, rows, cols}, owner);
}

// The posterior primitives report failures; the exception carries the
// report so OutOfSupportError exposes max_energy_std.
[[noreturn]] void raise_derivative(const posterior::DerivativeReport &report) {
  const char *cls = "InternalError";
  switch (report.status) {
  case posterior::DerivativeStatus::InvalidArgument:
    cls = "InvalidArgumentError";
    break;
  case posterior::DerivativeStatus::NotTrained:
    cls = "NotTrainedError";
    break;
  case posterior::DerivativeStatus::Unsupported:
    cls = "UnsupportedError";
    break;
  case posterior::DerivativeStatus::OutOfSupport:
    cls = "OutOfSupportError";
    break;
  case posterior::DerivativeStatus::Ok:
    break;
  }
  std::string message = report.message.empty() ? cls : report.message;
  if (report.status == posterior::DerivativeStatus::OutOfSupport)
    message += " (max posterior energy std " +
               std::to_string(report.max_energy_std) + " at point " +
               std::to_string(report.max_energy_std_point) + ")";
  nb::object type = nb::module_::import_("gpridge.errors").attr(cls);
  nb::object error = type(message);
  error.attr("report") = nb::cast(report);
  PyErr_SetObject(type.ptr(), error.ptr());
  throw nb::python_error();
}

void check_derivative(const posterior::DerivativeReport &report) {
  if (!report.ok())
    raise_derivative(report);
}

// A Python oracle (x -> (energy, gradient)) as an HTST gradient oracle.
// Call with the GIL held or from a section that reacquires it.
htst::GradientOracle python_gradient(nb::callable oracle) {
  return [oracle](const Eigen::VectorXd &x) -> Eigen::VectorXd {
    nb::gil_scoped_acquire acquire;
    Eigen::VectorXd gradient;
    try {
      gradient = nb::cast<std::pair<double, Eigen::VectorXd>>(oracle(x)).second;
    } catch (nb::python_error &error) {
      throw OracleFailure("oracle raised: " + take_python_error(error));
    } catch (const nb::cast_error &) {
      throw OracleFailure("oracle must return (energy, gradient)");
    }
    if (gradient.size() != x.size() || !gradient.allFinite())
      throw OracleFailure("oracle returned a non-finite or mis-sized gradient");
    return gradient;
  };
}

htst::Half half_from_c(const gpr_htst_half_t &half,
                       const std::vector<double> &frequencies,
                       const std::vector<int> &measured) {
  htst::Half out;
  out.status = static_cast<htst::Status>(half.status);
  out.kind = static_cast<htst::Kind>(half.kind);
  out.source = static_cast<htst::Source>(half.source);
  out.n_coords = half.n_coords;
  out.n_projected = half.n_projected;
  out.n_modes = half.n_modes;
  out.n_negative = half.n_negative;
  out.ln_sum = half.ln_sum;
  out.ln_sum_std = half.ln_sum_std;
  out.imaginary_frequency = half.imaginary_frequency;
  out.omega_scale = half.omega_scale;
  out.oracle_calls = half.oracle_calls;
  out.n_measured = half.n_measured;
  out.converged = half.converged != 0;
  out.frequencies = Eigen::Map<const Eigen::VectorXd>(
      frequencies.data(), static_cast<Eigen::Index>(frequencies.size()));
  out.measured = measured;
  return out;
}

// The C layout: frequencies and measured flags padded with zeros to
// n_coords, as gpr_htst_half and gpr_search_prefactor write them.
htst::Half padded(htst::Half half, Eigen::Index n) {
  half.n_coords = static_cast<int>(n);
  const Eigen::Index modes = std::min<Eigen::Index>(half.frequencies.size(), n);
  Eigen::VectorXd frequencies = Eigen::VectorXd::Zero(n);
  frequencies.head(modes) = half.frequencies.head(modes);
  half.frequencies = std::move(frequencies);
  half.measured.resize(static_cast<std::size_t>(n), 0);
  return half;
}

gpr_htst_half_t half_to_c(const htst::Half &half) {
  gpr_htst_half_t out{};
  out.struct_size = sizeof(out);
  out.status = static_cast<int>(half.status);
  out.kind = static_cast<int>(half.kind);
  out.source = static_cast<int>(half.source);
  out.n_coords = half.n_coords;
  out.n_projected = half.n_projected;
  out.n_modes = half.n_modes;
  out.n_negative = half.n_negative;
  out.oracle_calls = half.oracle_calls;
  out.n_measured = half.n_measured;
  out.converged = half.converged ? 1 : 0;
  out.ln_sum = half.ln_sum;
  out.ln_sum_std = half.ln_sum_std;
  out.imaginary_frequency = half.imaginary_frequency;
  out.omega_scale = half.omega_scale;
  return out;
}

// Wraps a search oracle so the search's evaluations land in `record` when
// the thread's prefactor request is enabled.
template <class Oracle>
Oracle recording_oracle(const Oracle &oracle, htst::EvaluationRecord &record,
                        bool enabled, const gpr::neb::BandLayout &layout = {}) {
  if (!enabled)
    return oracle;
  return [oracle, &record, layout](const Eigen::VectorXd &x) {
    auto evaluated = oracle(x);
    if (layout.packed() && x.size() == layout.full_template.size())
      record.add(layout.pack(x), evaluated.first,
                 layout.pack(evaluated.second));
    else
      record.add(x, evaluated.first, evaluated.second);
    return evaluated;
  };
}

gpr::neb::BandLayout
prepare_band_layout(gpr::neb::GPNEBConfig &config,
                    const std::optional<gpr::AtomsConfiguration> &atoms,
                    const Eigen::VectorXd &initial) {
  gpr::neb::BandLayout layout;
  if (!atoms || initial.size() != 3 * atoms->is_frozen.size())
    return layout;
  const auto n_atoms = atoms->is_frozen.size();
  const auto n_moving = (atoms->is_frozen.array() == MOVING_ATOM).count();
  if (n_moving == n_atoms)
    return layout;
  if (n_moving == 0)
    throw std::invalid_argument("NEB requires at least one moving atom");

  layout.full_template = initial;
  config.n_atoms = static_cast<int>(n_moving);
  config.moving_atoms.assign(n_moving, 1);
  config.atomic_numbers.clear();
  config.frozen_atomic_numbers.clear();
  config.frozen_positions.resize(3 * (n_atoms - n_moving));
  for (Eigen::Index atom = 0, fixed = 0; atom < n_atoms; ++atom) {
    const int number = atoms->atomicNrs(0, atom);
    if (atoms->is_frozen(0, atom) == FROZEN_ATOM) {
      config.frozen_positions.segment<3>(3 * fixed++) =
          initial.segment<3>(3 * atom);
      config.frozen_atomic_numbers.push_back(number);
    } else {
      layout.moving_index.push_back(static_cast<int>(atom));
      config.atomic_numbers.push_back(number);
    }
  }
  if (config.has_initial_path) {
    gpr::EigenMatrix packed(config.initial_path.rows(), 3 * n_moving);
    for (Eigen::Index row = 0; row < packed.rows(); ++row)
      packed.row(row) =
          layout.pack(config.initial_path.row(row).transpose()).transpose();
    config.initial_path = std::move(packed);
  }
  return layout;
}

gpr::neb::NEBOracle band_oracle(gpr::neb::NEBOracle full_oracle,
                                const gpr::neb::BandLayout &layout) {
  if (!layout.packed())
    return full_oracle;
  return [oracle = std::move(full_oracle), layout](const Eigen::VectorXd &x) {
    if (x.size() == layout.full_template.size())
      return oracle(x);
    auto evaluated = oracle(layout.unpack(x));
    evaluated.second = layout.pack(evaluated.second);
    return evaluated;
  };
}

gpr::io::TrainedGpState pack_band_seed(gpr::io::TrainedGpState seed,
                                       const gpr::neb::BandLayout &layout) {
  if (!layout.packed() || seed.observations.R.rows() == 0 ||
      seed.observations.R.cols() != layout.full_template.size())
    return seed;

  gpr::Observation packed;
  const Eigen::Index cols =
      3 * static_cast<Eigen::Index>(layout.moving_index.size());
  packed.R.resize(seed.observations.R.rows(), cols);
  packed.G.resize(seed.observations.G.rows(), cols);
  packed.E = seed.observations.E;
  for (Eigen::Index row = 0; row < packed.R.rows(); ++row) {
    const Eigen::VectorXd full = seed.observations.R.row(row).transpose();
    const Eigen::VectorXd moving = layout.pack(full);
    if (!full.isApprox(layout.unpack(moving), 1e-12))
      throw std::invalid_argument(
          "GP seed positions of fixed atoms do not match the band");
    packed.R.row(row) = moving.transpose();
    packed.G.row(row) =
        layout.pack(seed.observations.G.row(row).transpose()).transpose();
  }
  // The slice changes the coordinate width only. The fitted kernel stays
  // the one the file stored: signal variance, output mean and scale,
  // likelihood noise, and kernel identity.
  seed.observations = gpr::io::observationState(packed).observations;
  return seed;
}

void unpack_band_result(gpr::neb::GPNEBResult &result,
                        const gpr::neb::BandLayout &layout,
                        const gpr::neb::GPNEBConfig &config) {
  if (!layout.packed() || !result.path)
    return;

  const int n_images = result.path->numImages();
  gpr::EigenMatrix positions(n_images, layout.full_template.size());
  std::vector<char> moving(layout.full_template.size() / 3, 0);
  for (const int index : layout.moving_index)
    moving[static_cast<std::size_t>(index)] = 1;
  for (int image = 0; image < n_images; ++image)
    positions.row(image) =
        layout.unpack(result.path->image(image).positions).transpose();
  auto full =
      std::make_unique<gpr::neb::NEBPath>(positions, config.spring_constant);
  full->setMovingAtoms(std::move(moving));
  full->setPeriodicCell(config.cell);
  full->setConvergenceForceNorm(config.convergence_force_norm);
  full->setConvergenceForceTolerance(config.conv_tol);
  full->setSpringBounds(config.spring_constant, config.spring_constant_min);
  full->setGeometricSpring(result.path->geometricSpring());
  for (int image = 0; image < n_images; ++image) {
    auto &target = full->image(image);
    const auto &source = result.path->image(image);
    target.energy = source.energy;
    if (source.gradient.size() != 0)
      target.gradient = layout.unpack_gradient(source.gradient);
    target.is_climbing = source.is_climbing;
    target.evaluated = source.evaluated;
    target.posterior_variance = source.posterior_variance;
  }
  result.path = std::move(full);
}

// The band's halves through the C API's shared path. Without an atoms
// configuration no surrogate can be fitted, so the halves stay absent and
// search_prefactor reports that.
void store_band_halves(const htst::EvaluationRecord &record,
                       const Eigen::VectorXd &initial,
                       const Eigen::VectorXd &final_state,
                       const gpr::neb::GPNEBResult &neb,
                       const std::optional<gpr::InputParameters> &params,
                       const std::optional<gpr::AtomsConfiguration> &atoms,
                       const htst::GradientOracle &gradient,
                       const htst::SearchRequest &request) {
  if (!request.enabled || !atoms)
    return;
  Eigen::VectorXd climbing;
  if (neb.path && neb.max_energy_image >= 0 &&
      neb.max_energy_image < neb.path->numImages())
    climbing = neb.path->image(neb.max_energy_image).positions;
  htst::lastSearchHalves() = htst::bandHalves(
      record, initial, final_state, climbing, neb.force_stop_positions,
      neb.force_stop_gradients, neb.force_stop_displacement,
      params ? *params : htst::searchParameters(), *atoms, gradient, request);
}

bool pythonFilePath(nb::handle obj, std::string &out) {
  if (!obj.is_valid() || obj.is_none())
    return false;
  if (nb::isinstance<std::string>(obj)) {
    out = nb::cast<std::string>(obj);
    return true;
  }
  if (nb::hasattr(obj, "__fspath__")) {
    nb::object converted = obj.attr("__fspath__")();
    if (nb::isinstance<std::string>(converted)) {
      out = nb::cast<std::string>(converted);
      return true;
    }
  }
  return false;
}

gpr::io::TrainedGpState pythonGpSeed(nb::object gp, nb::object init_data,
                                     bool &any) {
  gpr::io::TrainedGpState state;
  any = false;
  std::string path;
  const auto append_obs = [&](const gpr::Observation &observations) {
    gpr::io::refuseNonFiniteSeedRows(observations);
    const auto extra = gpr::io::observationState(observations);
    if (extra.observations.R.rows() == 0)
      return;
    if (state.observations.R.rows() > 0 &&
        (extra.observations.R.cols() != state.observations.R.cols() ||
         extra.observations.G.cols() != state.observations.G.cols())) {
      throw std::runtime_error(
          "gp-state.npz coordinates do not match this search (" +
          std::to_string(extra.observations.R.cols()) +
          " columns, this search has " +
          std::to_string(state.observations.R.cols()) + ")");
    }
    if (state.observations.R.size() == 0)
      state.observations = extra.observations;
    else
      state.observations.append(extra.observations);
    any = true;
  };
  const auto take_file = [&](const std::string &path) {
    auto loaded = gpr::io::loadTrainedGpState(path);
    append_obs(loaded.observations);
    state.has_pair_kernel = loaded.has_pair_kernel;
    state.kernel_text = std::move(loaded.kernel_text);
    state.identity = std::move(loaded.identity);
    state.length_scale = std::move(loaded.length_scale);
    state.atomistic_length_scale = std::move(loaded.atomistic_length_scale);
    state.has_atomistic_length_scale = loaded.has_atomistic_length_scale;
    state.magn_sigma2 = loaded.magn_sigma2;
    state.const_sigma2 = loaded.const_sigma2;
    state.sigma2 = loaded.sigma2;
    state.output_mean = loaded.output_mean;
    state.output_scale = loaded.output_scale;
    state.output_mean_frozen = loaded.output_mean_frozen;
    state.pair_cutoff = loaded.pair_cutoff;
    state.pair_cutoff_width = loaded.pair_cutoff_width;
    state.model_profile = loaded.model_profile;
    any = true;
  };
  if (init_data.is_valid() && !init_data.is_none()) {
    if (pythonFilePath(init_data, path))
      take_file(path);
    else
      append_obs(nb::cast<const gpr::Observation &>(init_data));
  }
  if (!gp.is_valid() || gp.is_none())
    return state;
  if (pythonFilePath(gp, path)) {
    take_file(path);
    return state;
  }
  bool recognized = nb::hasattr(gp, "to_observation");
  if (recognized)
    append_obs(nb::cast<gpr::Observation>(gp.attr("to_observation")()));
  const bool fitted =
      nb::hasattr(gp, "_is_fit") && nb::cast<bool>(gp.attr("_is_fit"));
  if (fitted && nb::hasattr(gp, "_gp") && nb::hasattr(gp, "_atoms_config")) {
    recognized = true;
    nb::object gp_obj = gp.attr("_gp");
    nb::object atoms_obj = gp.attr("_atoms_config");
    const auto &model =
        nb::cast<const gpr::GaussianProcessRegression &>(gp_obj);
    const auto &atoms = nb::cast<const gpr::AtomsConfiguration &>(atoms_obj);
    const auto rows = nb::cast<gpr::Observation>(gp.attr("to_observation")());
    // Unique private directory per call; saveTrainedGpState writes
    // "<path>.writing.<pid>.<n>" beside seed.npz, and TempNpzDir removes
    // all of it.
    struct TempNpzDir {
      std::filesystem::path dir;
      explicit TempNpzDir(std::filesystem::path created)
          : dir(std::move(created)) {}
      ~TempNpzDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
      }
      TempNpzDir(const TempNpzDir &) = delete;
      TempNpzDir &operator=(const TempNpzDir &) = delete;
    };
    std::string pattern =
        (std::filesystem::temp_directory_path() / "gpridge-gp-seed-XXXXXX")
            .string();
    std::vector<char> name_buffer(pattern.begin(), pattern.end());
    name_buffer.push_back('\0');
    if (::mkdtemp(name_buffer.data()) == nullptr)
      throw std::runtime_error(
          "failed to create a temporary directory for gp-state seeding");
    TempNpzDir temporary_dir{std::filesystem::path(name_buffer.data())};
    const auto seed_path = (temporary_dir.dir / "seed.npz").string();
    gpr::io::saveTrainedGpState(seed_path, model, rows, atoms);
    auto loaded = gpr::io::loadTrainedGpState(seed_path);
    state.has_pair_kernel = loaded.has_pair_kernel;
    state.kernel_text = std::move(loaded.kernel_text);
    state.identity = std::move(loaded.identity);
    state.length_scale = std::move(loaded.length_scale);
    state.atomistic_length_scale = std::move(loaded.atomistic_length_scale);
    state.has_atomistic_length_scale = loaded.has_atomistic_length_scale;
    state.magn_sigma2 = loaded.magn_sigma2;
    state.const_sigma2 = loaded.const_sigma2;
    state.sigma2 = loaded.sigma2;
    state.output_mean = loaded.output_mean;
    state.output_scale = loaded.output_scale;
    state.output_mean_frozen = loaded.output_mean_frozen;
    state.pair_cutoff = loaded.pair_cutoff;
    state.pair_cutoff_width = loaded.pair_cutoff_width;
    state.model_profile = loaded.model_profile;
    any = true;
  }
  if (!recognized) {
    const std::string kind =
        nb::hasattr(gp, "__class__")
            ? nb::cast<std::string>(gp.attr("__class__").attr("__name__"))
            : std::string("object");
    const std::string message =
        "gp must be a GaussianProcess or a path to gp-state.npz, not " + kind;
    throw nb::type_error(message.c_str());
  }
  return state;
}

// calculatePotential and calculateVariance store energies as a row
// (1, n_queries), the layout those predictors index with E(0, q).
// Observation.E is a column (n_queries, 1), one energy per observation,
// so a multi-row query is readable as E[:, 0]. A single query is (1, 1)
// and is left as it is.
gpr::FieldMatrixd energy_column(const gpr::FieldMatrixd &energy) {
  if (energy.rows() == 1 && energy.cols() > 1)
    return gpr::FieldMatrixd(energy.transpose());
  return energy;
}

void present_energy_column(gpr::Observation &observation) {
  if (observation.E.rows() == 1 && observation.E.cols() > 1)
    observation.E = gpr::FieldMatrixd(observation.E.transpose());
}

} // namespace

struct NamedPotential {
  gpr_potential_t handle = nullptr;

  NamedPotential(const std::string &name, const std::string &parameters) {
    handle = gpr_potential_from_name(name.c_str(), parameters.c_str());
    if (handle == nullptr)
      raise_for_c_status(gpr_last_status());
  }

  NamedPotential(const NamedPotential &) = delete;
  NamedPotential &operator=(const NamedPotential &) = delete;
  NamedPotential(NamedPotential &&other) noexcept : handle(other.handle) {
    other.handle = nullptr;
  }
  NamedPotential &operator=(NamedPotential &&) = delete;

  ~NamedPotential() {
    if (handle != nullptr)
      gpr_potential_destroy(handle);
  }
};

void bindTracedIrc(nb::module_ &m);

NB_MODULE(_core, m) {
  nb::register_exception_translator(translate_gpridge_exception);
  m.doc() = "Python bindings for gpridge atomic dimer saddle point searches";
  bindTracedIrc(m);
  // The interpreter that configured this build. The GIL probe refuses a
  // different nanobind, including the vendored wrap.
  m.attr("_nanobind_version") = GPR_NANOBIND_VERSION;
  m.attr("_nanobind_header_sha256") = GPR_NANOBIND_HEADER_SHA256;
#ifdef NB_FREE_THREADED
  m.attr("_nanobind_free_threaded") = true;
#else
  m.attr("_nanobind_free_threaded") = false;
#endif

  // --- Enums ---
  nb::enum_<DistanceMetricType>(m, "DistanceMetricType",
                                "Distance metric for early stopping checks.")
      .value("MAX_1D_LOG", DistanceMetricType::MAX_1D_LOG)
      .value("RMSD", DistanceMetricType::RMSD)
      .value("EMD", DistanceMetricType::EMD);

  nb::enum_<DebugLevels>(
      m, "DebugLevels", nb::is_arithmetic(),
      "Verbosity levels for debug output.\n\n"
      "DEBUG_L0: silent, DEBUG_L2: per outer loop, DEBUG_L3: per inner loop.")
      .value("DEBUG_L0", DEBUG_L0)
      .value("DEBUG_L1", DEBUG_L1)
      .value("DEBUG_L2", DEBUG_L2)
      .value("DEBUG_L3", DEBUG_L3);

  nb::enum_<OptimizationAlgorithms>(m, "OptimizationAlgorithms",
                                    nb::is_arithmetic(),
                                    "Hyperparameter optimization algorithms.")
      .value("SCG_opt", SCG_opt)
      .value("INLA_opt", INLA_opt);

  nb::enum_<FrozenAndMovingAtoms>(m, "FrozenAndMovingAtoms",
                                  nb::is_arithmetic(),
                                  "Atom mobility flags for is_frozen arrays.")
      .value("MOVING_ATOM", MOVING_ATOM)
      .value("FROZEN_ATOM", FROZEN_ATOM);

  // --- Layered-chain enums ----------------------------------------
  // These mirror the gprd / gprn CLI flags so an ASE workflow built
  // on GPRCalculator can flip between MAP / LAPLACE_SLICE / +PSIS /
  // +INLA-Delta / +RFF without rebuilding gpridge or hopping out
  // to the gprd binary.
  nb::enum_<gpr::UncertaintyMode>(
      m, "UncertaintyMode", nb::is_arithmetic(),
      "Posterior estimator that GaussianProcessRegression dispatches "
      "calculate_potential / calculate_variance through.")
      .value("MAP", gpr::UncertaintyMode::MAP)
      .value("BMA", gpr::UncertaintyMode::BMA)
      .value("LAPLACE", gpr::UncertaintyMode::LAPLACE)
      .value("LAPLACE_SLICE", gpr::UncertaintyMode::LAPLACE_SLICE)
      .value("EB", gpr::UncertaintyMode::EB)
      .value("SVGD", gpr::UncertaintyMode::SVGD);

  nb::enum_<gpr::HyperparameterOptimizationMode>(
      m, "HyperparameterOptimizationMode", nb::is_arithmetic(),
      "Hyperparameter optimiser the GP runs to fit theta. "
      "SCG selects rgmin's scaled conjugate gradient. "
      "MAP_LBFGS selects rgmin's L-BFGS. Values are not renumbered.")
      .value("SCG", gpr::HyperparameterOptimizationMode::SCG)
      .value("INLA", gpr::HyperparameterOptimizationMode::INLA)
      .value("MAP_LBFGS", gpr::HyperparameterOptimizationMode::MAP_LBFGS)
      .value("RGMIN_SCG", gpr::HyperparameterOptimizationMode::RGMIN_SCG)
      .value("RGMIN_OPT", gpr::HyperparameterOptimizationMode::RGMIN_OPT);

  nb::enum_<gpr::HyperparameterObjectiveMode>(
      m, "HyperparameterObjectiveMode", nb::is_arithmetic(),
      "Hyperparameter objective used to score theta.")
      .value("NLML", gpr::HyperparameterObjectiveMode::NLML)
      .value("LOO", gpr::HyperparameterObjectiveMode::LOO)
      .value("LOCAL_LOO", gpr::HyperparameterObjectiveMode::LOCAL_LOO);

  nb::enum_<gpr::GPModelProfile>(
      m, "GPModelProfile", nb::is_arithmetic(),
      "Coherent GP model family (prior, objective, solver contract).")
      .value("CHEMGP", gpr::GPModelProfile::CHEMGP)
      .value("GPRD_ZBL", gpr::GPModelProfile::GPRD_ZBL)
      .value("EXTENDED", gpr::GPModelProfile::EXTENDED);

  // --- Observation ---
  nb::class_<gpr::Observation>(
      m, "Observation",
      "One row per geometry in atom order (x0, y0, z0, x1, ...).\n\n"
      "R and G have shape (n, 3*m) for n samples and m atoms. E holds "
      "one energy per row. G is dE/dR, the negative of the forces. "
      "For two atoms, G[i, 3] is minus the x force on the second atom.")
      .def(nb::init<>())
      .def_rw("R", &gpr::Observation::R,
              "Positions in angstroms, shape (n, 3*m)")
      .def_rw("E", &gpr::Observation::E,
              "Energies in eV, shape (n, 1) or (1, n)")
      .def_rw("G", &gpr::Observation::G,
              "Gradients in eV per angstrom, shape (n, 3*m)")
      .def("clear", &gpr::Observation::clear, "Reset all fields to empty.");

  // --- AtomsConfiguration ---
  nb::class_<gpr::AtomsConfiguration>(
      m, "AtomsConfiguration",
      "Atomic configuration: positions, frozen flags, IDs, and atomic "
      "numbers.\n\n"
      "All fields are row-major matrices with shape (1, N_atoms) or "
      "(1, 3*N_atoms) for positions.")
      .def(nb::init<>())
      .def_rw("positions", &gpr::AtomsConfiguration::positions,
              "Atom positions, shape (1, 3*N_atoms), row-major flat "
              "[x1,y1,z1,x2,...]")
      .def_rw(
          "is_frozen", &gpr::AtomsConfiguration::is_frozen,
          "Frozen flags, shape (1, N_atoms), dtype uint8 (0=moving, 1=frozen)")
      .def_rw("id", &gpr::AtomsConfiguration::id,
              "Atom IDs, shape (1, N_atoms), dtype uint32")
      .def_rw("atomic_nrs", &gpr::AtomsConfiguration::atomicNrs,
              "Atomic numbers, shape (1, N_atoms), dtype int32")
      .def_rw(
          "atomic_masses", &gpr::AtomsConfiguration::atomic_masses,
          "Input isotope masses, shape (N_atoms,); empty selects unit masses")
      .def_rw("evict_frozen", &gpr::AtomsConfiguration::evict_frozen,
              "Active-frozen-set policy: when true, active frozen atoms that "
              "leave actdist_fro are returned to inactive (non-monotonic "
              "radius window). Default false (monotonic).")
      .def_rw("nn_frozen", &gpr::AtomsConfiguration::nn_frozen,
              "Active-frozen-set policy: when > 0, keep the nn_frozen frozen "
              "atoms nearest the moving atoms (fixed-size set); takes "
              "precedence over the radius rule. Default 0 (radius rule).")
      .def_rw("nn_auto", &gpr::AtomsConfiguration::nn_auto,
              "Default policy: after the initial radius activation, seed "
              "nn_frozen from the active count and maintain that fixed size. "
              "Set false (with nn_frozen=0) for the pure radius / monotonic "
              "rule. Default true.")
      .def("clear", &gpr::AtomsConfiguration::clear, "Reset all fields.")
      .def("count_moving_atoms", &gpr::AtomsConfiguration::countMovingAtoms,
           "Return the number of non-frozen atoms.")
      .def(
          "n_pairtypes",
          [](const gpr::AtomsConfiguration &self) {
            return static_cast<int>(self.n_pt);
          },
          "Return the number of active pair types.");

  // --- Parameter validation ---
  m.def("_validate_parameters", &validate_parameters, "d"_a,
        "Validate a parameter dict. Raises ValueError on unknown keys.");

  m.def("canonical_dimer_parameters", &canonical_dimer_parameters,
        "report_level"_a = 1,
        "The dimer settings gprd runs with (separation, rotation and\n"
        "translation methods, tolerances, phase limits) as a parameter dict\n"
        "to merge into default_parameters().");

  // --- Atoms configuration initialization ---
  m.def(
      "initialize_atoms_config",
      [](gpr::AtomsConfiguration &atoms_config,
         nb::ndarray<const gpr::Index_t, nb::numpy> atom_types,
         const gpr::Coord &R_init, double actdist_fro, int n_atom_types) {
        if (n_atom_types <= 0)
          raise_gpridge("InvalidArgumentError",
                        "n_atom_types must be positive");
        initialize_atoms_config(atoms_config, atom_types, R_init, actdist_fro,
                                n_atom_types);
      },
      "atoms_config"_a, "atom_types"_a, "R_init"_a, "actdist_fro"_a,
      "n_atom_types"_a,
      "Fully initialize an AtomsConfiguration's internal structures.\n\n"
      "This populates atoms_mov, atoms_froz_inactive, pairtype, etc.\n"
      "Must be called after setting positions, is_frozen, id, and\n"
      "atomic_nrs on the AtomsConfiguration object.\n\n"
      "Parameters\n"
      "----------\n"
      "atoms_config : AtomsConfiguration\n"
      "    Configuration with positions, is_frozen, id, atomic_nrs set.\n"
      "atom_types : ndarray[N], dtype uint32\n"
      "    Per-atom type index (0, 1, ..., n_atom_types-1).\n"
      "R_init : ndarray (1, 3*N_moving)\n"
      "    Initial coordinates of moving atoms (for frozen activation).\n"
      "actdist_fro : float\n"
      "    Activation distance for frozen atoms. Negative activates all.\n"
      "n_atom_types : int\n"
      "    Number of unique atom types.\n");

  // --- rgpot::PotentialBase (C++ type holder, not a second PES API) ---
  // No holder template argument: that is a pybind11 spelling. nanobind takes
  // shared_ptr support from nanobind/stl/shared_ptr.h and rejects the extra
  // argument outright.
  nb::class_<rgpot::PotentialBase, PyPotentialBase>(
      m, "_RgPotPotentialBase",
      "Internal holder for a virtual rgpot::PotentialBase.\n"
      "Not a second PES API; pass instances to from_rgpot.");
  m.def(
      "_test_make_rgpot_base",
      []() {
        return std::shared_ptr<rgpot::PotentialBase>(
            std::make_shared<ConstantPotentialBase>());
      },
      "Test helper: a constant rgpot::PotentialBase (energy=3.5, forces=2,\n"
      "energy_variance=0.125) so from_rgpot can wrap a real C++ pot\n"
      "without a heavy PES.");

  m.def(
      "_make_rgpot_gp_surface",
      [](std::shared_ptr<gpr::GaussianProcessRegression> model) {
        return std::make_shared<pot::GprMeanPotential>(std::move(model));
      },
      "model"_a);

  nb::class_<pot::GprMeanPotential, rgpot::PotentialBase>(
      m, "RgpotGPSurface",
      "A trained GPRidge posterior mean implementing rgpot::PotentialBase.\n"
      "Prefer GaussianProcess.as_rgpot() so the surface follows refits.")
      .def(nb::init<std::shared_ptr<gpr::GaussianProcessRegression>>(),
           "model"_a,
           "Construct from a trained core model. Prefer "
           "GaussianProcess.as_rgpot() for refit tracking.")
      .def("_reset_model", &pot::GprMeanPotential::resetModel, "model"_a)
      .def(
          "__call__",
          [](pot::GprMeanPotential &self,
             nb::ndarray<const double, nb::numpy> positions,
             nb::ndarray<const int, nb::numpy> atomic_numbers,
             nb::ndarray<const double, nb::numpy> box) {
            auto [energy, forces, variance] =
                call_rgpot_gp(self, positions, atomic_numbers, box);
            return nb::make_tuple(energy, forces, variance);
          },
          "positions"_a, "atomic_numbers"_a, "box"_a,
          "Evaluate the rgpot surface as (energy, forces, energy variance).")
      .def(
          "evaluate",
          [](pot::GprMeanPotential &self,
             nb::ndarray<const double, nb::numpy> positions,
             nb::ndarray<const int, nb::numpy> atomic_numbers,
             nb::ndarray<const double, nb::numpy> box) {
            auto [energy, forces, variance] =
                call_rgpot_gp(self, positions, atomic_numbers, box);
            nb::dict result;
            result["energy"] = energy;
            result["forces"] = forces;
            result["variance"] = variance;
            return result;
          },
          "positions"_a, "atomic_numbers"_a, "box"_a,
          "Evaluate the rgpot surface and return energy, forces and "
          "variance.")
      .def("surface_epoch", &pot::GprMeanPotential::surfaceEpoch,
           "Return the surface epoch for cache invalidation. It changes when "
           "the source changes or the active model is refactored.");

  // --- PotentialWrapper ---
  nb::class_<pot::PotentialWrapper>(m, "PotentialWrapper")
      .def(
          "__init__",
          [](pot::PotentialWrapper *self, nb::callable fn) {
            auto force_fn = [fn = nb::object(fn)](
                                long N, const double *R, const int *atomicNrs,
                                double *F, double *U, double * /*variance*/,
                                const double *box) {
              nb::gil_scoped_acquire gil;

              size_t n = static_cast<size_t>(N);
              size_t shape_n3[] = {n, 3};
              size_t shape_n[] = {n};
              size_t shape_33[] = {3, 3};

              auto pos = nb::ndarray<nb::numpy, const double>(R, 2, shape_n3);
              auto atnrs =
                  nb::ndarray<nb::numpy, const int>(atomicNrs, 1, shape_n);
              auto box_arr =
                  nb::ndarray<nb::numpy, const double>(box, 2, shape_33);

              // Create a writable forces ndarray wrapping F, then
              // convert to a Python object once so the same numpy
              // array is both passed to the callback and available
              // for the post-call copy-back.
              nb::ndarray<nb::numpy, double> forces_nd(F, 2, shape_n3);
              nb::object forces_py = nb::cast(forces_nd);

              nb::object result = fn(pos, atnrs, forces_py, box_arr);
              double energy = nb::cast<double>(result);

              // Ensure forces reach the C++ buffer. data() is F when
              // nanobind exports a view of F. A DLPack copy is written
              // back in logical element order.
              auto f_out =
                  nb::cast<nb::ndarray<const double, nb::numpy>>(forces_py);
              if (f_out.data() != F) {
                if (f_out.size() != 3 * n)
                  throw nb::value_error(
                      "PotentialWrapper: forces must keep shape (N, 3)");
                copy_ndarray_packed(f_out, F);
              }

              if (U)
                *U = energy;
            };

            new (self) pot::PotentialWrapper(std::move(force_fn));
          },
          "fn"_a,
          "Create a PotentialWrapper from a Python callable.\n\n"
          "The callable signature is:\n"
          "  fn(positions: ndarray[N,3], atomic_numbers: ndarray[N],\n"
          "     forces: ndarray[N,3], box: ndarray[3,3]) -> float\n\n"
          "The forces array is writable; write forces directly into it.\n"
          "Return the total energy as a float.")
      .def_static(
          "from_rgpot",
          [](nb::object pot) {
            if (pot.is_none())
              raise_gpridge("NullHandleError",
                            "from_rgpot: pot must not be None");
            if (nb::isinstance<pot::GprMeanPotential>(pot)) {
              auto surface =
                  nb::cast<std::shared_ptr<pot::GprMeanPotential>>(pot);
              return pot::PotentialWrapper::from_rgpot(
                  std::static_pointer_cast<rgpot::PotentialBase>(
                      std::move(surface)));
            }
            std::shared_ptr<rgpot::PotentialBase> base;
            if (nb::try_cast(pot, base, /*convert=*/false) && base)
              return pot::PotentialWrapper::from_rgpot(std::move(base));
            if (!nb::hasattr(pot, "__call__"))
              throw nb::type_error(
                  "from_rgpot: pot must be an rgpot::PotentialBase or an "
                  "rgpot-style callable "
                  "(positions, atomic_numbers, cell) -> "
                  "(energy, forces[, energy_variance[, force_noise_rms]])");
            return pot::PotentialWrapper::from_rgpot(
                std::make_shared<PyRgPotAdapter>(
                    PyRgPotAdapter{nb::object(pot)}));
          },
          "pot"_a.none(),
          "Wrap an rgpot PotentialBase or rgpot-style callable.\n\n"
          "C++ callers use PotentialWrapper::from_rgpot(RgPot&) /\n"
          "from_rgpot(shared_ptr<RgPot>) / the C++-only\n"
          "from_rgpot(shared_ptr<rgpot::PotentialBase>). rgpot does not\n"
          "publish nanobind types; this module holds PotentialBase via a\n"
          "shared_ptr trampoline so a real C++ pot can be passed through.\n"
          "A Python callable with the rgpot operator() signature is also\n"
          "accepted:\n"
          "  pot(positions: ndarray[N,3], atomic_numbers: ndarray[N],\n"
          "      cell: ndarray[3,3]) -> (energy, forces)\n"
          "      or (energy, forces, energy_variance)\n"
          "      or (energy, forces, energy_variance, force_noise_rms)\n\n"
          "The returned wrapper is the same type-erased PES the CLI attaches\n"
          "via from_rgpot.")
      .def(
          "force",
          [](pot::PotentialWrapper &self,
             nb::ndarray<const double, nb::numpy> positions,
             nb::ndarray<const int, nb::numpy> atomic_numbers,
             nb::ndarray<const double, nb::numpy> box) {
            auto [energy, forces] =
                call_wrapper_force(self, positions, atomic_numbers, box);
            return nb::make_tuple(energy, forces);
          },
          "positions"_a, "atomic_numbers"_a, "box"_a,
          "Evaluate energy and forces. Returns (energy, forces[N,3]).")
      .def("force_with_uncertainty", &call_wrapper_force_with_uncertainty,
           "positions"_a, "atomic_numbers"_a, "box"_a,
           "Evaluate energy, forces, and both noise channels.\n"
           "Returns (energy, forces[N,3], energy_noise_rms, force_noise_rms).");

  // --- _test_force_call (regression test helper) ---
  m.def(
      "_test_force_call",
      [](pot::PotentialWrapper &pot,
         nb::ndarray<const double, nb::numpy> positions,
         nb::ndarray<const int, nb::numpy> atomic_numbers,
         nb::ndarray<const double, nb::numpy> box) {
        auto [energy, forces] =
            call_wrapper_force(pot, positions, atomic_numbers, box);
        return nb::make_tuple(energy, forces);
      },
      "potential"_a, "positions"_a, "atomic_numbers"_a, "box"_a,
      "Test helper: call a PotentialWrapper once and return (energy, "
      "forces).\n\n"
      "Used by the test suite to verify forces writeback without a full\n"
      "dimer run.");
  m.def("_test_force_call_with_uncertainty",
        &call_wrapper_force_with_uncertainty, "potential"_a, "positions"_a,
        "atomic_numbers"_a, "box"_a,
        "Test helper: call forceWithUncertainty and return\n"
        "(energy, forces, energy_noise_rms, force_noise_rms).");
  m.def(
      "_drop_training_policy_without_gil",
      [](atmd::AtomicDimer &self) {
        nb::gil_scoped_release release;
        self.setTrainingPolicy(nullptr);
      },
      "dimer"_a,
      "Test helper: drop the dimer's training policy while the GIL is "
      "released.");
  m.def(
      "_stash_training_policy_for_atexit",
      [](nb::object policy) {
        static std::shared_ptr<const gpr::policy::TrainingPolicy> atexit_slot;
        if (policy.is_none()) {
          atexit_slot.reset();
          return;
        }
        auto owned = std::shared_ptr<PythonTrainingPolicy>(
            new PythonTrainingPolicy(policy), ReleasePythonPolicy{});
        atexit_slot = std::shared_ptr<const gpr::policy::TrainingPolicy>(
            std::move(owned));
      },
      "policy"_a.none(),
      "Test helper: hold a PythonTrainingPolicy in a C++ static slot so its "
      "ReleasePythonPolicy deleter runs after Py_FinalizeEx at process exit.");

  // Moving-atom orientation in the same order as getFinalCoordOfMidPoint:
  // one row, x1, y1, z1, ..., scaled to unit length. Empty when the
  // search stored none.
  auto normalized_final_orientation = [](const atmd::AtomicDimer &dimer) {
    const gpr::Coord &orient = dimer.getFinalOrientation();
    const Eigen::Index width =
        orient.rows() > 0 ? orient.cols() : static_cast<Eigen::Index>(0);
    Eigen::VectorXd mode(width);
    for (Eigen::Index i = 0; i < width; ++i)
      mode(i) = orient(0, i);
    const double norm = mode.stableNorm();
    if (std::isfinite(norm) && norm > 0.0)
      mode /= norm;
    return mode;
  };

  // --- AtomicDimer ---
  nb::class_<atmd::AtomicDimer>(
      m, "AtomicDimer",
      "GPR-based atomic dimer optimizer for saddle point searches.\n\n"
      "Workflow: construct, call initialize() with a params dict, then\n"
      "execute() with a PotentialWrapper.  Query results via get_* methods.")
      .def(nb::init<>())
      .def(
          "initialize",
          [](atmd::AtomicDimer &self, nb::dict params,
             const gpr::Observation &initial_data,
             const gpr::Observation &middle_point,
             const gpr::Coord &initial_orientation,
             const gpr::AtomsConfiguration &atoms_config) {
            auto p = make_input_parameters(params);
            self.initialize(p, initial_data, middle_point, initial_orientation,
                            atoms_config);
          },
          "parameters"_a, "initial_data"_a, "middle_point"_a,
          "initial_orientation"_a, "atoms_config"_a,
          "Set up the dimer with a parameter dict and initial data.")
      .def(
          "execute",
          [](atmd::AtomicDimer &self, pot::PotentialWrapper &pot) {
            if (!self.hasValidAtomsConfiguration())
              raise_gpridge(
                  "InvalidArgumentError",
                  "AtomicDimer: the atoms configuration has no moving-atom "
                  "set; build it with make_atoms_configuration or "
                  "initialize_atoms_config before initialize()");
            {
              nb::gil_scoped_release release;
              self.execute(pot);
            }
            if (self.getRelaxationTerminationReason() ==
                atmd::DimerRelaxationTerminationReason::InvalidParameters)
              raise_gpridge(
                  "InvalidArgumentError",
                  "AtomicDimer: dimer_sep must be finite and positive (the "
                  "two images of a dimer at zero separation coincide); start "
                  "from canonical_dimer_parameters()");
          },
          "potential"_a,
          "Run the dimer optimization. Releases the GIL during computation.")
      .def(
          "set_training_policy",
          [](atmd::AtomicDimer &self, nb::object policy) {
            if (policy.is_none()) {
              self.setTrainingPolicy(nullptr);
              return;
            }
            auto owned = std::shared_ptr<PythonTrainingPolicy>(
                new PythonTrainingPolicy(policy), ReleasePythonPolicy{});
            self.setTrainingPolicy(
                std::shared_ptr<const gpr::policy::TrainingPolicy>(
                    std::move(owned)));
          },
          "policy"_a.none(),
          "Training policy for execute(). None restores the engine's "
          "decisions. The dimer keeps the policy alive until the next call.")
      .def("set_max_observations", &atmd::AtomicDimer::setMaxObservations,
           "max_observations"_a,
           "Bound the configurations the GP is conditioned on by FPS-EMD "
           "(the latest, then the farthest in EMD); 0 keeps every "
           "configuration (the default).")
      .def("max_observations", &atmd::AtomicDimer::maxObservations,
           "Configurations the GP is bounded to, 0 for none.")
      .def("get_final_gradient_at_mid_point",
           &atmd::AtomicDimer::getFinalGradientAtMidPoint,
           "Final gradient dE/dR at the converged mid-point, in eV/Angstrom.\n"
           "The negative of the force.")
      .def(
          "get_final_force_at_mid_point",
          [](const atmd::AtomicDimer &self) {
            if (PyErr_WarnEx(PyExc_DeprecationWarning,
                             "AtomicDimer.get_final_force_at_mid_point() "
                             "returns the gradient, not the force; use "
                             "get_final_gradient_at_mid_point(), or negate "
                             "its result for the force",
                             1) < 0)
              throw nb::python_error();
            return self.getFinalGradientAtMidPoint();
          },
          "Deprecated alias of get_final_gradient_at_mid_point(). Despite its\n"
          "name it returns the gradient, not the force, and warns.")
      .def("get_final_coord_of_mid_point",
           &atmd::AtomicDimer::getFinalCoordOfMidPoint,
           "Final coordinate vector of the converged mid-point.")
      .def("get_total_force_calls", &atmd::AtomicDimer::getTotalForceCalls,
           "Total number of true potential evaluations.")
      .def("get_total_gpr_force_calls",
           &atmd::AtomicDimer::getTotalGPRForceCalls,
           "Total number of GPR surrogate evaluations.")
      .def("get_iterations", &atmd::AtomicDimer::getIterations,
           "Number of outer iterations (relaxation phases) completed.")
      .def("get_final_energy", &atmd::AtomicDimer::getFinalEnergy,
           "Energy at the final midpoint relative to the zero level (the\n"
           "first measured energy); add get_energy_zero_level() for the\n"
           "absolute energy.")
      .def(
          "get_energy_zero_level",
          [](const atmd::AtomicDimer &self) {
            const auto level = self.getEnergyZeroLevel();
            return level.size() > 0 ? level(0, 0) : 0.0;
          },
          "Energy the dimer measures its energies from.")
      .def("get_final_curvature", &atmd::AtomicDimer::getFinalCurvature,
           "Curvature along the dimer axis at convergence.")
      .def("get_final_orientation", normalized_final_orientation,
           "Final dimer orientation, the unstable mode, as a unit vector.\n"
           "Same length and ordering as get_final_coord_of_mid_point():\n"
           "moving atoms only, x1, y1, z1, ...")
      .def("get_converged", &atmd::AtomicDimer::getConverged,
           "True when the true force criterion is met and the index "
           "stencil there measures one negative mode.")
      .def("set_max_oracle_calls", &atmd::AtomicDimer::setMaxOracleCalls,
           "calls"_a,
           "Budget of true potential evaluations, never exceeded; the "
           "search stops unconverged before a call that would spend more. "
           "Zero or less leaves the search unbounded by calls.")
      .def("set_max_wall_seconds", &atmd::AtomicDimer::setMaxWallSeconds,
           "seconds"_a,
           "Monotonic wall-clock budget for the search. Zero or less "
           "disables the deadline.")
      .def("get_force_stop_certified",
           &atmd::AtomicDimer::getForceStopCertified,
           "True when the index stencil at the force stop measured one "
           "negative mode.")
      .def("get_force_stop_certificate_calls",
           &atmd::AtomicDimer::getForceStopCertificateCalls,
           "True potential evaluations the force-stop index stencil "
           "spent.")
      .def(
          "set_vibrational_stencil",
          [](atmd::AtomicDimer &self, nb::object mode) {
            if (nb::isinstance<gpr::optim::VibrationalStencil>(mode)) {
              self.setVibrationalStencil(
                  nb::cast<gpr::optim::VibrationalStencil>(mode));
              return;
            }
            gpr::optim::VibrationalStencil parsed;
            if (!gpr::optim::parseVibrationalStencil(
                    nb::cast<std::string>(mode), parsed))
              throw std::invalid_argument(
                  "vibrational_stencil must be full, vibrational, or lanczos");
            self.setVibrationalStencil(parsed);
          },
          "mode"_a,
          "full measures every coordinate of the force-stop stencil. "
          "vibrational measures only the vibrational directions and can "
          "resolve a borderline mode that full leaves unresolved. lanczos "
          "certifies the index with rgsaddle block-Lanczos. A lone "
          "atom is measured in every coordinate either way.")
      .def(
          "get_termination_reason",
          [](const atmd::AtomicDimer &self) {
            using R = atmd::DimerRelaxationTerminationReason;
            switch (self.getRelaxationTerminationReason()) {
            case R::ForceConverged:
              return "force_converged";
            case R::MeasuredNonDescent:
              return "measured_non_descent";
            case R::DegenerateProbe:
              return "degenerate_probe";
            case R::MeasuredIndexZero:
              return "measured_index_zero";
            case R::UninformativeRotation:
              return "uninformative_rotation";
            case R::AlignmentLoss:
              return "alignment_loss";
            case R::PhaseBudget:
              return "iteration_budget";
            case R::InteratomicCollapse:
              return "interatomic_collapse";
            case R::OracleBudget:
              return "oracle_budget";
            case R::WallClockLimit:
              return "wall_clock_limit";
            case R::InvalidParameters:
              return "invalid_parameters";
            case R::UncertifiedForceStop:
              return "uncertified_force_stop";
            case R::InvalidAtomsConfiguration:
              return "invalid_atoms_configuration";
            // Only the burst of a band stops for this reason.
            case R::MeasuredHigherOrder:
            case R::Unspecified:
              break;
            }
            return "unspecified";
          },
          "Why the search stopped, as a short name.")
      .def(
          "restart_along_weak_mode",
          [](atmd::AtomicDimer &self, const Eigen::VectorXd &direction,
             double length, const gpr::Observation &measured_rows,
             pot::PotentialWrapper &potential,
             std::optional<Eigen::MatrixXd> cartesian_hessian) {
            nb::gil_scoped_release release;
            return cartesian_hessian
                       ? self.restartAlongWeakMode(direction, length,
                                                   measured_rows, potential,
                                                   *cartesian_hessian)
                       : self.restartAlongWeakMode(direction, length,
                                                   measured_rows, potential);
          },
          "direction"_a, "length"_a, "measured_rows"_a, "potential"_a,
          "cartesian_hessian"_a = nb::none(),
          "From a converged midpoint whose weak modes the complete stencil\n"
          "cannot certify positive (gprd --weak-mode-continuations): move\n"
          "`length` along the unit Cartesian `direction`, signed so the\n"
          "curvature rises, measure the point, and keep the refinement rows.\n"
          "The next execute() starts there. Releases the GIL.")
      .def(
          "refine_saddle_from_measured_hessian",
          [](atmd::AtomicDimer &self, const Eigen::MatrixXd &cartesian_hessian,
             pot::PotentialWrapper &potential) {
            nb::gil_scoped_release release;
            return self.refineSaddleFromMeasuredHessian(cartesian_hessian,
                                                        potential);
          },
          "cartesian_hessian"_a, "potential"_a,
          "From a converged midpoint with a soft second negative mode:\n"
          "partitioned rational-function steps on the oracle from the\n"
          "measured Hessian (eV/A^2) until the model has index one and the\n"
          "force is inside the tolerance. Releases the GIL.")
      .def(
          "restart_from_higher_order_point",
          [](atmd::AtomicDimer &self, const Eigen::MatrixXd &cartesian_hessian,
             const Eigen::VectorXd &kick, const gpr::Observation &measured_rows,
             pot::PotentialWrapper &potential) {
            nb::gil_scoped_release release;
            return self.restartFromHigherOrderPoint(cartesian_hessian, kick,
                                                    measured_rows, potential);
          },
          "cartesian_hessian"_a, "kick"_a, "measured_rows"_a, "potential"_a,
          "From a converged higher-order saddle: keep the measured rows along\n"
          "its weak negative mode, refit, and restart the order-one search\n"
          "one stencil separation along `kick`. Releases the GIL.")
      .def("get_gpr_model", &atmd::AtomicDimer::getGPRModel,
           nb::rv_policy::reference_internal,
           "Internal GaussianProcessRegression model owned by the dimer.")
      .def("preserve_seed_kernel", &atmd::AtomicDimer::preserveSeedKernel,
           "Keep a kernel installed from gp-state.npz through the next refit.")
      .def("set_profile_dimer_times", &atmd::AtomicDimer::setProfileDimerTimes,
           "enabled"_a, "Enable dimer phase timing output.")
      .def("get_profile_dimer_times", &atmd::AtomicDimer::getProfileDimerTimes,
           "Return whether dimer phase timing output is enabled.")
      .def("set_use_sella_internal", &atmd::AtomicDimer::setUseSellaInternal,
           "enabled"_a,
           "Use automatic redundant-internal Sella partitioned-RFO with "
           "analytic GP HVP for surrogate relaxation.")
      .def("get_use_sella_internal", &atmd::AtomicDimer::useSellaInternal,
           "Return whether automatic internal Sella surrogate relaxation is "
           "enabled.")
      .def("get_active_set_change_count",
           &atmd::AtomicDimer::activeSetChangeCount,
           "Number of times activateFrozenAtoms grew the active frozen set\n"
           "(the bloat / stale-history stressor; CuH2-step demonstrator).")
      .def("get_active_frozen_count", &atmd::AtomicDimer::activeFrozenCount,
           "Current number of active frozen atoms.")
      .def_rw("atoms_config", &atmd::AtomicDimer::atoms_config,
              "Read/write access to the atomic configuration.");

  nb::class_<gpr::BorderedNoiseReport>(
      m, "NoiseFloorReport",
      "Condition-floored noise and certificate gap of a trained model.")
      .def_prop_ro(
          "sigma2_requested",
          [](const gpr::BorderedNoiseReport &r) { return r.requested; })
      .def_prop_ro("sigma2_floored",
                   [](const gpr::BorderedNoiseReport &r) { return r.floored; })
      .def_prop_ro(
          "certificate_gap",
          [](const gpr::BorderedNoiseReport &r) { return r.certificate_gap; })
      .def_prop_ro("sigma2_interval",
                   [](const gpr::BorderedNoiseReport &r) { return r.interval; })
      .def_prop_ro(
          "floor_active",
          [](const gpr::BorderedNoiseReport &r) { return r.floor_active; })
      .def_prop_ro("certified", [](const gpr::BorderedNoiseReport &r) {
        return r.certified;
      });

  // --- RFF feature selection ---
  nb::class_<gpr::RFFFeatureSelection>(
      m, "RFFFeatureSelection",
      "Stored report from automatic random-feature selection.")
      .def_ro("accepted", &gpr::RFFFeatureSelection::accepted)
      .def_ro("deferred", &gpr::RFFFeatureSelection::deferred)
      .def_ro("features", &gpr::RFFFeatureSelection::features)
      .def_ro("start_features", &gpr::RFFFeatureSelection::start_features)
      .def_ro("limit_features", &gpr::RFFFeatureSelection::limit_features)
      .def_ro("fit_geometries", &gpr::RFFFeatureSelection::fit_geometries)
      .def_ro("holdout_geometries",
              &gpr::RFFFeatureSelection::holdout_geometries)
      .def_ro("full_geometries", &gpr::RFFFeatureSelection::full_geometries)
      .def_ro("cartesian_dimension",
              &gpr::RFFFeatureSelection::cartesian_dimension)
      .def_ro("joint_rows", &gpr::RFFFeatureSelection::joint_rows)
      .def_ro("force_tol_fraction",
              &gpr::RFFFeatureSelection::force_tol_fraction)
      .def_ro("force_convergence_tolerance",
              &gpr::RFFFeatureSelection::force_convergence_tolerance)
      .def_ro("energy_tolerance", &gpr::RFFFeatureSelection::energy_tolerance)
      .def_ro("force_tolerance", &gpr::RFFFeatureSelection::force_tolerance)
      .def_ro("energy_noise", &gpr::RFFFeatureSelection::energy_noise)
      .def_ro("gradient_noise", &gpr::RFFFeatureSelection::gradient_noise)
      .def_ro("max_energy_error", &gpr::RFFFeatureSelection::max_energy_error)
      .def_ro("max_force_error", &gpr::RFFFeatureSelection::max_force_error)
      .def_ro("max_energy_oracle_error",
              &gpr::RFFFeatureSelection::max_energy_oracle_error)
      .def_ro("max_force_oracle_error",
              &gpr::RFFFeatureSelection::max_force_oracle_error)
      .def_ro("exact_energy_oracle_error",
              &gpr::RFFFeatureSelection::exact_energy_oracle_error)
      .def_ro("exact_force_oracle_error",
              &gpr::RFFFeatureSelection::exact_force_oracle_error)
      .def_ro("exact_gram_bytes", &gpr::RFFFeatureSelection::exact_gram_bytes)
      .def_ro("memory_cap_bytes", &gpr::RFFFeatureSelection::memory_cap_bytes)
      .def_ro("full_gram_bytes", &gpr::RFFFeatureSelection::full_gram_bytes)
      .def_ro("status", &gpr::RFFFeatureSelection::status)
      .def_ro("detail", &gpr::RFFFeatureSelection::detail);

  nb::class_<gpr::ARDSearchResult>(m, "ARDSearchResult",
                                   "Result of ARD grid search.")
      .def_ro("best_lengthscales", &gpr::ARDSearchResult::best_lengthscales)
      .def_ro("best_noise", &gpr::ARDSearchResult::best_noise)
      .def_ro("best_likelihood", &gpr::ARDSearchResult::best_likelihood)
      .def_ro("best_prefactor", &gpr::ARDSearchResult::best_prefactor)
      .def_ro("total_evaluations", &gpr::ARDSearchResult::total_evaluations)
      .def("valid", &gpr::ARDSearchResult::valid,
           "Whether the search actually found a usable point.");

  m.def(
      "pair_distance_matrix",
      [](const gpr::Coord &left, const gpr::Coord &right,
         const gpr::AtomsConfiguration &config,
         const Eigen::VectorXd &lengthscales) {
        const Eigen::Index moving = config.atoms_mov.type.size();
        if (moving <= 0 || config.n_pt <= 0 || left.cols() != 3 * moving ||
            right.cols() != 3 * moving || !left.allFinite() ||
            !right.allFinite())
          throw std::invalid_argument(
              "coordinates must match an initialized atomic configuration");
        if ((lengthscales.size() != 1 && lengthscales.size() != config.n_pt) ||
            !lengthscales.allFinite() || (lengthscales.array() <= 0).any())
          throw std::invalid_argument(
              "lengthscales must be positive, scalar or one per pair type");
        gpr::FieldMatrixd scales = lengthscales.transpose();
        gpr::FieldMatrixd result;
        aux::Distance distance;
        nb::gil_scoped_release release;
        distance.dist_at(left, right, config, scales, result);
        return result;
      },
      "left"_a, "right"_a, "atoms_config"_a, "lengthscales"_a,
      "Return the production inverse-pair-distance matrix between coordinate "
      "rows. Initialize atoms_config with initialize_atoms_config first.");

  nb::class_<gpr::ARDGridSearch>(m, "ARDGridSearch",
                                 "Grid search over ARD lengthscales + noise.")
      .def(nb::init<int, int, int, double, double, double, double>(),
           "n_ls_per_dim"_a = 10, "n_noise"_a = 20, "n_refine"_a = 1,
           "log_ls_min"_a = -3.0, "log_ls_max"_a = 1.0,
           "log_noise_min"_a = -10.0, "log_noise_max"_a = 2.0)
      .def(
          "search",
          [](const gpr::ARDGridSearch &self, const Eigen::VectorXd &y,
             nb::object kernel_builder, int n_pairtypes) {
            gpr::KernelMatrixBuilder builder =
                [&kernel_builder](const std::vector<double> &lengthscales,
                                  double noise) {
                  nb::gil_scoped_acquire acquire;
                  return nb::cast<gpr::EigenMatrix>(
                      kernel_builder(lengthscales, noise));
                };
            nb::gil_scoped_release release;
            return self.searchGP(y, std::move(builder), n_pairtypes);
          },
          "targets"_a, "kernel_builder"_a, "n_pairtypes"_a,
          "Search for optimal (lengthscales, noise) using GP likelihood.");

  nb::class_<gpr::BMAPrediction>(
      m, "BMAPrediction", "Prediction result from Bayesian model averaging.")
      .def_ro("mean", &gpr::BMAPrediction::mean)
      .def_ro("variance", &gpr::BMAPrediction::variance)
      .def_ro("n_models", &gpr::BMAPrediction::n_models);

  nb::class_<gpr::BayesianModelAveraging>(
      m, "BayesianModelAveraging",
      "Bayesian model averaging over hyperparameter grid.")
      .def(nb::init<>())
      .def("set_grid", &gpr::BayesianModelAveraging::setGrid, "log_ls_min"_a,
           "log_ls_max"_a, "n_ls"_a, "log_noise_min"_a, "log_noise_max"_a,
           "n_noise"_a, "Configure the hyperparameter grid.")
      .def(
          "fit",
          [](gpr::BayesianModelAveraging &self, const Eigen::VectorXd &y,
             nb::object kernel_builder, bool use_tp, double tp_a, double tp_b) {
            gpr::BayesianModelAveraging::KernelBuilder builder =
                [&kernel_builder](double lengthscale, double noise) {
                  nb::gil_scoped_acquire acquire;
                  return nb::cast<std::tuple<gpr::EigenMatrix, gpr::EigenMatrix,
                                             Eigen::VectorXd>>(
                      kernel_builder(lengthscale, noise));
                };
            nb::gil_scoped_release release;
            self.fit(y, std::move(builder), use_tp, tp_a, tp_b);
          },
          "targets"_a, "kernel_builder"_a, "use_tp"_a = false, "tp_a"_a = 1e-20,
          "tp_b"_a = 1e-20,
          "Evaluate likelihoods on the grid and compute posterior weights.")
      .def(
          "predict",
          [](const gpr::BayesianModelAveraging &self, const Eigen::VectorXd &y,
             nb::object kernel_builder) {
            gpr::BayesianModelAveraging::KernelBuilder builder =
                [&kernel_builder](double lengthscale, double noise) {
                  nb::gil_scoped_acquire acquire;
                  return nb::cast<std::tuple<gpr::EigenMatrix, gpr::EigenMatrix,
                                             Eigen::VectorXd>>(
                      kernel_builder(lengthscale, noise));
                };
            nb::gil_scoped_release release;
            return self.predict(y, std::move(builder));
          },
          "targets"_a, "kernel_builder"_a,
          "BMA-averaged prediction at test points.")
      .def("total_models", &gpr::BayesianModelAveraging::totalModels,
           "Number of models with a stored posterior weight.")
      .def("weights", &gpr::BayesianModelAveraging::getWeights,
           nb::rv_policy::copy,
           "Access posterior weights (for testing parallel correctness).");

  // --- GaussianProcessRegression ---
  // --- Posterior derivatives and harmonic prefactors ---
  nb::enum_<posterior::EnergyUnit>(
      m, "EnergyUnit", nb::is_arithmetic(),
      "Energy unit tag of a model's training data. A tag, never a "
      "conversion: results stay in native units.")
      .value("NATIVE", posterior::EnergyUnit::Native)
      .value("EV", posterior::EnergyUnit::Ev)
      .value("HARTREE", posterior::EnergyUnit::Hartree)
      .value("KCAL_PER_MOL", posterior::EnergyUnit::KcalPerMol)
      .value("KJ_PER_MOL", posterior::EnergyUnit::KjPerMol);

  nb::enum_<posterior::LengthUnit>(
      m, "LengthUnit", nb::is_arithmetic(),
      "Length unit tag of a model's training data (no conversion).")
      .value("NATIVE", posterior::LengthUnit::Native)
      .value("ANGSTROM", posterior::LengthUnit::Angstrom)
      .value("BOHR", posterior::LengthUnit::Bohr)
      .value("NANOMETER", posterior::LengthUnit::Nanometer);

  nb::enum_<posterior::DerivativeStatus>(
      m, "DerivativeStatus", "Outcome of a posterior-derivative call.")
      .value("OK", posterior::DerivativeStatus::Ok)
      .value("INVALID_ARGUMENT", posterior::DerivativeStatus::InvalidArgument)
      .value("NOT_TRAINED", posterior::DerivativeStatus::NotTrained)
      .value("UNSUPPORTED", posterior::DerivativeStatus::Unsupported)
      .value("OUT_OF_SUPPORT", posterior::DerivativeStatus::OutOfSupport);

  nb::class_<posterior::DerivativeOptions>(
      m, "DerivativeOptions",
      "Options of the batched posterior-derivative primitives "
      "(gpr_derivative_options_t).")
      .def(nb::init<>())
      .def_prop_ro(
          "struct_size",
          [](const posterior::DerivativeOptions &) {
            return sizeof(gpr_derivative_options_t);
          },
          "sizeof(gpr_derivative_options_t) of the C API.")
      .def_rw("energy_unit", &posterior::DerivativeOptions::energy_unit)
      .def_rw("length_unit", &posterior::DerivativeOptions::length_unit)
      .def_rw("project_rigid", &posterior::DerivativeOptions::project_rigid,
              "Project rigid translations and rotations out of Hessians.")
      .def_rw("max_energy_std", &posterior::DerivativeOptions::max_energy_std,
              "Fail closed (OutOfSupportError) when a point's posterior "
              "energy std exceeds this; <= 0 disables the check.")
      .def_rw("variance_step", &posterior::DerivativeOptions::variance_step,
              "Stencil step of the Hessian covariance; <= 0 means 1e-3.");

  nb::class_<posterior::DerivativeReport>(
      m, "DerivativeReport",
      "Report of a posterior-derivative call (gpr_derivative_report_t). "
      "Variances are probabilistic estimates, never certificates.")
      .def_prop_ro("struct_size",
                   [](const posterior::DerivativeReport &) {
                     return sizeof(gpr_derivative_report_t);
                   })
      .def_ro("status", &posterior::DerivativeReport::status)
      .def_ro("message", &posterior::DerivativeReport::message)
      .def_ro("energy_unit", &posterior::DerivativeReport::energy_unit)
      .def_ro("length_unit", &posterior::DerivativeReport::length_unit)
      .def_ro("n_points", &posterior::DerivativeReport::n_points)
      .def_ro("projected", &posterior::DerivativeReport::projected)
      .def_ro("max_energy_std", &posterior::DerivativeReport::max_energy_std)
      .def_ro("max_energy_std_point",
              &posterior::DerivativeReport::max_energy_std_point)
      .def_ro("max_translation_residual",
              &posterior::DerivativeReport::max_translation_residual)
      .def_ro("max_rotation_residual",
              &posterior::DerivativeReport::max_rotation_residual)
      .def_ro("factor_appended", &posterior::DerivativeReport::factor_appended)
      .def("ok", &posterior::DerivativeReport::ok,
           "True when the call succeeded.");

  nb::enum_<htst::Mode>(m, "HtstMode", nb::is_arithmetic(),
                        "How an HTST half obtains its Hessian.")
      .value("REFINED", htst::Mode::Refined)
      .value("MEASURED", htst::Mode::Measured)
      .value("SURROGATE", htst::Mode::Surrogate);

  nb::enum_<htst::Kind>(m, "HtstKind", nb::is_arithmetic(),
                        "Stationary point of a half (ABI 1.20).")
      .value("MINIMUM", htst::Kind::Minimum)
      .value("SADDLE", htst::Kind::Saddle);

  nb::enum_<htst::Status>(m, "HtstStatus", nb::is_arithmetic(),
                          "Outcome of a half (ABI 1.20).")
      .value("OK", htst::Status::Ok)
      .value("NOT_CONVERGED", htst::Status::NotConverged)
      .value("WRONG_INDEX", htst::Status::WrongIndex)
      .value("UNAVAILABLE", htst::Status::Unavailable);

  nb::enum_<htst::Source>(m, "HtstSource", nb::is_arithmetic(),
                          "Where a half's Hessian came from (ABI 1.20).")
      .value("REFINED", htst::Source::Refined)
      .value("MEASURED", htst::Source::Measured)
      .value("STENCIL", htst::Source::Stencil)
      .value("SURROGATE", htst::Source::Surrogate)
      .value("CONDITIONED", htst::Source::Conditioned);

  nb::enum_<HtstPoint>(m, "HtstPoint", nb::is_arithmetic(),
                       "Which stationary point of a search a half belongs to.")
      .value("REACTANT", HtstPoint::Reactant)
      .value("TRANSITION", HtstPoint::Transition)
      .value("PRODUCT", HtstPoint::Product);

  nb::class_<HtstOptions>(m, "HtstOptions",
                          "Harmonic prefactor options (gpr_htst_options_t).")
      .def(nb::init<>())
      .def_prop_ro(
          "struct_size",
          [](const HtstOptions &) { return sizeof(gpr_htst_options_t); })
      .def_rw("enabled", &HtstOptions::enabled,
              "1 opts searches in through request_prefactor. Searches stay off "
              "until that call.")
      .def_rw("mode", &HtstOptions::mode)
      .def_rw("project_translation", &HtstOptions::project_translation)
      .def_rw("project_rotation", &HtstOptions::project_rotation)
      .def_rw("max_measured", &HtstOptions::max_measured,
              "Refined directions at most; 0 means all.")
      .def_rw("omega_scale", &HtstOptions::omega_scale,
              "Frequency scale; HTST_OMEGA_EV_ANGSTROM_AMU gives Hz for "
              "eV, Angstrom and amu.")
      .def_rw("tolerance", &HtstOptions::tolerance)
      .def_rw("fd_step", &HtstOptions::fd_step)
      .def_rw("variance_step", &HtstOptions::variance_step);

  nb::class_<htst::Half>(m, "HtstHalf",
                         "One side of ln nu = ln_sum(minimum) - "
                         "ln_sum(saddle) (gpr_htst_half_t).")
      .def_prop_ro("struct_size",
                   [](const htst::Half &) { return sizeof(gpr_htst_half_t); })
      .def_ro("status", &htst::Half::status)
      .def_ro("kind", &htst::Half::kind)
      .def_ro("source", &htst::Half::source)
      .def_ro("n_coords", &htst::Half::n_coords)
      .def_ro("n_projected", &htst::Half::n_projected)
      .def_ro("n_modes", &htst::Half::n_modes)
      .def_ro("n_negative", &htst::Half::n_negative)
      .def_ro("oracle_calls", &htst::Half::oracle_calls)
      .def_ro("n_measured", &htst::Half::n_measured)
      .def_ro("converged", &htst::Half::converged)
      .def_ro("ln_sum", &htst::Half::ln_sum)
      .def_ro("ln_sum_std", &htst::Half::ln_sum_std,
              "Root-sum-square over the positive modes with a component "
              "outside the measured directions of sqrt(var_i) / (2 "
              "lambda_i), the standard deviation of ln nu_i from the "
              "mode's diagonal curvature variance. No covariance between "
              "modes.")
      .def_ro("imaginary_frequency", &htst::Half::imaginary_frequency)
      .def_ro("omega_scale", &htst::Half::omega_scale,
              "HtstOptions.omega_scale of ln_sum and the frequencies.")
      .def_ro("frequencies", &htst::Half::frequencies,
              "Signed mode frequencies (negative: imaginary), padded with "
              "zeros to n_coords.")
      .def_ro("measured", &htst::Half::measured,
              "1 for each mode, in the order of frequencies, whose direction "
              "the oracle measured; padded with zeros to n_coords.")
      .def_ro("message", &htst::Half::message,
              "Failure reason when status is UNAVAILABLE, or empty.");

  m.attr("HTST_OMEGA_EV_ANGSTROM_AMU") = htst::evAngstromAmuOmega();

  nb::class_<gpr::GaussianProcessRegression>(
      m, "GaussianProcessRegression",
      "Gaussian Process Regression model for joint energy/force prediction.\n\n"
      "Workflow: construct, initialize() with params + atoms config,\n"
      "set_hyperparameters() with observations, optimize(), then\n"
      "calculate_potential() / calculate_variance() on new points.")
      .def(nb::init<>())
      .def(
          "initialize",
          [](gpr::GaussianProcessRegression &self, nb::dict params,
             const gpr::AtomsConfiguration &conf) {
            auto p = make_input_parameters(params);
            self.initialize(p, conf);
          },
          "parameters"_a, "atoms_config"_a,
          "Initialize the GP model with parameters and atomic configuration.")
      .def("set_hyperparameters",
           &gpr::GaussianProcessRegression::setHyperparameters,
           "observations"_a, "atoms_config"_a, "update_sexpat"_a = true,
           "update_const"_a = true, "update_prior"_a = true,
           "Set hyperparameters from observations and atomic configuration.")
      .def(
          "optimize",
          [](gpr::GaussianProcessRegression &self,
             const gpr::Observation &obs) {
            nb::gil_scoped_release release;
            self.optimize(obs);
          },
          "observations"_a,
          "Optimize hyperparameters. Releases the GIL during computation.")
      .def(
          "train_marginal_likelihood",
          [](gpr::GaussianProcessRegression &self,
             const gpr::Observation &observations) {
            const auto &atoms_config = self.getAtomsConfig();
            const Eigen::Index n_coords =
                3 * atoms_config.atoms_mov.type.size();
            if (!self.initialized() || n_coords <= 0 ||
                observations.R.rows() <= 0 ||
                observations.R.cols() != n_coords ||
                observations.E.rows() != observations.R.rows() ||
                observations.E.cols() != 1 ||
                observations.G.rows() != observations.R.rows() ||
                observations.G.cols() != observations.R.cols() ||
                !observations.R.allFinite() || !observations.E.allFinite() ||
                !observations.G.allFinite()) {
              raise_gpridge(
                  "InvalidArgumentError",
                  "observations must be finite matched R/E/G rows for an "
                  "initialized model");
            }
            gpr::GaussianProcessRegression::MarginalLikelihoodReport report;
            {
              nb::gil_scoped_release release;
              self.setHyperparameters(observations, atoms_config);
              report = self.optimizeMarginalLikelihood(observations);
            }
            if (!std::isfinite(report.objective))
              raise_gpridge(
                  "InvalidArgumentError",
                  "marginal-likelihood fit did not return a finite objective");
            const auto &ls = report.length_scales;
            std::vector<double> lengthscales(
                static_cast<std::size_t>(ls.size()));
            for (Eigen::Index i = 0; i < ls.size(); ++i)
              lengthscales[static_cast<std::size_t>(i)] = ls(i);
            nb::dict out;
            out["objective"] = report.objective;
            out["log_determinant"] = report.log_determinant;
            out["quadratic"] = report.quadratic;
            out["signal_variance"] = report.signal_variance;
            out["noise_variance"] = report.noise_variance;
            out["n_lengthscales"] = static_cast<int>(ls.size());
            out["optimizer_iterations"] = report.iterations;
            out["lengthscales"] = lengthscales;
            return out;
          },
          "observations"_a,
          "Fit by prior-free Gaussian marginal likelihood and return the fit "
          "report plus fitted length scales.")
      .def(
          "append_fixed",
          [](gpr::GaussianProcessRegression &self,
             const gpr::Observation &observations,
             const gpr::Observation &new_observations) {
            if (self.getAlpha().size() <= 0)
              raise_gpridge("NotTrainedError",
                            "model not trained; call optimize() first");
            if (observations.R.rows() != self.fullFitObservationCount() ||
                observations.R.cols() != self.fullFitCoordinateCount() ||
                observations.E.rows() != observations.R.rows() ||
                observations.E.cols() != 1 ||
                observations.G.rows() != observations.R.rows() ||
                observations.G.cols() != observations.R.cols()) {
              raise_gpridge(
                  "InvalidArgumentError",
                  "observations shape or count does not match the fitted "
                  "training data");
            }
            if (new_observations.R.rows() <= 0 ||
                new_observations.R.cols() <= 0 ||
                new_observations.R.cols() != observations.R.cols() ||
                new_observations.E.rows() != new_observations.R.rows() ||
                new_observations.G.rows() != new_observations.R.rows() ||
                new_observations.G.cols() != new_observations.R.cols()) {
              raise_gpridge(
                  "InvalidArgumentError",
                  "new_observations shape mismatch with training data");
            }
            gpr::Observation combined = observations;
            combined.append(new_observations);
            bool ok = false;
            {
              nb::gil_scoped_release release;
              ok = self.appendFixedHyperparameters(combined);
            }
            if (!ok)
              raise_gpridge(
                  "UnsupportedError",
                  "append_fixed failed to extend the active posterior");
            return combined;
          },
          "observations"_a, "new_observations"_a,
          "Append new rows at fixed hyperparameters via a Cholesky block "
          "update and return the combined observation set.")
      .def(
          "calibrate_forces",
          [](gpr::GaussianProcessRegression &self,
             const gpr::Observation &held_out, double nominal_probability) {
            if (!fittedPosteriorCanPredict(self))
              raise_gpridge("NotTrainedError",
                            "model not trained; call optimize() first");
            if (held_out.R.rows() <= 0 || held_out.R.cols() <= 0 ||
                held_out.G.rows() != held_out.R.rows() ||
                held_out.G.cols() != held_out.R.cols()) {
              raise_gpridge("InvalidArgumentError",
                            "held_out must contain non-empty matched R/G rows");
            }
            gpr::GaussianProcessRegression::ForceCalibrationReport report;
            {
              nb::gil_scoped_release release;
              report =
                  self.calibrateHeldOutForces(held_out, nominal_probability);
            }
            nb::dict out;
            out["components"] = report.components;
            out["nominal_probability"] = report.nominal_probability;
            out["empirical_coverage"] = report.empirical_coverage;
            out["calibrated_coverage"] = report.calibrated_coverage;
            out["posterior_variance_scale"] = report.posterior_variance_scale;
            out["calibration_scale"] = report.calibration_scale;
            out["mean_standardized_residual"] =
                report.mean_standardized_residual;
            out["rms_standardized_residual"] = report.rms_standardized_residual;
            out["mean_log_predictive_density"] =
                report.mean_log_predictive_density;
            return out;
          },
          "held_out"_a, "nominal_probability"_a,
          "Evaluate held-out force residual calibration.")
      .def(
          "calibrate_loo",
          [](const gpr::GaussianProcessRegression &self,
             double nominal_probability) {
            if (self.getAlpha().size() <= 0)
              raise_gpridge("NotTrainedError",
                            "model not trained; call optimize() first");
            gpr::GaussianProcessRegression::LeaveOneOutCalibrationReport report;
            {
              nb::gil_scoped_release release;
              report = self.calibrateLeaveOneOut(nominal_probability);
            }
            nb::dict out;
            out["components"] = report.components;
            out["nominal_probability"] = report.nominal_probability;
            out["empirical_coverage"] = report.empirical_coverage;
            out["calibrated_coverage"] = report.calibrated_coverage;
            out["posterior_variance_scale"] = 1.0;
            out["calibration_scale"] = report.calibration_scale;
            out["mean_standardized_residual"] =
                report.mean_standardized_residual;
            out["rms_standardized_residual"] = report.rms_standardized_residual;
            out["mean_log_predictive_density"] =
                report.mean_log_predictive_density;
            return out;
          },
          "nominal_probability"_a,
          "Evaluate closed-form leave-one-out calibration on fitted channels.")
      // Dispatched, not the raw predictors. The trained model works in
      // standardized targets, and only the dispatched entries apply
      // E = y_scale*E~ + y_mean on the way out; binding the raw ones here
      // handed Python energies in units of the training-set standard
      // deviation, which no caller can want and none could detect without
      // knowing the transform existed. Measured on a three-point harmonic
      // fit: self-prediction came back -1.154 for a training energy of 0,
      // which is exactly (E - mean)/std.
      .def(
          "calculate_potential",
          [](gpr::GaussianProcessRegression &self,
             gpr::Observation &observation) {
            self.calculatePotentialDispatched(observation);
            present_energy_column(observation);
          },
          "observation"_a,
          "Predict energy and gradient in physical units for the given "
          "observation (in-place). Energies are left with shape "
          "(n_queries, 1).")
      .def(
          "calculate_variance",
          [](gpr::GaussianProcessRegression &self,
             gpr::Observation &observation) {
            self.calculateVarianceDispatched(observation);
            present_energy_column(observation);
          },
          "observation"_a,
          "Predict variance in physical units for the given observation "
          "(in-place). Energy variances are left with shape (n_queries, 1).")
      .def(
          "_predict_mean_observation",
          [](gpr::GaussianProcessRegression &self,
             gpr::Observation &observation) {
            self.calculatePotentialDispatched(observation);
            present_energy_column(observation);
          },
          "observation"_a,
          "Internal Python hook: predict mean through the configured "
          "posterior path, mutating the supplied Observation in-place. "
          "Energies are left with shape (n_queries, 1).")
      .def(
          "_predict_variance_observation",
          [](gpr::GaussianProcessRegression &self,
             gpr::Observation &observation) {
            self.calculateVarianceDispatched(observation);
            present_energy_column(observation);
          },
          "observation"_a,
          "Internal Python hook: predict variance through the configured "
          "posterior path, mutating the supplied Observation in-place. "
          "Energy variances are left with shape (n_queries, 1).")
      .def(
          "update",
          [](gpr::GaussianProcessRegression &self,
             const gpr::Observation &observations,
             const gpr::Observation &new_observations,
             const gpr::AtomsConfiguration &atoms_config) {
            if (self.getAlpha().size() <= 0)
              raise_gpridge("NotTrainedError",
                            "model not trained; call optimize() first");
            if (new_observations.R.rows() <= 0 ||
                new_observations.R.cols() <= 0 ||
                new_observations.R.cols() != observations.R.cols() ||
                new_observations.E.rows() != new_observations.R.rows() ||
                new_observations.G.rows() != new_observations.R.rows() ||
                new_observations.G.cols() != new_observations.R.cols()) {
              raise_gpridge(
                  "InvalidArgumentError",
                  "new_observations shape mismatch with training data");
            }
            gpr::Observation combined = observations;
            combined.append(new_observations);
            {
              nb::gil_scoped_release release;
              self.setHyperparameters(combined, atoms_config);
              self.optimize(combined);
            }
            return combined;
          },
          "observations"_a, "new_observations"_a, "atoms_config"_a,
          "Append new observations to a copy of observations and retrain.")
      .def(
          "predict",
          [](gpr::GaussianProcessRegression &self,
             const gpr::EigenMatrix &positions) {
            if (!fittedPosteriorCanPredict(self))
              raise_gpridge("NotTrainedError",
                            "model not trained; call optimize() first");
            if (positions.rows() <= 0 || positions.cols() <= 0)
              raise_gpridge("InvalidArgumentError",
                            "positions must be non-empty");
            gpr::Observation query;
            query.R = positions;
            query.E = gpr::FieldMatrixd::Zero(positions.rows(), 1);
            query.G =
                gpr::FieldMatrixd::Zero(positions.rows(), positions.cols());
            self.calculatePotentialDispatched(query);
            return nb::make_tuple(energy_column(query.E), query.G);
          },
          "positions"_a,
          "Predict energy and gradient arrays for row-major coordinates. "
          "Energy has shape (n_queries, 1).")
      .def(
          "predict_variance",
          [](gpr::GaussianProcessRegression &self,
             const gpr::EigenMatrix &positions) {
            if (!fittedPosteriorCanPredict(self))
              raise_gpridge("NotTrainedError",
                            "model not trained; call optimize() first");
            if (positions.rows() <= 0 || positions.cols() <= 0)
              raise_gpridge("InvalidArgumentError",
                            "positions must be non-empty");
            gpr::Observation query;
            query.R = positions;
            query.E = gpr::FieldMatrixd::Zero(positions.rows(), 1);
            query.G =
                gpr::FieldMatrixd::Zero(positions.rows(), positions.cols());
            self.calculateVarianceDispatched(query);
            return nb::make_tuple(energy_column(query.E), query.G);
          },
          "positions"_a,
          "Predict energy and gradient variance arrays for row-major "
          "coordinates. Energy variance has shape (n_queries, 1).")
      .def(
          "predict_full",
          [](gpr::GaussianProcessRegression &self,
             const gpr::EigenMatrix &positions) {
            if (!fittedPosteriorCanPredict(self))
              raise_gpridge("NotTrainedError",
                            "model not trained; call optimize() first");
            if (positions.rows() <= 0 || positions.cols() <= 0)
              raise_gpridge("InvalidArgumentError",
                            "positions must be non-empty");
            gpr::Observation query;
            query.R = positions;
            query.E = gpr::FieldMatrixd::Zero(positions.rows(), 1);
            query.G =
                gpr::FieldMatrixd::Zero(positions.rows(), positions.cols());
            self.calculatePotentialDispatched(query);
            gpr::Observation vquery;
            vquery.R = positions;
            vquery.E = gpr::FieldMatrixd::Zero(positions.rows(), 1);
            vquery.G =
                gpr::FieldMatrixd::Zero(positions.rows(), positions.cols());
            self.calculateVarianceDispatched(vquery);
            return nb::make_tuple(energy_column(query.E), query.G,
                                  energy_column(vquery.E), vquery.G);
          },
          "positions"_a,
          "Predict energy, gradient, and their variances in one call. "
          "Energies and energy variances have shape (n_queries, 1).")
      .def(
          "predict_batch",
          [](gpr::GaussianProcessRegression &self,
             const gpr::EigenMatrix &positions, bool with_variance) {
            if (!fittedPosteriorCanPredict(self))
              raise_gpridge("NotTrainedError",
                            "model not trained; call optimize() first");
            const Eigen::Index n_queries = positions.rows();
            const Eigen::Index n_coords = positions.cols();
            if (n_queries <= 0 || n_coords <= 0)
              raise_gpridge(
                  "InvalidArgumentError",
                  "positions must have positive shape (n_queries, n_coords)");
            gpr::Observation stacked;
            stacked.R = positions;
            self.calculatePotentialDispatched(stacked);
            if (stacked.E.cols() != n_queries ||
                stacked.G.rows() != n_queries || stacked.G.cols() != n_coords) {
              raise_gpridge("InvalidArgumentError",
                            "batch predict shape mismatch");
            }
            Eigen::VectorXd e_out(n_queries);
            for (Eigen::Index q = 0; q < n_queries; ++q)
              e_out(q) = stacked.E(0, q);
            gpr::EigenMatrix g_out = stacked.G;
            if (!with_variance) {
              return nb::make_tuple(std::move(e_out), std::move(g_out),
                                    nb::none(), nb::none());
            }
            Eigen::VectorXd ve_out(n_queries);
            gpr::EigenMatrix vg_out(n_queries, n_coords);
            for (Eigen::Index q = 0; q < n_queries; ++q) {
              gpr::Observation vq;
              vq.R = positions.row(q);
              self.calculateVarianceDispatched(vq);
              ve_out(q) = vq.E(0, 0);
              vg_out.row(q) = vq.G.row(0);
            }
            return nb::make_tuple(std::move(e_out), std::move(g_out),
                                  std::move(ve_out), std::move(vg_out));
          },
          "positions"_a, "with_variance"_a = true,
          "Batch predict energies, gradients, and optional variances for "
          "positions shaped (n_queries, n_coords).")
      .def_prop_ro("failed_optimizer",
                   &gpr::GaussianProcessRegression::failedOptim,
                   "True if the hyperparameter optimizer failed to converge.")
      .def("get_num_potential_calls",
           &gpr::GaussianProcessRegression::getNumberOfPotentialCalls,
           "Return the number of potential evaluations during optimization.")
      // ---- Layered chain setters (mirror of gprd/gprn CLI) -------
      .def("set_uncertainty_mode",
           &gpr::GaussianProcessRegression::setUncertaintyMode, "mode"_a,
           "Select MAP / BMA / LAPLACE / LAPLACE_SLICE / EB / SVGD as the "
           "posterior estimator.")
      .def("set_use_alpha_k_predict_mean",
           &gpr::GaussianProcessRegression::setUseAlphaKPredictMean,
           "enabled"_a,
           "Enable the alpha-K contraction for MAP mean prediction.")
      .def("get_use_alpha_k_predict_mean",
           &gpr::GaussianProcessRegression::getUseAlphaKPredictMean,
           "Return whether the alpha-K MAP mean contraction is enabled.")
      .def("set_use_alpha_k_laplace_mean",
           &gpr::GaussianProcessRegression::setUseAlphaKLaplaceMean,
           "enabled"_a,
           "Enable the alpha-K contraction for Laplace-mixture mean "
           "prediction.")
      .def("get_use_alpha_k_laplace_mean",
           &gpr::GaussianProcessRegression::getUseAlphaKLaplaceMean,
           "Return whether the alpha-K Laplace-mixture mean contraction is "
           "enabled.")
      .def("set_laplace_skip_scg_threshold",
           &gpr::GaussianProcessRegression::setLaplaceSkipScgThreshold,
           "threshold"_a,
           "Set the Laplace shift threshold that skips hyperparameter SCG.")
      .def("get_laplace_skip_scg_threshold",
           &gpr::GaussianProcessRegression::getLaplaceSkipScgThreshold,
           "Return the Laplace shift threshold for skipping SCG.")
      .def("set_objective_stationarity_skip_auto",
           &gpr::GaussianProcessRegression::setObjectiveStationaritySkipAuto,
           "enabled"_a,
           "Use the optimizer step tolerance as the stationarity-skip "
           "threshold.")
      .def("get_objective_stationarity_skip_auto",
           &gpr::GaussianProcessRegression::getObjectiveStationaritySkipAuto,
           "Return whether the automatic stationarity-skip threshold is "
           "enabled.")
      .def("set_use_training_geometry_handle",
           &gpr::GaussianProcessRegression::setUseTrainingGeometryHandle,
           "enabled"_a,
           "Route hyperparameter objective calls through the cached training "
           "geometry handle.")
      .def("get_use_training_geometry_handle",
           &gpr::GaussianProcessRegression::getUseTrainingGeometryHandle,
           "Return whether cached training geometry is enabled.")
      .def("set_profile_predict_mean",
           &gpr::GaussianProcessRegression::setProfilePredictMean, "enabled"_a,
           "Enable predict-mean timing accumulation.")
      .def("get_profile_predict_mean",
           &gpr::GaussianProcessRegression::getProfilePredictMean,
           "Return whether predict-mean timing is enabled.")
      .def("set_profile_energy_split",
           &gpr::GaussianProcessRegression::setProfileEnergySplit, "enabled"_a,
           "Enable energy timing split output.")
      .def("get_profile_energy_split",
           &gpr::GaussianProcessRegression::getProfileEnergySplit,
           "Return whether energy timing splits are enabled.")
      .def("set_profile_gradient_split",
           &gpr::GaussianProcessRegression::setProfileGradientSplit,
           "enabled"_a, "Enable gradient timing split output.")
      .def("get_profile_gradient_split",
           &gpr::GaussianProcessRegression::getProfileGradientSplit,
           "Return whether gradient timing splits are enabled.")
      .def("set_log_training_geometry",
           &gpr::GaussianProcessRegression::setLogTrainingGeometry, "enabled"_a,
           "Enable training geometry diagnostic logging.")
      .def("get_log_training_geometry",
           &gpr::GaussianProcessRegression::getLogTrainingGeometry,
           "Return whether training geometry diagnostic logging is enabled.")
      .def("set_log_rank_block_cholesky",
           &gpr::GaussianProcessRegression::setLogRankBlockCholesky,
           "enabled"_a,
           "Deprecated compatibility setter. True emits a warning and is "
           "ignored.")
      .def("get_log_rank_block_cholesky",
           &gpr::GaussianProcessRegression::getLogRankBlockCholesky,
           "Deprecated compatibility getter; always returns false.")
      .def("set_scalapack_block_size",
           &gpr::GaussianProcessRegression::setScalapackBlockSize,
           "block_size"_a, "Set the requested ScaLAPACK block size.")
      .def("get_scalapack_block_size",
           &gpr::GaussianProcessRegression::getScalapackBlockSize,
           "Return the requested ScaLAPACK block size.")
      .def("set_scalapack_nprow",
           &gpr::GaussianProcessRegression::setScalapackNprow, "nprow"_a,
           "Set the requested ScaLAPACK process-grid row count.")
      .def("get_scalapack_nprow",
           &gpr::GaussianProcessRegression::getScalapackNprow,
           "Return the requested ScaLAPACK process-grid row count.")
      .def("set_cutlass_plugin_path",
           &gpr::GaussianProcessRegression::setCutlassPluginPath, "path"_a,
           "Set the CUTLASS GEMM plugin path.")
      .def("get_cutlass_plugin_path",
           &gpr::GaussianProcessRegression::getCutlassPluginPath,
           "Return the CUTLASS GEMM plugin path.")
      .def("set_hyperparameter_objective_mode",
           &gpr::GaussianProcessRegression::setHyperparameterObjectiveMode,
           "mode"_a, "Objective the hyperparameters are fitted on.")
      .def("get_hyperparameter_objective_mode",
           &gpr::GaussianProcessRegression::getHyperparameterObjectiveMode,
           "The objective the hyperparameters are fitted on.")
      .def("set_model_profile",
           &gpr::GaussianProcessRegression::setModelProfile, "profile"_a,
           "Apply a kernel/prior profile (chemgp, gprd_zbl, extended).")
      .def("set_use_zbl_prior_mean",
           &gpr::GaussianProcessRegression::setUseZBLPriorMean, "use"_a,
           "Subtract the ZBL repulsive prior mean from the targets.")
      .def("set_use_ff_prior_mean",
           &gpr::GaussianProcessRegression::setUseFFPriorMean, "use"_a,
           "Subtract the Teng Morse force-field prior mean from the targets.")
      .def("get_use_ff_prior_mean",
           &gpr::GaussianProcessRegression::getUseFFPriorMean,
           "Whether the Teng/Bao first-level Morse force-field prior mean is "
           "enabled.")
      .def(
          "refresh_full_data_posterior_if_objective_stationary",
          [](gpr::GaussianProcessRegression &gp, const gpr::Observation &obs) {
            double shift = std::numeric_limits<double>::quiet_NaN();
            const bool held =
                gp.refreshFullDataPosteriorIfObjectiveStationary(obs, &shift);
            return std::make_pair(held, shift);
          },
          "observations"_a,
          "Stationarity check of the fitted objective on new data; returns "
          "(held_or_stepped, shift_norm).")
      .def(
          "set_optimize_noise",
          [](gpr::GaussianProcessRegression &gp, bool enabled) {
            gp.getLikGaussian().setOptimizeSigma2(enabled);
          },
          "enabled"_a,
          "Let the optimizer move the likelihood noise variance (NLML only).")
      .def(
          "get_noise_sigma2",
          [](const gpr::GaussianProcessRegression &gp) {
            return gp.getLikGaussian().getSigma2();
          },
          "Fitted likelihood noise variance.")
      .def(
          "set_noise_sigma2",
          [](gpr::GaussianProcessRegression &gp, double sigma2) {
            gp.getLikGaussian().setSigma2(sigma2);
          },
          "sigma2"_a, "Set sigma2 value.")
      .def(
          "set_magn_sigma2",
          [](gpr::GaussianProcessRegression &gp, double magn_sigma2) {
            gp.getSexpAtCovarianceFunction().setMagnSigma2(magn_sigma2);
          },
          "magn_sigma2"_a, "Seed the Sexpat signal variance.")
      .def(
          "get_magn_sigma2",
          [](const gpr::GaussianProcessRegression &gp) {
            return gp.getSexpAtCovarianceFunction().getMagnSigma2();
          },
          "Fitted signal variance of the Sexpat kernel.")
      .def("set_use_ls_prior", &gpr::GaussianProcessRegression::setUseLsPrior,
           "use"_a, "Karvonen length-scale prior on the fit (gprn --ls-prior).")
      .def(
          "set_length_scales",
          [](gpr::GaussianProcessRegression &gp,
             const std::vector<double> &ls) {
            auto &ref = gp.getSexpAtCovarianceFunction().getLengthScaleRef();
            if (static_cast<Eigen::Index>(ls.size()) != ref.size())
              throw std::invalid_argument("length scale count mismatch");
            for (Eigen::Index i = 0; i < ref.size(); ++i)
              ref(i) = ls[static_cast<std::size_t>(i)];
          },
          "length_scales"_a, "Set the Sexpat length scales, one per pair type.")
      .def(
          "get_length_scales",
          [](const gpr::GaussianProcessRegression &gp) {
            const auto &ls =
                gp.getSexpAtCovarianceFunction().getLengthScaleRef();
            std::vector<double> out(static_cast<std::size_t>(ls.size()));
            for (Eigen::Index i = 0; i < ls.size(); ++i)
              out[static_cast<std::size_t>(i)] = ls(i);
            return out;
          },
          "Fitted Sexpat length scales, one per pair type.")
      .def("get_jitter", &gpr::GaussianProcessRegression::getJitterSigma2,
           "Configured numerical diagonal jitter variance. This is the value "
           "stored on the model: the constructor default until initialize() "
           "copies parameters['jitter_sigma2'].")
      .def(
          "get_alpha",
          [](const gpr::GaussianProcessRegression &gp) {
            const Eigen::VectorXd &alpha = gp.getAlpha();
            if (alpha.size() <= 0) {
              raise_gpridge(
                  "NotTrainedError",
                  "posterior weights are unavailable until the model has "
                  "been trained");
            }
            // Return by value so nanobind owns a copy. A direct binding of
            // getAlpha() would alias the model's posterior vector.
            return Eigen::VectorXd(alpha);
          },
          nb::rv_policy::copy,
          "Copy of the posterior mean weights, length n_obs * (1 + n_coords). "
          "The array owns its memory. Writing it does not change the model, "
          "and deleting the model does not invalidate the array. Raises "
          "ValueError when the weight vector is empty.")
      .def("set_hssvd_backend",
           &gpr::GaussianProcessRegression::setHssvdBackend, "enabled"_a,
           "Enable the HS-SVD stable-basis solver backend.")
      .def("get_hssvd_backend",
           &gpr::GaussianProcessRegression::getHssvdBackend,
           "Return whether the HS-SVD stable-basis backend is enabled.")
      .def(
          "set_rigid_null_deflation",
          [](gpr::GaussianProcessRegression &gp, bool enabled) {
            try {
              gp.setRigidNullDeflation(enabled);
            } catch (const std::invalid_argument &e) {
              raise_gpridge("InvalidArgumentError", e.what());
            }
          },
          "enabled"_a,
          "Enable or disable rigid-motion nullspace deflation on training "
          "factorizations.")
      .def("rigid_null_deflation_enabled",
           &gpr::GaussianProcessRegression::rigidNullDeflationEnabled,
           "Return whether rigid-motion nullspace deflation is enabled.")
      .def(
          "set_prior_mean_potential",
          [](gpr::GaussianProcessRegression &gp, const std::string &spec) {
            try {
              gp.setPriorMeanPotential(spec);
            } catch (const std::invalid_argument &e) {
              raise_gpridge("InvalidArgumentError", e.what());
            }
          },
          "spec"_a,
          "Rgpot potential used as the residual prior mean. Empty clears it. "
          "Combining it with the ZBL or Morse prior mean raises "
          "InvalidArgumentError and leaves the previous mean in place.")
      .def(
          "set_fit_rows",
          [](gpr::GaussianProcessRegression &gp, int rows) {
            if (rows < 0) {
              raise_gpridge("InvalidArgumentError",
                            "fit rows must be 0 (every observation) or "
                            "positive");
            }
            gp.setOptimizationSubsetHistory(rows);
          },
          "rows"_a,
          "Set how many training observations the hyperparameter fit uses at "
          "most. 0 fits on every one, and the fit is then independent of "
          "their order. The posterior always uses every observation.")
      .def(
          "get_fit_rows",
          [](const gpr::GaussianProcessRegression &gp) {
            const int rows = gp.getOptimizationSubsetHistory();
            return rows == std::numeric_limits<int>::max() ? 0 : rows;
          },
          "Number of training observations the next hyperparameter fit uses "
          "at most, 0 for every one.")
      .def("set_disable_output_normalization",
           &gpr::GaussianProcessRegression::setDisableOutputNormalization,
           "enabled"_a,
           "Disable output target normalization for stable-basis runs.")
      .def("set_use_psis_laplace",
           &gpr::GaussianProcessRegression::setUsePsisLaplace, "enabled"_a,
           "Enable PSIS-Laplace importance-weighted variance mixture inside "
           "the LAPLACE_SLICE arm.")
      .def("set_use_psis_deterministic_grid",
           &gpr::GaussianProcessRegression::setUsePsisDeterministicGrid,
           "enabled"_a,
           "Use the deterministic axial-grid sampler for PSIS-Laplace "
           "(np-reproducible).")
      .def("set_use_delta_method",
           &gpr::GaussianProcessRegression::setUseDeltaMethod, "enabled"_a,
           "Enable the analytical INLA-Delta variance estimator (replaces "
           "per-call slice / sampling burst).")
      .def("set_delta_uh_min_diag",
           &gpr::GaussianProcessRegression::setDeltaUHMinDiag, "v"_a,
           "Conditioning gate on the DELTA correction: skip the alpha-K "
           "Hessian Laplace term when min(diag(U_H)) < v. Default 1e-6; "
           "<= 0 disables.")
      .def("set_delta_max_ratio",
           &gpr::GaussianProcessRegression::setDeltaMaxRatio, "v"_a,
           "Magnitude cap on the DELTA correction: per-query delta_var "
           "clipped to v * magnSigma2. Default 100.0; <= 0 disables.")
      .def("set_rff_features_requested",
           &gpr::GaussianProcessRegression::setRFFFeaturesRequested,
           "n_features"_a,
           "Set the Random Fourier Feature count for the RFF-routed mean "
           "predict path (0 disables; layered ON TOP of LAPLACE_SLICE).")
      .def("enable_rff_feature_selection",
           &gpr::GaussianProcessRegression::enableRFFFeatureSelection,
           "force_tol_fraction"_a = 0.0,
           "Select the feature count by held-out validation. A fraction of "
           "0 derives the force tolerance from the gradient noise.")
      .def("rff_feature_selection_auto",
           &gpr::GaussianProcessRegression::rffFeatureSelectionAuto,
           "True when automatic feature selection is enabled.")
      .def("rff_feature_selection",
           &gpr::GaussianProcessRegression::rffFeatureSelection,
           "The stored automatic-selection report.")
      .def(
          "set_sigma2",
          [](gpr::GaussianProcessRegression &gp, double sigma2,
             std::optional<const gpr::Observation *> observations) {
            const auto update = gp.setLikelihoodNoiseVariance(
                sigma2, observations.value_or(nullptr));
            if (update == gpr::GaussianProcessRegression::
                              LikelihoodNoiseVarianceUpdate::Invalid) {
              raise_gpridge("InvalidArgumentError",
                            "sigma2 must be finite and greater than zero");
            }
          },
          "sigma2"_a, "observations"_a = nb::none(),
          "Set a positive finite likelihood noise variance and refresh the "
          "posterior when observations are provided.")
      .def("get_sigma2", &gpr::GaussianProcessRegression::getSigma2,
           "Fitted physical output-noise variance (sigma2).")
      .def(
          "n_lengthscales",
          [](const gpr::GaussianProcessRegression &gp) {
            return static_cast<int>(
                gp.getSexpAtCovarianceFunction().getLengthScaleRef().size());
          },
          "Number of kernel lengthscale parameters.")
      .def("fit_iterations", &gpr::GaussianProcessRegression::lastFitIterations,
           "Optimizer iterations the last fit ran: rgmin's SCG steps plus the "
           "L-BFGS fallback steps that finish a stalled rgmin SCG fit. After a "
           "restarted marginal-likelihood fit the count covers both passes. "
           "An INLA train counts the Newton steps of that mode search instead. "
           "A chemistry-factorized grid that selects a scale reports zero "
           "rgmin steps. An atomic-environment fit reports that optimizer's "
           "steps.")
      .def("fit_restarts", &gpr::GaussianProcessRegression::lastFitRestarts,
           "Restarts the last fit needed: 1 after a restarted "
           "marginal-likelihood fit, otherwise 0.")
      .def(
          "fit_stop_reason",
          [](const gpr::GaussianProcessRegression &gp) -> std::string {
            const char *reason = gp.lastFitStopReason();
            return reason ? std::string(reason) : std::string("unset");
          },
          "Why the last fit stopped: budget, library, restored scg point, "
          "wall-clock limit, non-finite marginal likelihood, or unset. An "
          "INLA train uses budget when its Newton search uses the step cap "
          "without meeting its gradient tolerance, and library otherwise: "
          "that test stopped it, or it failed before the cap. A "
          "chemistry-factorized grid that selects a scale reports library. "
          "An atomic-environment fit reports budget or library for that "
          "optimizer.")
      .def(
          "fit_kept",
          [](const gpr::GaussianProcessRegression &gp) {
            const auto &ref =
                gp.getSexpAtCovarianceFunction().getLengthScaleRef();
            std::vector<double> scales(static_cast<std::size_t>(ref.size()));
            for (Eigen::Index i = 0; i < ref.size(); ++i)
              scales[static_cast<std::size_t>(i)] = ref(i);
            const char *reason = gp.lastFitStopReason();
            return nb::make_tuple(gp.failedOptim(),
                                  reason != nullptr ? std::string(reason)
                                                    : std::string("unset"),
                                  gp.lastMarginalLikelihood(), scales);
          },
          "Whether the last train kept its length scales, the stop reason, "
          "the last likelihood and those scales.")
      .def(
          "predict_hessian",
          [](gpr::GaussianProcessRegression &gp,
             const Eigen::VectorXd &positions) -> Eigen::MatrixXd {
            if (!fittedPosteriorCanPredict(gp)) {
              raise_gpridge("NotTrainedError",
                            "model not trained; call optimize() first");
            }
            const Eigen::Index n_coords = positions.size();
            if (n_coords <= 0) {
              raise_gpridge("InvalidArgumentError",
                            "positions must be non-empty");
            }
            require_trained_coordinate_count(gp, n_coords);
            gpr::FieldMatrixd query_R = positions.transpose();
            Eigen::MatrixXd hessian;
            if (!gp.calculateMeanHessian(query_R, hessian) ||
                hessian.rows() != n_coords || hessian.cols() != n_coords) {
              raise_gpridge("UnsupportedError",
                            "mean Hessian unavailable for this model");
            }
            return 0.5 * (hessian + hessian.transpose());
          },
          "positions"_a,
          "Symmetric posterior-mean Hessian (n_coords x n_coords) at "
          "positions. A length other than the trained coordinate count "
          "raises InvalidArgumentError before any Hessian product. A "
          "prepared HS-SVD block that does not apply raises "
          "UnsupportedError and returns no matrix.")
      .def(
          "predict_hessian_action",
          [](gpr::GaussianProcessRegression &gp,
             const Eigen::VectorXd &positions,
             const Eigen::VectorXd &direction) -> Eigen::VectorXd {
            if (!fittedPosteriorCanPredict(gp)) {
              raise_gpridge("NotTrainedError",
                            "model not trained; call optimize() first");
            }
            const Eigen::Index n_coords = positions.size();
            if (n_coords <= 0 || direction.size() != n_coords) {
              raise_gpridge(
                  "InvalidArgumentError",
                  "positions and direction must have matching non-zero length");
            }
            require_trained_coordinate_count(gp, n_coords);
            gpr::FieldMatrixd query_R = positions.transpose();
            auto action = gp.prepareMeanHessian(query_R);
            if (!action) {
              raise_gpridge("UnsupportedError",
                            "mean Hessian operator unavailable for this model");
            }
            Eigen::VectorXd product;
            if (!action(direction, product) || product.size() != n_coords) {
              raise_gpridge("UnsupportedError",
                            "mean Hessian action unavailable for this model");
            }
            return product;
          },
          "positions"_a, "direction"_a,
          "One action of the posterior-mean Hessian: H(positions) @ direction. "
          "positions must have the trained coordinate count.")
      .def(
          "predict_energy_variance_interval",
          [](gpr::GaussianProcessRegression &gp,
             const Eigen::MatrixXd &positions) {
            if (!fittedPosteriorCanPredict(gp)) {
              raise_gpridge("NotTrainedError",
                            "model not trained; call optimize() first");
            }
            if (positions.rows() <= 0 || positions.cols() <= 0) {
              raise_gpridge("InvalidArgumentError",
                            "positions must be a non-empty matrix");
            }
            gpr::Observation query;
            query.R = positions;
            Eigen::RowVectorXd lower;
            Eigen::RowVectorXd upper;
            try {
              // tryGate rebuilds, then certifies. The certificate is const
              // and sees a basis only after that rebuild.
              if (!gp.tryGateEnergyVarianceInterval(query, lower, upper)) {
                if (!gp.canCertifyEnergyVarianceInterval()) {
                  raise_gpridge("UnsupportedError",
                                "variance interval requires an exact-kernel "
                                "HS-SVD MAP model");
                }
                raise_gpridge("UnsupportedError",
                              "variance interval unavailable for this model");
              }
            } catch (const std::domain_error &err) {
              raise_gpridge("CholeskyError", err.what());
            }
            return std::make_pair(Eigen::VectorXd(lower.transpose()),
                                  Eigen::VectorXd(upper.transpose()));
          },
          "positions"_a,
          "Certified energy-variance enclosure (lower, upper) at each row of "
          "positions.")
      .def(
          "noise_floor_report",
          [](gpr::GaussianProcessRegression &gp) {
            if (!fittedPosteriorCanPredict(gp)) {
              raise_gpridge("NotTrainedError",
                            "model not trained; call optimize() first");
            }
            gpr::BorderedNoiseReport report;
            try {
              if (!gp.tryBorderedNoiseReport(report)) {
                raise_gpridge("UnsupportedError",
                              "noise floor report requires an exact-kernel "
                              "HS-SVD MAP model");
              }
            } catch (const std::runtime_error &err) {
              raise_gpridge("CholeskyError", err.what());
            }
            return report;
          },
          "Condition-floored noise, certificate gap and interval noise of the "
          "trained model.")
      .def(
          "prediction_supported",
          [](const gpr::GaussianProcessRegression &gp,
             const Eigen::VectorXd &positions,
             const gpr::AtomsConfiguration &atoms_config,
             const gpr::Observation &observations) -> bool {
            if (positions.size() <= 0) {
              raise_gpridge("InvalidArgumentError",
                            "positions must be non-empty");
            }
            if (gp.getAlpha().size() <= 0 || observations.R.rows() == 0) {
              return false;
            }
            if (positions.size() != observations.R.cols()) {
              raise_gpridge("InvalidArgumentError",
                            "positions length mismatch with training data");
            }
            return gpr::neb::detail::imageWithinPredictionKernelSupport(
                positions, atoms_config, observations,
                gp.getSexpAtCovarianceFunction());
          },
          "positions"_a, "atoms_config"_a, "observations"_a,
          "Whether the trained prediction kernel supports the query geometry.")
      .def(
          "prediction_factors",
          [](gpr::GaussianProcessRegression &gp,
             const Eigen::VectorXd &positions) {
            if (!fittedPosteriorCanPredict(gp)) {
              raise_gpridge("NotTrainedError",
                            "model not trained; call optimize() first");
            }
            if (positions.size() <= 0) {
              raise_gpridge("InvalidArgumentError",
                            "positions must be non-empty");
            }
            gpr::Observation query;
            query.R = positions.transpose();
            gp.calculatePotentialDispatched(query);
            Eigen::VectorXd design, coeff;
            if (!gp.hssvdEnergyDesign(query.R, design, coeff)) {
              raise_gpridge("InternalError",
                            "prediction factors unavailable for this model");
            }
            return nb::make_tuple(query.E(0, 0), gp.outputScale(),
                                  gp.outputMean(), design, coeff);
          },
          "positions"_a,
          "Return (energy, scale, mean, kstar, weights) for one energy "
          "prediction.")
      .def("set_hyperparameter_optimization_mode",
           &gpr::GaussianProcessRegression::setHyperparameterOptimizationMode,
           "mode"_a, "Select SCG (default) or INLA hyperparameter optimiser.")
      .def(
          "mean_hessian_batch",
          [](gpr::GaussianProcessRegression &gp, const Eigen::MatrixXd &points,
             std::optional<posterior::DerivativeOptions> options_in,
             bool residuals) {
            const posterior::DerivativeOptions options =
                options_in.value_or(posterior::DerivativeOptions{});
            std::vector<Eigen::MatrixXd> hessians;
            Eigen::MatrixXd rigid;
            const auto report = posterior::meanHessians(
                gp, points, options, hessians, residuals ? &rigid : nullptr);
            check_derivative(report);
            nb::object rigid_out = nb::none();
            if (residuals)
              rigid_out = nb::cast(rigid);
            return nb::make_tuple(stack_blocks(hessians), rigid_out, report);
          },
          "points"_a, "options"_a = nb::none(), "residuals"_a = false,
          "Exact posterior-mean Hessians at the rows of points.\n\n"
          "Returns (hessians (B, d, d), residuals (B, 6) or None, report). "
          "residuals holds ||H t|| for the three translation and three "
          "rotation generators (-1 where a generator vanishes).")
      .def(
          "mean_hessian_action_batch",
          [](gpr::GaussianProcessRegression &gp, const Eigen::MatrixXd &points,
             const Blocks &vectors,
             std::optional<posterior::DerivativeOptions> options_in) {
            const posterior::DerivativeOptions options =
                options_in.value_or(posterior::DerivativeOptions{});
            const auto directions =
                split_blocks(vectors, points.rows(), points.cols(), "vectors");
            std::vector<Eigen::MatrixXd> actions;
            const auto report = posterior::meanHessianActions(
                gp, points, directions, options, actions);
            check_derivative(report);
            return nb::make_tuple(stack_blocks(actions), report);
          },
          "points"_a, "vectors"_a, "options"_a = nb::none(),
          "Posterior-mean Hessian actions H(x_b) v for vectors of shape "
          "(B, k, d). Returns (actions (B, k, d), report).")
      .def(
          "hessian_bilinear_covariance",
          [](gpr::GaussianProcessRegression &gp, const Eigen::MatrixXd &points,
             const Blocks &left, const Blocks &right,
             std::optional<posterior::DerivativeOptions> options_in) {
            const posterior::DerivativeOptions options =
                options_in.value_or(posterior::DerivativeOptions{});
            const auto v =
                split_blocks(left, points.rows(), points.cols(), "left");
            const auto w =
                split_blocks(right, points.rows(), points.cols(), "right");
            std::vector<Eigen::MatrixXd> covariance;
            const auto report = posterior::hessianBilinearCovariance(
                gp, points, v, w, options, covariance);
            check_derivative(report);
            return nb::make_tuple(stack_blocks(covariance), report);
          },
          "points"_a, "left"_a, "right"_a, "options"_a = nb::none(),
          "Posterior covariance of v_i^T H w_j per point, entry index "
          "i * kr + j. A probabilistic estimate, never a certificate. "
          "Returns (covariance (B, kl kr, kl kr), report).")
      .def(
          "hessian_trace_variance",
          [](gpr::GaussianProcessRegression &gp, const Eigen::MatrixXd &points,
             const Blocks &weights,
             std::optional<posterior::DerivativeOptions> options_in) {
            const posterior::DerivativeOptions options =
                options_in.value_or(posterior::DerivativeOptions{});
            const auto a =
                split_blocks(weights, points.rows(), points.cols(), "weights");
            Eigen::VectorXd variances;
            const auto report = posterior::hessianTraceVariance(
                gp, points, a, options, variances);
            check_derivative(report);
            return nb::make_tuple(variances, report);
          },
          "points"_a, "weights"_a, "options"_a = nb::none(),
          "Posterior variance of tr(A dH) for a symmetric A (B, d, d) per "
          "point. A probabilistic estimate. Returns (variances (B,), "
          "report).")
      .def(
          "posterior_variance_batch",
          [](gpr::GaussianProcessRegression &gp, const Eigen::MatrixXd &points,
             std::optional<posterior::DerivativeOptions> options_in) {
            const posterior::DerivativeOptions options =
                options_in.value_or(posterior::DerivativeOptions{});
            Eigen::VectorXd energy_variance;
            Eigen::MatrixXd gradient_variance;
            const auto report = posterior::posteriorVariances(
                gp, points, options, energy_variance, gradient_variance);
            check_derivative(report);
            return nb::make_tuple(energy_variance, gradient_variance, report);
          },
          "points"_a, "options"_a = nb::none(),
          "Posterior energy and gradient variance at the rows of points. "
          "Returns (energy_variance (B,), gradient_variance (B, d), "
          "report).")
      .def(
          "posterior_covariance_batch",
          [](gpr::GaussianProcessRegression &gp, const Eigen::MatrixXd &points,
             std::optional<posterior::DerivativeOptions> options_in) {
            const posterior::DerivativeOptions options =
                options_in.value_or(posterior::DerivativeOptions{});
            Eigen::MatrixXd covariance;
            const auto report = posterior::posteriorJointCovariance(
                gp, points, options, covariance);
            check_derivative(report);
            return nb::make_tuple(covariance, report);
          },
          "points"_a, "options"_a = nb::none(),
          "Joint latent posterior covariance of the energy and gradient "
          "channels over the rows of points: every energy first, then each "
          "gradient column. No observation noise and no calibration, so its "
          "diagonal is not posterior_variance_batch. Returns (covariance "
          "(B (1 + d), B (1 + d)), report).")
      .def(
          "condition_fixed",
          [](gpr::GaussianProcessRegression &gp, gpr::Observation &training,
             const gpr::Observation &added, const Eigen::MatrixXd &queries,
             std::optional<posterior::DerivativeOptions> options_in,
             std::optional<Eigen::MatrixXd> hessian, nb::object hvp) {
            const posterior::DerivativeOptions options =
                options_in.value_or(posterior::DerivativeOptions{});
            Eigen::VectorXd energy;
            Eigen::MatrixXd gradient;
            Eigen::VectorXd energy_variance;
            Eigen::MatrixXd gradient_variance;
            posterior::HessianAction hvp_action;
            nb::object hvp_exc_type;
            nb::object hvp_exc_value;
            nb::object hvp_exc_tb;
            const bool has_hvp = !hvp.is_none();
            if (has_hvp) {
              nb::callable fn = nb::cast<nb::callable>(hvp);
              hvp_action = [fn, &hvp_exc_type, &hvp_exc_value,
                            &hvp_exc_tb](const Eigen::VectorXd &direction,
                                         Eigen::VectorXd &hv) -> bool {
                nb::gil_scoped_acquire acquire;
                try {
                  hv = nb::cast<Eigen::VectorXd>(fn(direction));
                } catch (nb::python_error &error) {
                  hvp_exc_type = nb::borrow<nb::object>(error.type());
                  hvp_exc_value = nb::borrow<nb::object>(error.value());
                  hvp_exc_tb = nb::borrow<nb::object>(error.traceback());
                  return false;
                } catch (const nb::cast_error &) {
                  return false;
                }
                return hv.size() == direction.size() && hv.allFinite();
              };
            }
            const auto report = posterior::conditionFixed(
                gp, training, added, hessian ? &(*hessian) : nullptr,
                has_hvp ? &hvp_action : nullptr, queries, options, energy,
                gradient, energy_variance, gradient_variance);
            if (!report.ok() && hvp_exc_value.is_valid() &&
                !hvp_exc_value.is_none()) {
              // A raising callback is an oracle failure, as in the R and
              // Julia bindings and htst_half, whatever status the core
              // reported for the non-finite action it left behind.
              std::string message = report.message.empty()
                                        ? "hvp callback raised"
                                        : report.message;
              const std::string cause_msg =
                  nb::cast<std::string>(nb::str(hvp_exc_value));
              if (!cause_msg.empty())
                message += ": " + cause_msg;
              nb::object type =
                  nb::module_::import_("gpridge.errors").attr("OracleError");
              nb::object error = type(message);
              error.attr("report") = nb::cast(report);
              PyObject *cause = hvp_exc_value.ptr();
              if (!PyExceptionInstance_Check(cause)) {
                PyObject *inst = PyObject_CallOneArg(hvp_exc_type.ptr(), cause);
                if (inst)
                  cause = inst;
                else
                  Py_INCREF(cause);
              } else {
                Py_INCREF(cause);
              }
              if (hvp_exc_tb.is_valid() && !hvp_exc_tb.is_none())
                PyException_SetTraceback(cause, hvp_exc_tb.ptr());
              Py_INCREF(cause);
              PyException_SetCause(error.ptr(), cause);
              PyException_SetContext(error.ptr(), cause);
              PyErr_SetObject(type.ptr(), error.ptr());
              throw nb::python_error();
            }
            check_derivative(report);
            return nb::make_tuple(energy, gradient, energy_variance,
                                  gradient_variance, report);
          },
          "training"_a, "added"_a, "queries"_a, "options"_a = nb::none(),
          "hessian"_a.none() = nb::none(), "hvp"_a.none() = nb::none(),
          "Condition the fitted posterior on added (energies, gradients, and "
          "optional exact Hessian or HVP callback at a fixed point) at its "
          "current hyperparameters, then predict at queries. training is the "
          "Observation the model was fitted on and is extended in place. "
          "Returns (energy, gradient, energy_variance, gradient_variance, "
          "report).");

  // --- Student-t Process Regression ---
  nb::class_<gpr::StudentTProcessRegression, gpr::GaussianProcessRegression>(
      m, "StudentTProcessRegression",
      "Student-t process regression (heavy-tailed GP variant).\n\n"
      "Inherits all GP functionality. Adds inverse-gamma hyperprior on\n"
      "signal variance for robustness to outlier observations.")
      .def(nb::init<>())
      .def("set_hyperprior_parameters",
           &gpr::StudentTProcessRegression::setHyperpriorParameters, "a"_a,
           "b"_a, "Set inverse-gamma hyperprior shape (a) and scale (b).")
      .def("get_hyperprior_a", &gpr::StudentTProcessRegression::getHyperpriorA,
           "Get inverse-gamma shape parameter.")
      .def("get_hyperprior_b", &gpr::StudentTProcessRegression::getHyperpriorB,
           "Get inverse-gamma scale parameter.")
      .def("get_tp_prefactor", &gpr::StudentTProcessRegression::getTPPrefactor,
           "Get the TP prefactor (signal variance estimate from hyperprior).");

  // --- Prior classes ---
  nb::class_<gpr::PriorBase>(
      m, "PriorBase",
      "Base class for GP prior distributions.\n\n"
      "Parameters: mu (location), s2 (scale^2), nu (degrees of freedom).")
      .def(nb::init<>())
      .def("calculate_log_prior", &gpr::PriorBase::calculateLogPrior, "x"_a,
           "Evaluate log p(x) under this prior.")
      .def("calculate_log_prior_gradient",
           &gpr::PriorBase::calculateLogPriorGradient, "x"_a,
           "Evaluate d/dx log p(x) under this prior.")
      .def_prop_rw(
          "mu", [](gpr::PriorBase &self) { return self.getMu(); },
          [](gpr::PriorBase &self, double v) { self.setMu(v); })
      .def_prop_rw(
          "s2", [](gpr::PriorBase &self) { return self.getS2(); },
          [](gpr::PriorBase &self, double v) { self.setS2(v); })
      .def_prop_rw(
          "nu", [](gpr::PriorBase &self) { return self.getNu(); },
          [](gpr::PriorBase &self, double v) { self.setNu(v); });

  nb::class_<gpr::PriorGaussian, gpr::PriorBase>(
      m, "PriorGaussian",
      "Gaussian prior: log p(x) = -0.5 * sum_j [log(2*pi*s2) + (x_j-mu)^2/s2]")
      .def(nb::init<>());

  nb::class_<gpr::PriorLogNormal, gpr::PriorBase>(m, "PriorLogNormal",
                                                  "Log-normal prior on exp(x).")
      .def(nb::init<>());

  nb::class_<gpr::PriorT, gpr::PriorBase>(
      m, "PriorT", "Student's t prior with nu degrees of freedom.")
      .def(nb::init<>());

  nb::class_<gpr::PriorSqrtt, gpr::PriorBase>(
      m, "PriorSqrtt", "Prior on sqrt(exp(x)) with Student's t distribution.")
      .def(nb::init<>());

  nb::class_<gpr::PriorUnif, gpr::PriorBase>(
      m, "PriorUnif", "Uniform (uninformative) prior: log p(x) = 0.")
      .def(nb::init<>());

  nb::class_<gpr::PriorLogUnif, gpr::PriorBase>(m, "PriorLogUnif",
                                                "Log-uniform prior on exp(x).")
      .def(nb::init<>());

  // ========================================================================
  // NEB driver bindings -- gpr::neb::gpNEB and friends
  // ========================================================================
  // Lets users build + run a GP-NEB chain from Python without shelling
  // out to the gprn binary. Pairs with the GPRCalculator wrapper so the
  // oracle can be any ASE-style callable (positions -> (energy, gradient)).

  nb::enum_<gpr::neb::NEBMode>(m, "NEBMode", nb::is_arithmetic(),
                               "NEB execution branch in gpr::neb::gpNEB.")
      .value("Standard", gpr::neb::NEBMode::Standard)
      .value("AIE", gpr::neb::NEBMode::AIE)
      .value("OIE", gpr::neb::NEBMode::OIE)
      .value("GP_AIE", gpr::neb::NEBMode::GP_AIE)
      .value("GP_OIE", gpr::neb::NEBMode::GP_OIE)
      .value("GP_LOCAL", gpr::neb::NEBMode::GP_LOCAL);

  nb::enum_<ConvergenceNormType>(
      m, "ConvergenceNorm", nb::is_arithmetic(),
      "Norm of the band force that the convergence test reads.")
      .value("L2", ConvergenceNormType::L2_NORM)
      .value("LINF", ConvergenceNormType::LINF_NORM)
      .value("MAX_FORCE_ON_ATOM", ConvergenceNormType::MAX_FORCE_ON_ATOM);

  nb::enum_<gpr::neb::GPNEBConfig::BandEngineKind>(
      m, "BandEngineKind", nb::is_arithmetic(),
      "Inner-band stepper. Production default is RgLbfgs. "
      "InternalLbfgs is the parity harness. RgFire is rgmin FIRE2. "
      "Rgsaddle is the linked rgsaddle library.")
      .value("InternalLbfgs",
             gpr::neb::GPNEBConfig::BandEngineKind::InternalLbfgs)
      .value("RgLbfgs", gpr::neb::GPNEBConfig::BandEngineKind::RgLbfgs)
      .value("RgFire", gpr::neb::GPNEBConfig::BandEngineKind::RgFire)
      .value("Rgsaddle", gpr::neb::GPNEBConfig::BandEngineKind::Rgsaddle);

  nb::enum_<gpr::neb::AcquisitionType>(m, "AcquisitionType",
                                       nb::is_arithmetic(),
                                       "OIE worst-image acquisition strategy.")
      .value("MaxForce", gpr::neb::AcquisitionType::MaxForce)
      .value("MaxVariance", gpr::neb::AcquisitionType::MaxVariance)
      .value("UCB", gpr::neb::AcquisitionType::UCB)
      .value("ThompsonSampling", gpr::neb::AcquisitionType::ThompsonSampling)
      .value("IMSPE", gpr::neb::AcquisitionType::IMSPE)
      .value("ExpectedImprovement",
             gpr::neb::AcquisitionType::ExpectedImprovement)
      .value("PriorityCascade", gpr::neb::AcquisitionType::PriorityCascade)
      .value("TPE", gpr::neb::AcquisitionType::TPE)
      .value("PSBAX", gpr::neb::AcquisitionType::PSBAX);

  nb::class_<gpr::neb::GPNEBConfig>(
      m, "GPNEBConfig",
      "Configuration for gp_neb. Field defaults are the C++ GPNEBConfig\n"
      "initializers, not the gprn CLI defaults (max_outer_iter, use_idpp,\n"
      "use_sidpp, hyperparameter_mode, and dual-HS-SVD knobs differ).\n"
      "Layered chain knobs (uncertainty_mode etc.) only matter for GP-OIE\n"
      "modes.")
      .def(nb::init<>())
      .def_rw("mode", &gpr::neb::GPNEBConfig::mode)
      .def_rw("conv_tol", &gpr::neb::GPNEBConfig::conv_tol)
      .def_rw("max_outer_iter", &gpr::neb::GPNEBConfig::max_outer_iter)
      .def_rw("band_refinement_max",
              &gpr::neb::GPNEBConfig::band_refinement_max)
      .def_rw("band_certificate_force_scale",
              &gpr::neb::GPNEBConfig::band_certificate_force_scale)
      .def_rw("band_midpoint_certificate",
              &gpr::neb::GPNEBConfig::band_midpoint_certificate)
      .def_rw("ci_index_certificate",
              &gpr::neb::GPNEBConfig::ci_index_certificate)
      .def_rw("force_stop_certificate",
              &gpr::neb::GPNEBConfig::force_stop_certificate)
      .def_rw("vibrational_stencil",
              &gpr::neb::GPNEBConfig::vibrational_stencil,
              "full measures every coordinate. vibrational measures only "
              "the vibrational directions and can resolve a borderline mode "
              "that full leaves unresolved. lanczos runs rgsaddle "
              "block-Lanczos index certification.")
      .def_rw("band_leak_bound", &gpr::neb::GPNEBConfig::band_leak_bound)
      .def_rw("first_attempt_wall_seconds",
              &gpr::neb::GPNEBConfig::first_attempt_wall_seconds)
      .def_rw("max_inner_iter", &gpr::neb::GPNEBConfig::max_inner_iter)
      .def_rw("inner_step_size", &gpr::neb::GPNEBConfig::inner_step_size)
      .def_rw("spring_constant", &gpr::neb::GPNEBConfig::spring_constant)
      .def_rw("climbing_image", &gpr::neb::GPNEBConfig::climbing_image)
      .def_rw("climbing_image_converged_only",
              &gpr::neb::GPNEBConfig::climbing_image_converged_only)
      .def_rw("ci_activation_tol", &gpr::neb::GPNEBConfig::ci_activation_tol)
      .def_rw("ci_activation_factor",
              &gpr::neb::GPNEBConfig::ci_activation_factor)
      .def_rw("unc_convergence", &gpr::neb::GPNEBConfig::unc_convergence)
      .def_rw("restricted_variance_acquisition",
              &gpr::neb::GPNEBConfig::restricted_variance_acquisition)
      .def_rw("use_relative_neighborhood_graph",
              &gpr::neb::GPNEBConfig::use_relative_neighborhood_graph)
      .def_rw("n_atoms", &gpr::neb::GPNEBConfig::n_atoms)
      .def_rw("remove_molecular_rigid_motion",
              &gpr::neb::GPNEBConfig::remove_molecular_rigid_motion,
              "Remove whole-molecule translation and rotation for an isolated "
              "band with every atom free.")
      .def_rw("use_idpp", &gpr::neb::GPNEBConfig::use_idpp)
      .def_rw("use_sidpp", &gpr::neb::GPNEBConfig::use_sidpp)
      .def_rw("sidpp_alpha", &gpr::neb::GPNEBConfig::sidpp_alpha)
      .def_rw("use_geometric_spring",
              &gpr::neb::GPNEBConfig::use_geometric_spring)
      .def_rw("acquisition", &gpr::neb::GPNEBConfig::acquisition)
      .def_rw("use_three_phase_picker",
              &gpr::neb::GPNEBConfig::use_three_phase_picker)
      .def_rw("imspe_refit_skip_relative_tol",
              &gpr::neb::GPNEBConfig::imspe_refit_skip_relative_tol)
      .def_rw("ucb_kappa", &gpr::neb::GPNEBConfig::ucb_kappa)
      .def_rw("evals_per_iter", &gpr::neb::GPNEBConfig::evals_per_iter)
      .def_rw("use_triplet", &gpr::neb::GPNEBConfig::use_triplet)
      .def_rw("seed", &gpr::neb::GPNEBConfig::seed)
      .def_rw("verbose", &gpr::neb::GPNEBConfig::verbose)
      .def_rw("has_initial_path", &gpr::neb::GPNEBConfig::has_initial_path)
      .def_rw("initial_path", &gpr::neb::GPNEBConfig::initial_path)
      // Layered-chain knobs (post Stream A)
      .def_rw("uncertainty_mode", &gpr::neb::GPNEBConfig::uncertainty_mode)
      .def_rw("use_psis_laplace", &gpr::neb::GPNEBConfig::use_psis_laplace)
      .def_rw("use_psis_deterministic",
              &gpr::neb::GPNEBConfig::use_psis_deterministic)
      .def_rw("use_delta_method", &gpr::neb::GPNEBConfig::use_delta_method)
      .def_rw("rff_features", &gpr::neb::GPNEBConfig::rff_features)
      .def_rw("rff_force_tol_fraction",
              &gpr::neb::GPNEBConfig::rff_force_tol_fraction)
      .def_rw("disable_output_normalization",
              &gpr::neb::GPNEBConfig::disable_output_normalization)
      .def_rw("use_hssvd_solver", &gpr::neb::GPNEBConfig::use_hssvd_solver)
      .def_rw("use_hssvd_objective_contractions",
              &gpr::neb::GPNEBConfig::use_hssvd_objective_contractions)
      .def_rw("hssvd_dual_chop_tol",
              &gpr::neb::GPNEBConfig::hssvd_dual_chop_tol)
      .def_rw("hssvd_dual_randomized_sketch",
              &gpr::neb::GPNEBConfig::hssvd_dual_randomized_sketch)
      .def_rw("hssvd_dual_lapack_rrr",
              &gpr::neb::GPNEBConfig::hssvd_dual_lapack_rrr)
      .def_rw("hssvd_local_active_set_size",
              &gpr::neb::GPNEBConfig::hssvd_local_active_set_size)
      .def_rw("hssvd_local_posterior_active_set_size",
              &gpr::neb::GPNEBConfig::hssvd_local_posterior_active_set_size)
      .def_rw("per_image_min_train",
              &gpr::neb::GPNEBConfig::per_image_min_train)
      .def_rw("per_image_knn", &gpr::neb::GPNEBConfig::per_image_knn)
      .def_rw("scalapack_block_size",
              &gpr::neb::GPNEBConfig::scalapack_block_size)
      .def_rw("scalapack_nprow", &gpr::neb::GPNEBConfig::scalapack_nprow)
      .def_rw("theta_shift_skip_tol",
              &gpr::neb::GPNEBConfig::theta_shift_skip_tol)
      .def_rw("theta_shift_skip_auto",
              &gpr::neb::GPNEBConfig::theta_shift_skip_auto)
      .def_rw("hyperparameter_mode",
              &gpr::neb::GPNEBConfig::hyperparameter_mode)
      .def_rw("hyperparameter_objective",
              &gpr::neb::GPNEBConfig::hyperparameter_objective)
      .def_rw("model_profile", &gpr::neb::GPNEBConfig::model_profile,
              "GP model profile (CHEMGP / GPRD_ZBL / EXTENDED). Production "
              "Baker board uses GPRD_ZBL.")
      .def_rw("seed_full_chain", &gpr::neb::GPNEBConfig::seed_full_chain,
              "Seed the GP from the full initial chain (classic board option).")
      .def_rw("max_inner_iter_gp", &gpr::neb::GPNEBConfig::max_inner_iter_gp)
      .def_rw("oie_fixed_point_measured_step",
              &gpr::neb::GPNEBConfig::oie_fixed_point_measured_step)
      .def_rw("oie_fixed_point_reparam",
              &gpr::neb::GPNEBConfig::oie_fixed_point_reparam)
      .def_rw("oie_hook_reparam", &gpr::neb::GPNEBConfig::oie_hook_reparam)
      .def_rw("lbfgs_max_move", &gpr::neb::GPNEBConfig::lbfgs_max_move)
      .def_rw("lbfgs_memory", &gpr::neb::GPNEBConfig::lbfgs_memory)
      .def_rw("band_engine", &gpr::neb::GPNEBConfig::band_engine,
              "Inner-band stepper. Default RgLbfgs. InternalLbfgs is the "
              "parity harness. RgFire is rgmin FIRE2. Rgsaddle is "
              "the linked rgsaddle library.")
      .def_rw("rgsaddle_library", &gpr::neb::GPNEBConfig::rgsaddle_library,
              "Selects the post-convergence index test on the linked "
              "librgsaddle. The stored text is the selection. An empty "
              "string keeps the index test idle.")
      .def_rw("lbfgs_inverse_curvature",
              &gpr::neb::GPNEBConfig::lbfgs_inverse_curvature)
      .def_rw("lbfgs_finite_difference",
              &gpr::neb::GPNEBConfig::lbfgs_finite_difference)
      .def_rw("lbfgs_auto_scale", &gpr::neb::GPNEBConfig::lbfgs_auto_scale)
      .def_rw("lbfgs_angle_reset", &gpr::neb::GPNEBConfig::lbfgs_angle_reset)
      .def_rw("lbfgs_distance_reset",
              &gpr::neb::GPNEBConfig::lbfgs_distance_reset)
      .def_rw("lbfgs_newton_agreement",
              &gpr::neb::GPNEBConfig::lbfgs_newton_agreement,
              "Force residual (eV/A) above which the curvature cap keeps "
              "the configured band trust. Default 2.")
      .def_rw("reparam_period", &gpr::neb::GPNEBConfig::reparam_period)
      .def_rw("reparam_tol", &gpr::neb::GPNEBConfig::reparam_tol)
      .def_rw("inner_conv_tol", &gpr::neb::GPNEBConfig::inner_conv_tol)
      .def_rw("gp_tol_divisor", &gpr::neb::GPNEBConfig::gp_tol_divisor)
      .def_rw("inner_unc_relative", &gpr::neb::GPNEBConfig::inner_unc_relative)
      .def_rw("trust_metric", &gpr::neb::GPNEBConfig::trust_metric)
      .def_rw("use_rigid_null_deflation",
              &gpr::neb::GPNEBConfig::use_rigid_null_deflation)
      .def_rw("use_adaptive_trust", &gpr::neb::GPNEBConfig::use_adaptive_trust)
      .def_rw("trust_radius", &gpr::neb::GPNEBConfig::trust_radius)
      .def_rw("trust_adaptive_A", &gpr::neb::GPNEBConfig::trust_adaptive_A)
      .def_rw("trust_adaptive_floor",
              &gpr::neb::GPNEBConfig::trust_adaptive_floor)
      .def_rw("trust_t_min", &gpr::neb::GPNEBConfig::trust_t_min)
      .def_rw("trust_delta_explore",
              &gpr::neb::GPNEBConfig::trust_delta_explore)
      .def_rw("trust_half_life", &gpr::neb::GPNEBConfig::trust_half_life)
      .def_rw("trust_ratio_at_limit",
              &gpr::neb::GPNEBConfig::trust_ratio_at_limit)
      .def_rw("scalefree_trust", &gpr::neb::GPNEBConfig::scalefree_trust)
      .def_rw("scalefree_tau", &gpr::neb::GPNEBConfig::scalefree_tau)
      .def_rw("use_ls_prior", &gpr::neb::GPNEBConfig::use_ls_prior)
      .def_rw("principled_nugget", &gpr::neb::GPNEBConfig::principled_nugget)
      .def_rw("kappa_max", &gpr::neb::GPNEBConfig::kappa_max)
      .def_rw("convergence_force_norm",
              &gpr::neb::GPNEBConfig::convergence_force_norm,
              "Norm of the band force the convergence test reads; None keeps "
              "the mode's own (gprn --convergence-force-norm).")
      .def_rw("spring_constant_min",
              &gpr::neb::GPNEBConfig::spring_constant_min,
              "Lower spring constant of the energy-weighted springs; equal "
              "to spring_constant for uniform springs.")
      .def_rw("cell", &gpr::neb::GPNEBConfig::cell,
              "Periodic cell as nine numbers, the rows a, b, c. Zeros keep "
              "an isolated system; a nonzero cell applies the minimum image "
              "to every chord and pair distance of the band.")
      .def_rw("atomic_numbers", &gpr::neb::GPNEBConfig::atomic_numbers,
              "Atomic numbers of the band's atoms, in band order.")
      .def_rw("frozen_positions", &gpr::neb::GPNEBConfig::frozen_positions,
              "Flat positions of the atoms the band does not move. The band "
              "coordinates hold the moving atoms only; the fixed ones pin "
              "the frame and enter the contact floor and the pair model of "
              "the local mode.")
      .def_rw("frozen_atomic_numbers",
              &gpr::neb::GPNEBConfig::frozen_atomic_numbers,
              "Atomic numbers of the atoms in frozen_positions.")
      .def_prop_rw(
          "moving_atoms",
          [](const gpr::neb::GPNEBConfig &c) {
            return std::vector<bool>(c.moving_atoms.begin(),
                                     c.moving_atoms.end());
          },
          [](gpr::neb::GPNEBConfig &c, const std::vector<bool> &moves) {
            c.moving_atoms.assign(moves.begin(), moves.end());
          },
          "One flag per band atom: False keeps the atom at its reactant "
          "coordinate. Empty means every band atom moves.")
      .def_rw("gp_local_fraction", &gpr::neb::GPNEBConfig::gp_local_fraction)
      .def_rw("gp_local_radius", &gpr::neb::GPNEBConfig::gp_local_radius)
      .def_rw("gp_local_window", &gpr::neb::GPNEBConfig::gp_local_window)
      .def_rw("gp_local_trust", &gpr::neb::GPNEBConfig::gp_local_trust)
      .def_rw("gp_local_inner_max", &gpr::neb::GPNEBConfig::gp_local_inner_max)
      .def_rw("gp_local_refit_iters",
              &gpr::neb::GPNEBConfig::gp_local_refit_iters)
      .def_rw("gp_local_inner_tol_factor",
              &gpr::neb::GPNEBConfig::gp_local_inner_tol_factor)
      .def_rw("gp_local_phase", &gpr::neb::GPNEBConfig::gp_local_phase)
      .def_rw("gp_local_refit_every",
              &gpr::neb::GPNEBConfig::gp_local_refit_every)
      .def_rw("gp_local_noise", &gpr::neb::GPNEBConfig::gp_local_noise)
      .def_rw("gp_local_pair_cutoff",
              &gpr::neb::GPNEBConfig::gp_local_pair_cutoff)
      .def_rw("gp_local_pair_spacing",
              &gpr::neb::GPNEBConfig::gp_local_pair_spacing)
      .def_rw("gp_local_far_trust", &gpr::neb::GPNEBConfig::gp_local_far_trust)
      .def_rw("gp_local_far_refresh",
              &gpr::neb::GPNEBConfig::gp_local_far_refresh)
      .def_rw("gp_local_initial_sweep",
              &gpr::neb::GPNEBConfig::gp_local_initial_sweep)
      .def_rw("gp_local_batch", &gpr::neb::GPNEBConfig::gp_local_batch)
      .def_rw("gp_local_batch_growth",
              &gpr::neb::GPNEBConfig::gp_local_batch_growth)
      .def_rw("gp_local_batch_max", &gpr::neb::GPNEBConfig::gp_local_batch_max)
      .def_rw("gp_local_sweep_images",
              &gpr::neb::GPNEBConfig::gp_local_sweep_images)
      .def_rw("gp_local_jacobi", &gpr::neb::GPNEBConfig::gp_local_jacobi)
      .def_rw("gp_local_grow_radius",
              &gpr::neb::GPNEBConfig::gp_local_grow_radius)
      .def_rw("gp_local_safeguard", &gpr::neb::GPNEBConfig::gp_local_safeguard)
      .def_rw("gp_local_keep_memory",
              &gpr::neb::GPNEBConfig::gp_local_keep_memory)
      .def_rw("gp_local_residual", &gpr::neb::GPNEBConfig::gp_local_residual)
      .def_rw("gp_local_pair_split",
              &gpr::neb::GPNEBConfig::gp_local_pair_split)
      .def_rw("gp_local_pair_tail_refresh",
              &gpr::neb::GPNEBConfig::gp_local_pair_tail_refresh)
      .def_rw("gp_local_cycles", &gpr::neb::GPNEBConfig::gp_local_cycles)
      .def_rw("gp_local_sweep", &gpr::neb::GPNEBConfig::gp_local_sweep)
      .def_rw(
          "gp_setup", &gpr::neb::GPNEBConfig::gp_setup,
          "Callback void(InputParameters&, AtomsConfiguration&) that "
          "populates the (parameters, atoms_config) pair gpNEB needs to "
          "initialize() the GP for the GP modes. The GP modes (GP_OIE, GP_AIE) "
          "raise InvalidArgumentError when it is unset (None); the modes "
          "without a GP ignore it.");

  nb::class_<gpr::neb::PeriodicBandDefaults>(
      m, "PeriodicBandDefaults",
      "Defaults of the periodic local band, shared with the C API.")
      .def_ro("n_images", &gpr::neb::PeriodicBandDefaults::n_images)
      .def_ro("fmax", &gpr::neb::PeriodicBandDefaults::fmax)
      .def_ro("steps", &gpr::neb::PeriodicBandDefaults::steps)
      .def_ro("max_move", &gpr::neb::PeriodicBandDefaults::max_move)
      .def_ro("spring_constant",
              &gpr::neb::PeriodicBandDefaults::spring_constant)
      .def_ro("climb", &gpr::neb::PeriodicBandDefaults::climb)
      .def_ro("seed", &gpr::neb::PeriodicBandDefaults::seed)
      .def_ro("verbose", &gpr::neb::PeriodicBandDefaults::verbose)
      .def_ro(
          "config", &gpr::neb::PeriodicBandDefaults::config,
          "GPNEBConfig of a periodic band before the geometry is attached.");
  m.def("periodic_band_defaults", &gpr::neb::PeriodicBandDefaults::make,
        "The periodic local band defaults. GPLocalBand and "
        "gpr_periodic_band_config_defaults read this record.");

  // Image / NEBPath / path-init free functions: step-level surface
  // (mirrors eOn pyeonclient bind_neb.cpp: construct path, init IDPP/SIDPP,
  // compute forces, climb, reparam -- not only black-box gp_neb).
  nb::class_<gpr::neb::Image>(
      m, "Image", "One image in a NEB path: positions, energy, gradient.")
      .def(nb::init<>())
      .def_rw("positions", &gpr::neb::Image::positions)
      .def_rw("energy", &gpr::neb::Image::energy)
      .def_rw("gradient", &gpr::neb::Image::gradient)
      .def_rw("is_endpoint", &gpr::neb::Image::is_endpoint)
      .def_rw("is_climbing", &gpr::neb::Image::is_climbing)
      .def_rw("evaluated", &gpr::neb::Image::evaluated)
      .def_rw("posterior_variance", &gpr::neb::Image::posterior_variance,
              "GP posterior energy variance at this image (GP-OIE).");

  nb::class_<gpr::neb::NEBPath>(
      m, "NEBPath",
      "NEB chain of images between two endpoints.\n\n"
      "Step surface (pyeonclient-style):\n"
      "  path = NEBPath(R0, R1, n_inter)\n"
      "  path.initialize_idpp(n_atoms)\n"
      "  # set image energies/gradients from oracle or GP\n"
      "  path.compute_neb_forces()\n"
      "  path.enable_climbing_image()\n")
      .def(nb::init<const Eigen::VectorXd &, const Eigen::VectorXd &, int,
                    double>(),
           "initial"_a, "final_state"_a, "n_images"_a,
           "spring_constant"_a = 0.1,
           "Linear path: n_images intermediate images between endpoints.")
      .def(nb::init<const gpr::EigenMatrix &, double>(), "image_positions"_a,
           "spring_constant"_a = 0.1,
           "Path from explicit positions (one image per row, endpoints "
           "included).")
      .def("num_images", &gpr::neb::NEBPath::numImages,
           "Number of images on the path.")
      .def("num_intermediate", &gpr::neb::NEBPath::numIntermediate,
           "Number of intermediate images.")
      .def(
          "image",
          [](gpr::neb::NEBPath &self, int i) -> gpr::neb::Image & {
            check_image_index(i, self.numImages());
            return self.image(i);
          },
          "i"_a, nb::rv_policy::reference_internal,
          "Get image i (0 = reactant, num_images-1 = product).")
      // --- path-init steps (C++ IDPP / SIDPP / geodesic) ---
      .def(
          "initialize_idpp",
          [](gpr::neb::NEBPath &self, int n_atoms, bool collective) {
            nb::gil_scoped_release release;
            self.initializeIDPP(n_atoms, collective);
          },
          "n_atoms"_a, "collective"_a = false,
          "Step: replace intermediates with per-image (or collective) IDPP.")
      .def(
          "initialize_sidpp",
          [](gpr::neb::NEBPath &self, int n_atoms, double alpha) {
            nb::gil_scoped_release release;
            self.initializeSIDPP(n_atoms, alpha);
          },
          "n_atoms"_a, "alpha"_a = 0.33,
          "Step: Sequential IDPP path growth (SIDPP).")
      .def(
          "initialize_sidpp_geodesic",
          [](gpr::neb::NEBPath &self, int n_atoms, double alpha) {
            nb::gil_scoped_release release;
            self.initializeSIDPPGeodesic(n_atoms, alpha);
          },
          "n_atoms"_a, "alpha"_a = 0.33,
          "Step: Geodesic-SIDPP (inverse-distance target interpolation).")
      // --- force / climbing steps ---
      .def(
          "compute_neb_forces",
          [](gpr::neb::NEBPath &self) {
            nb::gil_scoped_release release;
            self.computeNEBForces();
          },
          "Step: recompute spring + tangent + climbing forces from current "
          "image energies/gradients.")
      .def(
          "enable_climbing_image",
          [](gpr::neb::NEBPath &self) { self.enableClimbingImage(); },
          "Step: mark the highest-energy intermediate as climbing image when "
          "it lies above both endpoints; otherwise no image climbs.")
      .def("highest_energy_image_index",
           &gpr::neb::NEBPath::highestEnergyImageIndex,
           "Highest finite interior energy, or -1 when none exists.")
      .def("highest_energy_image_index_preferring",
           &gpr::neb::NEBPath::highestEnergyImageIndexPreferring, "preferred"_a,
           "Highest interior energy image, keeping preferred if still a local "
           "max.")
      .def(
          "neb_force",
          [](const gpr::neb::NEBPath &self, int i) -> Eigen::VectorXd {
            check_image_index(i, self.numImages());
            return self.nebForce(i);
          },
          "i"_a, "NEB force vector for image i (after compute_neb_forces).")
      .def(
          "tangent_at",
          [](const gpr::neb::NEBPath &self, int i) -> Eigen::VectorXd {
            check_image_index(i, self.numImages());
            return self.tangentAt(i);
          },
          "i"_a, "Improved (energy-weighted) unit tangent at image i.")
      .def("intermediate_positions", &gpr::neb::NEBPath::intermediatePositions,
           "Matrix (n_intermediate, n_coords) of interior image positions.")
      .def(
          "set_from_observation",
          [](gpr::neb::NEBPath &self, const gpr::Observation &obs,
             int start_image) { self.setFromObservation(obs, start_image); },
          "obs"_a, "start_image"_a = 1,
          "Step: load energies/gradients from an Observation into images.")
      .def(
          "set_spring_bounds",
          [](gpr::neb::NEBPath &self, double k_max, double k_min) {
            self.setSpringBounds(k_max, k_min);
          },
          "k_max"_a, "k_min"_a,
          "Energy-weighted spring bounds (k_max at saddle, k_min in basins).")
      .def(
          "set_geometric_spring",
          [](gpr::neb::NEBPath &self, bool on) { self.setGeometricSpring(on); },
          "on"_a, "Toggle geometric (cubic-potential) spring force.")
      .def(
          "geometric_spring",
          [](const gpr::neb::NEBPath &self) { return self.geometricSpring(); },
          "Whether geometric spring mode is on.")
      .def("max_spacing_deviation", &gpr::neb::NEBPath::maxSpacingDeviation,
           "Max relative spacing deviation from uniform arc length.")
      .def(
          "reparametrize_by_arc_length",
          [](gpr::neb::NEBPath &self) {
            nb::gil_scoped_release release;
            return self.reparametrizeByArcLength();
          },
          "Step: redistribute interiors uniformly along arc length; returns "
          "pre-reparam max_spacing_deviation. Invalidates energies/grads.")
      .def(
          "reparametrize_by_arc_length_keeping_image",
          [](gpr::neb::NEBPath &self, int anchor_index) {
            nb::gil_scoped_release release;
            return self.reparametrizeByArcLengthKeepingImage(anchor_index);
          },
          "anchor_index"_a,
          "Step: reparam subchains while preserving one anchor image.")
      .def("positions_matrix", &gpr::neb::NEBPath::positionsMatrix,
           "All image positions as matrix (n_images, 3*n_atoms), endpoints "
           "included.");

  m.def(
      "neb_linear_path",
      [](const Eigen::VectorXd &initial, const Eigen::VectorXd &final_state,
         int n_intermediate, double spring_constant) {
        return gpr::neb::NEBPath(initial, final_state, n_intermediate,
                                 spring_constant)
            .positionsMatrix();
      },
      "initial"_a, "final_state"_a, "n_intermediate"_a,
      "spring_constant"_a = 0.1,
      "Step: linear interpolate n_intermediate images between endpoints.\n"
      "Returns positions matrix shape (n_intermediate+2, 3*n_atoms).");

  using Seed = gpr::neb::PathSeed;
  using SeedClient = gpr::neb::RgsaddleClient;
  constexpr auto idpp = Seed::idpp();
  constexpr Seed sidpp{};
  m.def(
      "neb_idpp_path",
      [](const Eigen::VectorXd &initial, const Eigen::VectorXd &final_state,
         int n_intermediate, int n_atoms, int max_iter, double force_tol,
         double step_size) {
        nb::gil_scoped_release release;
        return SeedClient{}.seedPath(initial, final_state, n_intermediate,
                                     n_atoms,
                                     {.kind = Seed::Kind::Idpp,
                                      .max_iter = max_iter,
                                      .force_tol = force_tol,
                                      .step_size = step_size});
      },
      "initial"_a, "final_state"_a, "n_intermediate"_a, "n_atoms"_a,
      "max_iter"_a = idpp.max_iter, "force_tol"_a = idpp.force_tol,
      "step_size"_a = idpp.step_size,
      "Step: per-image IDPP path (rgsaddle_idpp_fixed_path, L-BFGS). "
      "Returns full path matrix.");

  m.def(
      "neb_idpp_collective_path",
      [](const Eigen::VectorXd &initial, const Eigen::VectorXd &final_state,
         int n_intermediate, int n_atoms, double spring_constant, int max_iter,
         double force_tol, double step_size) {
        nb::gil_scoped_release release;
        auto seed = Seed::collective(spring_constant);
        seed.max_iter = max_iter;
        seed.force_tol = force_tol;
        seed.step_size = step_size;
        return SeedClient{}.seedPath(initial, final_state, n_intermediate,
                                     n_atoms, seed);
      },
      "initial"_a, "final_state"_a, "n_intermediate"_a, "n_atoms"_a,
      "spring_constant"_a = 0.1, "max_iter"_a = sidpp.max_iter,
      "force_tol"_a = sidpp.force_tol, "step_size"_a = sidpp.step_size,
      "Step: collective IDPP via alternating S-IDPP with the insertion "
      "stage skipped. Full path matrix.");

  auto sequential_path = [](Seed::Kind kind) {
    return [kind](const Eigen::VectorXd &initial,
                  const Eigen::VectorXd &final_state, int n_intermediate,
                  int n_atoms, double spring_constant, double alpha,
                  int relax_steps, int max_iter, double force_tol,
                  double step_size) {
      nb::gil_scoped_release release;
      return SeedClient{}.seedPath(initial, final_state, n_intermediate,
                                   n_atoms,
                                   {.kind = kind,
                                    .max_iter = max_iter,
                                    .force_tol = force_tol,
                                    .step_size = step_size,
                                    .spring = spring_constant,
                                    .alpha = alpha,
                                    .relax_steps = relax_steps});
    };
  };
  m.def("neb_sidpp_path", sequential_path(Seed::Kind::Sidpp), "initial"_a,
        "final_state"_a, "n_intermediate"_a, "n_atoms"_a,
        "spring_constant"_a = 0.1, "alpha"_a = sidpp.alpha,
        "relax_steps"_a = sidpp.relax_steps, "max_iter"_a = sidpp.max_iter,
        "force_tol"_a = sidpp.force_tol, "step_size"_a = sidpp.step_size,
        "Step: Sequential IDPP path growth (rgsaddle_sidpp_alternating_path). "
        "Full path matrix.");
  m.def(
      "neb_sidpp_geodesic_path",
      sequential_path(Seed::Kind::SidppInverseDistance), "initial"_a,
      "final_state"_a, "n_intermediate"_a, "n_atoms"_a,
      "spring_constant"_a = 0.1, "alpha"_a = sidpp.alpha,
      "relax_steps"_a = sidpp.relax_steps, "max_iter"_a = sidpp.max_iter,
      "force_tol"_a = sidpp.force_tol, "step_size"_a = sidpp.step_size,
      "Step: inverse-distance S-IDPP "
      "(rgsaddle_sidpp_alternating_inverse_distance_path). Full path matrix.");

  nb::enum_<gpr::neb::GPNEBStopReason>(
      m, "GPNEBStopReason", nb::is_arithmetic(),
      "Terminal stop reason recorded on GPNEBResult.")
      .value("Unspecified", gpr::neb::GPNEBStopReason::Unspecified)
      .value("Converged", gpr::neb::GPNEBStopReason::Converged)
      .value("IterationBudget", gpr::neb::GPNEBStopReason::IterationBudget)
      .value("WallClockLimit", gpr::neb::GPNEBStopReason::WallClockLimit);

  // GPNEBResult holds a unique_ptr<NEBPath>; expose the relevant
  // getters and a helper that materialises the per-image energies as
  // a numpy array (the common downstream consumer).
  nb::class_<gpr::neb::GPNEBResult>(
      m, "GPNEBResult",
      "Result of a gp_neb run. The .path holds the converged image chain.")
      .def_ro("converged", &gpr::neb::GPNEBResult::converged)
      .def_ro("stop_reason", &gpr::neb::GPNEBResult::stop_reason)
      .def_prop_ro(
          "convergence_status",
          [](const gpr::neb::GPNEBResult &self) -> std::string {
            switch (self.convergence_status) {
            case gpr::neb::GPNEBConvergenceStatus::ForceTolerance:
              return "force_tolerance";
            case gpr::neb::GPNEBConvergenceStatus::ModelNoiseFloor:
              return "model_noise_floor";
            case gpr::neb::GPNEBConvergenceStatus::NotConverged:
              break;
            }
            return "not_converged";
          },
          "How the band converged: 'force_tolerance', 'model_noise_floor' "
          "or 'not_converged'.")
      .def_ro("oracle_calls", &gpr::neb::GPNEBResult::oracle_calls)
      .def_ro("prior_observations", &gpr::neb::GPNEBResult::prior_observations)
      .def_ro("oracle_calls_endpoints",
              &gpr::neb::GPNEBResult::oracle_calls_endpoints)
      .def_ro("oracle_calls_initial",
              &gpr::neb::GPNEBResult::oracle_calls_initial)
      .def_ro("oracle_calls_outer", &gpr::neb::GPNEBResult::oracle_calls_outer)
      .def_ro("oracle_calls_validation",
              &gpr::neb::GPNEBResult::oracle_calls_validation)
      .def_prop_ro(
          "oracle_calls_to_convergence",
          [](const gpr::neb::GPNEBResult &self) {
            return self.oracle_calls_to_convergence();
          },
          "Oracle evaluations of the search. The index certificate "
          "is not included; that count is n_certificate_calls.")
      .def_ro("certified", &gpr::neb::GPNEBResult::force_stop_certified,
              "True when the band index certificate holds.")
      .def_ro("index", &gpr::neb::GPNEBResult::index_negative,
              "Negative-mode count of the band index certificate. 0 when "
              "none was stored.")
      .def_ro("n_certificate_calls",
              &gpr::neb::GPNEBResult::force_stop_certificate_calls,
              "True oracle evaluations the band index certificate spent. "
              "Not part of oracle_calls_to_convergence.")
      .def_ro("index_checked", &gpr::neb::GPNEBResult::index_checked,
              "The vibrational-index gate ran on this result.")
      .def_ro(
          "index_refused", &gpr::neb::GPNEBResult::index_refused,
          "A force-quiet point failed the index-1 gate, and no budget remains "
          "or the band shows no way on.")
      .def_ro(
          "index_continue", &gpr::neb::GPNEBResult::index_continue,
          "The gate stepped the climbing image; the caller resumes the search.")
      .def_ro("index_unresolved", &gpr::neb::GPNEBResult::index_unresolved,
              "The `index_unresolved` member of `GPNEBResult`.")
      .def_ro("index_resolution", &gpr::neb::GPNEBResult::index_resolution,
              "The `index_resolution` member of `GPNEBResult`.")
      .def_ro("index_gate_true_calls",
              &gpr::neb::GPNEBResult::index_gate_true_calls,
              "True-surface force evaluations spent by the gate.")
      .def_ro("fixed_theta_refreshes",
              &gpr::neb::GPNEBResult::fixed_theta_refreshes,
              "The `fixed_theta_refreshes` member of `GPNEBResult`.")
      .def_ro("returned_true_force",
              &gpr::neb::GPNEBResult::returned_true_force,
              "Oracle force, in the stopping norm, at the geometry in "
              "`max_energy_image`.")
      .def_ro("force_stop_hand_off",
              &gpr::neb::GPNEBResult::force_stop_hand_off,
              "The climbing image and any measured stencil are the saddle "
              "stage's starting point.")
      .def_ro(
          "force_stop_deferred", &gpr::neb::GPNEBResult::force_stop_deferred,
          "The saddle owns the index. This stage did not measure a stencil.")
      .def_ro("force_stop_inconclusive",
              &gpr::neb::GPNEBResult::force_stop_inconclusive,
              "The stencil was measured and did not resolve an index.")
      .def_ro("force_stop_displacement",
              &gpr::neb::GPNEBResult::force_stop_displacement,
              "The `force_stop_displacement` member of `GPNEBResult`.")
      .def_ro("force_stop_center_reused",
              &gpr::neb::GPNEBResult::force_stop_center_reused,
              "The `force_stop_center_reused` member of `GPNEBResult`.")
      .def_ro("force_stop_wall_s", &gpr::neb::GPNEBResult::force_stop_wall_s,
              "The `force_stop_wall_s` member of `GPNEBResult`.")
      .def_ro("force_stop_negative_upper",
              &gpr::neb::GPNEBResult::force_stop_negative_upper,
              "A bound that fixed the index (certifyAdaptiveStencilIndex).")
      .def_ro("force_stop_positive_lower",
              &gpr::neb::GPNEBResult::force_stop_positive_lower,
              "A bound that fixed the index (certifyAdaptiveStencilIndex).")
      .def_ro("force_stop_negative_pair_upper",
              &gpr::neb::GPNEBResult::force_stop_negative_pair_upper,
              "A bound that fixed the index (certifyAdaptiveStencilIndex).")
      .def_ro("force_stop_refinement_recorded",
              &gpr::neb::GPNEBResult::force_stop_refinement_recorded,
              "The `force_stop_refinement_recorded` member of `GPNEBResult`.")
      .def_ro(
          "force_stop_refinement_higher_order",
          &gpr::neb::GPNEBResult::force_stop_refinement_higher_order,
          "The `force_stop_refinement_higher_order` member of `GPNEBResult`.")
      .def_ro("hssvd_factorizations",
              &gpr::neb::GPNEBResult::hssvd_factorizations,
              "Stable-basis factorizations performed by the band GP.")
      .def_ro("cholesky_factorizations",
              &gpr::neb::GPNEBResult::cholesky_factorizations,
              "Dense Cholesky factorizations of that GP's training covariance.")
      .def_ro("outer_iterations", &gpr::neb::GPNEBResult::outer_iterations)
      .def_ro("max_energy_image", &gpr::neb::GPNEBResult::max_energy_image)
      .def_ro("barrier_energy", &gpr::neb::GPNEBResult::barrier_energy)
      .def_ro("reverse_barrier_energy",
              &gpr::neb::GPNEBResult::reverse_barrier_energy,
              "Reverse barrier, E_saddle - E_product (image[N-1]).")
      .def_ro("ci_barrier_energy", &gpr::neb::GPNEBResult::ci_barrier_energy,
              "The band's own saddle, retained when dimer refinement later "
              "overwrites barrier_energy / reverse_barrier_energy with the "
              "refined saddle's.")
      .def_ro("ci_reverse_barrier_energy",
              &gpr::neb::GPNEBResult::ci_reverse_barrier_energy,
              "The band's own reverse barrier, retained when dimer refinement "
              "overwrites reverse_barrier_energy.")
      .def_ro("max_force_history", &gpr::neb::GPNEBResult::max_force_history)
      .def_prop_ro(
          "path",
          [](gpr::neb::GPNEBResult &self) -> gpr::neb::NEBPath * {
            return self.path.get();
          },
          nb::rv_policy::reference_internal,
          "The relaxed NEB path (NEBPath instance).")
      .def(
          "image_energies",
          [](const gpr::neb::GPNEBResult &self) -> Eigen::VectorXd {
            if (!self.path)
              return Eigen::VectorXd();
            const int n = self.path->numImages();
            Eigen::VectorXd out(n);
            for (int i = 0; i < n; ++i) {
              out[i] = self.path->image(i).energy;
            }
            return out;
          },
          "Return the per-image energies as a 1D numpy array.")
      .def(
          "image_positions",
          [](const gpr::neb::GPNEBResult &self, int i) -> Eigen::VectorXd {
            if (!self.path)
              return Eigen::VectorXd();
            check_image_index(i, self.path->numImages());
            return self.path->image(i).positions;
          },
          "i"_a, "Return the positions of image i as a 1D numpy array.")
      .def(
          "prefactor",
          [](const gpr::neb::GPNEBResult &self, HtstPoint point) {
            const int index = static_cast<int>(point);
            if (index < GPR_HTST_REACTANT || index > GPR_HTST_PRODUCT ||
                !self.harmonic_halves[static_cast<std::size_t>(index)])
              raise_gpridge("UnsupportedError",
                            "this search did not compute a prefactor half "
                            "for this point");
            const htst::Half &stored =
                *self.harmonic_halves[static_cast<std::size_t>(index)];
            return padded(stored, stored.n_coords);
          },
          "point"_a,
          "The HTST half this search computed at point. It stays with the "
          "result when a later search replaces the thread's last halves.");

  m.def(
      "status_name",
      [](int status) -> std::string { return gpr_status_name(status); },
      "status"_a, "Short static name of a GPR_* status code.");

  nb::enum_<gpr_hssvd_backend_t>(
      m, "HssvdBackend", nb::is_arithmetic(),
      "Posterior solver on gpr_model_config_t.use_hssvd_backend. "
      "Default keeps the library HS-SVD selection.")
      .value("Default", GPR_HSSVD_BACKEND_DEFAULT)
      .value("Hssvd", GPR_HSSVD_BACKEND_HSSVD)
      .value("Cholesky", GPR_HSSVD_BACKEND_CHOLESKY);

  nb::enum_<gpr::optim::VibrationalStencil>(
      m, "VibrationalStencil", nb::is_arithmetic(),
      "Coordinates a true-oracle Hessian stencil displaces, or block-Lanczos "
      "certification.")
      .value("Full", gpr::optim::VibrationalStencil::Full)
      .value("Vibrational", gpr::optim::VibrationalStencil::Vibrational)
      .value("Lanczos", gpr::optim::VibrationalStencil::Lanczos);

  nb::enum_<gpr::neb::PeriodicBandInitial>(
      m, "PeriodicBandInitial", nb::is_arithmetic(),
      "Initial path construction for periodic local bands.")
      .value("Linear", gpr::neb::PeriodicBandInitial::Linear)
      .value("Idpp", gpr::neb::PeriodicBandInitial::Idpp)
      .value("Sidpp", gpr::neb::PeriodicBandInitial::Sidpp);

  nb::class_<gpr_local_band_config_t>(
      m, "LocalBandConfig",
      "Local-band configuration mirroring gpr_local_band_config_t.")
      .def("__init__",
           [](gpr_local_band_config_t *self) {
             new (self)
                 gpr_local_band_config_t(gpr_local_band_config_defaults());
           })
      .def_rw("fraction", &gpr_local_band_config_t::fraction)
      .def_rw("radius", &gpr_local_band_config_t::radius)
      .def_rw("window", &gpr_local_band_config_t::window)
      .def_rw("trust", &gpr_local_band_config_t::trust)
      .def_rw("inner_max", &gpr_local_band_config_t::inner_max)
      .def_rw("refit_iters", &gpr_local_band_config_t::refit_iters)
      .def_rw("inner_tol_factor", &gpr_local_band_config_t::inner_tol_factor)
      .def_rw("phase", &gpr_local_band_config_t::phase)
      .def_rw("refit_every", &gpr_local_band_config_t::refit_every)
      .def_rw("noise", &gpr_local_band_config_t::noise)
      .def_rw("pair_cutoff", &gpr_local_band_config_t::pair_cutoff)
      .def_rw("pair_spacing", &gpr_local_band_config_t::pair_spacing)
      .def_rw("far_trust", &gpr_local_band_config_t::far_trust)
      .def_rw("far_refresh", &gpr_local_band_config_t::far_refresh)
      .def_rw("initial_sweep", &gpr_local_band_config_t::initial_sweep)
      .def_rw("batch", &gpr_local_band_config_t::batch)
      .def_rw("batch_growth", &gpr_local_band_config_t::batch_growth)
      .def_rw("batch_max", &gpr_local_band_config_t::batch_max)
      .def_rw("sweep_images", &gpr_local_band_config_t::sweep_images)
      .def_rw("jacobi", &gpr_local_band_config_t::jacobi)
      .def_rw("grow_radius", &gpr_local_band_config_t::grow_radius)
      .def_rw("safeguard", &gpr_local_band_config_t::safeguard)
      .def_rw("keep_memory", &gpr_local_band_config_t::keep_memory)
      .def_rw("residual", &gpr_local_band_config_t::residual)
      .def_rw("pair_split", &gpr_local_band_config_t::pair_split)
      .def_rw("pair_tail_refresh", &gpr_local_band_config_t::pair_tail_refresh)
      .def_rw("cycles", &gpr_local_band_config_t::cycles)
      .def_rw("sweep", &gpr_local_band_config_t::sweep)
      .def_rw("force_stop_certificate",
              &gpr_local_band_config_t::force_stop_certificate)
      .def_rw("vibrational_stencil",
              &gpr_local_band_config_t::vibrational_stencil,
              "0 measures every coordinate. 1 measures the vibrational "
              "directions. 2 runs block-Lanczos index certification. "
              "Any other value is rejected.")
      .def_rw("certificate_step", &gpr_local_band_config_t::certificate_step);

  nb::class_<gpr_periodic_band_config_t>(
      m, "PeriodicBandConfig",
      "Periodic local-band configuration mirroring gpr_periodic_band_config_t.")
      .def("__init__",
           [](gpr_periodic_band_config_t *self) {
             new (self) gpr_periodic_band_config_t(
                 gpr_periodic_band_config_defaults());
           })
      .def_rw("fmax", &gpr_periodic_band_config_t::fmax)
      .def_rw("spring_constant", &gpr_periodic_band_config_t::spring_constant)
      .def_rw("max_move", &gpr_periodic_band_config_t::max_move)
      .def_rw("steps", &gpr_periodic_band_config_t::steps)
      .def_rw("climb", &gpr_periodic_band_config_t::climb)
      .def_rw("initial", &gpr_periodic_band_config_t::initial)
      .def_rw("seed", &gpr_periodic_band_config_t::seed)
      .def_rw("verbose", &gpr_periodic_band_config_t::verbose)
      .def_rw("convergence_norm",
              &gpr_periodic_band_config_t::convergence_norm);

  m.def(
      "neb_request_index_certificate",
      [](bool enable, double step) {
        if (!std::isfinite(step) || step < 0.0)
          raise_gpridge("InvalidArgumentError",
                        "certificate step must be finite and non-negative");
        const int rc = gpr_neb_request_index_certificate(enable ? 1 : 0, step);
        if (rc != GPR_SUCCESS)
          raise_for_c_status(rc);
      },
      "enable"_a, "step"_a = 0.0,
      "Request that the next NEB search on this thread certify the stopped "
      "band.\n\n"
      "On the periodic band searches a nonzero step takes precedence over\n"
      "LocalBandConfig.certificate_step.");

  m.def(
      "neb_request_sidpp",
      [](bool enable) {
        const int rc = gpr_neb_request_sidpp(enable ? 1 : 0);
        if (rc != GPR_SUCCESS)
          raise_for_c_status(rc);
      },
      "enable"_a,
      "Select SIDPP or classic IDPP for the next NEB search on this thread.\n\n"
      "The periodic band searches take the initializer from\n"
      "PeriodicBandConfig.initial alone, so the request has no effect on\n"
      "them. gp_neb and run_ocineb take theirs from GPNEBConfig.use_sidpp;\n"
      "they discard a pending SIDPP request.");

  m.def(
      "neb_request_vibrational_stencil",
      [](int mode) {
        const int rc = gpr_neb_request_vibrational_stencil(mode);
        if (rc != GPR_SUCCESS)
          raise_for_c_status(rc);
      },
      "mode"_a,
      "Stencil of the next non-local NEB search on this thread.\n\n"
      "0 measures every coordinate. 1 measures the vibrational directions\n"
      "and can resolve a borderline mode that 0 leaves unresolved. 2 runs\n"
      "rgsaddle block-Lanczos index certification. A local\n"
      "or periodic band takes LocalBandConfig.vibrational_stencil instead.\n"
      "gp_neb and run_ocineb take GPNEBConfig.vibrational_stencil and\n"
      "discard a pending request.");

  m.def(
      "neb_request_rgmin_method",
      [](const std::string &name) {
        const int rc = gpr_neb_request_rgmin_method(name.c_str());
        if (rc != GPR_SUCCESS)
          raise_for_c_status(rc);
      },
      "name"_a,
      "Status: rgmin method of the next RGMIN_OPT band on this thread.");

  m.def(
      "neb_request_restart",
      [](const std::string &path) {
        const int rc = gpr_neb_request_restart(path.c_str());
        if (rc != GPR_SUCCESS)
          raise_for_c_status(rc);
      },
      "path"_a, "Status: restart the next band from this archive.");

  m.def(
      "build_report", []() { return std::string(gpr_build_report()); },
      "Library version, the commit when the build recorded one, and the "
      "versions of the linked libraries.");

  m.def(
      "tile_threads", []() { return gpr_tile_threads(); },
      "Requested kernel-tile threads.");

  m.def(
      "set_tile_threads",
      [](int threads) {
        const int rc = gpr_set_tile_threads(threads);
        if (rc != GPR_SUCCESS)
          raise_for_c_status(rc);
      },
      "threads"_a, "Status: kernel tile threads.");

  nb::class_<NamedPotential>(m, "NamedPotential")
      .def(nb::init<const std::string &, const std::string &>(), "name"_a,
           "parameters"_a)
      .def(
          "energy",
          [](NamedPotential &pot,
             nb::ndarray<const double, nb::numpy> positions,
             nb::ndarray<const int, nb::numpy> atomic_nrs,
             nb::ndarray<const double, nb::numpy> box) {
            if (positions.size() == 0 || positions.size() % 3 != 0)
              throw std::invalid_argument(
                  "positions length must be a positive multiple of 3");
            const int n_atoms = static_cast<int>(positions.size() / 3);
            if (atomic_nrs.size() < static_cast<std::size_t>(n_atoms) ||
                box.size() < 9)
              throw std::invalid_argument(
                  "atomic numbers and a 9-vector box are required");
            std::vector<double> force(positions.size(), 0.0);
            double energy = 0.0;
            const int rc = gpr_potential_force(
                pot.handle, n_atoms, positions.data(), atomic_nrs.data(),
                force.data(), &energy, nullptr, box.data());
            if (rc != GPR_SUCCESS)
              raise_for_c_status(rc);
            return energy;
          },
          "positions"_a, "atomic_nrs"_a, "box"_a);

  m.def(
      "potential_from_name",
      [](const std::string &name, const std::string &parameters) {
        return std::make_unique<NamedPotential>(name, parameters);
      },
      "name"_a, "parameters"_a,
      "Status: a named rgpot potential or a runtime engine library.");

  m.def(
      "minimize_potential",
      [](NamedPotential &pot, nb::ndarray<const int, nb::numpy> atomic_nrs,
         nb::ndarray<const double, nb::numpy> box,
         nb::ndarray<const double, nb::numpy> x_init,
         const gpr::AtomsConfiguration &atoms, int max_iter) {
        if (x_init.size() == 0 || x_init.size() % 3 != 0)
          throw std::invalid_argument(
              "x_init length must be a positive multiple of 3");
        CAtomsPtr raw = make_c_atoms_from_config(atoms);
        gpr_minimize_config_t cfg = gpr_minimize_config_defaults();
        cfg.max_iter = max_iter;
        cfg.verbose = 0;
        std::vector<double> x_final(x_init.size());
        std::vector<double> g_final(x_init.size());
        double energy = 0.0;
        int converged = 0;
        int calls = 0;
        const int rc = gpr_minimize_potential(
            pot.handle, atomic_nrs.data(), box.data(), x_init.data(),
            static_cast<int>(x_init.size()), raw.get(), &cfg, x_final.data(),
            &energy, g_final.data(), &converged, &calls);
        if (rc != GPR_SUCCESS)
          raise_for_c_status(rc);
        return nb::make_tuple(x_final, energy, g_final, converged != 0, calls);
      },
      "pot"_a, "atomic_nrs"_a, "box"_a, "x_init"_a, "atoms"_a, "max_iter"_a,
      "Status: gp_minimize on a named potential.");

  m.def(
      "neb_search_potential",
      [](pot::PotentialWrapper &potential,
         nb::ndarray<const int, nb::numpy> atomic_numbers,
         nb::ndarray<const double, nb::numpy> box,
         const Eigen::VectorXd &initial, const Eigen::VectorXd &final_state,
         int n_images, std::optional<gpr::neb::GPNEBConfig> config_in)
          -> gpr::neb::GPNEBResult {
        const gpr::neb::GPNEBConfig config =
            std::move(config_in).value_or(gpr::neb::GPNEBConfig{});
        const gpr::capi::detail::NebRequestScope request_scope;
        if (initial.size() <= 0 || initial.size() != final_state.size())
          raise_gpridge("InvalidArgumentError",
                        "initial and final_state must be non-empty and match");
        const int n_coords = static_cast<int>(initial.size());
        if (n_coords % 3 != 0 ||
            static_cast<int>(atomic_numbers.size()) != n_coords / 3)
          raise_gpridge("InvalidArgumentError",
                        "atomic_numbers length must equal n_coords / 3");
        if (box.size() != 9)
          raise_gpridge("InvalidArgumentError", "box must have 9 elements");
        PyCPotCtx pot_ctx{&potential, nullptr, {}};
        CPotentialPtr cpot(gpr_potential_from_force_with_uncertainty(
                               py_c_pot_trampoline, &pot_ctx),
                           &gpr_potential_destroy);
        if (!cpot)
          raise_for_c_status(gpr_last_status());
        const int stencil_rc = gpr_neb_request_vibrational_stencil(
            static_cast<int>(config.vibrational_stencil));
        if (stencil_rc != GPR_SUCCESS)
          raise_for_c_status(stencil_rc);
        const gpr_neb_config_t c_cfg = to_c_neb_config(config);
        std::vector<int> atomic_numbers_packed;
        std::vector<double> box_packed;
        const int *atomic_numbers_ptr =
            borrow_ndarray_packed(atomic_numbers, atomic_numbers_packed);
        const double *box_ptr = borrow_ndarray_packed(box, box_packed);
        gpr_neb_t raw = nullptr;
        {
          nb::gil_scoped_release release;
          raw = gpr_neb_search_potential(
              cpot.get(), atomic_numbers_ptr, box_ptr, initial.data(),
              final_state.data(), n_coords, n_images, &c_cfg);
        }
        if (!raw) {
          if (!pot_ctx.message.empty())
            raise_for_c_status(GPR_ERR_ORACLE, pot_ctx.message);
          raise_for_c_status(gpr_last_status());
        }
        return neb_result_from_c(raw, n_coords);
      },
      "potential"_a, "atomic_numbers"_a, "box"_a, "initial"_a, "final_state"_a,
      "n_images"_a, "config"_a = nb::none(),
      "Run gpr_neb_search_potential through a PotentialWrapper.");

  m.def(
      "neb_search_gp_potential",
      [](pot::PotentialWrapper &potential,
         const gpr::AtomsConfiguration &atoms_config,
         const Eigen::VectorXd &initial, const Eigen::VectorXd &final_state,
         int n_images, std::optional<gpr::neb::GPNEBConfig> config_in,
         nb::object box, nb::object gp_params) -> gpr::neb::GPNEBResult {
        const gpr::neb::GPNEBConfig config =
            std::move(config_in).value_or(gpr::neb::GPNEBConfig{});
        const gpr::capi::detail::NebRequestScope request_scope;
        if (initial.size() <= 0 || initial.size() != final_state.size())
          raise_gpridge("InvalidArgumentError",
                        "initial and final_state must be non-empty and match");
        const int n_coords = static_cast<int>(initial.size());
        CAtomsPtr catoms = make_c_atoms_from_config(atoms_config);
        std::array<double, 9> box_arr{};
        const double *box_ptr = nullptr;
        if (!box.is_none()) {
          box_arr = extract_box_9(box);
          box_ptr = box_arr.data();
        }
        gpr_model_config_t mcfg = gpr_model_config_defaults();
        if (gp_params.is_none()) {
          // gpr_neb_search_gp's NULL model uses these, not the dimer
          // defaults stored by gpr_model_config_defaults(). Matching them
          // keeps the solver flag as the only change.
          mcfg.sigma2 = 1e-4;
          mcfg.jitter_sigma2 = 1e-4;
          mcfg.tol_func = 1e-3;
          mcfg.tol_sol = 1e-3;
        } else {
          auto p = make_input_parameters(nb::cast<nb::dict>(gp_params));
          mcfg.sigma2 = p.sigma2.value;
          mcfg.jitter_sigma2 = p.jitter_sigma2.value;
          mcfg.magn_sigma2 = p.magnSigma2.value;
          mcfg.const_sigma2 = p.constSigma2.value;
          mcfg.prior_mu = p.prior_mu.value;
          mcfg.prior_nu = p.prior_nu.value;
          mcfg.prior_s2 = p.prior_s2.value;
          mcfg.max_iter = p.max_iter.value;
          mcfg.tol_func = p.tolerance_func.value;
          mcfg.tol_sol = p.tolerance_sol.value;
          mcfg.report_level = p.report_level.value;
        }
        mcfg.use_hssvd_backend = config.use_hssvd_solver
                                     ? GPR_HSSVD_BACKEND_HSSVD
                                     : GPR_HSSVD_BACKEND_CHOLESKY;
        const gpr_model_config_t *mptr = &mcfg;
        PyCPotCtx pot_ctx{&potential, nullptr, {}};
        CPotentialPtr cpot(gpr_potential_from_force_with_uncertainty(
                               py_c_pot_trampoline, &pot_ctx),
                           &gpr_potential_destroy);
        if (!cpot)
          raise_for_c_status(gpr_last_status());
        const int stencil_rc = gpr_neb_request_vibrational_stencil(
            static_cast<int>(config.vibrational_stencil));
        if (stencil_rc != GPR_SUCCESS)
          raise_for_c_status(stencil_rc);
        const gpr_neb_config_t c_cfg = to_c_neb_config(config);
        gpr_neb_t raw = nullptr;
        {
          nb::gil_scoped_release release;
          raw = gpr_neb_search_gp_potential(
              cpot.get(), catoms.get(), box_ptr, mptr, initial.data(),
              final_state.data(), n_coords, n_images, &c_cfg);
        }
        if (!raw) {
          if (!pot_ctx.message.empty())
            raise_for_c_status(GPR_ERR_ORACLE, pot_ctx.message);
          raise_for_c_status(gpr_last_status());
        }
        return neb_result_from_c(raw, n_coords);
      },
      "potential"_a, "atoms_config"_a, "initial"_a, "final_state"_a,
      "n_images"_a, "config"_a = nb::none(), "box"_a = nb::none(),
      "gp_params"_a = nb::none(),
      "Run gpr_neb_search_gp_potential through a PotentialWrapper.");

  m.def(
      "neb_search_local",
      [](nb::callable py_oracle, const Eigen::VectorXd &initial,
         const Eigen::VectorXd &final_state, int n_images,
         nb::object atoms_config, nb::object box, nb::object config,
         nb::object local_config, nb::object gp,
         nb::object init_data) -> gpr::neb::GPNEBResult {
        const gpr::capi::detail::NebRequestScope request_scope;
        if (initial.size() <= 0 || initial.size() != final_state.size())
          raise_gpridge("InvalidArgumentError",
                        "initial and final_state must be non-empty and match");
        const int n_coords = static_cast<int>(initial.size());
        CAtomsPtr catoms(nullptr, &gpr_atoms_destroy);
        if (!atoms_config.is_none())
          catoms = make_c_atoms_from_config(
              nb::cast<const gpr::AtomsConfiguration &>(atoms_config));
        std::array<double, 9> box_arr{};
        const double *box_ptr = nullptr;
        if (!box.is_none()) {
          box_arr = extract_box_9(box);
          box_ptr = box_arr.data();
        }
        gpr_neb_config_t c_cfg = gpr_neb_config_defaults();
        const gpr_neb_config_t *cfg_ptr = nullptr;
        if (!config.is_none()) {
          c_cfg =
              to_c_neb_config(nb::cast<const gpr::neb::GPNEBConfig &>(config));
          cfg_ptr = &c_cfg;
        }
        gpr_local_band_config_t c_loc = gpr_local_band_config_defaults();
        const gpr_local_band_config_t *loc_ptr = nullptr;
        if (!local_config.is_none()) {
          c_loc = nb::cast<const gpr_local_band_config_t &>(local_config);
          loc_ptr = &c_loc;
        } else if (!config.is_none()) {
          c_loc.vibrational_stencil =
              static_cast<int>(nb::cast<const gpr::neb::GPNEBConfig &>(config)
                                   .vibrational_stencil);
          loc_ptr = &c_loc;
        }
        PyCOracleCtx ctx{std::move(py_oracle), nullptr, {}};
        bool seeded = false;
        const auto seed = pythonGpSeed(gp, init_data, seeded);
        gpr_neb_t raw = nullptr;
        {
          nb::gil_scoped_release release;
          raw = seeded ? gpr::capi::searchLocalWithState(
                             py_c_oracle_trampoline, &ctx, catoms.get(),
                             box_ptr, initial.data(), final_state.data(),
                             n_coords, n_images, cfg_ptr, loc_ptr, &seed)
                       : gpr_neb_search_local(
                             py_c_oracle_trampoline, &ctx, catoms.get(),
                             box_ptr, initial.data(), final_state.data(),
                             n_coords, n_images, cfg_ptr, loc_ptr);
        }
        if (!raw) {
          if (!ctx.message.empty())
            raise_for_c_status(GPR_ERR_ORACLE, ctx.message);
          raise_for_c_status(gpr_last_status());
        }
        return neb_result_from_c(raw, n_coords);
      },
      "oracle"_a, "initial"_a, "final_state"_a, "n_images"_a = 8,
      "atoms_config"_a = nb::none(), "box"_a = nb::none(),
      "config"_a = nb::none(), "local_config"_a = nb::none(),
      "gp"_a = nb::none(), "init_data"_a = nb::none(),
      "Run gpr_neb_search_local with optional atoms_config, box, config, and "
      "LocalBandConfig. gp and init_data seed the search.");

  m.def(
      "neb_search_local_potential",
      [](pot::PotentialWrapper &potential, const Eigen::VectorXd &initial,
         const Eigen::VectorXd &final_state, int n_images,
         nb::object atomic_numbers, nb::object box, nb::object atoms_config,
         nb::object config, nb::object local_config) -> gpr::neb::GPNEBResult {
        const gpr::capi::detail::NebRequestScope request_scope;
        if (initial.size() <= 0 || initial.size() != final_state.size())
          raise_gpridge("InvalidArgumentError",
                        "initial and final_state must be non-empty and match");
        const int n_coords = static_cast<int>(initial.size());
        CAtomsPtr catoms(nullptr, &gpr_atoms_destroy);
        if (!atoms_config.is_none())
          catoms = make_c_atoms_from_config(
              nb::cast<const gpr::AtomsConfiguration &>(atoms_config));
        std::vector<int> z;
        const int *z_ptr = nullptr;
        if (!atomic_numbers.is_none()) {
          auto z_nd =
              nb::cast<nb::ndarray<const int, nb::numpy>>(atomic_numbers);
          z.resize(z_nd.size());
          copy_ndarray_packed(z_nd, z.data());
          z_ptr = z.data();
        }
        std::array<double, 9> box_arr{};
        const double *box_ptr = nullptr;
        if (!box.is_none()) {
          box_arr = extract_box_9(box);
          box_ptr = box_arr.data();
        }
        gpr_neb_config_t c_cfg = gpr_neb_config_defaults();
        const gpr_neb_config_t *cfg_ptr = nullptr;
        if (!config.is_none()) {
          c_cfg =
              to_c_neb_config(nb::cast<const gpr::neb::GPNEBConfig &>(config));
          cfg_ptr = &c_cfg;
        }
        gpr_local_band_config_t c_loc = gpr_local_band_config_defaults();
        const gpr_local_band_config_t *loc_ptr = nullptr;
        if (!local_config.is_none()) {
          c_loc = nb::cast<const gpr_local_band_config_t &>(local_config);
          loc_ptr = &c_loc;
        } else if (!config.is_none()) {
          c_loc.vibrational_stencil =
              static_cast<int>(nb::cast<const gpr::neb::GPNEBConfig &>(config)
                                   .vibrational_stencil);
          loc_ptr = &c_loc;
        }
        PyCPotCtx pot_ctx{&potential, nullptr, {}};
        CPotentialPtr cpot(gpr_potential_from_force_with_uncertainty(
                               py_c_pot_trampoline, &pot_ctx),
                           &gpr_potential_destroy);
        if (!cpot)
          raise_for_c_status(gpr_last_status());
        gpr_neb_t raw = nullptr;
        {
          nb::gil_scoped_release release;
          raw = gpr_neb_search_local_potential(
              cpot.get(), z_ptr, box_ptr, catoms.get(), initial.data(),
              final_state.data(), n_coords, n_images, cfg_ptr, loc_ptr);
        }
        if (!raw) {
          if (!pot_ctx.message.empty())
            raise_for_c_status(GPR_ERR_ORACLE, pot_ctx.message);
          raise_for_c_status(gpr_last_status());
        }
        return neb_result_from_c(raw, n_coords);
      },
      "potential"_a, "initial"_a, "final_state"_a, "n_images"_a = 8,
      "atomic_numbers"_a = nb::none(), "box"_a = nb::none(),
      "atoms_config"_a = nb::none(), "config"_a = nb::none(),
      "local_config"_a = nb::none(),
      "Run gpr_neb_search_local_potential through a PotentialWrapper.");

  m.def(
      "neb_search_periodic",
      [](nb::callable py_oracle, const Eigen::VectorXd &initial,
         const Eigen::VectorXd &final_state, int n_images,
         nb::object atoms_config, nb::object box, nb::object periodic_config,
         nb::object local_config, nb::object gp,
         nb::object init_data) -> gpr::neb::GPNEBResult {
        const gpr::capi::detail::NebRequestScope request_scope;
        if (initial.size() <= 0 || initial.size() != final_state.size())
          raise_gpridge("InvalidArgumentError",
                        "initial and final_state must be non-empty and match");
        const int n_coords = static_cast<int>(initial.size());
        CAtomsPtr catoms(nullptr, &gpr_atoms_destroy);
        if (!atoms_config.is_none())
          catoms = make_c_atoms_from_config(
              nb::cast<const gpr::AtomsConfiguration &>(atoms_config));
        std::array<double, 9> box_arr{};
        const double *box_ptr = nullptr;
        if (!box.is_none()) {
          box_arr = extract_box_9(box);
          box_ptr = box_arr.data();
        }
        gpr_periodic_band_config_t c_per = gpr_periodic_band_config_defaults();
        const gpr_periodic_band_config_t *per_ptr = nullptr;
        if (!periodic_config.is_none()) {
          c_per = nb::cast<const gpr_periodic_band_config_t &>(periodic_config);
          per_ptr = &c_per;
        }
        gpr_local_band_config_t c_loc = gpr_local_band_config_defaults();
        const gpr_local_band_config_t *loc_ptr = nullptr;
        if (!local_config.is_none()) {
          c_loc = nb::cast<const gpr_local_band_config_t &>(local_config);
          loc_ptr = &c_loc;
        }
        PyCOracleCtx ctx{std::move(py_oracle), nullptr, {}};
        bool seeded = false;
        const auto seed = pythonGpSeed(gp, init_data, seeded);
        gpr_neb_t raw = nullptr;
        {
          nb::gil_scoped_release release;
          raw = seeded ? gpr::capi::searchPeriodicWithState(
                             py_c_oracle_trampoline, &ctx, catoms.get(),
                             box_ptr, initial.data(), final_state.data(),
                             n_coords, n_images, per_ptr, loc_ptr, &seed)
                       : gpr_neb_search_periodic(
                             py_c_oracle_trampoline, &ctx, catoms.get(),
                             box_ptr, initial.data(), final_state.data(),
                             n_coords, n_images, per_ptr, loc_ptr);
        }
        if (!raw) {
          if (!ctx.message.empty())
            raise_for_c_status(GPR_ERR_ORACLE, ctx.message);
          raise_for_c_status(gpr_last_status());
        }
        return neb_result_from_c(raw, n_coords);
      },
      "oracle"_a, "initial"_a, "final_state"_a, "n_images"_a = 8,
      "atoms_config"_a = nb::none(), "box"_a = nb::none(),
      "periodic_config"_a = nb::none(), "local_config"_a = nb::none(),
      "gp"_a = nb::none(), "init_data"_a = nb::none(),
      "Run gpr_neb_search_periodic with optional atoms_config, box, "
      "PeriodicBandConfig, and LocalBandConfig. gp and init_data seed the "
      "search.");

  m.def(
      "neb_search_periodic_potential",
      [](pot::PotentialWrapper &potential, const Eigen::VectorXd &initial,
         const Eigen::VectorXd &final_state, int n_images,
         nb::object atomic_numbers, nb::object box, nb::object atoms_config,
         nb::object periodic_config,
         nb::object local_config) -> gpr::neb::GPNEBResult {
        const gpr::capi::detail::NebRequestScope request_scope;
        if (initial.size() <= 0 || initial.size() != final_state.size())
          raise_gpridge("InvalidArgumentError",
                        "initial and final_state must be non-empty and match");
        const int n_coords = static_cast<int>(initial.size());
        CAtomsPtr catoms(nullptr, &gpr_atoms_destroy);
        if (!atoms_config.is_none())
          catoms = make_c_atoms_from_config(
              nb::cast<const gpr::AtomsConfiguration &>(atoms_config));
        std::vector<int> z;
        const int *z_ptr = nullptr;
        if (!atomic_numbers.is_none()) {
          auto z_nd =
              nb::cast<nb::ndarray<const int, nb::numpy>>(atomic_numbers);
          z.resize(z_nd.size());
          copy_ndarray_packed(z_nd, z.data());
          z_ptr = z.data();
        }
        std::array<double, 9> box_arr{};
        const double *box_ptr = nullptr;
        if (!box.is_none()) {
          box_arr = extract_box_9(box);
          box_ptr = box_arr.data();
        }
        gpr_periodic_band_config_t c_per = gpr_periodic_band_config_defaults();
        const gpr_periodic_band_config_t *per_ptr = nullptr;
        if (!periodic_config.is_none()) {
          c_per = nb::cast<const gpr_periodic_band_config_t &>(periodic_config);
          per_ptr = &c_per;
        }
        gpr_local_band_config_t c_loc = gpr_local_band_config_defaults();
        const gpr_local_band_config_t *loc_ptr = nullptr;
        if (!local_config.is_none()) {
          c_loc = nb::cast<const gpr_local_band_config_t &>(local_config);
          loc_ptr = &c_loc;
        }
        PyCPotCtx pot_ctx{&potential, nullptr, {}};
        CPotentialPtr cpot(gpr_potential_from_force_with_uncertainty(
                               py_c_pot_trampoline, &pot_ctx),
                           &gpr_potential_destroy);
        if (!cpot)
          raise_for_c_status(gpr_last_status());
        gpr_neb_t raw = nullptr;
        {
          nb::gil_scoped_release release;
          raw = gpr_neb_search_periodic_potential(
              cpot.get(), z_ptr, box_ptr, catoms.get(), initial.data(),
              final_state.data(), n_coords, n_images, per_ptr, loc_ptr);
        }
        if (!raw) {
          if (!pot_ctx.message.empty())
            raise_for_c_status(GPR_ERR_ORACLE, pot_ctx.message);
          raise_for_c_status(gpr_last_status());
        }
        return neb_result_from_c(raw, n_coords);
      },
      "potential"_a, "initial"_a, "final_state"_a, "n_images"_a = 8,
      "atomic_numbers"_a = nb::none(), "box"_a = nb::none(),
      "atoms_config"_a = nb::none(), "periodic_config"_a = nb::none(),
      "local_config"_a = nb::none(),
      "Run gpr_neb_search_periodic_potential through a PotentialWrapper.");

  nb::class_<PolicyState>(
      m, "PolicyState",
      "Read-only search state passed to a training policy. iteration counts "
      "inner surrogate steps for minimize (shared across oracle and "
      "hyperparameter-retraining hooks) and outer iterations for NEB and "
      "dimer. positions and hyperparameters are copies. hyperparameters is "
      "empty when the search has no posterior yet.")
      .def_ro("kind", &PolicyState::kind)
      .def_ro("role", &PolicyState::role)
      .def_ro("iteration", &PolicyState::iteration)
      .def_ro("oracle_calls", &PolicyState::oracle_calls)
      .def_ro("training_size", &PolicyState::training_size)
      .def_ro("hyperparameter_refits", &PolicyState::hyperparameter_refits)
      .def_ro("image_index", &PolicyState::image_index)
      .def_ro("posterior_variance", &PolicyState::posterior_variance)
      .def_ro("force_variance", &PolicyState::force_variance)
      .def_ro("trust_radius", &PolicyState::trust_radius)
      .def_ro("distance_to_training", &PolicyState::distance_to_training)
      .def_ro("engine_would_call_oracle",
              &PolicyState::engine_would_call_oracle)
      .def_ro("engine_would_retrain", &PolicyState::engine_would_retrain)
      .def_ro("engine_would_rebuild_factor",
              &PolicyState::engine_would_rebuild_factor)
      .def_ro("within_trust", &PolicyState::within_trust)
      .def_ro("surrogate_proposes_stop", &PolicyState::surrogate_proposes_stop)
      .def_prop_ro(
          "positions", [](const PolicyState &state) { return state.positions; },
          "Copy of the candidate coordinates, or an empty vector.")
      .def_prop_ro(
          "hyperparameters",
          [](const PolicyState &state) { return state.hyperparameters; },
          "Copy of the packed hyperparameters, or an empty vector.");

  nb::class_<PolicyCandidate>(
      m, "PolicyCandidate",
      "One measured row offered to select_training_points.")
      .def_ro("positions", &PolicyCandidate::positions)
      .def_ro("energy", &PolicyCandidate::energy)
      .def_ro("gradient", &PolicyCandidate::gradient)
      .def_ro("posterior_variance", &PolicyCandidate::posterior_variance);

  // The actual entry point. Wraps the C++ NEBOracle in a Python
  // callable that takes a 1D positions array and returns a
  // (float energy, 1D gradient array) pair. Releases the GIL during
  // the inner-loop call so Python potentials can be threaded if they
  // hold the GIL only inside the user code.
  m.def(
      "gp_neb",
      [](nb::callable py_oracle, const Eigen::VectorXd &initial,
         const Eigen::VectorXd &final_state, int n_images,
         std::optional<gpr::neb::GPNEBConfig> config_in, nb::object gp_params,
         nb::object atoms_config, nb::object policy, nb::object gp,
         nb::object init_data) -> gpr::neb::GPNEBResult {
        gpr::neb::GPNEBConfig config =
            std::move(config_in).value_or(gpr::neb::GPNEBConfig{});
        const gpr::capi::detail::NebRequestScope request_scope;
        std::optional<gpr::InputParameters> search_params;
        std::optional<gpr::AtomsConfiguration> search_atoms;
        if (!gp_params.is_none())
          search_params = make_input_parameters(nb::cast<nb::dict>(gp_params));
        if (!atoms_config.is_none())
          search_atoms = nb::cast<gpr::AtomsConfiguration>(atoms_config);
        const auto layout = prepare_band_layout(config, search_atoms, initial);
        const Eigen::VectorXd band_initial = layout.pack(initial);
        const Eigen::VectorXd band_final = layout.pack(final_state);
        // Synthesize gp_setup callback when params + atoms_config
        // are supplied; required for the GP-OIE branch to build its
        // internal surrogate.
        if (search_params && search_atoms) {
          auto a_cfg = *search_atoms;
          auto built = *search_params;
          const int scalapack_block_size = config.scalapack_block_size;
          const int scalapack_nprow = config.scalapack_nprow;
          config.gp_setup =
              [built, a_cfg, scalapack_block_size,
               scalapack_nprow](gpr::InputParameters &out_params,
                                gpr::AtomsConfiguration &out_cfg) {
                out_params = built;
                if (scalapack_block_size > 0)
                  out_params.scalapack_block_size.value = scalapack_block_size;
                if (scalapack_nprow > 0)
                  out_params.scalapack_nprow.value = scalapack_nprow;
                out_cfg = a_cfg;
              };
        }
        auto policy_holder = hold_policy(std::move(policy));
        if (policy_holder)
          config.training_policy = &(*policy_holder);
        // By reference: copying an nb::callable changes its reference count,
        // and the search copies this function with the GIL released.
        gpr::neb::NEBOracle cpp_oracle =
            [&py_oracle](const Eigen::VectorXd &pos)
            -> std::pair<double, Eigen::VectorXd> {
          nb::gil_scoped_acquire acquire;
          return nb::cast<std::pair<double, Eigen::VectorXd>>(py_oracle(pos));
        };
        cpp_oracle = band_oracle(std::move(cpp_oracle), layout);
        bool seeded = false;
        const auto seed =
            pack_band_seed(pythonGpSeed(gp, init_data, seeded), layout);
        gpr::neb::ActiveLearningSession session;
        gpr::neb::ActiveLearningSession *session_ptr = nullptr;
        if (seeded) {
          session.gp_setup = config.gp_setup;
          gpr::io::seedSession(session, seed, seed.has_pair_kernel,
                               band_initial.size());
          session_ptr = &session;
        }
        const htst::SearchRequest request = htst::takeSearchRequest();
        htst::lastSearchHalves() = {};
        if (search_atoms)
          htst::validateSearchRequest(request, *search_atoms,
                                      band_initial.size());
        htst::EvaluationRecord record;
        const gpr::neb::NEBOracle search_oracle =
            recording_oracle(cpp_oracle, record, request.enabled, layout);
        htst::GradientOracle prefactor_gradient;
        if (request.enabled)
          prefactor_gradient = [&cpp_oracle](const Eigen::VectorXd &x) {
            return cpp_oracle(x).second;
          };
        {
          nb::gil_scoped_release release;
          gpr::neb::GPNEBResult result =
              gpr::neb::gpNEB(search_oracle, band_initial, band_final, n_images,
                              config, session_ptr);
          store_band_halves(record, band_initial, band_final, result,
                            search_params, search_atoms, prefactor_gradient,
                            request);
          result.harmonic_halves = htst::lastSearchHalves();
          unpack_band_result(result, layout, config);
          return result;
        }
      },
      "oracle"_a, "initial"_a, "final_state"_a, "n_images"_a,
      "config"_a = nb::none(), "gp_params"_a = nb::none(),
      "atoms_config"_a = nb::none(), "policy"_a = nb::none(),
      "gp"_a = nb::none(), "init_data"_a = nb::none(),
      "Run the gpr::neb::gpNEB driver.\n\n"
      "Parameters\n"
      "----------\n"
      "oracle : callable(positions: 1D ndarray) -> (energy: float,\n"
      "                                              gradient: 1D ndarray)\n"
      "    The expensive force/energy callback. Called once per oracle\n"
      "    eval inside the GP-AIE loop.\n"
      "initial, final_state : 1D ndarray, len 3*N_atoms\n"
      "    Reactant + product positions (minimised on the same\n"
      "    PES the oracle returns).\n"
      "n_images : int\n"
      "    Number of intermediate images (excluding endpoints).\n"
      "config : GPNEBConfig, optional\n"
      "    Uses GPNEBConfig field initializers, not the gprn CLI defaults.\n"
      "    Flip uncertainty_mode + use_psis_laplace + use_delta_method +\n"
      "    rff_features to step through the layered chain.\n\n"
      "Returns\n"
      "-------\n"
      "GPNEBResult\n"
      "    Holds .converged, .oracle_calls, .barrier_energy, and the\n"
      "    relaxed .path of NEBImages.");

  // OCINEB: GP-NEB with the interleaved MMF dimer-burst phase. The
  // plain gp_neb() driver leaves the per-outer-iter hook null, so the
  // dimer phase never engages -- the chain plateaus just above the
  // force tolerance instead of being driven home by the dimer. The
  // run_ocineb() entry point installs the OCINEB controller hook so
  // the dimer fires once the climbing image is active and the chain
  // force is in the MMF window.
  nb::class_<gpr::neb::OCINEBConfig>(
      m, "OCINEBConfig", "Configuration for the OCINEB MMF dimer-burst phase.")
      .def(nb::init<>())
      .def_rw("use_mmf", &gpr::neb::OCINEBConfig::use_mmf)
      .def_rw("rg_minmode_dimer", &gpr::neb::OCINEBConfig::rg_minmode_dimer,
              "RgMinMode dimer for the climbing-image burst. Default "
              "false keeps AtomicDimer. When true the burst binds "
              "RgMinMode::kOciBurstKind (Dimer, not Lanczos).")
      .def_rw("trigger_force", &gpr::neb::OCINEBConfig::trigger_force)
      .def_rw("trigger_factor", &gpr::neb::OCINEBConfig::trigger_factor)
      .def_rw("max_steps", &gpr::neb::OCINEBConfig::max_steps)
      .def_rw("alignment_cos_tol", &gpr::neb::OCINEBConfig::alignment_cos_tol)
      .def_rw("force_tolerance", &gpr::neb::OCINEBConfig::force_tolerance)
      .def_rw("dimer_max_phases", &gpr::neb::OCINEBConfig::dimer_max_phases)
      .def_rw("dimer_max_inner_iter",
              &gpr::neb::OCINEBConfig::dimer_max_inner_iter)
      .def_rw("dimer_max_rot_iter", &gpr::neb::OCINEBConfig::dimer_max_rot_iter)
      .def_rw("dimer_eval_image1", &gpr::neb::OCINEBConfig::dimer_eval_image1)
      .def_rw("keep_force_improving_burst",
              &gpr::neb::OCINEBConfig::keep_force_improving_burst)
      .def_rw("initial_orient", &gpr::neb::OCINEBConfig::initial_orient)
      .def_rw("perturb_along_tangent",
              &gpr::neb::OCINEBConfig::perturb_along_tangent)
      .def_rw("max_burst_displacement",
              &gpr::neb::OCINEBConfig::max_burst_displacement)
      .def_rw("dimer_variance_tau_rel",
              &gpr::neb::OCINEBConfig::dimer_variance_tau_rel)
      .def_rw("dimer_variance_tau_abs",
              &gpr::neb::OCINEBConfig::dimer_variance_tau_abs)
      .def_rw("dimer_imspe_soft_threshold",
              &gpr::neb::OCINEBConfig::dimer_imspe_soft_threshold)
      .def_rw("dimer_imspe_history_size",
              &gpr::neb::OCINEBConfig::dimer_imspe_history_size);

  nb::class_<gpr::neb::OCINEBResult>(
      m, "OCINEBResult",
      "Result of a run_ocineb run: NEB summary + dimer accounting.")
      .def_ro("neb_result", &gpr::neb::OCINEBResult::neb_result)
      .def_ro("dimer_ran", &gpr::neb::OCINEBResult::dimer_ran)
      .def_ro("dimer_converged", &gpr::neb::OCINEBResult::dimer_converged)
      .def_ro("dimer_oracle_calls", &gpr::neb::OCINEBResult::dimer_oracle_calls)
      .def_ro("mmf_bursts", &gpr::neb::OCINEBResult::mmf_bursts)
      .def_ro("barrier_energy", &gpr::neb::OCINEBResult::barrier_energy)
      .def_ro(
          "ci_index_evaluated", &gpr::neb::OCINEBResult::ci_index_evaluated,
          "Climbing-image index certificate (see certifyClimbingImageIndex).")
      .def_ro("refinements", &gpr::neb::OCINEBResult::refinements,
              "Number of band refinements (image doublings) folded into this "
              "result.")
      .def_ro("band_certificate_evaluated",
              &gpr::neb::OCINEBResult::band_certificate_evaluated,
              "Band discretization certificate on the returned band (leak and "
              "chord-perpendicular residual at the climbing-image neighbours).")
      .def_ro("band_certificate_holds",
              &gpr::neb::OCINEBResult::band_certificate_holds,
              "Whether the band discretization certificate holds.")
      .def_ro("band_certificate_leak",
              &gpr::neb::OCINEBResult::band_certificate_leak,
              "Leak of the band discretization certificate at the "
              "climbing-image neighbours.")
      .def_ro("band_certificate_residual",
              &gpr::neb::OCINEBResult::band_certificate_residual,
              "Chord-perpendicular residual of the band discretization "
              "certificate at the climbing-image neighbours.")
      .def_ro("band_midpoint_evaluated",
              &gpr::neb::OCINEBResult::band_midpoint_evaluated,
              "Whether certifyBandMidpoints evaluated the returned band.")
      .def_ro("band_midpoint_holds",
              &gpr::neb::OCINEBResult::band_midpoint_holds,
              "Whether each segment midpoint energy upper bound is at most "
              "the climbing-image energy.")
      .def_ro("band_midpoint_excess",
              &gpr::neb::OCINEBResult::band_midpoint_excess,
              "Mean E_mid - E_ci (eV) on the segment with the highest "
              "energy upper bound.")
      .def_ro("band_midpoint_segment",
              &gpr::neb::OCINEBResult::band_midpoint_segment,
              "Index of the segment with the highest energy upper bound, "
              "or -1 when none.")
      .def_ro(
          "ci_index_certified", &gpr::neb::OCINEBResult::ci_index_certified,
          "Climbing-image index certificate (see certifyClimbingImageIndex).")
      .def_ro(
          "ci_index_attempts", &gpr::neb::OCINEBResult::ci_index_attempts,
          "Climbing-image index certificate (see certifyClimbingImageIndex).")
      .def_ro(
          "ci_index_oracle_calls",
          &gpr::neb::OCINEBResult::ci_index_oracle_calls,
          "Climbing-image index certificate (see certifyClimbingImageIndex).")
      .def_ro(
          "ci_index_curvature1", &gpr::neb::OCINEBResult::ci_index_curvature1,
          "Climbing-image index certificate (see certifyClimbingImageIndex).")
      .def_ro(
          "ci_index_curvature2", &gpr::neb::OCINEBResult::ci_index_curvature2,
          "Climbing-image index certificate (see certifyClimbingImageIndex).")
      .def_ro(
          "ci_index_verified", &gpr::neb::OCINEBResult::ci_index_verified,
          "Climbing-image index certificate (see certifyClimbingImageIndex).")
      .def_ro(
          "ci_index_residual1", &gpr::neb::OCINEBResult::ci_index_residual1,
          "Climbing-image index certificate (see certifyClimbingImageIndex).")
      .def_ro(
          "ci_index_residual2", &gpr::neb::OCINEBResult::ci_index_residual2,
          "Climbing-image index certificate (see certifyClimbingImageIndex).");

  m.def(
      "run_ocineb",
      [](nb::callable py_oracle, const Eigen::VectorXd &initial,
         const Eigen::VectorXd &final_state, int n_images,
         std::optional<gpr::neb::GPNEBConfig> config_in,
         std::optional<gpr::neb::OCINEBConfig> oci_config_in,
         nb::object gp_params, nb::object atoms_config, nb::object policy,
         nb::object gp, nb::object init_data) -> gpr::neb::OCINEBResult {
        gpr::neb::GPNEBConfig config =
            std::move(config_in).value_or(gpr::neb::GPNEBConfig{});
        gpr::neb::OCINEBConfig oci_config =
            std::move(oci_config_in).value_or(gpr::neb::OCINEBConfig{});
        const gpr::capi::detail::NebRequestScope request_scope;
        std::optional<gpr::InputParameters> search_params;
        std::optional<gpr::AtomsConfiguration> search_atoms;
        if (!gp_params.is_none())
          search_params = make_input_parameters(nb::cast<nb::dict>(gp_params));
        if (!atoms_config.is_none())
          search_atoms = nb::cast<gpr::AtomsConfiguration>(atoms_config);
        const auto layout = prepare_band_layout(config, search_atoms, initial);
        const Eigen::VectorXd band_initial = layout.pack(initial);
        const Eigen::VectorXd band_final = layout.pack(final_state);
        // gp_setup callback: required for the GP-OIE branch and
        // for the OCINEB dimer to build the per-image surrogate.
        if (search_params && search_atoms) {
          auto a_cfg = *search_atoms;
          auto built = *search_params;
          const int scalapack_block_size = config.scalapack_block_size;
          const int scalapack_nprow = config.scalapack_nprow;
          config.gp_setup =
              [built, a_cfg, scalapack_block_size,
               scalapack_nprow](gpr::InputParameters &out_params,
                                gpr::AtomsConfiguration &out_cfg) {
                out_params = built;
                if (scalapack_block_size > 0)
                  out_params.scalapack_block_size.value = scalapack_block_size;
                if (scalapack_nprow > 0)
                  out_params.scalapack_nprow.value = scalapack_nprow;
                out_cfg = a_cfg;
              };
        }
        auto policy_holder = hold_policy(std::move(policy));
        if (policy_holder)
          config.training_policy = &(*policy_holder);
        // By reference: copying an nb::callable changes its reference count,
        // and the search copies this function with the GIL released.
        gpr::neb::NEBOracle cpp_oracle =
            [&py_oracle](const Eigen::VectorXd &pos)
            -> std::pair<double, Eigen::VectorXd> {
          nb::gil_scoped_acquire acquire;
          return nb::cast<std::pair<double, Eigen::VectorXd>>(py_oracle(pos));
        };
        cpp_oracle = band_oracle(std::move(cpp_oracle), layout);
        const htst::SearchRequest request = htst::takeSearchRequest();
        htst::lastSearchHalves() = {};
        if (search_atoms)
          htst::validateSearchRequest(request, *search_atoms,
                                      band_initial.size());
        htst::EvaluationRecord record;
        const gpr::neb::NEBOracle search_oracle =
            recording_oracle(cpp_oracle, record, request.enabled, layout);
        htst::GradientOracle prefactor_gradient;
        if (request.enabled)
          prefactor_gradient = [&cpp_oracle](const Eigen::VectorXd &x) {
            return cpp_oracle(x).second;
          };
        // Session shared across the NEB + dimer phases.
        gpr::neb::ActiveLearningSession session;
        session.gp_setup = config.gp_setup;
        bool seeded = false;
        const auto seed =
            pack_band_seed(pythonGpSeed(gp, init_data, seeded), layout);
        if (seeded)
          gpr::io::seedSession(session, seed, seed.has_pair_kernel,
                               band_initial.size());
        {
          nb::gil_scoped_release release;
          // Refined variant so the bindings share the CLI's certificate-driven
          // band refinement; with config.band_refinement_max == 0 (default)
          // it is exactly runOCINEB.
          gpr::neb::OCINEBResult result = gpr::neb::runOCINEBRefined(
              search_oracle, band_initial, band_final, n_images, config,
              oci_config, session);
          result.neb_result.prior_observations = session.priorObservations();
          store_band_halves(record, band_initial, band_final, result.neb_result,
                            search_params, search_atoms, prefactor_gradient,
                            request);
          result.neb_result.harmonic_halves = htst::lastSearchHalves();
          unpack_band_result(result.neb_result, layout, config);
          return result;
        }
      },
      "oracle"_a, "initial"_a, "final_state"_a, "n_images"_a,
      "config"_a = nb::none(), "oci_config"_a = nb::none(),
      "gp_params"_a = nb::none(), "atoms_config"_a = nb::none(),
      "policy"_a = nb::none(), "gp"_a = nb::none(), "init_data"_a = nb::none(),
      "Run gpr::neb::runOCINEB -- GP-NEB with the interleaved MMF "
      "dimer-burst phase. Returns OCINEBResult.");

  // Worker budget, training products and build introspection
  m.def(
      "set_linalg_threads",
      [](int threads) {
        if (threads < 1)
          raise_gpridge("InvalidArgumentError",
                        "linalg threads must be at least 1");
        gpr::linalg::configureLinalgThreads(threads);
      },
      "threads"_a,
      "Set the worker budget per rank (gprn --linalg-threads).\n"
      "Call this before constructing models. Eigen and OpenBLAS use one\n"
      "thread per product. Workers share the tiles and panels of a\n"
      "factorization or solve. With OpenMP this also sets the team size\n"
      "for kernel and Hessian assembly.");
  m.def(
      "set_prior_mean_potential",
      [](const std::string &spec) {
        if (gpr_set_prior_mean_potential(spec.c_str()) != GPR_SUCCESS)
          raise_gpridge("InternalError", "prior mean potential was refused");
      },
      "spec"_a,
      "Thread-local rgpot potential used as the residual prior mean. "
      "Empty clears it. A search that builds its own model reads it.");
  m.def(
      "set_training_product",
      [](const std::string &spec) {
        nb::gil_scoped_release release;
        gpr::linalg::configureTrainingProductLibrary(spec);
      },
      "spec"_a,
      "Select the training-matrix product: '' for the native backend,\n"
      "'scheme2:fp64[...]' or 'scheme2:int8[...]' for a Scheme II engine\n"
      "(options :moduli=N :bits=B :provider=mkl|onednn|builtin|cuda\n"
      ":library=PATH), or the path of a product library. Raises ValueError\n"
      "for a malformed specification and RuntimeError when a library or\n"
      "provider cannot be loaded; the previous selection stays.");
  m.def("training_product_configured", &gpr::linalg::trainingProductConfigured,
        "True when a Scheme II engine or product library is selected.");
  m.def(
      "check_model_package",
      [](const std::string &path) {
        nb::gil_scoped_release release;
        pot::requireAotiPackageRunsOnHost(path);
      },
      "path"_a,
      "Raise RuntimeError, before anything loads it, when the AOTInductor\n"
      "package at path needs a CPU extension this host lacks.");
  m.def(
      "backend_name", []() -> std::string { return gpr_backend_name(); },
      "Compiled linear-algebra backend ('eigen', 'scalapack', ...).");
  m.def(
      "abi_report", []() { return gpr::abi::reportLines(); },
      "One '[startup] abi ...' line per native library: the ABI stamp of\n"
      "the header gpridge was built against, the stamp of the loaded\n"
      "library, and whether they agree.");
  m.def(
      "component_registry",
      []() {
        nb::list components;
        for (const auto &component : gpr::runtime::components()) {
          nb::dict item;
          item["name"] = component.name;
          item["version"] = component.version;
          item["role"] = component.role;
          item["load"] = component.load;
          item["path"] = component.path;
          item["sha256"] = component.sha256;
          item["verified"] = component.verified;
          components.append(std::move(item));
        }
        nb::dict record;
        record["canonical_json"] = gpr::runtime::manifestJson();
        record["sha256"] = gpr::runtime::manifestSha256();
        record["components"] = std::move(components);
        return record;
      },
      "Canonical runtime component registry, its SHA-256, and components.");
  m.def(
      "check_abi",
      []() {
        try {
          gpr::abi::requireAll();
        } catch (const std::exception &e) {
          raise_gpridge("ABIError", e.what());
        }
      },
      "Raise ABIError (a RuntimeError) naming both stamps when a loaded\n"
      "native library does not match the header gpridge was built against.");

  // --- Minimizer ---
  nb::enum_<gpr::optim::SecantHessianMethod>(
      m, "SecantHessianMethod",
      "True-gradient secant update. BFGS is rgmin_bfgs_hessian_update. "
      "The library refuses a pair when y·s or |sᵀ B s| is at most the "
      "absolute 1e-12 floor (code 9, RGMIN_HESSIAN_CURVATURE_REFUSED), and "
      "that refusal does not move the reference. A repeated "
      "relation can still be accepted when a pair is already stored, the "
      "residual is inside the relative resolution, and y·s is positive, "
      "without calling the library. BFGS is the only method a minimization "
      "Newton seed accepts. SR1 is rgmin_sr1_hessian_update and refuses "
      "when |δᵀs| is at most 1e-12 or below 1e-8 ‖δ‖ ‖s‖ (code 9, "
      "RGMIN_HESSIAN_CURVATURE_REFUSED). Bofill is "
      "rgsaddle_hessian_bofill: Powell symmetric Broyden plus the symmetric "
      "rank-one term, and it uses the linked librgsaddle.")
      .value("BFGS", gpr::optim::SecantHessianMethod::BFGS,
             "rgmin BFGS update. The library refuses when y·s or |sᵀ B s| "
             "is at most 1e-12 (code 9, RGMIN_HESSIAN_CURVATURE_REFUSED). "
             "A repeated positive y·s relation can still be accepted "
             "without that call.")
      .value("SR1", gpr::optim::SecantHessianMethod::SR1,
             "rgmin symmetric rank-one update. Refused when |δᵀs| is at "
             "most 1e-12 or below 1e-8 ‖δ‖ ‖s‖ (code 9, "
             "RGMIN_HESSIAN_CURVATURE_REFUSED).")
      .value("Bofill", gpr::optim::SecantHessianMethod::Bofill,
             "Powell symmetric Broyden plus the symmetric rank-one term, "
             "through rgsaddle_hessian_bofill. Uses the linked librgsaddle. "
             "Default.");

  nb::enum_<gpr::optim::SecantSeedStatus>(
      m, "SecantSeedStatus",
      "Why a secant Newton step was or was not used. Seeded means the factor "
      "was applied. NoAcceptedPair means the secant has no accepted pair. "
      "DimensionMismatch means the secant and the model differ in size. "
      "NoResolvedCurvature means the measured span has no resolved curvature. "
      "NoCurrentDirection means the caller has no usable direction. "
      "NotPositiveDefinite means the factor was refused and the step follows "
      "the surrogate gradient.")
      .value("Seeded", gpr::optim::SecantSeedStatus::Seeded)
      .value("NoAcceptedPair", gpr::optim::SecantSeedStatus::NoAcceptedPair)
      .value("DimensionMismatch",
             gpr::optim::SecantSeedStatus::DimensionMismatch)
      .value("NoResolvedCurvature",
             gpr::optim::SecantSeedStatus::NoResolvedCurvature)
      .value("NoCurrentDirection",
             gpr::optim::SecantSeedStatus::NoCurrentDirection)
      .value("NotPositiveDefinite",
             gpr::optim::SecantSeedStatus::NotPositiveDefinite);

  nb::class_<gpr::optim::SecantHessianConfig>(
      m, "SecantHessianConfig",
      "True-force secant curvature for gp_minimize. Every switch is off by "
      "default. quadratic_prior_mean installs the accepted secant as the GP "
      "prior mean and requires a finite oracle energy at the reference "
      "geometry; a non-finite energy raises rather than keeping the previous "
      "geometry's energy.")
      .def(nb::init<>())
      .def_rw("method", &gpr::optim::SecantHessianConfig::method,
              "Secant update. Default Bofill.")
      .def_rw("consistency_check",
              &gpr::optim::SecantHessianConfig::consistency_check,
              "Compare the GP Hessian action with the secant and buy one "
              "forward force probe on mismatch.")
      .def_rw("quadratic_prior_mean",
              &gpr::optim::SecantHessianConfig::quadratic_prior_mean,
              "Use the accepted secant quadratic as the GP prior mean. "
              "Requires a finite oracle energy at the reference geometry.")
      .def_rw("seed_curvature",
              &gpr::optim::SecantHessianConfig::seed_curvature,
              "Seed the surrogate Newton step from the secant. Minimization "
              "accepts only BFGS.")
      .def_rw("consistency_relative_tolerance",
              &gpr::optim::SecantHessianConfig::consistency_relative_tolerance,
              "Relative directional mismatch at which the secant and the GP "
              "Hessian action disagree. Default 0.25.")
      .def_rw("finite_difference_step",
              &gpr::optim::SecantHessianConfig::finite_difference_step,
              "One-sided true-force displacement bought after a consistency "
              "mismatch. Default 1e-3.");

  nb::class_<gpr::optim::MinimizationConfig>(
      m, "MinimizationConfig",
      "Configuration for GP-accelerated geometry minimization. max_iter bounds "
      "outer surrogate-relaxation cycles of up to max_inner_steps inner "
      "surrogate steps each (default 200, must be >= 1).")
      .def(nb::init<>())
      .def_rw("trust_radius", &gpr::optim::MinimizationConfig::trust_radius)
      .def_rw("conv_tol", &gpr::optim::MinimizationConfig::conv_tol)
      .def_rw("max_iter", &gpr::optim::MinimizationConfig::max_iter)
      .def_rw("max_inner_steps",
              &gpr::optim::MinimizationConfig::max_inner_steps)
      .def_rw("max_oracle_calls",
              &gpr::optim::MinimizationConfig::max_oracle_calls)
      .def_rw("gp_train_iter", &gpr::optim::MinimizationConfig::gp_train_iter)
      .def_rw("n_initial_perturb",
              &gpr::optim::MinimizationConfig::n_initial_perturb)
      .def_rw("perturb_scale", &gpr::optim::MinimizationConfig::perturb_scale)
      .def_rw("max_move", &gpr::optim::MinimizationConfig::max_move)
      .def_rw("max_training_points",
              &gpr::optim::MinimizationConfig::max_training_points)
      .def_rw("fps_history", &gpr::optim::MinimizationConfig::fps_history)
      .def_rw("jitter_sigma2", &gpr::optim::MinimizationConfig::jitter_sigma2)
      .def_rw("use_hssvd_solver",
              &gpr::optim::MinimizationConfig::use_hssvd_solver)
      .def_rw("verbose", &gpr::optim::MinimizationConfig::verbose)
      .def_rw("seed", &gpr::optim::MinimizationConfig::seed)
      .def_prop_rw(
          "secant",
          [](gpr::optim::MinimizationConfig &config)
              -> gpr::optim::SecantHessianConfig & { return config.secant; },
          [](gpr::optim::MinimizationConfig &config,
             const gpr::optim::SecantHessianConfig &value) {
            config.secant = value;
          },
          nb::rv_policy::reference_internal,
          "True-force secant curvature. Every member is off by default.");

  nb::class_<gpr::optim::MinimizationResult>(
      m, "MinimizationResult",
      "Result of gp_minimize. x_final, e_final, and g_final are an exact "
      "oracle evaluation at x_final; total_iterations counts inner surrogate "
      "steps taken across outer cycles.")
      .def_ro("x_final", &gpr::optim::MinimizationResult::x_final,
              "x_final, e_final and g_final are exact oracle values from an "
              "evaluation at x_final (never surrogate predictions or "
              "merged/averaged session rows).")
      .def_ro("e_final", &gpr::optim::MinimizationResult::e_final,
              "x_final, e_final and g_final are exact oracle values from an "
              "evaluation at x_final (never surrogate predictions or "
              "merged/averaged session rows).")
      .def_ro("g_final", &gpr::optim::MinimizationResult::g_final,
              "x_final, e_final and g_final are exact oracle values from an "
              "evaluation at x_final (never surrogate predictions or "
              "merged/averaged session rows).")
      .def_ro("converged", &gpr::optim::MinimizationResult::converged,
              "When converged, they are an oracle evaluation whose gradient "
              "norm is below conv_tol; otherwise they are the lowest-energy "
              "finite oracle evaluation of the run.")
      .def_ro("oracle_calls", &gpr::optim::MinimizationResult::oracle_calls,
              "The `oracle_calls` member of `MinimizationResult`.")
      .def_ro("prior_observations",
              &gpr::optim::MinimizationResult::prior_observations,
              "Rows supplied by the caller. They are not included in "
              "oracle_calls.")
      .def_ro("total_iterations",
              &gpr::optim::MinimizationResult::total_iterations,
              "Inner surrogate steps taken across outer cycles.")
      .def_ro("secant_pairs", &gpr::optim::MinimizationResult::secant_pairs,
              "Accepted true-force secant pairs.")
      .def_ro("secant_update_failures",
              &gpr::optim::MinimizationResult::secant_update_failures,
              "Moved geometries whose secant update was refused.")
      .def_ro("finite_difference_hvp_calls",
              &gpr::optim::MinimizationResult::finite_difference_hvp_calls,
              "Forward force probes bought after a secant consistency "
              "mismatch.")
      .def_ro("secant_curvature_seed_steps",
              &gpr::optim::MinimizationResult::secant_curvature_seed_steps,
              "Inner steps that applied a secant Newton factor.")
      .def_ro("secant_curvature_seed_refusals",
              &gpr::optim::MinimizationResult::secant_curvature_seed_refusals,
              "Inner steps whose secant Newton factor was refused. The step "
              "then follows the surrogate gradient.")
      .def_ro("last_secant_seed_status",
              &gpr::optim::MinimizationResult::last_secant_seed_status,
              "Status of the latest secant Newton seed. NoAcceptedPair until "
              "a seed is attempted.")
      .def_ro("last_secant_relative_error",
              &gpr::optim::MinimizationResult::last_secant_relative_error,
              "Relative mismatch of the latest secant consistency comparison. "
              "NaN when no comparison was made.")
      .def_ro("energy_trajectory",
              &gpr::optim::MinimizationResult::energy_trajectory,
              "The `energy_trajectory` member of `MinimizationResult`.");

  m.def(
      "minimize_request_max_inner_steps",
      [](int max_inner_steps) {
        const int rc = gpr_minimize_request_max_inner_steps(max_inner_steps);
        if (rc != GPR_SUCCESS)
          raise_for_c_status(rc);
      },
      "max_inner_steps"_a,
      "Set the inner surrogate L-BFGS step cap for the next C API\n"
      "gpr_minimize call on this thread (must be >= 1). gp_minimize reads\n"
      "MinimizationConfig.max_inner_steps directly and discards any request\n"
      "pending when it starts.");

  m.def(
      "gp_minimize",
      [](nb::callable py_oracle, const Eigen::VectorXd &x_init,
         const gpr::AtomsConfiguration &atoms_config,
         std::optional<gpr::optim::MinimizationConfig> config_in,
         nb::object policy, nb::object gp,
         nb::object init_data) -> gpr::optim::MinimizationResult {
        const gpr::optim::MinimizationConfig config =
            std::move(config_in).value_or(gpr::optim::MinimizationConfig{});
        try {
          gpr::optim::requireMinimizationLayout();
        } catch (const std::exception &e) {
          raise_gpridge("ABIError", e.what());
        }
        // minimize_request_max_inner_steps belongs to a C-API search and must
        // not reach a later C search on this thread.
        const gpr::capi::detail::MinimizeRequestScope request_scope;
        auto policy_holder = hold_policy(std::move(policy));
        // By reference: copying an nb::callable changes its reference count,
        // and the search copies this function with the GIL released.
        gpr::optim::OracleFn cpp_oracle = [&py_oracle](const Eigen::VectorXd &x)
            -> std::pair<double, Eigen::VectorXd> {
          nb::gil_scoped_acquire acquire;
          return nb::cast<std::pair<double, Eigen::VectorXd>>(py_oracle(x));
        };
        bool seeded = false;
        const auto seed = pythonGpSeed(gp, init_data, seeded);
        const gpr::policy::TrainingPolicy *policy_ptr =
            policy_holder ? &(*policy_holder) : nullptr;
        const htst::SearchRequest request = htst::takeSearchRequest();
        htst::lastSearchHalves() = {};
        htst::validateSearchRequest(request, atoms_config, x_init.size());
        htst::EvaluationRecord record;
        const gpr::optim::OracleFn search_oracle =
            recording_oracle(cpp_oracle, record, request.enabled);
        const htst::GradientOracle prefactor_gradient =
            request.enabled ? python_gradient(py_oracle)
                            : htst::GradientOracle{};
        {
          nb::gil_scoped_release release;
          gpr::optim::MinimizationResult result = gpr::optim::gp_minimize(
              search_oracle, x_init, atoms_config, config, policy_ptr,
              seeded ? &seed.observations : nullptr,
              seeded && seed.has_pair_kernel ? &seed : nullptr);
          if (request.enabled) {
            htst::lastSearchHalves()[GPR_HTST_REACTANT] =
                htst::minimumHalf(record, result.x_final, atoms_config,
                                  prefactor_gradient, request);
          }
          return result;
        }
      },
      "oracle"_a, "x_init"_a, "atoms_config"_a, "config"_a = nb::none(),
      "policy"_a = nb::none(), "gp"_a = nb::none(), "init_data"_a = nb::none(),
      "Run GP-accelerated geometry minimization. policy is a training "
      "policy, or None for the engine's own decisions. gp and init_data "
      "are prior observations and are not counted as oracle calls. A "
      "prior row is not an energy_trajectory entry.");

  // --- Harmonic (Vineyard) prefactors ---
  m.def(
      "htst_half_from_hessian",
      [](const Eigen::MatrixXd &hessian, const Eigen::VectorXd &x,
         htst::Kind kind, std::optional<HtstOptions> options_in,
         std::optional<Eigen::VectorXd> masses) {
        const HtstOptions options = options_in.value_or(HtstOptions{});
        if (hessian.rows() != x.size() || hessian.cols() != x.size())
          raise_gpridge("InvalidArgumentError",
                        "hessian must be n_coords x n_coords");
        return padded(htst::fromHessian(hessian, x, kind, options.core(masses)),
                      x.size());
      },
      "hessian"_a, "x"_a, "kind"_a, "options"_a = nb::none(),
      "masses"_a = nb::none(),
      "HTST half of a caller-supplied Hessian (source MEASURED).");

  m.def(
      "htst_half",
      [](const Eigen::VectorXd &x, htst::Kind kind,
         gpr::GaussianProcessRegression *model, nb::object oracle,
         std::optional<HtstOptions> options_in,
         std::optional<Eigen::VectorXd> masses) {
        const HtstOptions options = options_in.value_or(HtstOptions{});
        const bool needs_model = options.mode != htst::Mode::Measured;
        if (needs_model && model == nullptr)
          raise_gpridge("InvalidArgumentError", "this mode needs a model");
        if (needs_model && model->fittedObservations().R.rows() == 0)
          raise_gpridge("NotTrainedError",
                        "model not trained; call optimize() first");
        if (needs_model && x.size() != model->fittedObservations().R.cols())
          raise_gpridge("InvalidArgumentError",
                        "x must match the model's coordinate count");
        bool has_conditioned_hessian = false;
        if (needs_model && options.mode == htst::Mode::Refined &&
            oracle.is_none()) {
          Eigen::MatrixXd fixed_hessian;
          has_conditioned_hessian =
              model->findConditionedHessian(x, fixed_hessian);
        }
        const bool needs_oracle =
            options.mode != htst::Mode::Surrogate && !has_conditioned_hessian;
        if (needs_oracle && oracle.is_none())
          raise_gpridge("InvalidArgumentError", "this mode needs an oracle");
        const htst::GradientOracle gradient =
            !oracle.is_none() ? python_gradient(nb::cast<nb::callable>(oracle))
                              : htst::GradientOracle{};
        const htst::Options core = options.core(masses);
        if (options.mode == htst::Mode::Measured) {
          if (model != nullptr && masses && masses->size() > 0 &&
              model->fittedObservations().R.cols() > 0 &&
              x.size() != model->fittedObservations().R.cols())
            raise_gpridge("InvalidArgumentError",
                          "x must match the model's coordinate count");
          const htst::Options measured_options =
              model != nullptr ? htst::geometryOptions(
                                     core, model->getAtomsConfig(), x.size())
                               : core;
          return padded(htst::measured(gradient, x, kind, measured_options),
                        x.size());
        }
        if (options.mode == htst::Mode::Surrogate)
          return padded(htst::surrogate(*model, x, kind, core), x.size());
        return padded(htst::refined(*model, gradient, x, kind, core), x.size());
      },
      "x"_a, "kind"_a, "model"_a.none() = nb::none(), "oracle"_a = nb::none(),
      "options"_a = nb::none(), "masses"_a = nb::none(),
      "HTST half at x. REFINED starts from the model's posterior-mean "
      "Hessian and measures soft or uncertain directions with the oracle "
      "(x -> (energy, gradient)) until ln_sum moves less than tolerance; "
      "MEASURED central-differences the oracle, and a supplied model applies "
      "its geometry projection and mass rules as in REFINED and SURROGATE; "
      "SURROGATE uses the model alone. ln_sum_std is a probabilistic "
      "estimate, not a bound.");

  m.def(
      "htst_ln_prefactor",
      [](const htst::Half &minimum, const htst::Half &saddle) {
        const gpr_htst_half_t c_minimum = half_to_c(minimum);
        const gpr_htst_half_t c_saddle = half_to_c(saddle);
        double ln_nu = 0.0;
        double ln_nu_std = 0.0;
        const int rc =
            gpr_htst_ln_prefactor(&c_minimum, &c_saddle, &ln_nu, &ln_nu_std);
        if (rc != GPR_SUCCESS)
          raise_for_c_status(rc);
        return std::make_pair(ln_nu, ln_nu_std);
      },
      "minimum"_a, "saddle"_a,
      "(ln nu, std) = ln_sum(minimum) - ln_sum(saddle). Raises "
      "InvalidArgumentError unless both halves are usable, and "
      "UnitMismatchError when their omega_scale differ.");

  m.def(
      "request_prefactor",
      [](std::optional<HtstOptions> options,
         std::optional<Eigen::VectorXd> masses) {
        gpr_htst_options_t parsed = gpr_htst_options_defaults();
        parsed.mode = GPR_HTST_SURROGATE;
        if (options)
          parsed = options->c();
        const int rc = gpr_request_prefactor(
            &parsed, masses ? masses->data() : nullptr,
            masses ? static_cast<int>(masses->size()) : 0);
        if (rc != GPR_SUCCESS)
          raise_for_c_status(rc);
      },
      "options"_a = nb::none(), "masses"_a = nb::none(),
      "Opt this thread's later searches (gp_neb, run_ocineb, gp_minimize "
      "and the neb_search_* drivers, including local and periodic bands) "
      "into prefactor halves. Searches stay off until this call. None "
      "sets enabled = 1 and SURROGATE, which adds no oracle call.");

  m.def(
      "search_prefactor",
      [](HtstPoint point) {
        const int index = static_cast<int>(point);
        const auto &stored = htst::lastSearchHalves()[index];
        const int n_coords = stored ? stored->n_coords : 0;
        gpr_htst_half_t half{};
        half.struct_size = sizeof(half);
        std::vector<double> frequencies(static_cast<std::size_t>(n_coords));
        std::vector<int> measured(static_cast<std::size_t>(n_coords));
        const int rc = gpr_search_prefactor_checked(
            index, &half, n_coords ? frequencies.data() : nullptr,
            frequencies.size(), n_coords ? measured.data() : nullptr,
            measured.size(), n_coords);
        if (rc == GPR_ERR_UNSUPPORTED)
          raise_gpridge("UnsupportedError",
                        "no prefactor half was computed for this point by "
                        "this thread's last search (gp_neb and run_ocineb "
                        "need atoms_config)");
        if (rc != GPR_SUCCESS)
          raise_for_c_status(rc);
        htst::Half out = half_from_c(half, frequencies, measured);
        if (stored)
          out.message = stored->message;
        else if (out.status == htst::Status::Unavailable) {
          const char *err = gpr_last_error();
          if (err && *err)
            out.message = err;
        }
        return out;
      },
      "point"_a, "The HTST half of this thread's last search at point.");

  // --- Train-phase timing, serial mode, MPI/OpenMP/ABI introspection,
  //     and analytical C API potentials ---
  m.def(
      "save_gp_state",
      [](const std::string &path, const gpr::GaussianProcessRegression &gp,
         const gpr::Observation &observations,
         const gpr::AtomsConfiguration &atoms) {
        gpr::io::saveTrainedGpState(path, gp, observations, atoms);
      },
      "path"_a, "gp"_a, "observations"_a, "atoms"_a,
      "Write a trained GP to gp-state.npz.");
  m.def(
      "load_gp_observations",
      [](const std::string &path) {
        auto observations = gpr::io::loadTrainedGpState(path).observations;
        gpr::io::refuseNonFiniteSeedRows(observations);
        return observations;
      },
      "path"_a, "Read the observation rows of a gp-state.npz file.");
  m.def(
      "apply_saved_gp_state",
      [](gpr::GaussianProcessRegression &gp, const std::string &path) {
        const auto state = gpr::io::loadTrainedGpState(path);
        if (!state.has_pair_kernel || state.kernel_text.empty())
          throw std::runtime_error("gp-state.npz has no fitted kernel");
        if (!gpr::io::applyTrainedGpState(gp, state, gp.getAtomsConfig(), true))
          throw std::runtime_error(
              "saved GP kernel does not match this search; seed "
              "observations were loaded");
      },
      "gp"_a, "path"_a,
      "Install the fitted kernel of a gp-state.npz onto an initialized model.");
  m.def("train_phase_reset", &gpr_train_phase_reset,
        "Zero the train-phase wall-time accumulators.");
  m.def(
      "train_phase_read",
      []() {
        double factor_s = 0.0, solve_s = 0.0, eigen_s = 0.0, kernel_s = 0.0,
               hessian_s = 0.0;
        gpr_train_phase_read(&factor_s, &solve_s, &eigen_s, &kernel_s,
                             &hessian_s);
        nb::dict d;
        d["factor_s"] = factor_s;
        d["solve_s"] = solve_s;
        d["eigen_s"] = eigen_s;
        d["kernel_s"] = kernel_s;
        d["hessian_s"] = hessian_s;
        return d;
      },
      "Read the five train-phase wall-time accumulators.");
  m.def(
      "train_phase_read_leaves",
      []() {
        double setup_s = 0.0, descriptor_s = 0.0, posterior_s = 0.0,
               subset_s = 0.0, objective_s = 0.0, condition_s = 0.0,
               cache_s = 0.0, curvature_s = 0.0, energy_s = 0.0,
               schedule_s = 0.0;
        gpr_train_phase_read_leaves(
            &setup_s, &descriptor_s, &posterior_s, &subset_s, &objective_s,
            &condition_s, &cache_s, &curvature_s, &energy_s, &schedule_s);
        nb::dict d;
        d["setup_s"] = setup_s;
        d["descriptor_s"] = descriptor_s;
        d["posterior_s"] = posterior_s;
        d["subset_s"] = subset_s;
        d["objective_s"] = objective_s;
        d["condition_s"] = condition_s;
        d["cache_s"] = cache_s;
        d["curvature_s"] = curvature_s;
        d["energy_s"] = energy_s;
        d["schedule_s"] = schedule_s;
        return d;
      },
      "Read the ten train-phase leaf accumulators (including condition_s).");
  m.def(
      "build_info",
      []() {
        nb::dict info;
        info["sbom_sha256"] = GPR_SBOM_SHA256;
        info["source_date_epoch"] = GPR_SOURCE_DATE_EPOCH;
        info["version"] = gpr_version();
        return info;
      },
      "Digest and SOURCE_DATE_EPOCH compiled from gpr_sbom_digest.h.");
  m.def(
      "version_components",
      []() {
        int major = 0, minor = 0, patch = 0;
        gpr_version_components(&major, &minor, &patch);
        return std::make_tuple(major, minor, patch);
      },
      "Return (major, minor, patch) of the loaded library.");
  m.def(
      "abi_version",
      []() {
        int major = 0, minor = 0;
        gpr_abi_version(&major, &minor);
        return std::make_tuple(major, minor);
      },
      "Return (major, minor) of the loaded library's C ABI.");
  m.def(
      "backend_requires_mpi", []() { return gpr_backend_requires_mpi() != 0; },
      "True if the compiled linear-algebra backend requires MPI_Init.");
  m.def(
      "mpi_initialized", []() { return gpr_mpi_initialized() != 0; },
      "True if MPI_Init has been called.");
  m.def("mpi_world_rank", &gpr_mpi_world_rank,
        "MPI rank in MPI_COMM_WORLD, or 0 without MPI.");
  m.def("mpi_world_size", &gpr_mpi_world_size,
        "MPI size of MPI_COMM_WORLD, or 1 without MPI.");
  m.def("omp_max_threads", &gpr_omp_max_threads,
        "OpenMP thread budget for this process.");
  m.def(
      "potential_lj",
      [](const Eigen::VectorXd &positions, int n_atoms, double epsilon,
         double sigma) {
        if (n_atoms <= 0 || positions.size() != 3 * n_atoms) {
          raise_gpridge("InvalidArgumentError",
                        "positions must have length 3 * n_atoms");
        }
        double energy = 0.0;
        Eigen::VectorXd grad(3 * n_atoms);
        const int rc = gpr_potential_lj(positions.data(), n_atoms, epsilon,
                                        sigma, &energy, grad.data());
        if (rc != GPR_SUCCESS) {
          raise_gpridge("InvalidArgumentError", gpr_last_error_message());
        }
        return nb::make_tuple(energy, grad);
      },
      "positions"_a, "n_atoms"_a, "epsilon"_a = 1.0, "sigma"_a = 1.0,
      "Evaluate Lennard-Jones energy and gradient.");
  m.def(
      "potential_muller_brown",
      [](const Eigen::VectorXd &xy) {
        if (xy.size() != 2) {
          raise_gpridge("InvalidArgumentError",
                        "Muller-Brown expects 2 coordinates");
        }
        double energy = 0.0;
        Eigen::VectorXd grad(2);
        const int rc =
            gpr_potential_muller_brown(xy.data(), &energy, grad.data());
        if (rc != GPR_SUCCESS) {
          raise_gpridge("InvalidArgumentError", gpr_last_error_message());
        }
        return nb::make_tuple(energy, grad);
      },
      "xy"_a, "Evaluate Muller-Brown energy and gradient.");
  m.def(
      "potential_leps",
      [](const Eigen::VectorXd &r) {
        if (r.size() != 2) {
          raise_gpridge("InvalidArgumentError", "LEPS expects 2 coordinates");
        }
        double energy = 0.0;
        Eigen::VectorXd grad(2);
        const int rc = gpr_potential_leps(r.data(), &energy, grad.data());
        if (rc != GPR_SUCCESS) {
          raise_gpridge("InvalidArgumentError", gpr_last_error_message());
        }
        return nb::make_tuple(energy, grad);
      },
      "r"_a, "Evaluate LEPS collinear potential energy and gradient.");

  nb::enum_<gpr_bq_kernel_t>(
      m, "BQKernel",
      "Kernel family for scalar GP Bayesian quadrature (ABI 1.17).")
      .value("SE", GPR_BQ_KERNEL_SE)
      .value("Matern32Product", GPR_BQ_KERNEL_MATERN32_PRODUCT)
      .value("Matern52Product", GPR_BQ_KERNEL_MATERN52_PRODUCT)
      .value("Matern32Isotropic", GPR_BQ_KERNEL_MATERN32_ISOTROPIC)
      .value("Matern52Isotropic", GPR_BQ_KERNEL_MATERN52_ISOTROPIC);
  nb::enum_<gpr_bq_hyper_mode_t>(
      m, "BQHyperMode",
      "Hyperparameter treatment for Bayesian quadrature (ABI 1.17).")
      .value("Fixed", GPR_BQ_HYPER_FIXED)
      .value("ML", GPR_BQ_HYPER_ML)
      .value("MAP", GPR_BQ_HYPER_MAP)
      .value("TPMarginal", GPR_BQ_HYPER_TP_MARGINAL)
      .value("Marginalized", GPR_BQ_HYPER_MARGINALIZED);
  nb::enum_<gpr_bq_measure_kind_t>(m, "BQMeasure",
                                   "Integration measure. A uniform box is the "
                                   "Lebesgue integral divided by the volume.")
      .value("LebesgueBox", GPR_BQ_MEASURE_LEBESGUE_BOX)
      .value("UniformBox", GPR_BQ_MEASURE_UNIFORM_BOX)
      .value("Gaussian", GPR_BQ_MEASURE_GAUSSIAN);
  nb::enum_<gpr_bq_basis_t>(
      m, "BQBasis",
      "Bayes-Sard basis. GPR_BQ_BASIS_FOLLOW_CONFIG, the state of a new handle "
      "and of gpr_bq_set_basis(bq, -1), keeps the historical switch "
      "`use_prior_mean`: the constant basis when it is set, no basis "
      "otherwise.")
      .value("FollowConfig", GPR_BQ_BASIS_FOLLOW_CONFIG)
      .value("None_", GPR_BQ_BASIS_NONE)
      .value("Constant", GPR_BQ_BASIS_CONSTANT)
      .value("Affine", GPR_BQ_BASIS_AFFINE);

  nb::class_<gpr_bq_config_t>(
      m, "BQConfig",
      "Scalar GP and Bayesian quadrature configuration (ABI 1.17).")
      .def("__init__",
           [](gpr_bq_config_t *self) {
             new (self) gpr_bq_config_t(gpr_bq_config_defaults());
           })
      .def_rw("dimension", &gpr_bq_config_t::dimension)
      .def_rw("kernel", &gpr_bq_config_t::kernel)
      .def_rw("ard", &gpr_bq_config_t::ard)
      .def_rw("hyper_mode", &gpr_bq_config_t::hyper_mode)
      .def_rw("magn_sigma2", &gpr_bq_config_t::magn_sigma2)
      .def_rw("lengthscale", &gpr_bq_config_t::lengthscale)
      .def_rw("extra_sigma2", &gpr_bq_config_t::extra_sigma2)
      .def_rw("optimize_extra_sigma2", &gpr_bq_config_t::optimize_extra_sigma2)
      .def_rw("jitter_sigma2", &gpr_bq_config_t::jitter_sigma2)
      .def_rw("kappa_max", &gpr_bq_config_t::kappa_max)
      .def_rw("use_prior_mean", &gpr_bq_config_t::use_prior_mean)
      .def_rw("ls_prior_mu", &gpr_bq_config_t::ls_prior_mu)
      .def_rw("ls_prior_s2", &gpr_bq_config_t::ls_prior_s2)
      .def_rw("ls_prior_nu", &gpr_bq_config_t::ls_prior_nu)
      .def_rw("tp_hyperprior_a", &gpr_bq_config_t::tp_hyperprior_a)
      .def_rw("tp_hyperprior_b", &gpr_bq_config_t::tp_hyperprior_b)
      .def_rw("quad_nodes", &gpr_bq_config_t::quad_nodes)
      .def_rw("gl_max_panels", &gpr_bq_config_t::gl_max_panels)
      .def_rw("max_iter", &gpr_bq_config_t::max_iter)
      .def_rw("tol_func", &gpr_bq_config_t::tol_func)
      .def_rw("tol_sol", &gpr_bq_config_t::tol_sol)
      .def_rw("report_level", &gpr_bq_config_t::report_level)
      .def_rw("interpolate_candidate_noise",
              &gpr_bq_config_t::interpolate_candidate_noise);

  nb::class_<gpr_bq_integral_report_t>(
      m, "BQIntegralReport",
      "Posterior decomposition for a Bayesian quadrature integral.")
      .def_ro("mean", &gpr_bq_integral_report_t::mean)
      .def_ro("variance", &gpr_bq_integral_report_t::variance)
      .def_ro("std_dev", &gpr_bq_integral_report_t::std_dev)
      .def_ro("prior_integral_variance",
              &gpr_bq_integral_report_t::prior_integral_variance)
      .def_ro("explained_variance",
              &gpr_bq_integral_report_t::explained_variance)
      .def_ro("mean_shift_variance",
              &gpr_bq_integral_report_t::mean_shift_variance)
      .def_ro("aleatoric_variance",
              &gpr_bq_integral_report_t::aleatoric_variance)
      .def_ro("epistemic_variance",
              &gpr_bq_integral_report_t::epistemic_variance)
      .def_ro("hyperparameter_variance",
              &gpr_bq_integral_report_t::hyperparameter_variance)
      .def_ro("loo_calibration_scale",
              &gpr_bq_integral_report_t::loo_calibration_scale)
      .def_ro("tp_variance_scale", &gpr_bq_integral_report_t::tp_variance_scale)
      .def_ro("condition_number", &gpr_bq_integral_report_t::condition_number)
      .def_ro("effective_nugget", &gpr_bq_integral_report_t::effective_nugget)
      .def_ro("quadrature_models",
              &gpr_bq_integral_report_t::quadrature_models);
  nb::class_<gpr_bq_uncertainty_t>(
      m, "BQUncertainty",
      "Integral uncertainty split by source. `variance` is the historical "
      "report, including the leave-one-out factor.")
      .def_ro("mean", &gpr_bq_uncertainty_t::mean)
      .def_ro("variance", &gpr_bq_uncertainty_t::variance)
      .def_ro("gp_variance", &gpr_bq_uncertainty_t::gp_variance)
      .def_ro("observation_noise_variance",
              &gpr_bq_uncertainty_t::observation_noise_variance)
      .def_ro("hyperparameter_variance",
              &gpr_bq_uncertainty_t::hyperparameter_variance)
      .def_ro("numerical_abs_tolerance",
              &gpr_bq_uncertainty_t::numerical_abs_tolerance)
      .def_ro("loo_predictive_scale",
              &gpr_bq_uncertainty_t::loo_predictive_scale)
      .def_ro("variance_model", &gpr_bq_uncertainty_t::variance_model)
      .def_ro("measure_mass", &gpr_bq_uncertainty_t::measure_mass)
      .def_ro("quadrature_models", &gpr_bq_uncertainty_t::quadrature_models);

  nb::class_<PyBayesianQuadrature>(m, "BayesianQuadrature",
                                   "Bayesian quadrature handle (`gpr_bq_t`).")
      .def(
          "__init__",
          [](PyBayesianQuadrature *self,
             std::optional<gpr_bq_config_t> config) {
            new (self)
                PyBayesianQuadrature(config.value_or(gpr_bq_config_defaults()));
          },
          "config"_a = nb::none())
      .def(
          "reset",
          [](PyBayesianQuadrature &self, const gpr_bq_config_t &cfg) {
            raise_for_c_status(gpr_bq_reset(self.ptr, &cfg));
          },
          "config"_a,
          "Replace the configuration and drop every observation and any stored "
          "integration box.")
      .def_prop_ro("dimension",
                   [](const PyBayesianQuadrature &self) {
                     return gpr_bq_dimension(self.ptr);
                   })
      .def_prop_ro("n_observations",
                   [](const PyBayesianQuadrature &self) {
                     return gpr_bq_n_observations(self.ptr);
                   })
      .def_prop_ro("n_lengthscales",
                   [](const PyBayesianQuadrature &self) {
                     return gpr_bq_n_lengthscales(self.ptr);
                   })
      .def(
          "train",
          [](PyBayesianQuadrature &self,
             const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor> &x,
             const Eigen::VectorXd &y, const Eigen::VectorXd &noise_var) {
            raise_for_c_status(gpr_bq_train_checked(
                self.ptr, x.data(), x.size(), y.data(), y.size(),
                noise_var.data(), noise_var.size(), static_cast<int>(x.rows()),
                static_cast<int>(x.cols())));
          },
          "x"_a, "y"_a, "noise_var"_a,
          "Train on n_obs points and infer the integration box from the "
          "training extrema.")
      .def(
          "train_bounded",
          [](PyBayesianQuadrature &self,
             const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor> &x,
             const Eigen::VectorXd &y, const Eigen::VectorXd &noise_var,
             const Eigen::VectorXd &lower, const Eigen::VectorXd &upper) {
            raise_for_c_status(gpr_bq_train_bounded_checked(
                self.ptr, x.data(), x.size(), y.data(), y.size(),
                noise_var.data(), noise_var.size(), lower.data(), lower.size(),
                upper.data(), upper.size(), static_cast<int>(x.rows()),
                static_cast<int>(x.cols())));
          },
          "x"_a, "y"_a, "noise_var"_a, "lower"_a, "upper"_a,
          "Train and store an explicit integration box. Each lower[d] is "
          "finite and strictly below upper[d], and every training coordinate "
          "lies in the closed interval.")
      .def(
          "append",
          [](PyBayesianQuadrature &self,
             const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor> &x,
             const Eigen::VectorXd &y, const Eigen::VectorXd &noise_var,
             bool refit) {
            raise_for_c_status(gpr_bq_append_checked(
                self.ptr, x.data(), x.size(), y.data(), y.size(),
                noise_var.data(), noise_var.size(), static_cast<int>(x.rows()),
                static_cast<int>(x.cols()), refit ? 1 : 0));
          },
          "x"_a, "y"_a, "noise_var"_a, "refit"_a = false,
          "Append n_new observations to a trained model.")
      .def(
          "fit_hyperparameters",
          [](PyBayesianQuadrature &self, gpr_bq_hyper_mode_t mode) {
            gpr_bq_fit_report_t report{};
            const int n = gpr_bq_n_lengthscales(self.ptr);
            std::vector<double> scales(static_cast<size_t>(std::max(0, n)));
            raise_for_c_status(gpr_bq_fit_hyperparameters_checked(
                self.ptr, mode, &report, scales.data(), scales.size()));
            nb::dict out;
            out["objective"] = report.objective;
            out["log_determinant"] = report.log_determinant;
            out["quadratic"] = report.quadratic;
            out["signal_variance"] = report.signal_variance;
            out["noise_variance"] = report.noise_variance;
            out["n_lengthscales"] = report.n_lengthscales;
            out["optimizer_iterations"] = report.optimizer_iterations;
            out["failed_trials"] = report.failed_trials;
            out["lengthscales"] = scales;
            return out;
          },
          "mode"_a,
          "Re-infer the hyperparameters of a trained model with the given "
          "treatment, which then becomes the configured treatment, and "
          "return the fit report plus fitted length scales.")
      .def_prop_rw(
          "lengthscales",
          [](PyBayesianQuadrature &self) {
            const int n = gpr_bq_n_lengthscales(self.ptr);
            std::vector<double> out(static_cast<size_t>(std::max(0, n)));
            raise_for_c_status(gpr_bq_get_lengthscales_checked(
                self.ptr, out.data(), out.size()));
            return out;
          },
          [](PyBayesianQuadrature &self, const std::vector<double> &values) {
            raise_for_c_status(gpr_bq_set_lengthscales_checked(
                self.ptr, values.data(), values.size()));
          })
      .def_prop_rw(
          "magn_sigma2",
          [](PyBayesianQuadrature &self) {
            double out = 0;
            raise_for_c_status(gpr_bq_get_magn_sigma2(self.ptr, &out));
            return out;
          },
          [](PyBayesianQuadrature &self, double value) {
            raise_for_c_status(gpr_bq_set_magn_sigma2(self.ptr, value));
          })
      .def_prop_rw(
          "extra_sigma2",
          [](PyBayesianQuadrature &self) {
            double out = 0;
            raise_for_c_status(gpr_bq_get_extra_sigma2(self.ptr, &out));
            return out;
          },
          [](PyBayesianQuadrature &self, double value) {
            raise_for_c_status(gpr_bq_set_extra_sigma2(self.ptr, value));
          })
      .def(
          "predict",
          [](PyBayesianQuadrature &self,
             const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor> &x) {
            Eigen::VectorXd mean(x.rows()), var(x.rows());
            raise_for_c_status(gpr_bq_predict_batch_checked(
                self.ptr, x.data(), x.size(), mean.data(), mean.size(),
                var.data(), var.size(), static_cast<int>(x.rows()),
                static_cast<int>(x.cols())));
            return nb::make_tuple(mean, var);
          },
          "x"_a, "Posterior mean and variance at n_queries points.")
      .def(
          "kernel_mean",
          [](PyBayesianQuadrature &self, const Eigen::VectorXd &lower,
             const Eigen::VectorXd &upper,
             const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor> &x) {
            Eigen::VectorXd out(x.rows());
            raise_for_c_status(gpr_bq_kernel_mean_checked(
                self.ptr, lower.data(), lower.size(), upper.data(),
                upper.size(), x.data(), x.size(), static_cast<int>(x.rows()),
                static_cast<int>(x.cols()), out.data(), out.size()));
            return out;
          },
          "lower"_a, "upper"_a, "x"_a,
          "Kernel mean z_i = integral over the box [lower, upper] of k(x, X_i) "
          "dx at each row of x.")
      .def(
          "kernel_double_integral",
          [](PyBayesianQuadrature &self, const Eigen::VectorXd &lower,
             const Eigen::VectorXd &upper) {
            double out = 0;
            raise_for_c_status(gpr_bq_kernel_double_integral_checked(
                self.ptr, lower.data(), lower.size(), upper.data(),
                upper.size(), static_cast<int>(lower.size()), &out));
            return out;
          },
          "lower"_a, "upper"_a,
          "Kernel double integral of k over the box (output unit squared times "
          "volume squared).")
      .def(
          "integrate",
          [](PyBayesianQuadrature &self, const Eigen::VectorXd &lower,
             const Eigen::VectorXd &upper) {
            double mean = 0, var = 0;
            raise_for_c_status(gpr_bq_integrate_checked(
                self.ptr, lower.data(), lower.size(), upper.data(),
                upper.size(), static_cast<int>(lower.size()), &mean, &var));
            return nb::make_tuple(mean, var);
          },
          "lower"_a, "upper"_a,
          "Integral mean and variance over a box. Equivalent to "
          "gpr_bq_integrate_report_checked keeping only mean and variance.")
      .def(
          "integrate_measure",
          [](PyBayesianQuadrature &self, gpr_bq_measure_kind_t kind,
             const Eigen::VectorXd &lower, const Eigen::VectorXd &upper,
             const Eigen::VectorXd &mean,
             const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor> &covariance) {
            double integral = 0, var = 0, mass = 0;
            const int dims = kind == GPR_BQ_MEASURE_GAUSSIAN
                                 ? static_cast<int>(mean.size())
                                 : static_cast<int>(lower.size());
            raise_for_c_status(gpr_bq_integrate_measure_checked(
                self.ptr, static_cast<int>(kind), lower.data(), lower.size(),
                upper.data(), upper.size(), mean.data(), mean.size(),
                covariance.data(), static_cast<size_t>(covariance.size()), dims,
                &integral, &var, &mass));
            return nb::make_tuple(integral, var, mass);
          },
          "kind"_a, "lower"_a, "upper"_a, "mean"_a, "covariance"_a,
          "Integrate against a Lebesgue box, the uniform probability on that "
          "box, or a Gaussian.")
      .def(
          "integrate_uncertainty",
          [](PyBayesianQuadrature &self, gpr_bq_measure_kind_t kind,
             const Eigen::VectorXd &lower, const Eigen::VectorXd &upper,
             const Eigen::VectorXd &mean,
             const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor> &covariance) {
            gpr_bq_uncertainty_t report{};
            const int dims = kind == GPR_BQ_MEASURE_GAUSSIAN
                                 ? static_cast<int>(mean.size())
                                 : static_cast<int>(lower.size());
            raise_for_c_status(gpr_bq_integrate_uncertainty_checked(
                self.ptr, static_cast<int>(kind), lower.data(), lower.size(),
                upper.data(), upper.size(), mean.data(), mean.size(),
                covariance.data(), static_cast<size_t>(covariance.size()), dims,
                &report));
            return report;
          },
          "kind"_a, "lower"_a, "upper"_a, "mean"_a, "covariance"_a,
          "As gpr_bq_integrate_measure_checked, with the uncertainty split by "
          "source.")
      .def(
          "set_basis",
          [](PyBayesianQuadrature &self, gpr_bq_basis_t basis) {
            raise_for_c_status(
                gpr_bq_set_basis(self.ptr, static_cast<int>(basis)));
          },
          "basis"_a,
          "Select the Bayes-Sard mean model with a gpr_bq_basis_t value; "
          "GPR_BQ_BASIS_FOLLOW_CONFIG (-1) follows the configuration "
          "(`use_prior_mean`: constant when set, none otherwise).")
      .def_prop_ro(
          "basis",
          [](PyBayesianQuadrature &self) {
            int basis = 0;
            raise_for_c_status(gpr_bq_get_basis(self.ptr, &basis));
            return static_cast<gpr_bq_basis_t>(basis);
          },
          "Active basis selection (GPR_BQ_BASIS_FOLLOW_CONFIG until a basis is "
          "set).")
      .def(
          "integrate_report",
          [](PyBayesianQuadrature &self, const Eigen::VectorXd &lower,
             const Eigen::VectorXd &upper) {
            gpr_bq_integral_report_t report{};
            raise_for_c_status(gpr_bq_integrate_report_checked(
                self.ptr, lower.data(), lower.size(), upper.data(),
                upper.size(), static_cast<int>(lower.size()), &report));
            return report;
          },
          "lower"_a, "upper"_a,
          "Integral over a box with the full decomposition of the variance.")
      .def(
          "integrate_cumulative",
          [](PyBayesianQuadrature &self, const Eigen::VectorXd &lower,
             const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor> &upper) {
            Eigen::VectorXd mean(upper.rows());
            Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                          Eigen::RowMajor>
                covariance(upper.rows(), upper.rows());
            raise_for_c_status(gpr_bq_integrate_cumulative_checked(
                self.ptr, lower.data(), lower.size(), upper.data(),
                upper.size(), upper.rows(), upper.cols(), mean.data(),
                mean.size(), covariance.data(), covariance.size()));
            return nb::make_tuple(mean, covariance);
          },
          "lower"_a, "upper_limits"_a,
          "Joint posterior of the integrals over [lower, upper_limits[j]] for "
          "n_limits nested upper limits.")
      .def(
          "sample_cumulative",
          [](PyBayesianQuadrature &self, const Eigen::VectorXd &lower,
             const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor> &upper,
             int n_draws, uint64_t seed) {
            if (n_draws < 0)
              raise_gpridge("InvalidArgumentError",
                            "n_draws must not be negative, got " +
                                std::to_string(n_draws));
            Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                          Eigen::RowMajor>
                draws(n_draws, upper.rows());
            raise_for_c_status(gpr_bq_sample_cumulative_checked(
                self.ptr, lower.data(), lower.size(), upper.data(),
                upper.size(), upper.rows(), upper.cols(), n_draws, seed,
                draws.data(), draws.size()));
            return draws;
          },
          "lower"_a, "upper_limits"_a, "n_draws"_a, "seed"_a = 0,
          "Draw n_draws joint samples of the cumulative integrals, "
          "deterministic in `seed`.")
      .def(
          "candidate_variance_reduction",
          [](PyBayesianQuadrature &self, const Eigen::VectorXd &lower,
             const Eigen::VectorXd &upper,
             const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor> &x,
             nb::object noise_var) {
            std::vector<double> noise;
            const double *noise_data = nullptr;
            size_t noise_size = 0;
            if (!noise_var.is_none()) {
              noise = nb::cast<std::vector<double>>(noise_var);
              noise_data = noise.data();
              noise_size = noise.size();
            }
            Eigen::VectorXd out(x.rows());
            raise_for_c_status(gpr_bq_candidate_variance_reduction_checked(
                self.ptr, lower.data(), lower.size(), upper.data(),
                upper.size(), x.data(), x.size(), noise_data, noise_size,
                x.rows(), x.cols(), out.data(), out.size()));
            return out;
          },
          "lower"_a, "upper"_a, "candidates"_a, "noise_var"_a = nb::none(),
          "Variance reduction of the integral from one extra observation at "
          "each candidate.")
      .def(
          "select_batch_candidates",
          [](PyBayesianQuadrature &self, const Eigen::VectorXd &lower,
             const Eigen::VectorXd &upper,
             const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor> &x,
             nb::object noise_var, int batch_size) {
            std::vector<double> noise;
            const double *noise_data = nullptr;
            size_t noise_size = 0;
            if (!noise_var.is_none()) {
              noise = nb::cast<std::vector<double>>(noise_var);
              noise_data = noise.data();
              noise_size = noise.size();
            }
            if (batch_size < 0)
              raise_gpridge("InvalidArgumentError",
                            "batch_size must not be negative, got " +
                                std::to_string(batch_size));
            std::vector<int> selected(static_cast<size_t>(batch_size));
            std::vector<double> reductions(static_cast<size_t>(batch_size));
            raise_for_c_status(gpr_bq_select_batch_candidates_checked(
                self.ptr, lower.data(), lower.size(), upper.data(),
                upper.size(), x.data(), x.size(), noise_data, noise_size,
                x.rows(), x.cols(), batch_size, selected.data(),
                selected.size(), reductions.data(), reductions.size()));
            return nb::make_tuple(selected, reductions);
          },
          "lower"_a, "upper"_a, "candidates"_a, "noise_var"_a.none(),
          "batch_size"_a,
          "Greedily choose batch_size candidates, each conditioned on the ones "
          "chosen before it.")
      .def(
          "calibrate_loo",
          [](PyBayesianQuadrature &self, double probability) {
            gpr_calibration_report_t report{};
            raise_for_c_status(
                gpr_bq_calibrate_loo_checked(self.ptr, probability, &report));
            nb::dict out;
            out["components"] = report.components;
            out["nominal_probability"] = report.nominal_probability;
            out["empirical_coverage"] = report.empirical_coverage;
            out["calibrated_coverage"] = report.calibrated_coverage;
            out["posterior_variance_scale"] = report.posterior_variance_scale;
            out["calibration_scale"] = report.calibration_scale;
            out["mean_standardized_residual"] =
                report.mean_standardized_residual;
            out["rms_standardized_residual"] = report.rms_standardized_residual;
            out["mean_log_predictive_density"] =
                report.mean_log_predictive_density;
            return out;
          },
          "nominal_probability"_a,
          "Closed-form leave-one-out calibration summary at the given central "
          "probability in (0, 1). It makes no oracle call and does not change "
          "the model.")
      .def(
          "calibrate_loo_scores",
          [](PyBayesianQuadrature &self, double probability) {
            std::vector<double> scores(static_cast<size_t>(
                std::max(0, gpr_bq_n_observations(self.ptr))));
            gpr_bq_loo_report_t report{};
            raise_for_c_status(gpr_bq_calibrate_loo_scores_checked(
                self.ptr, probability, &report, scores.data(), scores.size()));
            scores.resize(std::min(scores.size(), report.z_score_count));
            return nb::make_tuple(report.summary.calibration_scale, scores);
          },
          "nominal_probability"_a,
          "As gpr_bq_calibrate_loo_checked, and also write every standardized "
          "leave-one-out score.");

  using FesRows =
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using FesFlags = Eigen::Matrix<uint8_t, Eigen::Dynamic, 1>;
  using HessianStack =
      nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;

  nb::class_<gpr_fes_config_t>(m, "FESConfig")
      .def("__init__",
           [](gpr_fes_config_t *self) {
             new (self) gpr_fes_config_t{};
             raise_for_c_status(gpr_fes_config_init(self, sizeof(*self)));
           })
      .def_ro("struct_size", &gpr_fes_config_t::struct_size)
      .def_rw("kernel", &gpr_fes_config_t::kernel)
      .def_rw("ard", &gpr_fes_config_t::ard);

  nb::class_<gpr_fes_rate_config_t>(m, "FESRateConfig")
      .def("__init__",
           [](gpr_fes_rate_config_t *self) {
             new (self) gpr_fes_rate_config_t{};
             raise_for_c_status(gpr_fes_rate_config_init(self, sizeof(*self)));
           })
      .def_ro("struct_size", &gpr_fes_rate_config_t::struct_size)
      .def_rw("posterior_samples", &gpr_fes_rate_config_t::posterior_samples)
      .def_rw("seed", &gpr_fes_rate_config_t::seed)
      .def_rw("beta", &gpr_fes_rate_config_t::beta)
      .def_rw("credible_mass", &gpr_fes_rate_config_t::credible_mass)
      .def_rw("saddle_tolerance", &gpr_fes_rate_config_t::saddle_tolerance);

  nb::class_<gpr_fes_rate_report_t>(m, "FESRateReport")
      .def_ro("struct_size", &gpr_fes_rate_report_t::struct_size)
      .def_ro("barrier_mean", &gpr_fes_rate_report_t::barrier_mean)
      .def_ro("barrier_std", &gpr_fes_rate_report_t::barrier_std)
      .def_ro("barrier_lower", &gpr_fes_rate_report_t::barrier_lower)
      .def_ro("barrier_upper", &gpr_fes_rate_report_t::barrier_upper)
      .def_ro("prefactor_mean", &gpr_fes_rate_report_t::prefactor_mean)
      .def_ro("prefactor_std", &gpr_fes_rate_report_t::prefactor_std)
      .def_ro("rate_mean", &gpr_fes_rate_report_t::rate_mean)
      .def_ro("rate_std", &gpr_fes_rate_report_t::rate_std)
      .def_ro("rate_lower", &gpr_fes_rate_report_t::rate_lower)
      .def_ro("rate_upper", &gpr_fes_rate_report_t::rate_upper)
      .def_ro("samples_requested", &gpr_fes_rate_report_t::samples_requested)
      .def_ro("samples_accepted", &gpr_fes_rate_report_t::samples_accepted)
      .def_ro("saddle_gradient_norm",
              &gpr_fes_rate_report_t::saddle_gradient_norm);

  m.def(
      "fes_noise_from_weights",
      [](const Eigen::VectorXd &weights, double reference_variance,
         double min_relative_weight) {
        Eigen::VectorXd out(weights.size());
        raise_for_c_status(gpr_fes_noise_from_weights_checked(
            weights.data(), weights.size(), reference_variance,
            min_relative_weight, out.data(), out.size(),
            static_cast<int>(weights.size())));
        return out;
      },
      "weights"_a, "reference_variance"_a, "min_relative_weight"_a,
      "Noise variances inversely proportional to relative sample weights.");

  nb::class_<PyFreeEnergySurrogate>(m, "FreeEnergySurrogate")
      .def(
          "__init__",
          [](PyFreeEnergySurrogate *self, int dimension,
             const gpr_fes_config_t &config, std::optional<double> sigma2,
             std::optional<double> jitter_sigma2,
             std::optional<double> magn_sigma2, std::optional<int> max_iter,
             std::optional<double> tol_func, std::optional<double> tol_sol,
             std::optional<int> report_level,
             const std::optional<Eigen::VectorXd> &grad_noise_var) {
            gpr_model_config_t model = gpr_model_config_defaults();
            if (sigma2)
              model.sigma2 = *sigma2;
            if (jitter_sigma2)
              model.jitter_sigma2 = *jitter_sigma2;
            if (magn_sigma2)
              model.magn_sigma2 = *magn_sigma2;
            if (max_iter)
              model.max_iter = *max_iter;
            if (tol_func)
              model.tol_func = *tol_func;
            if (tol_sol)
              model.tol_sol = *tol_sol;
            if (report_level)
              model.report_level = *report_level;
            new (self) PyFreeEnergySurrogate(
                dimension, model, config,
                grad_noise_var ? grad_noise_var->data() : nullptr,
                grad_noise_var ? grad_noise_var->size() : 0);
          },
          "dimension"_a,
          "config"_a =
              gpr_fes_config_t{sizeof(gpr_fes_config_t), GPR_BQ_KERNEL_SE, 0},
          nb::kw_only(), "sigma2"_a = nb::none(),
          "jitter_sigma2"_a = nb::none(), "magn_sigma2"_a = nb::none(),
          "max_iter"_a = nb::none(), "tol_func"_a = nb::none(),
          "tol_sol"_a = nb::none(), "report_level"_a = nb::none(),
          "grad_noise_var"_a = nb::none())
      .def_prop_ro("dimension",
                   [](const PyFreeEnergySurrogate &self) {
                     return gpr_fes_dimension(self.ptr);
                   })
      .def_prop_ro("n_observations",
                   [](const PyFreeEnergySurrogate &self) {
                     return gpr_fes_n_observations(self.ptr);
                   })
      .def(
          "train",
          [](PyFreeEnergySurrogate &self, const FesRows &s,
             const Eigen::VectorXd &F,
             const std::optional<Eigen::VectorXd> &F_noise_var,
             const std::optional<FesRows> &grad_F,
             const std::optional<FesRows> &grad_noise_var,
             const std::optional<FesFlags> &grad_present) {
            raise_for_c_status(gpr_fes_train_checked(
                self.ptr, s.data(), s.size(), F.data(), F.size(),
                F_noise_var ? F_noise_var->data() : nullptr,
                F_noise_var ? F_noise_var->size() : 0,
                grad_F ? grad_F->data() : nullptr, grad_F ? grad_F->size() : 0,
                grad_noise_var ? grad_noise_var->data() : nullptr,
                grad_noise_var ? grad_noise_var->size() : 0,
                grad_present ? grad_present->data() : nullptr,
                grad_present ? grad_present->size() : 0,
                static_cast<int>(s.rows()), static_cast<int>(s.cols())));
          },
          "s"_a, "F"_a, "F_noise_var"_a = nb::none(), "grad_F"_a = nb::none(),
          "grad_noise_var"_a = nb::none(), "grad_present"_a = nb::none())
      .def(
          "predict",
          [](PyFreeEnergySurrogate &self, const FesRows &s, bool with_gradient,
             bool with_variance) {
            Eigen::VectorXd F(s.rows());
            FesRows grad(with_gradient ? s.rows() : 0, s.cols());
            Eigen::VectorXd var(with_variance ? s.rows() : 0);
            raise_for_c_status(gpr_fes_predict_batch_checked(
                self.ptr, s.data(), s.size(), F.data(), F.size(),
                with_gradient ? grad.data() : nullptr,
                with_gradient ? grad.size() : 0,
                with_variance ? var.data() : nullptr,
                with_variance ? var.size() : 0, static_cast<int>(s.rows()),
                static_cast<int>(s.cols())));
            return nb::make_tuple(F,
                                  with_gradient ? nb::cast(grad) : nb::none(),
                                  with_variance ? nb::cast(var) : nb::none());
          },
          "s"_a, "with_gradient"_a = false, "with_variance"_a = false)
      .def(
          "rate_path",
          [](PyFreeEnergySurrogate &self, const FesRows &path,
             int reactant_index, int product_index,
             const Eigen::VectorXd &diffusion,
             const gpr_fes_rate_config_t &config) {
            gpr_fes_rate_report_t report{};
            report.struct_size = sizeof(report);
            raise_for_c_status(gpr_fes_rate_path_checked(
                self.ptr, path.data(), path.size(),
                static_cast<int>(path.rows()), static_cast<int>(path.cols()),
                reactant_index, product_index, diffusion.data(),
                diffusion.size(), &config, &report));
            return report;
          },
          "path"_a, "reactant_index"_a, "product_index"_a, "diffusion"_a,
          "config"_a);

  nb::enum_<gpr_psearch_axis_t>(m, "PsearchAxis",
                                "Kind of a continuous parameter-search axis.")
      .value("Linear", GPR_PSEARCH_AXIS_LINEAR)
      .value("Log", GPR_PSEARCH_AXIS_LOG)
      .value("Integer", GPR_PSEARCH_AXIS_INTEGER);

  nb::class_<PyScalarSurrogate>(m, "ScalarSurrogate")
      .def(
          "__init__",
          [](PyScalarSurrogate *self, int dimension, gpr_bq_kernel_t kernel) {
            new (self) PyScalarSurrogate(dimension, static_cast<int>(kernel));
          },
          "dimension"_a, "kernel"_a = GPR_BQ_KERNEL_SE)
      .def_prop_ro("dimension",
                   [](const PyScalarSurrogate &self) { return self.dimension; })
      .def_prop_ro("n_observations",
                   [](const PyScalarSurrogate &self) {
                     return gpr_sgp_n_observations(self.ptr);
                   })
      .def(
          "set_kernel",
          [](PyScalarSurrogate &self, gpr_bq_kernel_t kernel) {
            raise_for_c_status(
                gpr_sgp_set_kernel(self.ptr, static_cast<int>(kernel)));
          },
          "kernel"_a)
      .def(
          "set_mean_basis",
          [](PyScalarSurrogate &self, gpr_bq_basis_t basis) {
            raise_for_c_status(
                gpr_sgp_set_mean_basis(self.ptr, static_cast<int>(basis)));
          },
          "basis"_a)
      .def(
          "set_hyperparameters",
          [](PyScalarSurrogate &self, const Eigen::VectorXd &length_scales,
             double signal_variance, double noise_variance) {
            raise_for_c_status(gpr_sgp_set_hyperparameters_checked(
                self.ptr, length_scales.data(), length_scales.size(),
                signal_variance, noise_variance));
          },
          "length_scales"_a, "signal_variance"_a = 1.0,
          "noise_variance"_a = 1e-8)
      .def("hyperparameters",
           [](const PyScalarSurrogate &self) {
             Eigen::VectorXd length_scales(self.dimension);
             double signal_variance = 0.0;
             double noise_variance = 0.0;
             raise_for_c_status(gpr_sgp_get_hyperparameters_checked(
                 self.ptr, length_scales.data(), length_scales.size(),
                 &signal_variance, &noise_variance));
             return nb::make_tuple(length_scales, signal_variance,
                                   noise_variance);
           })
      .def(
          "observe",
          [](PyScalarSurrogate &self, const FesRows &x,
             const Eigen::VectorXd &y,
             const std::optional<Eigen::VectorXd> &noise_var) {
            raise_for_c_status(gpr_sgp_observe_checked(
                self.ptr, x.data(), x.size(), y.data(), y.size(),
                noise_var ? noise_var->data() : nullptr,
                noise_var ? noise_var->size() : 0, static_cast<int>(x.rows()),
                static_cast<int>(x.cols())));
          },
          "x"_a, "y"_a, "noise_var"_a = nb::none())
      .def(
          "fit",
          [](PyScalarSurrogate &self, bool optimize, int n_starts) {
            double likelihood = 0.0;
            raise_for_c_status(gpr_sgp_fit_checked(self.ptr, optimize ? 1 : 0,
                                                   n_starts, &likelihood));
            return likelihood;
          },
          "optimize"_a = false, "n_starts"_a = 8)
      .def(
          "predict",
          [](const PyScalarSurrogate &self, const FesRows &x,
             double query_noise_var) {
            Eigen::VectorXd mean(x.rows());
            Eigen::VectorXd std(x.rows());
            raise_for_c_status(gpr_sgp_predict_checked(
                self.ptr, x.data(), x.size(), static_cast<int>(x.rows()),
                static_cast<int>(x.cols()), query_noise_var, mean.data(),
                mean.size(), std.data(), std.size()));
            return nb::make_tuple(mean, std);
          },
          "x"_a, "query_noise_var"_a = 0.0)
      .def(
          "noise_reduction",
          [](const PyScalarSurrogate &self, const Eigen::VectorXd &query,
             const Eigen::VectorXd &reductions) {
            Eigen::VectorXd gains(reductions.size());
            raise_for_c_status(gpr_sgp_noise_reduction_checked(
                self.ptr, query.data(), query.size(), reductions.data(),
                reductions.size(), gains.data(), gains.size()));
            return gains;
          },
          "query"_a, "reductions"_a);

  nb::class_<PyHessianSurrogate>(m, "HessianSurrogate")
      .def(nb::init<const std::vector<int> &>(), "atom_types"_a)
      .def_prop_ro("n_coords",
                   [](const PyHessianSurrogate &self) { return self.n_coords; })
      .def_prop_ro("n_observations",
                   [](const PyHessianSurrogate &self) {
                     return gpr_hgp_n_observations(self.ptr);
                   })
      .def("hyperparameters",
           [](const PyHessianSurrogate &self) {
             int count = 0;
             double signal_variance = 0.0;
             raise_for_c_status(gpr_hgp_get_hyperparameters_checked(
                 self.ptr, nullptr, 0, &count, &signal_variance));
             Eigen::VectorXd length_scales(count);
             raise_for_c_status(gpr_hgp_get_hyperparameters_checked(
                 self.ptr, length_scales.data(), length_scales.size(), nullptr,
                 nullptr));
             return nb::make_tuple(length_scales, signal_variance);
           })
      .def(
          "observe",
          [](PyHessianSurrogate &self, const FesRows &positions,
             const Eigen::VectorXd &energies, const FesRows &gradients,
             const std::optional<HessianStack> &hessians, double noise_energy,
             double noise_gradient, double noise_hessian) {
            raise_for_c_status(gpr_hgp_observe_checked(
                self.ptr, positions.data(), positions.size(), energies.data(),
                energies.size(), gradients.data(), gradients.size(),
                hessians ? hessians->data() : nullptr,
                hessians ? hessians->size() : 0,
                static_cast<int>(positions.rows()),
                static_cast<int>(positions.cols()), noise_energy,
                noise_gradient, noise_hessian));
          },
          "positions"_a, "energies"_a, "gradients"_a, "hessians"_a = nb::none(),
          "noise_energy"_a = 0.0, "noise_gradient"_a = 0.0,
          "noise_hessian"_a = 0.0)
      .def(
          "fit",
          [](PyHessianSurrogate &self, bool optimize) {
            double likelihood = 0.0;
            raise_for_c_status(
                gpr_hgp_fit_checked(self.ptr, optimize ? 1 : 0, &likelihood));
            return likelihood;
          },
          "optimize"_a = true)
      .def(
          "predict",
          [](const PyHessianSurrogate &self, const FesRows &positions,
             bool hessian) {
            const auto points = static_cast<std::size_t>(positions.rows());
            const auto width = static_cast<std::size_t>(positions.cols());
            Eigen::VectorXd energy(positions.rows());
            Eigen::VectorXd deviation(positions.rows());
            FesRows gradient(positions.rows(), positions.cols());
            const std::size_t size = hessian ? points * width * width : 0;
            auto values =
                std::make_unique<double[]>(std::max<std::size_t>(size, 1));
            raise_for_c_status(gpr_hgp_predict_checked(
                self.ptr, positions.data(), positions.size(),
                static_cast<int>(points), static_cast<int>(width),
                energy.data(), energy.size(), gradient.data(), gradient.size(),
                hessian ? values.get() : nullptr, size, deviation.data(),
                deviation.size()));
            nb::object curvature = nb::none();
            if (hessian) {
              double *raw = values.release();
              nb::capsule owner(raw, [](void *p) noexcept {
                delete[] static_cast<double *>(p);
              });
              curvature = nb::cast(nb::ndarray<nb::numpy, double, nb::ndim<3>>(
                  raw, {points, width, width}, owner));
            }
            return nb::make_tuple(energy, gradient, curvature, deviation);
          },
          "positions"_a, "hessian"_a = true);

  nb::class_<PyParameterSearch>(
      m, "ParameterSearch",
      "Minimize a scalar loss over bounded physical parameters.\n\n"
      "Each trial supplies one row and one loss. The internal fit maps "
      "p axes to the unit hypercube. For example, a stiffness of 2 maps "
      "to 0.5 on a log axis from 0.5 to 8. Supply 2 to observe().")
      .def(
          "__init__",
          [](PyParameterSearch *self, const Eigen::VectorXd &lower,
             const Eigen::VectorXd &upper,
             const std::optional<std::vector<gpr_psearch_axis_t>> &axis_kind,
             gpr_bq_kernel_t kernel, bool noisy) {
            std::vector<int> kinds;
            if (axis_kind) {
              for (gpr_psearch_axis_t kind : *axis_kind)
                kinds.push_back(static_cast<int>(kind));
            }
            new (self)
                PyParameterSearch(lower, upper, kinds, axis_kind.has_value(),
                                  static_cast<int>(kernel), noisy);
          },
          "lower"_a, "upper"_a, "axis_kind"_a = nb::none(),
          "kernel"_a = GPR_BQ_KERNEL_SE, "noisy"_a = false)
      .def_prop_ro("dimension",
                   [](const PyParameterSearch &self) { return self.dimension; })
      .def(
          "set_allowed_values",
          [](PyParameterSearch &self, int axis, const Eigen::VectorXd &values,
             bool categorical) {
            raise_for_c_status(gpr_psearch_set_allowed_values_checked(
                self.ptr, axis, values.data(), values.size(),
                categorical ? 1 : 0));
          },
          "axis"_a, "values"_a, "categorical"_a = false)
      .def(
          "observe",
          [](PyParameterSearch &self, const FesRows &x,
             const Eigen::VectorXd &y,
             const std::optional<Eigen::VectorXd> &noise_var,
             const std::optional<Eigen::VectorXd> &constraint) {
            raise_for_c_status(gpr_psearch_observe_checked(
                self.ptr, x.data(), x.size(), y.data(), y.size(),
                noise_var ? noise_var->data() : nullptr,
                noise_var ? noise_var->size() : 0,
                constraint ? constraint->data() : nullptr,
                constraint ? constraint->size() : 0, static_cast<int>(x.rows()),
                static_cast<int>(x.cols())));
          },
          "x"_a, "y"_a, "noise_var"_a = nb::none(), "constraint"_a = nb::none(),
          "Report x of shape (n, p) in physical units and n losses y. "
          "Each optional variance or constraint vector has n entries.")
      .def(
          "propose",
          [](PyParameterSearch &self, int q) {
            FesRows rows(q > 0 ? q : 0, self.dimension);
            int proposed = 0;
            raise_for_c_status(gpr_psearch_propose_checked(
                self.ptr, q, rows.data(), rows.size(), self.dimension,
                &proposed));
            const FesRows out = rows.topRows(proposed);
            return out;
          },
          "q"_a = 1, "Return up to q physical parameter rows to evaluate next.")
      .def("best", [](PyParameterSearch &self) {
        Eigen::VectorXd x(self.dimension);
        double loss = 0.0;
        raise_for_c_status(
            gpr_psearch_best_checked(self.ptr, x.data(), x.size(), &loss));
        return nb::make_tuple(x, loss);
      });

  m.attr("__version__") = gpr_version();
}
