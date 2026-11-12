cmake_minimum_required(VERSION 3.22)

# Guard against multiple inclusion via FetchContent/add_subdirectory
if(TARGET gpr_optim)
    return()
endif()

project(gpr_optim VERSION 0.6.0 LANGUAGES C CXX Fortran)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(${CMAKE_SOURCE_DIR} STREQUAL ${CMAKE_CURRENT_SOURCE_DIR})
    set(GPR_OPTIM_MAIN_PROJECT ON)
else()
    set(GPR_OPTIM_MAIN_PROJECT OFF)
endif()

option(GPR_OPTIM_BUILD_TESTS "Build tests" ${GPR_OPTIM_MAIN_PROJECT})
option(GPR_OPTIM_USE_HIGHWAY "Use Highway SIMD" OFF)
option(GPR_OPTIM_USE_OPENMP "Use OpenMP" OFF)
option(GPR_OPTIM_USE_FEATOMIC "Enable native SOAP descriptors with featomic 0.6.5" OFF)
option(GPR_OPTIM_USE_READCON "Use readcon-core for .con file I/O in gprd" OFF)
option(GPR_OPTIM_USE_CHOLMOD "Use CHOLMOD for covariance factorization" OFF)
option(GPR_OPTIM_USE_RGMIN "Use rgmin for GP fitting and dimer steps" OFF)
set(GPR_OPTIM_ALLOCATOR "system" CACHE STRING "Global allocator: system or mimalloc")
set_property(CACHE GPR_OPTIM_ALLOCATOR PROPERTY STRINGS system mimalloc)
if(NOT GPR_OPTIM_ALLOCATOR STREQUAL "system" AND
   NOT GPR_OPTIM_ALLOCATOR STREQUAL "mimalloc")
    message(FATAL_ERROR "GPR_OPTIM_ALLOCATOR must be system or mimalloc")
endif()
set(GPR_OPTIM_INSTALL ${GPR_OPTIM_MAIN_PROJECT} CACHE BOOL "Install headers and library")
set(GPR_OPTIM_READCON_SOURCE_DIR "" CACHE PATH
    "Local readcon-core source directory")
# The pinned rgpot source provides AOTI UmaPot and the rgpot-core ABI stamp.
set(GPR_OPTIM_RGPOT_REVISION
    "98b9aae119668dc9d52d1f774ae33f975474eb13"
    CACHE STRING "Immutable rgpot revision used by FetchContent")
set(GPR_OPTIM_READCON_REVISION
    "1465d5344f2dfa2dc64e60d063739e33f58c3745"
    CACHE STRING "Immutable readcon-core revision used by FetchContent")

foreach(_gpr_revision IN ITEMS GPR_OPTIM_RGPOT_REVISION GPR_OPTIM_READCON_REVISION)
    string(LENGTH "${${_gpr_revision}}" _gpr_revision_length)
    if(NOT _gpr_revision_length EQUAL 40 OR
       NOT "${${_gpr_revision}}" MATCHES "^[0-9a-fA-F]+$")
        message(FATAL_ERROR
            "${_gpr_revision} must be a full 40-character commit revision")
    endif()
endforeach()

message(STATUS "gpr_optim rgpot revision: ${GPR_OPTIM_RGPOT_REVISION}")
message(STATUS "gpr_optim readcon-core revision: ${GPR_OPTIM_READCON_REVISION}")

# --- Dependencies ---
if(GPR_OPTIM_ALLOCATOR STREQUAL "mimalloc")
    find_package(mimalloc 3.5.3 CONFIG QUIET)
    if(NOT TARGET mimalloc)
        enable_language(C)
        include(FetchContent)
        set(MI_BUILD_SHARED ON CACHE BOOL "" FORCE)
        set(MI_BUILD_STATIC OFF CACHE BOOL "" FORCE)
        set(MI_BUILD_OBJECT OFF CACHE BOOL "" FORCE)
        set(MI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(MI_OVERRIDE ON CACHE BOOL "" FORCE)
        FetchContent_Declare(mimalloc
            URL https://github.com/microsoft/mimalloc/archive/refs/tags/v3.5.3.tar.gz
            URL_HASH SHA256=3b4a15153a59905995f7070296ed604bb5ccc00cabb8b93446931aff77224d47)
        FetchContent_MakeAvailable(mimalloc)
    endif()
    get_target_property(_gpr_mimalloc_type mimalloc TYPE)
    if(NOT _gpr_mimalloc_type STREQUAL "SHARED_LIBRARY")
        message(FATAL_ERROR "GPR_OPTIM_ALLOCATOR=mimalloc requires the shared mimalloc target")
    endif()
endif()

# Dynamic clients share the runtime's public declarations without linking it.
set(GPR_OPTIM_RGSADDLE_INCLUDE_DIR "" CACHE PATH
    "Directory containing the production rgsaddle C header")
if(GPR_OPTIM_RGSADDLE_INCLUDE_DIR)
    get_filename_component(_gpr_rgsaddle_include
        "${GPR_OPTIM_RGSADDLE_INCLUDE_DIR}" ABSOLUTE
        BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/subprojects/rgsaddle-headers/include/rgsaddle.h")
    set(_gpr_rgsaddle_include
        "${CMAKE_CURRENT_SOURCE_DIR}/subprojects/rgsaddle-headers/include")
else()
    include(FetchContent)
    # Populate only: no upstream build system or Rust target is configured.
    FetchContent_Populate(gpr_rgsaddle_headers
        GIT_REPOSITORY https://github.com/OmniPotentRPC/rgsaddle.git
        GIT_TAG ae1ea37435dec5249cde003b676021c223e7dd87
        GIT_SUBMODULES ""
    )
    set(_gpr_rgsaddle_include "${gpr_rgsaddle_headers_SOURCE_DIR}/include")
endif()
if(NOT EXISTS "${_gpr_rgsaddle_include}/rgsaddle.h")
    message(FATAL_ERROR
        "GPR_OPTIM_RGSADDLE_INCLUDE_DIR must contain the production rgsaddle.h")
endif()

find_package(Eigen3 3.3 QUIET)
if(NOT Eigen3_FOUND)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/subprojects/eigen-3.4.0/CMakeLists.txt")
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/subprojects/eigen-3.4.0
            ${CMAKE_CURRENT_BINARY_DIR}/_deps/eigen EXCLUDE_FROM_ALL)
    else()
        find_package(Eigen3 3.3 REQUIRED)
    endif()
endif()

if(GPR_OPTIM_USE_CHOLMOD)
    find_package(CHOLMOD CONFIG REQUIRED)
endif()

if(GPR_OPTIM_USE_OPENMP)
    find_package(OpenMP REQUIRED)
endif()

if(GPR_OPTIM_USE_HIGHWAY)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(HWY REQUIRED IMPORTED_TARGET libhwy)
endif()

if(GPR_OPTIM_USE_RGMIN OR GPR_OPTIM_BUILD_TESTS)
    find_path(GPR_OPTIM_RGMIN_INCLUDE_DIR rgmin.h)
    find_library(GPR_OPTIM_RGMIN_LIBRARY NAMES rgmin)
    find_path(GPR_OPTIM_DLPACK_INCLUDE_DIR dlpack/dlpack.h
        HINTS "${GPR_OPTIM_RGMIN_INCLUDE_DIR}"
              "${GPR_OPTIM_RGMIN_INCLUDE_DIR}/../tests/support"
    )
    if(NOT GPR_OPTIM_RGMIN_INCLUDE_DIR OR NOT GPR_OPTIM_RGMIN_LIBRARY OR
       NOT GPR_OPTIM_DLPACK_INCLUDE_DIR)
        message(FATAL_ERROR
            "rgmin, its C headers, and DLPack are required for rgmin support and adapter tests. "
            "Set GPR_OPTIM_RGMIN_INCLUDE_DIR, GPR_OPTIM_RGMIN_LIBRARY, and "
            "GPR_OPTIM_DLPACK_INCLUDE_DIR to the "
            "dependency pinned in subprojects/rgmin.wrap.")
    endif()
    # The C ABI gpr_optim calls: major 1, minor 28 or newer (28 makes
    # rgmin_solver_rebase reset the step scale and the acceptance window).
    # Keep in step with GPR_RGMIN_ABI_* in gpr/ml/RgminAbi.h. The header is
    # compiled, not read as text, so any formatting of the defines works.
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_INCLUDES
        "${GPR_OPTIM_RGMIN_INCLUDE_DIR};${GPR_OPTIM_DLPACK_INCLUDE_DIR}")
    check_cxx_source_compiles("
        #include <rgmin.h>
        static_assert(RGMIN_ABI_VERSION_MAJOR == 1, \"rgmin ABI major\");
        static_assert(RGMIN_ABI_VERSION_MINOR >= 28, \"rgmin ABI minor\");
        int main() { return 0; }
        " GPR_OPTIM_RGMIN_ABI_OK)
    unset(CMAKE_REQUIRED_INCLUDES)
    if(NOT GPR_OPTIM_RGMIN_ABI_OK)
        message(FATAL_ERROR
            "rgmin C ABI 1.28 or a newer minor of major 1 is required; "
            "${GPR_OPTIM_RGMIN_INCLUDE_DIR}/rgmin.h does not satisfy it. "
            "Use the revision pinned in subprojects/rgmin.wrap.")
    endif()
    add_library(gpr_rgmin UNKNOWN IMPORTED)
    set_target_properties(gpr_rgmin PROPERTIES
        IMPORTED_LOCATION "${GPR_OPTIM_RGMIN_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${GPR_OPTIM_RGMIN_INCLUDE_DIR};${GPR_OPTIM_DLPACK_INCLUDE_DIR}"
    )
endif()

# LODE minimage mi_* C ABI. Sexpat pair vectors and InternalCoordinateSet
# bonds wrap through it when the 3x3 cell is nonzero.
find_package(minimage 0.2.0 QUIET)
if(NOT minimage_FOUND)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/subprojects/minimage/CMakeLists.txt")
        set(MINIMAGE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(MINIMAGE_INSTALL OFF CACHE BOOL "" FORCE)
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/subprojects/minimage
            ${CMAKE_CURRENT_BINARY_DIR}/_deps/minimage EXCLUDE_FROM_ALL)
    else()
        include(FetchContent)
        set(MINIMAGE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(MINIMAGE_INSTALL OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(minimage
            GIT_REPOSITORY https://github.com/lode-org/minimage.git
            GIT_TAG 3abded515f2e3d0af40d8816a533a2941b1a36cf)
        FetchContent_MakeAvailable(minimage)
    endif()
endif()

find_package(linkcell 0.3.11 QUIET)
if(NOT linkcell_FOUND)
    set(LINKCELL_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LINKCELL_INSTALL OFF CACHE BOOL "" FORCE)
    set(LINKCELL_WITH_GPULITE OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/subprojects/linkcell/CMakeLists.txt")
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/subprojects/linkcell
            ${CMAKE_CURRENT_BINARY_DIR}/_deps/linkcell EXCLUDE_FROM_ALL)
    else()
        include(FetchContent)
        FetchContent_Declare(linkcell
            GIT_REPOSITORY https://github.com/d-SEAMS/linkcell.git
            GIT_TAG 74a513cc41c2730815bcd9110a96286f53ccf353)
        FetchContent_MakeAvailable(linkcell)
    endif()
endif()

# rgpot potential frontends and classical kernels
find_package(rgpot QUIET)
if(NOT rgpot_FOUND)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/subprojects/rgpot/CMakeLists.txt")
        set(RGPOT_PURE_LIB ON CACHE BOOL "" FORCE)
        set(RGPOT_WITH_CACHE OFF CACHE BOOL "" FORCE)
        set(RGPOT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(RGPOT_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(RGPOT_WITH_EIGEN ON CACHE BOOL "" FORCE)
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/subprojects/rgpot
            ${CMAKE_CURRENT_BINARY_DIR}/_deps/rgpot EXCLUDE_FROM_ALL)
    else()
        include(FetchContent)
        FetchContent_Declare(rgpot
            GIT_REPOSITORY https://github.com/OmniPotentRPC/rgpot.git
            GIT_TAG ${GPR_OPTIM_RGPOT_REVISION}
        )
        set(RGPOT_PURE_LIB ON CACHE BOOL "" FORCE)
        set(RGPOT_WITH_CACHE OFF CACHE BOOL "" FORCE)
        set(RGPOT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(RGPOT_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(RGPOT_WITH_EIGEN ON CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(rgpot)
    endif()
endif()

# The rgpot-core C ABI gpr_optim is written against: major 1, minor 0 or a
# newer minor (the minor that introduced the stamp). Keep in step with
# GPR_RGPOT_ABI_* in gpr/potentials/RgpotAbi.h. A pure C++ build ships no
# rgpot.h and no stamp.
find_path(GPR_OPTIM_RGPOT_CORE_INCLUDE_DIR rgpot.h
    HINTS "${rgpot_SOURCE_DIR}/rgpot-core/include"
          "${CMAKE_CURRENT_SOURCE_DIR}/subprojects/rgpot/rgpot-core/include"
    NO_DEFAULT_PATH)
if(GPR_OPTIM_RGPOT_CORE_INCLUDE_DIR)
    file(STRINGS "${GPR_OPTIM_RGPOT_CORE_INCLUDE_DIR}/rgpot.h" _gpr_rgpot_abi_lines
        REGEX "^#define RGPOT_ABI_VERSION_(MAJOR|MINOR) ")
    set(_gpr_rgpot_found_major "")
    set(_gpr_rgpot_found_minor "")
    foreach(_line IN LISTS _gpr_rgpot_abi_lines)
        if(_line MATCHES "RGPOT_ABI_VERSION_MAJOR ([0-9]+)")
            set(_gpr_rgpot_found_major "${CMAKE_MATCH_1}")
        elseif(_line MATCHES "RGPOT_ABI_VERSION_MINOR ([0-9]+)")
            set(_gpr_rgpot_found_minor "${CMAKE_MATCH_1}")
        endif()
    endforeach()
    if(NOT _gpr_rgpot_found_major STREQUAL "1" OR _gpr_rgpot_found_minor STREQUAL "")
        message(FATAL_ERROR
            "rgpot-core C ABI 1.0 or a newer minor of major 1 is required; "
            "${GPR_OPTIM_RGPOT_CORE_INCLUDE_DIR}/rgpot.h declares "
            "${_gpr_rgpot_found_major}.${_gpr_rgpot_found_minor}.")
    endif()
else()
    message(WARNING
        "rgpot ABI unverified in this configuration: no rgpot-core rgpot.h "
        "was found, so the rgpot-core stamp is neither asserted nor compared "
        "at run time; the run-time report lists it as UNVERIFIED.")
endif()

if(GPR_OPTIM_USE_READCON)
    if(TARGET readcon-core)
        set(_gpr_readcon_target readcon-core)
    elseif(TARGET readcon-core::readcon-core)
        set(_gpr_readcon_target readcon-core::readcon-core)
    elseif(EXISTS "${GPR_OPTIM_READCON_SOURCE_DIR}/CMakeLists.txt")
        add_subdirectory(${GPR_OPTIM_READCON_SOURCE_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}/_deps/readcon-core EXCLUDE_FROM_ALL)
        if(TARGET readcon-core)
            set(_gpr_readcon_target readcon-core)
        elseif(TARGET readcon-core::readcon-core)
            set(_gpr_readcon_target readcon-core::readcon-core)
        endif()
    endif()

    if(NOT _gpr_readcon_target)
        include(FetchContent)
        FetchContent_Declare(readcon-core
            GIT_REPOSITORY https://github.com/lode-org/readcon-core.git
            GIT_TAG ${GPR_OPTIM_READCON_REVISION}
        )
        FetchContent_MakeAvailable(readcon-core)
        if(TARGET readcon-core)
            set(_gpr_readcon_target readcon-core)
        elseif(TARGET readcon-core::readcon-core)
            set(_gpr_readcon_target readcon-core::readcon-core)
        endif()
    endif()
endif()

# CMake compiles gpr/<module> only. A second tree at the repo root is an
# unbuilt leftover whose headers can win via the source-dir include path.
execute_process(
    COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_single_source_tree.py"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    RESULT_VARIABLE _gpr_single_tree
    ERROR_VARIABLE _gpr_single_tree_err
    OUTPUT_QUIET
)
if(NOT _gpr_single_tree EQUAL 0)
    message(FATAL_ERROR "${_gpr_single_tree_err}")
endif()

# Private elementary functions for GP calculations. The object files are
# embedded in both static and shared builds, with no libm symbol interposition.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/subprojects/core-math/src/binary64/exp/exp.c")
    set(_gpr_core_math_source "${CMAKE_CURRENT_SOURCE_DIR}/subprojects/core-math")
else()
    include(FetchContent)
    FetchContent_Declare(gpr_core_math_source
        GIT_REPOSITORY https://gitlab.inria.fr/core-math/core-math.git
        GIT_TAG dae5dd8c0d5bd2691b45de28c9edbe12f067c3d3
        GIT_SUBMODULES "")
    FetchContent_MakeAvailable(gpr_core_math_source)
    set(_gpr_core_math_source "${gpr_core_math_source_SOURCE_DIR}")
endif()
add_library(gpr_core_math OBJECT
    "${_gpr_core_math_source}/src/binary64/exp/exp.c"
    "${_gpr_core_math_source}/src/binary64/log/log.c"
    subprojects/packagefiles/core-math/PrivateLgamma.c)
set_target_properties(gpr_core_math PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS ON
    C_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE ON)
target_include_directories(gpr_core_math PRIVATE "${_gpr_core_math_source}")
target_compile_definitions(gpr_core_math PRIVATE
    cr_exp=gpr_core_exp cr_log=gpr_core_log cr_lgamma=gpr_core_lgamma)
target_compile_options(gpr_core_math PRIVATE
    -ffp-contract=off -fno-fast-math -frounding-math -fno-math-errno)
# Architecture comes from CMAKE_C_FLAGS. Explicit FMA calls preserve
# fused rounding through libm when the target has no FMA instructions.

add_library(gpr_canonical_tiles SHARED gpr/linalg/CanonicalTileKernels.cpp)
target_link_libraries(gpr_canonical_tiles PRIVATE Eigen3::Eigen)
target_compile_definitions(gpr_canonical_tiles PRIVATE GPR_CANONICAL_TILES_BUILD)
target_compile_options(gpr_canonical_tiles PRIVATE -ffp-contract=off)
set_target_properties(gpr_canonical_tiles PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

# --- Library ---
# Keep this list aligned with meson.build gpr_optim_sources (unconditional TUs).
add_library(gpr_optim
    $<TARGET_OBJECTS:gpr_core_math>
    gpr/numerics/PortableMath.cpp
    backend/DistributionFunctions.cpp
    gpr/AtomicDimer.cpp
    gpr/AtomicDimerInit.cpp
    gpr/ParameterDefaults.cpp
    gpr/potentials/PotentialWrapper.cpp
    gpr/potentials/ActiveGP.cpp
    gpr/potentials/ActiveGPPotential.cpp
    gpr/potentials/EnginePotential.cpp
    gpr/potentials/OracleBatch.cpp
    gpr/potentials/AotiPackageIsa.cpp
    gpr/potentials/EngineRegistry.cpp
    gpr/potentials/RgpotFactory.cpp
    gpr/potentials/NestedEngineOracle.cpp
    gpr/potentials/GprMeanPotential.cpp
    gpr/auxiliary/Distance.cpp
    gpr/auxiliary/KabschAlign.cpp
    gpr/auxiliary/Sha256.cpp
    gpr/auxiliary/CutoffNeighbors.cpp
    gpr/auxiliary/PairCutoff.cpp
    gpr/auxiliary/Gradient.cpp
    gpr/auxiliary/InverseDistanceDescriptor.cpp
    gpr/auxiliary/InternalCoordinates.cpp
    gpr/auxiliary/ReactiveAtomTypes.cpp
    gpr/auxiliary/ProblemSetUp.cpp
    gpr/auxiliary/MlflowFileStore.cpp
    gpr/covariance_functions/AdditivePairKernel.cpp
    gpr/covariance_functions/ConstantCF.cpp
    gpr/covariance_functions/GeodesicHeatEnergyForceKernel.cpp
    gpr/covariance_functions/GeodesicCovarianceEvidence.cpp
    gpr/covariance_functions/ConstrainedChartCovariance.cpp
    gpr/covariance_functions/KernelOperator.cpp
    gpr/covariance_functions/ConditionedKernel.cpp
    gpr/covariance_functions/ManifoldEnergyForceKernel.cpp
    gpr/covariance_functions/Matern52.cpp
    gpr/covariance_functions/SpeciesEnvironmentKernel.cpp
    gpr/covariance_functions/SexpatCF.cpp
    gpr/covariance_functions/SexpatOperator.cpp
    gpr/dimer/Dimer.cpp
    gpr/irc/IRCDriver.cpp
    gpr/linalg/DenseLLTInverse.cpp
    gpr/linalg/OzakiScheme.cpp
    gpr/linalg/PredictProduct.cpp
    gpr/linalg/TwoStageEigen.cpp
    gpr/linalg/ArrowheadEigen.cpp
    gpr/linalg/CusolverInverse.cpp
    gpr/linalg/CusolverEigh.cpp
    gpr/linalg/TrainingProduct.cpp
    gpr/linalg/TrainingCholesky.cpp
    gpr/linalg/schemeii/SchemeII.cpp
    gpr/linalg/ProbeExecutor.cpp
    gpr/linalg/MpiCommunicator.cpp
    gpr/linalg/BackendContext.cpp
    gpr/linalg/LocalExecutor.cpp
    gpr/linalg/LinalgThreads.cpp
    gpr/linalg/EnvironmentGpuExecutor.cpp
    gpr/capi/gpr_optim_c.cpp
    gpr/neb/AcquisitionStrategy.cpp
    gpr/neb/oie/AcquisitionPolicy.cpp
    gpr/neb/GPNEB.cpp
    gpr/neb/LocalGP.cpp
    gpr/neb/PairSplineModel.cpp
    gpr/neb/BandTrace.cpp
    gpr/neb/EonRelaxClient.cpp
    gpr/neb/RgsaddleClient.cpp
    gpr/neb/IDPP.cpp
    gpr/neb/NEBPath.cpp
    gpr/neb/OCINEBController.cpp
    gpr/neb/OuterIterCompositionTrace.cpp
    gpr/neb/TrustGuard.cpp
    gpr/neb/SaddlePolish.cpp
    gpr/ml/ARDGridSearch.cpp
    gpr/ml/FactorizedLikelihood.cpp
    gpr/ml/GaussianProcessRegression.cpp
    gpr/ml/ObservationAcquisition.cpp
    gpr/ml/RgminObjective.cpp
    gpr/ml/gp/HyperparameterPosterior.cpp
    gpr/ml/gp/PairLocalKernel.cpp
    gpr/ml/gp/RobustRows.cpp
    gpr/ml/gp/BMA.cpp
    gpr/ml/gp/CovarianceAssembly.cpp
    gpr/ml/gp/Decompose.cpp
    gpr/ml/gp/EnergyGradient.cpp
    gpr/ml/gp/Hessian.cpp
    gpr/ml/gp/INLA.cpp
    gpr/ml/gp/LaplacePosterior.cpp
    gpr/ml/gp/LaplaceSlice.cpp
    gpr/ml/gp/Optimize.cpp
    gpr/ml/gp/Predict.cpp
    gpr/ml/gp/ActivePosterior.cpp
    gpr/ml/gp/RFF.cpp
    gpr/ml/gp/AtomicEnvironment.cpp
    gpr/ml/gp/StableBasis.cpp
    gpr/ml/gp/LowRankSolve.cpp
    gpr/ml/gp/DerivativeSKI.cpp
    gpr/ml/gp/IterGP.cpp
    gpr/ml/UncertaintyAwareSaddle.cpp
    gpr/ml/gp/DerivativeVecchia.cpp
    gpr/ml/gp/SVGD.cpp
    gpr/ml/gp/Variance.cpp
    gpr/ml/NoiseGridSearch.cpp
    gpr/ml/SCG.cpp
    gpr/ml/BayesianModelAveraging.cpp
    gpr/ml/LaplaceINLA.cpp
    gpr/ml/laplace/TCovSecondOrder.cpp
    gpr/ml/laplace/SteinVariational.cpp
    gpr/ml/laplace/SliceSampler.cpp
    gpr/ml/laplace/PsisLaplace.cpp
    gpr/ml/ObservationLikelihood.cpp
    gpr/ml/RandomFourierFeatures.cpp
    gpr/ml/RFFModel.cpp
    gpr/ml/AtomicInducingPosterior.cpp
    gpr/ml/StudentTProcessRegression.cpp
    gpr/ml/ScaleFreeTrustRegion.cpp
    gpr/ml/TrustRadius.cpp
    gpr/observation_models/LikGaussian.cpp
    gpr/optimization/GPMinimizer.cpp
    gpr/optimization/LBFGS.cpp
    gpr/optimization/SketchedHessianH0.cpp
    gpr/prior/PriorGaussian.cpp
    gpr/prior/PriorLogNormal.cpp
    gpr/prior/PriorLogUnif.cpp
    gpr/prior/PriorSqrtt.cpp
    gpr/prior/PriorT.cpp
    gpr/prior/PriorUnif.cpp
    managers/io/FileManager.cpp
    managers/io/ReadConLoader.cpp
    managers/io/SeedKernel.cpp
)
add_library(gpr_optim::gpr_optim ALIAS gpr_optim)
target_link_libraries(gpr_optim PUBLIC gpr_canonical_tiles)

target_include_directories(gpr_optim PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${_gpr_rgsaddle_include}>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(gpr_optim PUBLIC Eigen3::Eigen)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/gpr_optim_version.h.in
    "#define GPR_OPTIM_VERSION \"@PROJECT_VERSION@\"\n")
configure_file(${CMAKE_CURRENT_BINARY_DIR}/gpr_optim_version.h.in
    ${CMAKE_CURRENT_BINARY_DIR}/gpr_optim_version.h @ONLY)
target_include_directories(gpr_optim PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
if(GPR_OPTIM_USE_CHOLMOD)
    target_link_libraries(gpr_optim PUBLIC SuiteSparse::CHOLMOD)
    target_compile_definitions(gpr_optim PUBLIC GPR_LINALG_CHOLMOD)
endif()
if(GPR_OPTIM_USE_RGMIN)
    target_link_libraries(gpr_optim PUBLIC gpr_rgmin)
    target_compile_definitions(gpr_optim PUBLIC USE_RGMIN)
endif()
if(GPR_OPTIM_ALLOCATOR STREQUAL "mimalloc")
    target_link_libraries(gpr_optim PUBLIC mimalloc)
    target_compile_definitions(gpr_optim PUBLIC USE_MIMALLOC)
endif()
target_link_libraries(gpr_optim PRIVATE ${CMAKE_DL_LIBS})
# Periodic cutoff lists use linkcell; open axes use the potential's Vesin ABI.
# Name the compiled target so consumer link steps can locate its shared
# library even when gpr_optim is shared and the dependency is private.
target_link_libraries(gpr_optim PRIVATE linkcell::cpp linkcell::linkcell)
target_link_options(gpr_optim PRIVATE "$<$<PLATFORM_ID:Linux>:LINKER:-z,defs>")
if(TARGET rgpot::vesin)
    target_link_libraries(gpr_optim PRIVATE rgpot::vesin)
else()
    set(_gpr_vesin_source "${CMAKE_CURRENT_SOURCE_DIR}/subprojects/rgpot/third_party/vesin")
    if(DEFINED rgpot_SOURCE_DIR)
        set(_gpr_vesin_source "${rgpot_SOURCE_DIR}/third_party/vesin")
    endif()
    find_package(Threads REQUIRED)
    target_sources(gpr_optim PRIVATE "${_gpr_vesin_source}/vesin-single-build.cpp")
    target_include_directories(gpr_optim PRIVATE "${_gpr_vesin_source}")
    target_link_libraries(gpr_optim PRIVATE Threads::Threads)
endif()
if(GPR_OPTIM_USE_FEATOMIC)
    find_package(featomic 0.6.5 EXACT CONFIG REQUIRED)
    target_link_libraries(gpr_optim PUBLIC featomic::shared)
    target_compile_definitions(gpr_optim PUBLIC GPR_USE_FEATOMIC)
endif()
if(TARGET minimage::minimage)
    target_link_libraries(gpr_optim PUBLIC minimage::minimage)
elseif(TARGET minimage)
    target_link_libraries(gpr_optim PUBLIC minimage)
endif()
target_compile_features(gpr_optim PUBLIC cxx_std_20)

# Public potential adapters instantiate rgpot types in consumer code.
if(TARGET rgpot::rgpot)
    target_link_libraries(gpr_optim PUBLIC rgpot::rgpot)
elseif(TARGET rgpot)
    target_link_libraries(gpr_optim PUBLIC rgpot)
else()
    message(FATAL_ERROR "rgpot must provide its compiled potential target")
endif()

# --- Optional features ---
if(GPR_OPTIM_USE_OPENMP)
    target_link_libraries(gpr_optim PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(gpr_optim PRIVATE USE_OPENMP)
endif()

if(GPR_OPTIM_USE_HIGHWAY)
    target_sources(gpr_optim PRIVATE
        gpr/auxiliary/DistanceHwy.cpp
        gpr/auxiliary/GradientHwy.cpp
        gpr/covariance_functions/SexpatCFHwy.cpp
    )
    target_link_libraries(gpr_optim PRIVATE PkgConfig::HWY)
    target_compile_definitions(gpr_optim PRIVATE USE_HIGHWAY)
endif()

if(GPR_OPTIM_USE_READCON)
    target_compile_definitions(gpr_optim PUBLIC USE_READCON)
    target_link_libraries(gpr_optim PUBLIC ${_gpr_readcon_target})
endif()

# --- Tests ---
if(GPR_OPTIM_BUILD_TESTS)
    enable_testing()
    find_package(GTest REQUIRED)

    # Create a tests/ directory in the build tree so that relative includes
    # like ../../data_types/EigenHelpers.h resolve via -I <builddir>/tests/
    # (matches the meson pattern where -I builddir/tests is on the path).
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/tests)

    macro(gpr_add_test name)
        add_executable(${name} ${ARGN})
        target_link_libraries(${name} PRIVATE gpr_optim GTest::gtest_main)
        target_include_directories(${name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests
            ${CMAKE_CURRENT_BINARY_DIR}/tests
        )
        # Keep assertions enabled in tests regardless of build type.
        target_compile_options(${name} PRIVATE -UNDEBUG)
        add_test(NAME ${name} COMMAND ${name}
                 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    endmacro()

    add_executable(test_tile_product tests/gpr/linalg/TileProductTest.cpp)
    target_link_libraries(test_tile_product PRIVATE Eigen3::Eigen GTest::gtest_main gpr_canonical_tiles)
    target_include_directories(test_tile_product PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(test_tile_product PRIVATE -UNDEBUG -ffp-contract=off)
    add_test(NAME test_tile_product COMMAND test_tile_product)

    gpr_add_test(test_field tests/data_types/FieldTest.cpp)
    gpr_add_test(test_observation tests/data_types/ObservationTest.cpp)
    gpr_add_test(test_distance tests/gpr/auxiliary/DistanceTest.cpp)
    gpr_add_test(test_distance_classes tests/gpr/auxiliary/DistanceClassesTest.cpp)
    gpr_add_test(test_pair_cutoff tests/gpr/auxiliary/PairCutoffTest.cpp)
    gpr_add_test(test_pair_box_periodicity tests/gpr/auxiliary/PairBoxPeriodicityTest.cpp)
    gpr_add_test(test_internal_coordinates tests/gpr/auxiliary/InternalCoordinateTest.cpp)
    gpr_add_test(test_far_field_kernel tests/gpr/auxiliary/FarFieldKernelTest.cpp)
    gpr_add_test(test_far_field_descriptor tests/gpr/auxiliary/FarFieldDescriptorTest.cpp)
    gpr_add_test(test_gradient tests/gpr/auxiliary/GradientTest.cpp)
    gpr_add_test(test_scoped_heap tests/gpr/memory/ScopedHeapTest.cpp)
    gpr_add_test(test_problemsetup tests/gpr/auxiliary/ProblemSetUpTest.cpp)
    gpr_add_test(test_sexpatcf tests/gpr/covariance_functions/SexpatCFTest.cpp)
    gpr_add_test(test_constantcf tests/gpr/covariance_functions/ConstantCFTest.cpp)
    gpr_add_test(test_conditioned_kernel_projection tests/gpr/covariance_functions/ConditionedKernelProjectionTest.cpp)
    gpr_add_test(test_manifold_energy_force_kernel tests/gpr/covariance_functions/ManifoldEnergyForceKernelTest.cpp)
    gpr_add_test(test_stationary_chart_kernel tests/gpr/covariance_functions/StationaryChartKernelTest.cpp)
    gpr_add_test(test_matern52 tests/gpr/covariance_functions/Matern52Test.cpp)
    add_executable(test_fortran_ownership
        fortran/gpr_optim.f90 tests/fortran/HandleOwnershipTest.f90)
    target_link_libraries(test_fortran_ownership PRIVATE gpr_optim)
    add_test(NAME test_fortran_ownership COMMAND test_fortran_ownership)
    if(GPR_OPTIM_USE_FEATOMIC)
        gpr_add_test(test_featomic_environment tests/gpr/covariance_functions/FeatomicEnvironmentTest.cpp)
    endif()
    gpr_add_test(test_dimer tests/gpr/dimer/DimerTest.cpp)
    gpr_add_test(test_dimerrotrem tests/gpr/dimer/DimerRotRemTest.cpp)
    gpr_add_test(test_gpr tests/gpr/ml/GaussianProcessRegressionTest.cpp
        tests/gpr/numerics/PortableMathTest.cpp)
    gpr_add_test(test_precision_matrix tests/gpr/ml/PrecisionMatrixTest.cpp)
    gpr_add_test(test_scg tests/gpr/ml/SCGTest.cpp)
    gpr_add_test(test_rgmin_objective tests/gpr/ml/RgminObjectiveTest.cpp)
    if(NOT GPR_OPTIM_USE_RGMIN)
        # Exercise the adapter even when the library uses built-in solvers.
        target_sources(test_rgmin_objective PRIVATE gpr/ml/RgminObjective.cpp)
        target_compile_definitions(test_rgmin_objective PRIVATE USE_RGMIN)
        target_link_libraries(test_rgmin_objective PRIVATE gpr_rgmin)
    endif()
    gpr_add_test(test_likgauss tests/gpr/observation_models/LikGaussianTest.cpp)
    gpr_add_test(test_cuh2pot tests/gpr/potentials/CuH2PotTest.cpp)
    gpr_add_test(test_potentialwrapper tests/gpr/potentials/PotentialWrapperTest.cpp)
    gpr_add_test(test_prior_gauss tests/gpr/prior/PriorGaussianTest.cpp)
    gpr_add_test(test_prior_lognormal tests/gpr/prior/PriorLogNormalTest.cpp)
    gpr_add_test(test_prior_logunif tests/gpr/prior/PriorLogUnifTest.cpp)
    gpr_add_test(test_prior_sqrtt tests/gpr/prior/PriorSqrttTest.cpp)
    gpr_add_test(test_prior_tt tests/gpr/prior/PriorTTest.cpp)
    gpr_add_test(test_prior_unif tests/gpr/prior/PriorUnifTest.cpp)
    gpr_add_test(test_atomic_dimer tests/gpr/AtomicDimerTest.cpp)
    add_library(escape_runtime_fixture SHARED tests/gpr/neb/EscapeRuntimeFixture.cpp)
    target_include_directories(escape_runtime_fixture PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR} ${_gpr_rgsaddle_include})
    target_compile_features(escape_runtime_fixture PRIVATE cxx_std_20)
    add_library(armijo_runtime_fixture SHARED
        tests/gpr/neb/ArmijoRuntimeFixture.cpp)
    target_include_directories(armijo_runtime_fixture PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR} ${_gpr_rgsaddle_include})
    target_compile_features(armijo_runtime_fixture PRIVATE cxx_std_20)
    add_dependencies(test_atomic_dimer escape_runtime_fixture armijo_runtime_fixture)
    target_link_libraries(test_atomic_dimer PRIVATE ${CMAKE_DL_LIBS})
    set_tests_properties(test_atomic_dimer PROPERTIES
        ENVIRONMENT "GPR_TEST_RGSADDLE_LIBRARY=$<TARGET_FILE:escape_runtime_fixture>;GPR_TEST_ARMIJO_LIBRARY=$<TARGET_FILE:armijo_runtime_fixture>")
    add_library(fake_engine SHARED tests/gpr/potentials/FakeEngine.cpp)
    target_include_directories(fake_engine PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_features(fake_engine PRIVATE cxx_std_20)
    gpr_add_test(test_engine_potential tests/gpr/potentials/EnginePotentialTest.cpp)
    target_link_libraries(test_engine_potential PRIVATE ${CMAKE_DL_LIBS})
    add_dependencies(test_engine_potential fake_engine)
    set_tests_properties(test_engine_potential PROPERTIES
        ENVIRONMENT "GPR_FAKE_ENGINE_LIBRARY=$<TARGET_FILE:fake_engine>")
    gpr_add_test(test_dimer_integration tests/gpr/DimerIntegrationTest.cpp)
    gpr_add_test(test_ci_index_certificate tests/gpr/neb/ClimbingImageIndexCertificateTest.cpp)
    gpr_add_test(test_rgsaddle_client tests/gpr/neb/RgsaddleClientTest.cpp)
    foreach(_abi_minor IN ITEMS 13 14)
        add_library(rgsaddle_abi_${_abi_minor}_fixture SHARED
            tests/gpr/neb/RgsaddleAbiFixture.cpp)
        target_include_directories(rgsaddle_abi_${_abi_minor}_fixture PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR} ${_gpr_rgsaddle_include})
        target_compile_definitions(rgsaddle_abi_${_abi_minor}_fixture PRIVATE
            GPR_TEST_RGSADDLE_ABI_MINOR=${_abi_minor})
        add_dependencies(test_rgsaddle_client
            rgsaddle_abi_${_abi_minor}_fixture)
        set_property(TEST test_rgsaddle_client APPEND PROPERTY ENVIRONMENT
            "GPR_TEST_RGSADDLE_ABI_${_abi_minor}=$<TARGET_FILE:rgsaddle_abi_${_abi_minor}_fixture>")
    endforeach()
    gpr_add_test(test_distfuncs tests/backend/DistributionFunctionsTest.cpp)
    gpr_add_test(test_managers_io tests/managers/io/FileManagerTest.cpp)
    gpr_add_test(test_readcon_loader tests/managers/io/ReadConLoaderTest.cpp)
    gpr_add_test(test_gprd_cli tests/gpr/GprdCliTest.cpp)
    gpr_add_test(test_atomic_inducing tests/gpr/ml/AtomicInducingPosteriorTest.cpp)
    gpr_add_test(test_atomic_environment_model tests/gpr/ml/AtomicEnvironmentModelTest.cpp)
    gpr_add_test(test_lbfgs tests/gpr/optimization/LBFGSTest.cpp)
    gpr_add_test(test_irc_driver tests/gpr/irc/IRCDriverTest.cpp)
    gpr_add_test(test_eigenbackend tests/gpr/linalg/EigenBackendTest.cpp)
    gpr_add_test(test_symmetric_covariance_cholesky tests/gpr/ml/gp/SymmetricCovarianceCholeskyTest.cpp)
    gpr_add_test(test_covariance_equilibration tests/gpr/linalg/CovarianceEquilibrationTest.cpp)
    gpr_add_test(test_rgpot_wrapper tests/gpr/potentials/RgpotWrapperTest.cpp)
    gpr_add_test(test_rgpot_factory tests/gpr/potentials/RgpotFactoryTest.cpp)
    gpr_add_test(test_neb tests/gpr/neb/NEBPathTest.cpp)
    gpr_add_test(test_gpneb
        tests/gpr/neb/GPNEBConfigTest.cpp
        tests/gpr/neb/GPNEBDiagnosticsTest.cpp
        tests/gpr/neb/ParameterDefaultsTest.cpp
        tests/gpr/neb/GPNEBAcquisitionTest.cpp
        tests/gpr/neb/GPNEBCoreTest.cpp
        tests/gpr/neb/GPNEBIntegrationTest.cpp
        tests/gpr/neb/GPNEBOieTest.cpp
        tests/gpr/neb/GPNEBSessionTest.cpp
        tests/gpr/neb/OCINEBControllerTest.cpp)
    gpr_add_test(test_analytical_potentials tests/gpr/potentials/AnalyticalPotentialsTest.cpp)
    gpr_add_test(test_tersoff_potential tests/gpr/potentials/TersoffPotentialTest.cpp)
    gpr_add_test(test_parameter_search tests/gpr/bo/ParameterSearchTest.cpp)
    gpr_add_test(test_radial_derivative tests/gpr/bo/RadialDerivativeTest.cpp)
    gpr_add_test(test_radial_expression tests/gpr/bo/RadialExpressionTest.cpp)
    gpr_add_test(test_factorized tests/gpr/ml/FactorizedLikelihoodTest.cpp)
    gpr_add_test(test_tp tests/gpr/ml/StudentTProcessRegressionTest.cpp)
    gpr_add_test(test_bma tests/gpr/ml/BayesianModelAveragingTest.cpp)
    gpr_add_test(test_rff tests/gpr/ml/RandomFourierFeaturesTest.cpp)
    gpr_add_test(test_far_field_rff tests/gpr/ml/FarFieldRFFModelTest.cpp)
    gpr_add_test(test_trust tests/gpr/ml/TrustRadiusTest.cpp)
    gpr_add_test(test_measured_index_zero_metric tests/gpr/optimization/MeasuredIndexZeroMetricTest.cpp)
    gpr_add_test(test_gpminimizer tests/gpr/optimization/GPMinimizerTest.cpp)
    gpr_add_test(test_capi_uq_dispatch tests/gpr/capi/CapiUqDispatchTest.cpp)
    gpr_add_test(test_capi_lifecycle tests/gpr/capi/CapiLifecycleTest.cpp)
    gpr_add_test(test_capi_potential tests/gpr/capi/CapiPotentialTest.cpp)
    gpr_add_test(test_reactive_atom_types tests/gpr/auxiliary/ReactiveAtomTypesTest.cpp)

    if(GPR_OPTIM_USE_HIGHWAY)
        gpr_add_test(test_sexpatcf_hwy
            tests/gpr/covariance_functions/SexpatCFHwyTest.cpp)
    endif()
endif()

if(GPR_OPTIM_MAIN_PROJECT)
    add_executable(gprd main.cpp)
    target_link_libraries(gprd PRIVATE gpr_optim)
    if(GPR_OPTIM_USE_READCON)
        target_link_libraries(gprd PRIVATE ${_gpr_readcon_target})
    endif()
endif()

# --- Install ---
if(GPR_OPTIM_INSTALL)
    include(GNUInstallDirs)

    install(TARGETS gpr_optim gpr_canonical_tiles
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )

    install(FILES "${_gpr_rgsaddle_include}/rgsaddle.h"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )

    # Public API forwarding headers
    install(DIRECTORY include/gpr_optim
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )

    # Internal headers needed by forwarding headers (relative ../gpr/... paths)
    foreach(dir gpr backend structures data_types managers)
        install(DIRECTORY ${dir}/
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/${dir}
            FILES_MATCHING
                PATTERN "*.h"
                PATTERN "*.inl"
        )
    endforeach()

    # No find_package(gpr_optim) config is installed. Downstream CMake
    # consumers use FetchContent or add_subdirectory.
    # The ALIAS target gpr_optim::gpr_optim works for both patterns.
endif()
