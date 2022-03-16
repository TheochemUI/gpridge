project('gprd', 'cpp',
  version : '0.1',
  default_options : ['warning_level=3', 'cpp_std=c++17'])

host_system = host_machine.system()
gprd_extra_args = ['-lpcap']
# Add conditionals
if host_system == 'darwin'
  gprd_extra_args += ['-DOSX=TRUE']
endif

# Handle Eigen dependencies gracefully
eigen = dependency('Eigen3', method : 'cmake', modules : ['Eigen3::Eigen'], required : false)
if eigen.found()
  eigen_dep = eigen
else
  eigen_proj = subproject(eigen)
  eigen_dep = eigen_proj.get_variable('eigen_dep')
endif

libgprd = library('gprdimer',
          'backend/DistributionFunctions.cpp',
          'gpr/auxiliary/Distance.cpp',
          'gpr/auxiliary/ProblemSetUp.cpp',
          'gpr/auxiliary/Gradient.cpp',
          'gpr/covariance_functions/ConstantCF.cpp',
          'gpr/covariance_functions/SexpatCF.cpp',
          'gpr/dimer/Dimer.cpp',
          'gpr/optimization/LBFGS.cpp',
          'gpr/ml/GaussianProcessRegression.cpp',
          'gpr/ml/SCG.cpp',
          'gpr/observation_models/LikGaussian.cpp',
          'gpr/prior/PriorGaussian.cpp',
          'gpr/prior/PriorLogUnif.cpp',
          'gpr/prior/PriorSqrtt.cpp',
          'gpr/prior/PriorT.cpp',
          'gpr/prior/PriorUnif.cpp',
          'gpr/potentials/EAMPotential.cpp',
          'gpr/AtomicDimer.cpp',
          'gpr/AtomicDimerInit.cpp',
          'managers/io/FileManager.cpp',
           dependencies : eigen_dep,
           install : true)

libgprd_dep = declare_dependency(link_with : libgprd)

if (not meson.is_subproject())
  test_deps = []
  # Handle GTest dependencies gracefully
  gtest = dependency('gtest', required : false)
  if gtest.found()
    test_deps += gtest
  else
    gtest_proj = subproject('gtest')
    test_deps += gtest_proj.get_variable('gtest_dep')
    test_deps += gtest_proj.get_variable('gmock_dep')
  endif

  add_languages('fortran', required: true)
  fc = meson.get_compiler('fortran')

  gprd_deps = [
    test_deps,
    eigen_dep,
    libgprd_dep
  ]

  executable('gprd',
             'main.cpp',
             dependencies : gprd_deps,
             install : true)

  # For the tests
  executable('mEAMCUH2',
             'gpr/eam_potential_fortran/main.f90',
             'gpr/eam_potential_fortran/eamroutines.f90',
            )
  # Needed to run the executable
  configure_file(input: 'pot.par',  output: 'pot.par',  copy: true)
  configure_file(input: 'tmp.con',  output: 'tmp.con',  copy: true)
  run_command('bash', '-c', 'cp -r $MESON_SOURCE_ROOT/input $MESON_BUILD_ROOT/input')

# ---------------------- Bindings
py = import('python').find_installation()
python_dep = py.dependency()
pyb11f_deps = [ python_dep ]
fmt_dep = dependency('fmt', method : 'cmake',  modules : ['fmt::fmt'],  required : false)


pyb11f_deps += [gprd_deps, fmt_dep,
               dependency('python3'),
               dependency('pybind11'),
               declare_dependency(link_args: '-lstdc++') ]

pyb11f = py.extension_module('pyegpr',
          sources : [
            'pybinds/py_wrapper.cc',
            'pybinds/data_types/py_vector3_reg.cc',
            'pybinds/data_types/py_field.cc',
            'pybinds/data_types/py_coord.cc',
            'pybinds/py_structures.cc',
            'pybinds/py_managers.cc', # Not working
            'pybinds/gpr/potentials/py_eampotential.cc',
            'pybinds/gpr/priors/py_priorbase.cc',
            'pybinds/gpr/priors/py_priors.cc',
            'pybinds/gpr/observation_models/py_likgaussian.cc',
            'pybinds/gpr/covariance_functions/py_sexpatcf.cc',
            'pybinds/gpr/covariance_functions/py_constantcf.cc',
            'pybinds/gpr/auxiliary/py_distance.cc',
            'pybinds/gpr/auxiliary/py_gradient.cc',
            'pybinds/gpr/py_dimer.cc',
            'pybinds/gpr/py_lbfgs.cc',
            'pybinds/gpr/py_scg.cc',
            'pybinds/gpr/py_gaussianprocessregression.cc',
            'pybinds/gpr/py_atomicdimer.cc',
            # 'pybinds/gpr/auxiliary/py_problemsetup.cc',
            ],
          dependencies : pyb11f_deps,
          link_with : libgprd,
          cpp_args : gprd_extra_args,
          install : true,
          )
endif
