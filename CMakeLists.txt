add_library(
  gprdimer SHARED
  gpr/AtomicDimer.cpp
  gpr/AtomicDimerInit.cpp
  backend/DistributionFunctions.cpp
  gpr/auxiliary/ProblemSetUp.cpp
  gpr/auxiliary/Gradient.cpp
  gpr/auxiliary/Distance.cpp
  gpr/prior/PriorGaussian.cpp
  gpr/prior/PriorLogUnif.cpp
  gpr/prior/PriorSqrtt.cpp
  gpr/prior/PriorT.cpp
  gpr/dimer/LBFGS.cpp
  gpr/covariance_functions/ConstantCF.cpp
  gpr/covariance_functions/SexpatCF.cpp
  gpr/observation_models/LikGaussian.cpp
  gpr/ml/GaussianProcessRegression.cpp
  gpr/ml/SCG.cpp)
