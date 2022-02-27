#ifndef PY_PRIORBASE_H
#define PY_PRIORBASE_H

// clang-format off
#include "../../../gpr/prior/PriorBase.h"
#include "../../py_wrapper.hpp"
// clang-format on

template <class PriorBaseTmpl = gpr::PriorBase>
class PyPriorBaseFactory : public PriorBaseTmpl {
public:
    using PriorBaseTmpl::PriorBaseTmpl;
    double calculateLogPrior(const gpr::Field<double> &x) override {
        PYBIND11_OVERRIDE_PURE(double, PriorBaseTmpl, calculateLogPrior,  x);
    };
    gpr::Field<double> calculateLogPriorGradient(const gpr::Field<double> &x) override {
        PYBIND11_OVERRIDE_PURE(gpr::Field<double>, PriorBaseTmpl, calculateLogPriorGradient,  x);
    };
};

#endif /* PY_PRIORBASE_H */
