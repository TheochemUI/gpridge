#include "HiGHS_IPM.hpp"

namespace funcmin {

HiGHS_IPM::HiGHS_IPM()
{
    settings.setDefault();
    failedOptim = false;
}

} /* namespace funcmin */
