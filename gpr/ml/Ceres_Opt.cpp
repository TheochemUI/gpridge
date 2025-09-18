#include "Ceres_Opt.h"

namespace funcmin {

Ceres_Opt::Ceres_Opt()
{
    settings.setDefault();
    failedOptim = false;
}

Ceres_Opt::~Ceres_Opt()
{
    settings.setDefault();
}
}  // namespace funcmin
