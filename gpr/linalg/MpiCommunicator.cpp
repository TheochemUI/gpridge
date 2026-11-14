// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "MpiCommunicator.h"

#include <stdexcept>

namespace gpr::linalg {

MpiCommunicator::MpiCommunicator(MpiCommType source)
{
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    if (source == MPI_COMM_NULL)
        throw std::invalid_argument("cannot own a null MPI communicator");
    view_ = MpiContext::fromCommunicator(source);
    if (MPI_Comm_dup(source, &view_.comm) != MPI_SUCCESS)
        throw std::runtime_error("could not duplicate MPI communicator");
#else
    (void)source;
    throw std::logic_error("MPI communicator requires an MPI build");
#endif
}

MpiCommunicator::~MpiCommunicator()
{
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized && view_.comm != MPI_COMM_NULL) MPI_Comm_free(&view_.comm);
#endif
}

}  // namespace gpr::linalg
