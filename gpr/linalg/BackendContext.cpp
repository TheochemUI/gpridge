// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "BackendContext.h"

#include <stdexcept>

namespace gpr::linalg {

BackendContext::BackendContext(
    std::shared_ptr<const MpiCommunicator> communication)
    : communication_(std::move(communication))
{
    if (!communication_)
        throw std::invalid_argument("backend context requires communication");
}

MpiContext BackendContext::mpi() const
{
    if (communication_) return communication_->view();
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    int initialized = 0, finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (initialized && !finalized) return MpiContext::world();
#endif
    return MpiContext::local();
}

int BackendContext::memorySharingRanks() const
{
#ifdef GPR_LINALG_SCALAPACK
    if (distributed_ && distributed_->grid_generation() > 0)
        return distributed_->node_ranks();
#endif
    return mpi().nprocs;
}

#ifdef GPR_LINALG_SCALAPACK
DistributedState& BackendContext::distributed() const
{
    if (!distributed_) {
        if (!communication_) {
            int initialized = 0;
            MPI_Initialized(&initialized);
            if (!initialized) {
                // The compatibility runtime owns MPI until process exit.
                // Its factor storage is separate from this workspace.
                auto& runtime = DistributedState::instance();
                runtime.initialize();
                communication_ = runtime.communication();
            } else {
                communication_ =
                    std::make_shared<MpiCommunicator>(MPI_COMM_WORLD);
            }
        }
        distributed_ = std::make_shared<DistributedState>(communication_);
    }
    return *distributed_;
}
#endif

}  // namespace gpr::linalg
