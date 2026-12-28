// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "BackendContext.h"

#include <limits>
#include <stdexcept>

#include "TeamFactor.h"
#include "TrainingCholesky.h"
#ifdef GPR_LINALG_SCALAPACK
#include "CanonicalTriangular.h"
#endif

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
    return communication_ ? communication_->view() : MpiContext::activeWorld();
}

bool BackendContext::factorReplicatedLower(EigenMatrix& lower,
                                           bool collective) const
{
    if (lower.rows() != lower.cols() ||
        lower.rows() > std::numeric_limits<int>::max())
        return false;
    if (lower.rows() == 0) return true;
#ifdef GPR_LINALG_SCALAPACK
    const int n = static_cast<int>(lower.rows());
    if (collective) {
        auto& st = distributed();
        st.initialize();
        int desc[9];
        auto tiles = st.scatter(lower, n, n, desc);
        // The model still owns the training factor. This short-lived
        // covariance must not replace it or its cached transpose.
        if (!factorDistributedLower(st, tiles.data(), desc, n)) return false;
        lower.resize(0, 0);
        lower = st.gather(tiles.data(), desc, n, n);
        return true;
    }
    if (trainingCholeskyDistributedSelected(n))
        return trainingCholeskyLower(lower);
    // Match the collective path's tile-ordered arithmetic without entering MPI.
    int nb = DistributedState::recommended_block_size(64, 1);
    if (distributed_) {
        if (distributed_->grid_generation() > 0) {
            nb = distributed_->block_size();
        } else if (const int configured =
                       distributed_->effective_configured_block_size();
                   configured > 0) {
            nb = DistributedState::recommended_block_size(configured, 1);
        }
    }
    return canonical::potrfLowerLocal(
        lower.data(), static_cast<int>(lower.outerStride()), n, nb);
#else
    (void)collective;
    return trainingCholeskySelected(lower.rows()) ? trainingCholeskyLower(lower)
                                                  : teamCholeskyLower(lower);
#endif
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
