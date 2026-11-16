// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_LINALG_MPI_COMMUNICATOR_H_
#define GPR_LINALG_MPI_COMMUNICATOR_H_

#include "MpiContext.h"

namespace gpr::linalg {

/// Owns an independent communication space on the caller's process group.
/// Construction is collective. Components share its lifetime through
/// shared_ptr<const MpiCommunicator> and borrow view() for synchronous work.
/// All participants use the same collective order and destroy their owners
/// before MPI_Finalize. This object neither initializes nor finalizes MPI.
class MpiCommunicator {
public:
    explicit MpiCommunicator(MpiCommType source);
    ~MpiCommunicator();

    MpiCommunicator(const MpiCommunicator&) = delete;
    MpiCommunicator& operator=(const MpiCommunicator&) = delete;

    [[nodiscard]] MpiContext view() const noexcept
    {
        return view_;
    }

private:
    MpiContext view_;
};

}  // namespace gpr::linalg

#endif
