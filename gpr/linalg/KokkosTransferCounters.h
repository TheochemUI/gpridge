// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
//
// Counts used by the resident Kokkos posterior (KokkosDensePosterior) and by
// the operator algebra. A bulk counter is one host<->device copy of a vector
// or matrix. Scalar bytes are the single values copied back as a result.
// The fields are the residency work's counters; this header only lets a
// caller that does not include Kokkos name them.

#ifndef GPR_LINALG_KOKKOS_TRANSFER_COUNTERS_H_
#define GPR_LINALG_KOKKOS_TRANSFER_COUNTERS_H_

#include <cstddef>

namespace gpr::linalg::detail {

struct TransferCounters {
    std::size_t bulk_host_to_device = 0;
    std::size_t bulk_device_to_host = 0;
    std::size_t scalar_device_to_host_bytes = 0;
};

}  // namespace gpr::linalg::detail

#endif  // GPR_LINALG_KOKKOS_TRANSFER_COUNTERS_H_
