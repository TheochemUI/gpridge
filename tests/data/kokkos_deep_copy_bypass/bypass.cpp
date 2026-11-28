// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
//
// Input for test_kokkos_deep_copy_bypass_caught. Not compiled. Each call
// below moves data without audited_deep_copy, and the checker must report
// all three. The commented-out call is not code and must not be reported.

void upload(Kokkos::View<double*> device,
            Kokkos::View<double*, Kokkos::HostSpace> host)
{
    Kokkos::deep_copy(device, host);
    deep_copy(device, host);
    auto mirror =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, device);
    // Kokkos::deep_copy(host, device);
}
