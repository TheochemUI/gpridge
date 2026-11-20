// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

// Every Kokkos::deep_copy in the library goes through audited_deep_copy, so
// the transfer audit (kokkosTransferAuditStats) sees each copy. A raw
// Kokkos::deep_copy elsewhere would leave a transfer pin reading zero for a
// copy that happened. The KokkosResidentOperation tests catch such a copy
// through the copies Kokkos itself reports, and
// scripts/check_kokkos_deep_copy.py refuses the spelling outside this header.

#include <Kokkos_Core.hpp>
#include <cstddef>
#include <type_traits>

namespace gpr::linalg::detail {

void recordKokkosDeepCopy(bool source_host, bool destination_host,
                          std::size_t bytes) noexcept;
void recordKokkosMirrorCreate(std::size_t bytes) noexcept;
void recordKokkosBoundaryToExecution(std::size_t bytes) noexcept;
void recordKokkosBoundaryToHost(std::size_t bytes) noexcept;

/// What the calling thread is inside when Kokkos reports a deep_copy.
/// ThirdParty marks Kokkos Kernels calls, whose internal copies are not
/// gpridge transfers. A copy reported in the Unaudited context bypassed
/// audited_deep_copy.
enum class KokkosCopyContext { Unaudited, Audited, ThirdParty };

KokkosCopyContext kokkosCopyContext() noexcept;

class KokkosCopyScope {
public:
    explicit KokkosCopyScope(KokkosCopyContext context) noexcept;
    ~KokkosCopyScope();
    KokkosCopyScope(const KokkosCopyScope&) = delete;
    KokkosCopyScope& operator=(const KokkosCopyScope&) = delete;

private:
    KokkosCopyContext previous_;
};

template <class MemorySpace>
inline constexpr bool is_host_space_v =
    std::is_same_v<std::remove_cv_t<MemorySpace>, Kokkos::HostSpace>;

/// Internal stays on one side of the host/execution boundary. ToExecution
/// and ToHost are the logical crossings the transfer pins count, recorded
/// even when both views are HostSpace.
enum class CopyRole { Internal, ToExecution, ToHost };

template <class View>
inline std::size_t view_bytes(const View& view)
{
    return view.span() * sizeof(typename View::value_type);
}

template <class DestinationView, class SourceView>
inline void record_audited_copy(std::size_t bytes, CopyRole role)
{
    constexpr bool source_host =
        is_host_space_v<typename SourceView::memory_space>;
    constexpr bool destination_host =
        is_host_space_v<typename DestinationView::memory_space>;
    if (role == CopyRole::ToExecution) {
        recordKokkosBoundaryToExecution(bytes);
        if (source_host && destination_host) recordKokkosMirrorCreate(bytes);
    } else if (role == CopyRole::ToHost) {
        recordKokkosBoundaryToHost(bytes);
        if (source_host && destination_host) recordKokkosMirrorCreate(bytes);
    }
    recordKokkosDeepCopy(source_host, destination_host, bytes);
}

template <class DestinationView, class SourceView,
          std::enable_if_t<Kokkos::is_view_v<SourceView>, int> = 0>
inline void audited_deep_copy(const DestinationView& destination,
                              const SourceView& source, std::size_t bytes,
                              CopyRole role)
{
    record_audited_copy<DestinationView, SourceView>(bytes, role);
    const KokkosCopyScope audited(KokkosCopyContext::Audited);
    Kokkos::deep_copy(destination, source);
}

template <class ExecutionSpace, class DestinationView, class SourceView,
          std::enable_if_t<Kokkos::is_view_v<SourceView>, int> = 0>
inline void audited_deep_copy(const ExecutionSpace& execution,
                              const DestinationView& destination,
                              const SourceView& source, std::size_t bytes,
                              CopyRole role)
{
    record_audited_copy<DestinationView, SourceView>(bytes, role);
    const KokkosCopyScope audited(KokkosCopyContext::Audited);
    Kokkos::deep_copy(execution, destination, source);
}

template <class ExecutionSpace, class DestinationView, class SourceView,
          std::enable_if_t<Kokkos::is_view_v<SourceView>, int> = 0>
inline void audited_deep_copy(const ExecutionSpace& execution,
                              const DestinationView& destination,
                              const SourceView& source, CopyRole role)
{
    audited_deep_copy(execution, destination, source, view_bytes(destination),
                      role);
}

/// Fill of a view with one value. The value starts in no memory space, so
/// the fill is recorded as an internal copy in the destination's space.
template <class ExecutionSpace, class DestinationView, class Value,
          std::enable_if_t<!Kokkos::is_view_v<Value>, int> = 0>
inline void audited_deep_copy(const ExecutionSpace& execution,
                              const DestinationView& destination,
                              const Value& value)
{
    record_audited_copy<DestinationView, DestinationView>(
        view_bytes(destination), CopyRole::Internal);
    const KokkosCopyScope audited(KokkosCopyContext::Audited);
    Kokkos::deep_copy(execution, destination, value);
}

}  // namespace gpr::linalg::detail
