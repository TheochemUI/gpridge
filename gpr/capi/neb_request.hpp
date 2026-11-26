// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// The lifetime of the per-thread SIDPP request that gpr_neb_request_sidpp
// sets. This is internal to the library and its bindings. It is not part of
// the C ABI and is not installed.

#ifndef GPR_CAPI_NEB_REQUEST_HPP
#define GPR_CAPI_NEB_REQUEST_HPP

namespace gpr {
namespace capi {
namespace detail {

/// Drops the SIDPP request the calling thread has pending. The index
/// certificate request of gpr_neb_request_index_certificate is left alone.
void clear_sidpp_request() noexcept;

/// Drops a pending vibrational-stencil request. The index certificate
/// request is left alone.
void clear_vibrational_stencil_request() noexcept;

/// Clears the calling thread's SIDPP request when the NEB search that owns the
/// scope ends, however it ends: a result, a rejected argument or an
/// exception. A search that takes its settings from a configuration object
/// instead of the C request holds one so that a request set before it cannot
/// reach the next search on the thread.
class NebRequestScope {
public:
    NebRequestScope() = default;
    NebRequestScope(const NebRequestScope&) = delete;
    NebRequestScope& operator=(const NebRequestScope&) = delete;
    ~NebRequestScope()
    {
        clear_sidpp_request();
        clear_vibrational_stencil_request();
    }
};

}  // namespace detail
}  // namespace capi
}  // namespace gpr

#endif
