// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// The lifetime of the per-thread minimizer request that
// gpr_minimize_request_max_inner_steps sets. This is internal to the
// library and its bindings. It is not part of the C ABI and is not
// installed.

#ifndef GPR_CAPI_MINIMIZE_REQUEST_HPP
#define GPR_CAPI_MINIMIZE_REQUEST_HPP

namespace gpr {
namespace capi {
namespace detail {

/// Drops any pending max_inner_steps request on the calling thread.
void clear_minimize_request() noexcept;

/// Clears the calling thread's minimize request when the minimizer call that
/// owns the scope ends, however it ends: a result, a rejected argument or an
/// exception. A Python search that takes its settings from MinimizationConfig
/// holds one so that a request set before it cannot reach a later C search on
/// the thread.
class MinimizeRequestScope {
public:
    MinimizeRequestScope() = default;
    MinimizeRequestScope(const MinimizeRequestScope&) = delete;
    MinimizeRequestScope& operator=(const MinimizeRequestScope&) = delete;
    ~MinimizeRequestScope()
    {
        clear_minimize_request();
    }
};

}  // namespace detail
}  // namespace capi
}  // namespace gpr

#endif
