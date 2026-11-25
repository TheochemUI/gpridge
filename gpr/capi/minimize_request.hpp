// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// The per-thread minimizer request that
// gpr_minimize_request_max_inner_steps sets, and the call frame that takes
// it. This is internal to the library and its bindings. It is not part of the
// C ABI and is not installed.

#ifndef GPR_CAPI_MINIMIZE_REQUEST_HPP
#define GPR_CAPI_MINIMIZE_REQUEST_HPP

namespace gpr {
namespace capi {
namespace detail {

/// The pending max_inner_steps request of the calling thread, or -1 when none
/// is pending. Does not consume it.
int pending_minimize_request() noexcept;

/// Returns the pending request of the calling thread and leaves none pending.
int take_minimize_request() noexcept;

/// The frame of one minimizer call on the calling thread's call stack.
///
/// The call takes the request pending at its entry, so a request is spent by
/// the first call that starts after it was made, including a call that
/// rejects its arguments. The slot is empty for as long as the call runs,
/// which is what keeps a nested minimizer call made from an oracle callback
/// from inheriting its caller's request. The frame keeps what it took, so an
/// inner call has no effect on it. A request made inside a callback is made
/// against the then-empty slot: the nested call it precedes takes it, and one
/// no call takes is still pending when the outer call returns.
///
/// A Python search that takes its settings from MinimizationConfig holds one
/// for the same entry rule: a request made before it cannot reach a later C
/// search on the thread.
class MinimizeRequestScope {
public:
    MinimizeRequestScope() noexcept : max_inner_steps_(take_minimize_request())
    {
    }
    MinimizeRequestScope(const MinimizeRequestScope&) = delete;
    MinimizeRequestScope& operator=(const MinimizeRequestScope&) = delete;

    /// The inner-step cap this call was asked for, or -1 for the default.
    [[nodiscard]] int max_inner_steps() const noexcept
    {
        return max_inner_steps_;
    }

private:
    int max_inner_steps_;
};

}  // namespace detail
}  // namespace capi
}  // namespace gpr

#endif
