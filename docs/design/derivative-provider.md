# Derivative-provider design

## Scope

`gpr::derivatives::DerivativeProvider` is a small, type-erased C++ interface for
the Hessian of a scalar energy and its action on a vector. It is independent of
the GP, optimizer, and potential implementations so the same contract can be
used in gpridge, rgsaddle, and rgpot.

The interface deliberately does not expose a C ABI. The reserved gpridge C ABI
minor versions 1.14 and 1.15 are therefore unaffected.

```cpp :eval no :why interface signature fragment
bool hessian(const Vector& x, Matrix& H, std::string* reason = nullptr) const noexcept;
bool hessianVector(const Vector& x, const Vector& v, Vector& Hv,
                   std::string* reason = nullptr) const noexcept;
```

Both methods return `false` for an unavailable derivative, invalid finite input,
provider failure, a thrown callback exception, a shape mismatch, or non-finite
output. Callback exceptions are caught at the provider boundary rather than
unwinding into the caller. On failure the output is empty and, when `reason` is
non-null, `*reason` describes the failure; on success `*reason` is cleared. A
successful Hessian is `x.size()` square and a successful action has `x.size()`
elements.

The contract always means derivatives of an energy:

`H = d²E/dx²` and `Hv = (d²E/dx²)v`.

A force callback means the physical force `F = -dE/dx`, so a provider built
from forces returns `H = -dF/dx`. This sign rule is part of the portable
interface and must not be changed by an optimizer.

No provider symmetrizes its result. Asymmetry is useful evidence of an
inconsistent force callback, finite-difference error, or an invalid analytic
derivative.

## Analytic GP posterior

`makeAnalyticDerivativeProvider` takes a preparation callback:

```cpp :eval no :why interface type alias fragment
using HessianPreparation =
    std::function<HessianAction(const Eigen::VectorXd& position)>;
```

Preparation returns a linear action at one point. The full-Hessian method
prepares once and applies the action to the ordered coordinate basis; the HVP
method prepares once and applies it to the supplied direction. gpridge adapts
its existing posterior without introducing a second Hessian implementation:

```cpp :eval no :why adapter fragment requires a fitted model
auto provider = makeAnalyticDerivativeProvider(
    [&gp](const Eigen::VectorXd& x) {
        return gp.prepareMeanHessian(x.transpose());
    });
```

The callback owns no model state. Its lifetime must not exceed the fitted GP it
references, and an action must not be retained across a model refit.

## Finite differences of forces

`makeFiniteDifferenceForceProvider` accepts
`bool force(const Vector& x, Vector& F)`. It uses centered differences and the
actual representable positive-to-negative displacement.

For Hessian column `j`,

`H[:,j] = -(F(x + h_j e_j) - F(x - h_j e_j)) / separation_j`,

where

`h_j = h_0 max(|x_j|, scale_j)`,

with `h_0 = cbrt(epsilon)` and per-coordinate characteristic length
`scale_j > 0` (`options.coordinateScales(j)` when supplied, otherwise
`options.coordinateScale`, which defaults to `1` in the chart's units).

For an HVP, the same stencil is taken along `u = v / ||v||` and multiplied by
`||v||`, where `||v||` is computed after scaling `v` by `||v||_infinity` so
small directions do not underflow to zero and large directions do not overflow
before squaring. With `s_j = max(|x_j|, scale_j)`, its scalar step is
`h = h_0 / max_j(|u_j| / s_j)`, so an unrelated large coordinate scale cannot
coarsen a direction that does not move that coordinate. A zero or non-finite
direction returns `false` for every provider.

On characteristic scale `s_j = max(|x_j|, scale_j)`, the centered difference
`(F(x + h_j e_j) - F(x - h_j e_j)) / (2 h_j)` has Taylor truncation remainder
`(h_j^2 / 6) d³F/dx_j³ ~ O((h_j / s_j)²)` and floating-point force evaluation
and subtraction roundoff `O(epsilon ||F|| / h_j)`. Minimizing
`(h_j / s_j)² + epsilon (s_j / h_j)` over `h_0 = h_j / s_j` gives the default
relative step `h_0 = cbrt(epsilon)`.

The floor `scale_j` is an absolute characteristic length in chart units that
applies across the entire sub-scale interval `|x_j| < scale_j`, not only at
`x_j = 0`. Without an absolute floor on `s_j`, any small non-zero coordinate
(`0 < |x_j| << scale_j`) where `F(x)` remains `O(1)` shrinks `h_j` toward zero
and suffers catastrophic cancellation in `F(x + h_j e_j) - F(x - h_j e_j)`.
Charts whose natural coordinate units differ from one or vary by coordinate set
`coordinateScale` or `coordinateScales` to those characteristic lengths.

Tests estimate their comparison tolerance rather than selecting a decimal
threshold. They compare stencils at `h` and `2h`; because the leading
truncation terms differ by a factor of four, `||D(h)-D(2h)||/3` estimates the
fine-stencil error. A named safety factor covers higher terms, and an
`epsilon * ||F|| / h` floor accounts for force evaluation roundoff across step
`h`.

## Enzyme option and current status

The Meson option is:

```text
-Denzyme=disabled  # default
-Denzyme=auto
```

`disabled` performs no probe and adds no compiler or linker flags. Thus the
default library's existing numerical paths and generated code are unchanged.

`auto` probes the `enzyme` pkg-config dependency. When found it defines
`GPR_ENZYME_TOOLCHAIN_DETECTED`, which is exposed as
`kEnzymeToolchainDetected`. The present environment has no Enzyme toolchain,
so the AD bridge is a stub:

- `kEnzymeDerivativeProviderAvailable` is `false`;
- `makeEnzymeDerivativeProvider` returns an empty provider;
- a unit test records this behavior.

Detection is not represented as implementation availability. A future Enzyme
bridge must pin the supported Clang/LLVM/Enzyme combination, differentiate a
plain callable ABI rather than `std::function`, implement both Hessian and HVP
contracts above, and turn the availability constant on only after analytic and
finite-difference agreement tests pass.

## Upstreaming notes

The portable unit is `gpr/derivatives/DerivativeProvider.h`. It depends only on
Eigen and the C++ standard library. Downstream projects should preserve:

1. the energy-Hessian and physical-force sign convention;
2. boolean failure with empty output;
3. finite and shape validation at the type-erased boundary;
4. representable-separation finite differences;
5. no implicit symmetrization or coordinate/mass transformation.

Coordinate transforms belong in adapters. For example, gpridge's quantum path
adapter supplies mass-weighted coordinates, so both its posterior action and
force callback are already in the same frame before they enter the provider.
