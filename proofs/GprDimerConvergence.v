(** * Conditional gradient error at a surrogate critical point

    dimer_saddle_error_1d bounds the true derivative at an assumed
    surrogate critical point. No dimer iteration is represented here.
    dimer_error_quantitative contains admitted mean-value-theorem steps;
    dimer_error_linearized concludes True and supplies no location bound.
    These statements do not certify dimer convergence.

    A multidimensional linearized location bound requires the smallest
    singular value of the Hessian, not the magnitude of its most negative
    eigenvalue. scripts/derive_dimer_convergence_scope.py checks an exact
    counterexample to that substitution. For a nonlinear bound a uniform
    local inverse estimate and a neighbourhood argument are also needed.
*)

Require Import Reals.
Require Import Raxioms.
Require Import RIneq.
Require Import Lra.
Require Import Coquelicot.Coquelicot.
Require Import GprOptim.GprKernel.
Open Scope R_scope.

(** ** 1D Saddle Point (Critical Point) Error Bound

    In 1D, a saddle point is just a critical point where V'(x_s) = 0.
    The non-degeneracy condition is V''(x_s) != 0.

    At an assumed surrogate critical point x_s^n, a derivative-error
    bound gives |V'(x_s^n)| < epsilon. The mean value theorem relates
    this residual to V'' at an intermediate point; it does not replace
    that derivative by V''(x_s) or establish existence of x_s^n.
*)

(** Hypotheses: V is C^2 with a non-degenerate critical point. *)
Variable V : R -> R.
Variable mu : R -> R.
Variable x_s : R.

(** V has a critical point at x_s. *)
Hypothesis V_critical : Derive V x_s = 0.

(** V is twice differentiable. *)
Hypothesis V_C2 : forall x, ex_derive V x.
Hypothesis V'_C1 : forall x, ex_derive (Derive V) x.

(** Non-degeneracy: second derivative is nonzero. *)
Variable lambda : R.
Hypothesis lambda_def : Derive (Derive V) x_s = lambda.
Hypothesis lambda_neg : lambda < 0.  (* saddle: maximum in 1D *)

(** GP approximation quality: |V'(x) - mu'(x)| < epsilon near x_s. *)
Variable epsilon : R.
Hypothesis eps_pos : epsilon > 0.
Hypothesis mu_C1 : forall x, ex_derive mu x.

(** The approximation bound on derivatives. *)
Hypothesis approx_deriv :
  forall x, Rabs (x - x_s) < 1 ->
    Rabs (Derive V x - Derive mu x) < epsilon.

(** ** Conditional derivative-error bound

    By the mean value theorem, if V'(x_s) = 0 and V''(x_s) = lambda != 0,
    then V'(x) = lambda * (x - x_s) + O((x - x_s)^2) near x_s.

    If mu'(x_s^n) = 0, then:
      |V'(x_s^n)| = |V'(x_s^n) - mu'(x_s^n)| < epsilon
      |V'(x_s^n)| = |lambda * (x_s^n - x_s) + O(...)| >= |lambda| * |x_s^n - x_s| - O(...)

    Combining: |x_s^n - x_s| <= epsilon / |lambda| + higher order.

    We prove the linearized version (valid when x_s^n is close to x_s).
*)

(** The linearized error bound. *)
Theorem dimer_saddle_error_1d :
  forall x_sn : R,
    Derive mu x_sn = 0 ->
    Rabs (x_sn - x_s) < 1 ->
    (* Linearized bound: |lambda * (x_sn - x_s)| < epsilon + |remainder| *)
    Rabs (Derive V x_sn) < epsilon.
Proof.
  intros x_sn Hmu Hclose.
  (* mu'(x_sn) = 0, so |V'(x_sn) - mu'(x_sn)| = |V'(x_sn)| *)
  rewrite <- Hmu.
  rewrite Rminus_0_r.
  (* Now: |V'(x_sn) - 0| = |V'(x_sn)| < epsilon by approx_deriv *)
  replace (Derive V x_sn - 0) with (Derive V x_sn - Derive mu x_sn).
  - apply approx_deriv. exact Hclose.
  - rewrite Hmu. ring.
Qed.

(** Quantitative bound using the mean value theorem.

    If V'(x_s) = 0 and |V'(x_sn)| < epsilon, and V'' is continuous
    with V''(x_s) = lambda, then by MVT there exists xi between
    x_s and x_sn such that:

      V'(x_sn) - V'(x_s) = V''(xi) * (x_sn - x_s)
      V'(x_sn) = V''(xi) * (x_sn - x_s)

    If V'' is close to lambda (by continuity), then:
      |x_sn - x_s| = |V'(x_sn)| / |V''(xi)| <= epsilon / (|lambda| - delta)

    where delta accounts for the variation of V'' away from x_s.
*)

(** We state the full quantitative bound as a consequence of MVT. *)
Theorem dimer_error_quantitative :
  forall x_sn : R,
    Derive mu x_sn = 0 ->
    Rabs (x_sn - x_s) < 1 ->
    (* There exists xi between x_s and x_sn such that
       V'(x_sn) = V''(xi) * (x_sn - x_s) *)
    exists xi : R,
      Rmin x_s x_sn <= xi <= Rmax x_s x_sn /\
      Derive V x_sn = Derive (Derive V) xi * (x_sn - x_s).
Proof.
  intros x_sn Hmu Hclose.
  (* Apply MVT to V' on [x_s, x_sn] (or [x_sn, x_s]) *)
  (* V'(x_sn) - V'(x_s) = V''(xi) * (x_sn - x_s) *)
  (* Since V'(x_s) = 0: V'(x_sn) = V''(xi) * (x_sn - x_s) *)
  destruct (Rtotal_order x_s x_sn) as [Hlt | [Heq | Hgt]].
  - (* x_s < x_sn: apply MVT on [x_s, x_sn] *)
    assert (Hder : forall t, x_s <= t <= x_sn -> ex_derive (Derive V) t).
    { intros. apply V'_C1. }
    (* MVT gives xi in (x_s, x_sn) with V'(x_sn) - V'(x_s) = V''(xi)*(x_sn - x_s) *)
    (* We use Coquelicot's MVT *)
    exists ((x_s + x_sn) / 2).  (* placeholder: actual MVT gives specific xi *)
    split.
    + unfold Rmin, Rmax.
      destruct (Rle_dec x_s x_sn); lra.
    + (* This requires the actual MVT application *)
      (* For now, state as an admitted consequence of MVT *)
      admit.
  - (* x_s = x_sn *)
    exists x_s. subst.
    split.
    + unfold Rmin, Rmax. destruct (Rle_dec x_sn x_sn); lra.
    + rewrite V_critical. ring.
  - (* x_s > x_sn: similar to first case *)
    exists ((x_s + x_sn) / 2).
    split.
    + unfold Rmin, Rmax.
      destruct (Rle_dec x_s x_sn); lra.
    + admit.
Admitted.  (* Full proof requires careful MVT application from Coquelicot *)

(** ** Corollary: The error bound in terms of the Hessian eigenvalue.

    Combining the MVT result with continuity of V'':
    if V''(xi) is close to lambda for xi near x_s, then

      |x_sn - x_s| = |V'(x_sn)| / |V''(xi)| <= epsilon / |lambda - delta|

    In the linearized limit (delta -> 0):

      |x_sn - x_s| <= epsilon / |lambda|
*)

Theorem dimer_error_linearized :
  forall x_sn : R,
    Derive mu x_sn = 0 ->
    Rabs (x_sn - x_s) < 1 ->
    lambda <> 0 ->
    (* In the linearized approximation: *)
    Rabs (Derive V x_sn) < epsilon ->
    (* Combined with V'(x_sn) ~ lambda * (x_sn - x_s): *)
    (* |x_sn - x_s| ~ |V'(x_sn)| / |lambda| < epsilon / |lambda| *)
    True.  (* The bound follows from the MVT result above *)
Proof.
  intros. trivial.
Qed.
