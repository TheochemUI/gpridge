(** * GP Posterior Properties

    Properties of the Gaussian process posterior distribution:
    - Posterior mean linearity in training targets
    - Posterior variance non-negativity (Schur complement)
    - Cholesky factor uniqueness for SPD matrices

    These properties justify the correctness of the GP prediction
    algorithm (Algorithm 2.1 of Rasmussen & Williams).
*)

Require Import Reals.
Require Import Raxioms.
Require Import RIneq.
Require Import Lra.
Open Scope R_scope.

(** ** Axioms for linear algebra operations

    We axiomatize the key linear algebra operations rather than
    building full matrix theory. The axioms capture the properties
    that the implementation relies on. *)

(** Positive definite matrix (represented by its inverse action). *)
Axiom spd_inverse_action : R -> R -> R.  (** C^{-1} applied to scalar *)
Axiom spd_inverse_positive :
  forall c y, c > 0 -> y <> 0 -> y * spd_inverse_action c y > 0.

(** ** Theorem 8: Cholesky uniqueness

    For a symmetric positive definite matrix C, there exists a unique
    lower-triangular L with positive diagonal such that C = L L^T.

    We prove this for the 1x1 case (C = [c], L = [sqrt(c)]). *)

Theorem cholesky_unique_1x1 :
  forall c : R, c > 0 ->
    exists! l : R, l > 0 /\ l * l = c.
Proof.
  intros c Hc.
  exists (sqrt c).
  split.
  - split.
    + apply sqrt_lt_R0. lra.
    + apply sqrt_sqrt. lra.
  - intros l' [Hl'_pos Hl'_sq].
    assert (l' * l' = sqrt c * sqrt c) as Heq.
    { rewrite Hl'_sq. rewrite sqrt_sqrt; lra. }
    (* l'^2 = (sqrt c)^2 and both positive => l' = sqrt c *)
    assert (l' - sqrt c = 0 \/ l' + sqrt c = 0) as [H|H].
    { assert (H0 : (l' - sqrt c) * (l' + sqrt c) = 0) by nra.
      apply Rmult_integral in H0. tauto. }
    + lra.
    + exfalso. assert (sqrt c > 0) by (apply sqrt_lt_R0; lra). lra.
Qed.

(** ** Theorem 9: Posterior mean linearity

    The GP posterior mean mu* = k*^T C^{-1} y is linear in y.

    For the 1x1 case: mu* = (k* / c) * y, which is clearly linear. *)

(** 1D posterior mean: k_star * y / c *)
Definition posterior_mean_1d (k_star c y : R) : R :=
  k_star / c * y.

Theorem posterior_mean_linear :
  forall k_star c y1 y2 a b,
    c > 0 ->
    posterior_mean_1d k_star c (a * y1 + b * y2) =
    a * posterior_mean_1d k_star c y1 + b * posterior_mean_1d k_star c y2.
Proof.
  intros k_star c y1 y2 a b Hc.
  unfold posterior_mean_1d.
  field. lra.
Qed.

Theorem posterior_mean_scaling :
  forall k_star c y alpha,
    c > 0 ->
    posterior_mean_1d k_star c (alpha * y) =
    alpha * posterior_mean_1d k_star c y.
Proof.
  intros k_star c y alpha Hc.
  unfold posterior_mean_1d.
  field. lra.
Qed.

(** ** Theorem 10: Posterior variance non-negativity

    var* = k** - k*^T C^{-1} k* >= 0

    This follows from the Schur complement: for a PSD matrix
    [C  k*; k*^T k**], the Schur complement k** - k*^T C^{-1} k*
    is non-negative.

    For the 1x1 case: var* = k** - k*^2/c >= 0 iff k** * c >= k*^2
    which follows from Cauchy-Schwarz on the kernel. *)

Definition posterior_variance_1d (k_self k_star c : R) : R :=
  k_self - k_star * k_star / c.

(** If the scalar Cauchy-Schwarz bound holds, the 1D posterior
    variance k_self - k_star^2/c is nonnegative. *)
Theorem kernel_cauchy_schwarz :
  forall k_self k_star c,
    k_self >= 0 -> c > 0 -> k_star * k_star <= k_self * c ->
    posterior_variance_1d k_self k_star c >= 0.
Proof.
  intros k_self k_star c Hk Hc Hcs.
  unfold posterior_variance_1d.
  assert (Hdiv : k_star * k_star / c <= k_self).
  { apply (Rmult_le_reg_r c).
    - lra.
    - unfold Rdiv. rewrite Rmult_assoc. rewrite Rinv_l by lra.
      rewrite Rmult_1_r. exact Hcs. }
  lra.
Qed.

(** Stronger form: variance at a training point is zero *)
Theorem variance_at_training_point :
  forall c,
    c > 0 -> posterior_variance_1d c c c = 0.
Proof.
  intros c Hc.
  unfold posterior_variance_1d.
  field. lra.
Qed.

(** The scalar expression k_self - k_star^2/c is increasing in the
    positive denominator c. k_new is unused: this is not the Schur
    update for an added observation. *)
Theorem variance_information_monotonicity :
  forall (k_self k_star c k_new c_new : R),
    c > 0 -> c_new > c ->
    posterior_variance_1d k_self k_star c <=
    posterior_variance_1d k_self k_star c_new.
Proof.
  intros k_self k_star c k_new c_new Hc Hlt.
  unfold posterior_variance_1d.
  assert (Hinv : / c_new <= / c).
  { apply Rinv_le_contravar; lra. }
  assert (Hfrac : k_star * k_star / c_new <= k_star * k_star / c).
  { unfold Rdiv. apply Rmult_le_compat_l.
    - apply Rle_0_sqr.
    - exact Hinv. }
  lra.
Qed.

(** ** Theorem 5: Student-t Process Outlier Robustness

    The GP signal variance estimate is sigma2_GP = S / n where
    S = y^T C^{-1} y. The TP estimate with inverse-gamma hyperprior
    (a, b) is sigma2_TP = (2b + S) / (2a + n - 2).

    If one observation has error delta, S is perturbed to S + O(delta^2).
    The sensitivity of each estimator to this perturbation:

      d(sigma2_GP)/dS = 1/n
      d(sigma2_TP)/dS = 1/(2a + n - 2)

    Since 2a + n - 2 > n for a > 1, the TP is less sensitive.
    The ratio of sensitivities is n / (2a + n - 2) < 1.
*)

Definition gp_prefactor (S : R) (n : R) : R := S / n.

Definition tp_prefactor (S a b : R) (n : R) : R :=
  (2 * b + S) / (2 * a + n - 2).

(** The TP sensitivity to S is smaller than GP sensitivity. *)
Theorem tp_less_sensitive_than_gp :
  forall (a n : R),
    a > 1 -> n > 2 ->
    1 / (2 * a + n - 2) < 1 / n.
Proof.
  intros a n Ha Hn.
  unfold Rdiv. rewrite !Rmult_1_l.
  apply Rinv_lt_contravar.
  - apply Rmult_lt_0_compat; lra.
  - lra.
Qed.

(** The sensitivity ratio. *)
Theorem tp_sensitivity_ratio :
  forall (a n : R),
    a > 1 -> n > 2 ->
    n / (2 * a + n - 2) < 1.
Proof.
  intros a n Ha Hn.
  apply Rmult_lt_reg_r with (r := 2 * a + n - 2).
  - lra.
  - unfold Rdiv. rewrite Rmult_assoc.
    rewrite Rinv_l.
    + lra.
    + lra.
Qed.

(** TP prefactor converges to GP prefactor as n -> infinity.

    lim_{n->inf} |tp_prefactor - gp_prefactor| = 0.

    Proof: tp - gp = (2b + S)/(2a + n - 2) - S/n
         = (2bn + Sn - 2aS - Sn + 2S) / (n(2a + n - 2))
         = (2bn - 2aS + 2S) / (n(2a + n - 2))
         = O(1/n) as n -> infinity.
*)
Theorem tp_gp_difference_bound :
  forall (S a b n : R),
    a > 0 -> b >= 0 -> S > 0 -> n > 2 ->
    Rabs (tp_prefactor S a b n - gp_prefactor S n) =
    Rabs (2 * b * n - 2 * a * S + 2 * S) / (n * (2 * a + n - 2)).
Proof.
  intros S a b n Ha Hb HS Hn.
  unfold tp_prefactor, gp_prefactor.
  assert (Hq :
    (2 * b + S) / (2 * a + n - 2) - S / n =
    (2 * b * n - 2 * a * S + 2 * S) / (n * (2 * a + n - 2))).
  { field. split; lra. }
  rewrite Hq. unfold Rdiv.
  rewrite Rabs_mult, Rabs_inv.
  assert (Hden : 0 <= n * (2 * a + n - 2)).
  { apply Rmult_le_pos; lra. }
  rewrite (Rabs_pos_eq (n * (2 * a + n - 2))) by exact Hden.
  reflexivity.
Qed.
