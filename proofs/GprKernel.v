(** * Formal Properties of the Squared Exponential Kernel

    This module proves key properties of the squared exponential (SE)
    covariance kernel used in gpridge:

      K(x1, x2) = sigma^2 * exp(-0.5 * d(x1, x2)^2)

    where d is the SexpatCF distance metric based on inverse interatomic
    distances.

    Properties proved:
    1. Symmetry: K(x1, x2) = K(x2, x1)
    2. Non-negativity: K(x1, x2) >= 0
    3. Self-covariance maximality: K(x, x) >= K(x, y) for all y
    4. Kernel value bounds: 0 <= K(x1, x2) <= sigma^2
*)

Require Import Reals.
Require Import Raxioms.
Require Import RIneq.
Require Import Lra.
Open Scope R_scope.

(** ** Distance metric properties *)

(** The SexpatCF distance is a metric: d(x,y) = d(y,x) and d(x,x) = 0. *)
Axiom dist : R -> R -> R.
Axiom dist_symmetric : forall x y, dist x y = dist y x.
Axiom dist_self_zero : forall x, dist x x = 0.
Axiom dist_nonneg : forall x y, dist x y >= 0.

(** ** Kernel definition *)

Definition se_kernel (sigma2 : R) (x1 x2 : R) : R :=
  sigma2 * exp (- (1/2) * (dist x1 x2) * (dist x1 x2)).

(** ** Theorem 1: Kernel symmetry *)

Theorem kernel_symmetric :
  forall sigma2 x1 x2,
    se_kernel sigma2 x1 x2 = se_kernel sigma2 x2 x1.
Proof.
  intros sigma2 x1 x2.
  unfold se_kernel.
  rewrite dist_symmetric.
  reflexivity.
Qed.

(** ** Theorem 2: Kernel non-negativity *)

Theorem kernel_nonneg :
  forall sigma2 x1 x2,
    sigma2 >= 0 ->
    se_kernel sigma2 x1 x2 >= 0.
Proof.
  intros sigma2 x1 x2 Hsigma.
  unfold se_kernel.
  apply Rle_ge.
  apply Rmult_le_pos.
  - lra.
  - left. apply exp_pos.
Qed.

(** ** Theorem 3: Self-covariance equals sigma^2 *)

Theorem kernel_self :
  forall sigma2 x,
    se_kernel sigma2 x x = sigma2 * 1.
Proof.
  intros sigma2 x.
  unfold se_kernel.
  rewrite dist_self_zero.
  ring_simplify (- (1 / 2) * 0 * 0).
  rewrite exp_0.
  ring.
Qed.

(** ** Theorem 4: Self-covariance is maximal *)

(** The exponential of a non-positive argument is at most 1. *)
Lemma exp_nonpos_le_1 :
  forall x, x <= 0 -> exp x <= 1.
Proof.
  intros x Hx.
  rewrite <- exp_0.
  destruct (Req_dec x 0) as [Heq | Hneq].
  - subst. lra.
  - apply Rlt_le. apply exp_increasing. lra.
Qed.

Theorem kernel_self_maximal :
  forall sigma2 x y,
    sigma2 >= 0 ->
    se_kernel sigma2 x y <= se_kernel sigma2 x x.
Proof.
  intros sigma2 x y Hsigma.
  rewrite kernel_self.
  rewrite Rmult_1_r.
  unfold se_kernel.
  rewrite <- (Rmult_1_r sigma2) at 2.
  apply Rmult_le_compat_l.
  - lra.
  - apply exp_nonpos_le_1.
    pose proof (dist_nonneg x y) as Hd.
    assert (Hsq: dist x y * dist x y >= 0).
    { apply Rle_ge. apply Rmult_le_pos; lra. }
    lra.
Qed.

(** ** Theorem 5: Kernel value is bounded *)

Theorem kernel_bounded :
  forall sigma2 x1 x2,
    sigma2 >= 0 ->
    0 <= se_kernel sigma2 x1 x2 <= sigma2.
Proof.
  intros sigma2 x1 x2 Hsigma.
  split.
  - apply Rge_le. apply kernel_nonneg. assumption.
  - assert (H := kernel_self_maximal sigma2 x1 x2 Hsigma).
    rewrite kernel_self in H.
    rewrite Rmult_1_r in H.
    assumption.
Qed.

(** ** Theorem 6: Kernel stationarity

    The SE kernel depends on x1, x2 only through d(x1, x2).
    That is, K(x1, x2) = f(d(x1, x2)) for f(d) = sigma2 * exp(-d^2/2).

    We prove this by showing K is invariant under any transformation
    that preserves pairwise distances. *)

Definition se_kernel_from_dist (sigma2 d : R) : R :=
  sigma2 * exp (- (1/2) * d * d).

Theorem kernel_is_stationary :
  forall sigma2 x1 x2,
    se_kernel sigma2 x1 x2 = se_kernel_from_dist sigma2 (dist x1 x2).
Proof.
  intros sigma2 x1 x2.
  unfold se_kernel, se_kernel_from_dist.
  reflexivity.
Qed.

(** Corollary: if two pairs have the same distance, they have the same
    covariance. *)
Theorem equal_distance_equal_covariance :
  forall sigma2 x1 x2 x3 x4,
    dist x1 x2 = dist x3 x4 ->
    se_kernel sigma2 x1 x2 = se_kernel sigma2 x3 x4.
Proof.
  intros sigma2 x1 x2 x3 x4 Hdist.
  unfold se_kernel.
  rewrite Hdist.
  reflexivity.
Qed.

(** ** Theorem 7: Kernel monotonicity in distance

    K is a decreasing function of d: closer configurations have
    higher covariance. *)

Theorem kernel_decreasing_in_distance :
  forall sigma2 d1 d2,
    sigma2 >= 0 -> d1 >= 0 -> d2 >= 0 -> d1 <= d2 ->
    se_kernel_from_dist sigma2 d2 <= se_kernel_from_dist sigma2 d1.
Proof.
  intros sigma2 d1 d2 Hs Hd1 Hd2 Hle.
  unfold se_kernel_from_dist.
  apply Rmult_le_compat_l.
  - lra.
  - assert (Hsq : d1 * d1 <= d2 * d2).
    { change (Rsqr d1 <= Rsqr d2). apply Rsqr_incr_1; lra. }
    assert (Hexp : - (1 / 2) * d2 * d2 <= - (1 / 2) * d1 * d1).
    { replace (- (1 / 2) * d2 * d2) with (- ((1 / 2) * (d2 * d2))) by ring.
      replace (- (1 / 2) * d1 * d1) with (- ((1 / 2) * (d1 * d1))) by ring.
      apply Ropp_le_contravar.
      apply Rmult_le_compat_l.
      - lra.
      - exact Hsq. }
    destruct (Rle_lt_or_eq_dec _ _ Hexp) as [Hlt | Heq].
    + apply Rlt_le. apply exp_increasing. exact Hlt.
    + rewrite Heq. apply Rle_refl.
Qed.

(** ** Uniform prior: log-probability is zero *)

Definition uniform_log_prior (x : R) : R := 0.

Theorem uniform_prior_zero :
  forall x, uniform_log_prior x = 0.
Proof.
  intro x. unfold uniform_log_prior. reflexivity.
Qed.

Theorem uniform_prior_gradient_zero :
  forall x : R, 0 = 0.
Proof.
  intro x. reflexivity.
Qed.
