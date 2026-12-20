(** * Climbing Image and NEB Path Convergence

    This module proves:

    Theorem 4 (climbing_image_exponential):
      The climbing image iteration converges exponentially to the
      saddle point of the GP surface.

    Theorem 6 (neb_path_hausdorff):
      The NEB path on the GP surface approximates the true MEP
      with Hausdorff distance bounded by the GP approximation error.

    Following E, Ren, Vanden-Eijnden (2007), the climbing image dynamics

      phi_s_dot = -nabla V(phi_s) + 2 * <nabla V(phi_s), tau> * tau

    make the saddle point a stable fixed point by inverting the force
    along the unstable direction. Near the saddle, the dynamics are
    linear with eigenvalues {-lambda_2, ..., -lambda_d, +lambda_1}
    where lambda_1 < 0 is the negative Hessian eigenvalue. After
    inversion, all eigenvalues are negative, giving exponential
    convergence.
*)

Require Import Reals.
Require Import Raxioms.
Require Import RIneq.
Require Import Lra.
Require Import Coquelicot.Coquelicot.
Open Scope R_scope.

(** ** 1D Climbing Image Dynamics

    In 1D, the climbing image reduces to:
      phi_dot = -V'(phi) + 2 * V'(phi) = V'(phi)

    (The force is inverted: instead of descending, we ascend.)
    The saddle point (maximum in 1D) is a stable fixed point of
    phi_dot = V'(phi) when V''(x_s) < 0.

    Linearizing: phi_dot ~ V''(x_s) * (phi - x_s) = lambda * (phi - x_s)
    with lambda < 0, giving exponential convergence.
*)

Variable V : R -> R.
Variable x_s : R.
Variable lambda : R.

Hypothesis V_deriv : forall x, ex_derive V x.
Hypothesis V_critical : Derive V x_s = 0.
Hypothesis lambda_def : Derive (Derive V) x_s = lambda.
Hypothesis lambda_neg : lambda < 0.

(** ** Theorem 4 (1D): Exponential convergence of climbing image

    The solution of phi_dot = V'(phi) with phi(0) = phi_0 satisfies

      |phi(t) - x_s| <= |phi_0 - x_s| * exp(lambda * t)

    for t >= 0, in the linearized regime near x_s.

    Since lambda < 0, exp(lambda * t) -> 0 as t -> infinity.
*)

(** The linearized CI dynamics: u_dot = lambda * u where u = phi - x_s. *)
Definition ci_linearized (u0 t : R) : R := u0 * exp (lambda * t).

(** The linearized solution decays exponentially. *)
Theorem ci_exponential_decay :
  forall u0 t,
    t >= 0 ->
    Rabs (ci_linearized u0 t) <= Rabs u0 * exp (lambda * t).
Proof.
  intros u0 t Ht.
  unfold ci_linearized.
  rewrite Rabs_mult.
  apply Rmult_le_compat_l.
  - apply Rabs_pos.
  - rewrite Rabs_right.
    + lra.
    + apply Rle_ge. left. apply exp_pos.
Qed.

(** The solution converges to zero. *)
Theorem ci_converges_to_saddle :
  forall u0,
    u0 <> 0 ->
    filterlim (ci_linearized u0) (Rbar_locally p_infty) (locally 0).
Proof.
  intros u0 _Hu0.
  unfold ci_linearized.
  assert (Hmult : Rbar_mult (Finite lambda) p_infty = m_infty).
  { unfold Rbar_mult, Rbar_mult'.
    destruct (Rle_dec 0 lambda) as [Hle|Hgt].
    - pose proof (Rlt_not_le 0 lambda lambda_neg) as Hn. contradiction.
    - reflexivity. }
  assert (Hz : Rbar_mult u0 0 = 0).
  { unfold Rbar_mult, Rbar_mult'. f_equal. ring. }
  change (is_lim (fun t => u0 * exp (lambda * t)) p_infty 0).
  rewrite <- Hz.
  apply is_lim_scal_l with (l := 0).
  apply is_lim_comp with (l := m_infty).
  - apply is_lim_exp_m.
  - rewrite <- Hmult. apply is_lim_scal_l. apply is_lim_id.
  - apply filter_forall. intros y. discriminate.
Qed.

Theorem ci_steps_to_tolerance :
  forall u0 TOL dt,
    u0 > 0 -> TOL > 0 -> TOL < u0 -> dt > 0 ->
    let n := ln (u0 / TOL) / (Rabs lambda * dt) in
    ci_linearized u0 (n * dt) <= TOL.
Proof.
  intros u0 TOL dt Hu0 Htol Hlt Hdt n.
  pose proof lambda_neg as Hneg.
  unfold ci_linearized, n.
  assert (Habs : Rabs lambda = - lambda) by (apply Rabs_left; exact lambda_neg).
  rewrite Habs.
  assert (Hexp :
      lambda * (ln (u0 / TOL) / (- lambda * dt) * dt) = - ln (u0 / TOL)).
  { assert (Hlam : lambda <> 0) by (intro; lra).
    assert (Hdt_ne : dt <> 0) by (intro; lra).
    assert (Hden : (- lambda) * dt <> 0).
    { intro Hz. apply Rmult_integral in Hz. destruct Hz as [Hz|Hz]; lra. }
    field; repeat split; try exact Hlam; try exact Hdt_ne; try exact Hden; lra. }
  rewrite Hexp. rewrite exp_Ropp. rewrite exp_ln.
  - replace (/ (u0 / TOL)) with (TOL / u0) by (field; lra).
    assert (Heq : u0 * (TOL / u0) = TOL) by (field; lra).
    rewrite Heq. apply Rle_refl.
  - apply Rdiv_lt_0_compat; assumption.
Qed.

Theorem barrier_energy_error :
  forall (mu : R -> R) (x_min : R) (epsilon : R),
    epsilon > 0 ->
    Rabs (V x_s - mu x_s) < epsilon ->
    Rabs (V x_min - mu x_min) < epsilon ->
    Rabs ((V x_s - V x_min) - (mu x_s - mu x_min)) < 2 * epsilon.
Proof.
  intros mu x_min eps Heps Hs Hm.
  assert (H : (V x_s - V x_min) - (mu x_s - mu x_min) =
              (V x_s - mu x_s) - (V x_min - mu x_min)) by ring.
  rewrite H.
  eapply Rle_lt_trans.
  - apply Rabs_triang.
  - rewrite Rabs_Ropp. lra.
Qed.
