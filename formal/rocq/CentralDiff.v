(**
Floating-point and oracle-noise bound for the stencil's central difference.

The C++ expression is `(yp - ym) / (2 * h)` in
`gpr::optim::probePairRitz`, `refineWeakModes`, and the measured dimer
columns. `yp` and `ym` are oracle samples of the directional derivative at
`+h` and `-h`. The truncation hypothesis is the conclusion of
`centralCurvature_error` in `GprFormal.DimerCurvature`.
*)

From Coq Require Import ZArith Reals Lra Lia Psatz.
From Flocq Require Import Core FLT Relative.

Open Scope R_scope.

Section CentralDiff.
Variable beta : radix.
Variable emin prec : Z.
Hypothesis prec_pos : (0 < prec)%Z.
Variable choice : Z -> bool.

Let rnd := round beta (FLT_exp emin prec) (Znearest choice).
Let u := / 2 * bpow beta (- prec + 1).

Lemma u_pos : 0 < u.
Proof.
unfold u.
apply Rmult_lt_0_compat.
- apply Rinv_0_lt_compat, IZR_lt. lia.
- apply bpow_gt_0.
Qed.

Lemma two_exact (h : R) :
  generic_format beta (FLT_exp emin prec) (2 * h) ->
  rnd (2 * h) = 2 * h.
Proof.
intros fmt. unfold rnd.
apply round_generic.
- now apply valid_rnd_N.
- exact fmt.
Qed.

Lemma rel_normal (x : R) :
  (bpow beta (emin + prec - 1) <= Rabs x) ->
  exists eps, Rabs eps <= u /\ rnd x = x * (1 + eps).
Proof.
intros Hx. unfold rnd, u.
apply relative_error_N_FLT_ex.
- exact prec_pos.
- exact Hx.
Qed.

Variables yp ym h dphi noise third : R.
Variable phi : R -> R.
Hypothesis h_pos : 0 < h.
Hypothesis two_fmt : generic_format beta (FLT_exp emin prec) (2 * h).
Hypothesis noise_p : Rabs (yp - phi h) <= noise.
Hypothesis noise_m : Rabs (ym - phi (- h)) <= noise.
Hypothesis trunc :
  Rabs ((phi h - phi (- h)) / (2 * h) - dphi) <= third * h * h / 6.
Hypothesis diff_normal : bpow beta (emin + prec - 1) <= Rabs (yp - ym).
Hypothesis quot_normal :
  bpow beta (emin + prec - 1) <= Rabs (rnd (yp - ym) / (2 * h)).

Let diff := yp - ym.
Let quot := diff / (2 * h).
Let computed := rnd (rnd diff / rnd (2 * h)).

Lemma oracle_shift :
  Rabs (quot - (phi h - phi (- h)) / (2 * h)) <= noise / h.
Proof.
unfold quot, diff.
assert (Heq :
  (yp - ym) / (2 * h) - (phi h - phi (- h)) / (2 * h) =
  ((yp - phi h) - (ym - phi (- h))) / (2 * h)).
{ field. lra. }
rewrite Heq. unfold Rdiv. rewrite Rabs_mult. rewrite Rabs_inv by lra.
assert (Hden : Rabs (2 * h) = 2 * h) by (apply Rabs_pos_eq; lra).
rewrite Hden.
apply Rle_trans with ((noise + noise) / (2 * h)).
- apply Rmult_le_compat_r.
  + apply Rlt_le, Rinv_0_lt_compat. lra.
  + eapply Rle_trans; [apply Rabs_triang | rewrite Rabs_Ropp; lra].
- replace ((noise + noise) / (2 * h)) with (noise / h) by (field; lra).
  lra.
Qed.

Lemma computed_factors :
  exists e1 e2, Rabs e1 <= u /\ Rabs e2 <= u /\
    computed = quot * (1 + e1) * (1 + e2).
Proof.
destruct (rel_normal diff diff_normal) as [e1 [He1 Hd]].
assert (Htwo : rnd (2 * h) = 2 * h) by (apply two_exact; exact two_fmt).
destruct (rel_normal (rnd diff / (2 * h)) quot_normal) as [e2 [He2 Hq]].
exists e1, e2. repeat split; try assumption.
unfold computed, quot, diff in *.
rewrite Htwo, Hq, Hd. field. lra.
Qed.

Lemma product_delta (e1 e2 : R) :
  Rabs e1 <= u -> Rabs e2 <= u ->
  Rabs ((1 + e1) * (1 + e2) - 1) <= 2 * u + u * u.
Proof.
intros H1 H2.
replace ((1 + e1) * (1 + e2) - 1) with (e1 + e2 + e1 * e2) by ring.
eapply Rle_trans; [apply Rabs_triang |].
eapply Rle_trans; [apply Rplus_le_compat_r, Rabs_triang |].
rewrite Rabs_mult.
pose proof (Rabs_pos e1). pose proof (Rabs_pos e2). pose proof u_pos.
nra.
Qed.

Lemma fp_absolute :
  Rabs (computed - quot) <= Rabs quot * (2 * u + u * u).
Proof.
destruct computed_factors as [e1 [e2 [H1 [H2 Heq]]]].
rewrite Heq.
replace (quot * (1 + e1) * (1 + e2) - quot) with
  (quot * ((1 + e1) * (1 + e2) - 1)) by ring.
rewrite Rabs_mult.
apply Rmult_le_compat_l.
- apply Rabs_pos.
- apply product_delta; assumption.
Qed.

Theorem central_diff_total_error :
  Rabs (computed - dphi) <=
    third * h * h / 6 + noise / h +
    (Rabs dphi + third * h * h / 6 + noise / h) * (2 * u + u * u).
Proof.
pose proof oracle_shift as Hnoise.
pose proof trunc as Htrunc.
pose proof fp_absolute as Hfp.
replace (computed - dphi) with ((computed - quot) + (quot - dphi)) by ring.
eapply Rle_trans; [apply Rabs_triang|].
assert (Hqphi : Rabs (quot - dphi) <= third * h * h / 6 + noise / h).
{ replace (quot - dphi) with
    ((quot - (phi h - phi (- h)) / (2 * h)) +
     ((phi h - phi (- h)) / (2 * h) - dphi)) by ring.
  eapply Rle_trans; [apply Rabs_triang|].
  lra. }
assert (Htrue : Rabs ((phi h - phi (- h)) / (2 * h)) <=
    Rabs dphi + third * h * h / 6).
{ replace ((phi h - phi (- h)) / (2 * h)) with
    (((phi h - phi (- h)) / (2 * h) - dphi) + dphi) by ring.
  eapply Rle_trans; [apply Rabs_triang|]. lra. }
assert (Hquot : Rabs quot <= Rabs dphi + third * h * h / 6 + noise / h).
{ replace quot with
    ((quot - (phi h - phi (- h)) / (2 * h)) + (phi h - phi (- h)) / (2 * h))
    by ring.
  eapply Rle_trans; [apply Rabs_triang|]. lra. }
eapply Rle_trans.
- apply Rplus_le_compat; [exact Hfp | exact Hqphi].
- rewrite (Rplus_comm (Rabs quot * (2 * u + u * u))).
  apply Rplus_le_compat_l, Rmult_le_compat_r.
  + pose proof u_pos. nra.
  + exact Hquot.
Qed.

End CentralDiff.
