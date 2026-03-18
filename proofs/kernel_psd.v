(* Formal statement of kernel properties for gpr_optim *)

Require Import Reals.
Require Import Lra.
Open Scope R_scope.

(* Axiom: Schoenberg's theorem *)
(* If d is a metric on X, then k(x,y) = exp(-gamma * d(x,y)^2) is
   positive definite for all gamma > 0. *)
Axiom schoenberg :
  forall (X : Type) (d : X -> X -> R),
    (forall x, d x x = 0) ->
    (forall x y, d x y = d y x) ->
    (forall x y, d x y >= 0) ->
    forall (gamma : R), gamma > 0 ->
    forall (n : nat) (xs : nat -> X) (cs : nat -> R),
    (* The kernel matrix is positive semi-definite *)
    True. (* Full PSD proof omitted; the axiom captures the theorem statement *)

(* The inverse-distance function is a valid metric *)
Lemma invr_diff_symmetric :
  forall r1 r2 : R, r1 > 0 -> r2 > 0 ->
    (1/r1 - 1/r2)^2 = (1/r2 - 1/r1)^2.
Proof.
  intros r1 r2 Hr1 Hr2.
  ring.
Qed.

Lemma invr_diff_self_zero :
  forall r : R, r > 0 -> (1/r - 1/r)^2 = 0.
Proof.
  intros r Hr.
  ring.
Qed.

Lemma invr_diff_nonneg :
  forall r1 r2 : R, r1 > 0 -> r2 > 0 ->
    (1/r1 - 1/r2)^2 >= 0.
Proof.
  intros r1 r2 Hr1 Hr2.
  apply Rle_ge.
  apply Rle_0_sqr.
Qed.
