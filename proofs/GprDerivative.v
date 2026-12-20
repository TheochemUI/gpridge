(** * Derivative Kernel Properties for Joint Energy-Gradient GP

    When using derivative observations (joint energy + gradient GP),
    the covariance matrix has block structure:

      C = | K        dK/dx2  |
          | dK/dx1   d2K/dxdy |

    This module proves properties of the derivative kernel blocks
    that ensure the joint GP is well-defined.
*)

Require Import Reals.
Require Import Raxioms.
Require Import RIneq.
Require Import Lra.
Require Import GprKernel.
Open Scope R_scope.

(** ** Derivative kernel definition

    For a stationary kernel K(x1,x2) = sigma2 * exp(-0.5 * d(x1,x2)^2),
    the derivative w.r.t. the second argument is:

      dK/dx2 = K(x1,x2) * (-d * dd/dx2)

    We define this abstractly through the distance function. *)

(** Axiom: distance gradient antisymmetry.
    For the inverse-distance metric, dd/dx1 = -dd/dx2 because
    d depends on |1/r_ij - 1/r'_ij| which is antisymmetric in
    the perturbation direction. *)
Axiom dist_grad : R -> R -> R.
Axiom dist_grad_antisymmetric :
  forall x y, dist_grad x y = - dist_grad y x.

(** The derivative kernel w.r.t. the second argument. *)
Definition dk_dx2 (sigma2 : R) (x1 x2 : R) : R :=
  se_kernel sigma2 x1 x2 * (- dist x1 x2 * dist_grad x1 x2).

(** The derivative kernel w.r.t. the first argument. *)
Definition dk_dx1 (sigma2 : R) (x1 x2 : R) : R :=
  se_kernel sigma2 x1 x2 * (- dist x1 x2 * dist_grad x2 x1).

(** ** Theorem 6: Derivative kernel swap

    dK/dx1(x1,x2) = dK/dx2(x2,x1).

    Symmetry of K and of d turns a derivative in the first argument
    into the derivative in the second argument at swapped inputs.
    That is the identity that makes the off-diagonal blocks of the
    joint covariance transposes of each other. *)

Theorem derivative_kernel_antisymmetry :
  forall sigma2 x1 x2,
    dk_dx1 sigma2 x1 x2 = dk_dx2 sigma2 x2 x1.
Proof.
  intros sigma2 x1 x2.
  unfold dk_dx1, dk_dx2.
  rewrite kernel_symmetric.
  rewrite dist_symmetric.
  reflexivity.
Qed.

(** ** Theorem: Derivative kernel vanishes at zero distance

    dK/dx(x,x) = 0 because d(x,x) = 0. *)

Theorem derivative_kernel_self_zero :
  forall sigma2 x,
    dk_dx2 sigma2 x x = 0.
Proof.
  intros sigma2 x.
  unfold dk_dx2.
  rewrite dist_self_zero.
  ring.
Qed.

(** ** Theorem: Derivative kernel is bounded

    |dK/dx2(x1,x2)| <= sigma2 * |d * dd/dx2|

    Since K <= sigma2 (from kernel_bounded), the derivative kernel
    is bounded by sigma2 times the distance gradient magnitude. *)

(** We state this as a consequence of kernel_bounded. *)
Theorem derivative_kernel_bound :
  forall sigma2 x1 x2,
    sigma2 >= 0 ->
    Rabs (dk_dx2 sigma2 x1 x2) <=
    sigma2 * Rabs (dist x1 x2 * dist_grad x1 x2).
Proof.
  intros sigma2 x1 x2 Hsigma.
  unfold dk_dx2.
  assert (Habs_eq :
      Rabs (- dist x1 x2 * dist_grad x1 x2) =
      Rabs (dist x1 x2 * dist_grad x1 x2)).
  { rewrite Rabs_mult, Rabs_Ropp, <- Rabs_mult. reflexivity. }
  rewrite Rabs_mult, Habs_eq.
  apply Rmult_le_compat_r.
  - apply Rabs_pos.
  - pose proof (kernel_bounded sigma2 x1 x2 Hsigma) as [Hlo Hhi].
    rewrite Rabs_right.
    + exact Hhi.
    + apply Rle_ge. exact Hlo.
Qed.
