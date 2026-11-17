# Cokriging

The analytic posterior-mean Hessian of the energy-force kernel is left unchanged. The SymPy round-2 check found that derivative algebraically exact. The Hessian error against GFN2 is treated as a training-data error. Three ways of adding Hessian information are compared with a plain energy-force retrain on the same malonaldehyde orbit at 100 K.

Fourth-order kernel derivatives were checked two ways. The SymPy residual of ∂⁴k against the contracted formula is 0 on the index pairs (0,0,0,0), (0,1,0,1), (0,0,1,1) and (1,0,0,1). A 50-digit central difference of ∂⁴k/∂x₀²∂y₀², Richardson-extrapolated, differs from the float64 evaluation of that formula by 3.7586803996278593815×10⁻¹². A float64 finite difference of the joint posterior mean, step 10⁻⁵, differs from `predict_hessian` by at most 4.4884516062215774×10⁻⁷.

The reference orbit is the uncoupled spectral instanton at K = 8 then 14. Its κ is 702.211630426039, its action is −8.928725470800831 and its Hill raw is −195.34651855814388. The 129 unique beads of the 256-point Hill grid are the test set. Building those true Hessians costs 6966 GFN2 force evaluations (2·27 per bead). That cost is the test oracle, not the training budget. A Hessian in the training budget is counted the same way: 54 force calls for a full 27×27 matrix, 2 force calls for one Hessian-vector product.

## Hessian error against oracle calls

| variant | training force calls | median ‖ΔH‖/‖H‖ | maximum |
|---|---:|---:|---:|
| E,F only, 33 beads | 33 | 0.403291964570078 | 0.5203264522290957 |
| E,F only, all 129 beads | 129 | 0.7607794342141835 | 0.9927190186986666 |
| (b) force differences | 81 | 0.405594938125964 | 0.47420022943329077 |
| (a) joint E,F,H | 167 | 0.42495470144360586 | 0.6705963724219043 |
| (c) additive discrepancy | 357 | 0.39619813927097536 | 0.4524125121208673 |

(b) adds both sides of a 0.03 Bohr step along the four softest saddle modes at the two turning points and at the four beads where the 33-bead E,F Hessian was worst. Those forces go into the existing energy-force kernel. (a) puts the same geometries into a third block: the ten independent curvatures in that four-mode basis at the turning points, and vᵀHv along three of the modes at the four worst beads. σ_E = σ_F = σ_H = 10⁻⁴ and ℓ = 16, both on the edge of the marginal-likelihood grid. (c) is a diagonal coregionalization: four independent periodic GPs on the half-orbit angle, one for each upper-triangular curvature in the same four-mode basis, added to the 33-bead E,F mean. Its kernel condition number is 2997493.654459383.

Training on all 129 gradients makes the E,F Hessian worse (median 0.76 against 0.40 at 33 beads). The length scale falls from 15.260734560008647 to 10.957325265808933. Force differences and the joint block do not move the median off about 0.40. The additive discrepancy is the smallest median of the five, 0.39619813927097536, and it is still far from 10⁻⁶.

## Conditioning

| variant | matrix | condition number |
|---|---|---:|
| E,F, 33 beads of the initial orbit | joint energy-force kernel with the relative nugget | 220093632605.7304 |
| (b) those beads plus turning-point force differences | same kernel | 287001399184.8447 |
| (a) K=8 nodes plus projected Hessians at the turning points | K + block nuggets, before equilibration | 504789324.8612799 |
| (a) after one accepted Newton step | same | 149091106.31863594 |
| (c) four scalar GPs | angle kernel | 2997493.654459383 |

(a) equilibrates by the diagonal scale of each row before the factor and puts a separate nugget on E, F and H. That is why its condition number is lower than the energy-force kernel. It is still about 10⁸. (c) is the well-conditioned option.

## Coupled orbit

Four outer passes at K = 8, three inner Newton steps, collapse floor 0.4 times the seeded orbit length b = 4.848032001697832. The plain E,F retrain does not converge. The true residual runs 0.3365405601644671, 2.6048757110383884, 17.651440566712342, 2.0795716360424197 while b grows to 89.40754866237572. Wall time 0.6403518610004539 s.

(b) also does not reach the uncoupled tolerance. The true residual ends at 0.15503539767887495 and b stays at 9.226854757842942, next to the uncoupled orbit length. No line search rejected. Wall time 0.8184780649989989 s.

(a), with the posterior gradient and the posterior Hessian both from the joint model, was run for two passes. The true residual goes from 0.780532650043184 to 0.3943457034880618 and b from 16.410009992756837 to 6.200963630187796. The line search does not reject. The residual is still far above the uncoupled Newton tolerance, so there is no coupled κ to compare with 702.211630426039.

The static comparison, including the uncoupled solve and the 129 test Hessians, took 258.07741548100057 s. The (a) Newton probe took 51.088 s.

## Hardware

Intel Xeon, 8 logical CPUs. MemTotal 49342768 kB. Linux 6.12.94+. Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, SymPy 1.14.0, tblite 0.8.0. One thread.
