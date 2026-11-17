# Run 5

The analytic posterior Hessian is unchanged. Every row below is the relative Frobenius error of a predicted Cartesian Hessian on the same 129 unique beads of the uncoupled K=14 instanton at 100 K. The uncoupled reference on that orbit is κ = 702.211630426039, action = −8.928725470800831, Hill raw = −195.34651855814388.

Training on all 129 gradients makes every Cartesian model worse than the same model on 33 beads. The inverse-distance kernel is the exception, and it is the only one that beats the flagged library baseline. Constants and the ones that are flagged are in `CONSTANTS.md`. The winner is chosen from the unflagged rows.

## Hessian error

| variant | beads | median ‖ΔH‖/‖H‖ | maximum | length | signal variance | noise | condition |
|---|---:|---:|---:|---:|---:|---|---:|
| library nugget, flagged | 33 | 0.403291964570078 | 0.5203264522290957 | 15.260734560008647 | 1.2514540851424723×10⁻⁵ | ν_E = 1.2514540851424723×10⁻¹⁵, ν_z = 5.373584015513608×10⁻¹⁸ | 1.7034164074357355×10¹¹ |
| library nugget, flagged | 129 | 0.7607794342141835 | 0.9927190186986666 | 10.957325265808933 | 6.265682252531543×10⁻⁶ | ν_E = 6.265682252531543×10⁻¹⁶, ν_z = 5.218663080074159×10⁻¹⁸ | 5.837790595883691×10¹¹ |
| ML-II, Jeffreys, κ ≤ η/u | 33 | 0.7031151050181418 | 0.8640620291767196 | 12.167614952131661 | 8.035598917503762×10⁻⁷ | ν_E = ν_z block jitter 1.0000000000000025×10⁻⁶ | 1.5537056108887043×10⁷ |
| ML-II, Jeffreys, κ ≤ η/u | 129 | 1.301863238275818 | 1.6323616924111009 | 8.858680910027445 | 7.599647382695465×10⁻⁸ | same jitter 1.0000000000000025×10⁻⁶ | 5.400981889264606×10⁷ |
| noise on the condition ceiling | 33 | 0.49864565256182075 | 0.6340432284852191 | 13.980921675197088 | 2.6561278759174585×10⁻⁶ | common jitter 3.6063144623933182×10⁻⁹ | 4.503604697988664×10⁹ |
| noise on the condition ceiling | 129 | 1.0373605290241854 | 1.349146764759135 | 9.57548777582326 | 1.6642131079814934×10⁻⁷ | common jitter 1.2315164508616232×10⁻⁸ | 4.503611057402377×10⁹ |
| per-atom lengths | 33 | 0.21563437509915226 | 0.2486051882322152 | see below | 1.1134775089562468×10⁻⁶ | jitter 1.0000000000000025×10⁻⁶ | 1.5316208364955857×10⁷ |
| per-atom lengths | 129 | 0.3204527999208471 | 0.3869135547108597 | see below | 1.0918731553598739×10⁻⁷ | same jitter | 5.306455274342883×10⁷ |
| Sexpat inverse distance | 33 | 0.12374799222869648 | 0.14051170388311635 | 0.2576061864681547 | 5.378313580366776×10⁻⁴ | jitter 3.464362311208323×10⁻⁵ | 2.7310429572021244×10⁶ |
| Sexpat inverse distance | 129 | 0.12124513439026355 | 0.13780721582346228 | 0.26760636428925094 | 6.985390213166364×10⁻⁴ | jitter 2.3569614920138735×10⁻⁵ | 1.4847570585181355×10⁷ |
| Sexpat, mirror-averaged | 33 | 0.12269834371175488 | 0.1393819225249061 | 0.25551508467312695 | 1.0412612254366133×10⁻³ | jitter 1.677915344892958×10⁻⁵ | 5.709004729904296×10⁶ |
| Sexpat, mirror-averaged | 129 | 0.11875531459945256 | 0.13514755648883084 | 0.26278482028585387 | 1.2907712498342377×10⁻³ | jitter 1.2547575088221873×10⁻⁵ | 2.866837055112915×10⁷ |
| local segments of one ℓ | 129 | 1.6693049826934718 | 3.9903826113071825 | ℓ = 8.858680910027445, arc = 60.85495479373749, 7 segments | | | |
| trust region of radius ℓ | 129 | 1.3062001485175527 | 1.8982800057994689 | same ℓ; window lengths 8.030055366200077 to 16.498058713036034 | | | |
| quadratic saddle mean, no GP | 129 | 1.1315765688433217 | 2.071924130124143 | | | | |
| GFN1 quadratic mean, no GP | 129 | 1.1414997208659452 | 2.0935642339093508 | | | | |
| GP residual on the GFN1 mean | 33 | 0.33078312741747395 | 0.37290469254314396 | | | | |
| GP residual on the GFN1 mean | 129 | 0.5488445459870894 | 0.7143194634004789 | 8.29379578466532 | 4.0602305214720056×10⁻⁸ | jitter 1.0000000000000025×10⁻⁶ | 5.293305297956801×10⁷ |

The library rows use the relative nugget 10⁻¹⁰ and the library length grid. Both are flagged in `CONSTANTS.md` and are not eligible to win. They are the measurement in which 33 beads give median 0.403291964570078 and 129 beads give 0.7607794342141835.

ML-II with the Jeffreys prior, restricted to Grams whose condition number is at most η/u = 4.503599627370496×10⁹, chooses a relative nugget 10⁻⁶. The Hessian error rises, to 0.7031151050181418 at 33 beads and 1.301863238275818 at 129. The marginal likelihood is fitting the energies and forces, and the nugget that helps that fit blurs the curvature. Putting the nugget exactly on the condition ceiling, and maximising only the length, leaves the 33-bead median at 0.49864565256182075. That is still worse than the flagged library row. The ceiling used here is η/u, not 10⁸. Both floor rows land on it: the condition numbers are 4.503604697988664×10⁹ and 4.503611057402377×10⁹.

Per-atom lengths, one per nucleus, are the best Cartesian model. On 33 beads the median is 0.21563437509915226. On 129 it is 0.3204527999208471. Atom order is O, C, C, C, O, H, H, H, H. The 33-bead lengths are 27.16532745178079, 55.01751313524597, 55.01751313524597, 55.01751313524597, 27.25414896173526, 9.88964336886399, 55.01751313524597, 55.01751313524597, 55.01751313524597. The upper end of the bracket is the training-set diameter 55.017519574778795, so six of the nine atoms sit on that bound. The 129-bead lengths are 19.410566667349663, 37.7861169374787, 55.01751451766274, 37.76786678761105, 19.370227374107802, 6.7038194610907, 55.01751451766274, 55.01751451766274, 55.01751451766274, against diameter 55.017519574778795. Sweeps stopped because a pass raised the log marginal by less than 1 (gains 873.446869116 then 0.9750406814782764 at 33 beads; 3614.650478197669, 25.844984493640368, then 0.2146379804253229 at 129).

The Sexpat kernel is a squared exponential on inverse distances, k = exp(−‖Δφ‖²/ℓ²), with Cartesian gradients by the chain rule used in gpridge. At 33 beads the median is 0.12374799222869648. At 129 beads it is 0.12124513439026355. This is the only family in the table for which the extra beads improve the Hessian. The finite-difference step used to differentiate the predicted gradient is 7.204905000433065×10⁻⁶ Bohr at 33 beads and 7.484596774051798×10⁻⁶ at 129, from L(6u)^(1/3).

The mirror permutation of the endpoints is the involution (4, 3, 2, 1, 0, 5, 8, 7, 6). After that permutation and a Kabsch rotation the RMSD is 6.717757048383588×10⁻⁹ Bohr. Without the rotation the RMSD is 14.791943449782947 Bohr. The kernel average uses the permutation only. It moves the 129-bead median from 0.12124513439026355 to 0.11875531459945256. The two halves of the orbit match as a rotation of a permuted geometry, and the permutation by itself is not that map in the laboratory frame.

Local segments of one correlation length (ℓ = 8.858680910027445, arc length 60.85495479373749, seven segments) give median 1.6693049826934718. A trust region of the same radius gives 1.3062001485175527. Both are worse than one global Cartesian GP. The orbit is only about seven correlation lengths long, and cutting it up does not repair the kernel.

The quadratic GFN2 saddle Hessian, with no GP, has median 1.1315765688433217. The gradient at the stored saddle has norm 4.839137665277706×10⁻⁶, which is why the linear term is left out. The GFN1-xTB Hessian at the same geometry, with the same flagged step 10⁻⁴ Bohr, differs from the GFN2 saddle Hessian by a relative 0.05375177247062373 and gives median 1.1414997208659452 on the orbit. A GP on the GFN2 residual of that GFN1 quadratic gives 0.33078312741747395 at 33 beads and 0.5488445459870894 at 129.

## Coupled orbit

The unflagged winner is the mirror-averaged Sexpat model trained on all 129 beads. The coupled solve starts from the same cosine seed as the uncoupled Newton, grows K from 8 to 14, and refits by the same ML-II rule after each outer pass. The collapse floor is 0. The surrogate Newton residual falls below 10⁻⁸. The true Galerkin residual does not. It levels off near 0.015 while the orbit length stays near 8.63 to 8.65, next to the uncoupled length. The rate tolerance is 10⁻⁶, so this orbit does not converge and there is no κ to compare with 702.211630426039.

The K=14 schedule was stopped during the third outer. The two completed K=14 outers, and the last four K=8 outers, already have a true residual that does not move, while the surrogate residual is near 10⁻⁹. Another refit of the same Gram does not change that.

| K | outer | GP residual | true residual | b |
|---:|---:|---:|---:|---:|
| 8 | 0 | 0.20639242196508237 | 0.1825036527024332 | 10.591708988770854 |
| 8 | 1 | 1.78032599198748×10⁻⁸ | 0.025882741267588005 | 8.520777543692454 |
| 8 | 2 | 7.523685526274775×10⁻¹¹ | 0.014952082734074461 | 8.617257438984423 |
| 8 | 3 | 2.58598098890895×10⁻⁷ | 0.014923237468607707 | 8.626613133261058 |
| 8 | 4 | 2.5701146863559417×10⁻⁸ | 0.01496555388784213 | 8.629584396978004 |
| 8 | 5 | 4.5940334018547444×10⁻⁹ | 0.014987129236733662 | 8.630788507641151 |
| 14 | 0 | 4.651278353303095×10⁻¹⁰ | 0.015008664705855337 | 8.65192645748012 |
| 14 | 1 | 1.0522440860965555×10⁻⁹ | 0.015018409548560598 | 8.651880958633082 |

No line search rejected.

## Hardware

Intel Xeon, 8 logical CPUs, one thread for OpenMP, OpenBLAS, MKL and NumExpr. MemTotal 49342768 kB. Linux 6.12.94+. Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, tblite 0.8.0.

The rows through plain Sexpat at 129 beads were on disk at 15:21:39 UTC. The continuation, from the mirror permutation through the coupled orbit, ran for 3 h 17 min and was stopped inside the unfinished third K=14 refit.
