# Secant v3.1 partial results
| host_id | Build | Revision |
| --- | --- | --- |
| b59dd7e3db2f64dd6112afebed5e3d961aee6e60bd188679b8a76b8b4233fd62 | A | 635207f4b1a5ddc7db83604c66f8f87e1d7a10bb |
| b59dd7e3db2f64dd6112afebed5e3d961aee6e60bd188679b8a76b8b4233fd62 | A2 | 635207f4b1a5ddc7db83604c66f8f87e1d7a10bb |
| b59dd7e3db2f64dd6112afebed5e3d961aee6e60bd188679b8a76b8b4233fd62 | B | a4d7846bb1fbfd5f59cfad31270073082b413e9b |

## Arm verdicts
| Arm | Calls A | Calls B | Cell deltas | Certified | Median | Gross saved | Net saved | Probes | Seeds calls | Seeds bands | Null energy | Null cells | MWU p | Median verdict | Gross verdict | Net verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| check/bfgs | 44 | 45 | 1 | 1/1 | 1 | 0 | -1 | 1 | yes | yes | 0 |  | 1 | LOSS | NO-CHANGE | LOSS |
| check/bofill | 44 | 45 | 1 | 1/1 | 1 | 0 | -1 | 1 | yes | yes | 0 |  | 1 | LOSS | NO-CHANGE | LOSS |
| check/sr1 | 44 | 45 | 1 | 1/1 | 1 | 0 | -1 | 1 | yes | yes | 0 |  | 1 | LOSS | NO-CHANGE | LOSS |
| mean/bfgs | 44 | 1431 | 1387 | 1/1 | 1387 | -1387 | -1387 | 0 | yes | yes | 0 |  | 1 | LOSS | LOSS | LOSS |
| mean/bofill | 44 | 2283 | 2239 | 1/1 | 2239 | -2239 | -2239 | 0 | yes | yes | 0 |  | 1 | LOSS | LOSS | LOSS |
| mean/sr1 | 44 | NA | inf | 0/1 | inf | 0 | 0 | 0 | no | no | 0 |  | 1 | INCONCLUSIVE | INCONCLUSIVE | INCONCLUSIVE |
| off | 44;90 | 44;90 | 0;0 | 2/2 | 0 | 0 | 0 | 0 | yes | yes | 0 |  | 0.833333 | NO-CHANGE | NO-CHANGE | NO-CHANGE |
| seed/bfgs | 44 | 50 | 6 | 1/1 | 6 | -6 | -6 | 0 | yes | yes | 0 |  | 1 | LOSS | LOSS | LOSS |
| seed/bofill | 44 | 57 | 13 | 1/1 | 13 | -13 | -13 | 0 | yes | yes | 0 |  | 1 | LOSS | LOSS | LOSS |
| seed/sr1 | 44 | 49 | 5 | 1/1 | 5 | -5 | -5 | 0 | yes | yes | 0 |  | 1 | LOSS | LOSS | LOSS |

## A/A band
| System | A | A2 | Delta | Certified A/A2 | Wall A/A2 s | Calls identical | Bands identical |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01_hcn | 44 | 44 | 0 | 1/1 | 1.25348/1.28695 | yes | yes |
| 03_h2co | 90 | 90 | 0 | 1/1 | 4.89214/4.64116 | yes | yes |

## Per-system arms
| System | Arm | A | A2 | B | Delta | Certified A/A2/B | Wall A/A2/B s | Gross | Net | Probes | Seed calls | Seed bands | Null energy | Replacements | RssAnon KiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01_hcn | check/bfgs | 44 | 44 | 45 | 1 | 1/1/1 | 1.22234/1.21029/1.25605 | 0 | -1 | 1 | yes | yes | 0 | 0 | 98020 |
| 01_hcn | check/bofill | 44 | 44 | 45 | 1 | 1/1/1 | 1.29406/1.29972/1.31523 | 0 | -1 | 1 | yes | yes | 0 | 0 | 98016 |
| 01_hcn | check/sr1 | 44 | 44 | 45 | 1 | 1/1/1 | 1.29078/1.30163/1.24751 | 0 | -1 | 1 | yes | yes | 0 | 0 | 97388 |
| 01_hcn | mean/bfgs | 44 | 44 | 1431 | 1387 | 1/1/1 | 1.17381/1.4876/299.169 | -1387 | -1387 | 0 | yes | yes | 0 | 0 | 168756 |
| 01_hcn | mean/bofill | 44 | 44 | 2283 | 2239 | 1/1/1 | 1.22843/1.23817/333.425 | -2239 | -2239 | 0 | yes | yes | 0 | 0 | 169004 |
| 01_hcn | mean/sr1 | 44 | 44 | NA | inf | 1/1/0 | 1.24181/1.529/601.712 | 0 | 0 | 0 | no | no | 0 | 0 | 175784 |
| 01_hcn | off | 44 | 44 | 44 | 0 | 1/1/1 | 2.36282/1.33222/1.13419 | 0 | 0 | 0 | yes | yes | 0 | 0 | 97880 |
| 01_hcn | seed/bfgs | 44 | 44 | 50 | 6 | 1/1/1 | 1.23747/1.27107/1.33633 | -6 | -6 | 0 | yes | yes | 0 | 0 | 98496 |
| 01_hcn | seed/bofill | 44 | 44 | 57 | 13 | 1/1/1 | 1.28629/1.27419/1.44325 | -13 | -13 | 0 | yes | yes | 0 | 0 | 98716 |
| 01_hcn | seed/sr1 | 44 | 44 | 49 | 5 | 1/1/1 | 1.26516/1.25961/1.30005 | -5 | -5 | 0 | yes | yes | 0 | 0 | 98336 |
| 03_h2co | off | 90 | 90 | 90 | 0 | 1/1/1 | 4.89214/4.64116/4.69712 | 0 | 0 | 0 | yes | yes | 0 | 0 | 119756 |
