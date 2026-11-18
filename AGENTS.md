# AGENTS.md

Notes for agents working in this repository. Build commands, the source layout and the checks that stay green are in `docs/maintainer/development.md`.

## Version

The version is the `version` line of `project()` in `meson.build`. Python reads it through meson-python (`pyproject.toml` lists `version` under `dynamic`). Sphinx reads the same line in `docs/source/conf.py`. `scripts/check_version_sot.py` checks the registered copies. Leave the newsfragments workflow in place: one fragment per user-visible change under `docs/newsfragments/`, assembled by towncrier into `CHANGELOG.md`.

## Citation

Cite the preprint as arXiv:2611.20591 (v1, 16 Nov 2026). The BibTeX entry is `docs/source/references.bib` (`@misc{goswami2026gpridge}`) and `docs/orgmode/reference/citing.org`.

`CITATION.cff` records these authors. Three have an ORCID there:

- Rohit Goswami, 0000-0002-2393-8056
- Alejandro Peña-Torres, 0000-0001-8745-2912
- Hannes Jónsson, 0000-0001-8285-5421

Maxim Masterov, Satish Kamath, Andreas Lynge Vishart and Thomas Bligaard are listed with no ORCID.

## History

GPRidge began in June 2020. Maxim Masterov and Satish Kamath started it, and Rohit Goswami joined in October 2020. The dated record is `docs/orgmode/explanation/history.org`.

## C ABI 1.12

`GPR_C_ABI_MINOR` in `gpr/capi/gpr_optim_c.h` is 12. The entry points added at 1.12 are:

- `gpr_model_predict_hessian_action_checked` applies the posterior-mean Hessian to one direction and checks the length of each buffer
- `gpr_model_prediction_supported` reports the kernel-support decision used by the active-learning loops
- `gpr_model_prediction_supported_checked` is that query with the query length checked

A buffer shorter than the call needs returns `GPR_ERR_INVALID_ARG` and leaves the output untouched. Fortran `GPModel` exposes the checked Hessian action and the support query. The minor-version table is in `docs/orgmode/reference/bindings/c.org`.

## Wall-clock limit

`gprn` and `gprd` enforce `--max-wall-seconds` during surrogate, hyperparameter, dimer and IRC work and before oracle calls. Expiry returns the best measured state, reports the stop reason `wall-clock limit` and prints `wall-clock limit reached`. A non-positive value disables the deadline. MPI participants agree the stop at shared phase boundaries. An expired band whose endpoints were not measured reports undefined barriers.
