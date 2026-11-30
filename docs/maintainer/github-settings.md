# GitHub repository settings

Suggested values for the `TheochemUI/gpridge` repository settings on GitHub when making the repository public. Maintainers apply these in the GitHub UI or via `gh repo edit`; automation must not modify repository settings on its own.

## About sidebar

- **Description** (single line, <= 350 characters):

  ```text
  Gaussian process regression for nudged elastic band minimum energy path and dimer method saddle point searches on potential energy surfaces (C++, C, Fortran, Python/ASE, CLI)
  ```

- **Website**:

  ```text
  https://gpridge.rgoswami.me/
  ```

- **Include in the home page**: enable **Releases** and **Packages** only once artefacts are published; leave **Deployments** enabled for `github-pages`.

## Topics

GitHub allows up to 20 lowercase `[a-z0-9-]` topics (each <= 50 characters):

1. `gaussian-process-regression`
2. `nudged-elastic-band`
3. `minimum-energy-path`
4. `saddle-point-search`
5. `dimer-method`
6. `transition-state`
7. `potential-energy-surface`
8. `machine-learned-potentials`
9. `active-learning`
10. `computational-chemistry`
11. `atomistic-simulation`
12. `ase`
13. `cplusplus`
14. `python`
15. `fortran`
16. `mpi`

## Social preview image

Upload `docs/source/_static/og-image.png` (`1200x630` PNG generated from `assets/branding/gpridge-saddle-logo.svg` by `scripts/gen_og_image.py`) under **Settings -> General -> Social preview** so GitHub repository link cards match the documentation OpenGraph and Twitter cards.

## Pages and deployment variable

1. Verify `gpridge.rgoswami.me` in the TheochemUI organization's Pages settings.
   GitHub supplies a TXT record for the hostname. Add it to DNS and keep it in
   place after verification.
2. Select **GitHub Actions** as the repository's Pages source and set the
   custom domain to `gpridge.rgoswami.me`.
3. Set the DNS CNAME for `gpridge.rgoswami.me` to `theochemui.github.io`.
   GitHub Actions deployments take the custom domain from the Pages settings.
4. Set the repository variable `DOCS_DEPLOY=true`. The docs workflow
   publishes the HTML from `main` after the docs checks and examples.
5. Enable **Enforce HTTPS** in Pages settings when the certificate is
   available. Check the homepage, a tutorial, and the Python and C++ API
   pages over HTTPS.

[GitHub Pages domain verification](https://docs.github.com/en/pages/configuring-a-custom-domain-for-your-github-pages-site/verifying-your-custom-domain-for-github-pages)
describes the organization settings and DNS record.
