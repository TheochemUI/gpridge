# gpridge branding assets

**Chosen name:** `gpridge`
**Chosen visual direction:** Gaussian Ridge (kernel field + crisp ridge line with observation points + local curvature accent)

## Files

- `gpridge-icon.svg` / `-dark.svg` — square mark (the dimer on the surrogate ridge)
- `gpridge-logo.svg` / `-dark.svg` — full wordmark for heroes and headers
- `gpridge-icon.png` / `@2x.png` and dark variants — raster exports
- `gpridge-logo.png` / `@2x.png` and dark variants
- `favicon.png` — 32px square for browser tabs

## Usage (matches rsx-rs pattern)

README hero:
```html
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/branding/gpridge-logo-dark.svg">
    <img src="assets/branding/gpridge-logo.svg" alt="gpridge" width="420">
  </picture>
</p>
```

Docs static copies live in `docs/source/_static/` as `logo-light.svg`, `logo-dark.svg`, `favicon.png`, `og-image.png`.

## Colors (source of truth in the SVGs)

Light (light bg):
- Deep teal `#0F766E` / `#134E4B`
- Accent teal `#0D9488`
- Highlight (ridge segment / curvature) `#F59E0B`

Dark (dark bg):
- Bright teal `#14B8A6` / `#5EEAD4`
- Highlight `#FCD34D`

The design directly encodes the technical idea: soft GP posterior (the blurred kernels) + the sharp ridge the method walks, with two points and the local direction + negative-curvature indicator.

Generated from the interactive options presented in the Visual Companion (Gaussian Ridge + gpridge).

## 2026 mark (concepts/)

- `concepts/gpridge-icon-light.jpg` — concentric posterior field, saddle ridge, dimer points, curvature tick. Preferred square mark.
- `concepts/gpridge-icon-dark.jpg` — same idea on charcoal for dark UIs.

The SVG wordmark above remains the in-repo header until the raster mark is traced to SVG.
