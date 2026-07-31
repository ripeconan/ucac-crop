# Data sources

This repository does not redistribute raw Earth-observation data, crop labels,
field geometry, or third-party checkpoints. Download each source from its
publisher and retain the provider's identifiers and licensing metadata.

## NRW crop sequences

- Crop sequence labels and geometry: <https://doi.org/10.5281/zenodo.15011155>
- Dataset article: <https://doi.org/10.1016/j.dib.2025.111617>
- Label/geometry release: CC BY 4.0.
- Sentinel-1 and Sentinel-2 observations are extracted separately. The extractor
  records acquisition counts, valid fractions, orbit counts, cutoff windows, and
  geometry hashes.

## Quinton crop-rotation benchmark

- Article and data description: <https://doi.org/10.3390/rs13224599>
- Use the official field identities, folds, checkpoints, and provider terms.
- The public scripts preserve field-level split membership across all cutoffs.

## CatCrops

- Official project: <https://github.com/UEA-Irta/CatCrops>
- Article: <https://doi.org/10.1016/j.compag.2026.112138>
- The project code is GPL-3.0. Rights for the underlying agricultural and
  Sentinel-derived data must be checked separately before redistribution.

## Agricultural SandboxNL

- Dataset article: <https://doi.org/10.1038/s41597-022-01474-4>
- The experiments also require a stable cross-year field-identity mapping and
  the corresponding provider terms.

## Local layout

No absolute server paths are assumed. Commands accept explicit input/output
arguments. A typical untracked layout is:

```text
data/
  raw/<dataset>/
  packed/<dataset>/
  caches/<dataset>/
runs/<dataset>/<experiment>/
```

All files under these directories are ignored by Git by default.
