# Radio Flux Solver

Code for calibrating/validating (low-frequency) radio flux data, based on reference surveys.

End-to-end; takes care of the finding, matching, and calibration of sources based on spectral index analysis.

#### Features
- Both catalog and image file support for flux validation
- Overview plots to showcase and filter for location/beam dependant effects
- Fixed powerlaw extrapolation in the basic mode
- Either two-point spectral index fitting or three-or-more-point index + curvature estimation advanced modes

#### Installation
This project makes use of `UV`, to install it see: [`https://docs.astral.sh/uv/getting-started/installation/`](https://docs.astral.sh/uv/getting-started/installation/).

You can install the required catalog files using
```bash
uv run install.py
```
or download them from source: [`https://huggingface.co/datasets/EV4g/Radio-Flux-Solver-Catalogs/resolve/main/catalogs.tar.gz`](https://huggingface.co/datasets/EV4g/Radio-Flux-Solver-Catalogs/resolve/main/catalogs.tar.gz).

#### Usage (see also: [documentation.md](documentation.md))
You can validate a .fits file using:
```bash
uv run flux_calibrator_cli.py path/to/file.fits
```

For example:
```bash
uv run flux_calibrator_cli.py catalogs/lofar/LoTSS_DR3_v1.0.srl_clean.fits --freq 144.6e6 --save-plots
```
will take the LoTSS DR3 data and reference it against all other available surveys, then save the inspection plots.
Since we are giving it a catalog, we also need to pass a frequency value (default unit is Hz, but can be specified with --freq-unit). For images, this can be inferred from the header.

A typical image analysis run would look something like:
```bash
uv run flux_calibrator_cli.py image.fits -c 4 --minimum-position-error 1 --minimum-frequency-spacing 1e6 --spatial-filter --save-plots
```
Which uses `combination-size=4` (matching of 3 catalogs to estimate the fourth) to estimate statistical curvature, sets a minimum positional error threshold of `1"`, a minimum frequency-spacing threshold of `1e6 Hz`, and pre-filters the catalogs to the image's coverage.

Currently supported arguments are:
```bash
flux_calibrator_cli.py [-h] [--references REFERENCES] [-f FREQ]
                              [--freq-unit {Hz,MHz,GHz}] [--spectral-model {cpl,ffa,ssa}]
                              [-c COMBINATION_SIZE] [--fitting-order FITTING_ORDER]
                              [--spectral_damping_factor SPECTRAL_DAMPING_FACTOR]
                              [--nsigma NSIGMA] [--snr-lower-limit SNR_LOWER_LIMIT]
                              [--minimum-points MINIMUM_POINTS]
                              [--minimum-frequency-spacing MINIMUM_FREQUENCY_SPACING]
                              [--spectral-index-theory SPECTRAL_INDEX_THEORY]
                              [--spectral-index-thin-theory SPECTRAL_INDEX_THIN_THEORY]
                              [--spectral-index-thick-theory SPECTRAL_INDEX_THICK_THEORY]
                              [--spectral-curvature-theory SPECTRAL_CURVATURE_THEORY]
                              [--tau-freefree-theory TAU_FREEFREE_THEORY]
                              [--pivot-freq-theory PIVOT_FREQ_THEORY]
                              [--save-correction-factors] [--output-name OUTPUT_NAME]
                              [--save-plots] [--save-csv] [--logging]
                              [--output-dir OUTPUT_DIR] [--anchor-name ANCHOR_NAME]
                              [--scale SCALE] [--reference-dir REFERENCE_DIR]
                              [--minimum-position-error MINIMUM_POSITION_ERROR]
                              [--unit-fallback] [--footprint-file FOOTPRINT_FILE]
                              [--spatial-filter] [--thres-arc THRES_ARC]
                              [--crowd-radius-arc CROWD_RADIUS_ARC] [--n-jobs N_JOBS]
                              [--debug] [--no-reload-cache] [--seed SEED]
                              [anchor] [config]
```

#### Currently included reference survey catalogs

| Catalog Name  | Frequency (MHz) | Notes   |
|---------------|-----------------|---------|
| lolss_dr1     | 54              |         |
| vlssr         | 73.8            |         |
| lofar_dr3     | 144.6           |         |
| tgss          | 150             |         |
| gleam_x_gp    | 200             |         |
| gleam_300     | 300             |         |
| wenss         | 325             |         |
| vcss          | 340             |         |
| txs           | 365             |         |
| racs_gal      | 887.5           | Galactic part of racs_low |
| racs_low      | 887.5           |         |
| apertif       | 1355            |         |
| meerkat       | 1359.7          | SMGPS   |
| racs_mid      | 1367.5          |         |
| nvss          | 1400            |         |
| first         | 1400            |         |
| racs_high     | 1655.5          |         |
| vlass         | 3000            |         |


## Citation

If you use this package in your research, and find it useful, please consider citing:

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22144139.svg)](https://doi.org/10.5281/zenodo.22144139)

```bibtex
@software{radiofluxsolver2026,
  author = {Martens, Floris},
  title = {Radio-Flux-Solver, a package for low-frequency radio flux calibration},
  year = {2026},
  publisher = {Zenodo},
  version = {v1.2.0},
  doi = {10.5281/zenodo.22144139},
  url = {https://doi.org/10.5281/zenodo.22144139}
}
```

