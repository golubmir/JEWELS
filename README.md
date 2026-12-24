# JEWELS: JWST Weak-Lensing pipeline for galaxy clusters

JEWELS measures the **weak-lensing shear**, the **convergence (κ) map** and the **projected mass** of a galaxy cluster from a JWST/NIRCam image and a source catalogue. It is a single Python file (`JEWELS.py`) built on NumPy, SciPy, Astropy and Photutils, with an example notebook that runs the full analysis of Abell 2744 from public data.

This is the code of Golubchik et al. (2026), *JWST weak-lensing analysis pipeline (JEWELS) and its application to seven galaxy clusters imaged for the PEARLS and UNCOVER surveys*, [arXiv:2612.39760](https://arxiv.org/abs/2612.39760).

<p align="center"><img src="docs/A2744_kappa_shear.png" width="700" alt="Convergence map and shear field of Abell 2744 from the example notebook"></p>

## How it works

```
catalogue + image + segmentation map + PSF
        │
        ▼
 1. select background galaxies      catalogue flags, photometric redshift, size (size_filter), S/N
        │
        ▼
 2. measure each galaxy's shape     PSF-convolved Sérsic fit, least squares (deconvolver_LS)
        │                           + shear calibration per S/N bin: e = (e_raw − c) / (1 + m)
        ▼
 3. shear map                       inverse-variance weighted mean of e1, e2 in grid cells (shear)
        │
        ▼
 4. convergence map κ               Kaiser & Squires (1993) inversion on the grid (convergence_map)
        │
        ▼
 5. mass                            Σ_crit × Σ κ × area, in the selected cells and in circles around the centre
        │
        ▼
 6. uncertainties                   B-mode null test, bootstrap of the galaxies (JEWELS_kappa_errors.ipynb)
```

## Installation

JEWELS is a single module. There is nothing to compile: clone the repository and install the dependencies.

```bash
git clone https://github.com/golubmir/JEWELS.git
cd JEWELS
pip install -r requirements.txt
```

The code was tested with Python 3.13, NumPy 2.4, SciPy 1.17, Astropy 7.2, Photutils 3.0 and Matplotlib 3.10. To use JEWELS from your own scripts, put `JEWELS.py` next to them (or add its folder to `sys.path`) and `import JEWELS`.

## Quick start: the example notebook

The notebook `examples/JEWELS_example.ipynb` reproduces the analysis of **Abell 2744** (z = 0.308) with the public JWST data of the UNCOVER survey (NIRCam F200W). It runs from top to bottom; the only cell you need to edit is the settings cell.

### 1. Download the data

Put the following files in one folder, e.g. `data/` in the repository (the notebook expects `data_dir = '../data/'`):

| File | What it is | Where to get it |
|---|---|---|
| `UNCOVER_DR2_LW_SUPER_catalog.fits` | photometric catalogue (positions, shapes, fluxes, photo-z) | [UNCOVER DR2](https://jwst-uncover.github.io/DR2.html), *Photometric catalogs* → SUPER → Catalog |
| `UNCOVER_DR2_LW_SEGMAP.fits.gz` | segmentation map (0.04″/pixel) | [UNCOVER DR2](https://jwst-uncover.github.io/DR2.html), LW detection → Segmap |
| `UNCOVER_DR2_psfs/f200w_psf.fits` | F200W PSF | [UNCOVER DR2](https://jwst-uncover.github.io/DR2.html), PSFs → FITS files (unpack into `UNCOVER_DR2_psfs/`) |
| `abell2744clu-grizli-v7.0-f200w-clear_drc_sci.fits` | F200W mosaic (0.02″/pixel) | [direct link (.fits.gz, 1.65 GB)](https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7/abell2744clu-grizli-v7.0-f200w-clear_drc_sci.fits.gz). Unzip it (`gunzip`): the uncompressed file is 5.6 GB |

The catalogue and the segmentation map are on a 0.04″/pixel grid. The notebook therefore bins the 0.02″ F200W mosaic 2×2 to 0.04″/pixel the first time it runs (with `examples/bin_image.py`, about a minute). The binned image is saved as `data/f200w_binned_0p04.fits` and reused after that.

The file names above are those of the DR2 release; if a download has a different name, change it in the settings cell. Please cite the UNCOVER papers if you use these data: Bezanson et al. (2024) for the mosaics and Weaver et al. (2024) for the catalogue, segmentation map and PSFs.

### 2. Run the notebook

```bash
cd examples
jupyter lab JEWELS_example.ipynb
```

Set `data_dir` in the settings cell and run all cells. The shape fit of the ~16,000 galaxies takes about 25 minutes on 6 cores (`N_JOBS`). Everything else takes a few minutes. Set `RUN_FIT = False` to rerun the maps and the mass without refitting; the saved ellipticities are then loaded.

The notebook writes to the `examples/` folder:

| Output | Content |
|---|---|
| `e1e2_A2744.npy` | per galaxy: index, calibrated e1, e2, segmentation-map ID |
| `sersic_params_A2744.npy` | per galaxy: best-fit (ε, a, φ, n, x0, y0), shape (N, 1, 6) |
| `sersic_fit_A2744.reg` | the fitted ellipses, as a DS9 region file |
| `jewels_results_A2744.npz` | galaxies, ellipticities, grid and κ map, read by the uncertainty notebook |

The notebook gives the projected mass in the cells with κ > `kappa_min` = 0.30 and inside circles of 250 and 500 kpc around the BCG, each for two zero points of κ (minimum of the map = 0, or median of the outer field = 0; κ is known only up to a constant). With the fits of the paper, the outputs saved in the notebook are exactly the A2744 row of the paper's mass table, e.g. (8.71 ± 0.52) × 10¹⁴ M☉ in the 80 selected cells and (2.83 ± 0.14) × 10¹⁴ M☉ within 250 kpc (minimum = 0; errors from the uncertainty notebook).

In each cutout the fit sets the pixels outside the galaxy's own segment to 0 and adds random noise, so a new fit gives slightly different values, well within the errors. In our test, a full new fit gave (8.57 ± 0.51) × 10¹⁴ M☉ in 78 selected cells and (2.84 ± 0.13) × 10¹⁴ M☉ within 250 kpc.

### 3. Uncertainties

After the example notebook, run `examples/JEWELS_kappa_errors.ipynb`. It reads `jewels_results_A2744.npz` and computes:

- the **B-mode map**: the same pipeline with every galaxy rotated by 45°, a null test and an estimate of the noise;
- the **bootstrap error** of κ in each cell (galaxies resampled with replacement);
- the **errors of all the masses** (selected cells and circles, both zero points): the scatter over the bootstrap realisations × 1.15, the factor found in the end-to-end test of the paper.

It takes a few minutes and does not need the images.

## Running on another cluster

All the cluster-specific choices are in the settings cell of the example notebook:

- **Files and catalogue columns.** Set the column names of the positions, semi-axes, angle, flux and redshift. If the redshifts are in a separate file (e.g. an EAZY output) with the same row order, give it as `z_catalog_file`. Write the catalogue's own quality flags in `catalog_flags`. The settings cell has a commented example for a SExtractor catalogue.
- **The same pixel grid.** The image, the segmentation map and the catalogue positions must be on the same pixel grid. If they are not, bin or resample the image first (as `bin_image.py` does for A2744).
- **Coordinate convention.** Run `check_centres()` (it is in the notebook). It reports whether the catalogue positions are 0-based (e.g. UNCOVER) or 1-based (e.g. SExtractor); both work. Its warnings point to a mismatch between the catalogue and the image.
- **The PSF.** Give the PSF of your band as `PSF_file` (a 2D FITS image, centred and normalised; e.g. from STPSF or from stacked stars). Any PSF works with the fit, but the built-in calibration was measured with the UNCOVER F200W PSF (see the next point).
- **The calibration.** The built-in calibration `'F200W'` was measured with mock galaxies for this data set: A2744, NIRCam F200W, 0.04″/pixel, the UNCOVER F200W PSF, S/N > 4. **It is only valid for similar data.** For another band, pixel scale or PSF, you can:
  - **measure your own calibration**, as in the paper: make mock galaxies like your sources (S/N, size, Sérsic index), shear them by a known amount (e.g. g = (0, 0), (0.1, 0), (0, 0.1)), convolve them with your PSF, add noise, and measure them with `deconvolver_LS(..., calibration=None)`. In each S/N bin, *c* is the mean ellipticity of the unsheared galaxies and *m* follows from ⟨e⟩ = (1 + m) g + c. Pass the result as an array with the columns `snr_lo, snr_hi, m, c1, c2` (one row per S/N bin), or save it as a CSV and read it with `load_calibration_table`; or
  - use `calibration=None` (raw ellipticities; JEWELS warns once). Uncalibrated shears are biased low by about 12 to 35% (the values of *m* in `JEWELS.CALIBRATIONS`).
- **The grid.** `divx`, `divy` set the number of cells. Each cell needs at least 8 galaxies, so choose the grid from the density of your sources.
- **The mass.** The selected cells are those with κ > `kappa_min` inside `mass_box`; **change `kappa_min` as you like** (the paper uses 0.30, with the minimum of the map set to 0; a lower value takes in more of the field). `centre_radec`, `radii` and `r_outer` set the circles and the outer field. The uncertainty notebook uses the same settings, read from the results file.

## The functions

| Name | What it does |
|---|---|
| `light_sources(x, y, a, b, phi, cluster_image, seg_map)` | the catalogue of a cluster; the methods below act on it |
| `.check_centres()` | checks that the catalogue positions match the image (run once per catalogue) |
| `.size_filter(size=20)` | indices of galaxies with more than `size` segment pixels in their cutout |
| `.deconvolver_LS(i, PSF, snr, calibration)` | PSF-convolved Sérsic least-squares fit of galaxy `i` → `(i, e1, e2, seg_id, best_fit, cost)` |
| `.shear(e1, e2, x, y, divx, divy, weights)` | weighted mean ellipticity in each grid cell → shear maps g1, g2 and the grid |
| `.convergence_map(x_axis_cells, y_axis_cells, g1, g2, jacobian_xy, divx, divy)` | Kaiser & Squires inversion → κ on the same grid |
| `inverse_variance_weights(e1, e2, snr)` | weight of each galaxy: 1/σ² of the ellipticities in its S/N bin |
| `calibrate_ellipticity(eps, phi, snr, calibration)` | raw fit → calibrated (e1, e2); used inside `deconvolver_LS`, also usable on saved fits |
| `CALIBRATIONS`, `get_calibration`, `load_calibration_table` | built-in calibration tables, and reading your own |
| `mass(kappa, mask, D_l, D_s, D_ls, ...)` | projected mass of the selected cells (minimum of κ set to 0) |
| `d_A_z(z)`, `d_A_z1z2(z1, z2)` | angular-diameter distances, flat ΛCDM (H0 = 70, Ωm = 0.3) |
| `Sersic_2D(grid_x, grid_y, params)` | the galaxy model used by the fit |
| `PIEMD(...)` | parametric lens (convergence and shear), e.g. to make mock shear fields for tests |
| `windowed_centroid`, `sky_level_and_rms` | helpers of the shape fit |

All arguments, units and return values are documented in **[docs/API.md](docs/API.md)** and in the docstrings (`help(JEWELS.light_sources.deconvolver_LS)`).

**Settings of the shape fit.** These are module-level constants in `JEWELS.py`; change them only with a new calibration, since the calibration depends on them:

| Constant | Default | Meaning |
|---|---|---|
| `EPS_BOUNDS` | (0, 0.95) | allowed range of ε = 1 − b/a |
| `CENTRE_HALFWIDTH_MIN_PIX`, `CENTRE_HALFWIDTH_A_FRACTION` | 2.0, 0.5 | the centre may move by max(2 px, 0.5 a_cat) |
| `SIZE_MIN_PIX`, `SIZE_MIN_FRACTION` | 0.15, 0.1 | lower bound of the size: max(0.15 px, 0.1 a_cat) |
| `H0`, `Om0`, `Ode0` | 70, 0.3, 0.7 | cosmology |

## Versions

- **v2** (this version, used in Golubchik et al.): least-squares shape fit with a free centre and size bounds, shear calibration from mock galaxies, inverse-variance weights, centre check, uncertainty notebook.
- **v1** (R. Peled, MSc thesis): MCMC shape fit (emcee), S/N weights, no calibration. It is available at [github.com/RonPeled1996/JEWELS](https://github.com/RonPeled1996/JEWELS).

## Citing JEWELS

If you use JEWELS in work that leads to a publication, please:

1. **cite the paper**: Golubchik et al. (2026), *JWST weak-lensing analysis pipeline (JEWELS) and its application to seven galaxy clusters imaged for the PEARLS and UNCOVER surveys*, [arXiv:2612.39760](https://arxiv.org/abs/2612.39760) (BibTeX below);
2. **acknowledge the pipeline**, for example in the Acknowledgements or the Software section of your paper:

   > This research made use of JEWELS, a weak-lensing pipeline for JWST imaging of galaxy clusters developed by Ron Peled and Miriam Golubchik (https://github.com/golubmir/JEWELS).

Please also cite the methods that JEWELS uses where they matter for your work, e.g. Kaiser & Squires (1993) for the mass reconstruction. The button *Cite this repository* on the GitHub page of JEWELS also gives the reference of the paper.

BibTeX entry of the paper:

```bibtex
@article{Golubchik2026JEWELS,
  author        = {{Golubchik}, Miriam and {Peled}, Ron and {Zitrin}, Adi and {Windhorst}, Rogier A. and {Ortiz III}, Rafael and {Koekemoer}, Anton M. and {Diego}, Jose M. and {Broadhurst}, Tom J. and {Furtak}, Lukas J. and {Allingham}, Joseph F. V. and {Bowling}, Gibson B. and {Conselice}, Christopher J. and {Grogin}, Norman A. and {Pan}, Richard and {Ricotti}, Massimo},
  title         = {{JWST weak-lensing analysis pipeline (JEWELS) and its application to seven galaxy clusters imaged for the PEARLS and UNCOVER surveys}},
  journal       = {arXiv e-prints},
  year          = {2026},
  month         = dec,
  eprint        = {2612.39760},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.CO},
  doi           = {10.48550/arXiv.2612.39760}
}
```

## License

MIT, see [LICENSE](LICENSE).
