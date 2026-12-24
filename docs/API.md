# JEWELS API reference

Everything is in the single module `JEWELS.py`. Conventions used throughout:

- **Pixels.** Positions are in pixels of the image (`x` along the columns, `y` along the rows). The catalogue, the image and the segmentation map must be on the same pixel grid.
- **Angles.** All angles are in radians, measured counterclockwise from the x axis.
- **Ellipticity.** The fit uses ε = 1 − b/a. The weak-lensing ellipticity is e = (a − b)/(a + b) = ε/(2 − ε), with components e1 = e cos 2φ and e2 = e sin 2φ. The shear (g1, g2) is defined in the same way.
- **Distances.** Angular-diameter distances in Mpc, in a flat ΛCDM cosmology with `H0 = 70`, `Om0 = 0.3`, `Ode0 = 0.7` (module constants).

Contents:
[light_sources](#class-light_sources) ·
[check_centres](#check_centresn_gal500-seed0-min_seg_pixels20-verbosetrue) ·
[size_filter](#size_filtersize20) ·
[deconvolver_LS](#deconvolver_lsid_ind-psf-snrnone-calibrationnone-noise_modesynthetic) ·
[shear](#sheare1-e2-x-y-divx-divy-sn) ·
[convergence_map](#convergence_mapaxis_1-axis_2-shear1-shear2-jacobian-divx-divy) ·
[inverse_variance_weights](#inverse_variance_weightse1-e2-snr-edgesnone-min_per_bin30) ·
[calibration](#calibration) ·
[mass](#massconvergence-mask-d_l-d_s-d_ls-x_min-x_max-y_min-y_max-divx-divy-pixel_in_dd) ·
[distances](#d_a_zz-d_a_z1z2z1-z2) ·
[Sersic_2D](#sersic_2dgrid_x-grid_y-params) ·
[PIEMD](#class-piemd) ·
[helpers](#helpers-of-the-shape-fit) ·
[settings](#module-settings)

---

## class `light_sources`

```python
light_sources(x, y, a, b, phi, cluster_image, seg_map)
```

The catalogue of a cluster: the galaxies whose shapes are measured, and the image they are measured on.

| Argument | Type | Meaning |
|---|---|---|
| `x`, `y` | 1d ndarray | positions of the galaxies, in pixels (0- or 1-based; see `check_centres`) |
| `a`, `b` | 1d ndarray | catalogue semi-major and semi-minor axes, in pixels (e.g. SExtractor `A_IMAGE`, `B_IMAGE`) |
| `phi` | 1d ndarray | catalogue position angle, in radians |
| `cluster_image` | 2d ndarray | the image; pixels outside the coverage must be 0 |
| `seg_map` | 2d ndarray | the segmentation map of the same image (0 = sky, otherwise the source ID) |

All the 1d arrays must have the same length, and `cluster_image.shape == seg_map.shape`. `a`, `b` and `phi` are only the starting point of the fit, and `a` sets the size of the cutout (a square of half-width round(3a) pixels).

### `check_centres(n_gal=500, seed=0, min_seg_pixels=20, verbose=True)`

A sanity check of the catalogue positions. Run it once for every new catalogue, before the fit. For `n_gal` random galaxies it measures where the light of the galaxy's own segment lies in the cutout, relative to the centre the fit starts from (x_0 = x − min_x − 1).

- An offset of about 0 px means the positions are 1-based (e.g. SExtractor); about +1 px in both axes means they are 0-based (e.g. UNCOVER). **Both work**: the fit starts from the light centroid and allows the centre to move (see the [settings](#module-settings)).
- Any other offset, or a large scatter, means that the catalogue and the image do not match. Possible causes: x and y swapped, a cropped image, or the wrong segmentation map.

Returns a dict with the median offsets `dx_median`, `dy_median` (px), their robust scatter, the fraction of galaxies whose centroid lies outside the centre bound of the fit, the number of galaxies used, a `verdict` and a list of `warnings`. With `verbose=True` it also prints them.

### `size_filter(size=20)`

Keeps the galaxies that are large enough to have a measurable shape: those whose own segment has more than `size` pixels inside the fit cutout.

Returns `ind_size`, the indices (into `x`, `y`, ...) of the galaxies that pass.

### `deconvolver_LS(ID_ind, PSF, snr=None, calibration=None, noise_mode='synthetic')`

Fits galaxy `ID_ind` with an elliptical Sérsic profile ([`Sersic_2D`](#sersic_2dgrid_x-grid_y-params)) convolved with the PSF, by non-linear least squares (`scipy.optimize.least_squares`), and returns its ellipticity. The galaxies are independent, so the calls can run in parallel (see the example notebook).

**The fit:**

- **Cutout.** A square of half-width round(3a) around the catalogue position.
- **Pixels.** In the default `noise_mode='synthetic'`, pixels that belong to other sources and to the sky are set to 0. Gaussian noise with the background level and rms of the cutout (`photutils.Background2D`) is then added to the whole cutout. Because of this random noise, repeated fits of the same galaxy differ slightly.
- **Normalisation.** Model and data are normalised to their peak, so the flux is not a free parameter.
- **Free parameters.** (ε, a, φ, n, x0, y0), within the bounds:
  - 0 < ε < 0.95;
  - max(0.15 px, 0.1 a_cat) < a < 3 a_cat;
  - −π/2 < φ < π/2;
  - 0.4 < n < 6;
  - the centre within ±max(2 px, 0.5 a_cat) of the catalogue position.
- **Start.** The catalogue shape, n = 0.5, and the flux-weighted centroid of the cutout.

| Argument | Type | Meaning |
|---|---|---|
| `ID_ind` | int | index of the galaxy (a Python `int`) |
| `PSF` | 2d ndarray | the PSF, normalised to a sum of ≈ 1 (within 10%) |
| `snr` | float | the galaxy's catalogue flux S/N, in the band of the image (needed for the calibration) |
| `calibration` | str, array or None | `'F200W'` (built-in, see [calibration](#calibration)), a table array, or `None` for raw ellipticities (a warning is given once) |
| `noise_mode` | str | `'synthetic'` (default, used in the paper) or `'clean'` (experimental: real pixels, sky subtracted, other sources masked, deterministic) |

**Returns** `(ID_ind, e1, e2, ind_gal, best_fit, cost)`:

| | |
|---|---|
| `e1`, `e2` | the ellipticity components, calibrated if `calibration` is given; NaN if the S/N is below the first bin of the calibration |
| `ind_gal` | the segmentation-map ID of the galaxy |
| `best_fit` | the raw fitted (ε, a, φ, n, x0, y0); a is the half-maximum radius along the major axis, in pixels; x0, y0 are in cutout pixels |
| `cost` | half of the sum of the squared normalised residuals |

### `shear(e1, e2, x, y, divx, divy, SN)`

The shear on a grid of `divx` × `divy` equal cells covering the whole image: the weighted mean of e1 and e2 of the galaxies in each cell. Cells with fewer than 8 galaxies are left at 0.

| Argument | Meaning |
|---|---|
| `e1`, `e2` | 1d ndarrays of calibrated ellipticities (no NaN) |
| `x`, `y` | 1d ndarrays of positions, in pixels |
| `divx`, `divy` | int, number of cells along x and y |
| `SN` | 1d ndarray of **weights**: use `inverse_variance_weights(e1, e2, snr)`. (The name is from version 1, which weighted by S/N.) |

**Returns** `g1, g1_std, g2, g2_std, g, phi_mean, jacobian_xy, x_axis_cells, y_axis_cells`:

- `g1`, `g2`: the shear components in each cell (2d, divy × divx);
- `g1_std`, `g2_std`: the scatter of e1, e2 in each cell (unweighted);
- `g`, `phi_mean`: the shear magnitude and angle;
- `jacobian_xy`: the area of a cell, in pixels²;
- `x_axis_cells`, `y_axis_cells`: the positions of the cell centres, in pixels.

### `convergence_map(axis_1, axis_2, shear1, shear2, jacobian, divx, divy)`

The convergence κ on the grid of the shear map. It uses the Kaiser & Squires (1993) inversion, written as a direct sum over the cells:

κ(θ) = −(1/π) Σ_θ′ [D1 g1(θ′) + D2 g2(θ′)] × (cell area),

where d = θ − θ′, D1 = (dx² − dy²)/|d|⁴ and D2 = 2 dx dy/|d|⁴. The cell itself is left out of the sum, and cells without data (g = 0) contribute nothing.

Pass the outputs of `shear`: `convergence_map(x_axis_cells, y_axis_cells, g1, g2, jacobian_xy, divx, divy)`.

Returns `kappa` (2d, divy × divx). κ is defined only up to a constant (the mass-sheet degeneracy). The example notebook sets cells outside the field to NaN, and for the figures and the mass it adds |min κ| so that the minimum of the map is 0.

---

## `inverse_variance_weights(e1, e2, snr, edges=None, min_per_bin=30)`

The weight of each galaxy in the mean of its cell, w = 1/σ². Here σ² is the variance of the ellipticity components of all the galaxies in the same catalogue-S/N bin. σ² includes both the intrinsic shapes and the measurement noise. Faint galaxies therefore count less, but a bright galaxy never counts more than its intrinsic shape scatter allows. The weight depends only on the S/N bin, never on the galaxy's own ellipticity.

| Argument | Meaning |
|---|---|
| `e1`, `e2` | calibrated ellipticities (NaN get weight 0) |
| `snr` | catalogue flux S/N |
| `edges` | S/N bin edges; default (4, 5, 7, 10, 20, 50, ∞), the bins of the built-in calibration |
| `min_per_bin` | a bin with fewer galaxies takes the variance of the nearest bin with enough |

Returns the 1d array of weights (0 for NaN values or S/N outside the bins).

---

## Calibration

The fitted ellipticities are biased estimators of the shear. The bias was measured on mock galaxies with a known applied shear, in bins of catalogue S/N. The mean fitted ellipticity responds to the true one as (1 + m) × true + c, so each ellipticity is corrected as

e_corrected = (e_raw − c) / (1 + m), using the m and c of the galaxy's S/N bin.

m and c describe the **mean** of a group of galaxies, not a single galaxy.

- **`CALIBRATIONS`**: a dict of built-in calibrations. `'F200W'` was measured for A2744 (UNCOVER), F200W binned to 0.04″/pixel, with the UNCOVER F200W PSF, for S/N > 4 (S/N bins with edges 4, 5, 7, 10, 20, 50 and a last bin above 50). The values depend on the band, PSF, pixel scale and fit settings: **use it only for similar data.** See `CALIBRATIONS['F200W']['description']` and the paper.
- **`calibrate_ellipticity(eps_raw, phi_raw, snr, calibration)`**: converts a raw fit (ε, φ) to calibrated (e1, e2). It works on single values or arrays, so saved fits can be recalibrated without refitting (`best_fit[0]`, `best_fit[2]`). Galaxies outside the S/N bins get NaN.
- **`get_calibration(calibration)`**: returns the table (columns `snr_lo, snr_hi, m, c1, c2`, one row per S/N bin) from a name or an array.
- **`load_calibration_table(path)`**: reads your own calibration from a comma-separated file with the columns `snr_lo, snr_hi, N_mock, m, m_err, m1, m2, c1, c2` (further columns are ignored, `#` lines are comments).

---

## `mass(convergence, mask, D_l, D_s, D_ls, x_min, x_max, y_min, y_max, divx, divy, pixel_in_DD)`

The projected mass in the selected cells:

M = Σ_crit × Σ_cells κ × (cell area), with Σ_crit = c²/(4πG) × D_s/(D_l D_ls).

If the map has negative values, |min κ| (over the non-NaN cells) is first added to every cell, so that the minimum of the map is 0.

| Argument | Meaning |
|---|---|
| `convergence` | the κ map (NaN allowed outside the field) |
| `mask` | the cells to sum over, e.g. the output of `np.where(...)` on the map |
| `D_l`, `D_s`, `D_ls` | angular-diameter distances observer to lens, observer to source, lens to source (Mpc, Python `float`) |
| `x_min, x_max, y_min, y_max` | the area covered by the map, in pixels (`0, image.shape[1], 0, image.shape[0]`; Python `int`) |
| `divx`, `divy` | the grid |
| `pixel_in_DD` | the pixel scale in degrees (`pixel_in_arcsec / 3600`) |

Returns `(mass, mass_uns)` in M☉. `mass_uns` is a fixed 15% of the mass. For an error from the data themselves, see the bootstrap in `examples/JEWELS_kappa_errors.ipynb`.

---

## `d_A_z(z)`, `d_A_z1z2(z1, z2)`

Angular-diameter distance to redshift `z`, and between redshifts `z1 < z2`, in Mpc (flat ΛCDM with the module cosmology).

## `Sersic_2D(grid_x, grid_y, params)`

The galaxy model of the fit: an elliptical Sérsic profile, normalised to its peak, truncated at 5 r_eff.

`params = (eps, a, phi, n, x0, y0)`:

| Parameter | Meaning |
|---|---|
| `eps` | 1 − b/a |
| `a` | the half-maximum radius along the major axis, in pixels (the effective radius is r_eff = a (b_n/ln 2)^n) |
| `phi` | the position angle |
| `n` | the Sérsic index |
| `x0`, `y0` | the centre |

The functional form follows astropy's `Sersic2D`. b_n uses the expansion of Ciotti & Bertin (1999) for n ≥ 0.36 and the polynomial of MacArthur et al. (2003) for n < 0.36. All six parameters must be Python `float` or `int`.

## class `PIEMD`

```python
PIEMD(grid_x, grid_y, center_x, center_y, eps, phi, sigma_v, r_core, D_l, D_s, D_ls, pixel_in_DD, pixels_in_x=1, pixels_in_y=1)
```

A parametric lens (pseudo-isothermal elliptical mass distribution, glafic manual, appendices B.6 and B.7). It is useful for making mock shear fields to test the pipeline.

**Arguments:**

- `grid_x`, `grid_y`, `center_x`, `center_y`: pixels;
- `eps` = 1 − b/a; `phi` in radians;
- `sigma_v`: the velocity dispersion, in km/s;
- `r_core`: the core radius, in Mpc;
- `D_l`, `D_s`, `D_ls`: distances, in Mpc;
- `pixel_in_DD`: the pixel scale, in degrees;
- `pixels_in_x`, `pixels_in_y`: image pixels per grid pixel, if the grid is coarser than the image.

`sigma_v`, `r_core` and the distances must be Python `float`.

**Methods:**

- `kappa()`, `gamma_1()`, `gamma_2()`, `gamma()`, `angle()`: the convergence, the shear components, its magnitude and its angle on the grid;
- `PIEMD_second_derivatives()`: returns ψ_xx, ψ_yy, ψ_xy. Subtracting two PIEMDs with different core radii gives a dPIE.

## Helpers of the shape fit

- **`windowed_centroid(img, x0, y0, a_cat, n_iter=4, min_radius=3.0, radius_factor=1.5)`**: the flux-weighted centroid of the positive pixels inside a circle of radius max(3, 1.5 a_cat) pixels, re-centred `n_iter` times. It is the starting centre of the fit.
- **`sky_level_and_rms(image, seg_map, x_gal, y_gal, half_box, window_half=None, min_pixels=None)`**: the sky level and noise (median and 1.4826 × MAD, 3σ-clipped) of the source-free pixels around a galaxy. It is used by `noise_mode='clean'`.

## Module settings

These constants set the bounds of the shape fit. The calibration was measured with the defaults: **if you change them, the built-in calibration no longer applies.**

| Constant | Default | Meaning |
|---|---|---|
| `EPS_BOUNDS` | (0.0, 0.95) | allowed range of ε |
| `CENTRE_HALFWIDTH_MIN_PIX` | 2.0 | the centre may move by ±max(this, `CENTRE_HALFWIDTH_A_FRACTION` × a_cat) pixels |
| `CENTRE_HALFWIDTH_A_FRACTION` | 0.5 | |
| `SIZE_MIN_PIX` | 0.15 | lower bound of the size a: max(this, `SIZE_MIN_FRACTION` × a_cat) |
| `SIZE_MIN_FRACTION` | 0.1 | |
| `NOISE_WINDOW_HALF_PIX`, `NOISE_MIN_SKY_PIXELS` | 40, 300 | sky window of `noise_mode='clean'` |
| `H0`, `Om0`, `Ode0` | 70, 0.3, 0.7 | cosmology |
