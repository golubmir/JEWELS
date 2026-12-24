"""JEWELS: JWST Weak-Lensing pipeline for galaxy clusters.

Shear maps, convergence (kappa) maps and masses of galaxy clusters from JWST images.

Each background galaxy is fitted with a PSF-convolved Sersic profile (non-linear least squares). The fitted ellipticities are corrected with a
calibration measured on mock galaxies with a known applied shear, averaged on a grid with inverse-variance weights, and inverted to a convergence
map with the Kaiser & Squires (1993) method.

Main pieces:
    light_sources(x, y, a, b, phi, cluster_image, seg_map)     the catalogue of a cluster
        .check_centres()                                       sanity check of the catalogue positions (run once for a new cluster)
        .size_filter()                                         keeps the galaxies with a measurable shape
        .deconvolver_LS(i, PSF, snr=..., calibration='F200W')  the shape fit of galaxy i  -> (i, e1, e2, seg_index, best_fit, cost)
        .shear(e1, e2, x, y, divx, divy, weights)              weighted average of the ellipticities on a grid
        .convergence_map(...)                                  Kaiser-Squires inversion on the same grid
    inverse_variance_weights(e1, e2, snr)                      the weights for .shear
    mass(...)                                                  projected mass from a convergence map
    calibrate_ellipticity(eps, phi, snr, calibration)          raw fit -> calibrated (e1, e2) (also used inside deconvolver_LS)
    CALIBRATIONS                                               built-in calibrations (see below)
    PIEMD                                                      a parametric lens model (convergence and shear), e.g. for tests on mock data
    d_A_z, d_A_z1z2                                            angular-diameter distances (flat LambdaCDM, H0 = 70, Om0 = 0.3)

Recipe: select the background galaxies (catalogue flags, redshift, S/N above the first S/N bin of the calibration) -> check_centres -> size_filter
-> deconvolver_LS(i, PSF, snr=S/N_i, calibration='F200W') for every galaxy -> inverse_variance_weights -> shear -> convergence_map -> mass.
See examples/JEWELS_example.ipynb for a complete run on Abell 2744, and docs/API.md for the full reference.

History: version 1 (R. Peled, MSc thesis) fitted the galaxies with MCMC (emcee). Version 2 fits them with least squares, with a free centre and
size bounds, adds the shear calibration and the inverse-variance weights, and is the version used in the accompanying paper (see the README).
"""
## Modules:
import numpy as np
from astropy.cosmology import LambdaCDM
from astropy.stats import SigmaClip
from photutils.background import Background2D, SExtractorBackground
from scipy.signal import fftconvolve
from scipy.optimize import least_squares

## Standard cosmology:
H0 = 70     # Hubble parameter; (km/s) / Mpc
Om0 = 0.3   # omega matter
Ode0 = 0.7  # omega lambda

## Shape-fit settings:
EPS_BOUNDS = (0.0, 0.95)           # allowed range of the fitted ellipticity eps = 1 - b/a
CENTRE_HALFWIDTH_MIN_PIX = 2.0     # the centre may move +-max(this, A_FRACTION * a) pixels around the catalogue-based position
CENTRE_HALFWIDTH_A_FRACTION = 0.5
SIZE_MIN_PIX = 0.15                # lower bound of the Sersic size a: max(SIZE_MIN_PIX, SIZE_MIN_FRACTION * catalogue a)
SIZE_MIN_FRACTION = 0.1


## ---------------------------------------------------------------------------------------------------------------------------------------
## Calibration of the fitted ellipticity
## ---------------------------------------------------------------------------------------------------------------------------------------
## Measured on mock galaxies with a known applied shear (see the accompanying paper):
## in each bin of catalogue flux S/N, the average fitted ellipticity of a group of galaxies responds to the true average as (1 + m) * true + c,
## so a fitted ellipticity is corrected as  e_corrected = (e_raw - c) / (1 + m).  m and c describe the AVERAGE of a group of galaxies.
## The values depend on the band, PSF, pixel scale and on the fit settings above: use a calibration only where it was measured.
CALIBRATIONS = {
    'F200W': {
        'description': "A2744 (UNCOVER), F200W binned to 0.04 arcsec/pixel, PSF f200w_psf.fits; 4000 mock galaxies per shear set (applied g = 0.1), "
                       "sizes and Sersic indices copied from real fits; S/N = catalogue flux S/N (f_f200w / e_f200w); valid for S/N > 4.",
        'snr_lo': [4, 5, 7, 10, 20, 50],
        'snr_hi': [5, 7, 10, 20, 50, np.inf],
        'm':      [-0.25111, -0.34981, -0.29952, -0.21596, -0.17173, -0.12209],
        'm_err':  [0.10012, 0.076642, 0.059692, 0.024481, 0.014987, 0.013596],
        'c1':     [-0.0073861, -0.018581, 0.0086698, -0.0044037, 0.0017939, 0.00094693],
        'c2':     [-0.010253, 0.012206, -0.0069974, 0.001186, -0.00045021, -0.00077152],
    },
}
_WARNED_UNCALIBRATED = False


def get_calibration(calibration):
    """Calibration table (array with the columns snr_lo, snr_hi, m, c1, c2; one row per S/N bin) from a name in CALIBRATIONS (e.g. 'F200W') or from
    an array of that shape (e.g. from load_calibration_table)."""
    if isinstance(calibration, str):
        if calibration not in CALIBRATIONS:
            raise ValueError(f"unknown calibration '{calibration}'; available: {list(CALIBRATIONS)}")
        d = CALIBRATIONS[calibration]
        return np.column_stack([d['snr_lo'], d['snr_hi'], d['m'], d['c1'], d['c2']]).astype(float)
    table = np.asarray(calibration, float)
    if table.ndim != 2 or table.shape[1] != 5:
        raise ValueError("a calibration must be a name or an array with the columns snr_lo, snr_hi, m, c1, c2.")
    return table


def load_calibration_table(path):
    """Reads a calibration table from a comma-separated text file into the array format of get_calibration.

    The file has one row per S/N bin and the columns snr_lo, snr_hi, N_mock, m, m_err, m1, m2, c1, c2 (further columns are ignored);
    lines starting with '#' are comments. Columns 0, 1, 3, 7 and 8 (snr_lo, snr_hi, m, c1, c2) are used.
    """
    T = np.loadtxt(path, delimiter=',')
    return np.column_stack([T[:, 0], T[:, 1], T[:, 3], T[:, 7], T[:, 8]])


def calibrate_ellipticity(eps_raw, phi_raw, snr, calibration):
    """Raw fitted eps and angle phi -> ellipticity components (e1, e2), e = (a - b)/(a + b), corrected with the calibration of the galaxy's S/N bin:
    e_corrected = (e_raw - c) / (1 + m).

    Args:
    eps_raw, phi_raw (float or ndarray): fitted eps = 1 - b/a and angle [rad] (best_fit[0], best_fit[2]).
    snr (float or ndarray): catalogue flux S/N of the galaxy, in the band of the image.
    calibration (str, array or None): a name in CALIBRATIONS ('F200W'), a table array, or None (no correction, raw e1, e2 and a warning).

    Returns:
    (e1, e2); NaN for galaxies with S/N outside the bins of the calibration (below its S/N cut).
    Works on single values or on arrays (e.g. raw eps and phi saved from earlier fits: no refit is needed).
    """
    global _WARNED_UNCALIBRATED
    eps_raw, phi_raw = np.asarray(eps_raw, float), np.asarray(phi_raw, float)
    e = eps_raw / (2 - eps_raw)
    e1, e2 = e * np.cos(2 * phi_raw), e * np.sin(2 * phi_raw)
    if calibration is None:
        if not _WARNED_UNCALIBRATED:
            import warnings
            warnings.warn("no calibration given: e1, e2 are the RAW fitted values. Pass snr=... and calibration='F200W' to get calibrated values.")
            _WARNED_UNCALIBRATED = True
        return (e1.item(), e2.item()) if e1.ndim == 0 else (e1, e2)
    if snr is None:
        raise ValueError("snr (the galaxy's catalogue flux S/N) is needed together with a calibration.")
    lo, hi, m, c1, c2 = get_calibration(calibration).T
    snr = np.asarray(snr, float)
    i = np.searchsorted(lo, snr, side='right') - 1
    ic = np.clip(i, 0, len(lo) - 1)
    inside = (i >= 0) & np.isfinite(snr) & (snr < hi[ic])
    e1c = np.where(inside, (e1 - c1[ic]) / (1 + m[ic]), np.nan)
    e2c = np.where(inside, (e2 - c2[ic]) / (1 + m[ic]), np.nan)
    return (e1c.item(), e2c.item()) if e1c.ndim == 0 else (e1c, e2c)


def inverse_variance_weights(e1, e2, snr, edges=None, min_per_bin=30):
    """Weights for the shear grid (last argument of light_sources.shear): w = 1 / sigma^2, where sigma^2 is the variance of the ellipticity
    components of the galaxies in the same catalogue-S/N bin. It contains the galaxies' own random shapes and the measurement noise, so a faint
    galaxy counts less, and a bright one is not given more weight than its intrinsic shape scatter allows (unlike a weight proportional to S/N).
    The weight depends only on the S/N bin, never on the galaxy's own measured ellipticity.

    Args:
    e1, e2 (1d ndarrays): ellipticity components (the calibrated ones; NaN are given weight 0).
    snr (1d ndarray): catalogue flux S/N of each galaxy (in the band of the image).
    edges (sequence or None): S/N bin edges. Default: (4, 5, 7, 10, 20, 50, inf), the bins of the built-in calibration.
    min_per_bin (int): a bin with fewer galaxies takes the variance of the nearest bin that has enough.

    Returns:
    w (1d ndarray): the weights (same length as e1); 0 for galaxies with NaN values or with S/N outside the bins.
    """
    e1, e2, snr = (np.asarray(a, float) for a in (e1, e2, snr))
    edges = np.array([4, 5, 7, 10, 20, 50, np.inf], float) if edges is None else np.asarray(edges, float)
    nbins = len(edges) - 1
    which = np.searchsorted(edges, snr, side='right') - 1
    ok = np.isfinite(e1) & np.isfinite(e2) & np.isfinite(snr) & (which >= 0) & (which < nbins)
    var = np.full(nbins, np.nan)
    for b in range(nbins):
        sel = ok & (which == b)
        if sel.sum() >= min_per_bin:
            var[b] = 0.5 * (np.var(e1[sel]) + np.var(e2[sel]))
    good = np.where(np.isfinite(var))[0]
    if len(good) == 0:
        raise ValueError("no S/N bin has at least min_per_bin galaxies.")
    for b in np.where(~np.isfinite(var))[0]:
        var[b] = var[good[np.argmin(np.abs(good - b))]]
    w = np.zeros(len(e1))
    w[ok] = 1.0 / var[which[ok]]
    return w


## ---------------------------------------------------------------------------------------------------------------------------------------
## Centre of the fit
## ---------------------------------------------------------------------------------------------------------------------------------------
def windowed_centroid(img, x0, y0, a_cat, n_iter=4, min_radius=3.0, radius_factor=1.5):
    """Flux-weighted centroid of the positive pixels inside a circular window.

    Args:
    img (2d ndarray): the cutout as given to the fit (other sources already zeroed, noise included).
    x0, y0 (float): window starting centre (cutout indices), normally the model centre ``x_0, y_0``.
    a_cat (float): catalogue semi-major axis in pixels; the window radius is max(min_radius, radius_factor * a_cat).
    n_iter (int): number of re-centring iterations.

    Returns:
    (cx, cy): centroid in cutout indices. Falls back to (x0, y0) if there is no positive flux in the window.
    """
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    radius = max(min_radius, radius_factor * a_cat)
    cx, cy = float(x0), float(y0)
    pos = np.clip(img, 0, None)
    for _ in range(n_iter):
        w = pos * (((xx - cx) ** 2 + (yy - cy) ** 2) <= radius ** 2)
        total = w.sum()
        if not np.isfinite(total) or total <= 0:
            break
        cx, cy = (w * xx).sum() / total, (w * yy).sum() / total
    return cx, cy


## Noise estimation for noise_mode='clean' (see deconvolver_LS):
NOISE_WINDOW_HALF_PIX = 40         # sky window half-size [px] around the galaxy (the cutout itself if it is larger)
NOISE_MIN_SKY_PIXELS = 300         # minimum number of source-free pixels; the window is doubled (up to 3 times) if fewer are found


def sky_level_and_rms(image, seg_map, x_gal, y_gal, half_box, window_half=None, min_pixels=None):
    """Sky level and pixel noise measured on the source-free pixels (segmentation map == 0) in a window around a galaxy.

    Args:
    image (2d ndarray): the science image.
    seg_map (2d ndarray): the segmentation map (0 = no detected source).
    x_gal, y_gal (int): the galaxy's pixel position.
    half_box (int): half-size of the galaxy's cutout; the window is never smaller than the cutout.
    window_half (int): window half-size in pixels. Default NOISE_WINDOW_HALF_PIX.
    min_pixels (int): minimum number of usable pixels. Default NOISE_MIN_SKY_PIXELS.

    Returns:
    (sky_level, rms) as floats (median and 1.4826 * MAD of the 3-sigma clipped sky pixels), or None if not enough
    source-free pixels were found even after enlarging the window.

    *Pixels that are NaN or exactly 0 (outside the mosaic coverage) are ignored.
    """
    window_half = NOISE_WINDOW_HALF_PIX if window_half is None else window_half
    min_pixels = NOISE_MIN_SKY_PIXELS if min_pixels is None else min_pixels
    ny, nx = image.shape
    h = max(int(window_half), int(half_box))
    sky = np.array([])
    for _ in range(4):
        x0, x1 = max(0, x_gal - h), min(nx, x_gal + h + 1)
        y0, y1 = max(0, y_gal - h), min(ny, y_gal + h + 1)
        pix = np.asarray(image[y0:y1, x0:x1], dtype=float)
        sky = pix[(seg_map[y0:y1, x0:x1] == 0) & np.isfinite(pix) & (pix != 0)]
        if sky.size >= min_pixels:
            break
        h *= 2
    if sky.size < min_pixels:
        return None
    for _ in range(3):
        med = np.median(sky)
        rms = 1.4826 * np.median(np.abs(sky - med))
        if not rms > 0:
            return None
        sky = sky[np.abs(sky - med) < 3 * rms]
    return float(np.median(sky)), float(1.4826 * np.median(np.abs(sky - np.median(sky))))


def d_A_z(z):  # distance function to a source at redshift z.
    return LambdaCDM(H0, Om0, Ode0).angular_diameter_distance(z).value  # Mpc


def d_A_z1z2(z1, z2):  # distance function between sources at redshifts z1, z2.
    return LambdaCDM(H0, Om0, Ode0).angular_diameter_distance_z1z2(z1, z2).value  # Mpc


def Sersic_2D(grid_x, grid_y, params):
    
    
    """A galaxy model: an elliptical Sersic profile, I(r) ~ exp{-b_n [(r / r_eff)^(1/n) - 1]}, normalised to its peak.
    
    The functional form and the elliptical radius follow astropy's Sersic2D
    (https://docs.astropy.org/en/stable/api/astropy.modeling.functional_models.Sersic2D.html):
    r^2 = A^2 + (B / (1 - eps))^2, with A, B the coordinates along the major and minor axes (rotated by phi around x0, y0).
    Differences from astropy:
      - b_n (defined such that r_eff encloses half of the light) is not solved numerically but approximated with the asymptotic
        expansion of Ciotti & Bertin (1999, A&A 352, 447, Eq. 18) for n >= 0.36, and the polynomial of MacArthur, Courteau &
        Holtzman (2003, ApJ 582, 689, Eq. A2) for n < 0.36; both are accurate to better than 1e-3.
      - the size parameter is a, the radius along the major axis at which the intensity is half of its central value;
        the effective radius follows from it, r_eff = a * (b_n / ln 2)^n (along the major axis).
      - the profile is truncated at r = 5 r_eff.
      - the model is normalised to its peak (no amplitude parameter).
    
    Args:
    grid_x, grid_y (2d ndarrays): the pixel coordinates on which the model is evaluated.
    params (sequence of 6): eps, a, phi, sers_ind, x0, y0:
        eps (int or float; range [0, 1)): eps = 1 - b/a, where a and b are the semi-major and semi-minor axes of the ellipse.
        a (int or float; a > 0): the half-maximum radius along the major axis, in pixels (not the effective radius).
        phi (int or float; range [-pi/2, pi/2]): the position angle of the major axis, in radians, counterclockwise from the x axis.
        sers_ind (int or float; > 0): the Sersic index (deconvolver_LS fits 0.4 < n < 6).
        x0, y0 (int or float): the centre of the ellipse, in pixels.
    
    Returns:    
    Sersic model (2d ndarray), normalised to its maximum.
    
    """

    
    eps, a, phi, sers_ind, x0, y0 = params

    
    if not isinstance(eps, (float, int)):
        raise TypeError("eps must be a float or an integer.")

    if not isinstance(a, (float, int)):
        raise TypeError("a must be a float or an integer.")

    if not isinstance(phi, (float, int)):
        raise TypeError("The inclination angle must be a float or an integer.")

    if not isinstance(sers_ind, (float, int)):
        raise TypeError("The Sersic index must be a float or an integer.")

    if not isinstance(x0, (float, int)):
        raise TypeError("x0 must be a float or an integer.")
        
    if not isinstance(y0, (float, int)):
        raise TypeError("y0 must be a float or an integer.")
        
        
    A = (grid_x - x0) * np.cos(phi) + (grid_y - y0) * np.sin(phi)
    B = -(grid_x - x0) * np.sin(phi) + (grid_y - y0) * np.cos(phi)
    r = np.sqrt(A**2 + (B/(1 - eps))**2)
    n = sers_ind
    
    if n < 0.36:
        bn = 0.01945 - 0.8902*n + 10.95 * n**2 - 19.67 * n**3 + 13.43 * n**4
    else:
        bn = 2*n - 1/3 + 4/(405 * n) + 46/(25515 * n**2) + 131/(1148175 * n**3) - 2194697/(30690717750 * n**4)
    
    r_eff = a * (bn / np.log(2))**n  # assumes r with eps=0
    func = np.exp(-bn * ((r / r_eff)**(1/n) - 1)) * np.heaviside(5 * r_eff - r, 1)
    
    return func / np.max(func)





class PIEMD:
    
    
    """A galaxy cluster parametric model (from "glafic (2022)" appendix B.6 & B.7)
    
    *In the following, FOV = Field Of View, that is, the galaxy cluster image that you try to fit this model to. If you are not using the model for 
     fitting, you can stay with the defaults.
    
    Args:
    grid_x (int or 1d/2d ndarray): the x coordinates on which the model is computed, in pixels.
    grid_y (int or 1d/2d ndarray): the y coordinates on which the model is computed, in pixels (same shape as grid_x).
    center_x (int or float): the x coordinate of the PIEMD ellipse center, in pixels.
    center_y (int or float): the y coordinate of the PIEMD ellipse center, in pixels.
    eps (int or float; range [0, 1]): eps = 1 - b/a, where a and b are the semi-major and semi-minor axes of the PIEMD ellipse, respectively.
    phi (int or float; range [-pi/2, pi/2]): the inclination angle of the PIEMD ellipse, in radians.
    sigma_v (float; sigma_v > 0): the velocity dispersion of the galaxies in the modeled galaxy cluster, in km/sec (must be a float, e.g. 800.0).
    r_core (float; r_core > 0): the core radius of the PIEMD ellipse, in Mpc (must be a float).
    D_l (float; D_l > 0): the angular-diameter distance from the observer to the lens, in Mpc (e.g. float(d_A_z(z_l))).
    D_s (float; D_s > 0): the angular-diameter distance from the observer to the source, in Mpc.
    D_ls (float; D_ls > 0): the angular-diameter distance from the lens to the source, in Mpc.
    pixel_in_DD (int or float; pixel_in_DD > 0): the FOV resolution, i.e., how many decimal degrees does one pixel represent
                                                 (pixel scale in arcsec / 3600). Required: it must match the image (e.g. 0.04/3600 for 0.04"/pixel).
    pixels_in_x (int or float; pixels_in_x > 0): for cases the grid you use has a lower resolution than the FOV. It sets the number of FOV pixels that fit 
                                               into a grid pixel, in the x direction. The default is 1 (i.e., the same resolution).
    pixels_in_y (int or float; pixels_in_y > 0): for cases the grid you use has a lower resolution than the FOV. It sets the number of FOV pixels that fit 
                                               into a grid pixel, in the y direction. The default is 1 (i.e., the same resolution).
                                               
    """
    
    
    c_cm = 29979245800  # cm / s
    pc = 3.08567758128 * 10**18  # cm
    c = c_cm / 10**5  # km / s


    __slots__ = ('grid_x', 'grid_y', 'center_x', 'center_y', 'eps', 'phi', 'sigma_v', 'r_core',
                 'D_l', 'D_s', 'D_ls', 'pixel_in_DD', 'pixels_in_x', 'pixels_in_y')

    
    def __init__(self, grid_x, grid_y, center_x, center_y, eps, phi, sigma_v, r_core,
                 D_l, D_s, D_ls, pixel_in_DD, pixels_in_x=1, pixels_in_y=1):
        
        
        if isinstance(grid_x, (int, np.ndarray)) and isinstance(grid_y, (int, np.ndarray)):
            if grid_x.shape == grid_y.shape:
                if len(grid_x.shape) == 1 or len(grid_x.shape) == 2:               
                            self.grid_x = grid_x  # pixels
                            self.grid_y = grid_y  # pixels
                else:
                    raise TypeError("grid_x and grid_y must be 0, 1 or 2 dimensional.")
            else:
                raise TypeError("grid_x and grid_y must have the same shape.")
        else:
            raise ValueError("grid_x and grid_y must be integers or ndarrays.")
            
            
        if isinstance(center_x, (float, int)):
            self.center_x = center_x  # pixels
        else:
            raise TypeError("center_x must be a float or an integer.")
            
            
        if isinstance(center_y, (float, int)):
            self.center_y = center_y  # pixels
        else:
            raise TypeError("center_y must be a float or an integer.")
            
            
        if isinstance(eps, (float, int)):
            if eps >= 0 and eps <= 1:
                self.eps = eps
            else:
                raise ValueError("eps must be within the range [0, 1].")
        else:
            raise TypeError("eps must be a float or an integer.")
            
            
        if isinstance(phi, (float, int)):
            if phi >= - np.pi / 2 and phi <= np.pi / 2:
                self.phi = phi  # radians
            else:
                raise ValueError("The inclination angle must be within the range [-pi/2, pi/2].")
        else:
            raise TypeError("The inclination angle must be a float or an integer.")
            
            
        if isinstance(sigma_v, float):
            if sigma_v > 0:
                self.sigma_v = sigma_v  # km/sec
            else:
                raise ValueError("The velocity dispersion must be positive.")
        else:
            raise TypeError("The velocity dispersion must be a float.")
            
            
        if isinstance(r_core, float):
            if r_core > 0:
                self.r_core = r_core  # Mpc
            else:
                raise ValueError("The core radius must be positive.")
        else:
            raise TypeError("The core radius must be a float.")
            
            
        if isinstance(D_l, float):
            if D_l > 0:
                self.D_l = D_l  # Mpc
            else:
                raise ValueError("D_l must be positive.")
        else:
            raise TypeError("D_l must be a float.")
            
            
        if isinstance(D_s, float):
            if D_s > 0:
                self.D_s = D_s  # Mpc
            else:
                raise ValueError("D_s must be positive.")
        else:
            raise TypeError("D_s must be a float.")
            
            
        if isinstance(D_ls, float):
            if D_ls > 0:
                self.D_ls = D_ls  # Mpc
            else:
                raise ValueError("D_ls must be positive.")
        else:
            raise TypeError("D_ls must be a float.")
            
            
        if isinstance(pixel_in_DD, (float, int)):
            if pixel_in_DD > 0:
                self.pixel_in_DD = pixel_in_DD
            else:
                raise ValueError("pixel_in_DD must be positive.")
        else:
            raise TypeError("pixel_in_DD must be a float or an integer.")
            
        
        if isinstance(pixels_in_x, (float, int)):
            if pixels_in_x > 0:
                self.pixels_in_x = pixels_in_x
            else:
                raise ValueError("pixels_in_x must be positive.")
        else:
            raise TypeError("pixels_in_x must be a float or an integer.")
            
            
        if isinstance(pixels_in_y, (float, int)):
            if pixels_in_y > 0:
                self.pixels_in_y = pixels_in_y
            else:
                raise ValueError("pixels_in_y must be positive.")
        else:
            raise TypeError("pixels_in_y must be a float or an integer.")

        
    def PIEMD_second_derivatives(self): 
                
            
        delta_x = self.grid_x - self.center_x  # grid cells
        delta_y = self.grid_y - self.center_y  # grid cells

        x = delta_x * self.pixels_in_x * self.pixel_in_DD * (np.pi / 180) * self.D_l * 10**6 * self.pc  # cm
        y = delta_y * self.pixels_in_y * self.pixel_in_DD * (np.pi / 180) * self.D_l * 10**6 * self.pc  # cm
        # it's D_l because the images are in the lens plane
        
        
        ## working in the rotated frame:
        x_tilde = x * np.cos(self.phi) - y * np.sin(self.phi)
        y_tilde = x * np.sin(self.phi) + y * np.cos(self.phi)
        q = 1 - self.eps

        if q == 0 or q < 0:
            b_PIEMD = 0
            s = 0
        else:
            b_PIEMD = 4 * np.pi * (self.sigma_v / self.c)**2 * (self.D_ls / self.D_s) / np.sqrt(q) * self.D_l * 10**6 * self.pc  # cm
            s = self.r_core / np.sqrt(q) * 10**6 * self.pc  # cm
        zeta = np.sqrt(q**2 * (s**2 + x_tilde**2) + y_tilde**2)  # cm

        factor = b_PIEMD * q / zeta
        denominator = (1 + q**2) * s**2 + 2 * zeta * s + x_tilde**2 + y_tilde**2
        psi_xx_tilde = factor / denominator * (q**2 * s**2 + y_tilde**2 + s * zeta)
        psi_yy_tilde = factor / denominator * (s**2 + x_tilde**2 + s * zeta)
        psi_xy_tilde = - factor / denominator * x_tilde * y_tilde
    
    
        ## transforming from the rotated frame back to the unrotated frame: 
        psi_xx = psi_xx_tilde * np.cos(self.phi)**2 + 2 * psi_xy_tilde * np.sin(self.phi) * np.cos(self.phi) \
                 + psi_yy_tilde * np.sin(self.phi)**2
        psi_yy = psi_xx_tilde * np.sin(self.phi)**2 - 2 * psi_xy_tilde * np.sin(self.phi) * np.cos(self.phi) \
                 + psi_yy_tilde * np.cos(self.phi)**2
        psi_xy = (psi_yy_tilde - psi_xx_tilde) * np.sin(self.phi) * np.cos(self.phi) \
                 + psi_xy_tilde * (np.cos(self.phi)**2 - np.sin(self.phi)**2)

        
        return psi_xx, psi_yy, psi_xy  

    
    def kappa(self):  # the convergence
        psi_xx, psi_yy, psi_xy = self.PIEMD_second_derivatives()
        return 0.5 * (psi_xx + psi_yy)  
    
    
    def gamma_1(self):  # the shear's 1st component
        psi_xx, psi_yy, psi_xy = self.PIEMD_second_derivatives()
        return 0.5 * (psi_xx - psi_yy)  
    
    
    def gamma_2(self):  # the shear's 2nd component
        psi_xx, psi_yy, psi_xy = self.PIEMD_second_derivatives()
        return psi_xy 
    
    
    def gamma(self):  # shear's magnitude
        gamma_1 = self.gamma_1()
        gamma_2 = self.gamma_2()
        return np.sqrt(gamma_1**2 + gamma_2**2)  
      
        
    def angle(self):  # shear's inclination angle
        gamma_1 = self.gamma_1()
        gamma_2 = self.gamma_2()
        return 0.5 * np.arctan2(gamma_2, gamma_1)


class light_sources:
    
    
    """A class for the catalog of a galaxy cluster (the galaxies whose shapes are measured).

    Args:
    x (1d ndarray): the x coordinates of the catalog galaxies, in pixels of cluster_image (0- or 1-based; see check_centres).
    y (1d ndarray): the y coordinates of the catalog galaxies, in pixels of cluster_image.
    a (1d ndarray): the semi-major axis of the catalog galaxies, in pixels (e.g. SExtractor's A_IMAGE).
    b (1d ndarray): the semi-minor axis of the catalog galaxies, in pixels.
    phi (1d ndarray): the position angle of the catalog galaxies, in radians (convert from degrees if needed).

    *All the above arrays must have the same length. a, b and phi are only used as the starting point of the fit, and a sets the cutout size.

    cluster_image (2d ndarray): the image (field of view, FOV) on which the shapes are measured; pixels outside the coverage must be 0.
    seg_map (2d ndarray): the segmentation map of the same image (0 = sky, otherwise the ID of the source).

    *cluster_image.shape == seg_map.shape (the catalog, the image and the segmentation map must be on the same pixel grid).

    """
    

    __slots__ = ('x', 'y', 'a', 'b', 'phi', 'cluster_image', 'seg_map')

    
    def __init__(self, x, y, a, b, phi, cluster_image, seg_map):
        
        
        if isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and isinstance(a, np.ndarray) and isinstance(b, np.ndarray) \
        and isinstance(phi, np.ndarray):
            if x.shape == y.shape == a.shape == b.shape == phi.shape:
                if len(x.shape) == 1:                
                            self.x = x  # pixels
                            self.y = y  # pixels
                            self.a = a  # pixels
                            self.b = b  # pixels
                            self.phi = phi  # radians
                else:
                    raise TypeError("x, y, a, b, phi be 1 dimensional.")
            else:
                raise TypeError("x, y, a, b, phi must must have the same shape.")
        else:
            raise ValueError("x, y, a, b, phi must be ndarrays.")
    
    
        if isinstance(cluster_image, np.ndarray) and isinstance(seg_map, np.ndarray):
            if cluster_image.shape == seg_map.shape:
                if len(cluster_image.shape) == 2:                
                            self.cluster_image = cluster_image
                            self.seg_map = seg_map
                else:
                    raise TypeError("cluster_image and seg_map must be 2 dimensional.")
            else:
                raise TypeError("cluster_image and seg_map must have the same shape.")
        else:
            raise ValueError("cluster_image and seg_map be ndarrays.")
                     
         
    def size_filter(self, size=20):
        
        
        """Keeps the galaxies that are large enough to have a measurable shape: those whose own segment (in the segmentation map) has more than
        `size` pixels inside the fit cutout (a square of half-width round(3 a) pixels around the catalogue position).

        Args:
        size (int, size > 0): minimum number of segment pixels (galaxies with <= size pixels are removed). Default is 20.

        Returns:
        ind_size (1d ndarray): the indices (into x, y, a, b, phi) of the galaxies that pass.

        """
        
        
        if not isinstance(size, int):
            raise TypeError("size must be an integer.")
            
        if not size > 0:
            raise ValueError("size must be positive.")

            
        ind_size = np.zeros(1)

        for ID_ind in range(len(self.x)):
            half_box = np.round(3 * self.a[ID_ind]).astype(int)  # pixels
            x_gal = self.x[ID_ind].astype(int)  # pixels
            y_gal = self.y[ID_ind].astype(int)  # pixels
            ind_gal = self.seg_map[y_gal, x_gal]

            min_x = x_gal - half_box  # pixels
            max_x = x_gal + 1 + half_box  # pixels
            min_y = y_gal - half_box  # pixels
            max_y = y_gal + 1 + half_box  # pixels

            galaxy_map = self.seg_map[min_y:max_y, min_x:max_x]

            if np.where(galaxy_map == ind_gal)[0].size > size:
                ind_size = np.append(ind_size, ID_ind)
            else:
                continue

        ind_size = ind_size[1:].astype(int)
        
        
        return ind_size


    def check_centres(self, n_gal=500, seed=0, min_seg_pixels=20, verbose=True):
        
        
        """A sanity check of the catalogue positions, to run once on a new cluster before fitting.
        For random galaxies it measures where the light of the galaxy's own segment sits in the cutout, relative to the model centre the fit
        uses, x_0 = x - min_x - 1. A 1-based catalogue (e.g. SExtractor) gives an offset of about 0 px, a 0-based one (e.g. UNCOVER) about +1 px in
        both axes. The fit works in both cases (absolute centre bound, start at the centroid); a different offset means the catalogue and the image
        do not match (axes swapped, cropped image, wrong segmentation map).
        
        Args:
        n_gal (int): number of random galaxies (500 is plenty).
        seed (int): random seed.
        min_seg_pixels (int): galaxies with a smaller own segment are skipped.
        verbose (bool): print the report.
        
        Returns:
        dict with the median offsets dx, dy [px], their robust scatter, the fraction of galaxies whose centroid lies outside the centre bound of the
        fit, the number of galaxies used, a plain-text verdict and a list of warnings.
        
        """
        
        
        ny_im, nx_im = self.cluster_image.shape
        dx, dy, half = [], [], []
        for i in np.random.default_rng(seed).permutation(len(self.x)):
            if len(dx) >= n_gal:
                break
            a = self.a[i]
            if not (np.isfinite(self.x[i]) and np.isfinite(self.y[i]) and np.isfinite(a) and a > 0):
                continue
            half_box = int(np.round(3 * a))
            x_gal, y_gal = int(self.x[i]), int(self.y[i])
            min_x, max_x = x_gal - half_box, x_gal + 1 + half_box
            min_y, max_y = y_gal - half_box, y_gal + 1 + half_box
            if min_x < 0 or min_y < 0 or max_x > nx_im or max_y > ny_im:
                continue
            ind_gal = self.seg_map[y_gal, x_gal]
            if ind_gal == 0:
                continue
            seg_cut = self.seg_map[min_y:max_y, min_x:max_x]
            gal = self.cluster_image[min_y:max_y, min_x:max_x].astype(float)
            own = seg_cut == ind_gal
            if own.sum() < min_seg_pixels:
                continue
            sky = gal[seg_cut == 0]                                  # sky level: 3-sigma clipped median of the source-free pixels
            if sky.size < 10:
                sky = gal.ravel()
            for _ in range(3):
                med = np.median(sky)
                rms = 1.4826 * np.median(np.abs(sky - med))
                if rms <= 0:
                    break
                sky = sky[np.abs(sky - med) < 3 * rms]
                if sky.size < 10:
                    break
            w = np.clip(gal[own] - np.median(sky), 0, None)
            if w.sum() <= 0:
                continue
            yy, xx = np.nonzero(own)
            dx.append((w * xx).sum() / w.sum() - (self.x[i] - min_x - 1))      # centroid - x_0
            dy.append((w * yy).sum() / w.sum() - (self.y[i] - min_y - 1))
            half.append(max(CENTRE_HALFWIDTH_MIN_PIX, CENTRE_HALFWIDTH_A_FRACTION * a))
        if len(dx) < 20:
            raise RuntimeError(f"only {len(dx)} usable galaxies found; check the inputs (coordinates, segmentation map).")
        dx, dy, half = np.array(dx), np.array(dy), np.array(half)
        mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
        mx, my = float(np.median(dx)), float(np.median(dy))
        frac_out = float(np.mean((np.abs(dx) > half) | (np.abs(dy) > half)))
        if max(mad(dx), mad(dy)) > 1.0 or frac_out > 0.5:
            verdict = ("UNUSUAL: the offsets are not a clean shift (large scatter, most galaxies far from the model centre). Check the x/y order, "
                       "that the catalogue matches this image and segmentation map, and any cropping of the image.")
        elif max(abs(mx), abs(my)) < 0.35:
            verdict = "offset ~ 0 px: the catalogue positions look 1-based (e.g. SExtractor)."
        elif abs(mx - 1) < 0.35 and abs(my - 1) < 0.35:
            verdict = "offset ~ +1 px in both axes: the catalogue positions look 0-based (e.g. UNCOVER). The fit handles this."
        else:
            verdict = (f"UNUSUAL offset ({mx:+.2f}, {my:+.2f}) px: check the catalogue's coordinate convention, the x/y order, that the catalogue "
                       "matches this image and segmentation map, and any cropping of the image.")
        warnings_ = []
        if max(mad(dx), mad(dy)) > 0.6:
            warnings_.append(f"wide scatter of the offsets (robust sigma {mad(dx):.2f}, {mad(dy):.2f} px): the positions are noisy.")
        if frac_out > 0.03:
            warnings_.append(f"{frac_out:.1%} of the galaxies have their light centroid outside the centre bound of the fit: their fitted centre "
                             "would be pinned at the bound (CENTRE_HALFWIDTH_MIN_PIX, CENTRE_HALFWIDTH_A_FRACTION).")
        res = dict(n_used=len(dx), dx_median=mx, dy_median=my, dx_robust_sigma=float(mad(dx)), dy_robust_sigma=float(mad(dy)),
                   fraction_outside_centre_bound=frac_out, verdict=verdict, warnings=warnings_)
        if verbose:
            print(f"Centre check on {len(dx)} galaxies (offset = light centroid - x_0, x_0 = x - min_x - 1):")
            print(f"  dx = {mx:+.2f} px, dy = {my:+.2f} px (robust scatter {mad(dx):.2f}, {mad(dy):.2f}); "
                  f"{frac_out:.1%} outside the centre bound of the fit")
            print("  VERDICT:", verdict)
            for msg in warnings_:
                print("  WARNING:", msg)
        return res
    
    
    def deconvolver_LS(self, ID_ind, PSF, snr=None, calibration=None, noise_mode='synthetic'):
        
        
        """A method that fits a PSF-convolved Sersic profile to a galaxy (least squares) and returns its ellipticity.
        Can be parallelized. It assumes a Sersic profile for the intrinsic galaxy.
        
        Args:
        ID_ind (int): the galaxy's index to be fitted.
        PSF (2d ndarray): the aperture's PSF. Must be normlized such that np.allclose(np.sum(PSF), 1, 1e-1, 1e-1).
        snr (float or None): the galaxy's catalogue flux S/N in the band of the image (needed for the calibration).
        calibration (str, array or None): the calibration of the ellipticity, e.g. 'F200W' (see CALIBRATIONS). With snr, the returned e1, e2 are corrected
            per S/N bin: e_corrected = (e_raw - c) / (1 + m). Galaxies with S/N below the first bin of the calibration get e1 = e2 = NaN.
            With None the RAW fitted values are returned (and a warning is given once). The raw eps and phi are always in best_fit[0] and best_fit[2].
        noise_mode (str): 'synthetic' (default: pixels outside the galaxy's segment are set to 0 and random noise, with the level measured on the
            cutout, is added to the whole cutout) or 'clean' (experimental: real pixels, sky subtracted, nothing random added; pixels of other sources are
            excluded; sky and noise measured on source-free pixels in a window of +-NOISE_WINDOW_HALF_PIX; the result is deterministic).
        
        *Below, ellipticity is e = (a - b)/(a + b) that is need for WL; not to be confused with eps = 1 - b/a.
        
        Returns:
        ID_ind (int): the galaxy's index.
        e1 (float): first ellipticity component, e*cos(2*phi), where phi is the inclination angle (calibrated, see above).
        e2 (float): second ellipticity component, e*sin(2*phi).
        ind_gal (int): the galaxy's segmentation map index (as it might not be the same as ID_ind).
        best_fit (1d ndarray): the fitted (eps, a, phi, n, x0, y0), raw (uncalibrated).
        cost (float): half of the sum of the squared residuals.
        
        """
        
        
        if not isinstance(ID_ind, int):
            raise TypeError("ID_ind must be an integer.")
        
        if not len(PSF.shape) == 2:
            raise TypeError("PSF must be 2 dimensional.")
            
        if not isinstance(PSF, np.ndarray):
            raise TypeError("PSF must be an ndarray.")
        
        if not np.allclose(np.sum(PSF), 1, 1e-1, 1e-1):
            raise ValueError("PSF must be normalised such that np.allclose(np.sum(PSF), 1, 1e-1, 1e-1)")            
            
        if noise_mode not in ('synthetic', 'clean'):
            raise ValueError("noise_mode must be 'synthetic' or 'clean'.")
            
        
        ## galaxy borders (the 'xy' of the graph are opposite to the 'ij' of the matrix):
        half_box = np.round(3 * self.a[ID_ind]).astype(int)  # pixels
        x_gal = self.x[ID_ind].astype(int)  # pixels
        y_gal = self.y[ID_ind].astype(int)  # pixels
        ind_gal = self.seg_map[y_gal, x_gal]

        min_x = x_gal - half_box  # pixels
        max_x = x_gal + 1 + half_box  # pixels
        min_y = y_gal - half_box  # pixels
        max_y = y_gal + 1 + half_box  # pixels

        galaxy_map = self.seg_map[min_y:max_y, min_x:max_x]
        galaxy = self.cluster_image[min_y:max_y, min_x:max_x]
                
        
        ## noise / data image:
        def _background_2d():
            sigma_clip = SigmaClip(sigma=5., maxiters=15)
            box_x = int(0.2 * galaxy_map.shape[1])  # the 'xy' of the graph are opposite to the 'ij' of the matrix
            if box_x <= 1:
                box_x = 2
            box_y = int(0.2 * galaxy_map.shape[0])
            if box_y <= 1:
                box_y = 2
            return Background2D(galaxy, (box_x, box_y), filter_size=(11, 11), sigma_clip=sigma_clip,
                                bkg_estimator=SExtractorBackground())

        if noise_mode == 'synthetic':
            bkg = _background_2d()
            noise_loc, noise_rms = bkg.background_median, bkg.background_rms_median

            galaxy_sub = np.copy(galaxy)
            galaxy_sub[np.where(galaxy_map!=ind_gal)] = 0
            galaxy_sub += np.random.normal(loc=noise_loc, scale=noise_rms, size=galaxy.shape)
            galaxy_normed = galaxy_sub / np.max(galaxy_sub)

            image_uns = noise_rms
            fit_mask = np.ones(galaxy.shape, dtype=bool)  # all pixels are used
        else:
            ## sky level and noise from source-free pixels in a larger window (not from the tiny cutout):
            sky = sky_level_and_rms(self.cluster_image, self.seg_map, x_gal, y_gal, half_box)
            if sky is None:  # not enough source-free pixels even in the enlarged window: fall back to the cutout estimate
                bkg = _background_2d()
                sky = (bkg.background_median, bkg.background_rms_median)
            sky_level, sky_rms = sky

            galaxy_sub = np.asarray(galaxy, dtype=float) - sky_level  # real pixels, sky subtracted; nothing random is added
            ## pixels used in the fit: this galaxy's own segment and source-free pixels; other sources and invalid pixels are excluded
            fit_mask = ((galaxy_map == ind_gal) | (galaxy_map == 0)) & np.isfinite(galaxy_sub) & (np.asarray(galaxy) != 0)
            if fit_mask.sum() <= 10:
                fit_mask = np.isfinite(galaxy_sub)
            peak = np.max(galaxy_sub[fit_mask])
            if not peak > 0:
                peak = np.max(np.abs(galaxy_sub[fit_mask]))
            galaxy_normed = np.where(fit_mask, galaxy_sub / peak, 0.0)
            image_uns = sky_rms / peak  # same units as the normalised image

        n_fit = int(fit_mask.sum())  # number of pixels in the fit


        ## galaxy initial parameters (the 'xy' of the graph are opposite to the 'ij' of the matrix):
        eps_init = 1 - self.b[ID_ind] / self.a[ID_ind]
        a_init = self.a[ID_ind]
        phi_init = self.phi[ID_ind]
        sers_init = 0.5
        x_0 = (self.x[ID_ind] - min_x - 1)  # "-1" is added b-c of the array syntax
        y_0 = (self.y[ID_ind] - min_y - 1)
        ## the centre starts at the flux-weighted centroid of the cutout; the allowed region is centred on the catalogue-based x_0, y_0
        ## with an absolute half-width, which does not depend on whether the catalogue positions are 0- or 1-based:
        x_start, y_start = windowed_centroid(galaxy_normed, x_0, y_0, a_init)
        centre_half = max(CENTRE_HALFWIDTH_MIN_PIX, CENTRE_HALFWIDTH_A_FRACTION * a_init)  # pixels
        a_min = max(SIZE_MIN_PIX, SIZE_MIN_FRACTION * a_init)  # pixels
        init_params = np.array([eps_init, a_init, phi_init, sers_init, x_start, y_start])


        ## grid adjustments:
        len_gal_x = len(galaxy[0, :])
        len_gal_y = len(galaxy[:, 0])
        axis_x = np.arange(len_gal_x)
        axis_y = np.arange(len_gal_y)
        xx, yy = np.meshgrid(axis_x, axis_y, indexing='xy')  # 'xy' is to match the graph


        ## Least-squares fit:
        def residuals(params, image, uncertainty):
            eps, a, phi, sers_ind, x0, y0 = params

            if not (
                EPS_BOUNDS[0] < eps < EPS_BOUNDS[1]
                and a_min < a < 3 * a_init
                and -0.5 * np.pi < phi < 0.5 * np.pi
                and 0.4 < sers_ind < 6
                and x_0 - centre_half < x0 < x_0 + centre_half
                and y_0 - centre_half < y0 < y_0 + centre_half
            ):
                return np.ones(n_fit) * 1e10

            model_normed = Sersic_2D(xx, yy, params)

            if not (np.max(model_normed) > 0):   # also catches NaN (a model thinner than the pixel grid)
                return np.ones(n_fit) * 1e10

            convolution = fftconvolve(model_normed, PSF, mode='same')
            convolution /= np.max(convolution)

            return ((convolution - image) / uncertainty)[fit_mask]  # only the pixels used in the fit


        lower_bounds = [EPS_BOUNDS[0], a_min, -0.5 * np.pi, 0.4, x_0 - centre_half, y_0 - centre_half]
        upper_bounds = [EPS_BOUNDS[1], 3 * a_init, 0.5 * np.pi, 6, x_0 + centre_half, y_0 + centre_half]

        ## the start must lie strictly inside the bounds:
        init_params = np.clip(init_params, np.array(lower_bounds) + 1e-6, np.array(upper_bounds) - 1e-6)

        try:
            result = least_squares(
                residuals,
                init_params,
                bounds=(lower_bounds, upper_bounds),
                args=(galaxy_normed, image_uns),
            )
        except Exception:
            print(f"Failed on galaxy {ID_ind}")
            print("init =", init_params)
            print("lower =", lower_bounds)
            print("upper =", upper_bounds)
            raise

        best_fit = result.x
        
        
        ## ellipticity components, corrected with the calibration of the galaxy's S/N bin:
        e1, e2 = calibrate_ellipticity(best_fit[0], best_fit[2], snr, calibration)
        
        
        return ID_ind, e1, e2, ind_gal, best_fit, result.cost
    
    
    def shear(self, e1, e2, x, y, divx, divy, SN):
        
        
        """The shear on a grid over the image: the weighted mean of the ellipticities of the galaxies in each cell.

        Args:
        e1 (1d ndarray): 1st ellipticity component of the galaxies (calibrated, see deconvolver_LS). Must not contain NaN.
        e2 (1d ndarray): 2nd ellipticity component of the galaxies.
        x (1d ndarray): x coordinates of the galaxies, in pixels.
        y (1d ndarray): y coordinates of the galaxies, in pixels.
        divx (int, divx > 0): the number of cells along the x axis.
        divy (int, divy > 0): the number of cells along the y axis.
        SN (1d ndarray): the weight of each galaxy in the mean of its cell. Use inverse_variance_weights(e1, e2, snr) (as in the paper);
                         (the argument is called SN because version 1 used the flux S/N as the weight).

        *The grid covers the whole image (cluster_image.shape) with divx x divy equal cells. Only cells with at least 8 galaxies are used;
         the other cells are 0 in all the returned maps.

        Returns:
        g1 (2d ndarray, divy x divx): 1st shear component in each cell.
        g1_std (2d ndarray): standard deviation of e1 in each cell (unweighted).
        g2 (2d ndarray): 2nd shear component in each cell.
        g2_std (2d ndarray): standard deviation of e2 in each cell (unweighted).
        g (2d ndarray): shear magnitude, sqrt(g1^2 + g2^2).
        phi_mean (2d ndarray): shear angle, 0.5 * arctan2(g2, g1), in radians.
        jacobian_xy (float): the area of a cell, in pixels^2 (needed by convergence_map).
        x_axis_cells (1d ndarray): x coordinates of the cell centres, in pixels.
        y_axis_cells (1d ndarray): y coordinates of the cell centres, in pixels.

        *The shear is defined like the ellipticity: (g1, g2) = g (cos 2phi, sin 2phi).

        """
        
        
        if not isinstance(e1, np.ndarray):
            raise TypeError("e1 must be an ndarray.")
        
        if not len(e1.shape) == 1:
            raise TypeError("e1 must be 1 dimensional.")
        
        if not isinstance(e2, np.ndarray):
            raise TypeError("e2 must be an ndarray.")
            
        if not len(e2.shape) == 1:
            raise TypeError("e2 must be 1 dimensional.")
            
        if not isinstance(x, np.ndarray):
            raise TypeError("x must be an ndarray.")
        
        if not len(x.shape) == 1:
            raise TypeError("x must be 1 dimensional.")
            
        if not isinstance(y, np.ndarray):
            raise TypeError("y must be an ndarray.")
        
        if not len(y.shape) == 1:
            raise TypeError("y must be 1 dimensional.")

        if not isinstance(SN, np.ndarray):
            raise TypeError("SN must be an ndarray.")
        
        if not len(SN.shape) == 1:
            raise TypeError("SN must be 1 dimensional.")
            
        if not e1.shape == e2.shape == x.shape == y.shape == SN.shape:
            raise ValueError("e1, e2, x, y, SN must have the same shape.")
            
        if not isinstance(divx, int):
            raise TypeError("divx must be an integer.")
            
        if not divx > 0:
            raise ValueError("divx must be positive.")
            
        if not isinstance(divy, int):
            raise TypeError("divy must be an integer.")
            
        if not divy > 0:
            raise ValueError("divy must be positive.")
        
        
        ## grid adjustments:
        x_min = 0
        x_max = self.cluster_image.shape[1]
        y_min = 0
        y_max = self.cluster_image.shape[0]
    
        x_div = (x_max - x_min) / divx
        y_div = (y_max - y_min) / divy
        jacobian_xy = x_div * y_div

        x_axis_cells = x_min + (np.arange(divx) + 0.5) * x_div   # the centres of the cells
        y_axis_cells = y_min + (np.arange(divy) + 0.5) * y_div
        
        
        ## averaging the shear on a grid:
        g1 = np.zeros((divy, divx))
        g1_std = np.zeros((divy, divx))
        g2 = np.zeros((divy, divx))
        g2_std = np.zeros((divy, divx))
        g = np.zeros((divy, divx))
        phi_mean = np.zeros((divy, divx))
        
        for nx in range(divx):
            for ny in range(divy):
                                
                # finding the indexes of the sources in each cell:
                ind_x_div = np.where((x >= x_min + nx * x_div) & (x < x_min + (nx + 1) * x_div))[0]
                y_x = y[ind_x_div]
                ind_y_x = np.where((y_x >= y_min + ny * y_div) & (y_x < y_min + (ny + 1) * y_div))[0]
                ind_m = ind_x_div[ind_y_x]  # the galaxies of the cell (each galaxy is counted once, also if several share the same y)
                                
                if len(ind_m) > 7:  # minimum 8 sources are required in a cell to get a reliable average
                    g1[ny, nx] = np.average(e1[ind_m], weights=SN[ind_m])
                    g1_std[ny, nx] = np.std(e1[ind_m])
                    g2[ny, nx] = np.average(e2[ind_m], weights=SN[ind_m])
                    g2_std[ny, nx] = np.std(e2[ind_m])
                    g[ny, nx] = np.sqrt(g1[ny, nx]**2 + g2[ny, nx]**2)
                    phi_mean[ny, nx] = 0.5 * np.arctan2(g2[ny, nx], g1[ny, nx])  # rad
                else:
                    continue
                    
        
        return g1, g1_std, g2, g2_std, g, phi_mean, jacobian_xy, x_axis_cells, y_axis_cells
    
    
    def convergence_map(self, axis_1, axis_2, shear1, shear2, jacobian, divx, divy):
        
        
        """The convergence on the grid of the shear map, with the Kaiser & Squires (1993) inversion written as a direct sum over the cells:
        kappa(theta) = -(1/pi) * sum over cells theta' of [D1 g1(theta') + D2 g2(theta')] * (cell area), with D1 = (dx^2 - dy^2) / |d|^4,
        D2 = 2 dx dy / |d|^4 and d = theta - theta' (the cell itself is left out). Cells without data (g = 0) contribute nothing.

        Args:
        axis_1 (1d ndarray): x coordinates of the cell centres (x_axis_cells from shear).
        axis_2 (1d ndarray): y coordinates of the cell centres (y_axis_cells from shear).
        shear1 (2d ndarray): 1st shear component grid (g1 from shear).
        shear2 (2d ndarray): 2nd shear component grid (g2 from shear).
        jacobian (float): the area of a cell in pixels^2 (jacobian_xy from shear).
        divx (int, divx > 0): the number of cells along the x axis.
        divy (int, divy > 0): the number of cells along the y axis.

        Returns:
        kappa (2d ndarray, divy x divx): the convergence grid. It is defined up to a constant (the mass-sheet degeneracy): the example notebook
        adds |min(kappa)| so that the minimum of the map is 0.

        """
        
        
        if not isinstance(axis_1, np.ndarray) and not isinstance(axis_2, np.ndarray) and not isinstance(shear1, np.ndarray) \
        and not isinstance(shear2, np.ndarray):
            raise TypeError("axis_1, axis_2, shear1, shear2 must be ndarrays.")
            
        if not len(axis_1.shape) == len(axis_2.shape) == 1:
            raise ValueError("axis_1 and axis_2 should 1 dimensional.")
        
        if not axis_1.shape[0] == divx:
            raise ValueError("the length of axis_1 should equal divx.")
            
        if not axis_2.shape[0] == divy:
            raise ValueError("the length of axis_2 should equal divy.")
            
        if not len(shear1.shape) == len(shear2.shape) == 2:
            raise ValueError("shear1 and shear2 must be 2 dimensional.")
            
        if not shear1.shape == shear2.shape:
            raise ValueError("shear1 and shear2 must have the same shape.")
               
        if not isinstance(jacobian, float):
            raise TypeError("jacobian must be a float.")
            
        if not isinstance(divx, int):
            raise TypeError("divx must be an integer.")
            
        if not divx > 0:
            raise ValueError("divx must be positive.")
            
        if not isinstance(divy, int):
            raise TypeError("divy must be an integer.")
            
        if not divy > 0:
            raise ValueError("divy must be positive.")
            
            
        mesh_1, mesh_2 = np.meshgrid(axis_1, axis_2)
        kappa = np.zeros((divy, divx))
        for nx in range(divx):  # iterating over theta
            for ny in range(divy):
                integrand = np.zeros((divy, divx))
                for ix in range(divx):  # iterating over theta_tag
                    delta_1 = mesh_1[0, nx] - axis_1[ix]
                    for iy in range(divy):
                        delta_2 = mesh_2[ny, 0] - axis_2[iy]
                        delta = np.sqrt(delta_1**2 + delta_2**2)
                        if delta == 0:
                            D1 = 0
                            D2 = 0
                        else:
                            D1 = (delta_1**2 - delta_2**2) / delta**4
                            D2 = 2 * delta_1 * delta_2 / delta**4
                        integrand[iy, ix] = D1 * shear1[iy, ix] + D2 * shear2[iy, ix]
                kappa[ny, nx] = np.sum(integrand) * jacobian
        
        
        return - kappa / np.pi
    
    
    
def mass(convergence, mask, D_l, D_s, D_ls, x_min, x_max, y_min, y_max, divx, divy, pixel_in_DD):
    
    
    """The projected mass in the selected cells of a convergence map: M = Sigma_crit * sum(kappa over the cells) * (area of a cell),
    with Sigma_crit = c^2 / (4 pi G) * D_s / (D_l * D_ls).

    If the map has negative values, |min(kappa)| (minimum over the non-NaN cells) is first added to every cell, so that the minimum of the map
    is 0 (the same convention as in the example notebook; kappa is only defined up to a constant).

    Args:
    convergence (2d ndarray): the convergence map (NaN allowed outside the field).
    mask (tuple of ndarrays, ndarray or int): the cells to sum over, e.g. the output of np.where(...) on the map.
    D_l (float; D_l > 0): the angular-diameter distance from the observer to the lens, in Mpc.
    D_s (float; D_s > 0): the angular-diameter distance from the observer to the source, in Mpc.
    D_ls (float; D_ls > 0): the angular-diameter distance from the lens to the source, in Mpc.
    x_min (int): the minimal x of the area covered by the map, in pixels (0 for a map over the whole image).
    x_max (int): the maximal x, in pixels (cluster_image.shape[1] for the whole image).
    y_min (int): the minimal y, in pixels.
    y_max (int): the maximal y, in pixels (cluster_image.shape[0] for the whole image).
    divx (int, divx > 0): the number of cells along the x axis.
    divy (int, divy > 0): the number of cells along the y axis.
    pixel_in_DD (int or float; pixel_in_DD > 0): the FOV resolution, i.e., how many decimal degrees does one pixel represent
                                                 (pixel scale in arcsec / 3600). Required: it must match the image (e.g. 0.04/3600 for 0.04"/pixel).    
    
    Returns:
    mass (float): the mass estimate of the cluster, in solar masses.
    mass_uns (float): the uncertainty of the above value, taken to be 15% of it, following Zitrin et al. (2015)*.

    *Adi Zitrin et al 2015 ApJ 801 44. DOI 10.1088/0004-637X/801/1/44.
    
    """
    
    
    if not isinstance(convergence, np.ndarray):
            raise TypeError("convergence must be an ndarray.")
    
    if not len(convergence.shape) == 2:
            raise ValueError("convergence must be 2 dimensional.")       
            
    if not isinstance(D_l, float):
        raise TypeError("D_l must be a float.")

    if not D_l > 0:
        raise ValueError("D_l must be positive.")
        
    if not isinstance(D_s, float):
        raise TypeError("D_s must be a float.")

    if not D_s > 0:
        raise ValueError("D_s must be positive.")
        
    if not isinstance(D_ls, float):
        raise TypeError("D_ls must be a float.")

    if not D_ls > 0:
        raise ValueError("D_ls must be positive.")
            
    if not isinstance(x_min, int):
        raise TypeError("x_min must be an integer.")
        
    if not isinstance(x_max, int):
        raise TypeError("x_max must be an integer.")
        
    if not isinstance(y_min, int):
        raise TypeError("y_min must be an integer.")
        
    if not isinstance(y_max, int):
        raise TypeError("y_max must be an integer.")
            
    if not isinstance(divx, int):
        raise TypeError("divx must be an integer.")
            
    if not divx > 0:
        raise ValueError("divx must be positive.")

    if not isinstance(divy, int):
        raise TypeError("divy must be an integer.")

    if not divy > 0:
        raise ValueError("divy must be positive.")
        
    if not isinstance(pixel_in_DD, (float, int)):
        raise TypeError("pixel_in_DD must be a float or an integer.")
        
    if not pixel_in_DD > 0:
        raise ValueError("pixel_in_DD must be positive.")
        
        
    G = 4.3016 * 10**(-9)  # (km / s)^2 * (Mpc / M_sun)
    c_cm = 29979245800  # cm / s
    c = c_cm / 10**5  # km / s
    sigma_c = c**2 / (4 * np.pi * G) * D_s / (D_l * D_ls)  # M_sun / Mpc^2

    x_div = (x_max - x_min) / divx
    y_div = (y_max - y_min) / divy
    jacobian = D_l**2 * (pixel_in_DD**2 * x_div * y_div) * (np.pi / 180)**2  # Mpc^2
    
    if np.min(convergence[np.where(~ np.isnan(convergence))]) < 0:
        mass = sigma_c * np.sum(convergence[mask] + np.abs(np.min(convergence[np.where(~ np.isnan(convergence))]))) * jacobian  # M_sun
    else:
        mass = sigma_c * np.sum(convergence[mask]) * jacobian  # M_sun
        
    mass_uns = 0.15 * mass  # M_sun
    
    
    return mass, mass_uns