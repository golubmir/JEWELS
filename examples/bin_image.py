"""Bin a JWST mosaic 2x2 (e.g. a 0.02"/pixel short-wavelength mosaic to 0.04"/pixel).

JEWELS needs the image, the segmentation map and the catalogue on the same pixel grid. For Abell 2744 (UNCOVER DR2) the segmentation map and
catalogue are on the 0.04"/pixel grid of the long-wavelength mosaics, while the F200W mosaic has 0.02"/pixel; binning it 2x2 puts it on
the same grid.

Each output pixel is the mean of the valid (finite, non-zero) pixels of its 2x2 block, and 0 where all four are invalid (0 = outside the
coverage, as in the input mosaic). The WCS is updated for the new pixel scale (CD x 2, CRPIX -> (CRPIX + 0.5) / 2), so the output is on the
grid of the 0.04" mosaics of the same release.

Usage (from Python):
    from bin_image import bin_2x2
    bin_2x2('abell2744clu-grizli-v7.0-f200w-clear_drc_sci.fits.gz', 'f200w_binned_0p04.fits')

or from the command line:
    python bin_image.py <input.fits[.gz]> <output.fits>
"""
import sys
import numpy as np
from astropy.io import fits


def bin_2x2(in_path, out_path, rows_per_chunk=1024, overwrite=False):
    """Bin the primary image of in_path 2x2 and write it to out_path.

    Args:
    in_path (str): the input mosaic (.fits or .fits.gz). Its size must be even in both axes.
    out_path (str): the output file.
    rows_per_chunk (int): number of output rows processed at a time (keeps the memory use low for the 5.6 GB F200W mosaic).
    overwrite (bool): overwrite out_path if it exists.

    Returns:
    out_path
    """
    with fits.open(in_path, memmap=True) as hdul:
        data = hdul[0].data
        header = hdul[0].header.copy()
        ny, nx = data.shape
        if ny % 2 or nx % 2:
            raise ValueError(f"the image size ({nx} x {ny}) must be even in both axes.")
        out = np.zeros((ny // 2, nx // 2), dtype=np.float32)
        for r0 in range(0, ny // 2, rows_per_chunk):
            r1 = min(ny // 2, r0 + rows_per_chunk)
            blk = np.asarray(data[2 * r0:2 * r1], dtype=np.float32).reshape(r1 - r0, 2, nx // 2, 2)
            valid = np.isfinite(blk) & (blk != 0)
            s = np.where(valid, blk, np.float32(0)).sum(axis=(1, 3))          # float32 sums
            n = valid.sum(axis=(1, 3))
            out[r0:r1] = np.where(n > 0, s / np.maximum(n, 1), 0)

    ## WCS of the binned grid:
    for k in ('CD1_1', 'CD1_2', 'CD2_1', 'CD2_2'):
        if k in header:
            header[k] = header[k] * 2
    if 'CD1_1' not in header:
        for k in ('CDELT1', 'CDELT2'):
            if k in header:
                header[k] = header[k] * 2
    for k in ('CRPIX1', 'CRPIX2'):
        header[k] = (header[k] + 0.5) / 2
    header.add_history(f'{in_path} binned 2x2: mean of the valid (finite, non-zero) pixels of each 2x2 block; 0 where all four are invalid')
    fits.PrimaryHDU(out, header).writeto(out_path, overwrite=overwrite)
    return out_path


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    bin_2x2(sys.argv[1], sys.argv[2])
