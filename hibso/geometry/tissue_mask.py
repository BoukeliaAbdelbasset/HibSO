"""Tissue mask extraction from histology images or from measurement locations."""
from __future__ import annotations

import numpy as np


def mask_from_he_image(img: np.ndarray, min_object_px: int = 200, closing_px: int = 3) -> np.ndarray:
    """Heuristic H&E tissue mask: Otsu threshold on the saturation channel.

    ``img`` is an (H, W, 3) uint8 RGB array. This is a *convenience* segmentation; when
    curated masks exist (e.g. HEST GeoJSON contours) prefer them.
    """
    from skimage.color import rgb2hsv
    from skimage.filters import threshold_otsu
    from skimage.morphology import binary_closing, disk, remove_small_holes, remove_small_objects

    hsv = rgb2hsv(img[..., :3])
    s = hsv[..., 1]
    thr = threshold_otsu(s)
    m = s > thr
    m = remove_small_objects(m, min_object_px)
    m = binary_closing(m, disk(closing_px))
    return m


def mask_from_points(xy: np.ndarray, spacing: float, dilate: float = 1.0, pixel: float | None = None,
                     fill_holes_below: float = 0.0):
    """Rasterise a footprint mask from measurement locations.

    Each point is dilated by ``dilate * spacing / 2`` (a spot footprint radius), producing a binary
    raster, returned together with (origin, pixel). Holes *larger* than ``fill_holes_below`` (area in
    coordinate units^2) are kept; set to ``inf`` to fill all holes. Low-density regions are not
    automatically anatomical cavities - this only encodes the measurement support.
    """
    from skimage.morphology import binary_dilation, disk, remove_small_holes

    xy = np.asarray(xy, float)
    pixel = pixel or spacing / 4.0
    lo = xy.min(0) - 2 * spacing
    hi = xy.max(0) + 2 * spacing
    W, H = np.ceil((hi - lo) / pixel).astype(int)
    img = np.zeros((H, W), bool)
    ij = np.floor((xy - lo) / pixel).astype(int)
    img[ij[:, 1].clip(0, H - 1), ij[:, 0].clip(0, W - 1)] = True
    r = max(int(round(dilate * spacing / 2.0 / pixel)), 1)
    img = binary_dilation(img, disk(r))
    if np.isfinite(fill_holes_below) and fill_holes_below > 0:
        img = remove_small_holes(img, int(fill_holes_below / pixel**2))
    elif not np.isfinite(fill_holes_below):
        from scipy.ndimage import binary_fill_holes

        img = binary_fill_holes(img)
    return img, tuple(lo), pixel
