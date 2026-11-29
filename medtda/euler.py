"""
Euler characteristic curves and transforms computed directly from images.

The Euler characteristic of a cubical complex is the alternating count of its
cells, chi = sum_k (-1)^k #(k-cells), so the Euler characteristic curve (ECC)
of an image filtration can be computed by counting, for every cell, the
filtration value at which it enters, without computing persistent homology
(Richardson and Werman, 2014; Heiss and Wagner, 2017). With the same cubical
construction, the curve equals the alternating sum of the Betti curves from
persistent homology (``vectorizers.euler_characteristic_curve``).

The Euler characteristic transform (ECT; Turner, Mukherjee and Boyer, 2014)
describes the shape of a binary region by the ECCs of its height function in
many directions; the smooth ECT (SECT; Crawford et al., 2020) centres each
curve and integrates it.
"""

import itertools
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .base import warn_once


def _cell_values(field: np.ndarray, construction: str) -> List[Tuple[int, np.ndarray]]:
    """Return (cell dimension, entry values) for every family of cells."""
    m = field.ndim
    out: List[Tuple[int, np.ndarray]] = []
    for r in range(m + 1):
        for axes in itertools.combinations(range(m), r):
            values = field
            if construction == 'T':
                # Pixels are top cells; a lower cell lies between 2^r pixels
                # along `axes` and enters with the first of them.
                for a in axes:
                    pad = [(0, 0)] * m
                    pad[a] = (1, 0)
                    before = np.pad(values, pad, constant_values=np.inf)
                    pad[a] = (0, 1)
                    after = np.pad(values, pad, constant_values=np.inf)
                    values = np.minimum(before, after)
                out.append((m - r, values))
            else:
                # Pixels are vertices; a cell spanning `axes` enters with the
                # last of its 2^r vertices.
                for a in axes:
                    lo = [slice(None)] * m
                    hi = [slice(None)] * m
                    lo[a] = slice(0, -1)
                    hi[a] = slice(1, None)
                    values = np.maximum(values[tuple(lo)], values[tuple(hi)])
                out.append((r, values))
    return out


def euler_curve(
    field: np.ndarray,
    thresholds: Union[Sequence[float], np.ndarray],
    construction: str = 'T',
) -> np.ndarray:
    """
    Euler characteristic of the sublevel sets of a 2D or 3D field.

    Parameters
    ----------
    field : numpy.ndarray
        2D or 3D scalar field; ``inf`` marks pixels that never enter.
    thresholds : sequence of float
        Values t at which chi({field <= t}) is evaluated.
    construction : {'T', 'V'}, default='T'
        Cubical construction, as for persistent homology: pixels as top cells
        ('T', 8-/26-connectivity) or as vertices ('V', 4-/6-connectivity).

    Returns
    -------
    numpy.ndarray
        Euler characteristic at each threshold.
    """
    if construction not in ('T', 'V'):
        raise ValueError(f"construction must be 'T' or 'V', got {construction!r}.")
    field = np.asarray(field, dtype=float)
    if field.ndim not in (2, 3):
        raise ValueError(f"field must be 2D or 3D, got {field.ndim}D.")
    t = np.asarray(thresholds, dtype=float)
    order = np.argsort(t)
    chi = np.zeros(t.size)
    for dim, values in _cell_values(field, construction):
        finite = np.sort(values[np.isfinite(values)].ravel())
        counts = np.searchsorted(finite, t[order], side='right')
        chi[order] += (-1) ** dim * counts
    return chi


def image_euler_curve(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    resolution: int = 100,
    value_range: Optional[Sequence[float]] = None,
    filtration: str = 'sublevel',
    construction: str = 'T',
) -> np.ndarray:
    """
    Euler characteristic curve of an image within an optional ROI.

    Parameters
    ----------
    image : numpy.ndarray
        2D or 3D image.
    mask : numpy.ndarray, optional
        ROI (non-zero = inside); pixels outside never enter.
    resolution : int, default=100
        Number of evenly spaced thresholds.
    value_range : sequence of float, optional
        (min, max) of the thresholds; the ROI value range if None (with a
        warning about comparability across images).
    filtration : {'sublevel', 'superlevel'}, default='sublevel'
        Superlevel sets are {image >= t}, evaluated from high to low t.
    construction : {'T', 'V'}, default='T'
        Cubical construction.

    Returns
    -------
    numpy.ndarray
        Curve of length ``resolution``.
    """
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 1:
        raise ValueError(f"resolution must be a positive integer, got {resolution!r}.")
    if filtration not in ('sublevel', 'superlevel'):
        raise ValueError(f"filtration must be 'sublevel' or 'superlevel', got {filtration!r}.")
    image = np.asarray(image, dtype=float)
    roi = np.ones(image.shape, dtype=bool) if mask is None else np.asarray(mask) != 0
    if roi.shape != image.shape:
        raise ValueError(f"mask shape {roi.shape} does not match image shape {image.shape}.")
    if value_range is None:
        warn_once(
            "image_euler_curve: 'value_range' is not set; thresholds are auto-scaled "
            "per image, which may make curves incomparable across images.",
            stacklevel=2,
        )
        values = image[roi]
        lo, hi = (float(values.min()), float(values.max())) if values.size else (0.0, 0.0)
    else:
        lo, hi = float(value_range[0]), float(value_range[1])
    thresholds = np.linspace(lo, hi, resolution)
    sign = 1.0 if filtration == 'sublevel' else -1.0
    field = np.where(roi, sign * image, np.inf)
    return euler_curve(field, sign * thresholds, construction)


def _directions(ndim: int, n_directions: int) -> np.ndarray:
    """Evenly spread unit directions: a circle in 2D, a Fibonacci sphere in 3D."""
    if ndim == 2:
        angles = 2 * np.pi * np.arange(n_directions) / n_directions
        return np.column_stack((np.sin(angles), np.cos(angles)))  # (row, col)
    i = np.arange(n_directions) + 0.5
    polar = np.arccos(1 - 2 * i / n_directions)
    azimuth = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack((
        np.cos(polar), np.sin(polar) * np.sin(azimuth), np.sin(polar) * np.cos(azimuth)
    ))  # (z, y, x)


def roi_radius(mask: np.ndarray) -> float:
    """Largest distance from the ROI centroid to an ROI pixel/voxel centre."""
    roi = np.asarray(mask) != 0
    coords = np.argwhere(roi).astype(float)
    if coords.size == 0:
        return 0.0
    return float(np.max(np.linalg.norm(coords - coords.mean(axis=0), axis=1)))


def euler_characteristic_transform(
    mask: np.ndarray,
    n_directions: int = 8,
    resolution: int = 32,
    radius: Optional[float] = None,
    smooth: bool = False,
) -> Dict[str, float]:
    """
    Euler characteristic transform of a binary region.

    For each direction v, the region is filtered by the height ``<x - c, v>``
    of its pixels/voxels relative to its centroid c, and the ECC is sampled at
    ``resolution`` thresholds in [-radius, radius] (T-construction).

    Parameters
    ----------
    mask : numpy.ndarray
        2D or 3D region (non-zero = inside).
    n_directions : int, default=8
        Number of directions (evenly spaced on the circle in 2D, on a
        Fibonacci sphere in 3D).
    resolution : int, default=32
        Thresholds per direction.
    radius : float, optional
        Half-width of the threshold range, in pixels/voxels of the grid. If
        None, the region's own radius is used (with a warning), which removes
        size information and makes curves incomparable across images; set it
        or call ``FeatureExtractor.fit()``.
    smooth : bool, default=False
        Return the smooth ECT (SECT; Crawford et al., 2020): each curve minus
        its mean, integrated over the thresholds.

    Returns
    -------
    dict
        Features ``ect_d{i}_f{j}`` for direction i and threshold j.
    """
    for name, value in (('n_directions', n_directions), ('resolution', resolution)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    roi = np.asarray(mask) != 0
    if roi.ndim not in (2, 3):
        raise ValueError(f"mask must be 2D or 3D, got {roi.ndim}D.")
    if radius is None:
        warn_once(
            "euler_characteristic_transform: 'radius' is not set; thresholds are "
            "scaled to each region, which removes size information and may make "
            "features incomparable across images. Set radius or call "
            "FeatureExtractor.fit().",
            stacklevel=2,
        )
        radius = roi_radius(roi)
    radius = float(radius)

    features: Dict[str, float] = {}
    thresholds = np.linspace(-radius, radius, resolution)
    if not roi.any():
        for i in range(n_directions):
            for j in range(resolution):
                features[f'ect_d{i}_f{j}'] = 0.0
        return features

    grid = np.indices(roi.shape, dtype=float)
    centroid = np.argwhere(roi).mean(axis=0)
    step = thresholds[1] - thresholds[0] if resolution > 1 else 1.0
    for i, v in enumerate(_directions(roi.ndim, n_directions)):
        height = sum(v[a] * (grid[a] - centroid[a]) for a in range(roi.ndim))
        curve = euler_curve(np.where(roi, height, np.inf), thresholds, 'T')
        if smooth:
            curve = np.cumsum(curve - curve.mean()) * step
        for j, value in enumerate(curve):
            features[f'ect_d{i}_f{j}'] = float(value)
    return features
