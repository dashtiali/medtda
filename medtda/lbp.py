"""
Point-cloud persistent homology from uniform local binary pattern landmarks.

The image is converted to point clouds of landmark pixels: pixels whose
8-neighbour local binary pattern (LBP) is a given *uniform* pattern, i.e. a
single run of ``k`` consecutive ones around the circle starting at position
``r``. Each landmark set is a point cloud on which a Vietoris-Rips filtration
is built and its persistent homology computed (H0 and H1 by default).

For 3D images, the 2D LBP is computed on the three orthogonal planes through
every voxel (XY, XZ and YZ), as in LBP-TOP (Zhao and Pietikainen, 2007), and
each (plane, run length, start) combination gives a 3D point cloud of voxel
coordinates.

Neighbours are taken clockwise starting at the top-left pixel. With the
standard rule (``rule='standard'``, as in scikit-image) a bit is 1 when the
neighbour is greater than or equal to the centre. ``rule='center_greater'``
sets a bit to 1 when the centre is greater than the neighbour; its bits are
exactly the complement of the standard ones, so a run of ``k`` ones under one
rule is a run of ``8 - k`` ones under the other and the landmark sets are the
same.
"""

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_erosion

from .base import warn_once

# Clockwise from the top-left neighbour: (row offset, column offset)
_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]

# Plane name -> the two axes spanning it, for 3D volumes ordered (z, y, x)
_PLANES = {'xy': (1, 2), 'xz': (0, 2), 'yz': (0, 1)}

_RULES = ('standard', 'center_greater')


def uniform_lbp(image: np.ndarray, rule: str = 'standard') -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute uniform 8-neighbour LBP run length and start for a 2D image.

    Parameters
    ----------
    image : numpy.ndarray
        2D image.
    rule : {'standard', 'center_greater'}, default='standard'
        Bit rule: 1 when neighbour >= centre ('standard') or when
        centre > neighbour ('center_greater').

    Returns
    -------
    run_length : numpy.ndarray of int
        Number of ones (1-7) for uniform patterns with a single run of ones,
        and -1 for non-uniform, all-zero, all-one and border pixels.
    start : numpy.ndarray of int
        Position (0-7, clockwise from the top-left neighbour) where the run of
        ones starts; -1 where ``run_length`` is -1.
    """
    if rule not in _RULES:
        raise ValueError(f"rule must be one of {_RULES}, got {rule!r}.")
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"image must be 2D, got {image.ndim}D.")
    h, w = image.shape
    run_length = np.full((h, w), -1, dtype=int)
    start = np.full((h, w), -1, dtype=int)
    if h < 3 or w < 3:
        return run_length, start

    centre = image[1:-1, 1:-1]
    neighbours = np.stack([
        image[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx] for dy, dx in _OFFSETS
    ])
    bits = neighbours >= centre if rule == 'standard' else centre > neighbours
    ones = bits.sum(axis=0)
    transitions = (bits != np.roll(bits, -1, axis=0)).sum(axis=0)
    single_run = (transitions == 2) & (ones > 0) & (ones < 8)
    run_start = np.argmax(bits & ~np.roll(bits, 1, axis=0), axis=0)

    inner_len = np.where(single_run, ones, -1)
    inner_start = np.where(single_run, run_start, -1)
    run_length[1:-1, 1:-1] = inner_len
    start[1:-1, 1:-1] = inner_start
    return run_length, start


def lbp_landmarks(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    run_lengths: Sequence[int] = (3, 4),
    starts: Optional[Iterable[int]] = None,
    rule: str = 'standard',
    planes: Sequence[str] = ('xy', 'xz', 'yz'),
) -> Dict[str, np.ndarray]:
    """
    Extract uniform-LBP landmark point clouds from a 2D or 3D image.

    Parameters
    ----------
    image : numpy.ndarray
        2D or 3D image (3D ordered as (z, y, x)).
    mask : numpy.ndarray, optional
        Region of interest (non-zero = inside). Only pixels whose whole
        3 x 3 neighbourhood lies inside the ROI can be landmarks, so the
        background value set by preprocessing never shapes a pattern.
    run_lengths : sequence of int, default=(3, 4)
        Numbers of consecutive ones (1-7) of the uniform patterns to use.
        With the standard rule, (3, 4) gives the same landmark sets as runs of
        5 and 4 ones under the 'center_greater' rule.
    starts : iterable of int, optional
        Start positions (0-7) of the run of ones; all eight if None.
    rule : {'standard', 'center_greater'}, default='standard'
        LBP bit rule (see the module docstring).
    planes : sequence of {'xy', 'xz', 'yz'}, default=('xy', 'xz', 'yz')
        Planes used for 3D images (ignored for 2D).

    Returns
    -------
    dict
        Maps ``'k{k}r{r}'`` (2D) or ``'{plane}_k{k}r{r}'`` (3D) to an (n, d)
        float array of pixel/voxel index coordinates (possibly empty).
    """
    image = np.asarray(image, dtype=float)
    if image.ndim not in (2, 3):
        raise ValueError(f"image must be 2D or 3D, got {image.ndim}D.")
    starts = list(range(8)) if starts is None else list(starts)
    for k in run_lengths:
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= 7:
            raise ValueError(f"run_lengths must be integers in 1-7, got {k!r}.")
    for r in starts:
        if isinstance(r, bool) or not isinstance(r, (int, np.integer)) or not 0 <= r <= 7:
            raise ValueError(f"starts must be integers in 0-7, got {r!r}.")
    unknown = set(planes) - set(_PLANES)
    if unknown:
        raise ValueError(f"Unknown plane(s) {sorted(unknown)}; use 'xy', 'xz', 'yz'.")

    roi = np.ones(image.shape, dtype=bool) if mask is None else np.asarray(mask) != 0
    if roi.shape != image.shape:
        raise ValueError(f"mask shape {roi.shape} does not match image shape {image.shape}.")

    out: Dict[str, np.ndarray] = {}
    if image.ndim == 2:
        # A full 3 x 3 neighbourhood inside the ROI (eroding the padded ROI
        # also excludes the image border)
        valid = binary_erosion(np.pad(roi, 1), structure=np.ones((3, 3)))[1:-1, 1:-1]
        run_length, start = uniform_lbp(image, rule)
        for k in run_lengths:
            for r in starts:
                sel = valid & (run_length == k) & (start == r)
                out[f'k{k}r{r}'] = np.argwhere(sel).astype(float)
        return out

    for plane in planes:
        a, b = _PLANES[plane]
        other = 3 - a - b
        # Neighbourhood within the plane only (as LBP-TOP)
        footprint = np.zeros((3, 3, 3), dtype=bool)
        idx = [1, 1, 1]
        idx[a] = slice(None)  # type: ignore[call-overload]
        idx[b] = slice(None)  # type: ignore[call-overload]
        footprint[tuple(idx)] = True
        valid = binary_erosion(np.pad(roi, 1), structure=footprint)[1:-1, 1:-1, 1:-1]
        # Move the slicing axis first and compute the 2D LBP slice by slice
        vol = np.moveaxis(image, (other, a, b), (0, 1, 2))
        run_length = np.empty(vol.shape, dtype=int)
        start = np.empty(vol.shape, dtype=int)
        for s in range(vol.shape[0]):
            run_length[s], start[s] = uniform_lbp(vol[s], rule)
        run_length = np.moveaxis(run_length, (0, 1, 2), (other, a, b))
        start = np.moveaxis(start, (0, 1, 2), (other, a, b))
        for k in run_lengths:
            for r in starts:
                sel = valid & (run_length == k) & (start == r)
                out[f'{plane}_k{k}r{r}'] = np.argwhere(sel).astype(float)
    return out


def rips_barcodes(
    points: np.ndarray,
    max_dimension: int = 1,
    max_edge_length: Optional[float] = None,
    max_points: Optional[int] = None,
    random_state: int = 1,
) -> Dict[str, np.ndarray]:
    """
    Compute Vietoris-Rips persistence barcodes of a point cloud.

    Parameters
    ----------
    points : numpy.ndarray
        (n, d) point coordinates.
    max_dimension : int, default=1
        Highest homology dimension.
    max_edge_length : float, optional
        Largest edge length in the Rips complex. If None, the full complex is
        built (exact, but slow beyond about a thousand points). With a value
        T, every bar equals the full-complex bar clipped at T, so features up
        to scale T are exact and computation is much faster; bars still alive
        at T are capped at T (a warning is issued for higher-dimensional ones).
    max_points : int, optional
        If the cloud has more points, a random subset of this size is used
        (with a warning).
    random_state : int, default=1
        Seed for the random subset.

    Returns
    -------
    dict
        ``{'H0': ..., 'H1': ..., ...}`` arrays of (birth, death). The bar of
        the connected component that never dies is capped at the largest
        filtration value of the complex (or at ``max_edge_length``).
    """
    import gudhi

    if isinstance(max_dimension, bool) or not isinstance(max_dimension, int) or max_dimension < 0:
        raise ValueError(f"max_dimension must be a non-negative integer, got {max_dimension!r}.")
    points = np.asarray(points, dtype=float)
    empty = {f'H{d}': np.empty((0, 2)) for d in range(max_dimension + 1)}
    if points.ndim != 2 or len(points) < 2:
        return empty

    if max_points is not None and len(points) > max_points:
        warn_once(
            f"rips_barcodes: point cloud has {len(points)} points, more than "
            f"max_points={max_points}; using a random subset."
        )
        rng = np.random.default_rng(random_state)
        points = points[np.sort(rng.choice(len(points), size=max_points, replace=False))]

    threshold = float('inf') if max_edge_length is None else float(max_edge_length)
    tree = gudhi.RipsComplex(points=points, max_edge_length=threshold).create_simplex_tree(
        max_dimension=1
    )
    if max_dimension >= 1:
        if max_edge_length is None:
            # Edge collapse is much faster and exact for the full complex. It
            # is not used with a threshold: GUDHI's collapse can drop classes
            # that are still alive at the threshold.
            tree.collapse_edges()
        tree.expansion(max_dimension + 1)
    tree.compute_persistence()
    cap = threshold if np.isfinite(threshold) else max(
        (f for _, f in tree.get_filtration()), default=0.0
    )

    barcodes: Dict[str, np.ndarray] = {}
    for d in range(max_dimension + 1):
        bars = np.asarray(tree.persistence_intervals_in_dimension(d), dtype=float).reshape(-1, 2)
        infinite = ~np.isfinite(bars[:, 1])
        if d > 0 and infinite.any():
            warn_once(
                f"rips_barcodes: {int(infinite.sum())} H{d} bar(s) are still alive at "
                f"max_edge_length={max_edge_length} and are capped there; increase it "
                "for exact large-scale features."
            )
        bars[infinite, 1] = cap
        barcodes[f'H{d}'] = bars[bars[:, 1] > bars[:, 0]]
    return barcodes


def lbp_rips_barcodes(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    run_lengths: Sequence[int] = (3, 4),
    starts: Optional[Iterable[int]] = None,
    rule: str = 'standard',
    planes: Sequence[str] = ('xy', 'xz', 'yz'),
    max_dimension: int = 1,
    max_edge_length: Optional[float] = None,
    max_points: Optional[int] = None,
    random_state: int = 1,
) -> Dict[str, np.ndarray]:
    """
    Compute Rips barcodes of every uniform-LBP landmark point cloud.

    Parameters
    ----------
    image, mask, run_lengths, starts, rule, planes
        See ``lbp_landmarks``.
    max_dimension, max_edge_length, max_points, random_state
        See ``rips_barcodes``.

    Returns
    -------
    dict
        Barcodes keyed ``'{landmark set}_H{d}'``, e.g. ``'k3r0_H1'`` (2D) or
        ``'xy_k3r0_H1'`` (3D), so every vectorizer applies per landmark set
        and homology dimension.
    """
    clouds = lbp_landmarks(image, mask, run_lengths, starts, rule, planes)
    barcodes: Dict[str, np.ndarray] = {}
    for name, points in clouds.items():
        for dim_key, bars in rips_barcodes(
            points, max_dimension, max_edge_length, max_points, random_state
        ).items():
            barcodes[f'{name}_{dim_key}'] = bars
    return barcodes
