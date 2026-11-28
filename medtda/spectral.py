"""
Spectral topological features from boundary-induced graph (BIG) Laplacians.

The region of interest at each isovalue c, ``{f <= c}`` within the mask, is
treated as a discrete manifold with boundary on the image's Cartesian grid
(Eulerian representation). Following Ribando-Gros et al. (2024) and Su, Tong
and Wei (2024), the normal-support cell complex keeps every grid cell with at
least one vertex (pixel/voxel) inside the region, and the BIG Laplacians are
built from the restricted grid coboundary matrices::

    D_{k,n} = P_{k+1} D_k P_k^T
    L_{k,n} = D_{k,n}^T D_{k,n} + D_{k-1,n} D_{k-1,n}^T

The number of zero eigenvalues of ``L_{k,n}`` equals the Betti number
``beta_{m-k}`` of the region (m = image dimension), so the harmonic part
recovers persistent homology at that isovalue, while the non-zero eigenvalues
describe the geometry of the region (e.g. shape changes without topological
change), which persistent homology does not capture.

Features are taken at evenly spaced isovalues, as in Su, Tong and Wei (2024,
Section 5.2): ``beta_0`` (zero eigenvalues of the top-degree Laplacian) and the
first k non-zero eigenvalues of ``L_{0,n}`` and of the top-degree Laplacian
``L_{m,n}``. In 2D, the non-zero spectrum of ``L_{1,n}`` is the union of
these two, so no information is lost; in 3D, the curl spectrum of the middle
Laplacians is not included.

References
----------
Ribando-Gros E, Wang R, Chen J, Tong Y, Wei G-W. Combinatorial and Hodge
Laplacians: similarities and differences. SIAM Rev 66(3):575-601 (2024).
Su Z, Tong Y, Wei G-W. Persistent de Rham-Hodge Laplacians in Eulerian
representation for manifold topological learning. AIMS Math
9(10):27438-27470 (2024).
"""

import itertools
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import zoom
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from .base import warn_once

# Blocks up to this size are solved densely
_DENSE_BLOCK_SIZE = 400


def _cell_table(shape: Tuple[int, ...], k: int) -> Tuple[Dict[Tuple[int, ...], Tuple[int, List[int]]], int]:
    """Map the axes spanned by each family of k-cells to (id offset, index extent)."""
    table: Dict[Tuple[int, ...], Tuple[int, List[int]]] = {}
    offset = 0
    for axes in itertools.combinations(range(len(shape)), k):
        extent = [s - 1 if a in axes else s for a, s in enumerate(shape)]
        table[axes] = (offset, extent)
        offset += int(np.prod(extent))
    return table, offset


def _grid_coboundary(shape: Tuple[int, ...], k: int) -> sp.csr_matrix:
    """Signed incidence matrix D_k from k-cells to (k+1)-cells of a vertex grid."""
    table_k, n_k = _cell_table(shape, k)
    table_k1, n_k1 = _cell_table(shape, k + 1)
    rows, cols, vals = [], [], []
    for axes, (off1, ext1) in table_k1.items():
        base = np.indices(ext1).reshape(len(shape), -1)
        ids1 = off1 + np.arange(base.shape[1])
        for pos, axis in enumerate(axes):
            face_axes = tuple(a for a in axes if a != axis)
            off0, ext0 = table_k[face_axes]
            sign = (-1.0) ** pos
            for shift, value in ((1, sign), (0, -sign)):
                corner = base.copy()
                corner[axis] += shift
                rows.append(ids1)
                cols.append(off0 + np.ravel_multi_index(tuple(corner), ext0))
                vals.append(np.full(ids1.size, value))
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_k1, n_k),
    )


def _normal_support(shape: Tuple[int, ...], k: int, inside: np.ndarray) -> np.ndarray:
    """Boolean mask of k-cells with at least one vertex inside the region."""
    if k == 0:
        return inside
    table, n_cells = _cell_table(shape, k)
    keep = np.zeros(n_cells, dtype=bool)
    for axes, (offset, extent) in table.items():
        base = np.indices(extent).reshape(len(shape), -1)
        hit = np.zeros(base.shape[1], dtype=bool)
        for corner in itertools.product((0, 1), repeat=len(axes)):
            idx = base.copy()
            for axis, step in zip(axes, corner):
                idx[axis] += step
            hit |= inside[np.ravel_multi_index(tuple(idx), shape)]
        keep[offset:offset + hit.size] = hit
    return keep


def big_laplacians(region: np.ndarray) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
    """
    Build the vertex and top-degree BIG Laplacians of a region.

    Parameters
    ----------
    region : numpy.ndarray of bool
        2D or 3D boolean array; True marks grid vertices (pixels/voxels)
        inside the region.

    Returns
    -------
    L0 : scipy.sparse.csr_matrix
        ``L_{0,n}`` on the vertices inside the region (no zero eigenvalues).
    L_top : scipy.sparse.csr_matrix
        ``L_{m,n}`` on the top-dimensional cells of the normal support; its
        number of zero eigenvalues equals ``beta_0`` of the region, with
        8-connectivity in 2D and 26-connectivity in 3D (the same convention
        as the T-construction used for persistent homology).
    """
    region = np.asarray(region, dtype=bool)
    if region.ndim not in (2, 3):
        raise ValueError(f"region must be 2D or 3D, got {region.ndim}D.")
    # Pad so that the region never touches the grid boundary
    padded = np.pad(region, 1, constant_values=False)
    shape, m = padded.shape, padded.ndim
    inside = padded.ravel()
    keep_0 = inside
    keep_1 = _normal_support(shape, 1, inside)
    keep_top_minus = keep_1 if m == 2 else _normal_support(shape, m - 1, inside)
    keep_top = _normal_support(shape, m, inside)
    d0 = _grid_coboundary(shape, 0)[keep_1][:, keep_0]
    d_top = _grid_coboundary(shape, m - 1)[keep_top][:, keep_top_minus]
    return (d0.T @ d0).tocsr(), (d_top @ d_top.T).tocsr()


def _shift_invert_eigenvalues(laplacian: sp.spmatrix, k: int, shift: float = -1e-3) -> np.ndarray:
    """k eigenvalues of a symmetric PSD matrix closest to ``shift`` (shift-invert)."""
    matrix = laplacian.astype(float).tocsc()
    # A symmetric fill-reducing ordering roughly halves the LU fill-in compared
    # with SciPy's default column ordering on 3D grids.
    lu = splu(
        (matrix - shift * sp.identity(matrix.shape[0], format='csc')).tocsc(),
        permc_spec='MMD_AT_PLUS_A', options={'SymmetricMode': True},
    )
    op_inv = LinearOperator(matrix.shape, matvec=lu.solve, dtype=float)
    return eigsh(
        matrix, k=k, sigma=shift, OPinv=op_inv, which='LM', return_eigenvectors=False
    )


def _smallest_nonzero_eigenvalues(
    laplacian: sp.csr_matrix,
    k: int,
    tol: float = 1e-9,
) -> Tuple[np.ndarray, int]:
    """Return the k smallest non-zero eigenvalues and the number of zero eigenvalues."""
    n = laplacian.shape[0]
    if n == 0:
        return np.zeros(0), 0
    n_blocks, labels = connected_components(laplacian, directed=False)
    order = np.argsort(labels, kind='stable')
    bounds = np.searchsorted(labels[order], np.arange(n_blocks + 1))
    nonzero: List[np.ndarray] = []
    n_zero = 0
    for b in range(n_blocks):
        idx = order[bounds[b]:bounds[b + 1]]
        block = laplacian[idx][:, idx]
        if len(idx) <= _DENSE_BLOCK_SIZE:
            ev = np.linalg.eigvalsh(block.toarray())
        else:
            # Each connected block has at most one zero eigenvalue here, so
            # k + 1 eigenvalues always include k non-zero ones. Shift-invert
            # around a small negative shift is used because plain Lanczos
            # ('SA') can miss eigenvalues in the clustered low end of the
            # spectrum.
            ev = _shift_invert_eigenvalues(block, min(k + 1, len(idx) - 1))
        ev = np.sort(ev)
        is_zero = ev < tol * max(1.0, float(np.abs(ev).max()))
        n_zero += int(is_zero.sum())
        nonzero.append(ev[~is_zero][:k])
    values = np.sort(np.concatenate(nonzero))
    return values[:k], n_zero


def spectral_features(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    n_isovalues: int = 9,
    n_eigenvalues: int = 5,
    value_range: Optional[Sequence[float]] = None,
    filtration: str = 'sublevel',
    max_cells: Optional[int] = None,
) -> Dict[str, float]:
    """
    Compute BIG-Laplacian spectral features of an image across isovalues.

    Parameters
    ----------
    image : numpy.ndarray
        2D or 3D preprocessed image.
    mask : numpy.ndarray, optional
        Region of interest (non-zero = inside), same shape as ``image``. If
        None, the whole image is used.
    n_isovalues : int, default=9
        Number of evenly spaced isovalues in ``value_range``.
    n_eigenvalues : int, default=5
        Number of smallest non-zero eigenvalues kept per Laplacian.
    value_range : sequence of float, optional
        Fixed (min, max) of the isovalues. If None, the range of the image
        values inside the ROI is used (with a warning), which makes features
        incomparable across images; set it or call ``FeatureExtractor.fit()``.
    filtration : {'sublevel', 'superlevel'}, default='sublevel'
        Region at isovalue c is ``{f <= c}`` (sublevel) or ``{f >= c}``
        (superlevel), always within the ROI. Superlevel isovalues are taken
        from high to low.
    max_cells : int, optional
        If the ROI has more pixels/voxels than this, the image and mask are
        downsampled (with a warning) to about this many before computing.
        Eigenvalues are in units of the computation grid spacing.

    Returns
    -------
    dict
        Ordered features named ``big_laplacian_c{i}_betti0``,
        ``big_laplacian_c{i}_L0_e{j}`` and ``big_laplacian_c{i}_Ltop_e{j}``
        for isovalue index i and eigenvalue index j. Missing eigenvalues
        (regions with fewer cells than requested) are 0.

    Notes
    -----
    Eigenvalues are not rescaled by the pixel spacing, so images should share
    a common spacing (e.g. through resampling) for comparable features.
    """
    for name, value in (('n_isovalues', n_isovalues), ('n_eigenvalues', n_eigenvalues)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    if filtration not in ('sublevel', 'superlevel'):
        raise ValueError(f"filtration must be 'sublevel' or 'superlevel', got {filtration!r}.")
    image = np.asarray(image, dtype=float)
    if image.ndim not in (2, 3):
        raise ValueError(f"image must be 2D or 3D, got {image.ndim}D.")
    roi = np.ones(image.shape, dtype=bool) if mask is None else np.asarray(mask) != 0
    if roi.shape != image.shape:
        raise ValueError(f"mask shape {roi.shape} does not match image shape {image.shape}.")

    if max_cells is not None and roi.sum() > max_cells:
        factor = (max_cells / roi.sum()) ** (1.0 / image.ndim)
        warn_once(
            f"spectral_features: ROI has {int(roi.sum())} cells, more than "
            f"max_cells={max_cells}; downsampling by {factor:.2f} per axis."
        )
        image = zoom(image, factor, order=1)
        roi = zoom(roi.astype(np.uint8), factor, order=0).astype(bool)

    if value_range is None:
        warn_once(
            "spectral_features: 'value_range' is not set; isovalues will be "
            "auto-scaled per image, which may make features incomparable across "
            "images. Pass a fixed value_range=(min, max) or call "
            "FeatureExtractor.fit() for dataset-level consistency.",
            stacklevel=3,
        )
        values = image[roi]
        lo, hi = (float(values.min()), float(values.max())) if values.size else (0.0, 0.0)
    else:
        if len(value_range) != 2:
            raise ValueError(f"value_range must have length 2, got {len(value_range)}.")
        lo, hi = float(value_range[0]), float(value_range[1])
    isovalues = np.linspace(lo, hi, n_isovalues)
    if filtration == 'superlevel':
        isovalues = isovalues[::-1]

    features: Dict[str, float] = OrderedDict()
    for i, c in enumerate(isovalues):
        region = roi & (image <= c if filtration == 'sublevel' else image >= c)
        l0_vals = np.zeros(n_eigenvalues)
        top_vals = np.zeros(n_eigenvalues)
        betti0 = 0
        if region.any():
            l0, l_top = big_laplacians(region)
            ev0, _ = _smallest_nonzero_eigenvalues(l0, n_eigenvalues)
            ev_top, betti0 = _smallest_nonzero_eigenvalues(l_top, n_eigenvalues)
            l0_vals[:ev0.size] = ev0
            top_vals[:ev_top.size] = ev_top
        features[f'big_laplacian_c{i}_betti0'] = float(betti0)
        for j in range(n_eigenvalues):
            features[f'big_laplacian_c{i}_L0_e{j}'] = float(l0_vals[j])
        for j in range(n_eigenvalues):
            features[f'big_laplacian_c{i}_Ltop_e{j}'] = float(top_vals[j])
    return features
