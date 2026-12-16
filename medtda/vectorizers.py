# This file contains code derived from:
# https://github.com/Cimagroup/vectorization-maps
#
# Original project licensed under the GNU General Public License v3.0 (GPL-3.0).
# Modifications have been made for this project.
#
# See the LICENSE file in the project root for the full GPL-3.0 license text.

"""
Vectorization methods for converting persistence diagrams to feature vectors.

This module provides multiple methods for converting persistence diagrams (barcodes)
into fixed-length feature vectors suitable for machine learning.

Available Methods
-----------------
- adaptive_template : Adaptive Template System (GMM-based elliptical features)
- atol : Automatic Topologically-Oriented Learning (KMeans quantization)
- betti_curve : Betti number evolution
- carlsson_coordinates : Carlsson algebraic coordinate invariants
- complex_polynomial : Complex polynomial coefficients from diagram roots
- entropy_summary : Entropy-based summary function
- euler_characteristic_curve : Alternating sum of Betti curves over all dimensions
- persistence_curve : Persistence curve framework (Chung & Lawson), optional Gaussian smoothing
- persistence_image : 2D image representation
- persistence_landscape : Piecewise-linear landscape functions
- persistence_lifespan : Normalized lifespan curve
- persistence_silhouette : Weighted silhouette representation
- persistence_stats : Comprehensive statistical features
- persistence_tropical_coordinates : Tropical polynomial features
- persistence_bow : Persistence bag-of-words (k-means codebook)
- persistence_vlad : Persistence VLAD (k-means codebook residuals)
- stable_persistence_bow : Stable persistence bag-of-words (GMM codebook)
- stable_persistence_vlad : Stable persistence VLAD (GMM codebook)
- template_function : Tent-grid template function features
- topological_vector : Sorted pairwise point signature (Carrière et al.)

Note
----
All methods support both snake_case names (e.g., 'persistence_stats') and 
PascalCase aliases (e.g., 'PersStats') for backward compatibility.
"""

from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from gudhi import representations
from scipy.special import logsumexp, ndtr
from sklearn.cluster import KMeans
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from .extra_gudhi import Entropy, Lifespan
from .base import warn_once as _warn_once
from .base import reset_warnings  # noqa: F401  (public alias: vectorizers.reset_warnings)


def _resolve_sample_range(
    sample_range: Optional[Sequence[float]],
    method_name: str,
) -> List[float]:
    """Validate sample_range or return [nan, nan] with a per-image scaling warning."""
    if sample_range is None:
        _warn_once(
            f"{method_name}: 'sample_range' is not set; domain will be auto-scaled "
            "per barcode, which may make features incomparable across images. "
            "Pass a fixed sample_range=(min, max) or call FeatureExtractor.fit() "
            "for dataset-level consistency.",
            stacklevel=3,
        )
        return [np.nan, np.nan]
    if len(sample_range) != 2:
        raise ValueError(
            f"sample_range must have length 2 (min, max), got length {len(sample_range)}."
        )
    return [float(sample_range[0]), float(sample_range[1])]


def _resolve_im_range(
    im_range: Optional[Sequence[float]],
    method_name: str,
) -> List[float]:
    """Validate im_range or return [nan]*4 with a per-image scaling warning."""
    if im_range is None:
        _warn_once(
            f"{method_name}: 'im_range' is not set; grid bounds will be auto-scaled "
            "per barcode, which may make features incomparable across images. "
            "Pass a fixed im_range=(b_min, b_max, p_min, p_max) or call "
            "FeatureExtractor.fit() for dataset-level consistency.",
            stacklevel=3,
        )
        return [np.nan, np.nan, np.nan, np.nan]
    if len(im_range) != 4:
        raise ValueError(
            "im_range must have length 4 (b_min, b_max, p_min, p_max), "
            f"got length {len(im_range)}."
        )
    return [float(v) for v in im_range]


def betti_curve(barcode, resolution=100, sample_range=None):
    """
    Compute Betti curve vectorization.
    
    The Betti curve represents the evolution of Betti numbers over the filtration.
    
    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    resolution : int, default=100
        Number of sample points for the curve.
    sample_range : sequence of float, optional
        Fixed filtration domain [x_min, x_max] for sampling. If None,
        auto-scales to the input barcode (with a warning).
        
    Returns
    -------
    numpy.ndarray
        Feature vector of length resolution.
    """
    resolved_range = _resolve_sample_range(sample_range, "betti_curve")
    if np.size(barcode) > 0:
        betti_curve_obj = representations.vector_methods.BettiCurve(
            resolution=resolution,
            sample_range=resolved_range,
        )
        feature_vector = betti_curve_obj.fit_transform([barcode])[0]
    else:
        feature_vector = np.zeros(resolution)

    return feature_vector


def entropy_summary(barcode, resolution=100, sample_range=None):
    """
    Compute entropy summary function vectorization.
    
    Based on persistence entropy, providing a statistical summary of the diagram.
    
    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    resolution : int, default=100
        Number of sample points.
    sample_range : sequence of float, optional
        Fixed filtration domain [x_min, x_max] for sampling. If None,
        auto-scales to the input barcode (with a warning).
        
    Returns
    -------
    numpy.ndarray
        Feature vector of length resolution.
    """
    resolved_range = _resolve_sample_range(sample_range, "entropy_summary")
    if hasattr(barcode, 'shape') and (barcode.shape[0]) > 1:
        ent = Entropy(
            mode='vector',
            resolution=resolution,
            normalized=False,
            sample_range=resolved_range,
        )
        feature_vector = ent.fit_transform([barcode]).flatten()
    else:
        feature_vector = np.zeros(resolution)

    return feature_vector


def _resolve_bandwidth(
    bandwidth: Union[float, str],
    barcode: np.ndarray,
    resolution: int,
    resolved_range: List[float],
) -> float:
    """Resolve numeric bandwidth or compute pixel-scaled 'auto' bandwidth."""
    if isinstance(bandwidth, str):
        if bandwidth != "auto":
            raise ValueError(
                f"bandwidth must be a positive number or 'auto', got {bandwidth!r}."
            )
        if not any(np.isnan(resolved_range)):
            b_span = abs(resolved_range[1] - resolved_range[0])
            p_span = abs(resolved_range[3] - resolved_range[2])
            span = max(b_span, p_span)
        elif np.size(barcode) > 0:
            lifespans = barcode[:, 1] - barcode[:, 0]
            span = max(float(np.ptp(barcode[:, 0])), float(np.ptp(lifespans)))
        else:
            span = 0.0
        return float(span / float(resolution)) if span > 0 else 0.2
    if isinstance(bandwidth, bool) or not isinstance(bandwidth, (int, float)) or bandwidth <= 0:
        raise ValueError(
            f"bandwidth must be a positive number or 'auto', got {bandwidth!r}."
        )
    return float(bandwidth)


def persistence_image(
    barcode,
    bandwidth: Union[float, str] = 0.2,
    resolution: int = 20,
    im_range=None,
):
    """
    Compute persistence image vectorization.
    
    Converts the persistence diagram into a 2D image representation.
    
    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    bandwidth : float or {'auto'}, default=0.2
        Bandwidth for Gaussian kernel. If 'auto', sets bandwidth to
        ``max(b_max - b_min, p_max - p_min) / resolution`` (one grid pixel).
    resolution : int, default=20
        Resolution of the image (creates resolution x resolution grid).
    im_range : sequence of float, optional
        Fixed 2D grid bounds [b_min, b_max, p_min, p_max] in birth-persistence
        coordinates. If None, auto-scales to the input barcode (with a warning).
        
    Returns
    -------
    numpy.ndarray
        Flattened feature vector of length resolution^2.
    """
    resolved_range = _resolve_im_range(im_range, "persistence_image")
    resolved_bw = _resolve_bandwidth(bandwidth, barcode, resolution, resolved_range)
    res = [resolution, resolution]
    if np.size(barcode) > 0:
        pers_img = representations.PersistenceImage(
            bandwidth=resolved_bw,
            resolution=res,
            im_range=resolved_range,
        )
        feature_vector = pers_img.fit_transform([barcode])[0]
    else:
        feature_vector = np.zeros(res[0] ** 2)

    return feature_vector


def persistence_landscape(barcode, resolution=100, num_landscapes=5, sample_range=None):
    """
    Compute persistence landscape vectorization.
    
    Represents the persistence diagram as a sequence of piecewise-linear functions.
    
    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    resolution : int, default=100
        Number of sample points per landscape.
    num_landscapes : int, default=5
        Number of landscape functions to compute.
    sample_range : sequence of float, optional
        Fixed filtration domain [x_min, x_max] for sampling. If None,
        auto-scales to the input barcode (with a warning).
        
    Returns
    -------
    numpy.ndarray
        Feature vector of length num_landscapes * resolution.
    """
    resolved_range = _resolve_sample_range(sample_range, "persistence_landscape")
    if np.size(barcode) > 0:
        pers_land = representations.Landscape(
            resolution=resolution,
            num_landscapes=num_landscapes,
            sample_range=resolved_range,
        )
        feature_vector = pers_land.fit_transform([barcode])[0]
    else:
        feature_vector = np.zeros(num_landscapes * resolution)

    return feature_vector


def persistence_lifespan(barcode, resolution=100, sample_range=None):
    """
    Compute persistence lifespan curve vectorization.
    
    Based on the normalized lifespan curve from persistence theory.
    
    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    resolution : int, default=100
        Number of sample points.
    sample_range : sequence of float, optional
        Fixed filtration domain [x_min, x_max] for sampling. If None,
        auto-scales to the input barcode (with a warning).
        
    Returns
    -------
    numpy.ndarray
        Feature vector of length resolution.
    """
    resolved_range = _resolve_sample_range(sample_range, "persistence_lifespan")
    if np.size(barcode) > 0:
        lfsp = Lifespan(resolution=resolution, sample_range=resolved_range)
        feature_vector = lfsp.fit_transform([barcode]).flatten()
    else:
        feature_vector = np.zeros(resolution)

    return feature_vector


def persistence_silhouette(barcode, resolution=100, weight=1, sample_range=None):
    """
    Compute persistence silhouette vectorization.
    
    A weighted summary of the persistence diagram.
    
    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    resolution : int, default=100
        Number of sample points.
    weight : float, default=1
        Weight parameter for silhouette computation.
    sample_range : sequence of float, optional
        Fixed filtration domain [x_min, x_max] for sampling. If None,
        auto-scales to the input barcode (with a warning).
        
    Returns
    -------
    numpy.ndarray
        Feature vector of length resolution.
    """
    resolved_range = _resolve_sample_range(sample_range, "persistence_silhouette")
    if np.size(barcode) > 0:
        pers_silhouette = representations.vector_methods.Silhouette(
            resolution=resolution,
            weight=lambda x: (x[1] - x[0]) ** weight,
            sample_range=resolved_range,
        )
        feature_vector = pers_silhouette.fit_transform([barcode])[0]
    else:
        feature_vector = np.zeros(resolution)

    return feature_vector


_PERSISTENCE_CURVES = (
    'betti', 'normalized_betti', 'betti_entropy',
    'life', 'normalized_life', 'life_entropy',
    'midlife', 'normalized_midlife', 'midlife_entropy',
)


def _curve_weights(clean: np.ndarray, curve: str) -> Optional[np.ndarray]:
    """Return per-point weights psi(b, d) for a persistence curve, or None if undefined."""
    n = clean.shape[0]
    if curve in ('betti', 'normalized_betti', 'betti_entropy'):
        if curve == 'betti':
            return np.ones(n)
        if curve == 'normalized_betti':
            return np.full(n, 1.0 / n)
        return np.full(n, np.log(n) / n)

    if 'midlife' in curve:
        if curve == 'midlife':
            return 0.5 * (clean[:, 0] + clean[:, 1])
        # Normalized and entropy forms use (b + d) / sum(b + d) as a proportion
        values = clean[:, 0] + clean[:, 1]
    else:
        values = clean[:, 1] - clean[:, 0]
        if curve == 'life':
            return values

    if np.any(values <= 0):
        return None
    p = values / np.sum(values)
    if curve.startswith('normalized'):
        return p
    return -p * np.log(p)


def persistence_curve(
    barcode: np.ndarray,
    curve: str = 'betti',
    resolution: int = 100,
    sample_range: Optional[Sequence[float]] = None,
    sigma: Optional[float] = None,
) -> np.ndarray:
    """
    Compute persistence curve vectorization.

    Implements the persistence curve framework of Chung and Lawson (2022):
    the curve value at filtration value t is ``sum psi(b, d)`` over the
    diagram points alive at t, i.e. with ``b <= t < d``. With ``sigma`` set,
    the hard window is replaced by the Gaussian persistence curve of Chung,
    Hull and Lawson (2020): ``sum psi(b, d) * Phi((t - b) / sigma) *
    Phi((d - t) / sigma)``, where Phi is the standard normal CDF.

    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    curve : str, default='betti'
        Choice of psi, following Table 1 of Chung and Lawson (2022), with n
        the number of points, ``L = sum(d - b)`` and ``M = sum(b + d)``:

        - ``'betti'``: 1 (Betti curve)
        - ``'normalized_betti'``: 1 / n
        - ``'betti_entropy'``: -(1 / n) log(1 / n)
        - ``'life'``: d - b (lifespan curve)
        - ``'normalized_life'``: (d - b) / L
        - ``'life_entropy'``: -((d - b) / L) log((d - b) / L)
        - ``'midlife'``: (b + d) / 2
        - ``'normalized_midlife'``: (b + d) / M
        - ``'midlife_entropy'``: -((b + d) / M) log((b + d) / M)
    resolution : int, default=100
        Number of sample points for the curve.
    sample_range : sequence of float, optional
        Fixed filtration domain [x_min, x_max] for sampling. If None,
        auto-scales to the input barcode (with a warning).
    sigma : float, optional
        Standard deviation of the Gaussian smoothing. If None, the
        unsmoothed curve is returned.

    Returns
    -------
    numpy.ndarray
        Feature vector of length resolution.

    Notes
    -----
    The normalized and entropy midlife curves need ``b + d > 0`` for every
    point, so that ``(b + d) / M`` is a proportion. This holds for
    non-negative filtration values (e.g. normalized intensities) but not
    always for CT Hounsfield units or superlevel filtrations, which use
    negated intensities. When it does not hold, a warning is issued once and
    a zero vector is returned.
    """
    if curve not in _PERSISTENCE_CURVES:
        raise ValueError(
            f"curve must be one of {', '.join(_PERSISTENCE_CURVES)}, got {curve!r}."
        )
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 1:
        raise ValueError(f"resolution must be a positive integer, got {resolution!r}.")
    if sigma is not None and not sigma > 0:
        raise ValueError(f"sigma must be positive or None, got {sigma!r}.")

    resolved_range = _resolve_sample_range(sample_range, "persistence_curve")
    clean = _clean_barcode(barcode)
    out = np.zeros(resolution, dtype=float)
    if clean.shape[0] == 0:
        return out

    weights = _curve_weights(clean, curve)
    if weights is None:
        _warn_once(
            f"persistence_curve: curve={curve!r} needs b + d > 0 (or d > b) for "
            "every bar; returning zeros. Use 'midlife' or a non-negative "
            "intensity range for these curves.",
            stacklevel=2,
        )
        return out

    lo, hi = resolved_range
    if np.isnan(lo):
        lo = float(np.min(clean[:, 0]))
    if np.isnan(hi):
        hi = float(np.max(clean[:, 1]))
    t = np.linspace(lo, hi, resolution)

    if sigma is None:
        return _alive_sum(clean, weights, t)

    # Points are processed in blocks to keep memory at O(block * resolution).
    block = max(1, 2_000_000 // resolution)
    for start_idx in range(0, clean.shape[0], block):
        part = clean[start_idx:start_idx + block]
        window = (ndtr((t - part[:, :1]) / sigma)
                  * ndtr((part[:, 1:] - t) / sigma))
        out += weights[start_idx:start_idx + block] @ window
    return out


def _alive_sum(clean: np.ndarray, weights: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Return sum of weights over bars with b <= t < d at each (sorted) sample t."""
    # Each bar adds its weight from the first sample with t >= b up to
    # (not including) the first sample with t >= d.
    n_samples = t.shape[0]
    start = np.searchsorted(t, clean[:, 0], side='left')
    stop = np.searchsorted(t, clean[:, 1], side='left')
    delta = (np.bincount(start, weights=weights, minlength=n_samples + 1)
             - np.bincount(stop, weights=weights, minlength=n_samples + 1))
    return np.cumsum(delta)[:n_samples]


def euler_characteristic_curve(
    barcodes: Dict[str, np.ndarray],
    resolution: int = 100,
    sample_range: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """
    Compute Euler characteristic curve vectorization.

    The Euler characteristic curve is the alternating sum of the Betti curves
    of all homology dimensions, ``chi(t) = sum_k (-1)^k beta_k(t)``, where
    ``beta_k(t)`` counts the bars of dimension k with ``b <= t < d``
    (Richardson and Werman, 2014; Chung and Lawson, 2022, Remark 5). Unlike
    the other methods, it combines all dimensions into one curve.

    Parameters
    ----------
    barcodes : dict of str to numpy.ndarray
        Barcode dictionary mapping dimension keys (``'H0'``, ``'H1'``, ...)
        to n x 2 arrays (birth, death).
    resolution : int, default=100
        Number of sample points for the curve.
    sample_range : sequence of float, optional
        Fixed filtration domain [x_min, x_max] for sampling. If None,
        auto-scales to the input barcodes (with a warning).

    Returns
    -------
    numpy.ndarray
        Feature vector of length resolution.

    Notes
    -----
    The curve equals the Euler characteristic of the sublevel sets only when
    all homology dimensions are computed (``max_dimension=-1``, the default).
    Bars that never die are capped at the image maximum by the persistent
    homology step, so a sample exactly at that maximum does not count them.
    """
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 1:
        raise ValueError(f"resolution must be a positive integer, got {resolution!r}.")
    if not isinstance(barcodes, dict):
        raise ValueError(
            "euler_characteristic_curve needs a dictionary of barcodes for all "
            f"homology dimensions (e.g. {{'H0': ..., 'H1': ...}}), got {type(barcodes).__name__}."
        )

    resolved_range = _resolve_sample_range(sample_range, "euler_characteristic_curve")
    cleaned = {}
    for key, barcode in barcodes.items():
        if not (isinstance(key, str) and key[:1] == 'H' and key[1:].isdigit()):
            raise ValueError(
                f"Barcode keys must look like 'H0', 'H1', ...; got {key!r}."
            )
        cleaned[int(key[1:])] = _clean_barcode(barcode)

    out = np.zeros(resolution, dtype=float)
    non_empty = [bc for bc in cleaned.values() if bc.shape[0] > 0]
    if not non_empty:
        return out

    lo, hi = resolved_range
    if np.isnan(lo):
        lo = float(min(np.min(bc[:, 0]) for bc in non_empty))
    if np.isnan(hi):
        hi = float(max(np.max(bc[:, 1]) for bc in non_empty))
    t = np.linspace(lo, hi, resolution)

    for dim, clean in cleaned.items():
        if clean.shape[0] > 0:
            sign = -1.0 if dim % 2 else 1.0
            out += _alive_sum(clean, np.full(clean.shape[0], sign), t)
    return out


def persistence_stats(barcode):
    """
    Compute statistical summary of persistence diagram.
    
    Computes comprehensive statistics including mean, std, median, IQR, percentiles
    for births, deaths, midpoints, and lifespans, plus total bar count and entropy.
    
    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
        
    Returns
    -------
    dict
        Feature dictionary with 38 statistical features::

            ['births_mean', 'births_std', 'births_median', 'births_iqr', 'births_range', 'births_p10',
             'births_p25', 'births_p75', 'births_p90', 'deaths_mean', 'deaths_std', 'deaths_median',
             'deaths_iqr', 'deaths_range', 'deaths_p10', 'deaths_p25', 'deaths_p75', 'deaths_p90',
             'midpoints_mean', 'midpoints_std', 'midpoints_median', 'midpoints_iqr', 'midpoints_range',
             'midpoints_p10', 'midpoints_p25', 'midpoints_p75', 'midpoints_p90', 'lifespans_mean',
             'lifespans_std', 'lifespans_median', 'lifespans_iqr', 'lifespans_range', 'lifespans_p10',
             'lifespans_p25', 'lifespans_p75', 'lifespans_p90', 'count', 'entropy']
    Notes
    -----
    Features include (in order):

    - Birth stats: mean, std, median, IQR, range, percentiles (10,25,75,90)
    - Death stats: mean, std, median, IQR, range, percentiles (10,25,75,90)
    - Midpoint stats: mean, std, median, IQR, range, percentiles (10,25,75,90)
    - Lifespan stats: mean, std, median, IQR, range, percentiles (10,25,75,90)
    - Bar count, persistence entropy
    """
    feature_dict = {
        'births_mean': 0, 'births_std': 0, 'births_median': 0, 'births_iqr': 0, 
        'births_range': 0, 'births_p10': 0, 'births_p25': 0, 'births_p75': 0, 'births_p90': 0,
        'deaths_mean': 0, 'deaths_std': 0, 'deaths_median': 0, 'deaths_iqr': 0,
        'deaths_range': 0, 'deaths_p10': 0, 'deaths_p25': 0, 'deaths_p75': 0, 'deaths_p90': 0,
        'midpoints_mean': 0, 'midpoints_std': 0, 'midpoints_median': 0, 'midpoints_iqr': 0,
        'midpoints_range': 0, 'midpoints_p10': 0, 'midpoints_p25': 0, 'midpoints_p75': 0, 'midpoints_p90': 0,
        'lifespans_mean': 0, 'lifespans_std': 0, 'lifespans_median': 0, 'lifespans_iqr': 0,
        'lifespans_range': 0, 'lifespans_p10': 0, 'lifespans_p25': 0, 'lifespans_p75': 0, 'lifespans_p90': 0,
        'count': 0, 'entropy': 0
    }
    
    if np.size(barcode) > 0:
        # Birth statistics
        births_mean, deaths_mean = np.mean(barcode, axis=0)
        births_std, deaths_std = np.std(barcode, axis=0)
        births_median, deaths_median = np.median(barcode, axis=0)
        births_iqr, deaths_iqr = np.subtract(*np.percentile(barcode, [75, 25], axis=0))
        births_range, deaths_range = np.max(barcode, axis=0) - np.min(barcode, axis=0)
        births_p10, deaths_p10 = np.percentile(barcode, 10, axis=0)
        births_p25, deaths_p25 = np.percentile(barcode, 25, axis=0)
        births_p75, deaths_p75 = np.percentile(barcode, 75, axis=0)
        births_p90, deaths_p90 = np.percentile(barcode, 90, axis=0)

        # Midpoint statistics
        avg_barcodes = (barcode[:, 1] + barcode[:, 0]) / 2
        midpoints_mean = np.mean(avg_barcodes)
        midpoints_std = np.std(avg_barcodes)
        midpoints_median = np.median(avg_barcodes)
        midpoints_iqr = np.subtract(*np.percentile(avg_barcodes, [75, 25]))
        midpoints_range = np.max(avg_barcodes) - np.min(avg_barcodes)
        midpoints_p10 = np.percentile(avg_barcodes, 10)
        midpoints_p25 = np.percentile(avg_barcodes, 25)
        midpoints_p75 = np.percentile(avg_barcodes, 75)
        midpoints_p90 = np.percentile(avg_barcodes, 90)

        # Lifespan statistics
        diff_barcode = np.subtract(
            [i[1] for i in barcode],
            [i[0] for i in barcode]
        )
        diff_barcode = np.absolute(diff_barcode)
        lifespans_mean = np.mean(diff_barcode)
        lifespans_std = np.std(diff_barcode)
        lifespans_median = np.median(diff_barcode)
        lifespans_iqr = np.subtract(*np.percentile(diff_barcode, [75, 25]))
        lifespans_range = np.max(diff_barcode) - np.min(diff_barcode)
        lifespans_p10 = np.percentile(diff_barcode, 10)
        lifespans_p25 = np.percentile(diff_barcode, 25)
        lifespans_p75 = np.percentile(diff_barcode, 75)
        lifespans_p90 = np.percentile(diff_barcode, 90)

        # Count and entropy
        count = len(diff_barcode)
        ent = Entropy()
        entropy = ent.fit_transform([barcode])[0][0]

        feature_dict.update({
            'births_mean': births_mean, 'births_std': births_std, 'births_median': births_median,
            'births_iqr': births_iqr, 'births_range': births_range, 'births_p10': births_p10,
            'births_p25': births_p25, 'births_p75': births_p75, 'births_p90': births_p90,
            'deaths_mean': deaths_mean, 'deaths_std': deaths_std, 'deaths_median': deaths_median,
            'deaths_iqr': deaths_iqr, 'deaths_range': deaths_range, 'deaths_p10': deaths_p10,
            'deaths_p25': deaths_p25, 'deaths_p75': deaths_p75, 'deaths_p90': deaths_p90,
            'midpoints_mean': midpoints_mean, 'midpoints_std': midpoints_std, 'midpoints_median': midpoints_median,
            'midpoints_iqr': midpoints_iqr, 'midpoints_range': midpoints_range, 'midpoints_p10': midpoints_p10,
            'midpoints_p25': midpoints_p25, 'midpoints_p75': midpoints_p75, 'midpoints_p90': midpoints_p90,
            'lifespans_mean': lifespans_mean, 'lifespans_std': lifespans_std, 'lifespans_median': lifespans_median,
            'lifespans_iqr': lifespans_iqr, 'lifespans_range': lifespans_range, 'lifespans_p10': lifespans_p10,
            'lifespans_p25': lifespans_p25, 'lifespans_p75': lifespans_p75, 'lifespans_p90': lifespans_p90,
            'count': count, 'entropy': entropy
        })

    # Replace non-finite values with 0
    for key in feature_dict:
        if not np.isfinite(feature_dict[key]):
            feature_dict[key] = 0

    return feature_dict


def persistence_tropical_coordinates(barcode, r=28):
    """
    Compute tropical coordinate vectorization.
    
    Uses tropical polynomial invariants to create a feature vector.
    
    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    r : float, default=28
        Parameter for tropical coordinate computation.
        
    Returns
    -------
    numpy.ndarray
        Feature vector with 7 tropical coordinate features.
    """
    feature_vector = np.zeros(7)
    if np.size(barcode) > 0:
        # Change the deaths by the lifetime
        new_barcode = deepcopy(barcode)
        new_barcode[:, 1] = new_barcode[:, 1] - new_barcode[:, 0]
        # Sort them so the bars with the longest lifetime appears first
        new_barcode = new_barcode[np.argsort(-new_barcode[:, 1])]
        # Write the output of the selected polynomials
        feature_vector[0] = new_barcode[0, 1]
        if barcode.shape[0] > 1:
            feature_vector[1] = new_barcode[0, 1] + new_barcode[1, 1]
            if barcode.shape[0] > 2:
                feature_vector[2] = new_barcode[0, 1] + new_barcode[1, 1] + new_barcode[2, 1]
                if barcode.shape[0] > 3:
                    feature_vector[3] = new_barcode[0, 1] + new_barcode[1, 1] + new_barcode[2, 1] + new_barcode[3, 1]
        feature_vector[4] = sum(new_barcode[:, 1])
        # In each row, take the minimum between the birth time and r*lifetime
        aux_array = np.array(list(map(lambda x: min(r * x[1], x[0]), new_barcode)))
        feature_vector[5] = sum(aux_array)
        M = max(aux_array + new_barcode[:, 1])
        feature_vector[6] = sum(M - (aux_array + new_barcode[:, 1]))

    return feature_vector


def carlsson_coordinates(
    barcode: np.ndarray,
    num_coordinates: int = 5,
) -> np.ndarray:
    """
    Compute Carlsson algebraic coordinate vectorization.

    Computes the five algebraic polynomial invariants over birth, death, and
    lifespan values of a persistence diagram (Adcock et al., 2016; Khasawneh
    et al., 2018) using NumPy without external dependencies.

    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    num_coordinates : int, default=5
        Number of Carlsson coordinates to return (1 to 5).

    Returns
    -------
    numpy.ndarray
        Feature vector of length ``num_coordinates``.
    """
    if isinstance(num_coordinates, bool) or not isinstance(num_coordinates, int) or not (1 <= num_coordinates <= 5):
        raise ValueError(
            f"num_coordinates must be an integer between 1 and 5, got {num_coordinates!r}."
        )

    coords = np.zeros(5, dtype=float)
    if np.size(barcode) > 0:
        clean = barcode[barcode[:, 0] != barcode[:, 1]]
        if np.size(clean) > 0:
            births = clean[:, 0]
            deaths = clean[:, 1]
            lifespans = deaths - births
            d_diff = np.max(deaths) - deaths
            coords[0] = np.sum(births * lifespans)
            coords[1] = np.sum(d_diff * lifespans)
            coords[2] = np.sum((births ** 2) * (lifespans ** 4))
            coords[3] = np.sum((d_diff ** 2) * (lifespans ** 4))
            coords[4] = np.max(lifespans)

    return coords[:num_coordinates]


def complex_polynomial(
    barcode: np.ndarray,
    threshold: int = 10,
    polynomial_type: str = 'R',
) -> np.ndarray:
    """
    Compute complex polynomial vectorization.

    Maps persistence diagram points to roots of a complex polynomial using
    GUDHI's ``ComplexPolynomial`` representation and returns interleaved
    real and imaginary coefficients.

    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    threshold : int, default=10
        Number of largest-degree complex coefficients to keep. Output length
        is ``2 * threshold``.
    polynomial_type : {'R', 'S', 'T'}, default='R'
        Root transformation type supported by GUDHI (``'R'``, ``'S'``, or ``'T'``).

    Returns
    -------
    numpy.ndarray
        Real feature vector of length ``2 * threshold`` with interleaved
        ``(real, imag)`` coefficient pairs.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 1:
        raise ValueError(f"threshold must be a positive integer, got {threshold!r}.")
    if polynomial_type not in ('R', 'S', 'T'):
        raise ValueError(
            f"polynomial_type must be one of 'R', 'S', 'T', got {polynomial_type!r}."
        )

    if np.size(barcode) > 0:
        clean = barcode[barcode[:, 0] != barcode[:, 1]]
        if np.size(clean) > 0:
            cp = representations.vector_methods.ComplexPolynomial(
                polynomial_type=polynomial_type,
                threshold=threshold,
            )
            coeffs = cp.fit_transform([clean])[0]
            return np.column_stack((coeffs.real, coeffs.imag)).ravel().astype(float)

    return np.zeros(2 * threshold, dtype=float)


def _clean_barcode(barcode: np.ndarray) -> np.ndarray:
    """Return finite off-diagonal barcode points as an (n, 2) float64 array."""
    if np.size(barcode) == 0:
        return np.empty((0, 2), dtype=float)
    arr = np.asarray(barcode, dtype=float)
    mask = (arr[:, 0] != arr[:, 1]) & np.all(np.isfinite(arr), axis=1)
    return arr[mask]


def _top_pair_values(
    points: np.ndarray,
    half_life: np.ndarray,
    counts: np.ndarray,
    k: int,
) -> np.ndarray:
    """
    Return the k largest pair values min(||x - y||_inf, h_x, h_y), zero-padded.

    ``points`` are distinct diagram points and ``counts`` their multiplicities;
    a pair of distinct points occurs ``counts[i] * counts[j]`` times, and pairs
    of identical points have value 0.
    """
    n = points.shape[0]
    best_vals: np.ndarray = np.empty(0, dtype=float)
    best_wts: np.ndarray = np.empty(0, dtype=np.int64)
    # Rows are processed in blocks so memory stays O(block * n) for large n.
    block = max(1, 2_000_000 // max(n, 1))
    cols = np.arange(n)
    for start in range(0, n - 1, block):
        rows = np.arange(start, min(start + block, n - 1))
        diff = np.abs(points[rows, None, :] - points[None, :, :]).max(axis=2)
        values = np.minimum(diff, np.minimum(half_life[rows, None], half_life[None, :]))
        upper = cols[None, :] > rows[:, None]
        weights = np.minimum(counts[rows, None] * counts[None, :], k)
        best_vals = np.concatenate((best_vals, values[upper]))
        best_wts = np.concatenate((best_wts, weights[upper]))
        # Each entry occurs at least once, so the k largest entries suffice.
        if best_vals.size > k:
            keep = np.argpartition(best_vals, best_vals.size - k)[-k:]
            best_vals, best_wts = best_vals[keep], best_wts[keep]
    order = np.argsort(best_vals)[::-1]
    top = np.repeat(best_vals[order], best_wts[order])[:k]
    out = np.zeros(k, dtype=float)
    out[:top.size] = top
    return out


def topological_vector(
    barcode: np.ndarray,
    threshold: int = 10,
) -> np.ndarray:
    """
    Compute topological vector vectorization.

    Implements the stable topological signature of Carrière, Oudot and
    Ovsjanikov (2015): for every pair of diagram points x, y the value
    ``min(||x - y||_inf, d(x, diagonal), d(y, diagonal))`` is computed and the
    ``threshold`` largest values are returned in decreasing order. Only the
    most persistent points are paired, so memory stays small for diagrams
    with many bars, unlike the full pairwise matrix used by GUDHI's
    ``TopologicalVector``.

    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    threshold : int, default=10
        Number of pair values to keep (output vector length).

    Returns
    -------
    numpy.ndarray
        Feature vector of length ``threshold`` in decreasing order, zero-padded
        when the diagram has fewer than ``threshold`` point pairs.

    Notes
    -----
    A pair that includes a point outside the m most persistent points has a
    value of at most the (m+1)-th largest distance to the diagonal. The top m
    points are therefore enough once the ``threshold``-th largest value among
    them reaches that bound; m is doubled until this holds, so the result is
    exact. Repeated points, common for integer-valued images, are merged and
    counted, since a pair of identical points has value 0.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 1:
        raise ValueError(f"threshold must be a positive integer, got {threshold!r}.")

    clean = _clean_barcode(barcode)
    if clean.shape[0] < 2:
        return np.zeros(threshold, dtype=float)

    points, counts = np.unique(clean, axis=0, return_counts=True)
    n_points = points.shape[0]
    if n_points < 2:
        return np.zeros(threshold, dtype=float)

    half_life = 0.5 * (points[:, 1] - points[:, 0])
    order = np.argsort(half_life, kind='stable')[::-1]
    points, counts, half_life = points[order], counts[order], half_life[order]

    m = 2
    while m * (m - 1) // 2 < threshold:
        m += 1
    while True:
        m = min(m, n_points)
        top = _top_pair_values(points[:m], half_life[:m], counts[:m], threshold)
        if m == n_points or top[-1] >= half_life[m]:
            return top
        m *= 2


def fit_atol(
    barcodes_list: Sequence[np.ndarray],
    n_clusters: int = 2,
    random_state: int = 1,
) -> Optional[Any]:
    """
    Fit an ATOL vectorization model across a collection of barcodes.

    Parameters
    ----------
    barcodes_list : sequence of numpy.ndarray
        Training persistence diagrams.
    n_clusters : int, default=2
        Number of KMeans clusters (output vector length).
    random_state : int, default=1
        Random seed for KMeans.

    Returns
    -------
    gudhi.representations.vector_methods.Atol or None
        Fitted ATOL model, or None if all barcodes are empty.
    """
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters < 1:
        raise ValueError(f"n_clusters must be a positive integer, got {n_clusters!r}.")

    cleaned = [_clean_barcode(bc) for bc in barcodes_list]
    non_empty = [bc for bc in cleaned if len(bc) > 0]
    total_points = sum(len(bc) for bc in non_empty)
    if total_points == 0:
        return None

    effective_k = min(n_clusters, total_points)
    qt = KMeans(n_clusters=effective_k, random_state=random_state, n_init='auto')
    model = representations.vector_methods.Atol(quantiser=qt)
    model.fit(non_empty)
    return model


def atol(
    barcode: np.ndarray,
    n_clusters: int = 2,
    fitted_model: Optional[Any] = None,
    random_state: int = 1,
) -> np.ndarray:
    """
    Compute ATOL (Automatic Topologically-Oriented Learning) vectorization.

    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    n_clusters : int, default=2
        Number of clusters (feature vector length).
    fitted_model : gudhi.representations.vector_methods.Atol, optional
        Pre-fitted ATOL model from ``fit_atol()`` or ``FeatureExtractor.fit()``.
        If None, fits on the input barcode with a warning.
    random_state : int, default=1
        Random seed when fitting on a single barcode.

    Returns
    -------
    numpy.ndarray
        Feature vector of length ``n_clusters``.
    """
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters < 1:
        raise ValueError(f"n_clusters must be a positive integer, got {n_clusters!r}.")

    clean = _clean_barcode(barcode)
    if fitted_model is None:
        _warn_once(
            "atol: 'fitted_model' is not set; fitting KMeans on a single barcode, "
            "which may make features incomparable across images. Call "
            "FeatureExtractor.fit() for dataset-level consistency.",
            stacklevel=2,
        )
        if len(clean) == 0:
            return np.zeros(n_clusters, dtype=float)
        fitted_model = fit_atol([clean], n_clusters=n_clusters, random_state=random_state)

    if len(clean) == 0 or fitted_model is None:
        return np.zeros(n_clusters, dtype=float)

    vec = np.asarray(fitted_model.transform([clean])[0], dtype=float)
    if len(vec) < n_clusters:
        out = np.zeros(n_clusters, dtype=float)
        out[:len(vec)] = vec
        return out
    return vec[:n_clusters]


def fit_template_function(
    barcodes_list: Sequence[np.ndarray],
    d: int = 5,
    padding: float = 0.05,
) -> Optional[Tuple[np.ndarray, float]]:
    """
    Fit tent-grid centers and step size for Template Function vectorization.

    Parameters
    ----------
    barcodes_list : sequence of numpy.ndarray
        Training persistence diagrams.
    d : int, default=5
        Grid resolution parameter; produces ``(d - 1)^2`` tent centers.
    padding : float, default=0.05
        Margin added around birth-lifespan bounds.

    Returns
    -------
    tuple of (numpy.ndarray, float) or None
        ``(centers, delta)`` where ``centers`` has shape ``((d - 1)^2, 2)``,
        or None if all barcodes are empty.
    """
    if isinstance(d, bool) or not isinstance(d, int) or d < 2:
        raise ValueError(f"d must be an integer >= 2, got {d!r}.")

    cleaned = [_clean_barcode(bc) for bc in barcodes_list]
    non_empty = [bc for bc in cleaned if len(bc) > 0]
    if not non_empty:
        return None

    all_pts = np.vstack(non_empty)
    births = all_pts[:, 0]
    lifespans = all_pts[:, 1] - all_pts[:, 0]

    b_min = float(np.min(births)) - padding
    b_max = float(np.max(births)) + padding
    l_min = float(np.min(lifespans)) - padding
    l_max = float(np.max(lifespans)) + padding

    b_step = (b_max - b_min) / (d + 1)
    l_step = (l_max - l_min) / (d + 1)
    delta = max(b_step, l_step, 1e-12)

    b_coords = [b_min + b_step * i for i in range(1, d)]
    l_coords = [l_min + l_step * i for i in range(1, d)]
    gx, gy = np.meshgrid(b_coords, l_coords)
    centers = np.column_stack((gx.ravel(), gy.ravel()))
    return centers, float(delta)


def template_function(
    barcode: np.ndarray,
    d: int = 5,
    padding: float = 0.05,
    centers: Optional[np.ndarray] = None,
    delta: Optional[float] = None,
) -> np.ndarray:
    """
    Compute Template Function (tent-grid) vectorization.

    Evaluates ``(d - 1)^2`` compactly supported tent functions over
    birth-lifespan coordinates.

    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    d : int, default=5
        Grid resolution parameter; output length is ``(d - 1)^2``.
    padding : float, default=0.05
        Margin added around birth-lifespan bounds when fitting.
    centers : numpy.ndarray, optional
        Pre-fitted tent centers of shape ``((d - 1)^2, 2)``.
    delta : float, optional
        Pre-fitted tent support radius.

    Returns
    -------
    numpy.ndarray
        Feature vector of length ``(d - 1)^2``.
    """
    if isinstance(d, bool) or not isinstance(d, int) or d < 2:
        raise ValueError(f"d must be an integer >= 2, got {d!r}.")

    n_features = (d - 1) ** 2
    clean = _clean_barcode(barcode)

    if centers is None or delta is None:
        _warn_once(
            "template_function: 'centers'/'delta' are not set; fitting grid on a "
            "single barcode, which may make features incomparable across images. "
            "Call FeatureExtractor.fit() for dataset-level consistency.",
            stacklevel=2,
        )
        if len(clean) == 0:
            return np.zeros(n_features, dtype=float)
        fitted = fit_template_function([clean], d=d, padding=padding)
        if fitted is None:
            return np.zeros(n_features, dtype=float)
        centers, delta = fitted

    if len(clean) == 0:
        return np.zeros(len(centers), dtype=float)

    bl = np.column_stack((clean[:, 0], clean[:, 1] - clean[:, 0]))
    dist = np.maximum(
        np.abs(bl[:, None, 0] - centers[None, :, 0]),
        np.abs(bl[:, None, 1] - centers[None, :, 1]),
    )
    vals = np.maximum(0.0, 1.0 - dist / delta)
    return np.sum(vals, axis=0).astype(float)


def fit_adaptive_template(
    barcodes_list: Sequence[np.ndarray],
    n_components: int = 25,
    random_state: int = 1,
) -> List[Dict[str, np.ndarray]]:
    """
    Fit an Adaptive Template System (Bayesian GMM ellipses) across barcodes.

    Parameters
    ----------
    barcodes_list : sequence of numpy.ndarray
        Training persistence diagrams.
    n_components : int, default=25
        Maximum number of GMM components (feature vector length).
    random_state : int, default=1
        Random seed for BayesianGaussianMixture.

    Returns
    -------
    list of dict
        Fitted ellipse parameters (``mean``, ``axis``, ``rotation``).
    """
    if isinstance(n_components, bool) or not isinstance(n_components, int) or n_components < 1:
        raise ValueError(f"n_components must be a positive integer, got {n_components!r}.")

    cleaned = [_clean_barcode(bc) for bc in barcodes_list]
    non_empty = [bc for bc in cleaned if len(bc) > 0]
    if not non_empty:
        return []

    pooled = np.vstack(non_empty)
    effective_n = min(n_components, len(pooled))
    bgm = BayesianGaussianMixture(
        n_components=effective_n,
        covariance_type='full',
        max_iter=1000,
        random_state=random_state,
    )
    bgm.fit(pooled)

    ellipses: List[Dict[str, np.ndarray]] = []
    for i in range(len(bgm.means_)):
        eigvals, eigvecs = np.linalg.eigh(bgm.covariances_[i])
        axis = 3.0 * np.sqrt(np.maximum(eigvals, 1e-12))
        ellipses.append({
            'mean': np.asarray(bgm.means_[i], dtype=float),
            'axis': np.asarray(axis, dtype=float),
            'rotation': np.asarray(eigvecs, dtype=float),
        })
    return ellipses


def adaptive_template(
    barcode: np.ndarray,
    n_components: int = 25,
    fitted_ellipses: Optional[List[Dict[str, np.ndarray]]] = None,
    random_state: int = 1,
) -> np.ndarray:
    """
    Compute Adaptive Template System (ATS) vectorization.

    Evaluates compactly supported elliptical bump functions learned via
    Bayesian Gaussian Mixture Modeling.

    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    n_components : int, default=25
        Number of GMM components (output vector length).
    fitted_ellipses : list of dict, optional
        Pre-fitted ellipse parameters from ``fit_adaptive_template()`` or
        ``FeatureExtractor.fit()``. If None, fits on the input barcode with a warning.
    random_state : int, default=1
        Random seed when fitting on a single barcode.

    Returns
    -------
    numpy.ndarray
        Feature vector of length ``n_components``.
    """
    if isinstance(n_components, bool) or not isinstance(n_components, int) or n_components < 1:
        raise ValueError(f"n_components must be a positive integer, got {n_components!r}.")

    clean = _clean_barcode(barcode)
    if fitted_ellipses is None:
        _warn_once(
            "adaptive_template: 'fitted_ellipses' is not set; fitting GMM on a "
            "single barcode, which may make features incomparable across images. "
            "Call FeatureExtractor.fit() for dataset-level consistency.",
            stacklevel=2,
        )
        if len(clean) == 0:
            return np.zeros(n_components, dtype=float)
        fitted_ellipses = fit_adaptive_template(
            [clean], n_components=n_components, random_state=random_state
        )

    out = np.zeros(n_components, dtype=float)
    if len(clean) == 0 or not fitted_ellipses:
        return out

    for idx, ell in enumerate(fitted_ellipses[:n_components]):
        centered = clean - ell['mean']
        proj = centered @ ell['rotation']
        mahal_sq = np.sum((proj / ell['axis']) ** 2, axis=1)
        out[idx] = float(np.sum(np.maximum(0.0, 1.0 - mahal_sq)))

    return out


def _to_birth_persistence(clean: np.ndarray) -> np.ndarray:
    """Convert (birth, death) points to (birth, persistence) coordinates."""
    return np.column_stack((clean[:, 0], clean[:, 1] - clean[:, 0]))


def _persistence_weight(persistence: np.ndarray, weight_range: Sequence[float]) -> np.ndarray:
    """Piecewise-linear weight w_{a,b} of Zielinski et al. (2021), Eq. (2)."""
    a, b = weight_range
    if b <= a:
        return (persistence >= b).astype(float)
    return np.clip((persistence - a) / (b - a), 0.0, 1.0)


def _validate_codebook_args(n_words: int, n_samples: int) -> None:
    if isinstance(n_words, bool) or not isinstance(n_words, int) or n_words < 1:
        raise ValueError(f"n_words must be a positive integer, got {n_words!r}.")
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError(f"n_samples must be a positive integer, got {n_samples!r}.")


def fit_persistence_codebook(
    barcodes_list: Sequence[np.ndarray],
    kind: str = 'kmeans',
    n_words: int = 10,
    n_samples: int = 10000,
    weighted_sampling: bool = True,
    random_state: int = 1,
) -> Optional[Dict[str, Any]]:
    """
    Fit a persistence codebook across a collection of barcodes.

    Follows Zielinski et al. (2021), Sections 3.1-3.2: all diagrams are merged
    into one consolidated diagram in (birth, persistence) coordinates, up to
    ``n_samples`` points are sub-sampled (with probability proportional to the
    weight ``w_{a,b}`` of their persistence when ``weighted_sampling`` is
    True, where a and b are the 0.05 and 0.95 persistence quantiles), and the
    codewords are obtained by k-means or a Gaussian mixture model.

    Parameters
    ----------
    barcodes_list : sequence of numpy.ndarray
        Training persistence diagrams (birth, death).
    kind : {'kmeans', 'gmm'}, default='kmeans'
        Clustering used for the codebook: k-means for ``persistence_bow`` and
        ``persistence_vlad``, GMM for the stable variants.
    n_words : int, default=10
        Codebook size (number of codewords).
    n_samples : int, default=10000
        Maximum number of consolidated points used for clustering.
    weighted_sampling : bool, default=True
        Sub-sample points with probability proportional to their persistence
        weight instead of uniformly.
    random_state : int, default=1
        Random seed for sub-sampling and clustering.

    Returns
    -------
    dict or None
        Codebook with keys ``'kind'``, ``'centers'`` (k x 2), ``'weights'``
        (k,), ``'covariances'`` (k x 2 x 2, GMM only) and ``'weight_range'``
        (a, b); k may be smaller than ``n_words`` for small training sets.
        None if all barcodes are empty.
    """
    if kind not in ('kmeans', 'gmm'):
        raise ValueError(f"kind must be 'kmeans' or 'gmm', got {kind!r}.")
    _validate_codebook_args(n_words, n_samples)

    cleaned = [_clean_barcode(bc) for bc in barcodes_list]
    non_empty = [_to_birth_persistence(bc) for bc in cleaned if len(bc) > 0]
    if not non_empty:
        return None
    points = np.vstack(non_empty)

    weight_range = [float(v) for v in np.quantile(points[:, 1], [0.05, 0.95])]
    rng = np.random.default_rng(random_state)
    if weighted_sampling:
        w = _persistence_weight(points[:, 1], weight_range)
        candidates = np.flatnonzero(w > 0)
        if len(candidates) > n_samples:
            p = w[candidates] / np.sum(w[candidates])
            candidates = rng.choice(candidates, size=n_samples, replace=False, p=p)
    else:
        candidates = np.arange(len(points))
        if len(candidates) > n_samples:
            candidates = rng.choice(candidates, size=n_samples, replace=False)
    sample = points[candidates]

    k = min(n_words, len(np.unique(sample, axis=0)))
    codebook: Dict[str, Any] = {'kind': kind, 'weight_range': weight_range}
    if kind == 'kmeans':
        km = KMeans(n_clusters=k, random_state=random_state, n_init='auto').fit(sample)
        codebook['centers'] = km.cluster_centers_
        codebook['weights'] = np.bincount(km.labels_, minlength=k) / len(sample)
    else:
        gmm = GaussianMixture(
            n_components=k, covariance_type='full', random_state=random_state
        ).fit(sample)
        codebook['centers'] = gmm.means_
        codebook['weights'] = gmm.weights_
        codebook['covariances'] = gmm.covariances_
    return codebook


def _resolve_codebook(
    method_name: str,
    clean: np.ndarray,
    codebook: Optional[Dict[str, Any]],
    kind: str,
    n_words: int,
    n_samples: int,
    weighted_sampling: bool,
    random_state: int,
) -> Optional[Dict[str, Any]]:
    """Return a codebook of the right kind, fitting on this barcode if none is given."""
    if codebook is None:
        _warn_once(
            f"{method_name}: 'codebook' is not set; fitting it on a single barcode, "
            "which may make features incomparable across images. Call "
            "FeatureExtractor.fit() for dataset-level consistency.",
            stacklevel=3,
        )
        if len(clean) == 0:
            return None
        return fit_persistence_codebook(
            [clean], kind=kind, n_words=n_words, n_samples=n_samples,
            weighted_sampling=weighted_sampling, random_state=random_state,
        )
    if codebook.get('kind') != kind:
        raise ValueError(
            f"{method_name} needs a '{kind}' codebook, got {codebook.get('kind')!r}."
        )
    return codebook


def _nearest_codeword(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    dist = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    return np.argmin(dist, axis=1)


def _gmm_log_densities(points: np.ndarray, codebook: Dict[str, Any]) -> np.ndarray:
    """Return log N(x_t; mu_i, Sigma_i) as an (n_points, k) array."""
    centers, covs = codebook['centers'], codebook['covariances']
    out = np.empty((len(points), len(centers)))
    for i, (mu, cov) in enumerate(zip(centers, covs)):
        diff = points - mu
        sol = np.linalg.solve(cov, diff.T).T
        _, logdet = np.linalg.slogdet(cov)
        out[:, i] = -0.5 * np.sum(diff * sol, axis=1) - np.log(2 * np.pi) - 0.5 * logdet
    return out


def persistence_bow(
    barcode: np.ndarray,
    n_words: int = 10,
    weighted_assignment: bool = False,
    normalize: bool = True,
    n_samples: int = 10000,
    weighted_sampling: bool = True,
    codebook: Optional[Dict[str, Any]] = None,
    random_state: int = 1,
) -> np.ndarray:
    """
    Compute persistence bag-of-words (PBoW) vectorization.

    Each diagram point, in (birth, persistence) coordinates, is assigned to
    its nearest k-means codeword and the codeword counts form the vector
    (Zielinski et al., 2021, Eq. 1). With ``weighted_assignment`` the counts
    are replaced by sums of the persistence weights ``w_{a,b}`` (wPBoW,
    Eq. 3). With ``normalize`` the vector is square-rooted (keeping the sign)
    and divided by its L2 norm, as in the paper.

    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    n_words : int, default=10
        Codebook size (output vector length).
    weighted_assignment : bool, default=False
        Sum persistence weights instead of counting points (wPBoW).
    normalize : bool, default=True
        Apply signed square root and L2 normalization.
    n_samples : int, default=10000
        Maximum number of points used to fit the codebook.
    weighted_sampling : bool, default=True
        Persistence-weighted sub-sampling when fitting the codebook.
    codebook : dict, optional
        Pre-fitted k-means codebook from ``fit_persistence_codebook()`` or
        ``FeatureExtractor.fit()``. If None, fits on the input barcode with a
        warning.
    random_state : int, default=1
        Random seed when fitting on a single barcode.

    Returns
    -------
    numpy.ndarray
        Feature vector of length ``n_words``.
    """
    _validate_codebook_args(n_words, n_samples)
    clean = _clean_barcode(barcode)
    model = _resolve_codebook(
        'persistence_bow', clean, codebook, 'kmeans',
        n_words, n_samples, weighted_sampling, random_state,
    )
    out = np.zeros(n_words, dtype=float)
    if len(clean) == 0 or model is None:
        return out

    points = _to_birth_persistence(clean)
    centers = model['centers'][:n_words]
    nearest = _nearest_codeword(points, centers)
    weights = (
        _persistence_weight(points[:, 1], model['weight_range'])
        if weighted_assignment else np.ones(len(points))
    )
    out[:len(centers)] = np.bincount(nearest, weights=weights, minlength=len(centers))
    if normalize:
        out = np.sign(out) * np.sqrt(np.abs(out))
        norm = np.linalg.norm(out)
        if norm > 0:
            out = out / norm
    return out


def stable_persistence_bow(
    barcode: np.ndarray,
    n_words: int = 10,
    n_samples: int = 10000,
    weighted_sampling: bool = True,
    codebook: Optional[Dict[str, Any]] = None,
    random_state: int = 1,
) -> np.ndarray:
    """
    Compute stable persistence bag-of-words (sPBoW) vectorization.

    Each diagram point, in (birth, persistence) coordinates, is softly
    assigned to every Gaussian of a fitted GMM: ``v_i = w_i * sum_t
    N(x_t; mu_i, Sigma_i)`` (Zielinski et al., 2021, Eq. 4). Unlike PBoW,
    this is stable with respect to the 1-Wasserstein distance.

    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    n_words : int, default=10
        Number of Gaussians (output vector length).
    n_samples : int, default=10000
        Maximum number of points used to fit the codebook.
    weighted_sampling : bool, default=True
        Persistence-weighted sub-sampling when fitting the codebook.
    codebook : dict, optional
        Pre-fitted GMM codebook from ``fit_persistence_codebook(kind='gmm')``
        or ``FeatureExtractor.fit()``. If None, fits on the input barcode with
        a warning.
    random_state : int, default=1
        Random seed when fitting on a single barcode.

    Returns
    -------
    numpy.ndarray
        Feature vector of length ``n_words``.
    """
    _validate_codebook_args(n_words, n_samples)
    clean = _clean_barcode(barcode)
    model = _resolve_codebook(
        'stable_persistence_bow', clean, codebook, 'gmm',
        n_words, n_samples, weighted_sampling, random_state,
    )
    out = np.zeros(n_words, dtype=float)
    if len(clean) == 0 or model is None:
        return out

    k = min(n_words, len(model['centers']))
    dens = np.exp(_gmm_log_densities(_to_birth_persistence(clean), model))[:, :k]
    out[:k] = model['weights'][:k] * np.sum(dens, axis=0)
    return out


def persistence_vlad(
    barcode: np.ndarray,
    n_words: int = 10,
    n_samples: int = 10000,
    weighted_sampling: bool = True,
    codebook: Optional[Dict[str, Any]] = None,
    random_state: int = 1,
) -> np.ndarray:
    """
    Compute persistence VLAD (PVLAD) vectorization.

    Each diagram point, in (birth, persistence) coordinates, is assigned to
    its nearest k-means codeword, and the residuals ``x_t - mu_i`` are summed
    per codeword (Zielinski et al., 2021, Eq. 5).

    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    n_words : int, default=10
        Codebook size; the output has ``2 * n_words`` values.
    n_samples : int, default=10000
        Maximum number of points used to fit the codebook.
    weighted_sampling : bool, default=True
        Persistence-weighted sub-sampling when fitting the codebook.
    codebook : dict, optional
        Pre-fitted k-means codebook from ``fit_persistence_codebook()`` or
        ``FeatureExtractor.fit()``. If None, fits on the input barcode with a
        warning.
    random_state : int, default=1
        Random seed when fitting on a single barcode.

    Returns
    -------
    numpy.ndarray
        Feature vector of length ``2 * n_words`` with (birth, persistence)
        residual sums per codeword.
    """
    _validate_codebook_args(n_words, n_samples)
    clean = _clean_barcode(barcode)
    model = _resolve_codebook(
        'persistence_vlad', clean, codebook, 'kmeans',
        n_words, n_samples, weighted_sampling, random_state,
    )
    out = np.zeros((n_words, 2), dtype=float)
    if len(clean) == 0 or model is None:
        return out.ravel()

    points = _to_birth_persistence(clean)
    centers = model['centers'][:n_words]
    nearest = _nearest_codeword(points, centers)
    for i in range(len(centers)):
        assigned = points[nearest == i]
        if len(assigned):
            out[i] = np.sum(assigned - centers[i], axis=0)
    return out.ravel()


def stable_persistence_vlad(
    barcode: np.ndarray,
    n_words: int = 10,
    n_samples: int = 10000,
    weighted_sampling: bool = True,
    codebook: Optional[Dict[str, Any]] = None,
    random_state: int = 1,
) -> np.ndarray:
    """
    Compute stable persistence VLAD (sPVLAD) vectorization.

    Residuals ``x_t - mu_i`` of all diagram points, in (birth, persistence)
    coordinates, are summed per Gaussian of a fitted GMM, weighted by the
    soft assignment ``gamma_i(x_t) = w_i p_i(x_t) / sum_j w_j p_j(x_t)``
    (Zielinski et al., 2021, Eq. 6).

    Parameters
    ----------
    barcode : numpy.ndarray
        Persistence diagram as n x 2 array (birth, death).
    n_words : int, default=10
        Number of Gaussians; the output has ``2 * n_words`` values.
    n_samples : int, default=10000
        Maximum number of points used to fit the codebook.
    weighted_sampling : bool, default=True
        Persistence-weighted sub-sampling when fitting the codebook.
    codebook : dict, optional
        Pre-fitted GMM codebook from ``fit_persistence_codebook(kind='gmm')``
        or ``FeatureExtractor.fit()``. If None, fits on the input barcode with
        a warning.
    random_state : int, default=1
        Random seed when fitting on a single barcode.

    Returns
    -------
    numpy.ndarray
        Feature vector of length ``2 * n_words`` with (birth, persistence)
        weighted residual sums per Gaussian.
    """
    _validate_codebook_args(n_words, n_samples)
    clean = _clean_barcode(barcode)
    model = _resolve_codebook(
        'stable_persistence_vlad', clean, codebook, 'gmm',
        n_words, n_samples, weighted_sampling, random_state,
    )
    out = np.zeros((n_words, 2), dtype=float)
    if len(clean) == 0 or model is None:
        return out.ravel()

    points = _to_birth_persistence(clean)
    k = min(n_words, len(model['centers']))
    log_wp = _gmm_log_densities(points, model) + np.log(model['weights'])
    gamma = np.exp(log_wp - logsumexp(log_wp, axis=1, keepdims=True))[:, :k]
    centers = model['centers'][:k]
    for i in range(k):
        out[i] = gamma[:, i] @ (points - centers[i])
    return out.ravel()


# Mapping of vectorization method names to functions
VECTORIZATION_METHODS = {
    # Preferred snake_case names
    'adaptive_template': adaptive_template,
    'atol': atol,
    'betti_curve': betti_curve,
    'carlsson_coordinates': carlsson_coordinates,
    'complex_polynomial': complex_polynomial,
    'entropy_summary': entropy_summary,
    'euler_characteristic_curve': euler_characteristic_curve,
    'persistence_curve': persistence_curve,
    'persistence_image': persistence_image,
    'persistence_landscape': persistence_landscape,
    'persistence_lifespan': persistence_lifespan,
    'persistence_silhouette': persistence_silhouette,
    'persistence_bow': persistence_bow,
    'persistence_stats': persistence_stats,
    'persistence_tropical_coordinates': persistence_tropical_coordinates,
    'persistence_vlad': persistence_vlad,
    'stable_persistence_bow': stable_persistence_bow,
    'stable_persistence_vlad': stable_persistence_vlad,
    'template_function': template_function,
    'topological_vector': topological_vector,
    # Backward compatibility aliases (PascalCase/original names)
    'AdaptiveTemplate': adaptive_template,
    'Atol': atol,
    'BettiCurve': betti_curve,
    'CarlssonCoordinates': carlsson_coordinates,
    'ComplexPolynomial': complex_polynomial,
    'EntropySummary': entropy_summary,
    'EulerCharacteristicCurve': euler_characteristic_curve,
    'PersCurve': persistence_curve,
    'PersImage': persistence_image,
    'PersLandscape': persistence_landscape,
    'PersLifespan': persistence_lifespan,
    'PersSilhouette': persistence_silhouette,
    'PersBoW': persistence_bow,
    'PersStats': persistence_stats,
    'PersTropicalCoordinates': persistence_tropical_coordinates,
    'PersVLAD': persistence_vlad,
    'StablePersBoW': stable_persistence_bow,
    'StablePersVLAD': stable_persistence_vlad,
    'TemplateFunction': template_function,
    'TopologicalVector': topological_vector,
}
