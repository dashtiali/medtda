"""
Distances and kernels between persistence diagrams.

Distances (metric space of diagrams):

- ``'bottleneck'``: bottleneck distance (Cohen-Steiner, Edelsbrunner and
  Harer, 2007), via GUDHI.
- ``'wasserstein'``: p-Wasserstein distance (Mileyko, Mukherjee and Harer,
  2011), via GUDHI's Hera backend (Kerber, Morozov and Nigmetov, 2017).
- ``'sliced_wasserstein'``: sliced Wasserstein distance (Carriere, Cuturi and
  Oudot, 2017).

Kernels (for kernel SVMs and other kernel methods), via
``gudhi.representations``:

- ``'sliced_wasserstein'``: exp(-SW(D1, D2) / (2 bandwidth^2)) (Carriere et
  al., 2017).
- ``'persistence_weighted_gaussian'``: PWG kernel (Kusano, Hiraoka and
  Fukumizu, 2016).
- ``'persistence_scale_space'``: PSS kernel (Reininghaus et al., 2015).
- ``'persistence_fisher'``: persistence Fisher kernel (Le and Yamada, 2018).

Inputs are single diagrams ((n, 2) arrays) or Med-TDA barcode dictionaries;
for dictionaries the distance or kernel is summed over the selected keys
(e.g. 'H0' and 'H1'), and a sum of kernels is again a kernel. Points on the
diagonal and points with infinite coordinates are removed first.
"""

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .vectorizers import _clean_barcode

DISTANCES = ('bottleneck', 'wasserstein', 'sliced_wasserstein')
KERNELS = (
    'sliced_wasserstein', 'persistence_weighted_gaussian',
    'persistence_scale_space', 'persistence_fisher',
)

Diagram = np.ndarray
DiagramInput = Union[Diagram, Dict[str, Diagram]]


def diagram_distance(
    d1: Diagram,
    d2: Diagram,
    metric: str = 'bottleneck',
    order: float = 1.0,
    internal_p: float = np.inf,
    n_directions: int = 10,
) -> float:
    """
    Distance between two persistence diagrams.

    Parameters
    ----------
    d1, d2 : numpy.ndarray
        Persistence diagrams as (n, 2) arrays (birth, death).
    metric : {'bottleneck', 'wasserstein', 'sliced_wasserstein'}, default='bottleneck'
        Distance (see the module docstring).
    order : float, default=1.0
        Order p of the Wasserstein distance.
    internal_p : float, default=inf
        Ground metric of the Wasserstein distance (inf = L-infinity).
    n_directions : int, default=10
        Number of directions of the sliced Wasserstein distance.

    Returns
    -------
    float
        The distance.
    """
    if metric not in DISTANCES:
        raise ValueError(f"metric must be one of {DISTANCES}, got {metric!r}.")
    a, b = _clean_barcode(d1), _clean_barcode(d2)
    if metric == 'bottleneck':
        import gudhi
        return float(gudhi.bottleneck_distance(a, b))
    if metric == 'wasserstein':
        from gudhi.hera import wasserstein_distance
        return float(wasserstein_distance(a, b, order=order, internal_p=internal_p))
    from gudhi.representations import SlicedWassersteinDistance
    swd = SlicedWassersteinDistance(num_directions=n_directions)
    return float(swd.fit([a]).transform([b])[0, 0])


def _select(items: Sequence[DiagramInput], keys: Optional[Sequence[str]]) -> Dict[str, List[Diagram]]:
    """Group diagrams by key; a plain array uses the key ''."""
    if all(isinstance(x, dict) for x in items):
        names = list(keys) if keys is not None else list(items[0].keys())  # type: ignore[union-attr]
        for x in items:
            missing = set(names) - set(x)  # type: ignore[arg-type]
            if missing:
                raise ValueError(f"Barcode dictionaries are missing key(s) {sorted(missing)}.")
        return {k: [_clean_barcode(x[k]) for x in items] for k in names}  # type: ignore[index]
    if any(isinstance(x, dict) for x in items):
        raise ValueError("Mix of barcode dictionaries and single diagrams.")
    if keys is not None:
        raise ValueError("keys applies to barcode dictionaries only.")
    return {'': [_clean_barcode(x) for x in items]}  # type: ignore[arg-type]


def pairwise_diagram_distances(
    X: Sequence[DiagramInput],
    Y: Optional[Sequence[DiagramInput]] = None,
    metric: str = 'bottleneck',
    keys: Optional[Sequence[str]] = None,
    **params: Any,
) -> np.ndarray:
    """
    Distance matrix between two collections of diagrams.

    Parameters
    ----------
    X, Y : sequence of numpy.ndarray or dict
        Diagrams or barcode dictionaries. If Y is None, distances within X.
    metric : str, default='bottleneck'
        See ``diagram_distance``.
    keys : sequence of str, optional
        Barcode keys to use (all keys of the first dictionary if None); the
        distance is the sum over keys.
    **params
        Passed to ``diagram_distance`` (order, internal_p, n_directions).

    Returns
    -------
    numpy.ndarray
        (len(X), len(Y)) matrix.
    """
    symmetric = Y is None
    gx = _select(X, keys)
    gy = gx if symmetric else _select(Y, keys)  # type: ignore[arg-type]
    if set(gx) != set(gy):
        raise ValueError("X and Y must have the same barcode keys.")
    n, m = len(X), len(X) if symmetric else len(Y)  # type: ignore[arg-type]
    out = np.zeros((n, m))
    for key in gx:
        for i in range(n):
            for j in range(i if symmetric else 0, m):
                if symmetric and i == j:
                    continue
                d = diagram_distance(gx[key][i], gy[key][j], metric, **params)
                out[i, j] += d
                if symmetric:
                    out[j, i] += d
    return out


def _kernel_estimator(kernel: str, params: Dict[str, Any]) -> Any:
    from gudhi import representations as reps
    if kernel == 'sliced_wasserstein':
        return reps.SlicedWassersteinKernel(
            num_directions=params.get('n_directions', 10), bandwidth=params.get('bandwidth', 1.0)
        )
    if kernel == 'persistence_weighted_gaussian':
        return reps.PersistenceWeightedGaussianKernel(
            bandwidth=params.get('bandwidth', 1.0),
            weight=params.get('weight', lambda x: 1),
        )
    if kernel == 'persistence_scale_space':
        return reps.PersistenceScaleSpaceKernel(bandwidth=params.get('bandwidth', 1.0))
    return reps.PersistenceFisherKernel(
        bandwidth_fisher=params.get('bandwidth_fisher', 1.0),
        bandwidth=params.get('bandwidth', 1.0),
    )


_KERNEL_PARAMS = {
    'sliced_wasserstein': {'n_directions', 'bandwidth'},
    'persistence_weighted_gaussian': {'bandwidth', 'weight'},
    'persistence_scale_space': {'bandwidth'},
    'persistence_fisher': {'bandwidth', 'bandwidth_fisher'},
}


def diagram_kernel(
    X: Sequence[DiagramInput],
    Y: Optional[Sequence[DiagramInput]] = None,
    kernel: str = 'sliced_wasserstein',
    keys: Optional[Sequence[str]] = None,
    **params: Any,
) -> np.ndarray:
    """
    Kernel (Gram) matrix between two collections of diagrams.

    Parameters
    ----------
    X, Y : sequence of numpy.ndarray or dict
        Diagrams or barcode dictionaries. If Y is None, the kernel within X.
    kernel : str, default='sliced_wasserstein'
        One of 'sliced_wasserstein', 'persistence_weighted_gaussian',
        'persistence_scale_space', 'persistence_fisher'.
    keys : sequence of str, optional
        Barcode keys to use (all keys of the first dictionary if None); the
        kernel is the sum over keys.
    **params
        Kernel parameters: ``bandwidth`` (all), ``n_directions``
        (sliced Wasserstein), ``weight`` (PWG, a function of a point),
        ``bandwidth_fisher`` (Fisher).

    Returns
    -------
    numpy.ndarray
        (len(X), len(Y)) matrix with entries k(X[i], Y[j]).
    """
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}, got {kernel!r}.")
    unknown = set(params) - _KERNEL_PARAMS[kernel]
    if unknown:
        raise ValueError(
            f"Unknown parameter(s) {sorted(unknown)} for kernel '{kernel}'; "
            f"accepted: {sorted(_KERNEL_PARAMS[kernel])}."
        )
    gx = _select(X, keys)
    gy = gx if Y is None else _select(Y, keys)
    if set(gx) != set(gy):
        raise ValueError("X and Y must have the same barcode keys.")
    out = np.zeros((len(X), len(X) if Y is None else len(Y)))
    for key in gx:
        out += _key_kernel(kernel, params, gx[key], gy[key])
    return out


def _key_kernel(
    kernel: str, params: Dict[str, Any], xs: List[Diagram], ys: List[Diagram]
) -> np.ndarray:
    """
    Kernel matrix for one barcode key, with exact values for empty diagrams.

    GUDHI's PWG, PSS and Fisher kernels reject empty diagrams. The PWG and
    PSS kernels are sums over pairs of points, so they are 0 when either
    diagram is empty. The sliced Wasserstein kernel handles empty diagrams
    itself, and the Fisher kernel does when only one diagram is empty; two
    empty diagrams are identical (Fisher distance 0, kernel 1).
    """
    out = np.zeros((len(xs), len(ys)))
    if kernel == 'sliced_wasserstein':
        estimator = _kernel_estimator(kernel, params).fit(ys)
        return np.asarray(estimator.transform(xs), dtype=float)
    ix = [i for i, d in enumerate(xs) if len(d)]
    iy = [j for j, d in enumerate(ys) if len(d)]
    ex = [i for i, d in enumerate(xs) if not len(d)]
    if ix and iy:
        estimator = _kernel_estimator(kernel, params).fit([ys[j] for j in iy])
        out[np.ix_(ix, iy)] = estimator.transform([xs[i] for i in ix])
    if kernel == 'persistence_fisher':
        ey = [j for j, d in enumerate(ys) if not len(d)]
        if ix and ey:
            estimator = _kernel_estimator(kernel, params).fit([ys[j] for j in ey])
            out[np.ix_(ix, ey)] = estimator.transform([xs[i] for i in ix])
        if ex and iy:
            estimator = _kernel_estimator(kernel, params).fit([ys[j] for j in iy])
            out[np.ix_(ex, iy)] = estimator.transform([xs[i] for i in ex])
        out[np.ix_(ex, ey)] = 1.0
    return out


class DiagramKernel(BaseEstimator, TransformerMixin):
    """
    Scikit-learn transformer returning the diagram kernel against training data.

    ``fit(X)`` stores the training barcodes; ``transform(X)`` returns the
    (n_samples, n_train) kernel matrix, ready for estimators with
    ``kernel='precomputed'`` (e.g. ``sklearn.svm.SVC``). Inside a ``Pipeline``
    and cross-validation, the kernel is computed against each training fold
    only.

    Parameters
    ----------
    kernel : str, default='sliced_wasserstein'
        See ``diagram_kernel``.
    keys : sequence of str, optional
        Barcode keys to use (all if None).
    kernel_params : dict, optional
        Kernel parameters (see ``diagram_kernel``).

    Examples
    --------
    >>> from sklearn.pipeline import make_pipeline
    >>> from sklearn.svm import SVC
    >>> model = make_pipeline(
    ...     DiagramKernel('sliced_wasserstein', keys=['H0', 'H1']),
    ...     SVC(kernel='precomputed'),
    ... )
    >>> model.fit(train_barcodes, y_train).predict(test_barcodes)
    """

    def __init__(
        self,
        kernel: str = 'sliced_wasserstein',
        keys: Optional[Sequence[str]] = None,
        kernel_params: Optional[Dict[str, Any]] = None,
    ):
        self.kernel = kernel
        self.keys = keys
        self.kernel_params = kernel_params

    def fit(self, X: Sequence[DiagramInput], y: Any = None) -> "DiagramKernel":
        """Store the training diagrams."""
        if len(X) == 0:
            raise ValueError("Cannot fit DiagramKernel on an empty collection.")
        if self.kernel not in KERNELS:
            raise ValueError(f"kernel must be one of {KERNELS}, got {self.kernel!r}.")
        self.X_fit_ = list(X)
        return self

    def transform(self, X: Sequence[DiagramInput]) -> np.ndarray:
        """Kernel matrix between X and the training diagrams."""
        check_is_fitted(self, 'X_fit_')
        return diagram_kernel(
            X, self.X_fit_, kernel=self.kernel, keys=self.keys, **(self.kernel_params or {})
        )
