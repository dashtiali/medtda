"""
Filtration functions for cubical persistent homology beyond raw intensity.

Each function maps the preprocessed image (and its ROI) to a scalar field
whose sublevel (or superlevel) sets are filtered:

- ``'intensity'``: the preprocessed image itself (the default and previous
  behaviour).
- ``'gaussian'``: intensity smoothed with a Gaussian of width ``sigma``
  (multi-scale analysis with several sigmas).
- ``'gradient'``: gradient magnitude after Gaussian smoothing with ``sigma``;
  highlights margins and edges.
- ``'distance'``: negative Euclidean distance from the ROI boundary (depth
  inside the ROI); its sublevel sets are erosions of the mask, so PH
  describes lesion shape (necks, lobes, holes). Needs a mask. The outside of
  the ROI is not used, so results do not depend on cropping.
- ``'radial'``: Euclidean distance from ``center`` (the ROI centroid by
  default).
- ``'height'``: signed height ``<x, direction>`` along a direction, as in the
  persistent homology transform (Turner, Mukherjee and Boyer, 2014).

The distance, radial and height filtrations follow the image filtrations of
giotto-tda (Tauzin et al., 2021; Garin and Tauzin, 2019). Distances are in
voxel units of the preprocessed grid.

For derived filtrations, pixels outside the ROI are set to the ROI maximum of
the function (minimum for superlevel filtrations), so the background enters
last and creates no features of its own. For the gradient, values outside the
ROI are first replaced by the nearest ROI value, so the background value set
during preprocessing does not create an artificial edge.
"""

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage

FILTRATIONS = ('intensity', 'gaussian', 'gradient', 'distance', 'radial', 'height')

_PARAMS = {
    'intensity': set(),
    'gaussian': {'sigma'},
    'gradient': {'sigma'},
    'distance': set(),
    'radial': {'center'},
    'height': {'direction'},
}

FiltrationSpec = Union[str, Mapping[str, Any]]


def filtration_label(spec: FiltrationSpec) -> str:
    """
    Return the name used in barcode keys for a filtration specification.

    A string gives its name; a mapping uses its ``'label'`` if given, otherwise
    the name followed by the sigma for 'gaussian'/'gradient' (e.g.
    ``'gaussian2'`` or ``'gradient1.5'``).
    """
    if isinstance(spec, str):
        return spec
    if 'label' in spec:
        return str(spec['label'])
    name = str(spec['name'])
    if name in ('gaussian', 'gradient') and 'sigma' in spec:
        return f"{name}{spec['sigma']:g}"
    return name


def validate_filtrations(specs: Union[FiltrationSpec, Sequence[FiltrationSpec]]) -> list:
    """Normalize to a list of specifications and check names, parameters and labels."""
    if isinstance(specs, (str, Mapping)):
        specs = [specs]
    specs = list(specs)
    if not specs:
        raise ValueError("At least one filtration is required.")
    labels = []
    for spec in specs:
        name = spec if isinstance(spec, str) else spec.get('name')
        if name not in FILTRATIONS:
            raise ValueError(f"Unknown filtration {name!r}; available: {FILTRATIONS}.")
        if not isinstance(spec, str):
            unknown = set(spec) - _PARAMS[name] - {'name', 'label'}
            if unknown:
                raise ValueError(
                    f"Unknown parameter(s) {sorted(unknown)} for filtration '{name}'; "
                    f"accepted: {sorted(_PARAMS[name])}."
                )
        labels.append(filtration_label(spec))
    if len(set(labels)) != len(labels):
        raise ValueError(f"Filtration labels must be unique, got {labels}; set 'label'.")
    return specs


def _fill_outside(values: np.ndarray, roi: np.ndarray) -> np.ndarray:
    """Replace values outside the ROI by the nearest ROI value."""
    if roi.all() or not roi.any():
        return values
    _, idx = ndimage.distance_transform_edt(~roi, return_indices=True)
    return values[tuple(idx)]


def filtration_image(
    image: np.ndarray,
    spec: FiltrationSpec,
    roi: Optional[np.ndarray] = None,
    filtration_type: str = 'sublevel',
) -> np.ndarray:
    """
    Compute the scalar field for one filtration.

    Parameters
    ----------
    image : numpy.ndarray
        Preprocessed 2D or 3D image.
    spec : str or mapping
        Filtration name, or a mapping with ``'name'`` and its parameters
        (``sigma`` for 'gaussian'/'gradient', default 1; ``center`` for
        'radial'; ``direction`` for 'height', default along the last axis)
        and an optional ``'label'``.
    roi : numpy.ndarray of bool, optional
        Region of interest; the whole image if None.
    filtration_type : {'sublevel', 'superlevel'}, default='sublevel'
        Direction of the filtration, which decides the outside-ROI value.

    Returns
    -------
    numpy.ndarray
        Field with the same shape as ``image``.
    """
    spec = validate_filtrations(spec)[0]
    name = spec if isinstance(spec, str) else spec['name']
    params: Dict[str, Any] = {} if isinstance(spec, str) else dict(spec)
    image = np.asarray(image, dtype=float)
    roi = np.ones(image.shape, dtype=bool) if roi is None else np.asarray(roi, dtype=bool)
    if roi.shape != image.shape:
        raise ValueError(f"ROI shape {roi.shape} does not match image shape {image.shape}.")
    if name == 'intensity':
        return image

    if name in ('gaussian', 'gradient'):
        sigma = float(params.get('sigma', 1.0))
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}.")
        filled = _fill_outside(image, roi)
        if name == 'gaussian':
            field = ndimage.gaussian_filter(filled, sigma)
        else:
            field = ndimage.gaussian_gradient_magnitude(filled, sigma)
    elif name == 'distance':
        if roi.all():
            raise ValueError("The 'distance' filtration needs a mask (ROI).")
        # Negative depth inside the ROI (the outside is filled below), so the
        # sublevel sets are erosions of the mask and do not depend on cropping
        field = -ndimage.distance_transform_edt(roi)
    elif name == 'radial':
        center = params.get('center')
        if center is None:
            center = ndimage.center_of_mass(roi)
        center = np.asarray(center, dtype=float)
        if center.shape != (image.ndim,):
            raise ValueError(f"center must have {image.ndim} values, got {center.tolist()}.")
        grid = np.indices(image.shape, dtype=float)
        field = np.sqrt(sum((grid[i] - center[i]) ** 2 for i in range(image.ndim)))
    else:  # height
        direction = np.asarray(
            params.get('direction', [0.0] * (image.ndim - 1) + [1.0]), dtype=float
        )
        if direction.shape != (image.ndim,) or not np.any(direction):
            raise ValueError(
                f"direction must be a non-zero vector of {image.ndim} values, got {direction.tolist()}."
            )
        direction = direction / np.linalg.norm(direction)
        grid = np.indices(image.shape, dtype=float)
        field = sum(grid[i] * direction[i] for i in range(image.ndim))

    field = np.asarray(field, dtype=float)
    if not roi.all() and roi.any():
        inside_values = field[roi]
        fill = inside_values.max() if filtration_type == 'sublevel' else inside_values.min()
        field = np.where(roi, field, fill)
    return field


def filtration_images(
    image: np.ndarray,
    specs: Union[FiltrationSpec, Sequence[FiltrationSpec]],
    roi: Optional[np.ndarray] = None,
    filtration_type: str = 'sublevel',
) -> Dict[str, np.ndarray]:
    """Compute every filtration field, keyed by its label (see ``filtration_label``)."""
    return {
        filtration_label(spec): filtration_image(image, spec, roi, filtration_type)
        for spec in validate_filtrations(specs)
    }


def is_default(specs: Union[FiltrationSpec, Sequence[FiltrationSpec]]) -> bool:
    """True if the specification is plain intensity only (no key prefix)."""
    specs = validate_filtrations(specs)
    return len(specs) == 1 and specs[0] == 'intensity'


def describe(specs: Union[FiltrationSpec, Sequence[FiltrationSpec]]) -> Tuple[str, ...]:
    """Labels of the filtrations, in order."""
    return tuple(filtration_label(s) for s in validate_filtrations(specs))
