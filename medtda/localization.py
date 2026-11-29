"""
Locating persistent homology features in the image.

For cubical complexes, every persistence pair is created by a birth cell and
destroyed by a death cell; ``cripser`` reports the pixel/voxel where each
happens (Kaji, Sudo and Ahara, 2020). For the T-construction these are the
pixels whose intensity equals the birth and death values. Mapping the pairs
back to the image shows *where* in a lesion a topological feature comes from,
e.g. the darkest point of a dark blob (H0 birth) or the pixel that fills a
ring (H1 death).
"""

from typing import List, Optional

import numpy as np
import pandas as pd
import cripser

from .ph_computer import clean_and_cap_ph

_AXIS_NAMES = {2: ('y', 'x'), 3: ('z', 'y', 'x')}


def persistence_pairs(
    image: np.ndarray,
    maxdim: Optional[int] = None,
    construction: str = 'T',
    filtration: str = 'sublevel',
) -> pd.DataFrame:
    """
    Compute cubical persistence pairs together with their image locations.

    Uses the same settings and conventions as ``compute_ph``: superlevel
    filtrations negate the image, zero-persistence pairs are removed and the
    death of pairs that never die is capped at the image maximum.

    Parameters
    ----------
    image : numpy.ndarray
        2D or 3D image.
    maxdim : int, optional
        Maximum homology dimension; ``image.ndim - 1`` if None.
    construction : {'T', 'V'}, default='T'
        Cubical complex construction.
    filtration : {'sublevel', 'superlevel'}, default='sublevel'
        Filtration direction.

    Returns
    -------
    pandas.DataFrame
        One row per pair with columns ``dimension``, ``birth``, ``death``,
        ``persistence``, ``essential`` (True for pairs that never die; their
        death is capped) and the array indices ``birth_y``, ``birth_x``,
        ``death_y``, ``death_x`` (2D) or ``birth_z``, ``birth_y``,
        ``birth_x``, ... (3D). Death locations of essential pairs are NaN.
        Rows are sorted by dimension and decreasing persistence.
    """
    image = np.asarray(image, dtype=float)
    if image.ndim not in _AXIS_NAMES:
        raise ValueError(f"image must be 2D or 3D, got {image.ndim}D.")
    if construction not in ('T', 'V'):
        raise ValueError(f"construction must be 'T' or 'V', got {construction!r}.")
    if filtration not in ('sublevel', 'superlevel'):
        raise ValueError(f"filtration must be 'sublevel' or 'superlevel', got {filtration!r}.")
    maxdim = image.ndim - 1 if maxdim is None else maxdim
    work = -image if filtration == 'superlevel' else image

    raw = np.asarray(cripser.compute_ph(work, maxdim=maxdim, filtration=construction), dtype=float)
    essential = np.isinf(raw[:, 2]) | (raw[:, 2] > 1e300)
    keep = (raw[:, 2] - raw[:, 1]) != 0
    raw, essential = raw[keep], essential[keep]
    capped = clean_and_cap_ph(raw, float(np.max(work)))

    axes = _AXIS_NAMES[image.ndim]
    data = {
        'dimension': capped[:, 0].astype(int),
        'birth': capped[:, 1],
        'death': capped[:, 2],
        'persistence': capped[:, 2] - capped[:, 1],
        'essential': essential,
    }
    for i, axis in enumerate(axes):
        data[f'birth_{axis}'] = capped[:, 3 + i].astype(int)
    for i, axis in enumerate(axes):
        death = capped[:, 6 + i].copy()
        death[essential] = np.nan
        data[f'death_{axis}'] = death
    table = pd.DataFrame(data)
    return table.sort_values(
        ['dimension', 'persistence'], ascending=[True, False], kind='stable'
    ).reset_index(drop=True)


def add_original_coordinates(
    pairs: pd.DataFrame,
    metadata: dict,
) -> pd.DataFrame:
    """
    Add coordinates in the original (uncropped) image to a pairs table.

    Adds ``orig_birth_*`` and ``orig_death_*`` columns by undoing ROI
    cropping. If the image was resampled, the original coordinates are not
    exactly recoverable and the columns are NaN.

    Parameters
    ----------
    pairs : pandas.DataFrame
        Output of ``persistence_pairs`` for a preprocessed image.
    metadata : dict
        Preprocessing metadata of that image (``Preprocessor.preprocess``).

    Returns
    -------
    pandas.DataFrame
        A copy of ``pairs`` with the added columns.
    """
    out = pairs.copy()
    axes: List[str] = [c[len('birth_'):] for c in pairs.columns if c.startswith('birth_')]
    resampled = any(str(t).startswith('resample_') for t in metadata.get('transforms', []))
    crop = metadata.get('crop_info')
    offsets = [0] * len(axes)
    if crop is not None and 'bbox' in crop:
        offsets = [int(s.start or 0) for s in crop['bbox']][:len(axes)]
    for kind in ('birth', 'death'):
        for axis, offset in zip(axes, offsets):
            values = out[f'{kind}_{axis}'].astype(float)
            out[f'orig_{kind}_{axis}'] = np.nan if resampled else values + offset
    return out
