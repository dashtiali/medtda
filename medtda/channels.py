"""
Colour and multi-channel image support.

Colour images are split into named single-channel images, each of which goes
through the usual single-channel pipeline:

- ``'rgb'``: red, green and blue channels (``'R'``, ``'G'``, ``'B'``).
- ``'hed'``: colour deconvolution of H&E(-DAB) stained histology into
  haematoxylin, eosin and DAB stain concentrations (``'H'``, ``'E'``,
  ``'D'``) with ``skimage.color.rgb2hed`` (Ruifrok and Johnston, 2001).

Multi-sequence or multi-modal images (e.g. MRI T1, T2 and FLAIR) are given as
a mapping of channel name to image (path or array) and need no splitting.
"""

from collections import OrderedDict
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Union

import numpy as np

from .loaders import load_image

CHANNEL_MODES = ('rgb', 'hed')

_CHANNEL_NAMES = {
    'rgb': ('R', 'G', 'B'),
    'hed': ('H', 'E', 'D'),
}

ImageInput = Union[str, Path, np.ndarray]


def _intensity_scale(rgb: np.ndarray, dtype: np.dtype) -> float:
    """Full-scale value of the source data: the type maximum for integers."""
    if np.issubdtype(dtype, np.integer):
        return float(np.iinfo(dtype).max)
    peak = float(rgb.max()) if rgb.size else 0.0
    if peak <= 1.0:
        return 1.0
    if peak <= 255.0:
        return 255.0
    raise ValueError(
        f"Cannot tell the intensity scale of a floating-point colour image with "
        f"maximum {peak:g}; give an integer array (e.g. uint8 or uint16) or "
        "values in [0, 1] or [0, 255]."
    )


def split_channels(
    image: ImageInput,
    mode: str,
    channel_names: Optional[Sequence[str]] = None,
) -> Dict[str, np.ndarray]:
    """
    Split a 2D colour image into named single-channel images.

    Parameters
    ----------
    image : str, Path or numpy.ndarray
        Colour image file, or an (height, width, 3) RGB array (a fourth alpha
        channel is ignored).
    mode : {'rgb', 'hed'}
        Channel decomposition (see the module docstring).
    channel_names : sequence of str, optional
        Subset of channels to return, e.g. ``['H', 'E']``. All if None.

    Returns
    -------
    dict
        Ordered mapping of channel name to a 2D float array.
    """
    if mode not in CHANNEL_MODES:
        raise ValueError(f"mode must be one of {CHANNEL_MODES}, got {mode!r}.")
    names = _CHANNEL_NAMES[mode]
    selected = list(names) if channel_names is None else list(channel_names)
    unknown = set(selected) - set(names)
    if unknown:
        raise ValueError(
            f"Unknown channel(s) {sorted(unknown)} for mode '{mode}'; available: {list(names)}."
        )

    if isinstance(image, (str, Path)):
        rgb, metadata = load_image(image, as_gray=False)
        source_dtype = np.dtype(metadata.get('dtype', 'float64'))
    else:
        rgb = np.asarray(image)
        source_dtype = rgb.dtype
    if rgb.ndim != 3 or rgb.shape[2] not in (3, 4):
        raise ValueError(
            f"channel mode '{mode}' needs a 2D colour image of shape (height, width, 3); "
            f"got shape {rgb.shape}."
        )
    rgb = rgb[:, :, :3].astype(np.float64)

    if mode == 'rgb':
        stack = rgb
    else:
        from skimage.color import rgb2hed
        # rgb2hed expects intensities in [0, 1]
        stack = rgb2hed(np.clip(rgb / _intensity_scale(rgb, source_dtype), 0.0, 1.0))

    return OrderedDict(
        (name, np.ascontiguousarray(stack[:, :, names.index(name)])) for name in selected
    )


def channel_sources(
    image: Union[ImageInput, Mapping[str, ImageInput]],
    mode: Optional[str] = None,
    channel_names: Optional[Sequence[str]] = None,
) -> Dict[str, ImageInput]:
    """
    Resolve an image input into named single-channel sources.

    Parameters
    ----------
    image : str, Path, numpy.ndarray or mapping
        A single image, or a mapping of channel name to image (path or array)
        for multi-sequence data.
    mode : {None, 'rgb', 'hed'}, default=None
        Colour decomposition for a single colour image. None keeps the
        single-channel behaviour (colour files are converted to grey).
    channel_names : sequence of str, optional
        Subset of channels to keep.

    Returns
    -------
    dict
        Ordered mapping of channel name to source. A single-channel input is
        returned as ``{'': image}`` so feature names get no channel prefix.
    """
    if isinstance(image, Mapping):
        if mode is not None:
            raise ValueError(
                "channel_mode applies to a single colour image; for a mapping of "
                "channels (e.g. MRI sequences) leave it as None."
            )
        if not image:
            raise ValueError("The mapping of channels is empty.")
        for name in image:
            if not isinstance(name, str) or not name:
                raise ValueError(f"Channel names must be non-empty strings, got {name!r}.")
        selected = list(image) if channel_names is None else list(channel_names)
        unknown = set(selected) - set(image)
        if unknown:
            raise ValueError(f"Unknown channel(s) {sorted(unknown)}; available: {list(image)}.")
        return OrderedDict((name, image[name]) for name in selected)

    if mode is None:
        if channel_names is not None:
            raise ValueError("channel_names needs channel_mode or a mapping of channels.")
        return OrderedDict([('', image)])
    return OrderedDict(split_channels(image, mode, channel_names))
