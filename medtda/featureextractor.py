"""
Feature extraction module for MedTDA.

This module provides the FeatureExtractor class for extracting vectorized
TDA features from medical images.
"""

import inspect
import pickle
import numpy as np
from typing import Union, Optional, List, Dict, Tuple, Any, Callable, Mapping, Sequence, Set
from pathlib import Path
from collections import OrderedDict

from .barcodeextractor import BarcodeExtractor, _UNSET
from . import spectral
from .channels import CHANNEL_MODES, channel_sources
from .euler import euler_characteristic_transform, roi_radius
import pandas as pd
from . import vectorizers
from .base import warn_once


_SAMPLE_RANGE_METHODS = {
    'betti_curve', 'BettiCurve',
    'entropy_summary', 'EntropySummary',
    'euler_characteristic_curve', 'EulerCharacteristicCurve',
    'persistence_curve', 'PersCurve',
    'persistence_landscape', 'PersLandscape',
    'persistence_lifespan', 'PersLifespan',
    'persistence_silhouette', 'PersSilhouette',
}

_IM_RANGE_METHODS = {
    'persistence_image', 'PersImage',
}

# Persistence codebook methods (Zielinski et al.) and their clustering kind
_CODEBOOK_METHODS = {
    'persistence_bow': 'kmeans', 'PersBoW': 'kmeans',
    'persistence_vlad': 'kmeans', 'PersVLAD': 'kmeans',
    'stable_persistence_bow': 'gmm', 'StablePersBoW': 'gmm',
    'stable_persistence_vlad': 'gmm', 'StablePersVLAD': 'gmm',
}

_LEARNED_METHODS = {
    'atol', 'Atol',
    'template_function', 'TemplateFunction',
    'adaptive_template', 'AdaptiveTemplate',
} | set(_CODEBOOK_METHODS)

# Methods that combine all homology dimensions into one vector
_MULTI_DIMENSION_METHODS = {
    'euler_characteristic_curve', 'EulerCharacteristicCurve',
}

def _roi_value_range(channel_images: Sequence[Tuple[str, np.ndarray, Dict]]) -> Tuple[float, float]:
    """Min and max of the preprocessed values inside the ROIs of all channels."""
    lo, hi = np.inf, -np.inf
    for _, preprocessed, metadata in channel_images:
        roi = metadata.get('roi_mask')
        values = preprocessed if roi is None else preprocessed[roi]
        if values.size:
            lo, hi = min(lo, float(values.min())), max(hi, float(values.max()))
    return lo, hi


def _same_value(a: Any, b: Any) -> bool:
    """Compare parameter values, including arrays."""
    try:
        return bool(a == b)
    except (ValueError, TypeError):
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def _method_defaults(method_name: str) -> Dict[str, Any]:
    """Default parameter values of a vectorization method."""
    func = vectorizers.VECTORIZATION_METHODS[method_name]
    return {
        k: p.default for k, p in inspect.signature(func).parameters.items()  # type: ignore[arg-type]
        if p.default is not inspect.Parameter.empty
    }


def _learned_output_length(method_name: str, params: Dict[str, Any]) -> int:
    """Length of a learned method's feature vector for the given parameters."""
    defaults = _method_defaults(method_name)

    def get(key: str) -> int:
        return int(params.get(key, defaults[key]))

    name = vectorizers.VECTORIZATION_METHODS[method_name].__name__  # type: ignore[union-attr]
    if name == 'atol':
        return get('n_clusters')
    if name == 'template_function':
        return (get('d') - 1) ** 2
    if name == 'adaptive_template':
        return get('n_components')
    if 'vlad' in name:
        return 2 * get('n_words')
    return get('n_words')


def _group_by_complex(barcodes: Dict[str, np.ndarray]) -> Dict[str, Dict[str, np.ndarray]]:
    """Group barcode keys '{prefix}_H{d}' (or 'H{d}') into per-complex 'H{d}' dicts."""
    groups: Dict[str, Dict[str, np.ndarray]] = {}
    for key, bars in barcodes.items():
        prefix, _, dim_key = key.rpartition('_')
        if not (dim_key[:1] == 'H' and dim_key[1:].isdigit()):
            prefix, dim_key = '', key
        groups.setdefault(prefix, {})[dim_key] = bars
    return groups


# Default parameters of the Euler characteristic transform features
_ECT_DEFAULTS: Dict[str, Any] = {
    'n_directions': 8,
    'resolution': 32,
    'radius': None,
    'smooth': False,
}

# Default parameters of the BIG-Laplacian spectral features
_SPECTRAL_DEFAULTS: Dict[str, Any] = {
    'n_isovalues': 9,
    'n_eigenvalues': 5,
    'value_range': None,
    'max_cells': None,
}

# Methods with a random component (accept a ``random_state`` parameter)
_STOCHASTIC_METHODS = {
    'atol', 'Atol',
    'adaptive_template', 'AdaptiveTemplate',
} | set(_CODEBOOK_METHODS)


class FeatureExtractor:
    """
    Extract vectorized TDA features from medical images.
    
    This class handles the complete pipeline: image loading, preprocessing,
    persistent homology computation, and vectorization of barcodes into
    fixed-length feature vectors.
    
    Parameters
    ----------
    spacing : tuple or None, default=None
        Target voxel spacing for resampling (3D/4D only).
    window : tuple or None, default=None
        Windowing parameters as (center, width).
    normalize : bool, default=False
        Whether to apply normalization.
    normalize_method : {'minmax', 'zscore', 'robust'}, default='minmax'
        Normalization method (only used if normalize=True).
    normalize_region : {'roi', 'image', 'nonzero'}, default='roi'
        Voxels the normalization statistics are computed from: the ROI, the
        whole image (as PyRadiomics) or its non-zero voxels (e.g. the brain
        of a skull-stripped MRI). See ``Preprocessor``.
    clip_percentiles : tuple of float, optional
        If provided, clip intensities to percentile range (lower, upper) before
        normalization. For example, (1, 99) clips to 1st and 99th percentiles.
        Only applied if normalize=True.
    background_value : float or None, default=None
        Value to assign to background pixels when a mask is provided.
    label : int or None, default=None
        For multi-label masks, which label value to consider as foreground.
        If None, treat mask as binary (any non-zero value is foreground).
        Changed in version 0.2.0: the default was 1. Masks with several
        labels now use all non-zero labels unless a label is set
        (a warning is shown once).
    crop_to_roi : bool, default=True
        If True and a mask is provided, crop image and mask to the bounding
        box of the ROI with padding. This reduces memory usage and speeds up
        persistent homology computation.
    roi_padding : int, default=1
        Number of background pixels to include on all sides of the ROI when
        crop_to_roi is enabled.
    filtration_type : {'sublevel', 'superlevel'}, default='sublevel'
        Type of filtration for persistent homology.
    construction : {'T', 'V'}, default='T'
        Type of cubical complex construction:

        - 'T': T-construction (pixels/voxels as top-cells, 8-neighborhood in 2D)
        - 'V': V-construction (pixels/voxels as 0-cells, 4-neighborhood in 2D)
    max_dimension : int, default=-1
        Maximum homology dimension to compute.
        If -1, automatically determined based on image dimensionality.
    return_barcodes : bool, default=False
        If True, return computed barcodes along with features.
    vectorization_method : str or list, default='PersStats'
        Single method name or list of method names to apply.
        Options: 'AdaptiveTemplate', 'Atol', 'BettiCurve',
        'CarlssonCoordinates', 'ComplexPolynomial', 'EntropySummary',
        'EulerCharacteristicCurve', 'PersBoW', 'PersCurve', 'PersStats',
        'PersVLAD',
        'PersTropicalCoordinates', 'PersLandscape',
        'PersImage', 'PersLifespan', 'PersSilhouette', 'TemplateFunction',
        'TopologicalVector', 'StablePersBoW', 'StablePersVLAD'
    random_state : int, default=1
        Random seed used by stochastic vectorization methods ('Atol',
        'AdaptiveTemplate' and the persistence codebook methods) when fitting. A 'random_state' set through
        set_vectorization_params() for a method takes precedence.
    filtrations : str, mapping, or list of them, default='intensity'
        Scalar fields filtered by cubical PH: 'intensity', 'gaussian',
        'gradient', 'distance', 'radial', 'height' (see
        ``medtda.filtrations``). With several, feature names include the
        filtration label, e.g. 'PersStats_distance_H0_mean'.
    complex_type : {'cubical', 'lbp_rips'}, default='cubical'
        'cubical' computes cubical PH of the image intensities; 'lbp_rips'
        computes Vietoris-Rips PH of uniform-LBP landmark point clouds (see
        ``BarcodeExtractor`` and ``set_lbp_params()``). With 'lbp_rips',
        feature names contain the landmark set, e.g. 'PersStats_k3r0_H1_mean'.
    channel_mode : {None, 'rgb', 'hed'}, default=None
        Split 2D colour images into channels ('rgb': R, G, B; 'hed':
        haematoxylin, eosin and DAB stains by colour deconvolution) and
        process each channel separately. Multi-sequence images (e.g. MRI
        T1/T2/FLAIR) are instead passed to ``execute`` as a mapping of channel
        name to image. Feature names then include the channel, e.g.
        'PersStats_H_H0_mean'. Dataset-level ranges are shared across channels,
        so ``normalize=True`` is recommended.
    channel_names : sequence of str, optional
        Subset of channels to use, e.g. ['H', 'E'].
    ect_features : bool, default=False
        If True, also compute the Euler characteristic transform of the mask
        (lesion shape; see ``medtda.euler`` and ``set_ect_params()``). Needs a
        mask; ``fit()`` sets the threshold radius from the training masks.
    spectral_features : bool, default=False
        If True, also compute BIG-Laplacian spectral features of the
        preprocessed image within the ROI across isovalues (see
        ``medtda.spectral.spectral_features`` and ``set_spectral_params()``).
        Off by default because it is slower than persistent homology.

    Examples
    --------
    >>> from medtda import FeatureExtractor
    >>> extractor = FeatureExtractor(
    ...     normalize=True,
    ...     vectorization_method='PersStats'
    ... )
    >>> features = extractor.execute('image.nii.gz', 'mask.nii.gz')
    >>> print(features.keys())  # e.g., dict_keys(['PersStats_H0_mean', ...])
    """
    
    def __init__(
        self,
        spacing: Optional[Tuple[float, ...]] = None,
        window: Optional[Tuple[float, float]] = None,
        normalize: bool = False,
        normalize_method: str = 'minmax',
        clip_percentiles: Optional[Tuple[float, float]] = None,
        background_value: Optional[float] = None,
        label: Optional[int] = None,
        crop_to_roi: bool = True,
        roi_padding: int = 1,
        filtration_type: str = 'sublevel',
        construction: str = 'T',
        max_dimension: int = -1,
        return_barcodes: bool = False,
        vectorization_method: Union[str, List[str]] = 'PersStats',
        random_state: int = 1,
        spectral_features: bool = False,
        complex_type: str = 'cubical',
        channel_mode: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        filtrations: Any = 'intensity',
        ect_features: bool = False,
        normalize_region: str = 'roi'
    ):
        """Initialize FeatureExtractor with parameters."""
        # Initialize BarcodeExtractor for PH computation
        self.barcode_extractor = BarcodeExtractor(
            spacing=spacing,
            window=window,
            normalize=normalize,
            normalize_method=normalize_method,
            clip_percentiles=clip_percentiles,
            background_value=background_value,
            label=label,
            crop_to_roi=crop_to_roi,
            roi_padding=roi_padding,
            filtration_type=filtration_type,
            construction=construction,
            max_dimension=max_dimension,
            complex_type=complex_type,
            filtrations=filtrations,
            normalize_region=normalize_region
        )
        
        # Store vectorization parameters
        self.return_barcodes = return_barcodes
        self.random_state = random_state
        self._vectorization_methods: Dict[str, bool] = {}
        self._vectorization_params: Dict[str, Dict[str, Any]] = {}
        self._fitted_models: Dict[str, Dict[str, Any]] = {}
        # (scope, key) of values set by fit(), which a later fit() may replace;
        # values set by the user are kept. Scope is a method name, 'spectral'
        # or 'ect'.
        self._fitted_params: Set[Tuple[str, str]] = set()
        # Methods whose models come from load_fitted_models(); fit() keeps them
        self._loaded_models: Set[str] = set()
        self.spectral_features = spectral_features
        self._spectral_params: Dict[str, Any] = dict(_SPECTRAL_DEFAULTS)
        self.set_channels(channel_mode, channel_names)
        self.ect_features = ect_features
        self._ect_params: Dict[str, Any] = dict(_ECT_DEFAULTS)
        
        # Initialize vectorization methods
        if isinstance(vectorization_method, str):
            vectorization_method = [vectorization_method]
        
        for method in vectorization_method:
            self._validate_vectorization_method(method)
            self._vectorization_methods[method] = True
            self._vectorization_params[method] = {}
    
    def _validate_vectorization_method(self, method: str) -> None:
        """Validate that vectorization method exists."""
        if method not in vectorizers.VECTORIZATION_METHODS:
            available = list(set([k for k in vectorizers.VECTORIZATION_METHODS.keys() 
                                  if k[0].isupper()]))  # Get PascalCase names
            raise ValueError(
                f"Unknown vectorization method '{method}'. "
                f"Available methods: {available}"
            )
    
    # Preprocessing parameter setters (delegate to BarcodeExtractor)
    def set_spacing(self, spacing: Optional[Tuple[float, ...]]) -> None:
        """Update spacing parameter."""
        self.barcode_extractor.set_spacing(spacing)
    
    def set_window(self, window_center: float, window_width: float) -> None:
        """Set windowing parameters."""
        self.barcode_extractor.set_window(window_center, window_width)
    
    def set_normalize(self, enabled: bool, method: str = 'minmax',
                      region: Optional[str] = None) -> None:
        """Enable/disable normalization and set method (and region, if given)."""
        self.barcode_extractor.set_normalize(enabled, method, region)
    
    def set_clip_percentiles(self, percentiles: Optional[Tuple[float, float]]) -> None:
        """
        Set percentile clipping for outlier removal.
        
        Parameters
        ----------
        percentiles : tuple of float or None
            If provided, should be (lower_percentile, upper_percentile) where
            0 <= lower_percentile < upper_percentile <= 100. Values outside
            these percentiles will be clipped. Set to None to disable clipping.
        """
        self.barcode_extractor.set_clip_percentiles(percentiles)
    
    def set_background_value(self, value: Optional[float]) -> None:
        """Set background value for masked regions."""
        self.barcode_extractor.set_background_value(value)
    
    def set_label(self, label: Optional[int]) -> None:
        """
        Set label value to extract from multi-label mask.
        
        Parameters
        ----------
        label : int or None
            Label value to extract. If None, treat mask as binary.
        """
        self.barcode_extractor.set_label(label)
    
    def set_filtration_type(self, filtration_type: str) -> None:
        """Set persistent homology filtration type."""
        self.barcode_extractor.set_filtration_type(filtration_type)
    
    def set_construction(self, construction: str) -> None:
        """Set cubical complex construction type."""
        self.barcode_extractor.set_construction(construction)
    
    def set_max_dimension(self, max_dimension: int) -> None:
        """Set maximum homology dimension to compute."""
        self.barcode_extractor.set_max_dimension(max_dimension)

    def set_filtrations(self, filtrations: Any) -> None:
        """Set the scalar field(s) filtered by cubical PH (see BarcodeExtractor)."""
        self.barcode_extractor.set_filtrations(filtrations)

    def set_complex_type(self, complex_type: str) -> None:
        """Set how barcodes are computed ('cubical' or 'lbp_rips')."""
        self.barcode_extractor.set_complex_type(complex_type)

    def set_lbp_params(self, **params) -> None:
        """Update settings of the 'lbp_rips' barcodes (see BarcodeExtractor.set_lbp_params)."""
        self.barcode_extractor.set_lbp_params(**params)
    
    def set_return_barcodes(self, return_barcodes: bool) -> None:
        """
        Enable/disable barcode return.
        
        Parameters
        ----------
        return_barcodes : bool
            If True, execute() returns (features, barcodes) tuple.
        """
        self.return_barcodes = return_barcodes

    def set_random_state(self, random_state: int) -> None:
        """
        Set random seed for stochastic vectorization methods.

        Parameters
        ----------
        random_state : int
            Random seed used by 'Atol', 'AdaptiveTemplate' and the BoW / VLAD
            methods when fitting.
        """
        self.random_state = random_state

    def set_channels(
        self,
        channel_mode: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
    ) -> None:
        """
        Set how colour or multi-channel images are split into channels.

        Parameters
        ----------
        channel_mode : {None, 'rgb', 'hed'}, default=None
            None keeps single-channel processing (colour files are converted
            to grey). 'rgb' or 'hed' (haematoxylin/eosin/DAB colour
            deconvolution) split a 2D colour image into channels.
        channel_names : sequence of str, optional
            Subset of channels to use (e.g. ['H', 'E'], or names of a mapping
            of channel images passed to ``execute``).
        """
        if channel_mode is not None and channel_mode not in CHANNEL_MODES:
            raise ValueError(
                f"channel_mode must be None or one of {CHANNEL_MODES}, got {channel_mode!r}."
            )
        self.channel_mode = channel_mode
        self.channel_names = None if channel_names is None else list(channel_names)

    def set_ect_features(self, enabled: bool) -> None:
        """Enable or disable Euler characteristic transform features of the mask."""
        self.ect_features = enabled

    def set_ect_params(self, **params) -> None:
        """
        Update parameters of the Euler characteristic transform features.

        Parameters
        ----------
        **params
            Any of ``n_directions`` (default 8), ``resolution`` (32),
            ``radius`` (None; set by ``fit()``) and ``smooth`` (False). See
            ``medtda.euler.euler_characteristic_transform``.
        """
        unknown = set(params) - set(_ECT_DEFAULTS)
        if unknown:
            raise ValueError(
                f"Unknown ECT parameter(s) {sorted(unknown)}. Accepted: {sorted(_ECT_DEFAULTS)}"
            )
        self._ect_params.update(params)
        self._fitted_params -= {('ect', key) for key in params}

    def get_ect_params(self) -> Dict[str, Any]:
        """Return the current Euler characteristic transform parameters."""
        return dict(self._ect_params)

    def ect_features_from(
        self, channel_images: Sequence[Tuple[str, np.ndarray, Dict]]
    ) -> Dict[str, float]:
        """ECT features of the (shared) ROI of preprocessed channel images."""
        roi = channel_images[0][2].get('roi_mask') if channel_images else None
        if roi is None:
            raise ValueError("Euler characteristic transform features need a mask.")
        return euler_characteristic_transform(roi, **self._ect_params)

    def set_spectral_features(self, enabled: bool) -> None:
        """Enable or disable BIG-Laplacian spectral features."""
        self.spectral_features = enabled

    def set_spectral_params(self, **params) -> None:
        """
        Update parameters for the BIG-Laplacian spectral features.

        Parameters
        ----------
        **params
            Any of ``n_isovalues`` (default 9), ``n_eigenvalues`` (default 5),
            ``value_range`` (default None; set by ``fit()``) and ``max_cells``
            (default None). See ``medtda.spectral.spectral_features``.
        """
        unknown = set(params) - set(_SPECTRAL_DEFAULTS)
        if unknown:
            raise ValueError(
                f"Unknown spectral parameter(s) {sorted(unknown)}. "
                f"Accepted: {sorted(_SPECTRAL_DEFAULTS)}"
            )
        self._spectral_params.update(params)
        self._fitted_params -= {('spectral', key) for key in params}

    def get_spectral_params(self) -> Dict[str, Any]:
        """Return the current BIG-Laplacian spectral parameters."""
        return dict(self._spectral_params)

    # Vectorization method management
    def set_vectorization_method(self, method: str, **params) -> None:
        """
        Set a single vectorization method with optional parameters.
        
        This replaces all currently enabled methods with just this one.
        
        Parameters
        ----------
        method : str
            Vectorization method name.
        **params
            Method-specific parameters.
        """
        self._validate_vectorization_method(method)
        self._vectorization_methods = {method: True}
        self._vectorization_params = {method: params}
        self._fitted_models.clear()
        self._loaded_models.clear()
        self._fitted_params = {p for p in self._fitted_params if p[0] in ('spectral', 'ect')}
    
    def set_vectorization_params(self, method: str, **params) -> None:
        """
        Update parameters for a vectorization method.
        
        Parameters
        ----------
        method : str
            Vectorization method name.
        **params
            Method-specific parameters to update.
        """
        if method not in self._vectorization_methods:
            raise ValueError(
                f"Method '{method}' is not enabled. "
                f"Enable it first using enable_vectorization_methods()."
            )
        current = self._vectorization_params[method]
        previous = {**_method_defaults(method), **current}
        changed = any(
            key not in previous or not _same_value(previous[key], value)
            for key, value in params.items()
        )
        current.update(params)
        self._fitted_params -= {(method, key) for key in params}
        # A learned model fitted with other parameters no longer applies
        if changed and method in _LEARNED_METHODS:
            self._fitted_models.pop(method, None)
            self._loaded_models.discard(method)
    
    def enable_vectorization_methods(self, methods: List[str]) -> None:
        """
        Enable multiple vectorization methods.
        
        Parameters
        ----------
        methods : list of str
            List of method names to enable.
        """
        for method in methods:
            self._validate_vectorization_method(method)
            self._vectorization_methods[method] = True
            if method not in self._vectorization_params:
                self._vectorization_params[method] = {}
    
    def enable_all_vectorization_methods(self) -> None:
        """Enable all available vectorization methods."""
        # Get unique PascalCase method names
        all_methods = [k for k in vectorizers.VECTORIZATION_METHODS.keys() 
                      if k[0].isupper()]
        self.enable_vectorization_methods(all_methods)
    
    def disable_vectorization_method(self, method: str) -> None:
        """
        Disable a specific vectorization method.
        
        Parameters
        ----------
        method : str
            Method name to disable.
        """
        if method in self._vectorization_methods:
            del self._vectorization_methods[method]
            if method in self._vectorization_params:
                del self._vectorization_params[method]
            self._fitted_models.pop(method, None)
            self._loaded_models.discard(method)
            self._fitted_params = {p for p in self._fitted_params if p[0] != method}
    
    def get_enabled_vectorization_methods(self) -> List[str]:
        """
        Get list of currently enabled vectorization methods.
        
        Returns
        -------
        list of str
            Enabled method names.
        """
        return list(self._vectorization_methods.keys())
    
    def get_vectorization_params(self, method: str) -> Dict:
        """
        Get current parameters for a vectorization method.
        
        Parameters
        ----------
        method : str
            Method name.
            
        Returns
        -------
        dict
            Current parameters for the method.
        """
        if method not in self._vectorization_params:
            return {}
        return self._vectorization_params[method].copy()
    
    def get_settings(self) -> Dict:
        """
        Get current settings for extraction.
        
        Returns
        -------
        dict
            Dictionary containing all current settings.
        """
        barcode_settings = self.barcode_extractor.get_settings()
        return {
            **barcode_settings,
            'return_barcodes': self.return_barcodes,
            'random_state': self.random_state,
            'vectorization_methods': self.get_enabled_vectorization_methods(),
            'vectorization_params': self._vectorization_params.copy(),
            'channel_mode': self.channel_mode,
            'channel_names': self.channel_names,
            'ect_features': self.ect_features,
            'ect_params': self.get_ect_params(),
            'spectral_features': self.spectral_features,
            'spectral_params': self.get_spectral_params(),
        }
    
    def fit_barcodes(
        self,
        barcodes_list: Sequence[Dict[str, np.ndarray]],
    ) -> "FeatureExtractor":
        """
        Fit global vectorization domain bounds from precomputed barcodes.

        Computes dataset-wide filtration and persistence bounds across all
        provided barcode dictionaries and stores ``sample_range`` / ``im_range``
        for any enabled grid-based vectorization methods, and fits the
        learned models. The spectral ``value_range`` needs the images and is
        only set by ``fit()``.

        Values set by the user (e.g. a fixed ``sample_range``) and models
        loaded with ``load_fitted_models()`` are kept; values from an earlier
        fit are replaced.

        Parameters
        ----------
        barcodes_list : sequence of dict
            Sequence of barcode dictionaries (e.g., returned by
            ``BarcodeExtractor.execute``), mapping dimension keys to
            ``(n_features, 2)`` arrays.

        Returns
        -------
        self : FeatureExtractor
            Fitted extractor instance.
        """
        arrays = [
            np.asarray(bc, dtype=np.float64)
            for barcodes in barcodes_list
            for bc in barcodes.values()
            if np.size(bc) > 0
        ]
        if not arrays:
            raise ValueError(
                "Cannot fit vectorization ranges: all provided barcodes are empty."
            )

        all_bars = np.vstack(arrays)
        b_min = float(np.min(all_bars[:, 0]))
        b_max = float(np.max(all_bars[:, 0]))
        d_max = float(np.max(all_bars[:, 1]))
        lifespans = all_bars[:, 1] - all_bars[:, 0]
        p_min = float(np.min(lifespans))
        p_max = float(np.max(lifespans))

        for method_name in self._vectorization_methods:
            if method_name in _SAMPLE_RANGE_METHODS:
                self._fit_value(
                    method_name, 'sample_range', self._vectorization_params[method_name],
                    [b_min, d_max],
                )
            elif method_name in _IM_RANGE_METHODS:
                self._fit_value(
                    method_name, 'im_range', self._vectorization_params[method_name],
                    [b_min, b_max, p_min, p_max],
                )
            elif method_name in _LEARNED_METHODS and method_name not in self._loaded_models:
                dim_keys = list(dict.fromkeys(
                    k for bcs in barcodes_list for k in bcs.keys()
                ))
                params = self._vectorization_params.get(method_name, {})
                dim_models: Dict[str, Any] = {}
                for dim_key in dim_keys:
                    dim_bcs = [bcs[dim_key] for bcs in barcodes_list if dim_key in bcs]
                    if method_name in ('atol', 'Atol'):
                        dim_models[dim_key] = vectorizers.fit_atol(
                            dim_bcs,
                            n_clusters=params.get('n_clusters', 2),
                            random_state=params.get('random_state', self.random_state),
                        )
                    elif method_name in ('template_function', 'TemplateFunction'):
                        dim_models[dim_key] = vectorizers.fit_template_function(
                            dim_bcs,
                            d=params.get('d', 5),
                            padding=params.get('padding', 0.05),
                        )
                    elif method_name in ('adaptive_template', 'AdaptiveTemplate'):
                        dim_models[dim_key] = vectorizers.fit_adaptive_template(
                            dim_bcs,
                            n_components=params.get('n_components', 25),
                            random_state=params.get('random_state', self.random_state),
                        )
                    elif method_name in _CODEBOOK_METHODS:
                        dim_models[dim_key] = vectorizers.fit_persistence_codebook(
                            dim_bcs,
                            kind=_CODEBOOK_METHODS[method_name],
                            n_words=params.get('n_words', 10),
                            n_samples=params.get('n_samples', 10000),
                            weighted_sampling=params.get('weighted_sampling', True),
                            random_state=params.get('random_state', self.random_state),
                        )
                self._fitted_models[method_name] = dim_models

        return self

    def _fit_value(self, scope: str, key: str, store: Dict[str, Any], value: Any) -> None:
        """Store a fitted value unless the user has set this parameter."""
        if store.get(key) is not None and (scope, key) not in self._fitted_params:
            return
        store[key] = value
        self._fitted_params.add((scope, key))

    def save_fitted_models(self, path: Union[str, Path]) -> None:
        """
        Save fitted per-dimension vectorization models to disk.

        Parameters
        ----------
        path : str or Path
            Output file path (pickle format).

        Notes
        -----
        Models are saved with pickle, so the file can only be loaded with
        compatible versions of MedTDA, GUDHI, and scikit-learn.
        """
        with open(path, 'wb') as f:
            pickle.dump(self._fitted_models, f)

    def load_fitted_models(self, path: Union[str, Path]) -> "FeatureExtractor":
        """
        Load fitted per-dimension vectorization models from disk.

        Parameters
        ----------
        path : str or Path
            File created by save_fitted_models().

        Returns
        -------
        self : FeatureExtractor
            Extractor with the loaded models.

        Warnings
        --------
        Loading a pickle file can execute arbitrary code. Only load files
        you created yourself or obtained from a trusted source.
        """
        with open(path, 'rb') as f:
            fitted_models = pickle.load(f)
        if not isinstance(fitted_models, dict) or not all(
            isinstance(v, dict) for v in fitted_models.values()
        ):
            raise ValueError(
                f"File {path} does not contain fitted vectorization models "
                "created by save_fitted_models()."
            )
        self._fitted_models = fitted_models
        self._loaded_models = set(fitted_models)
        return self

    def fit(
        self,
        images: Sequence[Union[str, Path, np.ndarray]],
        masks: Optional[Sequence[Optional[Union[str, Path, np.ndarray]]]] = None,
        labels: Optional[Sequence[Optional[int]]] = None,
    ) -> "FeatureExtractor":
        """
        Fit global vectorization domain bounds across a dataset of images.

        Extracts barcodes for all provided images and sets shared
        ``sample_range`` / ``im_range`` parameters on enabled grid-based
        vectorizers so feature columns are comparable across images. With
        spectral features enabled, also sets their ``value_range`` to the
        range of preprocessed values inside the ROIs. Values set by the user
        are kept (see ``fit_barcodes``).

        Parameters
        ----------
        images : sequence of str, Path, or numpy.ndarray
            Input images.
        masks : sequence of str, Path, numpy.ndarray, or None, optional
            Optional masks aligned with ``images``.
        labels : sequence of int or None, optional
            Optional mask labels aligned with ``images``.

        Returns
        -------
        self : FeatureExtractor
            Fitted extractor instance.
        """
        n_images = len(images)
        if masks is not None and len(masks) != n_images:
            raise ValueError(
                f"Length of masks ({len(masks)}) must match images ({n_images})."
            )
        if labels is not None and len(labels) != n_images:
            raise ValueError(
                f"Length of labels ({len(labels)}) must match images ({n_images})."
            )

        barcodes_list = []
        roi_min, roi_max = np.inf, -np.inf
        max_radius = 0.0
        for idx, image in enumerate(images):
            mask = masks[idx] if masks is not None else None
            label = labels[idx] if labels is not None else _UNSET
            barcodes, channel_images = self._extract(image, mask, label)  # type: ignore[arg-type]
            barcodes_list.append(barcodes)
            if self.spectral_features:
                lo, hi = _roi_value_range(channel_images)
                roi_min, roi_max = min(roi_min, lo), max(roi_max, hi)
            if self.ect_features and channel_images[0][2].get('roi_mask') is not None:
                max_radius = max(max_radius, roi_radius(channel_images[0][2]['roi_mask']))

        if self.spectral_features and np.isfinite(roi_min):
            self._fit_value('spectral', 'value_range', self._spectral_params, [roi_min, roi_max])
        if self.ect_features and max_radius > 0:
            self._fit_value('ect', 'radius', self._ect_params, max_radius)

        return self.fit_barcodes(barcodes_list)

    def vectorize_barcodes(
        self,
        barcodes: Dict[str, np.ndarray],
    ) -> Dict[str, Any]:
        """
        Vectorize precomputed persistence barcodes into a feature dictionary.

        Parameters
        ----------
        barcodes : dict of str to numpy.ndarray
            Barcode dictionary mapping dimension keys (e.g., ``'H0'``, ``'H1'``)
            to ``(n_features, 2)`` arrays.

        Returns
        -------
        dict
            Feature dictionary with keys following MedTDA naming conventions.
        """
        features: Dict[str, Any] = dict()

        for method_name in self.get_enabled_vectorization_methods():
            method_params = dict(self._vectorization_params.get(method_name, {}))
            method_func: Callable[..., Any] = vectorizers.VECTORIZATION_METHODS[method_name]  # type: ignore[assignment,index]
            fitted_by_dim = self._fitted_models.get(method_name, {})

            if method_name in _MULTI_DIMENSION_METHODS:
                # One vector from all dimensions of each complex; feature names
                # have no dimension key ('{method}_f{i}', or
                # '{method}_{landmark set}_f{i}' for LBP point clouds)
                if self.barcode_extractor.complex_type == 'lbp_rips':
                    warn_once(
                        f"{method_name}: Rips barcodes include only dimensions up to "
                        "max_dimension, so the curve is a truncated Euler characteristic."
                    )
                elif self.barcode_extractor.max_dimension != -1:
                    warn_once(
                        f"{method_name}: max_dimension is set to "
                        f"{self.barcode_extractor.max_dimension}, so the curve may "
                        "miss higher homology dimensions and differ from the Euler "
                        "characteristic. Use max_dimension=-1 to compute all dimensions."
                    )
                for prefix, group in _group_by_complex(barcodes).items():
                    feature_vector = method_func(group, **method_params)
                    name = f"{method_name}_{prefix}" if prefix else method_name
                    for i, feat_value in enumerate(feature_vector):
                        features[f"{name}_f{i}"] = feat_value
                continue

            for dim_key, barcode in barcodes.items():
                call_params = dict(method_params)
                if method_name in _STOCHASTIC_METHODS:
                    call_params.setdefault('random_state', self.random_state)
                fitted_val = fitted_by_dim.get(dim_key)
                if method_name in _LEARNED_METHODS and fitted_by_dim and fitted_val is None:
                    # No training points in this dimension: a zero vector
                    # instead of a model fitted on this barcode alone
                    feature_vector = np.zeros(_learned_output_length(method_name, method_params))
                elif method_name in _LEARNED_METHODS and dim_key in fitted_by_dim:
                    if method_name in ('atol', 'Atol'):
                        call_params['fitted_model'] = fitted_val
                    elif method_name in ('template_function', 'TemplateFunction'):
                        if fitted_val is not None:
                            call_params['centers'] = fitted_val[0]
                            call_params['delta'] = fitted_val[1]
                    elif method_name in ('adaptive_template', 'AdaptiveTemplate'):
                        call_params['fitted_ellipses'] = fitted_val
                    elif method_name in _CODEBOOK_METHODS:
                        call_params['codebook'] = fitted_val
                    feature_vector = method_func(barcode, **call_params)
                else:
                    feature_vector = method_func(barcode, **call_params)

                if isinstance(feature_vector, dict):
                    for feat_name, feat_value in feature_vector.items():
                        full_name = f"{method_name}_{dim_key}_{feat_name}"
                        features[full_name] = feat_value
                else:
                    for i, feat_value in enumerate(feature_vector):
                        full_name = f"{method_name}_{dim_key}_f{i}"
                        features[full_name] = feat_value

        return features

    def _extract(
        self,
        image: Union[str, Path, np.ndarray, Mapping[str, Union[str, Path, np.ndarray]]],
        mask: Optional[Union[str, Path, np.ndarray]] = None,
        label: Optional[int] = _UNSET  # type: ignore[assignment]
    ) -> Tuple[Dict[str, np.ndarray], List[Tuple[str, np.ndarray, Dict]]]:
        """
        Preprocess each channel and compute its barcodes.

        Returns the merged barcodes (keys prefixed with the channel name for
        multi-channel input, e.g. 'H_H0') and a list of
        (channel name, preprocessed image, preprocessing metadata).
        """
        sources = channel_sources(image, self.channel_mode, self.channel_names)
        barcodes: Dict[str, np.ndarray] = {}
        channel_images: List[Tuple[str, np.ndarray, Dict]] = []
        for name, source in sources.items():
            bars, preprocessed, metadata = self.barcode_extractor._execute_with_image(
                source, mask, label
            )
            for key, value in bars.items():
                barcodes[f"{name}_{key}" if name else key] = value
            channel_images.append((name, preprocessed, metadata))
        return barcodes, channel_images

    def _preprocess_channels(
        self,
        image: Union[str, Path, np.ndarray, Mapping[str, Union[str, Path, np.ndarray]]],
        mask: Optional[Union[str, Path, np.ndarray]] = None,
        label: Optional[int] = _UNSET  # type: ignore[assignment]
    ) -> List[Tuple[str, np.ndarray, Dict]]:
        """Preprocess each channel without computing barcodes."""
        preprocessor = self.barcode_extractor.preprocessor
        out: List[Tuple[str, np.ndarray, Dict]] = []
        for name, source in channel_sources(image, self.channel_mode, self.channel_names).items():
            preprocessed, metadata = preprocessor.preprocess(source, mask, label)
            out.append((name, preprocessed, metadata))
        return out

    def extract_persistence_pairs(
        self,
        image: Union[str, Path, np.ndarray, Mapping[str, Union[str, Path, np.ndarray]]],
        mask: Optional[Union[str, Path, np.ndarray]] = None,
        label: Optional[int] = _UNSET  # type: ignore[assignment]
    ) -> 'pd.DataFrame':
        """
        Compute persistence pairs with their image locations for every channel.

        See ``BarcodeExtractor.extract_persistence_pairs``. For multi-channel
        input a ``channel`` column is added.

        Parameters
        ----------
        image : str, Path, numpy.ndarray or mapping
            Input image, or a mapping of channel name to image.
        mask : str, Path, numpy.ndarray, or None, default=None
            Optional mask, shared by all channels.
        label : int or None, optional
            Label value to extract from mask. If None, uses instance default.

        Returns
        -------
        pandas.DataFrame
            Persistence pairs with locations.
        """
        tables = []
        for name, source in channel_sources(image, self.channel_mode, self.channel_names).items():
            table = self.barcode_extractor.extract_persistence_pairs(source, mask, label)
            if name:
                table.insert(0, 'channel', name)
            tables.append(table)
        return pd.concat(tables, ignore_index=True)

    def extract_barcodes(
        self,
        image: Union[str, Path, np.ndarray, Mapping[str, Union[str, Path, np.ndarray]]],
        mask: Optional[Union[str, Path, np.ndarray]] = None,
        label: Optional[int] = _UNSET  # type: ignore[assignment]
    ) -> Dict[str, np.ndarray]:
        """
        Compute barcodes with this extractor's preprocessing and channel settings.

        Parameters
        ----------
        image : str, Path, numpy.ndarray or mapping
            Input image, or a mapping of channel name to image for
            multi-sequence data (e.g. ``{'T1': path, 'T2': path}``).
        mask : str, Path, numpy.ndarray, or None, default=None
            Optional mask, shared by all channels.
        label : int or None, optional
            Label value to extract from mask. If None, uses instance default.

        Returns
        -------
        dict
            Barcodes; for multi-channel input the keys start with the channel
            name, e.g. ``'H_H0'`` or ``'T1_H1'``.
        """
        return self._extract(image, mask, label)[0]

    def spectral_features_from(
        self, channel_images: Sequence[Tuple[str, np.ndarray, Dict]]
    ) -> Dict[str, float]:
        """Spectral features of preprocessed channel images (names include the channel)."""
        features: Dict[str, float] = OrderedDict()
        for name, preprocessed, metadata in channel_images:
            feats = spectral.spectral_features(
                preprocessed,
                mask=metadata.get('roi_mask'),
                filtration=self.barcode_extractor.filtration_type,
                **self._spectral_params,
            )
            prefix = 'big_laplacian_'
            for key, value in feats.items():
                features[key.replace(prefix, f"{prefix}{name}_", 1) if name else key] = value
        return features

    def execute(
        self,
        image: Union[str, Path, np.ndarray, Mapping[str, Union[str, Path, np.ndarray]]],
        mask: Optional[Union[str, Path, np.ndarray]] = None,
        label: Optional[int] = _UNSET  # type: ignore[assignment]
    ) -> Union[Dict[str, Any], Tuple[Dict[str, Any], Dict[str, np.ndarray]]]:
        """
        Execute feature extraction pipeline.
        
        This method performs:
        1. Preprocess image (via BarcodeExtractor)
        2. Compute persistent homology (get barcodes)
        3. Vectorize barcodes using enabled methods
        4. Format features with naming convention
        
        Parameters
        ----------
        image : str, Path, or numpy.ndarray
            Input image.
        mask : str, Path, numpy.ndarray, or None, default=None
            Optional mask.
        label : int or None, optional
            Label value to extract from mask. If None, uses instance default.
            
        Returns
        -------
        features : OrderedDict
            Feature dictionary with keys following naming convention:

            - Dict-based methods (e.g., PersStats): '{method}_{dimension}_{feature_name}'
            - Array-based methods (e.g., BettiCurve): '{method}_{dimension}_f{index}'
            - Spectral features (if enabled): 'big_laplacian_c{isovalue}_{feature}'
        barcodes : dict (optional)
            If return_barcodes=True, returns (features, barcodes) tuple.
            
        Examples
        --------
        >>> extractor = FeatureExtractor(
        ...     normalize=True,
        ...     vectorization_method=['PersStats', 'BettiCurve']
        ... )
        >>> features = extractor.execute('image.nii.gz')
        >>> print(list(features.keys())[:5])  # First 5 feature names
        """
        # Step 1: Extract barcodes (per channel for multi-channel input)
        barcodes, channel_images = self._extract(image, mask, label)

        # Step 2: Vectorize barcodes for each enabled method
        features = self.vectorize_barcodes(barcodes)

        # Step 3 (optional): spectral features of the preprocessed image(s)
        if self.spectral_features:
            features.update(self.spectral_features_from(channel_images))

        # Step 4 (optional): Euler characteristic transform of the mask
        if self.ect_features:
            features.update(self.ect_features_from(channel_images))

        # Step 3: Return features (and optionally barcodes)
        if self.return_barcodes:
            return features, barcodes
        else:
            return features
