"""
Barcode extraction module for MedTDA.

This module provides the BarcodeExtractor class for extracting raw persistence
barcodes from medical images without vectorization.
"""

import numpy as np
from typing import Any, Union, Optional, List, Dict, Tuple
from pathlib import Path

from .preprocessor import Preprocessor, _UNSET
from .loaders import load_image, load_mask
from .ph_computer import compute_ph
from .lbp import lbp_rips_barcodes
from .localization import add_original_coordinates, persistence_pairs
from .filtrations import filtration_images, validate_filtrations
from .filtrations import is_default as filtrations_is_default
from .base import warn_once
import pandas as pd

_COMPLEX_TYPES = ('cubical', 'lbp_rips')

# Default settings of the 'lbp_rips' barcodes (see medtda.lbp)
_LBP_DEFAULTS: Dict[str, Any] = {
    'run_lengths': (3, 4),
    'starts': None,
    'rule': 'standard',
    'planes': ('xy', 'xz', 'yz'),
    'max_edge_length': None,
    'max_points': None,
    'random_state': 1,
}


class BarcodeExtractor:
    """
    Extract raw persistence barcodes from medical images.
    
    This class handles the full pipeline: image loading, preprocessing,
    and persistent homology computation, returning raw barcodes without
    vectorization.
    
    Parameters
    ----------
    spacing : tuple or None, default=None
        Target voxel spacing for resampling (3D/4D only).
        If None, no resampling is performed.
    window : tuple or None, default=None
        Windowing parameters as (center, width).
        If None, no windowing is applied.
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
        If None, automatically determined based on normalization and dimensionality.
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
        Maximum homology dimension to compute (computes H0, H1, ..., H_max_dimension).
        If -1, automatically determined based on image dimensionality (uses ndim - 1);
        for ``complex_type='lbp_rips'``, -1 means H0 and H1.
    complex_type : {'cubical', 'lbp_rips'}, default='cubical'
        How barcodes are computed:

        - 'cubical': cubical persistent homology of the image intensities.
        - 'lbp_rips': Vietoris-Rips persistent homology of uniform local binary
          pattern landmark point clouds (see ``medtda.lbp``); settings via
          ``set_lbp_params()``. Barcode keys are then '{landmark set}_H{d}'.
          ``filtration_type`` and ``construction`` do not apply.
    filtrations : str, mapping, or list of them, default='intensity'
        Scalar fields filtered by cubical PH (see ``medtda.filtrations``):
        'intensity', 'gaussian', 'gradient', 'distance', 'radial', 'height',
        or a mapping with 'name', its parameters and an optional 'label'
        (e.g. ``{'name': 'gradient', 'sigma': 2}``). With anything other than
        intensity alone, barcode keys start with the filtration label, e.g.
        'distance_H0'. Only for ``complex_type='cubical'``.
        
    Examples
    --------
    >>> from medtda import BarcodeExtractor
    >>> extractor = BarcodeExtractor(
    ...     normalize=True,
    ...     normalize_method='minmax',
    ...     filtration_type='sublevel',
    ...     max_dimension=2
    ... )
    >>> barcodes = extractor.execute(
    ...     image='path/to/image.nii.gz',
    ...     mask='path/to/mask.nii.gz'
    ... )
    >>> print(barcodes.keys())  # e.g., dict_keys(['H0', 'H1', 'H2'])
    >>> print(barcodes['H1'].shape)  # (n_features, 2) for (birth, death) pairs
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
        complex_type: str = 'cubical',
        filtrations: Any = 'intensity',
        normalize_region: str = 'roi'
    ):
        """Initialize BarcodeExtractor with parameters."""
        # Initialize preprocessor with preprocessing parameters
        self.preprocessor = Preprocessor(
            spacing=spacing,
            window=window,
            normalize=normalize,
            normalize_method=normalize_method,
            clip_percentiles=clip_percentiles,
            background_value=background_value,
            label=label,
            crop_to_roi=crop_to_roi,
            roi_padding=roi_padding,
            normalize_region=normalize_region
        )
        
        # Store PH computation parameters
        self.filtration_type = filtration_type
        self.construction = construction
        self.max_dimension = max_dimension
        self.complex_type = complex_type
        self.lbp_params: Dict[str, Any] = dict(_LBP_DEFAULTS)
        self.filtrations = validate_filtrations(filtrations)
        
        # Validate parameters
        self._validate_parameters()
    
    def _validate_parameters(self) -> None:
        """Validate initialization parameters."""
        if self.filtration_type not in ['sublevel', 'superlevel']:
            raise ValueError(
                f"filtration_type must be 'sublevel' or 'superlevel'. "
                f"Got '{self.filtration_type}'."
            )
        
        if self.construction not in ['T', 'V']:
            raise ValueError(
                f"construction must be 'T' or 'V'. "
                f"Got '{self.construction}'."
            )
        
        if not isinstance(self.max_dimension, int):
            raise ValueError(
                f"max_dimension must be an integer. Got {type(self.max_dimension).__name__}."
            )

        if self.complex_type not in _COMPLEX_TYPES:
            raise ValueError(
                f"complex_type must be one of {_COMPLEX_TYPES}. Got '{self.complex_type}'."
            )

    def set_filtrations(self, filtrations: Any) -> None:
        """
        Set the scalar field(s) filtered by cubical PH.

        Parameters
        ----------
        filtrations : str, mapping, or list of them
            See the class docstring and ``medtda.filtrations``.
        """
        self.filtrations = validate_filtrations(filtrations)

    def set_complex_type(self, complex_type: str) -> None:
        """
        Set how barcodes are computed.

        Parameters
        ----------
        complex_type : {'cubical', 'lbp_rips'}
            Cubical PH of intensities or Rips PH of LBP landmark point clouds.
        """
        if complex_type not in _COMPLEX_TYPES:
            raise ValueError(
                f"complex_type must be one of {_COMPLEX_TYPES}. Got '{complex_type}'."
            )
        self.complex_type = complex_type

    def set_lbp_params(self, **params) -> None:
        """
        Update settings of the 'lbp_rips' barcodes.

        Parameters
        ----------
        **params
            Any of ``run_lengths`` (default (3, 4)), ``starts`` (default all 8),
            ``rule`` ('standard'), ``planes`` (('xy', 'xz', 'yz'), 3D only),
            ``max_edge_length`` (None = full Rips complex), ``max_points``
            (None) and ``random_state`` (1). See ``medtda.lbp``.
        """
        unknown = set(params) - set(_LBP_DEFAULTS)
        if unknown:
            raise ValueError(
                f"Unknown LBP parameter(s) {sorted(unknown)}. Accepted: {sorted(_LBP_DEFAULTS)}"
            )
        self.lbp_params.update(params)
    
    def set_spacing(self, spacing: Optional[Tuple[float, ...]]) -> None:
        """
        Update spacing parameter.
        
        Parameters
        ----------
        spacing : tuple or None
            Target voxel spacing for resampling.
        """
        self.preprocessor.set_spacing(spacing)
    
    def set_window(self, window_center: float, window_width: float) -> None:
        """
        Set windowing parameters.
        
        Parameters
        ----------
        window_center : float
            Center of the window.
        window_width : float
            Width of the window.
        """
        self.preprocessor.set_window(window_center, window_width)
    
    def set_normalize(self, enabled: bool, method: str = 'minmax',
                      region: Optional[str] = None) -> None:
        """
        Enable/disable normalization and set method.
        
        Parameters
        ----------
        enabled : bool
            Whether to enable normalization.
        method : {'minmax', 'zscore', 'robust'}, default='minmax'
            Normalization method.
        region : {'roi', 'image', 'nonzero'}, optional
            Voxels the statistics are computed from. If None, kept as is.
        """
        self.preprocessor.set_normalize(enabled, method, region)
    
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
        self.preprocessor.set_clip_percentiles(percentiles)
    
    def set_background_value(self, value: Optional[float]) -> None:
        """
        Set background value for masked regions.
        
        Parameters
        ----------
        value : float or None
            Background value. If None, automatically determined.
        """
        self.preprocessor.set_background_value(value)
    
    def set_label(self, label: Optional[int]) -> None:
        """
        Set label value to extract from multi-label mask.
        
        Parameters
        ----------
        label : int or None
            Label value to extract. If None, treat mask as binary.
        """
        self.preprocessor.set_label(label)
    
    def set_filtration_type(self, filtration_type: str) -> None:
        """
        Set persistent homology filtration type.
        
        Parameters
        ----------
        filtration_type : {'sublevel', 'superlevel'}
            Filtration type.
        """
        if filtration_type not in ['sublevel', 'superlevel']:
            raise ValueError(
                f"filtration_type must be 'sublevel' or 'superlevel'. "
                f"Got '{filtration_type}'."
            )
        self.filtration_type = filtration_type
    
    def set_construction(self, construction: str) -> None:
        """
        Set cubical complex construction type.
        
        Parameters
        ----------
        construction : {'T', 'V'}
            Construction type.
        """
        if construction not in ['T', 'V']:
            raise ValueError(
                f"construction must be 'T' or 'V'. "
                f"Got '{construction}'."
            )
        self.construction = construction
    
    def set_max_dimension(self, max_dimension: int) -> None:
        """
        Set maximum homology dimension to compute.
        
        Parameters
        ----------
        max_dimension : int
            Maximum dimension to compute. Use -1 for automatic determination.
        """
        if not isinstance(max_dimension, int):
            raise ValueError(
                f"max_dimension must be an integer. Got {type(max_dimension).__name__}."
            )
        self.max_dimension = max_dimension
    
    def get_settings(self) -> Dict:
        """
        Get current settings for preprocessing and PH computation.
        
        Returns
        -------
        dict
            Dictionary containing all current settings.
        """
        preprocessing_info = self.preprocessor.get_preprocessing_info()
        return {
            'preprocessing': preprocessing_info,
            'filtration_type': self.filtration_type,
            'construction': self.construction,
            'max_dimension': self.max_dimension,
            'complex_type': self.complex_type,
            'lbp_params': dict(self.lbp_params),
            'filtrations': list(self.filtrations),
        }
    
    def execute(
        self,
        image: Union[str, Path, np.ndarray],
        mask: Optional[Union[str, Path, np.ndarray]] = None,
        label: Optional[int] = _UNSET # type: ignore[assignment]
    ) -> Dict[str, np.ndarray]:
        """
        Execute barcode extraction pipeline.
        
        This method performs the complete extraction pipeline:
        1. Preprocess image (load, resample, window, normalize, crop, mask)
        2. Compute persistent homology
        3. Format barcodes by dimension
        
        Parameters
        ----------
        image : str, Path, or numpy.ndarray
            Input image. Can be a file path or numpy array.
        mask : str, Path, numpy.ndarray, or None, default=None
            Optional mask. Can be a file path or numpy array.
        label : int or None, optional
            Label value to extract from mask. If None, uses instance default.
            
        Returns
        -------
        barcodes : dict
            Dictionary with keys as homology dimensions (e.g., 'H0', 'H1', 'H2')
            and values as barcode arrays of shape (n_features, 2) containing
            (birth, death) pairs.
            
        Examples
        --------
        >>> extractor = BarcodeExtractor(normalize=True)
        >>> barcodes = extractor.execute('image.nii.gz', 'mask.nii.gz')
        >>> print(f"H1 has {len(barcodes['H1'])} features")
        """
        barcodes, _, _ = self._execute_with_image(image, mask, label)
        return barcodes

    def extract_persistence_pairs(
        self,
        image: Union[str, Path, np.ndarray],
        mask: Optional[Union[str, Path, np.ndarray]] = None,
        label: Optional[int] = _UNSET  # type: ignore[assignment]
    ) -> 'pd.DataFrame':
        """
        Compute persistence pairs with their locations in the image.

        Applies the same preprocessing and PH settings as ``execute`` and
        returns one row per pair with birth/death values and the pixel/voxel
        indices where each pair is born and dies, in the preprocessed image
        and (``orig_*`` columns) in the original image. Only for
        ``complex_type='cubical'``.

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
        pandas.DataFrame
            See ``medtda.localization.persistence_pairs``; the ``orig_*``
            columns are NaN if the image was resampled.
        """
        if self.complex_type != 'cubical':
            raise ValueError("Feature locations are available for complex_type='cubical' only.")
        preprocessed, metadata = self.preprocessor.preprocess(image, mask, label)
        maxdim = preprocessed.ndim - 1 if self.max_dimension == -1 else self.max_dimension
        tables = []
        for prefix, field in self._filtration_fields(preprocessed, metadata).items():
            table = persistence_pairs(
                field, maxdim=maxdim, construction=self.construction,
                filtration=self.filtration_type,
            )
            if prefix:
                table.insert(0, 'filtration', prefix)
            tables.append(table)
        pairs = pd.concat(tables, ignore_index=True)
        if any(str(t).startswith('resample_') for t in metadata.get('transforms', [])):
            warn_once(
                "extract_persistence_pairs: the image was resampled, so locations are "
                "given in the resampled grid only (orig_* columns are NaN)."
            )
        return add_original_coordinates(pairs, metadata)

    def _execute_with_image(
        self,
        image: Union[str, Path, np.ndarray],
        mask: Optional[Union[str, Path, np.ndarray]] = None,
        label: Optional[int] = _UNSET  # type: ignore[assignment]
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict]:
        """Run ``execute`` and also return the preprocessed image and its metadata."""
        # Step 1: Preprocess image
        # Pass paths directly to preprocessor to preserve metadata (e.g., spacing)
        preprocessed_image, preprocess_metadata = self.preprocessor.preprocess(
            image, mask, label
        )
        
        if self.complex_type == 'lbp_rips':
            if not filtrations_is_default(self.filtrations):
                raise ValueError("filtrations apply to complex_type='cubical' only.")
            lbp_barcodes = lbp_rips_barcodes(
                preprocessed_image,
                mask=preprocess_metadata.get('roi_mask'),
                max_dimension=1 if self.max_dimension == -1 else self.max_dimension,
                **self.lbp_params,
            )
            return lbp_barcodes, preprocessed_image, preprocess_metadata

        # Step 2: Determine maxdim for PH computation
        if self.max_dimension == -1:
            maxdim = preprocessed_image.ndim - 1
        else:
            maxdim = self.max_dimension
        
        barcodes: Dict[str, np.ndarray] = {}
        for prefix, field in self._filtration_fields(preprocessed_image, preprocess_metadata).items():
            # Step 3: Compute persistent homology
            ph_array, dgms = compute_ph(
                field,
                maxdim=maxdim,
                construction=self.construction,
                filtration=self.filtration_type,
                max_value=None
            )

            # Step 4: Format barcodes by dimension (all dimensions 0..maxdim)
            for dim in range(maxdim + 1):
                dim_key = f'{prefix}_H{dim}' if prefix else f'H{dim}'
                barcodes[dim_key] = dgms[dim] if dim < len(dgms) else np.empty((0, 2))

        return barcodes, preprocessed_image, preprocess_metadata

    def _filtration_fields(self, preprocessed: np.ndarray, metadata: Dict) -> Dict[str, np.ndarray]:
        """Scalar fields to filter, keyed by label ('' for intensity alone)."""
        if filtrations_is_default(self.filtrations):
            return {'': preprocessed}
        return filtration_images(
            preprocessed, self.filtrations, metadata.get('roi_mask'), self.filtration_type
        )
