"""
Command-line interface for MedTDA.

This module provides a command-line tool for extracting TDA features from
medical images, supporting both single-file and batch processing modes.
"""

import argparse
import inspect
import os
import pickle
import sys
import traceback
import yaml
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import numpy as np
import pandas as pd
from tqdm import tqdm

from .barcodeextractor import _COMPLEX_TYPES, _LBP_DEFAULTS
from .featureextractor import (
    FeatureExtractor,
    _SAMPLE_RANGE_METHODS,
    _IM_RANGE_METHODS,
    _LEARNED_METHODS,
    _ECT_DEFAULTS,
    _SPECTRAL_DEFAULTS,
    _roi_value_range,
)
from .vectorizers import VECTORIZATION_METHODS
from .channels import CHANNEL_MODES
from .euler import roi_radius
from .filtrations import validate_filtrations
from .__version__ import __version__


def create_parser() -> argparse.ArgumentParser:
    """
    Create and configure the argument parser.
    
    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser for MedTDA CLI.
    """
    parser = argparse.ArgumentParser(
        prog='medtda',
        description='Extract Topological Data Analysis features from medical images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single file processing
  medtda image.nii.gz --output-dir ./results
  medtda image.nii.gz --mask mask.nii.gz --output-dir ./results --normalize
  
  # Using configuration file
  medtda image.nii.gz --config config.yaml --output-dir ./results
  
  # Config with CLI override (CLI args take precedence)
  medtda image.nii.gz --config config.yaml --output-dir ./results --methods persistence_stats
  
  # Batch processing from CSV
  medtda cases.csv --output-dir ./results --methods persistence_stats betti_curve
  
  # Batch processing with parallel workers
  medtda cases.csv --output-dir ./results --workers 4 --verbose
  
  # Batch processing with all available CPU cores
  medtda cases.csv --output-dir ./results -j -1 --methods persistence_stats

  # Fit ranges/learned vectorizers on training rows only (CSV has a 'split' column)
  medtda cases.csv --output-dir ./results --methods betti_curve atol --fit-split train

  # Or fit on a training CSV, then apply the saved fit to a test CSV
  medtda train.csv --output-dir ./train --methods betti_curve atol
  medtda test.csv --output-dir ./test --config ./train/batch_config.yaml

  # Per-method parameters are set in the config file, e.g.:
  #   vectorization:
  #     methods: [persistence_curve, topological_vector]
  #     method_params:
  #       persistence_curve: {curve: normalized_life, sigma: 0.05}
  #       topological_vector: {threshold: 20}

  # Shape and margin topology in addition to intensity
  medtda cases.csv --output-dir ./results --filtrations intensity distance gradient

  # Colour histology: per-stain features (haematoxylin and eosin)
  medtda cases.csv --output-dir ./results --channel-mode hed --channel-names H E --normalize

  # Multi-sequence MRI: CSV columns T1, T2, FLAIR hold one image path each
  medtda cases.csv --output-dir ./results --channel-columns T1 T2 FLAIR --normalize

  # Rips PH of uniform-LBP landmark point clouds instead of cubical PH. Config:
  #   lbp: {run_lengths: [3, 4], rule: standard, max_edge_length: 45}
  medtda cases.csv --output-dir ./results --complex lbp_rips

  # BIG-Laplacian spectral features (opt-in; slower than PH). Settings in config:
  #   spectral: {enabled: true, n_isovalues: 9, n_eigenvalues: 5, max_cells: null}
  medtda cases.csv --output-dir ./results --spectral --fit-split train

  # Advanced preprocessing
  medtda image.nii.gz --output-dir ./results \\
      --normalize --normalize-method minmax \\
      --spacing 1.0 1.0 1.0 --crop-roi \\
      --methods persistence_stats entropy_summary \\
      --save-barcodes --verbose

For batch mode, CSV file should have columns: id, image_path, mask_path
(mask_path is optional and can be empty; split is optional, used by --fit-split)
        """
    )
    
    # Positional argument - input file (auto-detect single vs batch)
    parser.add_argument(
        'input',
        type=str,
        help='Input image file (single mode) or CSV file (batch mode). '
             'CSV format: id,image_path,mask_path'
    )
    
    # Optional mask for single file mode
    parser.add_argument(
        '--mask',
        type=str,
        default=None,
        help='Mask file path (single file mode only). '
             'For batch mode, specify masks in CSV.'
    )
    
    # Configuration file
    parser.add_argument(
        '-c', '--config',
        type=str,
        default=None,
        help='Path to YAML configuration file. CLI arguments override config values.'
    )
    
    # Output directory (required via CLI or config file)
    parser.add_argument(
        '-o', '--output-dir',
        type=str,
        default=None,
        help='Output directory to save extracted features (required, can be set in config file)'
    )
    
    # Preprocessing arguments
    preproc_group = parser.add_argument_group('preprocessing options')
    
    preproc_group.add_argument(
        '--spacing',
        type=float,
        nargs='+',
        default=None,
        metavar='S',
        help='Target voxel spacing for resampling (e.g., --spacing 1.0 1.0 1.0). '
             'Only for 3D/4D images.'
    )
    
    preproc_group.add_argument(
        '--window',
        type=float,
        nargs=2,
        default=None,
        metavar=('CENTER', 'WIDTH'),
        help='Windowing parameters as center and width (e.g., --window 40 400)'
    )
    
    preproc_group.add_argument(
        '--normalize',
        action='store_true',
        help='Enable intensity normalization'
    )
    
    preproc_group.add_argument(
        '--normalize-method',
        type=str,
        choices=['minmax', 'zscore', 'robust'],
        default='minmax',
        help='Normalization method (default: minmax). Only used if --normalize is set.'
    )
    
    preproc_group.add_argument(
        '--normalize-region',
        type=str,
        choices=['roi', 'image', 'nonzero'],
        default='roi',
        help='Voxels the normalization statistics are computed from: the ROI (default), '
             'the whole image (as PyRadiomics) or its non-zero voxels (e.g. the brain of a '
             'skull-stripped MRI). Only used if --normalize is set.'
    )
    
    preproc_group.add_argument(
        '--background-value',
        type=float,
        default=None,
        help='Background value for masked regions. If not set, auto-determined.'
    )
    
    preproc_group.add_argument(
        '--label',
        type=int,
        default=None,
        help='Label value to extract from multi-label mask. '
             'If not set (default), any non-zero value is treated as foreground.'
    )
    
    preproc_group.add_argument(
        '--crop-roi',
        action='store_true',
        default=True,
        help='Crop to ROI bounding box when mask is provided (default: enabled)'
    )
    
    preproc_group.add_argument(
        '--no-crop-roi',
        action='store_false',
        dest='crop_roi',
        help='Disable ROI cropping'
    )
    
    preproc_group.add_argument(
        '--roi-padding',
        type=int,
        default=1,
        help='Padding around ROI bounding box in pixels (default: 1)'
    )
    
    preproc_group.add_argument(
        '--channel-mode',
        type=str,
        choices=list(CHANNEL_MODES),
        default=None,
        help="Split 2D colour images into channels processed separately: 'rgb' "
             "(R, G, B) or 'hed' (haematoxylin, eosin, DAB colour deconvolution, "
             "for H&E histology). Default: convert colour images to grey."
    )

    preproc_group.add_argument(
        '--channel-names',
        type=str,
        nargs='+',
        default=None,
        metavar='NAME',
        help='Subset of channels to use, e.g. --channel-names H E'
    )

    preproc_group.add_argument(
        '--channel-columns',
        type=str,
        nargs='+',
        default=None,
        metavar='COLUMN',
        help='Batch mode, multi-sequence images (e.g. MRI): CSV columns holding '
             'one image path per channel; the column names become channel names '
             '(e.g. --channel-columns T1 T2 FLAIR). Replaces image_path.'
    )

    # Persistent Homology arguments
    ph_group = parser.add_argument_group('persistent homology options')
    
    ph_group.add_argument(
        '--filtration',
        type=str,
        choices=['sublevel', 'superlevel'],
        default='sublevel',
        help='Filtration type (default: sublevel)'
    )
    
    ph_group.add_argument(
        '--construction',
        type=str,
        choices=['T', 'V'],
        default='T',
        help='Cubical complex construction type (default: T)'
    )
    
    ph_group.add_argument(
        '--filtrations',
        type=str,
        nargs='+',
        default=None,
        metavar='NAME',
        help="Scalar field(s) filtered by cubical PH: intensity (default), gaussian, "
             "gradient, distance (lesion shape; needs a mask), radial, height. With "
             "several, feature names include the filtration. Parameters (e.g. sigma) "
             "go in the config file: persistent_homology: {filtrations: "
             "[intensity, {name: gradient, sigma: 2}]}"
    )

    ph_group.add_argument(
        '--complex',
        type=str,
        choices=list(_COMPLEX_TYPES),
        default='cubical',
        dest='complex_type',
        help="How barcodes are computed: 'cubical' (cubical PH of intensities, "
             "default) or 'lbp_rips' (Vietoris-Rips PH of uniform LBP landmark "
             "point clouds; settings in the config file's 'lbp' section)"
    )

    ph_group.add_argument(
        '--max-dimension',
        type=int,
        default=-1,
        help='Maximum homology dimension to compute (default: -1 for auto-detect)'
    )
    
    # Vectorization arguments
    vec_group = parser.add_argument_group('vectorization options')
    
    vec_group.add_argument(
        '--methods',
        type=str,
        nargs='+',
        default=['persistence_stats'],
        metavar='METHOD',
        help='Vectorization method(s) to apply. Options: persistence_stats, '
             'adaptive_template, atol, betti_curve, carlsson_coordinates, '
             'complex_polynomial, euler_characteristic_curve, persistence_curve, '
             'persistence_image, '
             'persistence_landscape, '
             'entropy_summary, persistence_silhouette, persistence_lifespan, '
             'persistence_tropical_coordinates, persistence_bow, '
             'persistence_vlad, stable_persistence_bow, stable_persistence_vlad, '
             'template_function, topological_vector '
             '(default: persistence_stats)'
    )
    
    vec_group.add_argument(
        '--save-barcodes',
        action='store_true',
        help='Save raw persistence barcodes as pickle files'
    )

    vec_group.add_argument(
        '--sample-range',
        type=float,
        nargs=2,
        default=None,
        metavar=('MIN', 'MAX'),
        help='Fixed filtration domain [min, max] for 1D curve vectorizers '
             '(betti_curve, entropy_summary, euler_characteristic_curve, '
             'persistence_curve, '
             'persistence_landscape, persistence_lifespan, '
             'persistence_silhouette)'
    )

    vec_group.add_argument(
        '--im-range',
        type=float,
        nargs=4,
        default=None,
        metavar=('B_MIN', 'B_MAX', 'P_MIN', 'P_MAX'),
        help='Fixed 2D domain [b_min, b_max, p_min, p_max] for persistence_image'
    )

    vec_group.add_argument(
        '--fitted-model',
        type=str,
        default=None,
        metavar='PATH',
        help='Path to pickled fitted vectorizers (atol, template_function, '
             'adaptive_template, persistence codebook methods) generated during '
             'training batch. '
             'Only load files you created yourself (pickle files can execute code).'
    )

    vec_group.add_argument(
        '--fit-split',
        type=str,
        default=None,
        metavar='NAME',
        help='Batch mode only. Fit dataset-level ranges and learned vectorizers '
             'only on CSV rows whose "split" column equals NAME (e.g., train). '
             'All rows are then vectorized with the fitted values. '
             'If not set, fitting uses all rows in the CSV.'
    )

    vec_group.add_argument(
        '--random-state',
        type=int,
        default=1,
        metavar='SEED',
        help='Random seed for stochastic vectorizers (atol, adaptive_template, '
             'persistence codebook methods) '
             '(default: 1)'
    )

    vec_group.add_argument(
        '--ect',
        action='store_true',
        help='Also compute Euler characteristic transform features of the mask '
             "(lesion shape). Settings go in the config file's 'ect' section "
             '(n_directions, resolution, radius, smooth).'
    )

    vec_group.add_argument(
        '--spectral',
        action='store_true',
        help='Also compute BIG-Laplacian spectral features of the ROI across '
             'isovalues (beyond persistent homology; slower). Settings go in '
             "the config file's 'spectral' section."
    )

    # Parallelization options
    parallel_group = parser.add_argument_group('parallelization options')
    
    parallel_group.add_argument(
        '-j', '--workers',
        type=int,
        default=1,
        metavar='N',
        help='Number of parallel workers for batch processing (default: 1). '
             'Use -1 to use all available CPU cores. Only applies to batch mode.'
    )
    
    # Logging and output options
    log_group = parser.add_argument_group('logging options')
    
    log_group.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    
    log_group.add_argument(
        '-q', '--quiet',
        action='store_true',
        help='Suppress all non-error output'
    )
    
    parser.add_argument(
        '--version',
        action='version',
        version=f'%(prog)s {__version__}'
    )
    
    return parser


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Parameters
    ----------
    config_path : str
        Path to YAML configuration file.
        
    Returns
    -------
    dict
        Configuration dictionary.
        
    Raises
    ------
    ValueError
        If config file is invalid or cannot be loaded.
    """
    config_file = Path(config_path)
    
    if not config_file.exists():
        raise ValueError(f"Configuration file does not exist: {config_path}")
    
    try:
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML in config file: {e}")
    except Exception as e:
        raise ValueError(f"Failed to load config file: {e}")
    
    if config is None:
        config = {}
    
    if not isinstance(config, dict):
        raise ValueError("Configuration file must contain a YAML dictionary")
    
    return config


def merge_config_with_args(config: Dict[str, Any], args: argparse.Namespace) -> argparse.Namespace:
    """
    Merge YAML configuration with CLI arguments.
    CLI arguments take precedence over config file values.
    
    Parameters
    ----------
    config : dict
        Configuration dictionary from YAML file.
    args : argparse.Namespace
        Parsed command-line arguments.
        
    Returns
    -------
    argparse.Namespace
        Merged arguments with CLI values overriding config values.
    """
    # Extract config sections
    preprocessing = config.get('preprocessing', {})
    ph_config = config.get('persistent_homology', {})
    vectorization = config.get('vectorization', {})
    parallel_config = config.get('parallel', {})
    output_config = config.get('output', {})
    
    # Merge preprocessing options (if not explicitly set via CLI)
    if args.spacing is None and 'spacing' in preprocessing:
        spacing = preprocessing['spacing']
        if spacing is not None:
            args.spacing = spacing if isinstance(spacing, list) else [spacing]
    
    if args.window is None and 'window' in preprocessing:
        window = preprocessing['window']
        if window is not None and len(window) == 2:
            args.window = window
    
    # For boolean flags, only use config if CLI didn't set it
    # Note: argparse sets defaults, so we need to check if user explicitly provided the flag
    # For --normalize, if not provided via CLI, use config value
    if not args.normalize and preprocessing.get('normalize', False):
        args.normalize = True
    
    if args.normalize_method == 'minmax' and 'normalize_method' in preprocessing:
        # Only override if still at default
        args.normalize_method = preprocessing.get('normalize_method', 'minmax')
    
    if args.normalize_region == 'roi' and 'normalize_region' in preprocessing:
        # Only override if still at default
        args.normalize_region = preprocessing.get('normalize_region', 'roi')
    
    if args.background_value is None and 'background_value' in preprocessing:
        args.background_value = preprocessing.get('background_value')
    
    if args.label is None and 'label' in preprocessing:
        # Only override if still at default
        args.label = preprocessing.get('label', None)
    
    if args.crop_roi and preprocessing.get('crop_roi') is not None:
        # Only override if still at default (enabled); --no-crop-roi takes precedence
        args.crop_roi = bool(preprocessing['crop_roi'])

    if args.roi_padding == 1 and 'roi_padding' in preprocessing:
        # Only override if still at default
        args.roi_padding = preprocessing.get('roi_padding', 1)
    
    # Merge persistent homology options
    if args.filtration == 'sublevel' and 'filtration' in ph_config:
        args.filtration = ph_config.get('filtration', 'sublevel')
    
    if args.construction == 'T' and 'construction' in ph_config:
        args.construction = ph_config.get('construction', 'T')
    
    if args.max_dimension == -1 and 'max_dimension' in ph_config:
        args.max_dimension = ph_config.get('max_dimension', -1)

    if getattr(args, 'filtrations', None) is None and ph_config.get('filtrations'):
        args.filtrations = ph_config['filtrations']

    if getattr(args, 'complex_type', 'cubical') == 'cubical' and 'complex_type' in ph_config:
        # Only override if still at default
        args.complex_type = ph_config.get('complex_type', 'cubical')

    channels_config = config.get('channels', {}) or {}
    if getattr(args, 'channel_mode', None) is None and channels_config.get('mode'):
        args.channel_mode = channels_config['mode']
    if getattr(args, 'channel_names', None) is None and channels_config.get('names'):
        args.channel_names = list(channels_config['names'])
    if getattr(args, 'channel_columns', None) is None and channels_config.get('columns'):
        args.channel_columns = list(channels_config['columns'])

    if getattr(args, 'lbp_params', None) is None and config.get('lbp'):
        # Config-only settings; validated in validate_args()
        args.lbp_params = config['lbp']
    
    # Merge vectorization options
    if args.methods == ['persistence_stats'] and 'methods' in vectorization:
        methods = vectorization.get('methods', ['persistence_stats'])
        args.methods = methods if isinstance(methods, list) else [methods]
    
    if not args.save_barcodes and vectorization.get('save_barcodes', False):
        args.save_barcodes = True

    if getattr(args, 'sample_range', None) is None and 'sample_range' in vectorization:
        sr = vectorization['sample_range']
        if sr is not None and len(sr) == 2:
            args.sample_range = [float(v) for v in sr]

    if getattr(args, 'im_range', None) is None and 'im_range' in vectorization:
        ir = vectorization['im_range']
        if ir is not None and len(ir) == 4:
            args.im_range = [float(v) for v in ir]

    if getattr(args, 'fitted_model', None) is None and 'fitted_model' in vectorization:
        fm = vectorization['fitted_model']
        if fm is not None:
            args.fitted_model = str(fm)

    if getattr(args, 'fit_split', None) is None and 'fit_split' in vectorization:
        fs = vectorization['fit_split']
        if fs is not None:
            args.fit_split = str(fs)

    if getattr(args, 'random_state', 1) == 1 and 'random_state' in vectorization:
        # Only override if still at default
        rs = vectorization['random_state']
        if rs is not None:
            args.random_state = int(rs)

    ect_config = config.get('ect', {}) or {}
    if not getattr(args, 'ect', False) and ect_config.get('enabled', False):
        args.ect = True
    if getattr(args, 'ect_params', None) is None:
        args.ect_params = {k: v for k, v in ect_config.items() if k != 'enabled'} or None

    spectral_config = config.get('spectral', {}) or {}
    if not getattr(args, 'spectral', False) and spectral_config.get('enabled', False):
        args.spectral = True
    if getattr(args, 'spectral_params', None) is None:
        # Config-only settings; validated in validate_args()
        args.spectral_params = {
            k: v for k, v in spectral_config.items() if k != 'enabled'
        } or None

    if getattr(args, 'method_params', None) is None and 'method_params' in vectorization:
        # Config-only option (no CLI flag); validated in validate_args()
        args.method_params = vectorization['method_params']

    # Merge parallelization options
    if args.workers == 1 and 'workers' in parallel_config:
        # Only override if still at default
        args.workers = parallel_config.get('workers', 1)
    
    # Merge output options (only if not set via CLI)
    # output_dir is required, so only use config as fallback if not provided
    if args.output_dir is None and 'output_dir' in output_config:
        args.output_dir = output_config.get('output_dir')
    
    if not args.verbose and output_config.get('verbose', False):
        args.verbose = True
    
    if not args.quiet and output_config.get('quiet', False):
        args.quiet = True
    
    return args


# Parameters set by dedicated config keys or by fitting, not by method_params
_RESERVED_METHOD_PARAMS = {
    'sample_range': "use the 'sample_range' key or --sample-range instead",
    'im_range': "use the 'im_range' key or --im-range instead",
    'fitted_model': "set by fitting; use the 'fitted_model' key for a saved fit",
    'fitted_ellipses': "set by fitting; use the 'fitted_model' key for a saved fit",
    'centers': "set by fitting; use the 'fitted_model' key for a saved fit",
    'delta': "set by fitting; use the 'fitted_model' key for a saved fit",
    'codebook': "set by fitting; use the 'fitted_model' key for a saved fit",
}


def _validate_method_params(method_params: Any, methods: List[str]) -> None:
    """
    Validate the 'method_params' section of a configuration file.

    Parameters
    ----------
    method_params : dict or None
        Mapping of method name to a dictionary of parameters for that method.
    methods : list of str
        Enabled vectorization method names.

    Raises
    ------
    ValueError
        If the section is malformed, names a method that is not enabled, or
        sets a parameter the method does not accept.
    """
    if method_params is None:
        return
    if not isinstance(method_params, dict):
        raise ValueError(
            "'method_params' must be a mapping of method name to parameters, "
            f"got {type(method_params).__name__}"
        )
    for method, params in method_params.items():
        if method not in methods:
            raise ValueError(
                f"'method_params' sets parameters for '{method}', which is not "
                f"in the enabled methods ({', '.join(methods)})"
            )
        if params is None:
            continue
        if not isinstance(params, dict):
            raise ValueError(
                f"'method_params' for '{method}' must be a mapping of parameter "
                f"names to values, got {type(params).__name__}"
            )
        func = cast(Optional[Callable[..., Any]], VECTORIZATION_METHODS.get(method))
        if func is None:
            raise ValueError(f"Unknown vectorization method: '{method}'")
        accepted = list(inspect.signature(func).parameters)[1:]
        for name in params:
            if name in _RESERVED_METHOD_PARAMS:
                raise ValueError(
                    f"'method_params' for '{method}' cannot set '{name}': "
                    f"{_RESERVED_METHOD_PARAMS[name]}"
                )
            if name not in accepted:
                allowed = [p for p in accepted if p not in _RESERVED_METHOD_PARAMS]
                raise ValueError(
                    f"'method_params' for '{method}' has unknown parameter "
                    f"'{name}'. Accepted: {', '.join(allowed) or 'none'}"
                )


def validate_args(args: argparse.Namespace) -> None:
    """
    Validate parsed arguments.
    
    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.
        
    Raises
    ------
    ValueError
        If arguments are invalid or incompatible.
    """
    # Check output directory is specified (required)
    if args.output_dir is None:
        raise ValueError("--output-dir is required")
    
    # Check input file exists
    input_path = Path(args.input)
    if not input_path.exists():
        raise ValueError(f"Input file does not exist: {args.input}")
    
    # Determine mode based on file extension
    is_batch_mode = input_path.suffix.lower() == '.csv'
    
    # Validate mask argument (only for single file mode)
    if args.mask is not None and is_batch_mode:
        raise ValueError(
            "The --mask argument is only valid for single file mode. "
            "For batch processing, specify masks in the CSV file."
        )
    
    # Check mask file exists if provided
    if args.mask is not None:
        mask_path = Path(args.mask)
        if not mask_path.exists():
            raise ValueError(f"Mask file does not exist: {args.mask}")
    
    # Validate spacing argument
    if args.spacing is not None:
        if len(args.spacing) not in [2, 3, 4]:
            raise ValueError(
                f"--spacing must have 2, 3, or 4 values (got {len(args.spacing)})"
            )
    
    # Validate window argument
    if args.window is not None:
        center, width = args.window
        if width <= 0:
            raise ValueError(f"Window width must be positive (got {width})")
    
    # Validate label
    if args.label is not None and args.label < 0:
        raise ValueError(f"Label value must be non-negative (got {args.label})")
    
    # Validate ROI padding
    if args.roi_padding < 0:
        raise ValueError(f"ROI padding must be non-negative (got {args.roi_padding})")
    
    # Validate per-method vectorization parameters from the config file
    _validate_method_params(getattr(args, 'method_params', None), args.methods)

    # Validate filtrations
    if getattr(args, 'filtrations', None) is not None:
        validate_filtrations(args.filtrations)

    # Validate channel settings
    channel_mode = getattr(args, 'channel_mode', None)
    if channel_mode is not None and channel_mode not in CHANNEL_MODES:
        raise ValueError(f"channel mode must be one of {CHANNEL_MODES}, got {channel_mode!r}")
    if getattr(args, 'channel_columns', None) is not None:
        if not is_batch_mode:
            raise ValueError("--channel-columns is only valid in batch mode (CSV input)")
        if channel_mode is not None:
            raise ValueError("--channel-columns cannot be combined with --channel-mode")

    # Validate the LBP section of the config file
    lbp_params = getattr(args, 'lbp_params', None)
    if lbp_params is not None:
        if not isinstance(lbp_params, dict):
            raise ValueError("'lbp' in the config file must be a mapping")
        unknown = set(lbp_params) - set(_LBP_DEFAULTS)
        if unknown:
            raise ValueError(
                f"Unknown key(s) {sorted(unknown)} in the 'lbp' config section. "
                f"Accepted: {', '.join(sorted(_LBP_DEFAULTS))}"
            )
    if getattr(args, 'complex_type', 'cubical') not in _COMPLEX_TYPES:
        raise ValueError(f"complex_type must be one of {_COMPLEX_TYPES}")

    # Validate the ECT section of the config file
    ect_params = getattr(args, 'ect_params', None)
    if ect_params is not None:
        if not isinstance(ect_params, dict):
            raise ValueError("'ect' in the config file must be a mapping")
        unknown = set(ect_params) - set(_ECT_DEFAULTS)
        if unknown:
            raise ValueError(
                f"Unknown key(s) {sorted(unknown)} in the 'ect' config section. "
                f"Accepted: enabled, {', '.join(sorted(_ECT_DEFAULTS))}"
            )

    # Validate the spectral section of the config file
    spectral_params = getattr(args, 'spectral_params', None)
    if spectral_params is not None:
        if not isinstance(spectral_params, dict):
            raise ValueError("'spectral' in the config file must be a mapping")
        unknown = set(spectral_params) - set(_SPECTRAL_DEFAULTS)
        if unknown:
            raise ValueError(
                f"Unknown key(s) {sorted(unknown)} in the 'spectral' config section. "
                f"Accepted: enabled, {', '.join(sorted(_SPECTRAL_DEFAULTS))}"
            )

    # Validate verbosity flags
    if args.verbose and args.quiet:
        raise ValueError("Cannot use both --verbose and --quiet flags")
    
    # Validate workers argument
    if args.workers == 0 or args.workers < -1:
        raise ValueError(
            f"--workers must be positive, or -1 for all CPU cores (got {args.workers})"
        )
    
    # For single file mode, workers should be 1 (no parallelization)
    if not is_batch_mode and args.workers != 1:
        if not args.quiet:
            print(
                "Warning: --workers is ignored in single file mode",
                file=sys.stderr
            )
        args.workers = 1
    
    # Create output directory if it doesn't exist
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if output directory is writable
    if not output_dir.is_dir():
        raise ValueError(f"Output path is not a directory: {args.output_dir}")


def detect_mode(input_path: str) -> str:
    """
    Detect processing mode based on input file extension.
    
    Parameters
    ----------
    input_path : str
        Path to input file.
        
    Returns
    -------
    str
        'batch' if CSV file, 'single' otherwise.
    """
    path = Path(input_path)
    return 'batch' if path.suffix.lower() == '.csv' else 'single'


def save_config(args: argparse.Namespace, output_path: Path) -> None:
    """
    Save configuration to YAML file for reproducibility.
    
    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.
    output_path : Path
        Path to save configuration file.
    """
    config = {
        'preprocessing': {
            'normalize': args.normalize,
            'normalize_method': args.normalize_method,
            'normalize_region': args.normalize_region,
            'spacing': args.spacing,
            'window': list(args.window) if args.window else None,
            'crop_roi': args.crop_roi,
            'roi_padding': args.roi_padding,
            'background_value': args.background_value,
            'label': args.label,
        },
        'persistent_homology': {
            'filtration': args.filtration,
            'construction': args.construction,
            'max_dimension': args.max_dimension,
            'complex_type': getattr(args, 'complex_type', 'cubical'),
            'filtrations': (
                [f if isinstance(f, str) else dict(f) for f in args.filtrations]
                if getattr(args, 'filtrations', None) is not None else None
            ),
        },
        'lbp': _yaml_safe(getattr(args, 'lbp_params', None)),
        'channels': {
            'mode': getattr(args, 'channel_mode', None),
            'names': getattr(args, 'channel_names', None),
            'columns': getattr(args, 'channel_columns', None),
        },
        'vectorization': {
            'methods': args.methods,
            'save_barcodes': args.save_barcodes,
            'sample_range': (
                [float(v) for v in args.sample_range]
                if getattr(args, 'sample_range', None) is not None
                else None
            ),
            'im_range': (
                [float(v) for v in args.im_range]
                if getattr(args, 'im_range', None) is not None
                else None
            ),
            'fitted_model': getattr(args, 'fitted_model', None),
            'fit_split': getattr(args, 'fit_split', None),
            'random_state': getattr(args, 'random_state', 1),
            'method_params': getattr(args, 'method_params', None),
        },
        'ect': {
            'enabled': bool(getattr(args, 'ect', False)),
            **(getattr(args, 'ect_params', None) or {}),
        },
        'spectral': {
            'enabled': bool(getattr(args, 'spectral', False)),
            **(getattr(args, 'spectral_params', None) or {}),
        },
        'output': {
            'output_dir': str(args.output_dir),
            'verbose': args.verbose,
            'quiet': args.quiet,
        }
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def _yaml_safe(params: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Convert tuples to lists so a settings dict dumps as plain YAML."""
    if not params:
        return None
    return {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()}


def _build_extractor(args: argparse.Namespace) -> FeatureExtractor:
    """Create a FeatureExtractor from parsed CLI arguments and apply fixed ranges."""
    spacing = tuple(args.spacing) if args.spacing else None
    window = tuple(args.window) if args.window else None

    extractor = FeatureExtractor(
        spacing=spacing,
        window=window,
        normalize=args.normalize,
        normalize_method=args.normalize_method,
        normalize_region=getattr(args, 'normalize_region', 'roi'),
        background_value=args.background_value,
        label=args.label,
        crop_to_roi=args.crop_roi,
        roi_padding=args.roi_padding,
        filtration_type=args.filtration,
        construction=args.construction,
        max_dimension=args.max_dimension,
        return_barcodes=args.save_barcodes,
        vectorization_method=args.methods,
        random_state=getattr(args, 'random_state', 1),
        spectral_features=bool(getattr(args, 'spectral', False)),
        complex_type=getattr(args, 'complex_type', 'cubical'),
        channel_mode=getattr(args, 'channel_mode', None),
        channel_names=getattr(args, 'channel_names', None),
        filtrations=getattr(args, 'filtrations', None) or 'intensity',
        ect_features=bool(getattr(args, 'ect', False)),
    )
    ect_params = getattr(args, 'ect_params', None)
    if ect_params:
        extractor.set_ect_params(**ect_params)
    lbp_params = getattr(args, 'lbp_params', None)
    if lbp_params:
        extractor.set_lbp_params(**lbp_params)
    spectral_params = getattr(args, 'spectral_params', None)
    if spectral_params:
        extractor.set_spectral_params(**spectral_params)

    method_params = getattr(args, 'method_params', None) or {}
    for method, params in method_params.items():
        if params:
            extractor.set_vectorization_params(method, **params)

    sample_range = getattr(args, 'sample_range', None)
    im_range = getattr(args, 'im_range', None)
    for method in extractor.get_enabled_vectorization_methods():
        if sample_range is not None and method in _SAMPLE_RANGE_METHODS:
            extractor.set_vectorization_params(method, sample_range=sample_range)
        elif im_range is not None and method in _IM_RANGE_METHODS:
            extractor.set_vectorization_params(method, im_range=im_range)

    fitted_model = getattr(args, 'fitted_model', None)
    if fitted_model is not None:
        extractor.load_fitted_models(fitted_model)

    return extractor


def process_single_file(args: argparse.Namespace) -> int:
    """
    Process a single image file.
    
    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.
        
    Returns
    -------
    int
        Exit code (0 for success, 1 for failure).
    """
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    
    # Get base name for output files (without extension)
    if input_path.name.endswith('.nii.gz'):
        base_name = input_path.name[:-7]  # Remove .nii.gz
    else:
        base_name = input_path.stem
    
    try:
        # Print processing info
        if not args.quiet:
            print("=" * 60)
            print("MedTDA - Single File Processing")
            print("=" * 60)
            print(f"Input image: {input_path}")
            if args.mask:
                print(f"Input mask:  {args.mask}")
            print(f"Output directory: {output_dir}")
            print(f"Vectorization methods: {', '.join(args.methods)}")
            if args.verbose:
                print(f"\nPreprocessing:")
                print(f"  Normalize: {args.normalize}")
                if args.normalize:
                    print(f"  Normalization method: {args.normalize_method}")
                    print(f"  Normalization region: {args.normalize_region}")
                if args.spacing:
                    print(f"  Target spacing: {args.spacing}")
                if args.window:
                    print(f"  Windowing: center={args.window[0]}, width={args.window[1]}")
                print(f"  Crop to ROI: {args.crop_roi}")
                if args.crop_roi:
                    print(f"  ROI padding: {args.roi_padding}")
                if args.background_value is not None:
                    print(f"  Background value: {args.background_value}")
                print(f"\nPersistent Homology:")
                print(f"  Filtration: {args.filtration}")
                print(f"  Construction: {args.construction}")
                print(f"  Max dimension: {args.max_dimension if args.max_dimension >= 0 else 'auto'}")
            print("-" * 60)
        
        # Initialize FeatureExtractor with configuration
        if args.verbose and not args.quiet:
            print("Initializing feature extractor...")

        extractor = _build_extractor(args)
        
        # Execute feature extraction
        if args.verbose and not args.quiet:
            print(f"Loading image: {input_path}")
            if args.mask:
                print(f"Loading mask: {args.mask}")
            print("Computing persistent homology and extracting features...")
        
        result = extractor.execute(
            image=str(input_path),
            mask=str(args.mask) if args.mask else None
        )
        
        # Handle result (features only or features + barcodes)
        if args.save_barcodes:
            features, barcodes = result  # type: ignore[misc]
        else:
            features = result  # type: ignore[assignment]
            barcodes = None
        
        if args.verbose and not args.quiet:
            print(f"Extracted {len(features)} features")
        
        # Save features to CSV
        features_output = output_dir / f"{base_name}_features.csv"
        features_df = pd.DataFrame([features])
        features_df.to_csv(features_output, index=False)
        
        if not args.quiet:
            print(f"[OK] Features saved: {features_output}")
        
        # Save barcodes if requested
        if args.save_barcodes and barcodes is not None:
            barcodes_output = output_dir / f"{base_name}_barcodes.pkl"
            with open(barcodes_output, 'wb') as f:
                pickle.dump(barcodes, f)
            if not args.quiet:
                print(f"[OK] Barcodes saved: {barcodes_output}")
        
        # Save configuration for reproducibility
        config_output = output_dir / f"{base_name}_config.yaml"
        save_config(args, config_output)
        if args.verbose and not args.quiet:
            print(f"[OK] Configuration saved: {config_output}")
        
        if not args.quiet:
            print("-" * 60)
            print("Processing completed successfully!")
            print("=" * 60)
        
        return 0
        
    except FileNotFoundError as e:
        print(f"Error: File not found - {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Error: Invalid input - {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: Processing failed - {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


def process_batch(args: argparse.Namespace) -> int:
    """
    Process multiple files from CSV.
    
    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.
        
    Returns
    -------
    int
        Exit code (0 for success, 1 for failure).
    """
    csv_path = Path(args.input)
    output_dir = Path(args.output_dir)
    
    # Determine number of workers
    n_workers = args.workers
    if n_workers == -1:
        n_workers = os.cpu_count()
    
    try:
        # Print processing info
        if not args.quiet:
            print("=" * 70)
            print("MedTDA - Batch Processing")
            print("=" * 70)
            print(f"CSV file: {csv_path}")
            print(f"Output directory: {output_dir}")
            print(f"Vectorization methods: {', '.join(args.methods)}")
            print(f"Parallel workers: {n_workers}")
            if args.verbose:
                print(f"\nPreprocessing:")
                print(f"  Normalize: {args.normalize}")
                if args.normalize:
                    print(f"  Normalization method: {args.normalize_method}")
                    print(f"  Normalization region: {args.normalize_region}")
                if args.spacing:
                    print(f"  Target spacing: {args.spacing}")
                print(f"\nPersistent Homology:")
                print(f"  Filtration: {args.filtration}")
                print(f"  Construction: {args.construction}")
            print("-" * 70)
        
        # Load and validate CSV
        if args.verbose and not args.quiet:
            print("Loading CSV file...")
        
        try:
            cases_df = pd.read_csv(csv_path, index_col=False)
        except Exception as e:
            raise ValueError(f"Failed to read CSV file: {e}")
        
        # Validate required columns
        channel_columns = getattr(args, 'channel_columns', None)
        required_cols = ['id'] + (list(channel_columns) if channel_columns else ['image_path'])
        missing_cols = [col for col in required_cols if col not in cases_df.columns]
        if missing_cols:
            raise ValueError(
                f"CSV missing required columns: {missing_cols}. "
                f"Required: id, image_path. Optional: mask_path"
            )
        
        # Add mask_path column if missing (fill with None)
        if 'mask_path' not in cases_df.columns:
            cases_df['mask_path'] = None
        
        # Replace empty strings with None
        cases_df['mask_path'] = cases_df['mask_path'].replace('', None)
        cases_df['mask_path'] = cases_df['mask_path'].replace(pd.NA, None)
        
        n_cases = len(cases_df)
        if not args.quiet:
            print(f"Found {n_cases} cases to process")
            print("-" * 70)

        # Check if dataset-level fitting is needed for grid or learned methods
        needs_sample_range = (
            any(m in _SAMPLE_RANGE_METHODS for m in args.methods)
            and getattr(args, 'sample_range', None) is None
        )
        needs_im_range = (
            any(m in _IM_RANGE_METHODS for m in args.methods)
            and getattr(args, 'im_range', None) is None
        )
        needs_learned_fit = (
            any(m in _LEARNED_METHODS for m in args.methods)
            and getattr(args, 'fitted_model', None) is None
        )
        needs_spectral_range = (
            getattr(args, 'spectral', False)
            and (getattr(args, 'spectral_params', None) or {}).get('value_range') is None
        )

        needs_ect_radius = (
            getattr(args, 'ect', False)
            and (getattr(args, 'ect_params', None) or {}).get('radius') is None
        )

        config_output = output_dir / "batch_config.yaml"

        if (needs_sample_range or needs_im_range or needs_learned_fit
                or needs_spectral_range or needs_ect_radius):
            # Cases used for fitting (all cases unless --fit-split is set)
            fit_split = getattr(args, 'fit_split', None)
            if fit_split is not None:
                if 'split' not in cases_df.columns:
                    raise ValueError(
                        f"--fit-split '{fit_split}' requires a 'split' column in the CSV file."
                    )
                fit_ids = set(cases_df.loc[cases_df['split'].astype(str) == fit_split, 'id'])
                if not fit_ids:
                    raise ValueError(f"No CSV rows have split == '{fit_split}'.")
            else:
                fit_ids = set(cases_df['id'])

            if not args.quiet:
                if fit_split is not None:
                    print(
                        f"Fitting vectorizers on {len(fit_ids)} cases with "
                        f"split == '{fit_split}'..."
                    )
                else:
                    print("Fitting vectorizers across batch...")
                    print(
                        "Warning: fitting uses all cases in this CSV. If it contains "
                        "test cases, test information leaks into the features. Use "
                        "--fit-split with a 'split' column, or run the training "
                        "cases first and reuse their batch_config.yaml for the "
                        "test cases.",
                        file=sys.stderr
                    )
            barcode_results = _extract_batch_barcodes(cases_df, args, n_workers)
            if needs_spectral_range:
                ranges = [
                    r['roi_range'] for r in barcode_results
                    if r['status'] == 'success' and r['id'] in fit_ids and 'roi_range' in r
                ]
                if ranges:
                    args.spectral_params = {
                        **(getattr(args, 'spectral_params', None) or {}),
                        'value_range': [
                            min(lo for lo, _ in ranges), max(hi for _, hi in ranges)
                        ],
                    }
            if needs_ect_radius:
                radii = [
                    r['roi_radius'] for r in barcode_results
                    if r['status'] == 'success' and r['id'] in fit_ids and 'roi_radius' in r
                ]
                if radii:
                    args.ect_params = {
                        **(getattr(args, 'ect_params', None) or {}), 'radius': max(radii),
                    }
            valid_barcodes = [
                r['barcodes'] for r in barcode_results
                if r['status'] == 'success' and r['id'] in fit_ids and any(
                    bc.size > 0 for bc in r['barcodes'].values()
                )
            ]
            extractor = _build_extractor(args)
            if valid_barcodes:
                extractor.fit_barcodes(valid_barcodes)
                for m in extractor.get_enabled_vectorization_methods():
                    params = extractor.get_vectorization_params(m)
                    if needs_sample_range and 'sample_range' in params:
                        args.sample_range = params['sample_range']
                    if needs_im_range and 'im_range' in params:
                        args.im_range = params['im_range']
                if needs_learned_fit:
                    # Absolute, so the saved config works from any directory
                    fitted_path = (output_dir / "fitted_vectorizers.pkl").resolve()
                    extractor.save_fitted_models(fitted_path)
                    args.fitted_model = str(fitted_path)

            save_config(args, config_output)
            if args.verbose and not args.quiet:
                print(f"Configuration saved (with fitted ranges): {config_output}\n")

            results = _vectorize_batch_results(barcode_results, extractor, args)
            if getattr(args, 'spectral', False) or getattr(args, 'ect', False):
                results = _merge_spectral_results(
                    results,
                    _extract_batch_barcodes(
                        cases_df, args, n_workers,
                        worker=_spectral_case, label="Image features",
                    ),
                )
        else:
            save_config(args, config_output)
            if args.verbose and not args.quiet:
                print(f"Configuration saved: {config_output}\n")

            if n_workers == 1:
                results = _process_batch_sequential(cases_df, args)
            else:
                results = _process_batch_parallel(cases_df, args, n_workers)
        
        # Collect results into DataFrame
        if not args.quiet:
            print("\nCollecting results...")
        
        all_features = []
        success_count = 0
        error_count = 0
        
        for result in results:
            case_id = result['id']
            status = result['status']
            
            if status == 'success':
                success_count += 1
                row = dict(result['features'])
                row['status'] = 'success'
                row['error_message'] = ''
                all_features.append(row)
            else:
                error_count += 1
                if args.verbose:
                    print(f"  [ERROR] {case_id}: {result.get('error', 'Unknown error')}")
                all_features.append(result['features'])
        
        # Save combined features to CSV
        if all_features:
            features_df = pd.DataFrame(all_features)
            # Ensure id, status, error_message are the first columns
            prefix = [c for c in ['id', 'status', 'error_message'] if c in features_df.columns]
            rest = [c for c in features_df.columns if c not in prefix]
            features_df = features_df[prefix + rest]
            output_path = output_dir / "batch_features.csv"
            features_df.to_csv(output_path, index=False)
            if not args.quiet:
                print(f"[OK] Features saved: {output_path}")
        
        # Print summary
        if not args.quiet:
            print("-" * 70)
            print(f"Processing complete!")
            print(f"  Successful: {success_count}/{n_cases}")
            print(f"  Failed: {error_count}/{n_cases}")
            print("=" * 70)
        
        return 0 if error_count == 0 else 1
        
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"Error: Batch processing failed - {e}", file=sys.stderr)
        if args.verbose:
            traceback.print_exc()
        return 1


def _process_single_case(
    case_id: str,
    image_path: str,
    mask_path: Optional[str],
    args: argparse.Namespace
) -> Dict[str, Any]:
    """
    Process a single case (worker function for batch processing).
    
    Parameters
    ----------
    case_id : str
        Case identifier.
    image_path : str
        Path to image file.
    mask_path : str or None
        Path to mask file (optional).
    args : argparse.Namespace
        Processing arguments.
        
    Returns
    -------
    dict
        Result dictionary with keys: id, status, features (if success), error (if failed).
    """
    output_dir = Path(args.output_dir)
    
    try:
        extractor = _build_extractor(args)

        # Execute feature extraction
        result = extractor.execute(
            image=image_path,
            mask=mask_path if mask_path and pd.notna(mask_path) else None
        )
        
        # Handle result
        if args.save_barcodes:
            features, barcodes = result  # type: ignore[misc]
        else:
            features = result  # type: ignore[assignment]
            barcodes = None
        
        # Add case ID to features
        features_with_id = {'id': case_id, **features}  # type: ignore[arg-type,dict-item]
        
        # Save barcodes if requested
        if args.save_barcodes and barcodes is not None:
            barcodes_output = output_dir / f"{case_id}_barcodes.pkl"
            with open(barcodes_output, 'wb') as f:
                pickle.dump(barcodes, f)
        
        return {
            'id': case_id,
            'status': 'success',
            'features': features_with_id
        }
        
    except Exception as e:
        error_msg = str(e)
        if args.verbose:
            error_msg = traceback.format_exc()
        
        return {
            'id': case_id,
            'status': 'error',
            'error': error_msg,
            'features': {'id': case_id, 'status': 'error', 'error_message': str(e)}
        }


def _extract_barcodes_case(
    case_id: str,
    image_path: str,
    mask_path: Optional[str],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Extract raw barcodes for a single case (used for two-pass batch fitting)."""
    try:
        extractor = _build_extractor(args)
        barcodes, channel_images = extractor._extract(
            image_path,
            mask_path if mask_path and pd.notna(mask_path) else None,
        )
        result: Dict[str, Any] = {'id': case_id, 'status': 'success', 'barcodes': barcodes}
        if getattr(args, 'spectral', False):
            lo, hi = _roi_value_range(channel_images)
            if np.isfinite(lo):
                result['roi_range'] = (lo, hi)
        roi = channel_images[0][2].get('roi_mask') if channel_images else None
        if getattr(args, 'ect', False) and roi is not None:
            result['roi_radius'] = roi_radius(roi)
        return result
    except Exception as e:
        error_msg = traceback.format_exc() if args.verbose else str(e)
        return {
            'id': case_id,
            'status': 'error',
            'error': error_msg,
            'features': {'id': case_id, 'status': 'error', 'error_message': str(e)},
        }


def _spectral_case(
    case_id: str,
    image_path: str,
    mask_path: Optional[str],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Compute image-level features (spectral, ECT) for a single case (second batch pass)."""
    try:
        extractor = _build_extractor(args)
        channel_images = extractor._preprocess_channels(
            image_path, mask_path if mask_path and pd.notna(mask_path) else None
        )
        features: Dict[str, Any] = {}
        if getattr(args, 'spectral', False):
            features.update(extractor.spectral_features_from(channel_images))
        if getattr(args, 'ect', False):
            features.update(extractor.ect_features_from(channel_images))
        return {'id': case_id, 'status': 'success', 'spectral': features}
    except Exception as e:
        error_msg = traceback.format_exc() if args.verbose else str(e)
        return {
            'id': case_id,
            'status': 'error',
            'error': error_msg,
            'features': {'id': case_id, 'status': 'error', 'error_message': str(e)},
        }


def _extract_batch_barcodes(
    cases_df: pd.DataFrame,
    args: argparse.Namespace,
    n_workers: int,
    worker: Any = None,
    label: str = "Extracting barcodes",
) -> List[Dict[str, Any]]:
    """Run a per-case worker (barcode extraction by default) sequentially or in parallel."""
    worker = worker or _extract_barcodes_case
    results: List[Dict[str, Any]] = []
    disable_pbar = args.quiet
    desc = label if n_workers == 1 else f"{label} ({n_workers} workers)"
    pbar = tqdm(total=len(cases_df), desc=desc, disable=disable_pbar, unit="case")

    if n_workers == 1:
        for _, row in cases_df.iterrows():
            res = worker(
                row['id'], _row_image(row, args), row.get('mask_path', None), args
            )
            results.append(res)
            pbar.update(1)
            if res['status'] == 'error' and not args.quiet:
                pbar.write(f"[ERROR] {row['id']}: {res.get('error', 'Unknown error')[:80]}")
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            future_to_case = {
                executor.submit(
                    worker,
                    row['id'], _row_image(row, args), row.get('mask_path', None), args
                ): row['id']
                for _, row in cases_df.iterrows()
            }
            for future in as_completed(future_to_case):
                case_id = future_to_case[future]
                try:
                    res = future.result()
                except Exception as e:
                    res = {
                        'id': case_id,
                        'status': 'error',
                        'error': str(e),
                        'features': {'id': case_id, 'status': 'error', 'error_message': str(e)},
                    }
                results.append(res)
                pbar.update(1)
                if res['status'] == 'error' and not args.quiet:
                    pbar.write(f"[ERROR] {case_id}: {res.get('error', 'Unknown error')[:80]}")

    pbar.close()
    return results


def _vectorize_batch_results(
    barcode_results: List[Dict[str, Any]],
    extractor: FeatureExtractor,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    """Vectorize precomputed barcodes using a fitted FeatureExtractor."""
    output_dir = Path(args.output_dir)
    results: List[Dict[str, Any]] = []

    for res in barcode_results:
        if res['status'] != 'success':
            results.append(res)
            continue

        case_id = res['id']
        barcodes = res['barcodes']
        try:
            features = extractor.vectorize_barcodes(barcodes)
            features_with_id = {'id': case_id, **features}
            if args.save_barcodes:
                barcodes_output = output_dir / f"{case_id}_barcodes.pkl"
                with open(barcodes_output, 'wb') as f:
                    pickle.dump(barcodes, f)
            results.append({
                'id': case_id,
                'status': 'success',
                'features': features_with_id,
            })
        except Exception as e:
            error_msg = traceback.format_exc() if args.verbose else str(e)
            results.append({
                'id': case_id,
                'status': 'error',
                'error': error_msg,
                'features': {'id': case_id, 'status': 'error', 'error_message': str(e)},
            })

    return results


def _row_image(row: Any, args: argparse.Namespace) -> Any:
    """Image input of a CSV row: a path, or {column: path} for --channel-columns."""
    columns = getattr(args, 'channel_columns', None)
    if columns:
        return {col: row[col] for col in columns}
    return row['image_path']


def _merge_spectral_results(
    results: List[Dict[str, Any]],
    spectral_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Add spectral features to successful barcode results (errors win)."""
    by_id = {r['id']: r for r in spectral_results}
    merged: List[Dict[str, Any]] = []
    for res in results:
        spec = by_id.get(res['id'])
        if res['status'] != 'success' or spec is None:
            merged.append(res)
        elif spec['status'] != 'success':
            merged.append(spec)
        else:
            merged.append({**res, 'features': {**res['features'], **spec['spectral']}})
    return merged


def _process_batch_sequential(
    cases_df: pd.DataFrame,
    args: argparse.Namespace
) -> List[Dict[str, Any]]:
    """
    Process cases sequentially with progress bar.
    
    Parameters
    ----------
    cases_df : pd.DataFrame
        DataFrame with cases to process.
    args : argparse.Namespace
        Processing arguments.
        
    Returns
    -------
    list
        List of result dictionaries.
    """
    results = []
    
    # Create progress bar
    disable_pbar = args.quiet
    pbar = tqdm(
        total=len(cases_df),
        desc="Processing cases",
        disable=disable_pbar,
        unit="case"
    )
    
    for _, row in cases_df.iterrows():
        case_id = row['id']
        image_path = _row_image(row, args)
        mask_path = row.get('mask_path', None)
        
        result = _process_single_case(case_id, image_path, mask_path, args)
        results.append(result)
        
        pbar.update(1)
        if result['status'] == 'error' and not args.quiet:
            pbar.write(f"[ERROR] {case_id}: {result.get('error', 'Unknown error')[:80]}")
    
    pbar.close()
    return results


def _process_batch_parallel(
    cases_df: pd.DataFrame,
    args: argparse.Namespace,
    n_workers: int
) -> List[Dict[str, Any]]:
    """
    Process cases in parallel with progress bar.
    
    Parameters
    ----------
    cases_df : pd.DataFrame
        DataFrame with cases to process.
    args : argparse.Namespace
        Processing arguments.
    n_workers : int
        Number of parallel workers.
        
    Returns
    -------
    list
        List of result dictionaries.
    """
    results = []
    
    # Create progress bar
    disable_pbar = args.quiet
    pbar = tqdm(
        total=len(cases_df),
        desc=f"Processing cases ({n_workers} workers)",
        disable=disable_pbar,
        unit="case"
    )
    
    # Submit all tasks
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        # Submit tasks
        future_to_case = {}
        for _, row in cases_df.iterrows():
            case_id = row['id']
            image_path = _row_image(row, args)
            mask_path = row.get('mask_path', None)
            
            future = executor.submit(
                _process_single_case,
                case_id,
                image_path,
                mask_path,
                args
            )
            future_to_case[future] = case_id
        
        # Collect results as they complete
        for future in as_completed(future_to_case):
            case_id = future_to_case[future]
            try:
                result = future.result()
                results.append(result)
                
                if result['status'] == 'error' and not args.quiet:
                    error_short = result.get('error', 'Unknown error')
                    if len(error_short) > 80:
                        error_short = error_short[:77] + "..."
                    pbar.write(f"[ERROR] {case_id}: {error_short}")
                    
            except Exception as e:
                # Worker process crashed
                error_msg = f"Worker process failed: {e}"
                if args.verbose:
                    error_msg = traceback.format_exc()
                
                results.append({
                    'id': case_id,
                    'status': 'error',
                    'error': error_msg,
                    'features': {'id': case_id, 'status': 'error', 'error_message': str(e)}
                })
                
                if not args.quiet:
                    pbar.write(f"[ERROR] {case_id}: Worker crashed - {str(e)[:60]}")
            
            pbar.update(1)
    
    pbar.close()
    return results


def main() -> int:
    """
    Main CLI entry point.
    
    Returns
    -------
    int
        Exit code (0 for success, non-zero for failure).
    """
    # Create parser
    parser = create_parser()
    
    # Parse arguments
    args = parser.parse_args()
    
    try:
        # Load and merge configuration if provided
        if args.config is not None:
            config = load_config(args.config)
            args = merge_config_with_args(config, args)
        
        # Validate arguments
        validate_args(args)
        
        # Detect mode and route to appropriate handler
        mode = detect_mode(args.input)
        
        if mode == 'single':
            return process_single_file(args)
        else:  # batch mode
            return process_batch(args)
            
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted by user", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
