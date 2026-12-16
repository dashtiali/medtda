"""
Med-TDA: Medical Imaging Topological Data Analysis

Extract TDA-based features from medical images (2D, 3D, and 4D) for machine learning 
applications in medical imaging.

Supported Formats
-----------------
- 2D images: PNG, JPG, JPEG, TIFF
- 3D/4D images: NIfTI (.nii, .nii.gz), NRRD (.nrrd), MHA (.mha), MHD (.mhd), DICOM (.dcm, .dicom, series directories)

Main modules:

- ph_computer: Persistent homology computation
- vectorizers: Vectorization methods for persistence diagrams
- spectral: BIG-Laplacian spectral features of images (beyond persistent homology)
- lbp: Rips persistent homology of uniform-LBP landmark point clouds
- channels: Colour (RGB, H&E stain) and multi-channel image support
- localization: Locations of persistence pairs in the image
- filtrations: Filtration functions beyond intensity (distance, gradient, ...)
- euler: Direct Euler characteristic curves and the Euler characteristic transform
- distances: Distances and kernels between persistence diagrams
- utils: Helper functions

Main classes:

- FeatureExtractor: Extract vectorized TDA features from medical images
- BarcodeVectorizer: Scikit-learn transformer for vectorizing barcodes
- BarcodeExtractor: Extract raw persistence barcodes
- Preprocessor: Standalone image preprocessing

Example:
    >>> from medtda.ph_computer import compute_ph
    >>> from medtda.vectorizers import persistence_stats
    >>> import numpy as np
    >>> image = np.random.rand(50, 50)
    >>> ph_array, diagrams = compute_ph(image, maxdim=1)
    >>> features = persistence_stats(diagrams[1])
"""

from .__version__ import __version__, __author__, __license__

# Core modules available for import
from . import ph_computer
from . import vectorizers
from . import base
from . import utils
from . import loaders
from . import preprocessor
from . import barcodeextractor
from . import featureextractor
from . import barcodevectorizer
from . import spectral
from . import lbp
from . import channels
from . import localization
from . import filtrations
from . import euler
from . import distances
from . import plotting

# Import main classes
from .preprocessor import Preprocessor
from .barcodeextractor import BarcodeExtractor
from .featureextractor import FeatureExtractor
from .barcodevectorizer import BarcodeVectorizer
from .distances import DiagramKernel

# Import main plotting functions
from .plotting import (
    plot_persistence_diagram,
    plot_barcode,
    plot_betti_curve,
    plot_landscape,
    plot_entropy_summary,
    plot_lifespan,
    plot_silhouette,
    plot_tropical_coordinates,
    plot_feature_locations,
)

__all__ = [
    '__version__',
    '__author__',
    '__license__',
    'ph_computer',
    'vectorizers',
    'base',
    'utils',
    'loaders',
    'preprocessor',
    'barcodeextractor',
    'featureextractor',
    'barcodevectorizer',
    'spectral',
    'lbp',
    'channels',
    'localization',
    'filtrations',
    'euler',
    'distances',
    'plotting',
    'Preprocessor',
    'BarcodeExtractor',
    'FeatureExtractor',
    'BarcodeVectorizer',
    'DiagramKernel',
    'plot_persistence_diagram',
    'plot_barcode',
    'plot_betti_curve',
    'plot_landscape',
    'plot_entropy_summary',
    'plot_lifespan',
    'plot_silhouette',
    'plot_tropical_coordinates',
    'plot_feature_locations',
]
