<div align="center">

<img src="https://raw.githubusercontent.com/dashtiali/medtda/main/docs/_static/med_tda.png" alt="Med-TDA logo" width="160">

# Med-TDA: Medical Imaging Topological Data Analysis Tool

[![PyPI version](https://img.shields.io/pypi/v/medtda.svg)](https://pypi.org/project/medtda/)
[![Python versions](https://img.shields.io/pypi/pyversions/medtda.svg)](https://pypi.org/project/medtda/)
[![CI](https://github.com/dashtiali/medtda/actions/workflows/ci.yml/badge.svg)](https://github.com/dashtiali/medtda/actions/workflows/ci.yml)
[![Documentation](https://readthedocs.org/projects/medtda/badge/?version=latest)](https://medtda.readthedocs.io)
[![Downloads](https://static.pepy.tech/badge/medtda)](https://pepy.tech/project/medtda)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21766758-blue.svg)](https://doi.org/10.5281/zenodo.21766758)
[![License](https://img.shields.io/github/license/dashtiali/medtda.svg)](https://github.com/dashtiali/medtda/blob/main/LICENSE)

**Documentation:** [https://medtda.readthedocs.io](https://medtda.readthedocs.io)

</div>

**Med-TDA** is a Python library for extracting Topological Data Analysis (TDA) features from medical images. It provides a complete pipeline from image preprocessing to persistence barcode computation and feature vectorization, designed specifically for medical imaging applications in machine learning and radiomics research.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/dashtiali/medtda/main/docs/_static/pipeline_dark.png">
  <img src="https://raw.githubusercontent.com/dashtiali/medtda/main/docs/_static/pipeline.png" alt="Med-TDA pipeline">
</picture>

## Installation

```bash
pip install medtda
```

**Requirements:** Python ≥ 3.10

**Core Dependencies:** NumPy ≥1.21, SciPy ≥1.7, GUDHI ≥3.5, cripser ≥0.0.32, SimpleITK ≥2.1, Pillow ≥9.0, scikit-image ≥0.19, scikit-learn ≥1.0, pandas ≥1.3, matplotlib ≥3.5, seaborn ≥0.11, PyYAML ≥6.0, tqdm ≥4.60

## Supported Image Formats

- **2D Images:** PNG, JPG, JPEG, TIFF, TIF, BMP, PGM
- **3D/4D Medical Images:** NIfTI (.nii, .nii.gz), NRRD (.nrrd), MetaImage (.mha, .mhd), DICOM (.dcm, .dicom, or a series directory)
- **Mask Support:** Single-label and multi-label segmentation masks in any supported format

## Feature Extraction

The **FeatureExtractor** class provides an end-to-end solution that performs preprocessing, persistent homology computation, and feature vectorization in one step. This is the recommended way to extract TDA features.

```python
from medtda import FeatureExtractor

# Initialize with desired settings
extractor = FeatureExtractor(
    normalize=True,
    normalize_method='minmax',
    vectorization_method='persistence_stats'
)

# Extract features from image and mask
features = extractor.execute(
    image='path/to/image.nii.gz',
    mask='path/to/mask.nii.gz'
)

# features is a dictionary of TDA feature vectors ready for ML
```

**Available Vectorization Methods** (20 in total; the main ones are):
- `persistence_stats`: Statistical summaries of births, deaths, midpoints and lifespans (mean, std, median, IQR, range, percentiles), plus bar count and entropy
- `betti_curve`: Betti number curves over filtration values
- `persistence_image`: 2D histogram representation of persistence diagrams
- `persistence_landscape`: Persistence landscape functions
- `entropy_summary`: Entropy-based statistical features
- `persistence_silhouette`: Silhouette representation
- `persistence_lifespan`: Lifespan curve (sum of lifespans of bars alive at each value)
- `persistence_tropical_coordinates`: Tropical algebra coordinates

Other methods include template functions, ATOL, persistence bag-of-words/VLAD, Carlsson coordinates, complex polynomials and Euler characteristic curves. Grid-based methods (e.g. `betti_curve`, `persistence_image`) should be fitted on the training images with `extractor.fit(images, masks)` so all images share one grid.

You can use multiple vectorization methods simultaneously:

```python
extractor = FeatureExtractor(
    normalize=True,
    vectorization_method=['persistence_stats', 'betti_curve', 'entropy_summary']
)
features = extractor.execute(image, mask)  # Returns combined features from all methods
```

## Image Preprocessing

The **Preprocessor** class handles medical image preprocessing independently. Use this when you need standalone preprocessing or want to inspect preprocessed images before computing persistence.

**Available Operations:**
- **Resampling:** Resample 3D/4D images to target voxel spacing (e.g., isotropic resolution)
- **Windowing:** Apply intensity windowing (center/width) for CT images
- **Normalization:** Normalize intensity values (minmax, z-score, or robust scaling)
- **Masking:** Apply binary or multi-label masks; voxels outside the mask are set to a background value below the ROI range
- **ROI Cropping:** Automatically crop to region of interest with padding to reduce computation

```python
from medtda import Preprocessor

preprocessor = Preprocessor(
    spacing=(1.0, 1.0, 1.0),  # Resample to 1mm isotropic
    normalize=True,
    normalize_method='minmax',
    crop_to_roi=True
)

preprocessed_image, metadata = preprocessor.preprocess(
    image='ct_scan.nii.gz',
    mask='roi_mask.nii.gz'
)
```

The metadata dictionary contains information about applied transformations, original and final image ranges, shapes, and cropping details.

## Barcode Computation

The **BarcodeExtractor** class computes raw persistence barcodes (birth-death pairs) from medical images without vectorization. Use this when you need barcodes for custom analysis or visualization.

**Persistent Homology Parameters:**
- **Filtration Type:** `sublevel` (default) or `superlevel` filtration
- **Construction:** `T` (default, pixels/voxels as top-cells, 8-neighborhood in 2D) or `V` (pixels/voxels as 0-cells, 4-neighborhood in 2D)
- **Max Dimension:** Maximum homology dimension to compute (auto-detected from image dimensionality)

```python
from medtda import BarcodeExtractor

extractor = BarcodeExtractor(
    normalize=True,
    filtration_type='sublevel',
    max_dimension=2  # Compute H0, H1, H2
)

barcodes = extractor.execute(
    image='image.nii.gz',
    mask='mask.nii.gz'
)

# barcodes is a dict: {'H0': array, 'H1': array, 'H2': array}
# Each array has shape (n_features, 2) for (birth, death) pairs
```

**Homology Dimensions:**
- **H0:** Connected components (separate regions)
- **H1:** Loops and tunnels (1-dimensional holes)
- **H2:** Voids and cavities (2-dimensional holes, 3D only)
- **H3:** 3-dimensional voids (4D images only)

## Visualization

MedTDA provides plotting functions for visualizing persistence barcodes:

```python
from medtda.plotting import plot_persistence_diagram, plot_barcode, plot_betti_curve

# Visualize persistence diagram
plot_persistence_diagram(barcodes)

# Visualize barcode representation
plot_barcode(barcodes)

# Visualize Betti curves
plot_betti_curve(barcodes)
```

**Available Plot Types:**
- `plot_persistence_diagram`: Birth-death diagram with diagonal
- `plot_barcode`: Horizontal bars showing feature lifespans
- `plot_betti_curve`: Betti number evolution across filtration values
- `plot_landscape`: Persistence landscape functions
- `plot_entropy_summary`: Entropy summary curves
- `plot_lifespan`: Lifespan distribution curves
- `plot_silhouette`: Persistence silhouette visualization
- `plot_tropical_coordinates`: Tropical coordinate bar charts
- `plot_feature_locations`: Locations of topological features on the image

All plots support multiple homology dimensions, custom color palettes, and seaborn styling.

## Example Workflow

```python
from medtda import FeatureExtractor

# 1. Initialize feature extractor with preprocessing and vectorization settings
extractor = FeatureExtractor(
    spacing=(1.0, 1.0, 1.0),          # Resample to 1mm isotropic
    normalize=True,                    # Apply normalization
    normalize_method='minmax',         # Use min-max normalization
    crop_to_roi=True,                  # Crop to ROI for efficiency
    filtration_type='sublevel',        # Sublevel filtration
    max_dimension=2,                   # Compute H0, H1, H2
    vectorization_method='persistence_stats',  # Statistical features
    return_barcodes=True               # Also return raw barcodes
)

# 2. Extract features (all preprocessing, PH computation, and vectorization in one call)
features, barcodes = extractor.execute(
    image='medical_image.nii.gz',
    mask='segmentation_mask.nii.gz'
)

# 3. Use features for machine learning
print(features.keys())  # Flat dictionary of feature values
# Example output: ['persistence_stats_H0_births_mean', 'persistence_stats_H0_births_std', ...]

# 4. Optional: Visualize barcodes
from medtda.plotting import plot_persistence_diagram
plot_persistence_diagram(barcodes)
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use MedTDA in your research, please cite:

```bibtex
@software{medtda2026,
  title = {Med-TDA: Medical Imaging Topological Data Analysis Tool},
  author = {Ali, Dashti A. and Simpson, Amber L.},
  year = {2026},
  url = {https://github.com/dashtiali/medtda}
}
```

## Acknowledgments

- Persistent homology computation powered by [cripser](https://github.com/shizuo-kaji/CubicalRipser_3dim)
- Several vectorization methods and diagram distances use [GUDHI](https://gudhi.inria.fr/)
