# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `normalize_region` ('roi', 'image', 'nonzero'; CLI `--normalize-region`): the voxels the
  normalization statistics come from. 'image' and 'nonzero' use the whole image before
  cropping (e.g. the brain of a skull-stripped MRI), keeping the contrast between the ROI
  and the tissue around it. The default 'roi' keeps the previous behaviour.

### Fixed
- Automatic background value with z-score or robust normalization: -1 could lie inside the
  ROI values; it is now 1 below the floor of the lowest ROI value when that is below -1
  (min-max is unchanged).
- `project.license` as an SPDX string (setuptools >= 77), without the deprecated licence classifier.

### Added
- Initial project structure
- Core package infrastructure
- Testing framework with pytest
- Documentation framework with Sphinx
- CI/CD workflows for GitHub Actions
- Code quality tools (black, isort, flake8, pylint, mypy)
- Support for 2D, 3D, and 4D image arrays
- Persistent homology computation module (ph_computer.py)
- 8 vectorization methods with backward compatibility aliases
- Base classes and utility functions
- Comprehensive test suite (68 tests for Phase 1 modules)
- Image/mask loading module (loaders.py) supporting multiple formats
- Preprocessor class for standalone image preprocessing
- Image preprocessing utilities (normalization, windowing, masking)
- Validation functions for images and masks
- Save/load functions for 2D and 3D/4D images
- Test suite for loaders and preprocessor (36 additional tests)
- BarcodeExtractor class for extracting raw persistence barcodes
- Integration of preprocessing pipeline with PH computation
- Test suite for BarcodeExtractor (25 tests)
- Support for both sublevel and superlevel filtrations
- Support for T-construction and V-construction cubical complexes
- Configurable homology dimensions computation
- FeatureExtractor class for extracting vectorized TDA features
- Multi-method vectorization support (8 methods)
- Feature naming convention: medtda_{method}_{dimension}_{feature}
- Dynamic vectorization method management (enable/disable/configure)
- Integration of BarcodeExtractor with vectorization pipeline
- Test suite for FeatureExtractor (30 tests)
- Support for returning both features and barcodes
- Feature concatenation across dimensions and methods

### Changed
- File format support: 2D (PNG, JPG, TIFF), 3D/4D (NIfTI, NRRD, MHA, MHD)
- Removed DICOM support from documentation
- Updated to use SimpleITK-supported formats for 3D/4D images
- `compute_ph()` now auto-determines `maxdim` from image dimensions: 2D→1, 3D→2, 4D→3 (when maxdim=None)

## [0.1.0a1] - 2026-02-25

### Added
- Initial alpha release
- Project setup and configuration
