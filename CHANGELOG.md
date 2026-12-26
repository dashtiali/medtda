# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-27

### Changed
- **Behaviour change:** the default mask `label` is now `None` (any non-zero value is
  foreground) instead of `1`, in the API and the CLI, so 0/255 PNG masks work out of the box.
  Multi-label masks are merged unless `label` is set; a one-time warning says so.
- Importing `medtda` no longer sets the seaborn theme for the whole session.
- Removed the `viz` extra: it installed plotly, which MedTDA does not use.
- Vectorization warnings (unset ranges, unfitted models) are shown once per session instead
  of per image; `vectorizers.reset_warnings()` shows them again.

### Added
- **Dataset-level ranges and fitting.** `sample_range` / `im_range` for the eight vectorizers
  that sample a grid, so all images share one domain; `FeatureExtractor.fit()` /
  `fit_barcodes()` learn ranges and models on training data; `save_fitted_models()` /
  `load_fitted_models()`; `bandwidth='auto'` for `persistence_image`. CLI `--sample-range`,
  `--im-range`, `--fitted-model`, and automatic batch fitting.
- **Leak-free fitting.** CLI `--fit-split NAME` fits only on CSV rows whose `split` column is
  NAME (fitting on all rows prints a leakage warning); `BarcodeVectorizer`, a scikit-learn
  transformer on precomputed barcodes for use in `Pipeline` and cross-validation.
- **Seeds.** `random_state` (default 1) for every stochastic step; CLI `--random-state`;
  saved in `batch_config.yaml`.
- **Per-method parameters** in the CLI config (`vectorization.method_params`), checked against
  each method's signature and saved with the batch config.
- **12 new vectorizers (20 in total):** `carlsson_coordinates`, `complex_polynomial`, `atol`,
  `template_function`, `adaptive_template`, `topological_vector`, `persistence_curve`
  (9 curves, optional Gaussian smoothing), `euler_characteristic_curve`, `persistence_bow`,
  `stable_persistence_bow`, `persistence_vlad` and `stable_persistence_vlad`, each with a
  PascalCase alias.
- **DICOM:** single files (`.dcm`, `.dicom`) and series directories; warns when a directory
  holds several series; records the series ID and photometric interpretation.
- **Spectral features** (`medtda.spectral`): BIG-Laplacian eigenvalues of the ROI across
  intensity sublevel sets; `spectral_features=True`, CLI `--spectral`.
- **LBP point clouds** (`medtda.lbp`): Vietoris-Rips persistent homology of uniform-LBP
  landmarks (LBP-TOP in 3D); `complex_type='lbp_rips'`, CLI `--complex lbp_rips`.
- **Feature locations** (`medtda.localization`): birth/death coordinates of persistence pairs
  in the original image, `extract_persistence_pairs()` and `plot_feature_locations()`.
- **Filtrations beyond intensity** (`medtda.filtrations`): signed distance to the ROI border,
  gradient magnitude, radial, height and Gaussian-smoothed; `filtrations=[...]`, CLI
  `--filtrations`.
- **Euler characteristic** (`medtda.euler`): Euler characteristic curves computed directly
  from the image and the Euler characteristic transform of the mask; `ect_features=True`,
  CLI `--ect`.
- **Diagram distances and kernels** (`medtda.distances`): bottleneck, Wasserstein and sliced
  Wasserstein distances; sliced Wasserstein, persistence weighted Gaussian, persistence
  scale-space and persistence Fisher kernels; `DiagramKernel` for
  `SVC(kernel='precomputed')`.
- **Colour and multi-channel images** (`medtda.channels`): `channel_mode='rgb'` or `'hed'`
  (H&E stain separation), multi-sequence images as `{name: path}`; CLI `--channel-mode`,
  `--channel-names`, `--channel-columns`.
- `normalize_region` ('roi', 'image', 'nonzero'; CLI `--normalize-region`): the voxels the
  normalization statistics come from. 'image' and 'nonzero' use the whole image before
  cropping (e.g. the brain of a skull-stripped MRI), keeping the contrast between the ROI
  and the tissue around it. The default 'roi' keeps the previous behaviour.
- `CITATION.cff`.

### Fixed
- Loaded fitted-model files are checked to contain fitted models; the docs state that only
  trusted files may be loaded (pickle).
- Fitting no longer overwrites user-set ranges or loaded models.
- Diagram kernels are exact for empty diagrams.
- HED deconvolution is scaled by the source data type.
- CT background value for single-slice DICOM images.
- `crop_roi` in a configuration file (including a reused `batch_config.yaml`) is now applied;
  it was ignored, so cropping stayed on.
- Automatic background value with z-score or robust normalization: -1 could lie inside the
  ROI values; it is now 1 below the floor of the lowest ROI value when that is below -1
  (min-max is unchanged).
- `project.license` as an SPDX string (setuptools >= 77), without the deprecated licence classifier.

## [0.1.0] - 2026-08-02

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
