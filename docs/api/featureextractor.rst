.. _api_featureextractor:

================
FeatureExtractor
================

.. currentmodule:: medtda

The ``FeatureExtractor`` class is the main high-level interface for extracting topological features from medical images.

.. contents:: Contents
   :local:
   :depth: 2

Overview
========

``FeatureExtractor`` combines preprocessing, persistent homology computation, and vectorization into a single convenient interface. 

**Key Features:**

* End-to-end feature extraction pipeline
* Configurable preprocessing options
* Multiple vectorization methods
* Batch processing support
* Optional raw barcode extraction

Basic Usage
===========

Quick Start
-----------

Extract features from a single image::

    from medtda import FeatureExtractor

    # Create extractor with default settings
    extractor = FeatureExtractor()

    # Extract features
    features = extractor.execute('path/to/image.nii.gz')

With Mask
---------

Process an image with a binary mask::

    extractor = FeatureExtractor(
        normalize=True,
        vectorization_method='PersImage'
    )
    features = extractor.execute(
        image='path/to/image.nii.gz',
        mask='path/to/mask.nii.gz'
    )

Multiple Vectorization Methods
-------------------------------

Extract features using multiple methods simultaneously::

    extractor = FeatureExtractor()
    extractor.enable_vectorization_methods([
        'PersStats',
        'BettiCurve',
        'PersImage'
    ])

    features = extractor.execute('image.nii.gz')
    # features is a flat dict with keys like:
    # 'PersStats_H0_births_mean', 'BettiCurve_H0_f0', 'PersImage_H0_f0', ...

Class Documentation
===================

.. autoclass:: medtda.FeatureExtractor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Constructor Parameters
======================

Every parameter is described in the class documentation above; this table groups them.

.. list-table::
   :widths: 22 78
   :header-rows: 1

   * - Group
     - Parameters
   * - Preprocessing (:doc:`preprocessor`)
     - ``spacing``, ``window``, ``normalize``, ``normalize_method``, ``normalize_region``,
       ``clip_percentiles``, ``background_value``, ``label``, ``crop_to_roi``, ``roi_padding``
   * - Persistent homology (:doc:`barcodeextractor`)
     - ``filtration_type``, ``construction``, ``max_dimension``, ``filtrations``
       (:doc:`filtrations`), ``complex_type`` (``'cubical'`` or ``'lbp_rips'``, :doc:`lbp`)
   * - Vectorization (:doc:`vectorizers`)
     - ``vectorization_method``, ``random_state``, ``return_barcodes``
   * - Colour and multi-channel images (:doc:`channels`)
     - ``channel_mode`` (``None``, ``'rgb'`` or ``'hed'``), ``channel_names``
   * - Additional features
     - ``ect_features`` (:doc:`euler`), ``spectral_features`` (:doc:`spectral`)

Changed in 0.2.0: the default ``label`` is ``None`` (any non-zero mask value is foreground)
instead of ``1``.

Methods at a Glance
===================

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Task
     - Methods
   * - Extract
     - ``execute``, ``extract_barcodes``, ``vectorize_barcodes``, ``extract_persistence_pairs``
   * - Fit on training data
     - ``fit``, ``fit_barcodes``, ``save_fitted_models``, ``load_fitted_models``
   * - Choose vectorization methods
     - ``set_vectorization_method``, ``enable_vectorization_methods``,
       ``enable_all_vectorization_methods``, ``disable_vectorization_method``,
       ``set_vectorization_params``, ``get_enabled_vectorization_methods``,
       ``get_vectorization_params``
   * - Change settings
     - ``set_*`` methods for most constructor parameters (e.g. ``set_normalize``,
       ``set_filtrations``, ``set_channels``), ``set_lbp_params``,
       ``set_ect_params``, ``set_spectral_params``, ``get_settings``

Fitting on Training Data
========================

Grid-based vectorizers need a range shared by all images, and learned vectorizers
(ATOL, template functions, codebooks) need a model. ``fit()`` computes both from
training images (``fit_barcodes()`` from precomputed barcodes); values you set yourself
are kept. Fit on the training set only, then extract features for every set::

    extractor = FeatureExtractor(normalize=True,
                                 vectorization_method=['PersImage', 'Atol'])
    extractor.fit(train_images, train_masks)
    extractor.save_fitted_models('fitted_models.pkl')

    X_test = [extractor.execute(img, msk) for img, msk in zip(test_images, test_masks)]

    # Later, or in another process
    extractor.load_fitted_models('fitted_models.pkl')

.. warning::
   ``load_fitted_models`` reads a pickle file, which can run arbitrary code.
   Only load files you created or obtained from a trusted source.

Feature Names
=============

``execute`` returns a flat dictionary. Keys are ``{method}_{dimension}_{name}`` for
methods that return named values (``PersStats_H0_births_mean``) and
``{method}_{dimension}_f{i}`` for arrays (``PersImage_H1_f0``). ``EulerCharacteristicCurve`` combines all
dimensions, so its keys have no dimension (``EulerCharacteristicCurve_f0``). With several
filtrations, channels or LBP landmark sets, their label is added after the method
name, e.g. ``PersStats_distance_H0_births_mean`` or ``PersStats_H_H0_births_mean``.

Complete Example
================

Advanced Usage with All Options
--------------------------------

::

    from medtda import FeatureExtractor
    import numpy as np

    # Initialize with comprehensive configuration
    extractor = FeatureExtractor(
        # Preprocessing
        spacing=(1.0, 1.0, 1.0),
        window=(40, 400),  # CT abdomen window
        normalize=True,
        normalize_method='robust',
        crop_to_roi=True,
        roi_padding=5,
        
        # Persistent Homology
        filtration_type='sublevel',
        construction='T',
        max_dimension=2,
        
        # Vectorization
        vectorization_method='PersImage',
        return_barcodes=True
    )

    # Extract features
    features, barcodes = extractor.execute(
        image='path/to/ct_scan.nii.gz',
        mask='path/to/liver_mask.nii.gz'
    )

    # Access results
    # features is a flat dict: {'PersImage_H0_f0': 0.12, 'PersImage_H0_f1': 0.45, ...}
    h0_barcode = barcodes['H0']  # Connected components
    h1_barcode = barcodes['H1']  # Loops/tunnels
    h2_barcode = barcodes['H2']  # Voids/cavities

    print(f"Number of features: {len(features)}")
    print(f"H1 features: {len(h1_barcode)} persistence pairs")

Multi-Method Extraction
-----------------------

::

    from medtda import FeatureExtractor

    # Create extractor
    extractor = FeatureExtractor(normalize=True)

    # Configure multiple methods
    extractor.enable_vectorization_methods([
        'PersStats',
        'BettiCurve',
        'PersImage',
        'PersLandscape'
    ])

    # Customize parameters for each
    extractor.set_vectorization_params('BettiCurve', resolution=150)
    extractor.set_vectorization_params('PersImage', resolution=25, bandwidth=0.15)
    extractor.set_vectorization_params('PersLandscape', num_landscapes=10)

    # Extract all features — returns flat dict of individual feature values
    features = extractor.execute('image.nii.gz')

    # Use in machine learning
    import numpy as np
    feature_vector = np.array(list(features.values()))

See Also
========

* :doc:`preprocessor` - Preprocessing details
* :doc:`barcodeextractor` - Raw barcode extraction
* :doc:`vectorizers` - Vectorization methods
* :doc:`barcodevectorizer` - Vectorization of precomputed barcodes
* :doc:`../user_guide` - User guide and tutorials
* :doc:`../quickstart` - Quick start examples
