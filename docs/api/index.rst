.. _api_reference:

=============
API Reference
=============

This section provides detailed API documentation for all MedTDA modules and classes.

.. contents:: Contents
   :local:
   :depth: 2

Modules
=======

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Page
     - Contents
   * - :doc:`featureextractor`
     - ``FeatureExtractor``: end-to-end feature extraction and fitting on training data
   * - :doc:`preprocessor`
     - ``Preprocessor``: resampling, windowing, normalization, masking and cropping
   * - :doc:`barcodeextractor`
     - ``BarcodeExtractor``: barcodes with the same preprocessing
   * - :doc:`ph_computer`
     - Cubical persistent homology functions
   * - :doc:`vectorizers`
     - The 20 vectorization methods and their fitting functions
   * - :doc:`barcodevectorizer`
     - ``BarcodeVectorizer``: scikit-learn transformer on precomputed barcodes
   * - :doc:`filtrations`
     - Filtrations beyond intensity (distance, gradient, radial, height, Gaussian)
   * - :doc:`lbp`
     - Vietoris-Rips persistent homology of LBP landmark point clouds
   * - :doc:`euler`
     - Euler characteristic curves and transform
   * - :doc:`spectral`
     - BIG-Laplacian spectral features
   * - :doc:`localization`
     - Image locations of persistence pairs
   * - :doc:`distances`
     - Distances and kernels between persistence diagrams
   * - :doc:`channels`
     - Colour and multi-channel images
   * - :doc:`loaders`
     - Image and mask loading and saving (NIfTI, NRRD, MHA, DICOM, 2D formats)
   * - :doc:`plotting`
     - Plots of barcodes, diagrams, vectorizations and feature locations
   * - :doc:`utils`
     - Image processing helpers
   * - :doc:`cli`
     - Command-line interface functions

.. toctree::
   :maxdepth: 1
   :hidden:

   featureextractor
   preprocessor
   barcodeextractor
   ph_computer
   vectorizers
   barcodevectorizer
   filtrations
   lbp
   euler
   spectral
   localization
   distances
   channels
   loaders
   plotting
   utils
   cli

Typical Usage Pattern
======================

The typical workflow uses the **FeatureExtractor** class as the main interface::

    from medtda import FeatureExtractor

    # Initialize with configuration
    extractor = FeatureExtractor(
        vectorization_method='PersImage',
        normalize=True
    )

    # Extract features
    features = extractor.execute('image.nii.gz', mask='mask.nii.gz')

For more control, you can use individual components::

    from medtda import Preprocessor, BarcodeExtractor
    from medtda.vectorizers import persistence_image

    # Step-by-step processing
    preprocessor = Preprocessor(normalize=True)
    processed_image, _ = preprocessor.preprocess(image, mask)

    extractor = BarcodeExtractor()
    barcodes = extractor.execute(processed_image)

    features = persistence_image(barcodes['H1'])

Indices and Tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
