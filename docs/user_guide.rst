==========
User Guide
==========

This comprehensive guide covers all aspects of using MedTDA for extracting topological features from medical images.

Overview
========

MedTDA provides a complete pipeline for TDA feature extraction:

1. **Image Loading** - 2D and 3D/4D medical image formats, DICOM, colour and
   multi-sequence images
2. **Preprocessing** - Normalization, resampling, windowing, ROI cropping
3. **Persistent Homology** - Cubical complexes of the image or derived scalar fields, or
   Rips complexes of LBP point clouds
4. **Vectorization** - Convert barcodes to fixed-length feature vectors, with ranges and
   models fitted on training data
5. **Further Tools** - Euler characteristic transform, spectral features, feature
   locations, diagram distances and kernels
6. **Batch Processing** - Process multiple images with parallel execution

High-Level Workflow
===================

The typical workflow with MedTDA:

.. code-block:: python

   from medtda import FeatureExtractor
   
   # 1. Initialize with desired settings
   extractor = FeatureExtractor(
       # Preprocessing parameters
       normalize=True,
       spacing=(1.0, 1.0, 1.0),
       
       # PH parameters  
       filtration_type='sublevel',
       
       # Vectorization method
       vectorization_method='PersStats'
   )
   
   # 2. Extract features
   features = extractor.execute('image.nii.gz', 'mask.nii.gz')
   
   # 3. Use in ML pipeline
   # features is a dictionary ready for pandas DataFrame

Detailed Topics
===============

.. toctree::
   :maxdepth: 2
   
   user_guide/preprocessing
   user_guide/persistent_homology
   user_guide/vectorization
   user_guide/beyond_ph
   user_guide/batch_processing

Feature Extractor Reference
===========================

``FeatureExtractor`` is the main interface. Its parameters and methods are listed in
:doc:`api/featureextractor`.

Common Patterns
===============

Progressive Refinement
----------------------

Start simple and add complexity as needed:

.. code-block:: python

   # 1. Start with defaults
   extractor = FeatureExtractor()
   features = extractor.execute('image.nii.gz')
   
   # 2. Add normalization
   extractor = FeatureExtractor(normalize=True)
   features = extractor.execute('image.nii.gz')
   
   # 3. Add preprocessing
   extractor = FeatureExtractor(
       normalize=True,
       spacing=(1.0, 1.0, 1.0),
       crop_to_roi=True
   )
   features = extractor.execute('image.nii.gz', 'mask.nii.gz')
   
   # 4. Try different vectorization
   extractor = FeatureExtractor(
       normalize=True,
       vectorization_method='PersLandscape'
   )
   features = extractor.execute('image.nii.gz', 'mask.nii.gz')

Working with Different Image Types
===================================

2D Images
---------

.. code-block:: python

   from medtda import FeatureExtractor
   import numpy as np
   from PIL import Image
   
   # Load 2D image
   img_2d = np.array(Image.open('slice.png').convert('L'))
   
   # Extract features
   extractor = FeatureExtractor(
       normalize=True,
       vectorization_method='PersStats'
   )
   features = extractor.execute(img_2d)

3D Medical Images
-----------------

.. code-block:: python

   # Pass file paths: the loader reads the images and their spacing
   image = 'scan.nii.gz'
   mask = 'mask.nii.gz'
   
   # Extract features with preprocessing
   extractor = FeatureExtractor(
       spacing=(1.0, 1.0, 1.0),  # Resample to isotropic
       normalize=True,
       crop_to_roi=True,
       vectorization_method='PersStats'
   )
   
   features = extractor.execute(image, mask)

4D Time Series
--------------

4D images are processed as one 4D cubical complex (H0 to H3 by default):

.. code-block:: python

   # 4D image (3D + time)
   extractor = FeatureExtractor(normalize=True)
   features = extractor.execute('timeseries.nii.gz')

Multi-Label Masks
-----------------

Extract features for specific labels:

.. code-block:: python

   # Extract features for label 2 (e.g., tumor core)
   extractor = FeatureExtractor(
       label=2,              # Extract this label
       crop_to_roi=True,
       normalize=True,
       vectorization_method='PersStats'
   )
   
   features = extractor.execute('image.nii.gz', 'multilabel_mask.nii.gz')

Best Practices
==============

1. **Always normalize for consistency**
   
   .. code-block:: python
   
      extractor = FeatureExtractor(normalize=True, normalize_method='minmax')

2. **Use ROI cropping for efficiency**
   
   .. code-block:: python
   
      extractor = FeatureExtractor(crop_to_roi=True, roi_padding=2)

3. **Resample to isotropic spacing for 3D images**
   
   .. code-block:: python
   
      extractor = FeatureExtractor(spacing=(1.0, 1.0, 1.0))

4. **Save barcodes for later analysis**
   
   .. code-block:: python
   
      extractor = FeatureExtractor(return_barcodes=True)
      features, barcodes = extractor.execute(image, mask)

5. **Use configuration files for reproducibility**
   
   Create a config.yaml and use it consistently across your project.

Performance Tips
================

* **Use ROI cropping** - Significantly reduces computation time
* **Limit max_dimension** - Set to 1 or 2 instead of auto-detection
* **Use parallel processing** - For batch processing with CLI
* **Consider image size** - Downsample very large images if appropriate

See :doc:`faq` for more performance optimization tips.

Error Handling
==============

Handle common errors gracefully:

.. code-block:: python

   from medtda import FeatureExtractor
   
   extractor = FeatureExtractor(normalize=True)
   
   try:
       features = extractor.execute('image.nii.gz', 'mask.nii.gz')
   except FileNotFoundError as e:
       print(f"File not found: {e}")
   except ValueError as e:
       print(f"Invalid input: {e}")
   except Exception as e:
       print(f"Unexpected error: {e}")

Next Steps
==========

* :doc:`cli` - Command-line interface reference
* :doc:`examples/index` - Practical examples
