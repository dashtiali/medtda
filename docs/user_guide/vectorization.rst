==============
Vectorization
==============

Vectorization converts variable-length persistence barcodes into fixed-length feature vectors suitable for machine learning. MedTDA provides 20 methods; this guide describes the most common ones in detail. Default lengths and parameters of all methods are listed in :doc:`../api/vectorizers`.

Overview
========

Persistence barcodes are sets of (birth, death) pairs with varying sizes across images. Machine learning requires fixed-length feature vectors. **Vectorization methods** solve this problem by summarizing barcodes into consistent-length representations.

.. code-block:: python

   from medtda import FeatureExtractor
   
   extractor = FeatureExtractor(
       normalize=True,
       vectorization_method='PersStats'
   )
   features = extractor.execute('image.nii.gz', 'mask.nii.gz')
   
   # features is a dictionary with fixed-length vectors for each homology dimension

Available Methods
=================

Methods are selected by name (``vectorization_method``), either as the PascalCase alias
used in this guide or as the function name (e.g. ``'betti_curve'``).

.. list-table::
   :header-rows: 1
   :widths: 24 52 24

   * - Group
     - Methods
     - Dataset-level input
   * - Statistics
     - ``PersStats``
     -
   * - Curves
     - ``BettiCurve``, ``PersLandscape``, ``PersSilhouette``, ``EntropySummary``,
       ``PersLifespan``, ``PersCurve``, ``EulerCharacteristicCurve``
     - range
   * - Images
     - ``PersImage``
     - range
   * - Coordinates
     - ``PersTropicalCoordinates``, ``CarlssonCoordinates``, ``ComplexPolynomial``,
       ``TopologicalVector``
     -
   * - Learned
     - ``Atol``, ``TemplateFunction``, ``AdaptiveTemplate``, ``PersBoW``,
       ``StablePersBoW``, ``PersVLAD``, ``StablePersVLAD``
     - fitted model

Methods marked *range* or *fitted model* need values learned from a dataset to make
features comparable across images; see `Fitting on Training Data`_.

All methods take milliseconds per barcode; run time is dominated by the
persistent homology computation.

Persistence Statistics
======================

Statistical summaries of persistence values, birth/death times, and midpoints.

Usage
-----

.. code-block:: python

   extractor = FeatureExtractor(
       vectorization_method='PersStats'
   )
   
   features = extractor.execute(image, mask)

Features Extracted
------------------

For each homology dimension (H₀, H₁, H₂), computes **38 features**:

**Birth, death, midpoint and lifespan statistics (4 × 9 = 36):**
   * Mean, std, median, IQR, range, and 10th, 25th, 75th and 90th percentiles
   * Midpoint = (birth + death) / 2; lifespan = death − birth

**Count (1):** Number of persistence pairs

**Entropy (1):** Persistent entropy

**Example output:**

.. code-block:: python

   {
       'PersStats_H0_births_mean': 0.523,
       'PersStats_H0_births_std': 0.142,
       'PersStats_H0_births_median': 0.498,
       # ... 33 more features for H0, ending with
       'PersStats_H0_count': 112,
       'PersStats_H0_entropy': 3.91,
       'PersStats_H1_births_mean': 0.234,
       # ... 38 features for H1
       # ... 38 features for H2 (3D images)
   }

``persistence_stats`` uses each barcode on its own, so it needs no fitting.

Betti Curves
============

Betti number (count of features) as a function of filtration value.

Usage
-----

.. code-block:: python

   extractor = FeatureExtractor(
       vectorization_method='BettiCurve'
   )
   
   # Configure resolution
   extractor.set_vectorization_params(
       'BettiCurve',
       resolution=100  # Number of points (default=100)
   )
   
   features = extractor.execute(image, mask)

Features Extracted
------------------

For each homology dimension, creates a curve with ``resolution`` points.

* 3 dimensions (3D image) × 100 points = **300 features** (default)
* Captures how the number of topological features evolves

**Example:** With resolution=100:

.. code-block:: python

   {
       'BettiCurve_H0_f0': 1,
       'BettiCurve_H0_f1': 7,
       'BettiCurve_H0_f2': 13,
       # ... 97 more points for H0
       'BettiCurve_H1_f0': 0.0,
       # ... 100 points for H1
       # ... 100 points for H2
   }

Parameters
----------

.. code-block:: python

   extractor.set_vectorization_params(
       'BettiCurve',
       resolution=200  # More points for smoother curve
   )

Persistence Images
==================

2D histogram representation of persistence diagrams.

Usage
-----

.. code-block:: python

   extractor = FeatureExtractor(
       vectorization_method='PersImage'
   )
   
   # Configure parameters
   extractor.set_vectorization_params(
       'PersImage',
       resolution=20,        # Grid size (default)
       bandwidth=0.2         # Gaussian smoothing (default; 'auto' = one pixel)
   )
   
   features = extractor.execute(image, mask)

Features Extracted
------------------

Each persistence diagram → 2D image → flattened vector.

* Grid size 20×20 = **400 features per dimension** (default)
* 3 dimensions × 400 = **1200 total features**

Parameters
----------

.. code-block:: python

   # Higher resolution (more features)
   extractor.set_vectorization_params(
       'PersImage',
       resolution=50,        # 2500 features/dim
       bandwidth=0.05        # Less smoothing
   )

   # Lower resolution (fewer features)
   extractor.set_vectorization_params(
       'PersImage',
       resolution=10,        # 100 features/dim
       bandwidth=0.2         # More smoothing
   )

Persistence Landscapes
======================

Functional representation based on landscape functions.

Usage
-----

.. code-block:: python

   extractor = FeatureExtractor(
       vectorization_method='PersLandscape'
   )
   
   # Configure parameters
   extractor.set_vectorization_params(
       'PersLandscape',
       num_landscapes=5,     # Number of landscape functions (default)
       resolution=100        # Points per landscape (default)
   )
   
   features = extractor.execute(image, mask)

Features Extracted
------------------

Multiple landscape functions sampled at regular intervals.

* 5 landscapes × 100 points = **500 features per dimension**
* 3 dimensions × 500 = **1500 total features**

Parameters
----------

.. code-block:: python

   # More landscapes (capture more detail)
   extractor.set_vectorization_params(
       'PersLandscape',
       num_landscapes=10,
       resolution=100
   )

   # Fewer features
   extractor.set_vectorization_params(
       'PersLandscape',
       num_landscapes=3,
       resolution=50
   )

Persistence Silhouettes
=======================

Weighted average of the tent functions of the bars, with weight (death − birth)^weight (Chazal et al., 2014).

Usage
-----

.. code-block:: python

   extractor = FeatureExtractor(
       vectorization_method='PersSilhouette'
   )
   
   # Configure resolution
   extractor.set_vectorization_params(
       'PersSilhouette',
       resolution=100
   )
   
   features = extractor.execute(image, mask)

Features Extracted
------------------

Single silhouette function per dimension.

* **100 features per dimension** (default resolution)
* 3 dimensions × 100 = **300 total features**

Entropy Summary
===============

Entropy summary function: at each filtration value, the entropy contribution of the bars alive at that value.

Usage
-----

.. code-block:: python

   extractor = FeatureExtractor(
       vectorization_method='EntropySummary'
   )
   
   features = extractor.execute(image, mask)

Features Extracted
------------------

For each homology dimension, computes ``resolution`` features (default: 100).

* **100 features per dimension** (default resolution)

Lifespan Curves
===============

Lifespan curve: at each filtration value, the sum of the lifespans of the bars alive at that value.

Usage
-----

.. code-block:: python

   extractor = FeatureExtractor(
       vectorization_method='PersLifespan'
   )
   
   extractor.set_vectorization_params(
       'PersLifespan',
       resolution=100
   )
   
   features = extractor.execute(image, mask)

Features Extracted
------------------

* **100 features per dimension** (default resolution)

Tropical Coordinates
====================

Tropical coordinates (Kališnik, 2019): 7 tropical polynomial functions of the lifespans.

Usage
-----

.. code-block:: python

   extractor = FeatureExtractor(
       vectorization_method='PersTropicalCoordinates'
   )
   
   features = extractor.execute(image, mask)

Using Multiple Methods
=======================

Combine methods for comprehensive feature sets:

.. code-block:: python

   extractor = FeatureExtractor(
       normalize=True,
       vectorization_method=[
           'PersStats',
           'BettiCurve',
           'EntropySummary'
       ]
   )
   
   features = extractor.execute(image, mask)
   print(f"Total features: {len(features)}")

Features are combined with prefixes indicating method and dimension.

Fitting on Training Data
========================

Curves and images sample a grid over the filtration values. For features to be
comparable, all images must use the same grid, so the range is a property of the dataset,
not of a single image. Likewise, the learned methods use a model (cluster centres,
templates, a codebook) fitted on a collection of barcodes.

``fit()`` computes both from the training images (``fit_barcodes()`` from precomputed
barcodes); ranges and models you set yourself are kept:

.. code-block:: python

   extractor = FeatureExtractor(
       normalize=True,
       vectorization_method=['BettiCurve', 'PersImage', 'Atol'],
   )
   extractor.fit(train_images, train_masks)

   train_features = [extractor.execute(i, m) for i, m in zip(train_images, train_masks)]
   test_features = [extractor.execute(i, m) for i, m in zip(test_images, test_masks)]

Fit on the training set only: fitting on all data lets test images influence the
features. Without fitting, each image is vectorized on its own range or model (with a
warning), so features are not comparable across images.

The ranges can also be set directly:

.. code-block:: python

   extractor.set_vectorization_params('BettiCurve', sample_range=(0.0, 1.0))
   extractor.set_vectorization_params('PersImage', im_range=(0.0, 1.0, 0.0, 1.0))

To reuse learned models later, save them:

.. code-block:: python

   extractor.save_fitted_models('fitted_models.pkl')
   # in another session, with the same settings
   extractor.load_fitted_models('fitted_models.pkl')

.. warning::
   ``load_fitted_models`` reads a pickle file, which can run arbitrary code.
   Only load files you created or obtained from a trusted source.

In the command line, ranges and models are fitted automatically in batch mode
(``--fit-split`` restricts fitting to the training rows); see :doc:`../cli`.

Random Seeds
------------

Methods with a random step (clustering in ``Atol``, ``AdaptiveTemplate`` and the
BoW / VLAD methods) use ``random_state`` (default ``1``), so results are reproducible:

.. code-block:: python

   extractor = FeatureExtractor(vectorization_method='Atol', random_state=42)

Example Workflow
================

.. code-block:: python

   from medtda import FeatureExtractor
   from sklearn.preprocessing import StandardScaler
   from sklearn.ensemble import RandomForestClassifier
   import pandas as pd
   
   # 1. Extract features with multiple methods
   extractor = FeatureExtractor(
       normalize=True,
       spacing=(1.0, 1.0, 1.0),
       vectorization_method=[
           'PersStats',
           'BettiCurve',
           'EntropySummary'
       ]
   )
   
   # 2. Fit dataset-level ranges on the training images only
   extractor.fit(train_images, train_masks)

   # 3. Process dataset
   results = []
   for case in dataset:
       features = extractor.execute(case['image'], case['mask'])
       features['label'] = case['label']
       results.append(features)
   
   # 4. Prepare for ML
   df = pd.DataFrame(results)
   X = df.drop('label', axis=1)
   y = df['label']
   
   # 5. Standardize
   scaler = StandardScaler()
   X_scaled = scaler.fit_transform(X)
   
   # 6. Train classifier
   clf = RandomForestClassifier()
   clf.fit(X_scaled, y)

Next Steps
==========

* :doc:`batch_processing` - Process multiple images
* :doc:`../theory/vectorization_methods` - Mathematical background
* :doc:`../api/vectorizers` - Vectorizer API reference
