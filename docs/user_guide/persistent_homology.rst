=====================
Persistent Homology
=====================

This guide explains how persistent homology is computed in MedTDA and how to configure the computation parameters.

Overview
========

Persistent homology captures the topological features (connected components, holes, voids) in an image across multiple scales. MedTDA computes persistent homology using cubical complexes, which are well-suited for gridded image data.

**Key Concepts:**

* **Filtration** - A sequence of nested topological spaces
* **Homology Dimensions** - H₀ (components), H₁ (loops/holes), H₂ (voids/cavities)
* **Persistence Barcodes** - Birth and death times of topological features
* **Cubical Complexes** - Topological representation of image pixels/voxels

For mathematical background, see :doc:`../theory/persistent_homology`.

Persistent Homology Parameters
===============================

MedTDA provides three main parameters for controlling PH computation:

.. code-block:: python

   from medtda import FeatureExtractor
   
   extractor = FeatureExtractor(
       filtration_type='sublevel',  # or 'superlevel'
       construction='T',             # or 'V'
       max_dimension=2              # Compute H0, H1, H2
   )

Filtration Types
================

The filtration determines how the topological space grows.

Sublevel Filtration
-------------------

Filtration parameter: **intensity threshold** growing from low to high

* At threshold t, the pixels with intensity **≤ t** are included
* Dark (low-intensity) structures appear first
* **Default** in MedTDA

.. code-block:: python

   extractor = FeatureExtractor(
       filtration_type='sublevel'  # Default
   )

**Example:** In a CT scan:

* Low threshold → only the darkest pixels (air, lung)
* High threshold → most of the image included
* Features: dark connected regions, and the loops they form

Superlevel Filtration
----------------------

Filtration parameter: **intensity threshold** decreasing from high to low

* At threshold t, the pixels with intensity **≥ t** are included
* Bright (high-intensity) structures appear first
* Computed on the negated image, so barcode values are the negated intensities

.. code-block:: python

   extractor = FeatureExtractor(
       filtration_type='superlevel'
   )

**Example:** In a CT scan:

* High threshold → only the brightest pixels (bone, contrast)
* Low threshold → entire image
* Features: bright connected regions

Choosing Filtration Type
-------------------------

Neither filtration is better in general: on medical image ROIs the two
often give similar results. If unsure, compute both and compare.

Other Scalar Fields
-------------------

By default the image intensity is filtered. ``filtrations`` selects other scalar fields,
each filtered with the same ``filtration_type``:

* ``'intensity'``: the preprocessed image (default)
* ``'gaussian'``: intensity smoothed with a Gaussian of width ``sigma``
* ``'gradient'``: gradient magnitude after smoothing with ``sigma``
* ``'distance'``: depth inside the ROI (distance from its boundary), which describes the
  shape of the ROI; needs a mask
* ``'radial'``: distance from a ``center`` (the ROI centroid by default)
* ``'height'``: height along a ``direction``

A filtration is a name or a mapping with its parameters. Each filtration gives its own
barcodes and features, and with several of them feature names include the filtration:

.. code-block:: python

   extractor = FeatureExtractor(
       filtrations=['intensity', 'distance', {'name': 'gaussian', 'sigma': 2}],
   )
   features = extractor.execute('scan.nii.gz', 'mask.nii.gz')
   # 'PersStats_intensity_H0_births_mean', 'PersStats_distance_H0_...',
   # 'PersStats_gaussian2_H0_...'

See :doc:`../api/filtrations` and :doc:`../theory/filtrations`.

Cubical Complex Construction
=============================

The construction method determines how pixels/voxels are connected.

T-Construction
--------------

Pixels/voxels represent **top-cells** (cubes of highest dimension):

* Uses 8-neighborhood connectivity in 2D (26-neighborhood in 3D)
* **Default** in MedTDA

.. code-block:: python

   extractor = FeatureExtractor(
       construction='T'  # Default
   )

V-Construction
--------------

Pixels/voxels represent **0-cells** (vertices):

* Uses 4-neighborhood connectivity in 2D (6-neighborhood in 3D)
* Alternative construction method

.. code-block:: python

   extractor = FeatureExtractor(
       construction='V'
   )

The two constructions give different barcodes for the same image (e.g. how many
components versus loops are found), but neither finds more features in general, and
run time is similar.

Choosing Construction Method
-----------------------------

.. code-block:: python

   # Default
   extractor = FeatureExtractor(construction='T')
   
   # Alternative connectivity
   extractor = FeatureExtractor(construction='V')

Point Clouds of LBP Landmarks
=============================

Instead of a cubical complex of the image, ``complex_type='lbp_rips'`` computes
Vietoris-Rips persistent homology of point clouds of uniform local binary pattern (LBP)
landmarks: pixels whose LBP code has a given run length ``k`` and start ``r``. Each point
cloud gives its own barcodes, and feature names include it (``PersStats_k3r0_H0_...``):

.. code-block:: python

   extractor = FeatureExtractor(complex_type='lbp_rips')
   extractor.set_lbp_params(run_lengths=(3, 4), max_points=500)
   features = extractor.execute('image.png', 'mask.png')

``max_points`` subsamples large point clouds and ``max_edge_length`` limits the Rips
complex; both reduce run time. See :doc:`../api/lbp`.

Homology Dimensions
===================

Persistent homology computes features in multiple dimensions.

Dimension Meanings
------------------

**H₀ (0-dimensional homology):**

* **Connected components**
* Separate regions/structures in the image
* Birth: region appears
* Death: merges with another region

**H₁ (1-dimensional homology):**

* **Loops, holes, tunnels**
* Circular structures, boundaries
* Birth: loop forms
* Death: loop fills in

**H₂ (2-dimensional homology):**

* **Voids, cavities, enclosed volumes**  
* 3D hollow structures
* Birth: void appears
* Death: void fills

**H₃+ (higher dimensions):**

* 4D and higher features
* Rare in medical imaging
* Computational cost increases significantly

Setting Maximum Dimension
--------------------------

Control which dimensions to compute:

.. code-block:: python

   # Compute only H0 (components)
   extractor = FeatureExtractor(max_dimension=0)
   
   # Compute H0 and H1 (components and loops)
   extractor = FeatureExtractor(max_dimension=1)
   
   # Compute H0, H1, H2 (components, loops, voids)
   extractor = FeatureExtractor(max_dimension=2)
   
   # Auto-detect based on image dimensionality
   extractor = FeatureExtractor(max_dimension=-1)  # Default

Auto-Detection Logic
--------------------

When ``max_dimension=-1`` (default):

* 2D images → compute H₀ and H₁
* 3D images → compute H₀, H₁, and H₂
* 4D images → compute H₀, H₁, H₂, H₃

This provides reasonable defaults for different image types.

Choosing Maximum Dimension
---------------------------

**Recommendations:**

.. code-block:: python

   # 2D images: H0 and H1 only
   extractor = FeatureExtractor(max_dimension=1)
   
   # 3D images, fast computation: H0 and H1
   extractor = FeatureExtractor(max_dimension=1)
   
   # 3D images, complete analysis: H0, H1, H2
   extractor = FeatureExtractor(max_dimension=2)
   
   # Let MedTDA decide
   extractor = FeatureExtractor(max_dimension=-1)

**Performance vs Information:**

* Higher dimensions → more features → more information
* Higher dimensions → longer computation time → more memory
* H₂ can be expensive for large 3D volumes

Persistence Barcodes
====================

The output of persistent homology is a set of persistence barcodes.

Barcode Format
--------------

Each barcode is a 2D array of (birth, death) pairs:

.. code-block:: python

   extractor = FeatureExtractor(
       return_barcodes=True  # Return barcodes
   )
   
   features, barcodes = extractor.execute('image.nii.gz', 'mask.nii.gz')
   
   # barcodes is a dict: {'H0': array, 'H1': array, 'H2': array}
   print(barcodes['H0'].shape)  # (n_features_H0, 2)
   print(barcodes['H1'].shape)  # (n_features_H1, 2)

Each row is ``[birth_value, death_value]``:

* **Birth** - Filtration value when feature appears
* **Death** - Filtration value when feature disappears
* **Persistence** - Death - Birth (lifespan of feature)

Interpreting Barcodes
---------------------

.. code-block:: python

   import numpy as np
   
   # Get H1 barcode (loops/holes)
   barcode_h1 = barcodes['H1']
   
   # Compute persistence (lifespan)
   persistence = barcode_h1[:, 1] - barcode_h1[:, 0]
   
   # Find most persistent features
   top_indices = np.argsort(persistence)[-5:]  # Top 5
   top_features = barcode_h1[top_indices]
   
   print("Most persistent H1 features:")
   for birth, death in top_features:
       print(f"  Birth: {birth:.3f}, Death: {death:.3f}, "
             f"Persistence: {death-birth:.3f}")

**Long-persistence features** → Important topological structures  
**Short-persistence features** → Noise, small-scale variations

Complete PH Configuration Examples
===================================

Basic Configuration
-------------------

Default settings for general use:

.. code-block:: python

   extractor = FeatureExtractor(
       filtration_type='sublevel',
       construction='T',
       max_dimension=-1  # Auto-detect
   )

Fast Configuration
------------------

Optimized for speed:

.. code-block:: python

   extractor = FeatureExtractor(
       filtration_type='sublevel',
       construction='T',
       max_dimension=1,  # Skip H2 computation
       crop_to_roi=True,  # Reduce image size
       spacing=(2.0, 2.0, 2.0)  # Downsample
   )

Comprehensive Configuration
---------------------------

Complete analysis with all features:

.. code-block:: python

   extractor = FeatureExtractor(
       # Preprocessing
       normalize=True,
       spacing=(1.0, 1.0, 1.0),
       crop_to_roi=True,
       
       # Persistent Homology
       filtration_type='sublevel',
       construction='T',
       max_dimension=2,  # Compute H0, H1, H2
       
       # Vectorization
       vectorization_method='PersStats',
       return_barcodes=True  # Also return barcodes
   )
   
   features, barcodes = extractor.execute('image.nii.gz', 'mask.nii.gz')

Superlevel Configuration
------------------------

Using the superlevel filtration:

.. code-block:: python

   extractor = FeatureExtractor(
       normalize=True,
       filtration_type='superlevel',  # Bright structures appear first
       construction='T',
       max_dimension=1,
       vectorization_method='PersStats'
   )

Multiple Filtrations
--------------------

Compare sublevel and superlevel:

.. code-block:: python

   # Dark structures first
   extractor_sub = FeatureExtractor(
       filtration_type='sublevel',
       vectorization_method='PersStats'
   )
   features_sub = extractor_sub.execute(image, mask)
   
   # Bright structures first
   extractor_super = FeatureExtractor(
       filtration_type='superlevel',
       vectorization_method='PersStats'
   )
   features_super = extractor_super.execute(image, mask)
   
   # Combine both (both use the same feature names, so add a prefix)
   combined_features = {
       **{f'sub_{k}': v for k, v in features_sub.items()},
       **{f'super_{k}': v for k, v in features_super.items()},
   }

Performance Considerations
==========================

Computation Time
----------------

Factors affecting computation time:

1. **Image size** - Linear to cubic scaling
2. **Max dimension** - computing H₂ adds time
3. **ROI size** - Cropping significantly speeds up computation
4. **Image complexity** - More features → longer computation

Optimization Strategies
-----------------------

.. code-block:: python

   # Strategy 1: Limit dimension
   extractor = FeatureExtractor(max_dimension=1)  # Skip H2
   
   # Strategy 2: Downsample
   extractor = FeatureExtractor(spacing=(2.0, 2.0, 2.0))
   
   # Strategy 3: Crop to ROI
   extractor = FeatureExtractor(crop_to_roi=True, roi_padding=1)
   
   # Strategy 4: All optimizations
   extractor = FeatureExtractor(
       max_dimension=1,
       spacing=(2.0, 2.0, 2.0),
       crop_to_roi=True
   )

Typical Computation Times
--------------------------

Persistent homology alone, measured on one workstation with random-noise images
(a worst case; smoothed images were about twice as fast):

* **2D image (512×512):** about 0.7 seconds
* **3D image (128×128×64), H₀+H₁:** about 11 seconds
* **3D image (128×128×64), H₀+H₁+H₂:** about 12 seconds

Times vary with hardware, image content, and ROI cropping.

Memory Usage
------------

Memory scales with:

* Image size (storing cubical complex)
* Number of features detected
* Maximum dimension

Use ROI cropping to reduce memory requirements.

Troubleshooting
===============

**Computation is very slow**

* Reduce ``max_dimension`` to 1
* Enable ``crop_to_roi``
* Increase ``spacing`` to downsample
* Check image size

**Out of memory error**

* Enable ``crop_to_roi`` with small ``roi_padding``
* Increase ``spacing`` to reduce image size
* Set ``max_dimension=1`` instead of 2
* Process on a machine with more RAM

**Too few features detected**

* Check normalization is enabled
* Try different ``filtration_type``
* Verify mask is correct
* Check image preprocessing

**Too many features detected**

* Increase noise filtering in preprocessing
* Use higher ``spacing`` (smoother image)
* Features with low persistence are noise - vectorization handles this

**Features seem incorrect**

* Check preprocessing (normalization, windowing)
* Visualize barcodes to inspect raw PH output
* Ensure mask is properly aligned with image

Best Practices
==============

1. **Use T-construction** as standard choice
2. **Set max_dimension explicitly** instead of auto-detect for reproducibility
3. **Enable return_barcodes** during development to inspect raw output
4. **Document PH parameters** for reproducibility
5. **Start with max_dimension=1** for exploration, add H₂ if needed
6. **Optimize with ROI cropping** for large images

Next Steps
==========

* :doc:`vectorization` - Converting barcodes to feature vectors
* :doc:`../theory/persistent_homology` - Mathematical background
* :doc:`../theory/barcodes_diagrams` - Understanding barcodes
* :doc:`../api/ph_computer` - ph_computer API reference
* :doc:`../examples/basic_usage` - Practical examples
