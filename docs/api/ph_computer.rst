.. _api_ph_computer:

===========
PH Computer
===========

.. currentmodule:: medtda.ph_computer

The ``ph_computer`` module provides functions for computing persistent homology from images using cubical complexes.

.. contents:: Contents
   :local:
   :depth: 2

Overview
========

This module contains the core functions for computing persistent homology (PH) from image data. It uses the cubical complex implementation of the `cripser <https://github.com/shizuo-kaji/CubicalRipser_3dim>`_ library.
Most users should use :class:`~medtda.BarcodeExtractor` or :class:`~medtda.FeatureExtractor`, which also preprocess the image and return barcodes as a dictionary.

**Key Features:**

* Sublevel and superlevel filtrations
* T-construction and V-construction cubical complexes
* Multi-dimensional homology (H0, H1, H2, ...)
* Automatic dimension detection
* Infinite persistence handling

Basic Usage
===========

Quick Start
-----------

::

    from medtda.ph_computer import compute_ph
    import numpy as np

    # Create a simple 2D image
    image = np.random.rand(50, 50)

    # Compute persistence
    ph_array, dgms = compute_ph(image, filtration='sublevel')

    # dgms is a list with one (n, 2) array of [birth, death] per dimension
    print(f"H0 features: {len(dgms[0])}")
    print(f"H1 features: {len(dgms[1])}")

With Custom Parameters
----------------------

::

    ph_array, dgms = compute_ph(
        image,
        filtration='superlevel',
        construction='V',
        maxdim=2
    )

Functions
=========

compute_ph
----------

.. autofunction:: medtda.ph_computer.compute_ph

Compute persistent homology from an image.

**Signature:**

.. code-block:: python

   def compute_ph(
       image_array: np.ndarray,
       maxdim: Optional[int] = None,
       construction: str = 'T',
       filtration: str = 'sublevel',
       max_value: Optional[float] = None
   ) -> Tuple[np.ndarray, List[np.ndarray]]

**Parameters:**

* **image_array** (*np.ndarray*) - Input image (2D, 3D or 4D)
* **maxdim** (*int or None*) - Maximum homology dimension; ``None`` (default) uses ``image_array.ndim - 1``
* **construction** (*str*) - ``'T'`` or ``'V'`` for cubical complex construction (default: ``'T'``)
* **filtration** (*str*) - ``'sublevel'`` or ``'superlevel'`` (default: ``'sublevel'``)
* **max_value** (*float or None*) - Value that infinite deaths are capped at; ``None`` uses the image maximum

**Returns:**

* **ph_array** (*np.ndarray*) - One row per bar, 9 columns: dimension, birth, death,
  birth coordinates (3), death coordinates (3). Zero-persistence bars are removed and
  infinite deaths are capped.
* **dgms** (*list of np.ndarray*) - One ``(n_features, 2)`` array of ``[birth, death]``
  per dimension

For ``'superlevel'``, the image is negated, so births and deaths are the negated intensities.

**Example:**

::

    import numpy as np
    from medtda.ph_computer import compute_ph

    # 3D medical image
    image = np.random.rand(64, 64, 64)

    # Compute H0, H1, H2
    ph_array, dgms = compute_ph(image, filtration='sublevel', maxdim=2)

    # Access barcodes by dimension
    h0_barcode = dgms[0]  # Connected components
    h1_barcode = dgms[1]  # Loops/tunnels
    h2_barcode = dgms[2]  # Voids/cavities

    # Each barcode is an array of [birth, death] pairs
    for birth, death in h1_barcode[:5]:
        persistence = death - birth
        print(f"H1 feature: birth={birth:.3f}, death={death:.3f}, persistence={persistence:.3f}")

clean_and_cap_ph
----------------

.. autofunction:: medtda.ph_computer.clean_and_cap_ph

Remove zero-persistence bars and cap infinite deaths. ``compute_ph`` already applies it.

**Signature:**

.. code-block:: python

   def clean_and_cap_ph(
       ph_array: np.ndarray,
       cap_value: float
   ) -> np.ndarray

**Parameters:**

* **ph_array** (*np.ndarray*) - Raw cripser output, with columns ``[dimension, birth, death, ...]``
* **cap_value** (*float*) - Value to cap infinite persistence

**Returns:**

* **cleaned** (*np.ndarray*) - Array with zero-persistence bars removed and finite deaths

Parameters
==========

Filtration Type
---------------

**sublevel**

Build filtration from low to high intensity values.

* Features appear at low intensities (birth)
* Features disappear at high intensities (death)
* Dark structures (low values) appear first

**superlevel**

Build filtration from high to low intensity values (the negated image is filtered).

* Features appear at high intensities
* Features disappear at low intensities
* Bright structures (high values) appear first

Example::

    # Dark structures first
    ph_sub, dgms_sub = compute_ph(image, filtration='sublevel')

    # Bright structures first
    ph_sup, dgms_sup = compute_ph(image, filtration='superlevel')

Construction Method
-------------------

**T-construction (default)**

* Each pixel/voxel becomes a top-dimensional cell (8-neighbourhood in 2D)

**V-construction**

* Each pixel/voxel becomes a vertex (4-neighbourhood in 2D)

The two give different barcodes for the same image; run time is similar.

Example::

    ph_t, dgms_t = compute_ph(image, construction='T')
    ph_v, dgms_v = compute_ph(image, construction='V')

Max Dimension
-------------

**None (auto)**

Automatically determines max dimension from image:

* 2D images → maxdim = 1 (H0, H1)
* 3D images → maxdim = 2 (H0, H1, H2)
* 4D images → maxdim = 3 (H0, H1, H2, H3)

**0, 1, 2**

Compute dimensions 0 to ``maxdim``::

    ph_array, dgms = compute_ph(image, maxdim=1)   # H0 and H1

Homology Dimensions
===================

H0: Connected Components
-------------------------

Represents connected regions in the image::

    h0_barcode = dgms[0]

    # Number of significant connected components
    # (persistence > threshold)
    threshold = 0.1
    significant_components = np.sum(
        (h0_barcode[:, 1] - h0_barcode[:, 0]) > threshold
    )

H1: Loops and Tunnels
----------------------

Represents 1-dimensional holes::

    h1_barcode = dgms[1]

    # Features with high persistence indicate prominent loops
    persistent_loops = h1_barcode[
        (h1_barcode[:, 1] - h1_barcode[:, 0]) > 0.2
    ]

H2: Voids and Cavities
-----------------------

Represents 2-dimensional voids (3D images only)::

    h2_barcode = dgms[2]

    # Count significant cavities
    significant_voids = np.sum(
        (h2_barcode[:, 1] - h2_barcode[:, 0]) > 0.15
    )

Complete Examples
=================

Example 1: 2D Image Analysis
-----------------------------

::

    import numpy as np
    from medtda.ph_computer import compute_ph
    from medtda.loaders import load_image

    # Load 2D image
    image, metadata = load_image('xray.png')

    # Compute persistence (H0 and H1 for 2D)
    ph_array, dgms = compute_ph(image, filtration='sublevel', construction='T', maxdim=1)

    # Analyze connected components
    h0 = dgms[0]
    persistence_h0 = h0[:, 1] - h0[:, 0]

    print(f"Connected components: {len(h0)}")
    print(f"Mean persistence: {persistence_h0.mean():.3f}")
    print(f"Max persistence: {persistence_h0.max():.3f}")

    # Analyze loops
    h1 = dgms[1]
    persistence_h1 = h1[:, 1] - h1[:, 0]

    print(f"Loops detected: {len(h1)}")
    print(f"Significant loops (p>0.1): {np.sum(persistence_h1 > 0.1)}")

Example 2: 3D Medical Image
----------------------------

::

    import numpy as np
    from medtda.ph_computer import compute_ph
    from medtda import Preprocessor
    from medtda.loaders import load_image, load_mask

    # Load and preprocess
    image, _ = load_image('ct_scan.nii.gz')
    mask, _ = load_mask('organ_mask.nii.gz')

    preprocessor = Preprocessor(normalize=True, crop_to_roi=True)
    processed, info = preprocessor.preprocess(image, mask)

    # Compute all homology dimensions
    ph_array, dgms = compute_ph(processed, filtration='sublevel', construction='T', maxdim=2)

    # Analyze 3D topology
    dim_names = {0: 'Connected Components', 1: 'Tunnels', 2: 'Voids'}
    for dim, barcode in enumerate(dgms):
        persistence = barcode[:, 1] - barcode[:, 0]
        print(f"\n{dim_names[dim]} (H{dim}):")
        print(f"  Total features: {len(barcode)}")
        print(f"  Mean persistence: {persistence.mean():.4f}")

Example 3: Comparing Filtrations
---------------------------------

::

    from medtda.ph_computer import compute_ph

    # Dark structures first
    _, dgms_sub = compute_ph(ct_image, filtration='sublevel')

    # Bright structures first
    _, dgms_sup = compute_ph(ct_image, filtration='superlevel')

    # Compare
    print(f"Sublevel H1 features: {len(dgms_sub[1])}")
    print(f"Superlevel H1 features: {len(dgms_sup[1])}")

Performance Tips
================

1. **Choose appropriate maxdim:**

   * For 2D images, maxdim=1 is usually sufficient
   * Computing H2 on 3D images can be slow for large volumes

2. **Image size:**

   * Downsampling or cropping to ROI can significantly speed up computation
   * Consider preprocessing with ``crop_to_roi=True``

3. **Infinite persistence:**

   * H0 always has one infinite persistence feature
   * ``compute_ph`` caps it at ``max_value`` (by default the image maximum)

See Also
========

* :doc:`barcodeextractor` - Higher-level barcode extraction class
* :doc:`featureextractor` - Complete feature extraction pipeline
* :doc:`../user_guide/persistent_homology` - PH concepts and usage guide
* :doc:`../theory/persistent_homology` - Mathematical background
