=========================================
Shape, Spectral and Distance-Based Tools
=========================================

Besides vectorized persistence barcodes, MedTDA computes features that describe the shape
and geometry of the ROI, shows where topological features are in the image, and compares
barcodes directly through distances and kernels.

Euler Characteristic Curves and Transform
=========================================

The Euler characteristic curve records the Euler characteristic of the sublevel sets of
the image. It is available as the vectorization method ``EulerCharacteristicCurve`` (from
the barcodes, like the other curves), and directly from the image with
:func:`medtda.euler.image_euler_curve`.

The Euler characteristic transform (ECT) describes the shape of the mask: the Euler
characteristic curve of the mask filtered by height along several directions
[Turner2014]_. Enable it with ``ect_features=True``:

.. code-block:: python

   extractor = FeatureExtractor(ect_features=True)
   extractor.set_ect_params(n_directions=8, resolution=32)
   extractor.fit(train_images, train_masks)    # sets the radius from the training masks
   features = extractor.execute('scan.nii.gz', 'mask.nii.gz')
   # 'ect_d0_f0', ..., 'ect_d7_f31'

The heights are sampled up to a ``radius`` around the ROI centroid, which should be the
same for all images: ``fit()`` sets it from the training masks. ECT features need a mask.
See :doc:`../api/euler`.

Spectral Features
=================

Spectral features use boundary-induced graph (BIG) Laplacians of the ROI at several
intensity levels [RibandoGros2024]_ [Su2024]_. Their eigenvalues describe the geometry of the region as
well as its topology. Enable them with ``spectral_features=True``:

.. code-block:: python

   extractor = FeatureExtractor(spectral_features=True)
   extractor.set_spectral_params(n_isovalues=9, n_eigenvalues=5)
   extractor.fit(train_images, train_masks)    # sets the intensity range
   features = extractor.execute('scan.nii.gz', 'mask.nii.gz')
   # 'big_laplacian_c0_betti0', 'big_laplacian_c0_L0_e0', ...

The intensity levels are spread over a ``value_range`` shared by all images, set by
``fit()``. Spectral features take longer to compute than persistent homology; on large
ROIs, ``max_cells`` limits their size. See :doc:`../api/spectral`.

Feature Locations
=================

Each persistence pair is created and destroyed by a cell of the cubical complex.
``extract_persistence_pairs()`` returns the image coordinates of these cells, so features
can be traced back to the image:

.. code-block:: python

   from medtda import BarcodeExtractor, plot_feature_locations

   extractor = BarcodeExtractor(normalize=True)
   pairs = extractor.extract_persistence_pairs('image.png', 'mask.png')
   # DataFrame: dimension, birth, death, persistence, coordinates, ...
   plot_feature_locations(image, pairs)

Coordinates refer to the original image, before cropping and resampling. See
:doc:`../api/localization`.

Distances and Kernels
=====================

Barcodes can also be compared without vectorization. ``diagram_distance`` computes the
bottleneck, Wasserstein or sliced Wasserstein distance between two diagrams, and
``pairwise_diagram_distances`` a distance matrix for a set of barcode dictionaries:

.. code-block:: python

   from medtda import BarcodeExtractor
   from medtda.distances import pairwise_diagram_distances

   barcodes = [BarcodeExtractor().execute(i, m) for i, m in zip(images, masks)]
   D = pairwise_diagram_distances(barcodes, metric='wasserstein', keys=['H0', 'H1'])

:class:`~medtda.DiagramKernel` computes kernels between barcodes (sliced Wasserstein,
persistence weighted Gaussian, persistence scale space, persistence Fisher) as a
scikit-learn transformer, for kernel methods such as support vector machines:

.. code-block:: python

   from sklearn.pipeline import make_pipeline
   from sklearn.svm import SVC
   from medtda import DiagramKernel

   model = make_pipeline(DiagramKernel(kernel='sliced_wasserstein', keys=['H1']),
                         SVC(kernel='precomputed'))
   model.fit(train_barcodes, y_train)
   predictions = model.predict(test_barcodes)

See :doc:`../api/distances`.

Next Steps
==========

* :doc:`batch_processing` - Process multiple images
* :doc:`../api/index` - API reference
