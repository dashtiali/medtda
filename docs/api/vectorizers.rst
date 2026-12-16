.. _api_vectorizers:

===========
Vectorizers
===========

.. currentmodule:: medtda.vectorizers

The ``vectorizers`` module provides 20 methods that convert a persistence barcode
(an ``(n, 2)`` array of ``[birth, death]`` pairs) into a fixed-length feature vector.
Each can be called directly or selected by name (snake_case or its PascalCase alias)
in :class:`~medtda.FeatureExtractor`, :class:`~medtda.BarcodeVectorizer` and the CLI.

.. contents:: Contents
   :local:
   :depth: 2

Methods
=======

.. list-table::
   :header-rows: 1
   :widths: 34 26 18 22

   * - Function
     - Alias
     - Default length
     - Dataset-level input
   * - :func:`persistence_stats`
     - ``PersStats``
     - 38 (dict)
     -
   * - :func:`betti_curve`
     - ``BettiCurve``
     - 100
     - ``sample_range``
   * - :func:`persistence_image`
     - ``PersImage``
     - 400
     - ``im_range``
   * - :func:`persistence_landscape`
     - ``PersLandscape``
     - 500
     - ``sample_range``
   * - :func:`persistence_silhouette`
     - ``PersSilhouette``
     - 100
     - ``sample_range``
   * - :func:`entropy_summary`
     - ``EntropySummary``
     - 100
     - ``sample_range``
   * - :func:`persistence_lifespan`
     - ``PersLifespan``
     - 100
     - ``sample_range``
   * - :func:`persistence_curve`
     - ``PersCurve``
     - 100
     - ``sample_range``
   * - :func:`euler_characteristic_curve`
     - ``EulerCharacteristicCurve``
     - 100 (all dimensions)
     - ``sample_range``
   * - :func:`persistence_tropical_coordinates`
     - ``PersTropicalCoordinates``
     - 7
     -
   * - :func:`carlsson_coordinates`
     - ``CarlssonCoordinates``
     - 5
     -
   * - :func:`complex_polynomial`
     - ``ComplexPolynomial``
     - 20
     -
   * - :func:`topological_vector`
     - ``TopologicalVector``
     - 10
     -
   * - :func:`atol`
     - ``Atol``
     - 2
     - fitted model
   * - :func:`template_function`
     - ``TemplateFunction``
     - 16
     - fitted model
   * - :func:`adaptive_template`
     - ``AdaptiveTemplate``
     - 25
     - fitted model
   * - :func:`persistence_bow`
     - ``PersBoW``
     - 10
     - fitted model
   * - :func:`stable_persistence_bow`
     - ``StablePersBoW``
     - 10
     - fitted model
   * - :func:`persistence_vlad`
     - ``PersVLAD``
     - 20
     - fitted model
   * - :func:`stable_persistence_vlad`
     - ``StablePersVLAD``
     - 20
     - fitted model

Lengths are per homology dimension, with default parameters.
:func:`euler_characteristic_curve` takes the whole barcode dictionary and returns one curve.
All methods take milliseconds per barcode; run time is dominated by the
persistent homology computation.

Dataset-level ranges
====================

Methods that sample a grid take a ``sample_range`` (``im_range`` for
:func:`persistence_image`). Set it, or let :meth:`FeatureExtractor.fit
<medtda.FeatureExtractor.fit>` compute it on the training images, so that every image
is sampled on the same grid. If it is not set, each barcode is scaled to its own
range and a warning is shown. :func:`persistence_image` also accepts
``bandwidth='auto'``.

Fitted (learned) methods
========================

:func:`atol`, :func:`template_function`, :func:`adaptive_template` and the four
codebook methods use a model learned from a collection of barcodes:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Fit with
     - Pass the result as
   * - :func:`fit_atol`
     - ``atol(..., fitted_model=...)``
   * - :func:`fit_template_function`
     - ``template_function(..., centers=..., delta=...)``
   * - :func:`fit_adaptive_template`
     - ``adaptive_template(..., fitted_ellipses=...)``
   * - :func:`fit_persistence_codebook` (``kind='kmeans'`` or ``'gmm'``)
     - ``codebook=...`` of the BoW / VLAD methods (k-means for ``persistence_bow`` and
       ``persistence_vlad``, GMM for the ``stable_`` variants)

:class:`~medtda.FeatureExtractor` and :class:`~medtda.BarcodeVectorizer` fit these
models for you with ``fit()``. Fit on training data only, then reuse the model for
validation and test data.

Random seeds and warnings
=========================

Stochastic steps (clustering, sampling) take ``random_state`` (default ``1``), so
results are reproducible. Warnings about unset ranges or unfitted models are shown
once per session; :func:`reset_warnings` shows them again.

Example
=======

::

    import numpy as np
    from medtda import BarcodeExtractor
    from medtda.vectorizers import persistence_stats, betti_curve, fit_atol, atol

    extractor = BarcodeExtractor(max_dimension=1)
    train = [extractor.execute(img) for img in train_images]
    test = extractor.execute(test_image)

    # Fixed-range methods: one grid for every image
    h1 = test['H1']
    stats = persistence_stats(h1)                     # dict of 38 values
    curve = betti_curve(h1, sample_range=[0.0, 1.0])  # array of length 100

    # Learned method: fit on the training H1 barcodes, apply to the test image
    model = fit_atol([b['H1'] for b in train], n_clusters=4)
    vec = atol(h1, n_clusters=4, fitted_model=model)  # array of length 4

    features = np.concatenate([list(stats.values()), curve, vec])

Function reference
==================

Summaries and curves
--------------------

.. autofunction:: persistence_stats
.. autofunction:: betti_curve
.. autofunction:: persistence_image
.. autofunction:: persistence_landscape
.. autofunction:: persistence_silhouette
.. autofunction:: entropy_summary
.. autofunction:: persistence_lifespan
.. autofunction:: persistence_curve
.. autofunction:: euler_characteristic_curve

Algebraic coordinates
---------------------

.. autofunction:: persistence_tropical_coordinates
.. autofunction:: carlsson_coordinates
.. autofunction:: complex_polynomial
.. autofunction:: topological_vector

Learned methods
---------------

.. autofunction:: fit_atol
.. autofunction:: atol
.. autofunction:: fit_template_function
.. autofunction:: template_function
.. autofunction:: fit_adaptive_template
.. autofunction:: adaptive_template
.. autofunction:: fit_persistence_codebook
.. autofunction:: persistence_bow
.. autofunction:: stable_persistence_bow
.. autofunction:: persistence_vlad
.. autofunction:: stable_persistence_vlad

Utilities
---------

.. autofunction:: reset_warnings

See Also
========

* :doc:`featureextractor` - Vectorization inside the full pipeline
* :doc:`barcodevectorizer` - Scikit-learn transformer on precomputed barcodes
* :doc:`../user_guide/vectorization` - Vectorization guide
* :doc:`../theory/vectorization_methods` - Mathematical background
