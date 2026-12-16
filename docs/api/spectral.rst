.. _api_spectral:

=================
Spectral Features
=================

.. currentmodule:: medtda.spectral

Spectral features from boundary-induced graph (BIG) Laplacians of the ROI at several
intensity levels. They describe the geometry of the region, not only its topology.
Enable them in :class:`~medtda.FeatureExtractor` with ``spectral_features=True`` (CLI
``--spectral``) and set their parameters with ``set_spectral_params()``. They take
longer to compute than persistent homology.

Example
=======

::

    from medtda.spectral import spectral_features

    feats = spectral_features(image, mask, n_isovalues=9, n_eigenvalues=5)
    # dict: 'big_laplacian_c0_betti0', 'big_laplacian_c0_L0_e0', ...

Reference
=========

.. automodule:: medtda.spectral
   :members: spectral_features, big_laplacians

See Also
========

* :doc:`featureextractor`
