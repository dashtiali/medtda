.. _api_localization:

=================
Feature Locations
=================

.. currentmodule:: medtda.localization

Image coordinates of the cells that create and destroy each persistence pair, to show
where in the image a topological feature comes from.
``extract_persistence_pairs()`` on :class:`~medtda.FeatureExtractor` and
:class:`~medtda.BarcodeExtractor` applies the extractor's preprocessing and returns
coordinates in the original image; :func:`~medtda.plot_feature_locations` draws them.

Example
=======

::

    from medtda import BarcodeExtractor, plot_feature_locations

    pairs = BarcodeExtractor().extract_persistence_pairs('image.png', 'mask.png')
    # DataFrame: dimension, birth, death, persistence, essential, birth/death coordinates
    plot_feature_locations(image, pairs)

Reference
=========

.. automodule:: medtda.localization
   :members: persistence_pairs, add_original_coordinates

See Also
========

* :doc:`plotting`
* :doc:`barcodeextractor`
