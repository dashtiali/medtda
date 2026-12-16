.. _api_filtrations:

===========
Filtrations
===========

.. currentmodule:: medtda.filtrations

Scalar fields, other than the image intensity, whose sublevel or superlevel sets are
filtered by cubical persistent homology. Select them with ``filtrations=[...]`` in
:class:`~medtda.FeatureExtractor` or :class:`~medtda.BarcodeExtractor` (CLI
``--filtrations``); each filtration gives its own barcodes and features.

Example
=======

A filtration is a name or a mapping with ``'name'`` and its parameters::

    from medtda import FeatureExtractor

    extractor = FeatureExtractor(
        filtrations=['intensity', 'distance', {'name': 'gaussian', 'sigma': 2}],
    )
    features = extractor.execute('image.nii.gz', 'mask.nii.gz')
    # keys such as 'PersStats_distance_H0_births_mean', 'PersStats_gaussian2_H1_...'

    # The fields themselves
    from medtda.filtrations import filtration_images
    fields = filtration_images(image, ['distance', 'gradient'], roi=mask)

Reference
=========

.. automodule:: medtda.filtrations
   :members: filtration_image, filtration_images

See Also
========

* :doc:`barcodeextractor`
* :doc:`../theory/filtrations`
