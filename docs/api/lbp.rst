.. _api_lbp:

================
LBP Point Clouds
================

.. currentmodule:: medtda.lbp

Vietoris-Rips persistent homology of point clouds of uniform local binary pattern (LBP)
landmarks, as an alternative to cubical persistent homology of the intensities. Select
it with ``complex_type='lbp_rips'`` in :class:`~medtda.FeatureExtractor` or
:class:`~medtda.BarcodeExtractor` (CLI ``--complex lbp_rips``) and set its parameters
with ``set_lbp_params()``.

Example
=======

::

    from medtda.lbp import lbp_rips_barcodes

    barcodes = lbp_rips_barcodes(image, mask, run_lengths=(3, 4), max_points=500)
    # keys 'k3r0_H0', 'k3r0_H1', ... (run length k, start r, dimension)

    from medtda import FeatureExtractor
    extractor = FeatureExtractor(complex_type='lbp_rips')
    features = extractor.execute('image.png', 'mask.png')

Reference
=========

.. automodule:: medtda.lbp
   :members: lbp_rips_barcodes, lbp_landmarks, uniform_lbp, rips_barcodes

See Also
========

* :doc:`barcodeextractor`
