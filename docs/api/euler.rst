.. _api_euler:

====================
Euler Characteristic
====================

.. currentmodule:: medtda.euler

Euler characteristic curves computed directly from the image, and the Euler
characteristic transform (ECT) of the mask. Enable the ECT in
:class:`~medtda.FeatureExtractor` with ``ect_features=True`` (CLI ``--ect``) and set its
parameters with ``set_ect_params()``; ``fit()`` sets the threshold radius from the
training masks. The Euler characteristic curve of barcodes is also available as the
vectorizer ``euler_characteristic_curve``.

Example
=======

::

    from medtda.euler import image_euler_curve, euler_characteristic_transform

    ecc = image_euler_curve(image, mask, resolution=100)       # array of length 100
    ect = euler_characteristic_transform(mask, n_directions=8)  # dict 'ect_d0_f0', ...

    from medtda import FeatureExtractor
    extractor = FeatureExtractor(ect_features=True)
    features = extractor.execute('image.nii.gz', 'mask.nii.gz')

Reference
=========

.. automodule:: medtda.euler
   :members: image_euler_curve, euler_curve, euler_characteristic_transform

See Also
========

* :doc:`vectorizers`
* :doc:`featureextractor`
