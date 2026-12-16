.. _api_barcodevectorizer:

=================
BarcodeVectorizer
=================

.. currentmodule:: medtda.barcodevectorizer

``BarcodeVectorizer`` is a scikit-learn transformer that vectorizes precomputed barcode
dictionaries. Because barcodes are computed once and vectorizer ranges and models are
fitted inside ``fit``, it can be used in a ``Pipeline`` or in cross-validation without
fitting on test folds.

Example
=======

::

    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from medtda import BarcodeExtractor, BarcodeVectorizer

    extractor = BarcodeExtractor(max_dimension=1)
    barcodes = [extractor.execute(img, msk) for img, msk in zip(images, masks)]

    model = make_pipeline(BarcodeVectorizer(['PersImage', 'Atol']),
                          LogisticRegression(max_iter=1000))
    scores = cross_val_score(model, barcodes, y, cv=5)

Reference
=========

.. autoclass:: medtda.BarcodeVectorizer
   :members: fit, transform, get_feature_names_out
   :special-members: __init__

See Also
========

* :doc:`featureextractor`
* :doc:`vectorizers`
* :doc:`distances`
