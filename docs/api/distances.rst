.. _api_distances:

=====================
Distances and Kernels
=====================

.. currentmodule:: medtda.distances

Distances and kernels between persistence diagrams, for comparing images directly or for
kernel methods such as support vector machines.

Example
=======

::

    from sklearn.svm import SVC
    from sklearn.pipeline import make_pipeline
    from medtda import DiagramKernel
    from medtda.distances import diagram_distance, pairwise_diagram_distances

    d = diagram_distance(barcodes[0]['H1'], barcodes[1]['H1'], metric='wasserstein')
    D = pairwise_diagram_distances(barcodes, metric='bottleneck', keys=['H0', 'H1'])

    # Precomputed-kernel SVM on barcode dictionaries
    model = make_pipeline(DiagramKernel(kernel='sliced_wasserstein', keys=['H1']),
                          SVC(kernel='precomputed'))
    model.fit(train_barcodes, y_train)

Reference
=========

.. automodule:: medtda.distances
   :members: diagram_distance, pairwise_diagram_distances, diagram_kernel, DiagramKernel

See Also
========

* :doc:`barcodevectorizer`
* :doc:`../theory/barcodes_diagrams`
