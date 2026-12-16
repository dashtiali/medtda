.. _api_plotting:

========
Plotting
========

.. currentmodule:: medtda.plotting

Plots of barcodes, persistence diagrams, vectorizations and feature locations. All
functions are also available from the top-level ``medtda`` package and accept an
optional Matplotlib ``ax``.

Example
=======

::

    from medtda import BarcodeExtractor, plot_barcode, plot_persistence_diagram

    barcodes = BarcodeExtractor(max_dimension=1).execute(image)
    plot_barcode(barcodes['H1'], title='H1 barcode')
    plot_persistence_diagram(barcodes)

Reference
=========

.. automodule:: medtda.plotting
   :members: plot_barcode, plot_persistence_diagram, plot_betti_curve, plot_landscape,
             plot_silhouette, plot_entropy_summary, plot_lifespan, plot_tropical_coordinates,
             plot_feature_locations

See Also
========

* :doc:`localization`
* :doc:`vectorizers`
