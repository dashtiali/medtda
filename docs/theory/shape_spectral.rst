.. _theory_shape_spectral:

===================================
Euler Characteristic and Spectra
===================================

.. contents:: Contents
   :local:
   :depth: 2

Euler Characteristic Curves
===========================

The Euler characteristic of a cubical complex is the alternating count of its cells,

.. math::

   \chi = \#\text{vertices} - \#\text{edges} + \#\text{squares} - \#\text{cubes},

which equals :math:`\beta_0 - \beta_1 + \beta_2 - \cdots`. The Euler characteristic curve
:math:`\chi(t)` of a filtration is the Euler characteristic of each sublevel set. It
carries less information than the barcodes, but it can be computed by counting the cells
that enter at each value, without computing persistent homology [Richardson2014]_.

Euler Characteristic Transform
==============================

The Euler characteristic transform (ECT) describes the shape of a region :math:`M` (the
mask) rather than its intensities. For each direction :math:`v` on the unit circle or
sphere, the region is filtered by height :math:`\langle x, v \rangle`, and the Euler
characteristic curve of this filtration is recorded [Turner2014]_. Over all directions,
the ECT determines the shape [Turner2014]_, and two regions can be compared through their
curves. MedTDA measures heights from the ROI centroid and samples thresholds in
:math:`[-R, R]` for a fixed radius :math:`R`, so that curves are comparable across images; the smooth variant subtracts the mean of each curve and
integrates it [Crawford2020]_.

Spectral Features
=================

The Betti numbers of a region do not change when it deforms without changing its topology. Spectral features add this geometric
information. For each intensity level :math:`c`, the region :math:`\{f \le c\}` inside the
mask is represented as a cell complex on the image grid, and the boundary-induced graph
(BIG) Laplacians of this complex are built [RibandoGros2024]_ [Su2024]_.

* The number of zero eigenvalues of a Laplacian equals a Betti number of the region, so the
  zero eigenvalues recover the topology.
* The smallest non-zero eigenvalues describe the geometry, such as how elongated or
  narrow the region is.

The features are the Betti numbers and the first non-zero eigenvalues at evenly spaced
levels :math:`c` over a range shared by all images.

See Also
========

* :doc:`filtrations` - Filtrations and complexes
* :doc:`vectorization_methods` - The Euler characteristic curve as a vectorization
* :doc:`../user_guide/beyond_ph` - Using these features
