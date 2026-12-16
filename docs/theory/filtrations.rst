.. _theory_filtrations:

===========
Filtrations
===========

.. contents:: Contents
   :local:
   :depth: 2

Introduction
============

A **filtration** is a nested sequence of topological spaces built from data. For images, filtrations are constructed by thresholding intensity values, creating a series of binary images at different levels.

Filtrations are the foundation of persistent homology, allowing us to track how topological features evolve across scales.

What is a Filtration?
======================

Formal Definition (Simplified)
-------------------------------

A filtration is a sequence of topological spaces:

.. math::

   \emptyset = X_0 \subseteq X_1 \subseteq X_2 \subseteq \cdots \subseteq X_n = X

where each :math:`X_i` is contained in the next.

**For Images:**

Each :math:`X_i` corresponds to regions where intensity is below (or above) a threshold :math:`\tau_i`.

Intuitive Understanding
-----------------------

Think of a filtration as a movie showing structure appearing/disappearing:

1. Start with nothing (empty set)
2. Gradually add pixels/voxels based on intensity
3. End with the complete image

Building Filtrations from Images
=================================

Sublevel Filtration
-------------------

**Definition:** Include pixels with intensity :math:`\leq` threshold.

**Process:**

1. Start with lowest intensity value
2. Gradually increase threshold
3. Add pixels as threshold increases
4. End with all pixels

**In MedTDA:**

::

    from medtda import BarcodeExtractor
    
    extractor = BarcodeExtractor(filtration_type='sublevel')
    barcodes = extractor.execute(image)

Superlevel Filtration
---------------------

**Definition:** Include pixels with intensity :math:`\geq` threshold.

**Process:**

1. Start with highest intensity value
2. Gradually decrease threshold
3. Add pixels as threshold decreases
4. End with all pixels

**In MedTDA:**

::

    extractor = BarcodeExtractor(filtration_type='superlevel')
    barcodes = extractor.execute(image)

Choosing Filtration Direction
------------------------------

Neither filtration is better in general: on medical image ROIs the two
often give similar results. If unsure, compute both and compare.

Other Scalar Fields
-------------------

The function :math:`f` need not be the image intensity. Any scalar field on the image grid
gives a filtration, and each field shows a different aspect of the ROI [Garin2019]_:

* **Gaussian:** the intensity smoothed with a Gaussian of width :math:`\sigma`; several
  widths give a multi-scale view.
* **Gradient:** the gradient magnitude :math:`\|\nabla (G_\sigma * I)\|`, large at edges
  and margins.
* **Distance:** minus the distance from the ROI boundary. Its sublevel sets are erosions
  of the mask, so persistent homology describes the shape of the ROI (necks, lobes,
  holes) rather than its intensities.
* **Radial:** the distance from a centre point (the ROI centroid by default).
* **Height:** :math:`\langle x, v \rangle` along a direction :math:`v`, as in the
  persistent homology transform [Turner2014]_.

Pixels outside the ROI are given the largest value of the field in the ROI (the smallest
for superlevel filtrations), so they enter last and
create no features of their own.

Point Clouds and Rips Complexes
-------------------------------

A different complex can be built from a point cloud :math:`P`: the Vietoris-Rips complex
at scale :math:`\varepsilon` has a simplex for every set of points with pairwise
distances at most :math:`\varepsilon`, and increasing :math:`\varepsilon` gives a
filtration [Edel2010]_. In MedTDA the point clouds are landmark pixels of uniform local
binary patterns (LBP) [Ojala2002]_: pixels whose 8 neighbours, compared with the centre,
form a single run of :math:`k` ones starting at position :math:`r`. Each :math:`(k, r)`
gives one point cloud, which records where a texture pattern occurs. For 3D images the
LBP is computed on the three orthogonal planes through each voxel [Zhao2007]_.

Cubical Complexes
=================

What are Cubical Complexes?
----------------------------

**Cubical complexes** are topological structures built from cubes (pixels in 2D, voxels in 3D).

**Why Cubical?**

* Images are naturally defined on grids
* Direct construction from pixels/voxels
* No need for triangulation
* Computationally efficient

**Alternative:** Simplicial complexes (triangulations) - more common in point cloud TDA but less natural for images.

Construction Methods
====================

MedTDA supports two cubical complex construction methods:

T-Construction (Top-Cell)
--------------------------

Each pixel/voxel becomes a **top-dimensional cell** - a 2-cube (square) in 2D images or a 3-cube (cube) in 3D images. The filtration value equals the pixel/voxel intensity.

**Properties:**

* Lower-dimensional cells (faces, edges, vertices) take the minimum value of the pixels/voxels they touch
* Pixels touching only at a corner are connected (8-neighbourhood in 2D, 26 in 3D)
* **Default method**

**In MedTDA:**

::

    extractor = BarcodeExtractor(construction='T')

V-Construction (Vertex-Based)
------------------------------

Each pixel/voxel becomes a **vertex** (0-cube). Higher-dimensional cells are built from the vertex grid, inheriting intensities from the vertices.

**Properties:**

* Higher-dimensional cells take the maximum value of their vertices
* Only pixels sharing an edge/face are connected (4-neighbourhood in 2D, 6 in 3D)
* Similar run time to T-construction

**In MedTDA:**

::

    extractor = BarcodeExtractor(construction='V')

Comparison
----------

.. list-table::
   :widths: 30 35 35
   :header-rows: 1

   * - Property
     - T-Construction
     - V-Construction
   * - Cells per pixel/voxel
     - One top-cell
     - One vertex
   * - Connectivity (sublevel)
     - 8-neighbourhood (2D), 26 (3D)
     - 4-neighbourhood (2D), 6 (3D)
   * - Default
     - Yes
     - No

**Practical Difference:**

::

    # The two constructions give different barcodes for the same image
    extractor_t = BarcodeExtractor(construction='T')
    barcodes_t = extractor_t.execute(image)
    print(f"T: {len(barcodes_t['H1'])} H1 features")
    
    extractor_v = BarcodeExtractor(construction='V')
    barcodes_v = extractor_v.execute(image)
    print(f"V: {len(barcodes_v['H1'])} H1 features")

Practical Considerations
=========================

Computational Complexity
------------------------

Run time and memory grow with the number of voxels (cripser computes
cubical PH efficiently; see :doc:`../user_guide/persistent_homology` for
measured times).

**Tips for large images:**

* Downsample if possible
* Crop to ROI first
* Process 2D slices instead of full 3D

Mathematical Foundations
========================

Cubical Complexes
-----------------

A **cubical complex** is a collection of elementary cubes (vertices, edges, squares, cubes, etc.) in Euclidean space. Medical images naturally form cubical complexes where pixels/voxels are the top-dimensional cubes.

**Elementary Cubes:** In dimension n, an elementary k-cube is a product of elementary
intervals, each either :math:`[a, a+1]` or :math:`[a, a]` with :math:`a` an integer:

.. math::

   [a_1, b_1] \times [a_2, b_2] \times \cdots \times [a_n, b_n]

where exactly k intervals have :math:`a_i < b_i` (non-degenerate) and the rest have :math:`a_i = b_i` (degenerate).

**Examples:**

* 0-cube (vertex): all intervals degenerate, a single point
* 1-cube (edge): one non-degenerate interval
* 2-cube (square): two non-degenerate intervals  
* 3-cube (cube): three non-degenerate intervals

**Boundary Operator:** The boundary of a cube consists of all faces (cubes of one dimension lower) on its surface. For a 2D pixel at (i, j):

.. math::

   \partial([i,i+1] \times [j,j+1]) = \text{(four edges around the pixel)}

Filtered Complexes
------------------

Given a grayscale image I with intensity function f(x), filtrations are built by thresholding:

**Sublevel sets:** :math:`X_t = \{x : f(x) \leq t\}`

**Superlevel sets:** :math:`X_t = \{x : f(x) \geq t\}`

**T-construction values:** Each lower-dimensional cube (edge, vertex) enters the filtration at the minimum intensity of its cofaces (adjacent pixels):

.. math::

   t(\text{cube}) = \min\{f(\text{pixel}) : \text{cube} \in \partial(\text{pixel})\}

This ensures the filtration respects the cubical complex structure. In the V-construction, pixels are vertices and each higher cube takes the maximum of its vertices (the lower-star filtration).

Cubical Homology
----------------

**Chain Groups:** The k-th chain group :math:`C_k` consists of formal sums of k-dimensional cubes with coefficients in a field (typically :math:`\mathbb{Z}/2\mathbb{Z}`).

**Boundary Map:** The boundary operator :math:`\partial_k : C_k \to C_{k-1}` maps each k-cube to its boundary (collection of (k-1)-faces).

**Homology Groups:** The k-th homology group is:

.. math::

   H_k = \ker(\partial_k) / \text{im}(\partial_{k+1})

This quotient captures:

* **Cycles:** k-chains :math:`c` with no boundary (:math:`\partial_k c = 0`)
* **Boundaries:** k-dimensional structures that are boundaries of (k+1)-structures
* **Homology classes:** Equivalence classes of cycles that differ by boundaries

**Interpretation:**

* H_0: Connected components (two vertices are homologous exactly when a path joins them)
* H_1: Loops (1-cycles that don't bound 2-dimensional regions)
* H_2: Voids (2-cycles that don't bound 3-dimensional volumes)

See Also
========

* :doc:`persistent_homology` - Computing homology on filtrations
* :doc:`barcodes_diagrams` - Visualizing filtration results
* :doc:`../user_guide/persistent_homology` - Practical PH guide
* :doc:`../api/ph_computer` - PH computation API
