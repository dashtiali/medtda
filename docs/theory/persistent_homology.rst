.. _theory_persistent_homology:

====================
Persistent Homology
====================

.. contents:: Contents
   :local:
   :depth: 2

Introduction
============

**Persistent Homology (PH)** is the core technique in topological data analysis that tracks topological features across multiple scales. Unlike traditional homology that analyzes a single space, persistent homology studies how features evolve as we vary a parameter.

For medical images, this parameter is typically the **intensity threshold**, allowing us to analyze structures that persist across different intensity levels.

Key Idea
--------

As we sweep through intensity values (from dark to bright or vice versa), topological features:

* **Appear** (are born) at certain thresholds
* **Persist** across a range of thresholds
* **Disappear** (die) at other thresholds

Features that persist for a long time are considered significant, while short-lived features are often noise.

Homology Groups
===============

Persistent homology tracks the homology groups :math:`H_k` of the sets in the filtration;
their ranks are the **Betti numbers** :math:`\beta_k`:

H0: Connected Components (:math:`\beta_0`)
------------------------------------------

**Dimension 0 homology** counts the number of connected components.

**Intuitive Definition:**

* H0 features are separate, disconnected regions
* Birth: When a new component appears
* Death: When two components merge together

**In Medical Images:**

::

    Example: Tumor Detection
    
    As we threshold a CT scan at decreasing intensity values
    (superlevel filtration):
    1. Individual bright spots appear (H0 births)
    2. Spots grow larger
    3. Spots merge together (H0 deaths)
    
    Persistent H0 features → Significant bright regions

**Properties:**

* At each threshold, the number of H0 bars alive equals :math:`\beta_0`, the number of
  connected components
* Exactly one H0 feature never dies (the entire image); MedTDA caps its death at the maximum filtration value
* Short-lived H0 features often represent noise or small artifacts

H1: Loops and Holes (:math:`\beta_1`)
-------------------------------------

**Dimension 1 homology** detects loops and circular structures.

**Intuitive Definition:**

* H1 features are 1-dimensional cycles or holes
* Birth: When a loop first forms
* Death: When the loop gets filled in

**In Medical Images:**

::

    Example: Blood Vessel Networks
    
    In a superlevel filtration of an image with bright vessels:
    1. Individual vessels appear (H0)
    2. Vessels connect into branching networks
    3. Loops form where vessels create circuits (H1 birth)
    4. Loops fill in when the darker enclosed region enters (H1 death)
    
    Persistent H1 features → Significant vascular loops

**Properties:**

* H1 counts the number of independent loops

H2: Voids and Cavities (:math:`\beta_2`)
----------------------------------------

**Dimension 2 homology** identifies enclosed 3D voids (only for 3D images).

**Intuitive Definition:**

* H2 features are enclosed volumes or cavities
* Birth: When a cavity is fully enclosed
* Death: When the cavity gets filled

**In Medical Images:**

::

    Example: Lung Cysts
    
    In a 3D lung CT scan:
    1. Air-filled regions appear as low intensity
    2. Cysts (dark air pockets enclosed by brighter walls) form H2
       features in a superlevel filtration
    3. Higher contrast between wall and cyst gives higher persistence
    
    Persistent H2 features → Significant cavities or cysts

**Properties:**

* H2 counts enclosed voids
* H2 is always empty for 2D images

Birth and Death Times
======================

Birth Time
----------

The **birth time** of a feature is the filtration value (intensity threshold) at which it first appears.

Formally, births and deaths are read from the persistence module of the
filtration :math:`V_0 \xrightarrow{a_1} V_1 \to \cdots \to V_n`, with
:math:`V_i = H_d(X_i)` (see *Persistence Modules* in :doc:`barcodes_diagrams`):
a class is born at step :math:`p` if it lies in :math:`V_p` but not in the
image of :math:`a_p`, and dies at step :math:`q` when it merges with an older
class or is filled in.

**Practical Interpretation:**

* Lower birth time means feature appears early in filtration
* Higher birth time means feature appears late in filtration

Death Time
----------

The **death time** of a feature is the filtration value at which it disappears.

**Practical Interpretation:**

* Death - Birth = Persistence (lifespan)
* Features that never die have infinite persistence (MedTDA caps the death at the maximum filtration value)

Persistence
-----------

The **persistence** of a feature is its lifespan:

.. math::

   \text{Persistence} = \text{Death} - \text{Birth}

**Significance:**

* **High persistence** means stable, significant feature
* **Low persistence** means unstable, possibly noise
* **Infinite persistence** means feature never disappears

Persistence Computation
========================

Computing persistent homology involves:

1. **Build a filtration** from the image (see :doc:`filtrations`)
2. **Compute homology** at each filtration step
3. **Track features** as filtration parameter varies
4. **Record birth and death** events

MedTDA uses **cubical complex** filtrations built directly from image voxels.

**Computational Algorithm:**

Persistent homology is computed by the **standard persistence algorithm** based on boundary matrix reduction:

**Key Steps:**

1. **Build filtered complex:** Construct cubical cells from image voxels, ordered by filtration value
2. **Construct boundary matrix:** Each column represents a cell, entries encode the boundary operator
3. **Reduce matrix:** Add columns left to right until no two non-zero columns have their lowest one in the same row
4. **Extract pairings:** A non-zero column j with lowest one in row i pairs cell i (birth) with cell j (death); a cell whose column is zero and that is not paired gives an infinite bar
5. **Generate barcodes:** Convert matrix pairings to interval representation

**Complexity:** For a complex with n cells (proportional to the number of voxels):

* Time: O(n³) worst case, often much faster in practice
* Space: the boundary matrix is sparse (O(n) entries), but reduction can fill it in to O(n²) in the worst case

**Libraries:** MedTDA computes cubical persistent homology of images with
cripser (Cubical Ripser), which avoids storing the boundary matrix explicitly
and uses optimizations such as clearing. GUDHI is used for Rips complexes,
vectorization and diagram distances.

Multi-Scale Analysis
====================

Intensity Scale
---------------

Birth, death and persistence are measured in intensity units, so they
depend on how intensities are scaled. Preprocess all images the same way
(e.g. the same normalization) so values are comparable across images,
scanners and protocols.

Connection to Medical Imaging
==============================

Intensity-Based Filtrations
----------------------------

Medical images naturally define filtrations:

* **CT scans:** intensities are in Hounsfield units, so a threshold has the same physical meaning across scans
* **MRI:** intensities are not standardized across scanners, so normalize them first
* **Microscopy:** Cell/nuclear staining intensities

See Also
========

* :doc:`filtrations` - How filtrations are constructed
* :doc:`barcodes_diagrams` - Visualizing and interpreting results
* :doc:`vectorization_methods` - Converting to feature vectors
* :doc:`../user_guide/persistent_homology` - Practical usage guide
* :doc:`../api/ph_computer` - PH computation API
