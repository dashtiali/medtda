.. _theory:

==========
TDA Theory
==========

This section provides background on Topological Data Analysis (TDA) concepts used in MedTDA.

.. note::
   This section provides conceptual overviews and intuitive explanations.
   For rigorous mathematical treatment, see the :doc:`../references` page.

.. contents:: Contents
   :local:
   :depth: 2

Overview
========

**Topological Data Analysis (TDA)** is a field of mathematics that studies the shape and structure of data using techniques from algebraic topology. TDA provides tools to:

* Quantify global structure and connectivity
* Identify holes, voids, and higher-dimensional features
* Capture multi-scale geometric and topological properties
* Provide descriptors that are stable under small perturbations

Why TDA for Medical Images?
============================

Medical images contain rich structural information that traditional methods may miss. TDA excels at:

Capturing Complex Anatomy
--------------------------

Medical structures often have intricate topological features:

* **Blood vessels:** Networks with loops and branching
* **Organs:** Cavities and internal voids
* **Tumors:** Irregular boundaries and internal structure
* **Tissue:** Porous structures and connectivity patterns

Traditional image analysis focuses on intensity values or local features, while TDA captures global topological properties.

Robustness to Noise
--------------------

TDA methods are inherently robust:

* Persistence distinguishes signal from noise
* Short-lived features (low persistence) are likely noise
* Long-lived features (high persistence) represent stable structure

Core Concepts
=============

The TDA pipeline in MedTDA follows these steps:

1. **Filtration Construction**
   
   Build a sequence of topological spaces from image intensities.
   
   See: :doc:`filtrations`

2. **Persistent Homology Computation**
   
   Track topological features (connected components, loops, voids) across the filtration.
   
   See: :doc:`persistent_homology`

3. **Barcode/Diagram Generation**
   
   Represent persistent features as barcodes or diagrams.
   
   See: :doc:`barcodes_diagrams`

4. **Vectorization**
   
   Convert variable-length barcodes to fixed-length feature vectors for machine learning.
   
   See: :doc:`vectorization_methods`

Topological Features in Medical Images
=======================================

* **H0 — connected components:** separate lesions, nuclei or tissue regions
* **H1 — loops and tunnels:** vessel loops, glands, airways
* **H2 — enclosed voids (3D only):** cysts, hollow organs, necrotic cores

See :doc:`persistent_homology` for how each is born and dies.

Key Concepts Summary
====================

.. glossary::

   Filtration
      A nested sequence of topological spaces built from the image.
      
   Persistent Homology
      Tracking topological features across filtration scales.
      
   Birth Time
      Filtration value when a feature first appears.
      
   Death Time
      Filtration value when a feature disappears.
      
   Persistence
      Lifespan of a feature: death - birth.
      
   Barcode
      Visual representation of features as horizontal bars.
      
   Persistence Diagram
      Scatter plot of (birth, death) pairs.
      
   Betti Numbers
      Count of features at each dimension (β₀, β₁, β₂).

Theory Sections
===============

.. toctree::
   :maxdepth: 2

   persistent_homology
   filtrations
   barcodes_diagrams
   vectorization_methods
   shape_spectral

Further Reading
===============

Recommended Resources
---------------------

**Books:**

* Edelsbrunner & Harer - *Computational Topology: An Introduction*
* Oudot - *Persistence Theory: From Quiver Representations to Data Analysis*
* Ghrist - *Elementary Applied Topology*

**Survey Papers:**

* Carlsson - *Topology and Data* (2009)
* Edelsbrunner & Morozov - *Persistent Homology: Theory and Practice* (2012)
* Wasserman - *Topological Data Analysis* (2018)
* Ali et al. - *A Survey of Vectorization Methods in Topological Data Analysis* (2023)

**Software:**

* Kaji, Sudo & Ahara - *Cubical Ripser: Software for Computing Persistent Homology of Image and Volume Data* (2020)

**Medical Imaging Applications:**

* Qaiser et al. - *Fast and Accurate Tumor Segmentation of Histology Images Using Persistent Homology and Deep Convolutional Features* (2019)

See Also
========

* :doc:`../quickstart` - Get started quickly
* :doc:`../user_guide/persistent_homology` - User guide on PH computation
* :doc:`../user_guide/vectorization` - Vectorization methods guide
* :doc:`../api/ph_computer` - PH computation API
* :doc:`../api/vectorizers` - Vectorization API
