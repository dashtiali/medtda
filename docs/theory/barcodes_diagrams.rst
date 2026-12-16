.. _theory_barcodes_diagrams:

=========================
Barcodes and Diagrams
=========================

.. contents:: Contents
   :local:
   :depth: 2

Introduction
============

Persistence barcodes and diagrams are two equivalent ways to visualize and represent the output of persistent homology computation. They encode which topological features exist and how long they persist across the filtration.

Persistence Barcodes
====================

What is a Barcode?
------------------

A **persistence barcode** represents each topological feature as a horizontal bar:

* **Left endpoint:** Birth time (when feature appears)
* **Right endpoint:** Death time (when feature disappears)
* **Length:** Persistence (death - birth)

**Visual Representation:**

::

    Birth                                Death
      │────────────────────────────────────│  Feature 1 (high persistence)
            │──────────────────────│          Feature 2 (medium persistence)
                  │───│                      Feature 3 (low persistence - noise)
                    │────────────────────────│  Feature 4 (high persistence)

**Interpretation:**

* **Long bars:** Significant, stable features
* **Short bars:** Noise or insignificant features
* **Infinite bars:** Features that never die (e.g. the oldest H0 component). MedTDA caps infinite deaths at the maximum filtration value

Barcode Format in MedTDA
-------------------------

MedTDA returns barcodes as NumPy arrays:

::

    barcode = array([[birth_1, death_1],
                     [birth_2, death_2],
                     [birth_3, death_3],
                     ...])

**Shape:** (n_features, 2)

**Example:**

::

    from medtda import BarcodeExtractor
    
    extractor = BarcodeExtractor()
    barcodes = extractor.execute(image)
    
    h1_barcode = barcodes['H1']
    print(h1_barcode)
    # [[0.12, 0.45],   # Feature 1: persistence = 0.33
    #  [0.23, 0.89],   # Feature 2: persistence = 0.66
    #  [0.67, 0.71]]   # Feature 3: persistence = 0.04 (noise?)

Computing Persistence
---------------------

::

    import numpy as np
    
    persistence = barcode[:, 1] - barcode[:, 0]
    
    # Filter by persistence threshold
    threshold = 0.1
    significant_features = barcode[persistence > threshold]
    
    print(f"Total features: {len(barcode)}")
    print(f"Significant features: {len(significant_features)}")
    print(f"Mean persistence: {persistence.mean():.3f}")
    print(f"Max persistence: {persistence.max():.3f}")

Multiple Dimensions
-------------------

Each homology dimension has its own barcode:

::

    barcodes = extractor.execute(image_3d)
    
    h0_barcode = barcodes['H0']  # Connected components
    h1_barcode = barcodes['H1']  # Loops/tunnels
    h2_barcode = barcodes['H2']  # Voids/cavities
    
    for dim, barcode in barcodes.items():
        persistence = barcode[:, 1] - barcode[:, 0]
        print(f"{dim}: {len(barcode)} features, "
              f"max persistence = {persistence.max():.3f}")

Persistence Diagrams
====================

What is a Persistence Diagram?
-------------------------------

A **persistence diagram** is a scatter plot where each point represents a feature:

* **X-coordinate:** Birth time
* **Y-coordinate:** Death time
* **Vertical distance to the diagonal:** Persistence

**Key Properties:**

* All points lie above the diagonal (y > x; MedTDA drops zero-length bars)
* Vertical distance to the diagonal = persistence
* Points near diagonal = low persistence (noise)
* Points far from diagonal = high persistence (signal)

**Diagonal:** The line y = x where birth = death (zero persistence)

Visualizing Barcodes and Diagrams
==================================

Using MedTDA Plotting
----------------------

MedTDA provides built-in visualization in ``medtda.plotting``:

::

    import matplotlib.pyplot as plt
    from medtda.plotting import plot_barcode

    barcodes = extractor.execute(image)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for dim in [0, 1, 2]:
        plot_barcode(barcodes[f'H{dim}'], ax=axes[dim], title=f'H{dim} Barcode')

    plt.tight_layout()
    plt.show()

Interpretation Guide
====================

Reading Barcodes
----------------

**Pattern Recognition:**

1. **One very long bar (H0):**
   
   * Normal - represents entire connected image
   * Never dies (death capped at the maximum filtration value in MedTDA)

2. **Many short bars:**
   
   * Likely noise
   * Consider higher persistence threshold

3. **Few long bars:**
   
   * Significant structures
   * Most informative features

4. **Hierarchical structure:**
   
   * Long bars = Global structure
   * Medium bars = Secondary features
   * Short bars = Fine details

**Example Interpretation:**

::

    H1 Barcode Analysis:
    
    Bar 1: [0.10, 0.95] - persistence = 0.85 (major loop structure)
    Bar 2: [0.20, 0.75] - persistence = 0.55 (secondary loop)
    Bar 3: [0.45, 0.50] - persistence = 0.05 (noise)
    Bar 4: [0.60, 0.62] - persistence = 0.02 (noise)

Reading Persistence Diagrams
-----------------------------

**Spatial Patterns:**

1. **Vertical line of points:**
   
   * Features born at same time
   * Dying at different times

2. **Horizontal line of points:**
   
   * Features dying at same time
   * Born at different times

3. **Cluster near diagonal:**
   
   * Noise region
   * Low-persistence features

4. **Isolated points far from diagonal:**
   
   * Significant unique features
   * High persistence

Medical Image Examples
=======================

Example 1: Tumor Microenvironment
----------------------------------

::

    from medtda import BarcodeExtractor
    import numpy as np
    
    extractor = BarcodeExtractor(
        filtration_type='sublevel',
        max_dimension=1
    )
    
    barcodes = extractor.execute(tumor_histology_image)
    
    # H0: Individual cells/nuclei
    h0 = barcodes['H0']
    h0_persistence = h0[:, 1] - h0[:, 0]
    
    # Count significant dark blobs (persistence > 0.1)
    num_cells = np.sum(h0_persistence > 0.1)
    mean_cell_contrast = h0_persistence[h0_persistence > 0.1].mean()
    
    # H1: Glandular structures (loops)
    h1 = barcodes['H1']
    h1_persistence = h1[:, 1] - h1[:, 0]
    num_glands = np.sum(h1_persistence > 0.15)
    
    print(f"Cells detected: {num_cells}")
    print(f"Average cell contrast (persistence): {mean_cell_contrast:.3f}")
    print(f"Glandular structures: {num_glands}")

**Barcode interpretation:**

* Long H0 bars = Dark nuclei with high contrast to their surroundings
* Short H0 bars = Faint blobs or noise
* H1 bars = Glandular loops

Example 2: Brain Vessel Networks
---------------------------------

::

    extractor = BarcodeExtractor(
        filtration_type='superlevel',
        max_dimension=1
    )
    
    barcodes = extractor.execute(angiogram)
    
    # H1 features represent vessel loops
    h1 = barcodes['H1']
    h1_persistence = h1[:, 1] - h1[:, 0]
    
    # Group loops by contrast (persistence), not by their size in pixels
    low_contrast = np.sum((h1_persistence > 0.05) & (h1_persistence < 0.30))
    high_contrast = np.sum(h1_persistence >= 0.30)
    
    print(f"Low-contrast loops: {low_contrast}")
    print(f"High-contrast loops: {high_contrast}")

**Diagram interpretation:**

* Points far from diagonal = loops whose vessels are much brighter than the region they enclose
* Points near diagonal = faint loops or noise
* Persistence measures intensity contrast, not the spatial size of a loop

Example 3: Lung CT Analysis
----------------------------

::

    # Superlevel: dark (air) regions enclosed by brighter tissue form H2 voids
    extractor = BarcodeExtractor(
        filtration_type='superlevel',
        max_dimension=2
    )
    
    barcodes = extractor.execute(lung_ct)
    
    # H2 features represent enclosed air-filled cavities
    h2 = barcodes['H2']
    h2_persistence = h2[:, 1] - h2[:, 0]
    
    # Detect cysts or emphysema
    significant_voids = h2[h2_persistence > 0.2]
    
    print(f"Air-filled cavities detected: {len(significant_voids)}")
    print(f"Largest cavity persistence: {h2_persistence.max():.3f}")
    
    # Track birth times (characteristic intensities)
    birth_times = significant_voids[:, 0]
    print(f"Cavity formation range: [{birth_times.min():.3f}, {birth_times.max():.3f}]")

**3D barcode interpretation:**

* H2 bars → Enclosed air pockets
* Bar length → Intensity contrast between cavity and wall
* Birth and death → Wall and cavity intensities (negated in superlevel)

Noise Filtering
===============

Besides a fixed threshold (see *Computing Persistence* above), the threshold
can be set from the persistence distribution, or only the top-k bars kept:

::

    import numpy as np

    persistence = barcode[:, 1] - barcode[:, 0]

    threshold = np.percentile(persistence, 75)        # or mean + std
    significant = barcode[persistence > threshold]

    top_k = barcode[np.argsort(persistence)[-10:]]    # 10 longest bars

For summary statistics of a barcode (counts, mean/max persistence, entropy,
...), use the ``PersStats`` vectorizer (:doc:`vectorization_methods`).

Mathematical Foundations
========================

The following mathematical formulations provide the theoretical underpinnings of persistence barcodes and diagrams. For comprehensive treatment and proofs, see [Ali2023]_ and the classical references [Edel2010]_, [Zomo2005]_.

Persistence Modules
-------------------

Persistent homology is fundamentally built on **persistence modules** - algebraic structures that encode how topology evolves across a filtration.

**Definition:** A persistence module (V, a) consists of:

* A sequence of vector spaces :math:`V = \{V_i \mid 0 \leq i \leq n\}`
* Linear maps :math:`a = \{a_i : V_{i-1} \to V_i \mid 1 \leq i \leq n\}` connecting them sequentially

This can be visualized as:

.. math::

   V_0 \xrightarrow{a_1} V_1 \xrightarrow{a_2} \cdots \xrightarrow{a_n} V_n

For real-indexed filtrations, the indices become real numbers instead of integers.

Structure Theorem
-----------------

The **fundamental structure theorem** for persistence modules states that every persistence module decomposes uniquely into simple building blocks.

**Interval Modules:** For each pair of indices :math:`p \leq q`, define the interval module :math:`I^{[p,q]}` where:

* :math:`\text{dim}(I^{[p,q]}_i) = 1` if :math:`p \leq i \leq q`, and 0 otherwise
* The connecting maps are identity when both spaces are 1-dimensional

**Decomposition Theorem:** Every persistence module (V, a) of finite-dimensional vector spaces
decomposes, uniquely up to isomorphism and the order of the summands, as:

.. math::

   (V,a) \simeq \bigoplus_{[p,q] \in \text{Barc}(V,a)} \left(I^{[p,q]}\right)^{\mu_{p,q}}

where:

* Barc(V,a) is a multiset of intervals (the **barcode**)
* :math:`\mu_{p,q}` is the multiplicity (how many copies of interval [p,q])

**Significance:** This means the complex algebraic object (V,a) can be completely recovered from the purely combinatorial data of the barcode. The barcode is both a complete invariant and a practical representation.

Stability Theorem
-----------------

The **stability theorem** [Cohen-Steiner2007]_ guarantees that barcodes are robust to noise.

**Interleaving Distance:** On persistence modules, there is a metric called the interleaving distance that measures how different two modules are.

**Bottleneck Distance:** On barcodes, the bottleneck distance :math:`d_B(B_1, B_2)` between two barcodes is:

.. math::

   d_B(B_1, B_2) = \inf_{\gamma} \sup_{p \in B_1} \|p - \gamma(p)\|_\infty

where:

* γ ranges over all bijections between :math:`B_1 \cup \Delta` and :math:`B_2 \cup \Delta`,
  where the diagonal :math:`\Delta` is added with infinite multiplicity
* So points can be matched to the diagonal (representing 0-persistence)
* :math:`\|\cdot\|_\infty` is the maximum of the absolute differences in coordinates for matched points

**Stability Theorem:** For two functions :math:`f, g` on the same finite complex (for example
two images of the same size) and each dimension k [Cohen-Steiner2007]_:

.. math::

   d_B(\text{Barc}_k(f), \text{Barc}_k(g)) \leq \|f - g\|_\infty

More generally, the barcode map is an isometry,
:math:`d_B(\text{Barc}(V_1), \text{Barc}(V_2)) = d_I(V_1, V_2)`, where :math:`d_I` is the
interleaving distance on persistence modules ([Chazal2009]_ for :math:`\leq`,
[Lesnick2015]_ for :math:`\geq`).

**Practical Implication:** If :math:`\|f - g\|_\infty \leq \varepsilon`, every bar with
persistence above :math:`2\varepsilon` has a partner whose endpoints differ by at most
:math:`\varepsilon`; only bars with persistence at most :math:`2\varepsilon` can appear or vanish.

Barcode Metrics
---------------

Several metrics can be defined between persistence barcodes:

**1. Bottleneck Distance:**

The bottleneck distance finds the optimal matching between features that minimizes the maximum distance any feature must move:

* **Advantages:** Stable (satisfies the stability theorem)
* **Disadvantages:** Only considers the worst-matched pair, ignores most features
* **Use case:** Theoretical guarantees, robust comparison

**2. Wasserstein Distance (d_p):**

Generalizes bottleneck distance by considering all matched pairs:

.. math::

   d_p(B_1, B_2) = \left(\inf_{\gamma} \sum_{x \in B_1} \|x - \gamma(x)\|_\infty^p\right)^{1/p}

where :math:`p \geq 1` is a parameter. MedTDA computes it with the Hera algorithm [Kerber2017]_ in GUDHI [GUDHI]_.

* **p = 1:** Emphasizes total displacement
* **p = 2:** Quadratic penalty (commonly used)
* **p → ∞:** Recovers bottleneck distance

**Advantages:** Considers all matched points, not only the worst one

**Disadvantages:** For small p, many low-persistence points add up, so it is more sensitive to noise than the bottleneck distance

**3. Sliced Wasserstein Distance:**

Projects the diagrams onto lines through the origin and averages the 1D Wasserstein
distances of the projections [Carriere2017]_. It is bounded above and below by multiples of
the 1-Wasserstein distance (the lower bound depends on the number of points) and is much
faster to compute. MedTDA approximates the average with ``n_directions`` directions.

Kernels
-------

A kernel :math:`k(B_1, B_2)` is a similarity between barcodes that behaves like an inner
product, so kernel methods such as support vector machines can use barcodes directly,
without vectorization. MedTDA provides:

* **Sliced Wasserstein kernel:** :math:`\exp(-SW(B_1, B_2) / 2\sigma^2)` [Carriere2017]_
* **Persistence weighted Gaussian kernel** [Kusano2016]_
* **Persistence scale-space kernel:** heat diffusion of the diagram points, with the
  diagonal as a cold boundary [Reininghaus2015]_
* **Persistence Fisher kernel:** Fisher information distance between smoothed diagrams
  [Le2018]_

See Also
========

* :doc:`persistent_homology` - Computing persistent homology
* :doc:`filtrations` - Building filtrations from images
* :doc:`vectorization_methods` - Converting barcodes to feature vectors
* :doc:`../user_guide/persistent_homology` - PH user guide
