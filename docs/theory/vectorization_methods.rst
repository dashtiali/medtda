.. _theory_vectorization:

======================
Vectorization Methods
======================

.. contents:: Contents
   :local:
   :depth: 2

Introduction
============

**Why Vectorization?**

Persistence barcodes are variable-length representations - different images produce different numbers of topological features. However, most machine learning algorithms require **fixed-length feature vectors**.

**Vectorization** converts variable-length barcodes into fixed-length vectors suitable for:

* Classification
* Regression
* Clustering
* Statistical analysis

.. note::
   The mathematical definitions and theoretical foundations presented in this section are based on the comprehensive survey by Ali et al. [Ali2023]_, which provides detailed comparisons and benchmarks of vectorization methods for persistent homology barcodes.

The Challenge
-------------

Given a barcode with n features:

::

    barcode = [[b₁, d₁],
               [b₂, d₂],
               ...,
               [bₙ, dₙ]]

We need a function that produces a fixed-length vector regardless of n:

::

    vectorize: ℝⁿˣ² → ℝᵐ

where m is fixed.

Vectorization Strategies
========================

Sections 1-8 describe the summaries in detail; sections 9-14 give short descriptions of the other methods, with references. Parameters and output lengths of all 20 methods are listed in :doc:`../api/vectorizers`.

1. Persistence Statistics
--------------------------

**Idea:** Compute statistical summaries of persistence values.

**Output Size:** 38 features

**Mathematical Definition:**

For a barcode B with intervals [p, q] and multiplicity function :math:`\mu:B \to \mathbb{Z}_+`, the persistence statistics vector consists of:

**Statistical measures of:**

1. **Birth times (p):** mean, std, median, IQR, range, percentiles (10th, 25th, 75th, 90th)
2. **Death times (q):** mean, std, median, IQR, range, percentiles (10th, 25th, 75th, 90th)
3. **Midpoints ((p+q)/2):** mean, std, median, IQR, range, percentiles (10th, 25th, 75th, 90th)
4. **Lifespans (q-p):** mean, std, median, IQR, range, percentiles (10th, 25th, 75th, 90th)
5. **Count:** Total number of features
6. **Entropy:** Information-theoretic measure defined as:

.. math::

   E_\mu = -\sum_{[p,q] \in B} \mu_{p,q} \cdot \left(\frac{q-p}{L_\mu}\right) \cdot \log\left(\frac{q-p}{L_\mu}\right)

where :math:`L_\mu` is the weighted sum of all persistence values:

.. math::

   L_\mu = \sum_{[p,q] \in B} \mu_{p,q} \cdot (q-p)

**Example:**

::

    from medtda.vectorizers import persistence_stats
    
    stats = persistence_stats(barcode)
    # Returns a dict of 38 named features, e.g. stats['lifespans_mean']

2. Betti Curves
---------------

**Idea:** Count features alive at each filtration value.

**Output Size:** Configurable (default: 100)

**Mathematical Definition:**

The Betti curve :math:`\beta_\mu : \mathbb{R} \to \mathbb{R}` for a barcode with multiplicity function :math:`\mu:B \to \mathbb{Z}_+` is defined as:

.. math::

   \beta_\mu(t) = \sum_{[p,q] \in B} \mathbb{1}_{p \leq t < q} \cdot \mu_{p,q}

where :math:`\mathbb{1}` is the indicator function that equals 1 when the condition is true and 0 otherwise.

**Interpretation:** At each filtration value t, the Betti curve counts how many features are "alive" - i.e., features that have already been born (p ≤ t) but not yet died (t < q).

**Vectorization:** The curve is sampled at regular intervals :math:`t_1, t_2, \ldots, t_m` to produce a fixed-length feature vector of dimension m.

**Example:**

::

    from medtda.vectorizers import betti_curve
    
    curve = betti_curve(barcode, resolution=100)
    # Returns array of length 100

3. Persistence Images
----------------------

**Idea:** Smooth the (birth, persistence) points with Gaussians and sample on a grid.

**Output Size:** resolution² (default: 20² = 400)

**Mathematical Definition:**

Persistence images transform each barcode interval [p,q] into the birth-persistence coordinate (p, q-p), then create a smoothed 2D representation.

**Persistence Surface:** Given a weighting function :math:`f:\mathbb{R}^2 \to \mathbb{R}_{\geq 0}` and probability distributions :math:`\psi_{p,q}` (typically Gaussian) centered at each (p, q-p), the persistence surface is:

.. math::

   \rho^\mu_{f,\Psi}(x,y) = \sum_{[p,q] \in B} \mu_{p,q} \cdot f(p,q-p) \cdot \psi_{p,q}(x,y)

**Typical choices:**

* Weighting: :math:`f(x,y) = y/\lambda_{\text{max}}` for :math:`0 < y < \lambda_{\text{max}}` (longer persistence → higher weight), where :math:`\lambda_{\text{max}}` is the maximum persistence. MedTDA's ``persistence_image`` uses the constant weight :math:`f = 1`.
* Gaussian kernel: :math:`\psi_{p,q}(x,y) = \frac{1}{2\pi\sigma^2} \exp\left(-\frac{(x-p)^2 + (y-(q-p))^2}{2\sigma^2}\right)`, with :math:`\sigma` = ``bandwidth``

**Vectorization:** The surface is discretized on a regular grid and flattened into a 1D vector. For a resolution of :math:`m \times m`, this produces a feature vector of dimension :math:`m^2`.

**Example:**

::

    from medtda.vectorizers import persistence_image
    
    pi = persistence_image(barcode, bandwidth=0.2, resolution=20)
    # Returns a flattened array of length 400 (20×20)

4. Persistence Landscapes
--------------------------

**Idea:** Functional representation using piecewise linear functions.

**Output Size:** num_landscapes × resolution (default: 5 × 100 = 500)

**Mathematical Definition:**

Persistence landscapes define a sequence of continuous functions. For each interval [p,q], define a "tent" function:

.. math::

   \Delta([p,q], t) = \max(\min(t-p, q-t), 0)

This creates a triangular function that:

* Equals 0 for t < p or t > q
* Increases linearly from p to (p+q)/2
* Decreases linearly from (p+q)/2 to q
* Has maximum value (q-p)/2 at the midpoint

The **k-th landscape function** :math:`\Lambda^k_\mu : \mathbb{R} \to \mathbb{R}` is defined by taking, at each point t, the k-th largest value among all tent functions, where an interval of multiplicity :math:`\mu_{p,q}` contributes :math:`\mu_{p,q}` copies of its tent:

.. math::

   \Lambda^k_\mu(t) = k\text{-th largest value of } \Delta([p,q],t),\ [p,q] \in B \text{ (with multiplicity)}

**Alternative definition:** 

.. math::

   \Lambda^k_\mu(t) = \sup\left\{s \geq 0 : \left(\sum_{[p,q] \in B} \mathbb{1}_{[t-s,t+s] \subset [p,q]} \cdot \mu_{p,q}\right) \geq k\right\}

**Stability:** :math:`\|\Lambda^k(B_1) - \Lambda^k(B_2)\|_\infty \leq d_B(B_1, B_2)` for every k [Bubenik2015]_.

**Example:**

::

    from medtda.vectorizers import persistence_landscape
    
    landscape = persistence_landscape(barcode, resolution=100, num_landscapes=5)
    # Returns a flattened array of length 500 (5 landscapes × 100 points)

5. Persistence Silhouettes
---------------------------

**Idea:** Weighted average of the tent functions of all bars.

**Output Size:** Configurable (default: 100)

**Mathematical Definition:**

The persistence silhouette [Chazal2014]_ is a weighted average of landscape-like functions. Given a weight function :math:`w:B \to \mathbb{R}_+` (typically :math:`w_{p,q} = (q-p)^\alpha` for some :math:`\alpha \geq 0`), the silhouette is:

.. math::

   \phi^w_\mu(t) = \frac{\sum_{[p,q] \in B} w_{p,q} \cdot \mu_{p,q} \cdot \Delta([p,q],t)}{\sum_{[p,q] \in B} w_{p,q} \cdot \mu_{p,q}}

where :math:`\Delta([p,q],t) = \max(\min(t-p, q-t), 0)` is the tent function.

**Weighting choices:**

* :math:`\alpha = 0`: All features weighted equally
* :math:`\alpha = 1`: Features weighted by persistence (longer bars → more influence)
* :math:`\alpha = 2`: Quadratic weighting emphasizes long-lived features

In MedTDA, :math:`\alpha` is the ``weight`` parameter (default 1).

**Example:**

::

    from medtda.vectorizers import persistence_silhouette
    
    silhouette = persistence_silhouette(barcode, resolution=100)
    # Returns array of length 100

6. Entropy Summary
-------------------

**Idea:** Information-theoretic features from persistence distribution.

**Output Size:** Configurable (default: 100)

**Mathematical Definition:**

The entropy summary function represents the contribution to total entropy at each filtration value. Let :math:`L_\mu` be the total weighted persistence:

.. math::

   L_\mu = \sum_{[p,q] \in B} \mu_{p,q} \cdot (q-p)

The entropy summary function :math:`S_\mu : \mathbb{R} \to \mathbb{R}` is:

.. math::

   S_\mu(t) = -\sum_{[p,q] \in B} \mathbb{1}_{p \leq t < q} \cdot \mu_{p,q} \cdot \left(\frac{q-p}{L_\mu}\right) \cdot \log\left(\frac{q-p}{L_\mu}\right)

where :math:`\mathbb{1}_{p \leq t < q}` is the indicator function (equals 1 if feature is alive at time t).

**Interpretation:**

* Piecewise constant function
* At each t, sums entropy contributions from all alive features
* Normalized by total weighted persistence :math:`L_\mu`
* Also called the "life entropy curve" in literature

**Example:**

::

    from medtda.vectorizers import entropy_summary
    
    entropy = entropy_summary(barcode, resolution=100)
    # Returns array of length 100

7. Persistence Lifespan
------------------------

**Idea:** Total lifespan of the features alive at each filtration value.

**Mathematical Definition:**

The lifespan curve (Chung & Lawson [Chung2022]_) is

.. math::

   L(t) = \sum_{[p,q] \in B} \mathbb{1}_{p \leq t < q} \cdot \mu_{p,q} \cdot (q-p)

**Vectorization:** The curve is sampled at regular intervals.

**Output Size:** Configurable (default: 100)

**Example:**

::

    from medtda.vectorizers import persistence_lifespan
    
    lifespan = persistence_lifespan(barcode, resolution=100)
    # Returns array of length 100

8. Tropical Coordinates
------------------------

**Idea:** Fixed-size encoding using symmetric tropical polynomial invariants of the barcode.

**Output Size:** 7 features (fixed, independent of barcode size)

**Mathematical Definition:**

Tropical coordinates (Kališnik [Kalisnik2019]_) use **tropical algebra**, where standard operations (+, ×) are replaced by (max, +).

Given a barcode B with intervals sorted by lifespan :math:`\lambda_i = q_i - p_i` in descending order (so :math:`\lambda_1 \geq \lambda_2 \geq \cdots \geq \lambda_n`):

**The 7 tropical coordinate features** are:

1. Largest lifespan: :math:`F_1 = \lambda_1`

2. Sum of two largest: :math:`F_2 = \lambda_1 + \lambda_2`

3. Sum of three largest: :math:`F_3 = \lambda_1 + \lambda_2 + \lambda_3`

4. Sum of four largest: :math:`F_4 = \lambda_1 + \lambda_2 + \lambda_3 + \lambda_4`

5. Total lifespan sum: :math:`F_5 = \sum_i \lambda_i`

6. Birth-weighted sum: :math:`F_6 = \sum_i \min(r\lambda_i, p_i)`

7. Complementary spread: :math:`F_7 = \sum_i \left(M - \min(r\lambda_i, p_i) - \lambda_i\right)`

where :math:`r` is a scalar parameter (default 28) and :math:`M = \max_i \left(\min(r\lambda_i, p_i) + \lambda_i\right)`.

Features F1–F4 are set to 0 when fewer bars are available than required (e.g. F4 = 0 if fewer than 4 bars exist).

**Stability:** F1–F4 change by at most a constant multiple of the bottleneck distance (each
lifespan moves by at most twice that distance). The sums F5–F7 are not bottleneck-stable,
since many short bars can add up.

**Example:**

::

    from medtda.vectorizers import persistence_tropical_coordinates

    coords = persistence_tropical_coordinates(barcode, r=28)
    # Returns array of length 7

9. Persistence Curves
---------------------

**Idea:** A general curve :math:`P(t) = \sum_{b \le t < d} \psi(b, d)` over the bars
alive at :math:`t`, where the choice of :math:`\psi` gives Betti curves, lifespan curves
and other summaries [Chung2022]_. With a width :math:`\sigma`, the hard window is replaced
by a Gaussian one, so the curve is smooth.

10. Euler Characteristic Curve
------------------------------

**Idea:** The alternating sum of the Betti curves of all dimensions,
:math:`\chi(t) = \sum_k (-1)^k \beta_k(t)` [Richardson2014]_. Unlike the other methods, it
combines all homology dimensions into one curve. It can also be computed from the image
without persistent homology (see :doc:`shape_spectral`).

11. Algebraic Coordinates
-------------------------

Fixed-size vectors of polynomials in the birth and death values:

* **Carlsson coordinates:** five polynomial invariants of births, deaths and lifespans
  [Adcock2016]_.
* **Complex polynomial:** the diagram points, seen as complex numbers, are the roots of a
  polynomial whose coefficients form the vector [DiFabio2015]_.
* **Topological vector:** the largest values of
  :math:`\min(\|x - y\|_\infty, d(x, \Delta), d(y, \Delta))` over pairs of points
  :math:`x, y`, where :math:`d(\cdot, \Delta)` is the distance to the diagonal
  [Carriere2015]_.

12. ATOL
--------

**Idea:** Cluster the points of all training diagrams (k-means); each cluster centre gives
one feature, a sum of decreasing functions of the distances from the diagram points to the
centre [Royer2021]_. The centres are learned, so the method needs fitting.

13. Template Functions
----------------------

**Idea:** Evaluate a set of functions ("templates") on the diagram in birth-lifespan
coordinates and sum them over the points [Perea2023]_. ``template_function`` uses tent
functions on a regular grid that covers the training diagrams; ``adaptive_template`` learns
elliptical templates where the training points are dense, with a Gaussian mixture model
[Tymochko2019]_.

14. Persistence Codebooks
-------------------------

**Idea:** As in bag-of-words models for text and images, the points of the training
diagrams are clustered into a codebook, and each diagram is described by its points
relative to the codewords [Zielinski2021]_:

* **PBoW:** the number of points assigned to each k-means codeword.
* **sPBoW (stable):** soft assignment to the components of a Gaussian mixture model,
  which makes the vector stable to small changes in the diagram.
* **PVLAD / sPVLAD:** the sum of differences between the points and their codewords,
  with k-means or a Gaussian mixture model.

See Also
========

* :doc:`persistent_homology` - Computing barcodes
* :doc:`barcodes_diagrams` - Understanding barcodes
* :doc:`../user_guide/vectorization` - Vectorization user guide
* :doc:`../api/vectorizers` - Vectorization API reference
