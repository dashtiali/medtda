.. _references:

==========
References
==========

This page provides academic references, resources, and citations related to topological data analysis and its application to medical imaging.

.. contents:: Contents
   :local:
   :depth: 2

Persistent Homology Foundations
================================

Core Theory
-----------

.. [Edel2010] Edelsbrunner, H., & Harer, J. (2010). 
   *Computational Topology: An Introduction*. 
   American Mathematical Society.
   
   **The foundational textbook for computational topology and persistent homology.**

.. [Zomo2005] Zomorodian, A., & Carlsson, G. (2005).
   Computing persistent homology.
   *Discrete & Computational Geometry*, 33(2), 249-274.
   
   **Original paper on computing persistent homology efficiently.**

Computational Methods
---------------------

.. [Maria2014] Maria, C., Boissonnat, J. D., Glisse, M., & Yvinec, M. (2014).
   The Gudhi library: Simplicial complexes and persistent homology.
   *International Congress on Mathematical Software*, 167-174.
   
   **GUDHI library - used by MedTDA for vectorization, Rips complexes and diagram distances.**

Vectorization Methods
=====================

Surveys and Comparative Studies
--------------------------------

.. [Ali2023] Ali, D., Asaad, A., Jimenez, M. J., Nanda, V., Paluzo-Hidalgo, E., & Soriano-Trigueros, M. (2023).
   A survey of vectorization methods in topological data analysis.
   *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 45(12), 14069-14080.
   
   **Comprehensive survey and benchmark of 13 vectorization methods for persistence barcodes.**

Persistence Images
------------------

.. [Adams2017] Adams, H., Emerson, T., Kirby, M., et al. (2017).
   Persistence images: A stable vector representation of persistent homology.
   *Journal of Machine Learning Research*, 18(8), 1-35.
   
   **Original persistence images paper - key vectorization method.**


Persistence Landscapes
----------------------

.. [Bubenik2015] Bubenik, P. (2015).
   Statistical topological data analysis using persistence landscapes.
   *Journal of Machine Learning Research*, 16(1), 77-102.
   
   **Persistence landscapes for statistical analysis.**

.. [Chazal2014] Chazal, F., Fasy, B. T., Lecci, F., et al. (2014).
   Stochastic convergence of persistence landscapes and silhouettes.
   *Proceedings of the thirtieth annual symposium on Computational geometry*, 474-483.
   
   **Statistical properties of persistence landscapes.**

Other Vectorizations
--------------------

.. [Chung2022] Chung, Y. M., & Lawson, A. (2022).
   Persistence curves: A canonical framework for summarizing persistence diagrams.
   *Advances in Computational Mathematics*, 48(1), 6.
   
   **Unified framework for persistence-based vectorizations.**

.. [Reininghaus2015] Reininghaus, J., Huber, S., Bauer, U., & Kwitt, R. (2015).
   A stable multi-scale kernel for topological machine learning.
   *IEEE Conference on Computer Vision and Pattern Recognition*, 4741-4748.
   
   **Kernel methods for persistence diagrams.**

.. [Kusano2016] Kusano, G., Hiraoka, Y., & Fukumizu, K. (2016).
   Persistence weighted Gaussian kernel for topological data analysis.
   *International Conference on Machine Learning*, 2004-2013.
   
   **Weighted Gaussian kernels for persistence.**

.. [Kalisnik2019] Kališnik, S. (2019).
   Tropical coordinates on the space of persistence barcodes.
   *Foundations of Computational Mathematics*, 19(1), 101-129.
   
   **Tropical coordinates used by** ``persistence_tropical_coordinates``.

.. [Adcock2016] Adcock, A., Carlsson, E., & Carlsson, G. (2016).
   The ring of algebraic functions on persistence bar codes.
   *Homology, Homotopy and Applications*, 18(1), 381-402.
   
   **Algebraic functions on barcodes, used by** ``carlsson_coordinates``.

.. [Richardson2014] Richardson, E., & Werman, M. (2014).
   Efficient classification using the Euler characteristic.
   *Pattern Recognition Letters*, 49, 99-106.

.. [DiFabio2015] Di Fabio, B., & Ferri, M. (2015).
   Comparing persistence diagrams through complex vectors.
   *Image Analysis and Processing - ICIAP 2015*, LNCS 9279, 294-305.

.. [Carriere2015] Carrière, M., Oudot, S. Y., & Ovsjanikov, M. (2015).
   Stable topological signatures for points on 3D shapes.
   *Computer Graphics Forum*, 34(5), 1-12.

.. [Royer2021] Royer, M., Chazal, F., Levrard, C., Umeda, Y., & Ike, Y. (2021).
   ATOL: Measure vectorization for automatic topologically-oriented learning.
   *Proceedings of AISTATS 2021*, PMLR 130, 1000-1008.

.. [Perea2023] Perea, J. A., Munch, E., & Khasawneh, F. A. (2023).
   Approximating continuous functions on persistence diagrams using template functions.
   *Foundations of Computational Mathematics*, 23, 1215-1272.

.. [Tymochko2019] Tymochko, S., Munch, E., & Khasawneh, F. A. (2019).
   Adaptive partitioning for template functions on persistence diagrams.
   *18th IEEE International Conference on Machine Learning and Applications (ICMLA)*,
   1227-1234.

.. [Zielinski2021] Zieliński, B., Lipiński, M., Juda, M., Zeppelzauer, M., & Dłotko, P. (2021).
   Persistence codebooks for topological data analysis.
   *Artificial Intelligence Review*, 54, 1969-2009.

Statistical Analysis
====================

Distance and Stability
----------------------

.. [Cohen-Steiner2007] Cohen-Steiner, D., Edelsbrunner, H., & Harer, J. (2007).
   Stability of persistence diagrams.
   *Discrete & Computational Geometry*, 37(1), 103-120.
   
   **Fundamental stability theorem for persistence diagrams.**

.. [Kerber2017] Kerber, M., Morozov, D., & Nigmetov, A. (2017).
   Geometry helps to compare persistence diagrams.
   *Journal of Experimental Algorithmics*, 22, 1-20.
   
   **Efficient computation of Wasserstein distance.**

.. [Chazal2009] Chazal, F., Cohen-Steiner, D., Glisse, M., Guibas, L. J., & Oudot, S. Y. (2009).
   Proximity of persistence modules and their diagrams.
   *Proceedings of the 25th Annual Symposium on Computational Geometry*, 237-246.

.. [Lesnick2015] Lesnick, M. (2015).
   The theory of the interleaving distance on multidimensional persistence modules.
   *Foundations of Computational Mathematics*, 15(3), 613-650.

Machine Learning with TDA
==========================

Feature Learning
----------------

.. [Carriere2017] Carrière, M., Cuturi, M., & Oudot, S. (2017).
   Sliced Wasserstein kernel for persistence diagrams.
   *International Conference on Machine Learning*, 664-673.
   
   **Efficient kernels for machine learning with persistence diagrams.**

.. [Le2018] Le, T., & Yamada, M. (2018).
   Persistence Fisher kernel: a Riemannian manifold kernel for persistence diagrams.
   *Advances in Neural Information Processing Systems 31 (NeurIPS 2018)*.

Shape and Spectral Features
===========================

.. [Crawford2020] Crawford, L., Monod, A., Chen, A. X., Mukherjee, S., & Rabadán, R. (2020).
   Predicting clinical outcomes in glioblastoma: an application of topological and
   functional data analysis. *Journal of the American Statistical Association*,
   115(531), 1139-1150.

.. [Turner2014] Turner, K., Mukherjee, S., & Boyer, D. M. (2014).
   Persistent homology transform for modeling shapes and surfaces.
   *Information and Inference: A Journal of the IMA*, 3(4), 310-344.

.. [RibandoGros2024] Ribando-Gros, E., Wang, R., Chen, J., Tong, Y., & Wei, G.-W. (2024).
   Combinatorial and Hodge Laplacians: similarities and differences.
   *SIAM Review*, 66(3), 575-601.

.. [Su2024] Su, Z., Tong, Y., & Wei, G.-W. (2024).
   Persistent de Rham-Hodge Laplacians in Eulerian representation for manifold
   topological learning. *AIMS Mathematics*, 9(10), 27438-27470.

Filtrations and Point Clouds
============================

.. [Garin2019] Garin, A., & Tauzin, G. (2019).
   A topological "reading" lesson: classification of MNIST using TDA.
   *18th IEEE International Conference on Machine Learning and Applications (ICMLA)*,
   1551-1556.

.. [Ojala2002] Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002).
   Multiresolution gray-scale and rotation invariant texture classification with local
   binary patterns. *IEEE Transactions on Pattern Analysis and Machine Intelligence*,
   24(7), 971-987.

.. [Zhao2007] Zhao, G., & Pietikäinen, M. (2007).
   Dynamic texture recognition using local binary patterns with an application to facial
   expressions. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 29(6),
   915-928.

Software and Tools
==================

Core Libraries
--------------

.. [GUDHI] The GUDHI Project.
   *GUDHI User and Reference Manual*.
   GUDHI Editorial Board, 2015.
   https://gudhi.inria.fr/
   
   **Used by MedTDA for vectorization, Rips complexes and diagram distances.**

Medical Imaging Libraries
--------------------------

.. [SimpleITK] Lowekamp, B. C., Chen, D. T., Ibáñez, L., & Blezek, D. (2013).
   The design of SimpleITK.
   *Frontiers in Neuroinformatics*, 7, 45.
   
   **Image processing library for medical images.**

Online Resources
================

Tutorials and Courses
---------------------

- **Applied Algebraic Topology Research Network**
  https://www.aatrn.net/
  
- **Topology ToolKit (TTK) Tutorials**
  https://topology-tool-kit.github.io/

Datasets
--------

- **Medical Segmentation Decathlon**
  http://medicaldecathlon.com/
  
- **MICCAI Grand Challenges**
  https://grand-challenge.org/
  
- **The Cancer Imaging Archive (TCIA)**
  https://www.cancerimagingarchive.net/

Code Repositories
-----------------

- **Scikit-TDA**
  https://scikit-tda.org/
  
- **Awesome TDA** (curated list of TDA resources)
  https://github.com/FatemehTarashi/awesome-tda

Citing MedTDA
=============

If you use MedTDA in your research, please cite:

.. code-block:: bibtex

    @software{medtda2026,
      title={Med-TDA: Medical Imaging Topological Data Analysis Tool},
      author={Ali, Dashti A. and Simpson, Amber L.},
      year={2026},
      url={https://github.com/dashtiali/medtda}
    }

**Also cite the underlying methods you use:**

- **GUDHI** [Maria2014]_ for vectorization, Rips complexes and diagram distances
- **cripser** for cubical persistent homology of images
- **Persistence images** [Adams2017]_ if using that vectorization
- **Persistence landscapes** [Bubenik2015]_ if using that vectorization
- Relevant papers from medical imaging applications above

Related Projects
================

- **Giotto-TDA**: General TDA library for machine learning
- **Scikit-TDA**: Collection of TDA tools for Python
- **TTK**: Topological analysis and visualization
- **Persim**: Persistence diagram visualization
- **DREiMac**: Dimensionality reduction with Rips complexes
- **Teaspoon**: TDA for time series
- **MedPy**: Medical image processing in Python
- **ITK-SNAP**: Medical image segmentation and visualization

Contributing References
========================

If you find a relevant paper missing from this list, please:

1. Open an issue or pull request on GitHub
2. Include full citation in BibTeX format
3. Brief description of relevance
4. Category where it should be listed

See :doc:`contributing` for how to contribute.

See Also
========

- :doc:`theory/index` - Theoretical background
- :doc:`user_guide` - User guide and tutorials
- :doc:`faq` - Frequently asked questions
- :doc:`contributing` - How to contribute
