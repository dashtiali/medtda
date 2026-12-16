.. _tutorial_notebook:

=======================
Interactive Tutorial
=======================

This page provides an interactive Jupyter notebook tutorial for learning MedTDA.

.. contents:: Contents
   :local:
   :depth: 2

Overview
========

The interactive tutorial notebook provides a hands-on introduction to MedTDA with real examples, visualizations, and explanations. It covers:

* Loading 3D (NIfTI) and 2D (JPEG/PNG) medical images
* Preprocessing: resampling, CT windowing, normalization, ROI cropping
* Computing persistence diagrams with ``BarcodeExtractor``
* Visualizing barcodes, persistence diagrams, Betti curves, landscapes, and more
* Comparing sublevel vs superlevel filtrations
* Feature extraction with ``FeatureExtractor`` and all vectorization methods
* Filtrations beyond intensity, LBP point clouds, colour images, the Euler characteristic
  transform and spectral features
* Fitting on training data, scikit-learn pipelines, diagram kernels and the command line

Tutorial Notebook
=================

The complete tutorial is available as a Jupyter notebook in the ``tutorials/`` directory of the repository.

**Location**: ``tutorials/medtda_tutorial.ipynb``

**Repository**: `MedTDA on GitHub <https://github.com/dashtiali/medtda>`_

Running the Tutorial
====================

Local Installation
------------------

1. **Clone the repository:**

   .. code-block:: bash

       git clone https://github.com/dashtiali/medtda.git
       cd medtda

2. **Install dependencies:**

   .. code-block:: bash

       pip install -e .
       pip install jupyter

3. **Launch Jupyter:**

   .. code-block:: bash

       jupyter notebook tutorials/medtda_tutorial.ipynb

Google Colab
------------

Run the tutorial in Google Colab without local installation:

.. raw:: html

   <a href="https://colab.research.google.com/github/dashtiali/medtda/blob/main/tutorials/medtda_tutorial.ipynb" target="_blank">
       <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/>
   </a>

Binder
------

Run interactively in your browser using Binder:

.. raw:: html

   <a href="https://mybinder.org/v2/gh/dashtiali/medtda/main?filepath=tutorials%2Fmedtda_tutorial.ipynb" target="_blank">
       <img src="https://mybinder.org/badge_logo.svg" alt="Launch Binder"/>
   </a>

Tutorial Contents
=================

**Part 1 - 3D medical images (NIfTI)**

* Loading and visualizing an image and its mask
* Preprocessing: resampling, CT windowing, normalization methods, ROI cropping
* Barcodes with ``BarcodeExtractor`` and their visualizations (diagrams, barcodes, Betti
  curves, landscapes, silhouettes, ...)
* Sublevel and superlevel filtrations
* Feature extraction with ``FeatureExtractor``
* Shape of the ROI: Euler characteristic transform

**Part 2 - 2D images (JPEG/PNG)**

* Loading, barcodes, visualizations and feature extraction
* Sublevel and superlevel filtrations
* Filtrations beyond intensity (distance, gradient, ...)
* More vectorization methods
* Spectral (BIG-Laplacian) features
* LBP point clouds and Vietoris-Rips complexes
* Colour images

**Part 3 - Datasets and machine learning**

* Fitting ranges and models on the training images
* Scikit-learn pipelines with ``BarcodeVectorizer``
* Diagram distances and kernels
* The command line

Sample Data
===========

The notebook is designed to work with your own data. Update the ``image_path`` and ``mask_path`` variables in the relevant cells to point to your files.

**3D section** — expects NIfTI or other volumetric formats (``.nii``, ``.nii.gz``, ``.mha``, ``.mhd``, ``.nrrd``, DICOM).

**2D section** — expects a 2D image format (``.jpg``, ``.png``, ``.tiff``, ``.bmp``, ``.pgm``). Masks are optional.

The notebook reads ``data/3d/scan.nii.gz``, ``data/3d/mask.nii.gz``, ``data/2d/image.jpg`` and
``data/2d/image_hed.png``
(see ``data/README.md`` for the sources of the sample files).

Getting Help
============

If you encounter issues with the tutorial:

1. **Check the FAQ**: :doc:`../faq`
2. **Search GitHub Issues**: `MedTDA Issues <https://github.com/dashtiali/medtda/issues>`_
3. **Ask a question**: `Open a new issue <https://github.com/dashtiali/medtda/issues/new>`_

Contributing
============

Found a bug in the tutorial or have a suggestion? Please:

* Open an issue: `Report a bug <https://github.com/dashtiali/medtda/issues/new>`_
* Submit a pull request: :doc:`../contributing`
* Share your notebook: We'd love to feature community tutorials!

Citation
========

If you use this tutorial in your research or teaching, please cite MedTDA:

.. code-block:: text

    @software{medtda2026,
      title={Med-TDA: Medical Imaging Topological Data Analysis Tool},
      author={Ali, Dashti A. and Simpson, Amber L.},
      year={2026},
      url={https://github.com/dashtiali/medtda}
    }

See Also
========

* :doc:`../user_guide` - Comprehensive user guide
* :doc:`../examples/index` - More examples
* :doc:`../api/index` - API reference
* :doc:`../theory/index` - Theoretical background
* :doc:`../quickstart` - Quick start guide
* :doc:`../examples/basic_usage` - Basic usage examples
* :doc:`../theory/persistent_homology` - Mathematical background
