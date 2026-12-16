.. _examples:

========
Examples
========

This section provides practical examples demonstrating how to use MedTDA for various tasks.

.. contents:: Contents
   :local:
   :depth: 2

Quick Links
===========

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Example
     - Description
   * - :doc:`basic_usage`
     - Simple feature extraction, masks, formats (DICOM, H&E, multi-sequence MRI)
   * - :doc:`advanced_preprocessing`
     - Custom pipelines, ROI analysis, multi-step workflows
   * - :doc:`batch_workflow`
     - Batch processing in Python, parallel execution, train/test fitting, cross-validation
   * - :doc:`cli_workflows`
     - CLI patterns, scripting, pipeline integration
   * - :doc:`../tutorials/notebook`
     - Interactive Jupyter notebook tutorial

Example Gallery
===============

.. toctree::
   :maxdepth: 2

   basic_usage
   advanced_preprocessing
   batch_workflow
   cli_workflows
   ../tutorials/notebook

Example Data
============

Most examples use placeholder paths. To run them:

**Option 1: Use your own data**

Replace paths with your medical images:

::

    # Replace this
    image_path = 'data/patient001.nii.gz'
    
    # With your actual path
    image_path = '/path/to/your/scan.nii.gz'

**Option 2: Generate synthetic data**

For testing purposes:

::

    import numpy as np
    from medtda.loaders import save_image
    
    # Create synthetic 3D image
    synthetic_image = np.random.rand(64, 64, 64)
    save_image(synthetic_image, 'test_image.nii.gz')
    
    # Create synthetic mask
    synthetic_mask = (np.random.rand(64, 64, 64) > 0.5).astype(np.uint8)
    save_image(synthetic_mask, 'test_mask.nii.gz')

See Also
========

* :doc:`../quickstart` - 5-minute tutorial
* :doc:`../user_guide` - Complete user guide
* :doc:`../cli` - CLI reference
* :doc:`../api/index` - API documentation
* :doc:`../theory/index` - TDA theory
* :doc:`../faq` - Common questions
