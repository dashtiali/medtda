.. _example_cli_workflows:

================
CLI Workflows
================

This example demonstrates common workflows using the MedTDA command-line interface for batch processing, configuration management, and automation.
All options are listed in :doc:`../cli` and by ``medtda --help``.

.. contents:: Contents
   :local:
   :depth: 2

Basic CLI Usage
===============

Single Image Processing
-----------------------

**Extract features from one image:**

.. code-block:: bash

    medtda image.nii.gz --output-dir results/

**With mask:**

.. code-block:: bash

    medtda image.nii.gz --mask roi_mask.nii.gz --output-dir results/

**Choose vectorization method(s):**

.. code-block:: bash

    medtda image.nii.gz --output-dir results/ --methods persistence_image

    medtda image.nii.gz --output-dir results/ --methods persistence_stats betti_curve

**Output** (in ``results/``): ``image_features.csv`` (one row), ``image_config.yaml``
(settings used) and, with ``--save-barcodes``, ``image_barcodes.pkl``.

Configuration Files
===================

Basic Configuration
-------------------

Create ``config.yaml``:

.. code-block:: yaml

    preprocessing:
      normalize: true
      normalize_method: robust
      spacing: [1.0, 1.0, 1.0]
      roi_padding: 5

    persistent_homology:
      filtration: sublevel
      max_dimension: 2

    vectorization:
      methods: [persistence_image]
      method_params:
        persistence_image: {resolution: 20, bandwidth: 0.1}

**Use configuration** (command-line arguments override the file):

.. code-block:: bash

    medtda image.nii.gz --config config.yaml --output-dir results/

CT-Specific Configuration
--------------------------

Create ``config_ct.yaml``:

.. code-block:: yaml

    preprocessing:
      window: [40, 400]  # Soft tissue window (center, width)
      spacing: [1.0, 1.0, 1.0]
      normalize: true
      normalize_method: minmax

    persistent_homology:
      filtration: sublevel
      max_dimension: 2

    vectorization:
      methods: [persistence_stats]

**Usage:**

.. code-block:: bash

    medtda ct_scan.nii.gz \
        --mask liver_mask.nii.gz \
        --config config_ct.yaml \
        --output-dir results/

MRI-Specific Configuration
---------------------------

Create ``config_mri.yaml``:

.. code-block:: yaml

    preprocessing:
      normalize: true
      normalize_method: zscore
      normalize_region: nonzero  # e.g. the brain of a skull-stripped MRI
      spacing: [1.0, 1.0, 1.0]

    persistent_homology:
      filtration: sublevel
      max_dimension: 2

    vectorization:
      methods: [persistence_image]
      method_params:
        persistence_image: {resolution: 30, bandwidth: 0.08}

**Usage:**

.. code-block:: bash

    medtda brain_mri.nii.gz \
        --mask tumor_mask.nii.gz \
        --config config_mri.yaml \
        --output-dir results/

Batch Processing
================

Batch mode is used when the input is a CSV file. Create ``cases.csv``:

.. code-block:: text

    id,image_path,mask_path
    patient001,data/patient001/image.nii.gz,data/patient001/mask.nii.gz
    patient002,data/patient002/image.nii.gz,data/patient002/mask.nii.gz
    patient003,data/patient003/image.nii.gz,data/patient003/mask.nii.gz

**Process all cases:**

.. code-block:: bash

    medtda cases.csv --output-dir results/

**Parallel processing** (``-1`` uses all CPU cores):

.. code-block:: bash

    medtda cases.csv --output-dir results/ --workers 8

The outputs (``batch_features.csv``, ``batch_config.yaml``, ...) are described in
:doc:`../cli` (*Output Files*).

Failed cases do not stop the batch; they are marked ``status = error``. The exit code is
``1`` if at least one case failed.

Advanced Workflows
==================

Multi-Method Extraction
-----------------------

All methods are written to the same CSV; feature names start with the method name
(e.g. ``persistence_stats_H0_births_mean``, ``betti_curve_H0_f0``,
``persistence_image_H1_f0``):

.. code-block:: bash

    medtda cases.csv --output-dir results/ \
        --methods persistence_stats betti_curve persistence_image

With Barcodes
-------------

**Extract and save persistence barcodes:**

.. code-block:: bash

    medtda image.nii.gz --output-dir results/ --save-barcodes

**Load barcodes** (a pickled dictionary of arrays):

.. code-block:: python

    import pickle

    with open('results/image_barcodes.pkl', 'rb') as f:
        barcodes = pickle.load(f)
    h0 = barcodes['H0']
    h1 = barcodes['H1']

Train/Test Fitting
------------------

Methods that sample a grid (e.g. ``betti_curve``, ``persistence_image``) need one range
for all images, and learned methods (e.g. ``atol``) need fitting. Fit only on training
cases, so that no test information is used.

**One CSV with a** ``split`` **column:**

.. code-block:: bash

    medtda cases.csv --output-dir results/ --methods betti_curve atol --fit-split train

**Or a training CSV, then the saved fit applied to a test CSV:**

.. code-block:: bash

    medtda train.csv --output-dir train/ --methods betti_curve atol
    medtda test.csv --output-dir test/ --config train/batch_config.yaml

Filtering and Selection
=======================

By Label
--------

**Extract specific label from multi-label mask** (by default, any non-zero value is
foreground):

.. code-block:: bash

    medtda image.nii.gz \
        --mask multilabel_mask.nii.gz \
        --label 2 \
        --output-dir results/

**Batch for all labels:**

.. code-block:: bash

    for label in 1 2 3; do
        medtda cases.csv --label $label --output-dir results/label_$label/
    done

Preprocessing Exploration
=========================

Different Normalizations
------------------------

**Compare normalization methods:**

.. code-block:: bash

    for method in minmax zscore robust; do
        medtda image.nii.gz --normalize --normalize-method $method \
            --output-dir results/$method/
    done

Different Resolutions
---------------------

**Test different resamplings:**

.. code-block:: bash

    for spacing in 0.5 1.0 2.0; do
        medtda image.nii.gz \
            --spacing $spacing $spacing $spacing \
            --output-dir results/spacing_$spacing/
    done

Different Windows (CT)
----------------------

**Test CT windowing** (center, width):

.. code-block:: bash

    # Soft tissue
    medtda ct_scan.nii.gz --window 40 400 --output-dir results/soft_tissue/

    # Lung
    medtda ct_scan.nii.gz --window -600 1500 --output-dir results/lung/

    # Bone
    medtda ct_scan.nii.gz --window 300 1800 --output-dir results/bone/

Vectorization Parameter Tuning
==============================

Method parameters are set in the configuration file under
``vectorization.method_params``. Each name is checked against the method's signature.
For example, ``pi20.yaml``:

.. code-block:: yaml

    vectorization:
      methods: [persistence_image, betti_curve, persistence_landscape]
      method_params:
        persistence_image: {resolution: 20}
        betti_curve: {resolution: 100}
        persistence_landscape: {num_landscapes: 5}

.. code-block:: bash

    medtda image.nii.gz --config pi20.yaml --output-dir results/pi20/

Automation Scripts
==================

Bash Script: Process Dataset
-----------------------------

Create ``process_dataset.sh``:

.. code-block:: bash

    #!/bin/bash

    OUTPUT_DIR="results"

    medtda cases.csv \
        --config config.yaml \
        --output-dir "$OUTPUT_DIR" \
        --workers 8

    if [ $? -eq 0 ]; then
        echo "Processing complete: $OUTPUT_DIR/batch_features.csv"
    else
        echo "Some cases failed: see the status column of $OUTPUT_DIR/batch_features.csv"
        exit 1
    fi

Python Script: Multi-Configuration
-----------------------------------

.. code-block:: python

    import subprocess
    from pathlib import Path

    configs = {
        'ct_soft_tissue': 'configs/ct_soft.yaml',
        'ct_lung': 'configs/ct_lung.yaml',
    }

    for name, config in configs.items():
        output_dir = Path('results') / name
        result = subprocess.run([
            'medtda', 'cases.csv',
            '--config', config,
            '--output-dir', str(output_dir),
            '--workers', '8',
        ])
        print(name, 'complete' if result.returncode == 0 else 'had failures')

Integration with ML Pipelines
=============================

.. code-block:: python

    import pandas as pd

    features = pd.read_csv('results/batch_features.csv')
    features = features[features['status'] == 'success']
    labels = pd.read_csv('data/labels.csv')          # columns: id, label
    data = features.merge(labels, on='id')

    X = data.drop(columns=['id', 'status', 'error_message', 'label'])
    y = data['label']

Profiling
=========

.. code-block:: bash

    time medtda cases.csv --output-dir results/ --workers 8

Debugging
=========

.. code-block:: bash

    medtda image.nii.gz --output-dir results/ --verbose

See Also
========

* :doc:`basic_usage` - Basic feature extraction
* :doc:`batch_workflow` - Python batch processing
* :doc:`../cli` - Complete CLI reference
* :doc:`../user_guide` - User guide
* :doc:`../quickstart` - Quick start guide
* :doc:`../api/cli` - CLI API reference
