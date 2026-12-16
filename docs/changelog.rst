.. _changelog:

=========
Changelog
=========

The full list of changes in each release is in
`CHANGELOG.md <https://github.com/dashtiali/medtda/blob/main/CHANGELOG.md>`_.

The format is based on `Keep a Changelog <https://keepachangelog.com/en/1.0.0/>`_,
and this project adheres to `Semantic Versioning <https://semver.org/spec/v2.0.0.html>`_.

Releases
========

.. list-table::
   :header-rows: 1
   :widths: 15 15 70

   * - Version
     - Date
     - Summary
   * - 0.2.0
     - 2026-12-16
     - 20 vectorization methods; dataset-level ranges and fitting on training data
       (``fit``, ``--fit-split``, ``BarcodeVectorizer``); DICOM files and series;
       filtrations beyond intensity; Euler characteristic curves and transform;
       spectral (BIG-Laplacian) features; LBP Rips barcodes; feature locations;
       diagram distances and kernels; colour and multi-channel images.
       **Behaviour change:** the default mask ``label`` is now ``None``
       (any non-zero value is foreground) instead of ``1``.
   * - 0.1.0
     - 2026-08-02
     - First stable release: preprocessing, cubical persistent homology,
       8 vectorization methods, ``FeatureExtractor`` and the CLI.
   * - 0.1.0a1
     - 2026-02-25
     - First alpha release.

.. _upgrading:

Upgrading from 0.1
==================

Code written for 0.1 runs unchanged in 0.2: feature names, output lengths and the defaults
of the original 8 vectorization methods are the same. Check the following:

* **Mask label.** ``label`` now defaults to ``None``: every non-zero mask value is
  foreground, so masks stored as 0/255 work without setting ``label``. With a multi-label
  mask, all labels are merged and a warning is shown once; pass ``label=1`` for the 0.1
  behaviour (CLI ``--label 1``).
* **Background value.** With ``normalize_method='zscore'`` or ``'robust'`` and the automatic
  background value, the background is now placed below every ROI value (before, ``-1``
  could fall inside the ROI). Features can change for these settings; min-max
  normalization gives the same features as before.
* **CLI batch runs.** For methods that sample a grid (curves, ``persistence_image``), batch
  mode now fits one range on the batch instead of using the range of each image, so these
  features change and become comparable across images. Use ``--fit-split`` to fit on the
  training rows only. The Python API does not fit automatically: call ``fit()`` on the
  training images, otherwise each image uses its own range as in 0.1 (with a warning).
* **Warnings.** Warnings about unset ranges and unfitted models are shown once per session
  instead of once per image; ``medtda.vectorizers.reset_warnings()`` shows them again.
* **Plot style.** Importing ``medtda`` no longer sets the seaborn theme for the session; call
  ``seaborn.set_theme(style='darkgrid')`` yourself for the previous look.
* **Configuration files.** ``crop_roi: false`` in a configuration file is now applied; in 0.1
  it was ignored and cropping stayed on.
* **Extras.** The ``viz`` extra was removed (``pip install medtda[viz]`` now only gives a
  warning).
