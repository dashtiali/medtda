.. _api_cli:

===
CLI
===

.. currentmodule:: medtda.cli

The ``cli`` module provides the command-line interface for MedTDA, including argument parsing, configuration management, and batch processing.
For the command-line arguments, configuration file and output files, see :doc:`../cli`.

.. contents:: Contents
   :local:
   :depth: 2

Overview
========

This module implements the ``medtda`` command-line tool. It can be used for:

* Single file processing
* Batch processing from CSV
* Configuration file management
* Parallel processing

**Main Functions:**

* ``main()`` - CLI entry point
* ``create_parser()`` - Argument parser
* ``process_single_file()`` - Single file processing
* ``process_batch()`` - Batch processing
* ``load_config()`` - Load configuration from YAML
* ``save_config()`` - Save configuration to YAML

Functions
=========

Entry Point
-----------

main
~~~~

.. autofunction:: medtda.cli.main

Main entry point for the CLI. It parses ``sys.argv``, merges the configuration file
(if ``--config`` is given), validates the arguments and runs single file or batch mode.

**Returns:**

* **exit_code** (*int*) - ``0`` for success; ``1`` for an error, or when at least one
  case failed in batch mode; ``130`` when interrupted by the user

**Example:**

::

    # Called automatically when using the CLI
    # $ medtda image.nii.gz --mask mask.nii.gz -o ./results

Argument Parser
---------------

create_parser
~~~~~~~~~~~~~

.. autofunction:: medtda.cli.create_parser

Create the argument parser.

**Example:**

::

    from medtda.cli import create_parser

    parser = create_parser()
    args = parser.parse_args(['image.nii.gz', '-o', './results'])

Processing Functions
--------------------

process_single_file
~~~~~~~~~~~~~~~~~~~

.. autofunction:: medtda.cli.process_single_file

Process a single image file. Writes ``<basename>_features.csv``,
``<basename>_config.yaml`` and, with ``--save-barcodes``, ``<basename>_barcodes.pkl``.

process_batch
~~~~~~~~~~~~~

.. autofunction:: medtda.cli.process_batch

Process multiple images from a CSV file. Writes ``batch_features.csv`` and
``batch_config.yaml`` and, with ``--save-barcodes``, ``<id>_barcodes.pkl`` per case.

**Example** (the same steps as ``main()``)::

    from medtda.cli import (create_parser, load_config, merge_config_with_args,
                            validate_args, process_batch)

    parser = create_parser()
    args = parser.parse_args(['cases.csv', '-o', './results', '--workers', '4'])
    # Optional: args = merge_config_with_args(load_config('config.yaml'), args)
    validate_args(args)
    exit_code = process_batch(args)

Configuration Functions
-----------------------

load_config
~~~~~~~~~~~

.. autofunction:: medtda.cli.load_config

Load configuration from a YAML file (see :doc:`../cli` for the format).

save_config
~~~~~~~~~~~

.. autofunction:: medtda.cli.save_config

Save the settings used to a YAML file, for reproducibility. A saved file can be passed
back with ``--config``.

merge_config_with_args
~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: medtda.cli.merge_config_with_args

Merge a configuration dictionary with command-line arguments. Arguments given on the
command line take precedence over the configuration file.

Validation Functions
--------------------

validate_args
~~~~~~~~~~~~~

.. autofunction:: medtda.cli.validate_args

Validate command-line arguments. Raises ``ValueError`` if they are invalid.

detect_mode
~~~~~~~~~~~

.. autofunction:: medtda.cli.detect_mode

Detect processing mode from the input path: ``'batch'`` for a ``.csv`` file,
``'single'`` otherwise.

The batch CSV format, configuration file and output files are described in :doc:`../cli`.

See Also
========

* :doc:`featureextractor` - FeatureExtractor class
* :doc:`../cli` - CLI user guide
* :doc:`../user_guide/batch_processing` - Batch processing guide
* :doc:`../quickstart` - Quick start examples
