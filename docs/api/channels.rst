.. _api_channels:

===============================
Colour and Multi-Channel Images
===============================

.. currentmodule:: medtda.channels

Colour images are split into channels (``channel_mode='rgb'`` or ``'hed'`` for H&E stain
separation), and multi-sequence images are passed as a mapping of channel name to image.
Each channel goes through the usual pipeline, and feature names include the channel.
CLI: ``--channel-mode``, ``--channel-names`` and ``--channel-columns``.

Example
=======

::

    from medtda import FeatureExtractor

    # H&E histology: haematoxylin and eosin channels
    extractor = FeatureExtractor(channel_mode='hed', channel_names=['H', 'E'])
    features = extractor.execute('slide.png')          # 'PersStats_H_H0_...', ...

    # Multi-sequence MRI with one mask
    extractor = FeatureExtractor(normalize=True)
    features = extractor.execute({'T1': 't1.nii.gz', 'FLAIR': 'flair.nii.gz'},
                                 'mask.nii.gz')

Reference
=========

.. automodule:: medtda.channels
   :members: split_channels, channel_sources

See Also
========

* :doc:`featureextractor`
* :doc:`loaders`
