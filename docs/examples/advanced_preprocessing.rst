.. _example_advanced_preprocessing:

==========================
Advanced Preprocessing
==========================

This example shows how to build custom preprocessing pipelines and fine-tune preprocessing parameters for different imaging modalities and analysis tasks.

.. contents:: Contents
   :local:
   :depth: 2

Custom Preprocessing Pipelines
===============================

Using the Preprocessor Class Directly
--------------------------------------

Instead of relying on FeatureExtractor defaults, create custom pipelines::

    from medtda import Preprocessor
    from medtda.loaders import load_image
    
    # Load data (to inspect only)
    image, img_meta = load_image('ct_scan.nii.gz')
    
    # Create custom preprocessor
    preprocessor = Preprocessor(
        normalize=True,
        normalize_method='robust',
        spacing=(1.0, 1.0, 1.0),
        crop_to_roi=True,
        roi_padding=10
    )
    
    # Apply preprocessing
    # (file paths keep the spacing needed for resampling)
    processed_image, meta = preprocessor.preprocess('ct_scan.nii.gz', 'roi_mask.nii.gz')
    
    roi = processed_image[meta['roi_mask'] > 0]
    print(f"Original shape: {image.shape}")
    print(f"Processed shape: {processed_image.shape}")
    print(f"ROI value range: [{roi.min():.3f}, {roi.max():.3f}]")

**Output:**

::

    Original shape: (512, 512, 200)
    Processed shape: (127, 154, 89)
    Value range: [-1.243, 3.567]

Order of Steps
--------------

One ``Preprocessor`` applies its steps in a fixed order: resample, crop to ROI,
window, clip percentiles, normalize, then set the background outside the mask.
Configure all steps in one ``Preprocessor`` rather than chaining several:
an array returned by one preprocessor no longer carries spacing, so a second
preprocessor cannot resample it.

::

    from medtda import Preprocessor
    
    preprocessor = Preprocessor(
        spacing=(2.0, 2.0, 2.0),  # Coarse resampling
        crop_to_roi=True,
        window=(40, 400),         # CT soft tissue window (center, width)
        normalize=True,
        normalize_method='zscore'
    )
    
    processed, meta = preprocessor.preprocess('ct_scan.nii.gz', 'roi_mask.nii.gz')
    print(meta['transforms'])

Modality-Specific Preprocessing
================================

The configurations below are examples of how the options combine, not
recommendations: the best settings depend on your data.

CT Scans
--------

**Soft Tissue Analysis:**

::

    from medtda import Preprocessor
    
    # Soft tissue window: center 40, width 400 -> [-160, 240] HU
    preprocessor = Preprocessor(
        window=(40, 400),
        normalize=True,
        normalize_method='robust',
        spacing=(1.0, 1.0, 1.0),
        crop_to_roi=True
    )
    
    processed, meta = preprocessor.preprocess('ct_scan.nii.gz', 'organ_mask.nii.gz')

**Lung Analysis:**

::

    # Lung window: center -600, width 1500 -> [-1350, 150] HU
    preprocessor = Preprocessor(
        window=(-600, 1500),
        normalize=True,
        normalize_method='minmax',
        spacing=(1.0, 1.0, 1.0)
    )
    
    processed, meta = preprocessor.preprocess('ct_scan.nii.gz', 'lung_mask.nii.gz')

**Bone Analysis:**

::

    # Bone window: center 400, width 1800 -> [-500, 1300] HU
    preprocessor = Preprocessor(
        window=(400, 1800),
        normalize=True,
        normalize_method='robust',
        spacing=(1.0, 1.0, 1.0)
    )
    
    processed, meta = preprocessor.preprocess('ct_scan.nii.gz', 'bone_mask.nii.gz')

MRI Scans
---------

**T1-weighted:**

::

    from medtda import Preprocessor
    
    preprocessor = Preprocessor(
        normalize=True,
        normalize_method='zscore',
        spacing=(1.0, 1.0, 1.0),
        crop_to_roi=True,
        roi_padding=5
    )
    
    processed, meta = preprocessor.preprocess('t1.nii.gz', 'brain_mask.nii.gz')

**T2-weighted:**

::

    preprocessor = Preprocessor(
        normalize=True,
        normalize_method='robust',
        spacing=(1.0, 1.0, 1.0),
        crop_to_roi=True
    )
    
    processed, meta = preprocessor.preprocess('t2.nii.gz', 'roi_mask.nii.gz')

**FLAIR:**

::

    preprocessor = Preprocessor(
        clip_percentiles=(1, 99),  # Remove extreme outliers
        normalize=True,
        normalize_method='robust',
        spacing=(1.0, 1.0, 1.0)
    )
    
    processed, meta = preprocessor.preprocess('flair.nii.gz', 'lesion_mask.nii.gz')

PET Scans
---------

::

    # Example with a custom log transform
    from medtda import Preprocessor
    import numpy as np
    
    preprocessor = Preprocessor(
        normalize=False,  # Do custom normalization
        spacing=(2.0, 2.0, 2.0),
        crop_to_roi=True
    )
    
    # Preprocess
    processed, meta = preprocessor.preprocess('pet.nii.gz')  # no mask: no background set
    
    # Custom log transformation (assumes non-negative values)
    processed = np.log1p(processed)  # log(1 + x)
    
    # Then normalize
    processed = (processed - processed.mean()) / processed.std()

Microscopy Images
-----------------

**Histopathology (H&E):**

::

    from medtda import Preprocessor
    from medtda.loaders import load_image
    
    # Load image (2D images are converted to grayscale by default, as_gray=True)
    image, metadata = load_image('he_slide.tiff')
    
    # Preprocess
    preprocessor = Preprocessor(
        normalize=True,
        normalize_method='minmax',
        spacing=None  # Resampling is not applied to 2D images
    )
    
    processed, meta = preprocessor.preprocess(image)

**Immunofluorescence:**

::

    # Single channel fluorescence
    preprocessor = Preprocessor(
        clip_percentiles=(1, 99.5),  # Remove hot pixels
        normalize=True,
        normalize_method='robust',
        spacing=None
    )
    
    processed, meta = preprocessor.preprocess(fluorescence_image)

Normalization Methods Comparison
=================================

The three built-in methods are described in :doc:`../user_guide/preprocessing`.
In short:

* ``minmax`` — scales intensities to [0, 1]
* ``zscore`` — zero mean, unit standard deviation
* ``robust`` — centres on the median and scales by the IQR

Custom Normalization
--------------------

::

    from medtda import Preprocessor
    import numpy as np
    
    # Use Preprocessor without normalization
    preprocessor = Preprocessor(
        normalize=False,
        spacing=(1.0, 1.0, 1.0)
    )
    
    processed, meta = preprocessor.preprocess('image.nii.gz', 'mask.nii.gz')
    
    # Apply custom normalization
    # Example: Percentile-based, using ROI voxels
    p1, p99 = np.percentile(processed[meta['roi_mask'] > 0], [1, 99])
    processed = np.clip(processed, p1, p99)
    processed = (processed - p1) / (p99 - p1)
    
    print("Custom percentile normalization applied")

Resampling Strategies
======================

Anisotropic Resampling
----------------------

::

    # Different spacing per axis
    # Example: maintain high in-plane resolution, downsample slice direction
    preprocessor = Preprocessor(
        spacing=(0.5, 0.5, 2.0),  # xy high-res, z low-res
        normalize=True
    )
    
    processed, meta = preprocessor.preprocess('image.nii.gz')

Adaptive Spacing
----------------

::

    from medtda import Preprocessor
    from medtda.loaders import load_image
    
    image, metadata = load_image('scan.nii.gz')
    original_spacing = metadata.get('spacing', (1.0, 1.0, 1.0))
    
    # Decide spacing based on image properties
    if original_spacing[0] < 0.5:
        # High resolution, downsample
        new_spacing = (1.0, 1.0, 1.0)
    else:
        # Low resolution, keep or slightly improve
        new_spacing = original_spacing
    
    preprocessor = Preprocessor(spacing=new_spacing)
    processed, meta = preprocessor.preprocess('scan.nii.gz')

ROI Extraction and Cropping
============================

Tight cropping, padding and single-label extraction are covered in
:doc:`../user_guide/preprocessing`.

Process Each ROI Separately
----------------------------

::

    from medtda import Preprocessor
    from medtda.loaders import load_mask
    import numpy as np
    
    # Multi-label mask
    mask, _ = load_mask('organs_mask.nii.gz')
    unique_labels = np.unique(mask)
    unique_labels = unique_labels[unique_labels > 0]  # Skip background
    
    results = {}
    
    for label_id in unique_labels:
        preprocessor = Preprocessor(
            crop_to_roi=True,
            label=int(label_id),
            normalize=True
        )
        
        processed, meta = preprocessor.preprocess(image, mask)
        results[label_id] = processed
        
        print(f"Label {label_id}: shape {processed.shape}")

Intensity Windowing
===================

Multiple Windows
----------------

::

    # Process same image with different windows
    windows = {  # (center, width) in HU
        'soft_tissue': (40, 400),
        'lung': (-600, 1500),
        'bone': (400, 1800)
    }
    
    results = {}
    
    for name, (center, width) in windows.items():
        preprocessor = Preprocessor(
            window=(center, width),
            normalize=True
        )
        results[name], _ = preprocessor.preprocess('ct_scan.nii.gz')
        print(f"Processed {name} window")

Adaptive Windowing
------------------

::

    import numpy as np
    from medtda import Preprocessor
    
    # Compute window from image statistics
    mean = np.mean(image[mask > 0])  # Within ROI
    std = np.std(image[mask > 0])
    
    # Define window as mean ± 3*std: center = mean, width = 6*std
    window = (mean, 6 * std)
    
    preprocessor = Preprocessor(
        window=window,
        normalize=True
    )
    
    processed, meta = preprocessor.preprocess(image, mask)
    print(f"Adaptive window: [{mean - 3*std:.1f}, {mean + 3*std:.1f}]")

Clip Percentiles
----------------

::

    from medtda import Preprocessor
    
    # Clip extreme values
    preprocessor = Preprocessor(
        clip_percentiles=(1, 99),  # Remove bottom 1% and top 1%
        normalize=True
    )
    
    processed, meta = preprocessor.preprocess(image)

Handling Missing or Invalid Data
=================================

NaN/Inf Handling
----------------

::

    from medtda import Preprocessor
    import numpy as np
    
    # Image has NaN or Inf values
    print(f"NaN count: {np.isnan(image).sum()}")
    print(f"Inf count: {np.isinf(image).sum()}")
    
    # Replace NaN/Inf
    image_clean = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Then preprocess
    preprocessor = Preprocessor(normalize=True)
    processed, meta = preprocessor.preprocess(image_clean)

Mask Validation
---------------

::

    from medtda import Preprocessor
    from medtda.loaders import validate_compatibility
    import numpy as np
    
    # Check mask validity
    if mask is not None:
        # Check shapes match
        validate_compatibility(image, mask)
        
        # Check mask is binary or labeled
        unique_values = np.unique(mask)
        print(f"Mask labels: {unique_values}")
        
        # Check mask is not empty
        if np.sum(mask > 0) == 0:
            raise ValueError("Mask is empty!")
        
        # Proceed with preprocessing
        preprocessor = Preprocessor(crop_to_roi=True)
        processed, meta = preprocessor.preprocess(image, mask)

Empty ROI Handling
------------------

::

    import numpy as np
    from medtda import Preprocessor
    
    def safe_preprocess(image, mask=None, min_voxels=100):
        """Preprocess with safety checks."""
        
        if mask is not None:
            roi_voxels = np.sum(mask > 0)
            
            if roi_voxels < min_voxels:
                print(f"Warning: ROI too small ({roi_voxels} voxels)")
                return None
        
        preprocessor = Preprocessor(
            crop_to_roi=(mask is not None),
            normalize=True
        )
        
        processed, _ = preprocessor.preprocess(image, mask)
        return processed
    
    # Use it
    processed = safe_preprocess(image, mask)
    
    if processed is not None:
        print("Preprocessing successful")
    else:
        print("Preprocessing skipped (ROI too small)")

Performance Optimization
========================

Memory-Efficient Processing
----------------------------

::

    from medtda import Preprocessor
    from medtda.loaders import load_image
    
    # For large images, downsample aggressively
    preprocessor = Preprocessor(
        spacing=(2.0, 2.0, 2.0),  # Reduce resolution
        crop_to_roi=True,          # Reduce FOV
        roi_padding=5,
        normalize=True
    )
    
    processed, meta = preprocessor.preprocess('large_image.nii.gz', 'mask.nii.gz')
    
    large_image, _ = load_image('large_image.nii.gz')
    print(f"Original size: {large_image.nbytes / 1e6:.1f} MB")
    print(f"Processed size: {processed.nbytes / 1e6:.1f} MB")

Batch Preprocessing
-------------------

::

    from medtda import Preprocessor
    from pathlib import Path
    import numpy as np
    
    # Create one preprocessor for all images
    preprocessor = Preprocessor(
        normalize=True,
        spacing=(1.0, 1.0, 1.0),
        crop_to_roi=True
    )
    
    # Process multiple images
    image_dir = Path('data/images')
    mask_dir = Path('data/masks')
    
    results = []
    
    for img_path in image_dir.glob('*.nii.gz'):
        mask_path = mask_dir / img_path.name
        
        # Pass paths so the spacing is available for resampling
        processed, meta = preprocessor.preprocess(img_path, mask_path)
        results.append(processed)
        
        print(f"Processed {img_path.name}")
    
    print(f"Total images processed: {len(results)}")

Caching Preprocessed Data
--------------------------

::

    from medtda import Preprocessor
    import numpy as np
    from pathlib import Path
    
    def preprocess_and_cache(image_path, mask_path, cache_dir='cache'):
        """Preprocess and cache result."""
        
        # Check cache
        cache_path = Path(cache_dir) / f"{Path(image_path).stem}_processed.npy"
        
        if cache_path.exists():
            print(f"Loading from cache: {cache_path}")
            return np.load(cache_path)
        
        # Preprocess
        preprocessor = Preprocessor(
            normalize=True,
            spacing=(1.0, 1.0, 1.0),
            crop_to_roi=True
        )
        
        processed, _ = preprocessor.preprocess(image_path, mask_path)
        
        # Cache
        cache_path.parent.mkdir(exist_ok=True)
        np.save(cache_path, processed)
        print(f"Cached to: {cache_path}")
        
        return processed
    
    # Use it
    processed = preprocess_and_cache('image.nii.gz', 'mask.nii.gz')

Complete Preprocessing Workflows
=================================

Workflow 1: Clinical CT Analysis
---------------------------------

::

    from medtda import Preprocessor
    from medtda.loaders import load_image
    
    def clinical_ct_pipeline(image_path, mask_path):
        """Complete CT preprocessing for clinical analysis."""
        
        # Load (to inspect only)
        image, img_meta = load_image(image_path)
        
        print("Original image:")
        print(f"  Shape: {image.shape}")
        print(f"  Spacing: {img_meta.get('spacing')}")
        print(f"  Value range: [{image.min()}, {image.max()}]")
        
        # Resample -> crop -> window -> normalize, in one Preprocessor
        preprocessor = Preprocessor(
            spacing=(1.0, 1.0, 1.0),
            crop_to_roi=True,
            roi_padding=5,
            window=(40, 400),  # Soft tissue (center, width)
            normalize=True,
            normalize_method='robust'
        )
        processed, meta = preprocessor.preprocess(image_path, mask_path)
        roi = processed[meta['roi_mask'] > 0]
        
        print("\nFinal image:")
        print(f"  Shape: {processed.shape}")
        print(f"  Steps: {meta['transforms']}")
        print(f"  ROI value range: [{roi.min():.3f}, {roi.max():.3f}]")
        
        return processed
    
    # Use it
    processed = clinical_ct_pipeline('ct_scan.nii.gz', 'lesion_mask.nii.gz')

Workflow 2: Research MRI Pipeline
----------------------------------

::

    from medtda import Preprocessor
    import numpy as np
    
    def research_mri_pipeline(image_path, mask_path):
        """MRI preprocessing for research."""
        
        # All-in-one preprocessing
        preprocessor = Preprocessor(
            clip_percentiles=(1, 99),      # Remove outliers
            normalize=True,
            normalize_method='zscore',
            spacing=(1.0, 1.0, 1.0),
            crop_to_roi=True,
            roi_padding=3
        )
        
        processed, meta = preprocessor.preprocess(image_path, mask_path)
        roi = processed[meta['roi_mask'] > 0]
        
        # Quality check (normalization statistics come from ROI voxels)
        print("Preprocessing complete:")
        print(f"  Shape: {processed.shape}")
        print(f"  ROI mean: {roi.mean():.6f} (expect ~0)")
        print(f"  ROI std: {roi.std():.6f} (expect ~1)")
        print(f"  ROI range: [{roi.min():.3f}, {roi.max():.3f}]")
        
        # Check for issues
        if np.isnan(processed).any():
            print("WARNING: NaN values detected!")
        if np.isinf(processed).any():
            print("WARNING: Inf values detected!")
        
        return processed

See Also
========

* :doc:`basic_usage` - Basic feature extraction
* :doc:`batch_workflow` - Processing multiple images
* :doc:`../user_guide/preprocessing` - Complete preprocessing guide
* :doc:`../api/preprocessor` - Preprocessor API reference
* :doc:`../user_guide` - User guide
* :doc:`../quickstart` - Quick start
