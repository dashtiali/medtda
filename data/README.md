# Sample Data

This folder holds small sample files used by the tutorial notebook
(`tutorials/medtda_tutorial.ipynb`).

## Folder structure

```
data/
├── 3d/
│   ├── scan.nii.gz      ← 3D medical image (NIfTI)
│   └── mask.nii.gz      ← Corresponding segmentation mask (NIfTI)
└── 2d/
    ├── image.jpg        ← 2D grayscale image (JPEG/PNG)
    └── image_hed.png    ← H&E-stained histology image (colour example)
```

## File requirements

| File | Format | Notes |
|------|--------|-------|
| `3d/scan.nii.gz` | NIfTI (.nii / .nii.gz) | Any 3D volumetric image (CT, MRI, etc.) |
| `3d/mask.nii.gz` | NIfTI (.nii / .nii.gz) | Binary or label mask; same spatial dimensions as scan |
| `2d/image.jpg` | JPEG or PNG | Grayscale or RGB image; will be converted to grayscale internally |
| `2d/image_hed.png` | PNG | RGB H&E image; split into stain channels with `channel_mode='hed'` |

## Sample Data Sources

The sample files used in the tutorial were taken from the following publicly available datasets:

**3D sample — MCT-LTDiag Dataset**
Wu, X., Su, H., Hua, Y., Xu, Y., Wang, L., Wang, X., Wang, S., Jin, B., Liu, X., Wan, X., Sun, Q., Wang, X., & Du, S. (2025). MCT-LTDIAG [Dataset]. Harvard Dataverse. https://doi.org/10.7910/dvn/s3rw15

**2D sample — BUSI Dataset**
Al-Dhabyani, W., Gomaa, M., Khaled, H., & Fahmy, A. (2020). Dataset of breast ultrasound images. *Data in Brief*, 28, 104863. https://doi.org/10.1016/j.dib.2019.104863

**Colour sample — BRACS Dataset**
`2d/image_hed.png` is region of interest `BRACS_264_N_1` (normal tissue), downscaled to 680 x 633 pixels.
Brancati, N., Anniciello, A. M., Pati, P., Riccio, D., Scognamiglio, G., Jaume, G., De Pietro, G., Di Bonito, M., Foncubierta, A., Botti, G., Gabrani, M., Feroce, F., & Frucci, M. (2022). BRACS: A dataset for BReAst Carcinoma Subtyping in H&E histology images. *Database*, 2022, baac093. https://doi.org/10.1093/database/baac093

## Notes

- Keep files small (< 10 MB each) to stay within GitHub file size limits.
  For larger datasets, consider using [Git LFS](https://git-lfs.github.com/).
- These files are **not** included in the repository by default.
  Add your own sample files following the naming convention above,
  or edit the path variables at the top of each notebook section.
- Supported 3D formats: `.nii`, `.nii.gz`, `.nrrd`, `.mha`, `.mhd`
  (anything readable by SimpleITK).
- Supported 2D formats: `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`
  (anything readable by `matplotlib.pyplot.imread`).
