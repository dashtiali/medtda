"""
Prepare MCT-LTDiag (liver CT, 3D, portal venous phase): 5 lesion classes.

Writes a binary lesion mask per patient and the manifest, with a stratified
80:20 train/test split. --data-root holds the patient folders and
meta_info_patient.tab.

    python scripts/dataset_preparation/prepare_mct_ltdiag.py --data-root /path/to/MCT-LTDiag
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import EXPERIMENTS_DIR, log  # noqa: E402
from splits import patient_folds  # noqa: E402

IMAGE, MASK = 'pvp.nii.gz', 'mask_pvp.nii.gz'


def grid_difference(a: Any, b: Any) -> str:
    """What differs between two image grids (size, spacing, origin, direction); '' if none."""
    checks = {'size': (a.GetSize(), b.GetSize(), 0), 'spacing': (a.GetSpacing(), b.GetSpacing(), 1e-3),
              'origin': (a.GetOrigin(), b.GetOrigin(), 1e-2), 'direction': (a.GetDirection(), b.GetDirection(), 1e-3)}

    return '; '.join(f"{k} {np.round(u, 3).tolist()} vs {np.round(v, 3).tolist()}" for k, (u, v, tol) in checks.items()
                     if len(u) != len(v) or not np.allclose(u, v, atol=tol))


def write_mask(args: Tuple[str, str, str]) -> Dict[str, Any]:
    """Lesion mask (all non-zero labels) as 0/1 UInt8, with what differs from the image grid."""
    image, source, target = args
    reader = sitk.ImageFileReader()
    reader.SetFileName(image)
    reader.ReadImageInformation()
    seg = sitk.ReadImage(source)
    mask = sitk.Cast(seg > 0, sitk.sitkUInt8)
    sitk.WriteImage(mask, target, useCompression=True)

    return {'voxels': int(sitk.GetArrayViewFromImage(mask).sum()),
            'mask_labels': ' '.join(str(int(v)) for v in np.unique(sitk.GetArrayViewFromImage(seg))),
            'grid': grid_difference(reader, seg),
            'size': 'x'.join(str(v) for v in seg.GetSize()),
            'spacing': 'x'.join(f"{v:.3g}" for v in seg.GetSpacing())}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data-root', required=True, type=Path, help='Folder with the patient folders')
    parser.add_argument('--meta', default='meta_info_patient.tab', help='Patient table in data-root')
    parser.add_argument('--id-column', default='ID')
    parser.add_argument('--label-column', default='type')
    parser.add_argument('--workers', type=int, default=os.cpu_count(), help='Parallel processes')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--manifest-dir', type=Path, default=EXPERIMENTS_DIR / 'manifests')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    data_root = args.data_root.resolve()
    meta = pd.read_csv(data_root / args.meta, sep='\t', dtype=str)
    missing = {args.id_column, args.label_column} - set(meta.columns)
    
    if missing:
        raise KeyError(f"{args.meta}: no column(s) {sorted(missing)}; columns are {list(meta.columns)}")

    meta = meta[[args.id_column, args.label_column]].rename(columns={args.id_column: 'id', args.label_column: 'label'})
    meta['id'], meta['label'] = meta['id'].str.strip(), meta['label'].str.strip()
    
    if meta['id'].duplicated().any():
        raise ValueError(f"Duplicate IDs in {args.meta}: {list(meta.loc[meta['id'].duplicated(), 'id'])}")

    folders = {p.name for p in data_root.iterdir() if (p / IMAGE).is_file() and (p / MASK).is_file()}
    log(f"{len(meta)} patients in {args.meta}; {len(folders)} folders with {IMAGE} and {MASK}")
    
    for name, ids in (('without a folder', set(meta['id']) - folders), ('without a class', folders - set(meta['id']))):
        if ids:
            log(f"  {len(ids)} patients {name} (left out): {sorted(ids)}")

    manifest = meta[meta['id'].isin(folders)].reset_index(drop=True)
    manifest['image'] = manifest['id'] + '/' + IMAGE
    manifest['mask'] = manifest['id'] + '/' + MASK
    manifest['lesion_mask'] = 'LesionMask/' + manifest['id'] + '_lesion.nii.gz'

    (data_root / 'LesionMask').mkdir(exist_ok=True)
    jobs = [tuple(str(data_root / p) for p in paths) for paths in
            zip(manifest['image'], manifest['mask'], manifest['lesion_mask'])]
    
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        manifest = manifest.join(pd.DataFrame(list(pool.map(write_mask, jobs, chunksize=8))))

    manifest['reason'] = ''
    manifest.loc[manifest['grid'] != '', 'reason'] = 'mask not on the image grid: ' + manifest['grid']
    manifest.loc[manifest['voxels'] == 0, 'reason'] = 'empty lesion mask'
    excluded = manifest[manifest['reason'] != '']
    excluded_path = args.manifest_dir / 'mct_ltdiag_excluded.csv'
    args.manifest_dir.mkdir(exist_ok=True)
    excluded[['id', 'label', 'reason', 'voxels', 'mask_labels', 'size', 'spacing']].to_csv(
        excluded_path, index=False)
    
    for row in excluded.itertuples():
        log(f"  left out {row.id} ({row.label}): {row.reason}; {row.voxels} voxels")

    manifest = manifest[manifest['reason'] == ''].reset_index(drop=True)
    log(f"Left out {len(excluded)} patients ({excluded_path.name}). Lesion masks in {data_root / 'LesionMask'}: "
        f"{manifest['voxels'].min()}-{manifest['voxels'].max()} voxels; "
        f"mask labels {manifest['mask_labels'].value_counts().to_dict()}; "
        f"spacings {manifest['spacing'].value_counts().head(5).to_dict()}")

    manifest['group'] = manifest['id']
    _, test_idx = next(patient_folds(manifest['label'].to_numpy(), manifest['group'].to_numpy(), 5, args.seed))
    manifest['original_split'] = 'train'
    manifest.loc[manifest.index[test_idx], 'original_split'] = 'test'
    manifest['seed'] = args.seed
    columns = ['id', 'image', 'mask', 'label', 'group', 'original_split', 'lesion_mask', 'voxels', 'mask_labels', 'size', 'spacing', 'seed']
    manifest = manifest[columns].sort_values('id')
    path = args.manifest_dir / 'mct_ltdiag.csv'
    manifest.to_csv(path, index=False)
    log(f"{path.name}: {len(manifest)} patients, train {manifest['original_split'].eq('train').sum()} / "
        f"test {manifest['original_split'].eq('test').sum()}; labels "
        f"{pd.crosstab(manifest['label'], manifest['original_split']).to_dict('index')}")
