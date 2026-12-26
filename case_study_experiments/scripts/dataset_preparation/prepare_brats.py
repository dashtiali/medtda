"""
Prepare BraTS 2020 (brain MRI, 3D, four sequences): HGG vs LGG.

Writes a binary whole-tumour mask per patient and the manifest, with a
stratified 80:20 train/test split. --data-root holds
BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData.

    python scripts/dataset_preparation/prepare_brats.py --data-root /path/to/BraTS2020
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

TRAINING = Path('BraTS2020_TrainingData') / 'MICCAI_BraTS2020_TrainingData'
SEQUENCES = ('t1', 't1ce', 't2', 'flair')


def find_files(folder: Path, subject: str) -> Dict[str, Path]:
    """The sequence images and the segmentation ('seg') of a subject (one file name is irregular in 2020)."""
    files = {}
    
    for sequence in SEQUENCES:
        images = list(folder.glob(f"{subject}_{sequence}.nii*"))
        
        if len(images) != 1:
            raise FileNotFoundError(f"{folder}: {len(images)} {sequence} image(s)")

        files[sequence] = images[0]

    segs = [p for p in folder.glob('*.nii*') if 'seg' in p.name.lower()]
    
    if len(segs) != 1:
        raise FileNotFoundError(f"{folder}: {len(segs)} segmentation(s)")

    files['seg'] = segs[0]

    return files


def write_mask(args: Tuple[str, str]) -> Dict[str, Any]:
    """Whole-tumour mask (all non-zero labels) as 0/1 UInt8."""
    source, target = args
    seg = sitk.ReadImage(source)
    mask = sitk.Cast(seg > 0, sitk.sitkUInt8)
    sitk.WriteImage(mask, target, useCompression=True)
    labels = np.unique(sitk.GetArrayViewFromImage(seg))

    return {'voxels': int(sitk.GetArrayViewFromImage(mask).sum()), 'seg_labels': ' '.join(str(int(v)) for v in labels)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data-root', required=True, type=Path, help='Folder with BraTS2020_TrainingData')
    parser.add_argument('--workers', type=int, default=os.cpu_count(), help='Parallel processes')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--manifest-dir', type=Path, default=EXPERIMENTS_DIR / 'manifests')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    data_root = args.data_root.resolve()
    info = pd.read_csv(data_root / TRAINING / 'name_mapping.csv', dtype=str)
    log(f"{len(info)} subjects; grades {info['Grade'].value_counts().to_dict()}")

    rows = []
    
    for subject, grade in zip(info['BraTS_2020_subject_ID'], info['Grade']):
        files = {k: v.relative_to(data_root).as_posix() for k, v in
                 find_files(data_root / TRAINING / subject, subject).items()}
        rows.append({'id': subject, 'label': grade, 'image': files['t1ce'], 'mask': files['seg'],
                     'wt_mask': f"WholeTumour/{subject}_wt.nii.gz", **{q: files[q] for q in SEQUENCES}})

    manifest = pd.DataFrame(rows)

    (data_root / 'WholeTumour').mkdir(exist_ok=True)
    jobs = [(str(data_root / s), str(data_root / m)) for s, m in zip(manifest['mask'], manifest['wt_mask'])]
    
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        manifest = manifest.join(pd.DataFrame(list(pool.map(write_mask, jobs, chunksize=8))))

    empty = manifest[manifest['voxels'] == 0]
    
    if len(empty):
        raise ValueError(f"Empty tumour masks: {list(empty['id'])}")

    log(f"Whole-tumour masks in {data_root / 'WholeTumour'}: {manifest['voxels'].min()}-{manifest['voxels'].max()} "
        f"voxels; segmentation labels {manifest['seg_labels'].value_counts().to_dict()}")

    manifest['group'] = manifest['id']
    _, test_idx = next(patient_folds(manifest['label'].to_numpy(), manifest['group'].to_numpy(), 5, args.seed))
    manifest['original_split'] = 'train'
    manifest.loc[manifest.index[test_idx], 'original_split'] = 'test'
    manifest['seed'] = args.seed
    columns = ['id', 'image', 'mask', 'label', 'group', 'original_split', *SEQUENCES, 'wt_mask', 'voxels',
               'seg_labels', 'seed']
    args.manifest_dir.mkdir(exist_ok=True)
    manifest = manifest[columns].sort_values('id')
    path = args.manifest_dir / 'brats.csv'
    manifest.to_csv(path, index=False)
    test = manifest[manifest['original_split'] == 'test']
    log(f"{path.name}: {len(manifest)} patients, train {len(manifest) - len(test)} / test {len(test)}; "
        f"test labels {test['label'].value_counts().to_dict()}")
