"""
Prepare BRACS RoIs (breast histopathology): 3 and 7 classes.

Writes one-channel, downsampled PNGs and two manifests, with the official split
(validation set added to training). --data-root holds BRACS.xlsx and
BRACS_RoI/latest_version/{train,val,test}.

    python scripts/dataset_preparation/prepare_bracs.py --data-root /path/to/BRACS --out /path/to/BRACS-gray
"""

import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import EXPERIMENTS_DIR, log  # noqa: E402

# BRACS_1003_N_1.png: WSI number, RoI class, RoI number
NAME = re.compile(r'^(?P<wsi>BRACS_\d+)_(?P<roi_class>[A-Z]+)_(?P<roi>\d+)$')
SPLITS = {'train': 'train', 'val': 'train', 'test': 'test'}
CLASSES = {'N': 'Benign', 'PB': 'Benign', 'UDH': 'Benign', 'FEA': 'Atypical', 'ADH': 'Atypical',
           'DCIS': 'Malignant', 'IC': 'Malignant'}

# Ruifrok and Johnston (2001) optical density vectors: haematoxylin, eosin, DAB
STAINS = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
STAINS = STAINS / np.linalg.norm(STAINS, axis=1, keepdims=True)


def to_channel(rgb: np.ndarray, channel: str, percentiles: Tuple[float, float]) -> np.ndarray:
    """One 8-bit channel of an RGB image."""
    rgb = rgb[..., :3].astype(np.float64)
    
    if channel == 'gray':
        return np.round(rgb @ [0.299, 0.587, 0.114]).clip(0, 255).astype(np.uint8)

    density = -np.log10(np.clip(rgb, 1, 255) / 255)
    hematoxylin = (density @ np.linalg.inv(STAINS))[..., 0]
    low, high = np.percentile(hematoxylin, percentiles)
    scaled = np.clip((hematoxylin - low) / max(high - low, 1e-6), 0, 1)

    return np.round(255 * (1 - scaled)).astype(np.uint8)  # nuclei dark


def find_rois(data_root: Path) -> pd.DataFrame:
    """All RoI PNGs of the latest version, with their official set and patient."""
    rows = []
    
    for subset in SPLITS:
        for path in sorted((data_root / 'BRACS_RoI' / 'latest_version' / subset).rglob('*.png')):
            match = NAME.match(path.stem)
            if not match:
                raise ValueError(f"Unexpected file name {path}")

            rows.append({'id': path.stem, 'source': path.relative_to(data_root).as_posix(), 'set': subset,
                         **match.groupdict()})

    if not rows:
        raise FileNotFoundError(f"No RoIs under {data_root / 'BRACS_RoI' / 'latest_version'}")

    rois = pd.DataFrame(rows)
    unknown = set(rois['roi_class']) - set(CLASSES)
    
    if unknown:
        raise ValueError(f"Unknown RoI class(es) {sorted(unknown)}")

    wsis = pd.read_excel(data_root / 'BRACS.xlsx', sheet_name='WSI_Information', dtype=str)
    patient = wsis.set_index(wsis['WSI Filename'].str.strip())['Patient Id'].str.strip()
    rois['patient'] = rois['wsi'].map(patient)
    
    if rois['patient'].isna().any():
        raise ValueError(f"WSIs missing in BRACS.xlsx: {sorted(rois.loc[rois['patient'].isna(), 'wsi'].unique())[:5]}")

    return rois


def convert(args: Tuple[str, str, Dict[str, Any]]) -> Dict[str, Any]:
    source, target, params = args
    
    try:
        rgb = sitk.GetArrayFromImage(sitk.ReadImage(source))
        if rgb.ndim != 3:
            return {'error': f"not an RGB image: shape {rgb.shape}"}

        image = sitk.GetImageFromArray(to_channel(rgb, params['channel'], params['percentiles']).astype('float32'))
        factor = params['downsample']
        if factor > 1:
            image = sitk.BinShrink(image, [factor, factor])  # block mean

        image = sitk.Cast(sitk.Round(image), sitk.sitkUInt8)
        sitk.WriteImage(image, target)
        cols, rows = image.GetSize()

        return {'rows': rows, 'cols': cols, 'error': ''}
    
    except Exception as err:  # keep going; the RoI is left out and logged
        return {'error': f"{type(err).__name__}: {err}"[:300]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data-root', required=True, type=Path, help='Folder with BRACS.xlsx and BRACS_RoI')
    parser.add_argument('--out', required=True, type=Path, help='Output folder for the converted images')
    parser.add_argument('--workers', type=int, default=os.cpu_count(), help='Parallel processes')
    parser.add_argument('--channel', choices=['gray', 'hematoxylin'], default='gray')
    parser.add_argument('--percentiles', type=float, nargs=2, default=(1, 99),
                        help='Haematoxylin percentiles mapped to 255 and 0 (per image)')
    parser.add_argument('--downsample', type=int, default=2, help='Block-mean factor (2: about 0.5 um per pixel)')
    parser.add_argument('--manifest-dir', type=Path, default=EXPERIMENTS_DIR / 'manifests')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    data_root, out = args.data_root.resolve(), args.out.resolve()

    rois = find_rois(data_root)
    log(f"{len(rois)} RoIs, {rois['wsi'].nunique()} WSIs, {rois['patient'].nunique()} patients; "
        f"classes {rois['roi_class'].value_counts().to_dict()}")
    shared = rois.groupby('patient')['set'].nunique()
    
    if (shared > 1).any():
        raise ValueError(f"Patients in several official sets: {list(shared[shared > 1].index)}")

    rois['image'] = 'images/' + rois['id'] + '.png'
    (out / 'images').mkdir(parents=True, exist_ok=True)
    params = {'channel': args.channel, 'percentiles': tuple(args.percentiles), 'downsample': args.downsample}
    jobs = [(str(data_root / s), str(out / i), params) for s, i in zip(rois['source'], rois['image'])]
    
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = pd.DataFrame(list(pool.map(convert, jobs, chunksize=8)), index=rois.index)

    rois = rois.join(results)
    
    for row in rois[rois['error'] != ''].itertuples():
        log(f"  failed {row.id}: {row.error}")

    rois = rois[rois['error'] == ''].copy()
    
    log(f"Converted {len(rois)} RoIs ({args.channel}, downsample {args.downsample}); "
        f"rows {int(rois['rows'].min())}-{int(rois['rows'].max())}, cols {int(rois['cols'].min())}-{int(rois['cols'].max())}")

    rois['mask'] = ''
    rois['group'] = rois['patient']
    rois['original_split'] = rois['set'].map(SPLITS)
    rois['channel'] = args.channel
    rois['downsample'] = args.downsample
    columns = ['id', 'image', 'mask', 'label', 'group', 'original_split', 'roi_class', 'wsi', 'set',
               'rows', 'cols', 'source', 'channel', 'downsample']
    args.manifest_dir.mkdir(exist_ok=True)
    
    for name, label in (('bracs', rois['roi_class'].map(CLASSES)), ('bracs_7class', rois['roi_class'])):
        manifest = rois.assign(label=label)[columns].sort_values('id')
        path = args.manifest_dir / f"{name}.csv"
        manifest.to_csv(path, index=False)
        test = manifest[manifest['original_split'] == 'test']
        log(f"{path.name}: {len(manifest)} RoIs, train {len(manifest) - len(test)} / test {len(test)}; "
            f"test labels {test['label'].value_counts().to_dict()}")
