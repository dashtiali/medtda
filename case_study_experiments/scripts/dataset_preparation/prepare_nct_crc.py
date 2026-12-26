"""
Prepare NCT-CRC-HE (colorectal histopathology): 9 tissue classes.

Writes one-channel PNGs of a training sample and the whole test set, and the
manifest with the official split. --data-root holds NCT-CRC-HE-100K and
CRC-VAL-HE-7K.

    python scripts/dataset_preparation/prepare_nct_crc.py --data-root /path/to/NCT-CRC --out /path/to/NCT-CRC-gray
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import EXPERIMENTS_DIR, log  # noqa: E402
from prepare_bracs import convert  # noqa: E402

SETS = {'NCT-CRC-HE-100K': 'train', 'CRC-VAL-HE-7K': 'test'}
CLASSES = ('ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM')


def find_patches(data_root: Path) -> pd.DataFrame:
    """All patches of both sets, with their official set and class (folder name)."""
    rows = []
    
    for subset in SETS:
        for label in CLASSES:
            for path in sorted((data_root / subset / label).glob('*.tif')):
                rows.append({'id': f"{subset}_{path.stem}", 'source': path.relative_to(data_root).as_posix(),
                             'set': subset, 'label': label})

    if not rows:
        raise FileNotFoundError(f"No patches under {data_root}")

    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data-root', required=True, type=Path, help='Folder with NCT-CRC-HE-100K and CRC-VAL-HE-7K')
    parser.add_argument('--out', required=True, type=Path, help='Output folder for the converted images')
    parser.add_argument('--workers', type=int, default=os.cpu_count(), help='Parallel processes')
    parser.add_argument('--channel', choices=['gray', 'hematoxylin'], default='gray')
    parser.add_argument('--percentiles', type=float, nargs=2, default=(1, 99),
                        help='Haematoxylin percentiles mapped to 255 and 0 (per image)')
    parser.add_argument('--per-class', type=int, default=1000, help='Training patches per class (0: all)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--manifest-dir', type=Path, default=EXPERIMENTS_DIR / 'manifests')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    data_root, out = args.data_root.resolve(), args.out.resolve()

    patches = find_patches(data_root)
    log(f"{len(patches)} patches; per set and class:\n{pd.crosstab(patches['label'], patches['set']).to_string()}")
    
    if args.per_class:
        train = patches[patches['set'] == 'NCT-CRC-HE-100K']
        if (train['label'].value_counts() < args.per_class).any():
            raise ValueError(f"Fewer than {args.per_class} training patches in a class")

        sample = train.groupby('label').sample(n=args.per_class, random_state=args.seed)
        patches = pd.concat([sample, patches[patches['set'] != 'NCT-CRC-HE-100K']])

    patches['image'] = 'images/' + patches['source'].str.replace(r'\.tif$', '.png', regex=True)
    
    for folder in {str((out / i).parent) for i in patches['image']}:
        Path(folder).mkdir(parents=True, exist_ok=True)

    params = {'channel': args.channel, 'percentiles': tuple(args.percentiles), 'downsample': 1}
    jobs = [(str(data_root / s), str(out / i), params) for s, i in zip(patches['source'], patches['image'])]
    
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = pd.DataFrame(list(pool.map(convert, jobs, chunksize=64)), index=patches.index)

    patches = patches.join(results)
    
    for row in patches[patches['error'] != ''].itertuples():
        log(f"  failed {row.id}: {row.error}")

    patches = patches[patches['error'] == ''].copy()
    sizes = (patches['cols'].astype(int).astype(str) + 'x' + patches['rows'].astype(int).astype(str)).value_counts()
    log(f"Converted {len(patches)} patches ({args.channel}); sizes {sizes.to_dict()}")

    patches['mask'] = ''
    patches['group'] = patches['id']  # no patient in the names
    patches['original_split'] = patches['set'].map(SETS)
    patches['channel'] = args.channel
    patches['per_class'] = args.per_class
    patches['seed'] = args.seed
    columns = ['id', 'image', 'mask', 'label', 'group', 'original_split', 'set', 'rows', 'cols', 'source',
               'channel', 'per_class', 'seed']
    args.manifest_dir.mkdir(exist_ok=True)
    manifest = patches[columns].sort_values('id')
    path = args.manifest_dir / 'nct_crc.csv'
    manifest.to_csv(path, index=False)
    log(f"{path.name}: {len(manifest)} patches; "
        f"train {manifest['original_split'].eq('train').sum()} / test {manifest['original_split'].eq('test').sum()}")
