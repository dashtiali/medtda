"""
Prepare BUS-BRA (breast ultrasound): benign vs malignant.

Writes the lesion box crops and two manifests (lesion mask and box ROI), with
the official hold-out split. --data-root holds bus_data.csv, Images and Masks.

    python scripts/dataset_preparation/prepare_busbra.py --data-root /path/to/BUSBRA
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import EXPERIMENTS_DIR, log  # noqa: E402

HOLD_OUT = {1: 'test', 2: 'train'}


def write_box_roi(image_path: Path, bbox: str, path: Path) -> None:
    """The image cropped to the bounding box '[x, y, width, height]', end pixels included."""
    image = sitk.GetArrayFromImage(sitk.ReadImage(str(image_path)))
    x, y, w, h = (int(v) for v in bbox.strip('[]').split(','))
    sitk.WriteImage(sitk.GetImageFromArray(image[y:y + h + 1, x:x + w + 1]), str(path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data-root', required=True, type=Path, help='Folder with bus_data.csv, Images and Masks')
    parser.add_argument('--manifest-dir', type=Path, default=EXPERIMENTS_DIR / 'manifests')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    data_root = args.data_root.resolve()
    info = pd.read_csv(data_root / 'bus_data.csv', dtype={'Case': str})
    log(f"{len(info)} images, {info['Case'].nunique()} patients; labels {info['Pathology'].value_counts().to_dict()}")
    mixed = info.groupby('Case')['Pathology'].nunique()
    
    if (mixed > 1).any():
        raise ValueError(f"Patients with both labels: {list(mixed[mixed > 1].index)}")

    manifest = pd.DataFrame({
        'id': info['ID'],
        'image': 'Images/' + info['ID'] + '.png',
        'mask': 'Masks/' + info['ID'].str.replace('bus_', 'mask_') + '.png',
        'label': info['Pathology'].str.capitalize(),
        'group': info['Case'],
        'original_split': info['HOP'].map(HOLD_OUT),
        'histology': info['Histology'], 'birads': info['BIRADS'], 'device': info['Device'],
        'side': info['Side'], 'width': info['Width'], 'height': info['Height'],
    }).sort_values('id')
    missing = [p for p in list(manifest['image']) + list(manifest['mask']) if not (data_root / p).exists()]
    
    if missing:
        raise FileNotFoundError(f"{len(missing)} file(s) missing, e.g. {missing[0]}")

    args.manifest_dir.mkdir(exist_ok=True)
    path = args.manifest_dir / 'busbra.csv'
    manifest.to_csv(path, index=False)
    patients = manifest.drop_duplicates('group')
    log(f"{path.name}: {len(manifest)} images; "
        f"train {manifest['original_split'].eq('train').sum()} / test {manifest['original_split'].eq('test').sum()}; "
        f"test patients {patients['original_split'].eq('test').sum()} of {len(patients)}; "
        f"test labels {manifest.loc[manifest['original_split'] == 'test', 'label'].value_counts().to_dict()}")

    (data_root / 'BoxROIs').mkdir(exist_ok=True)
    bbox = info.set_index('ID')['BBOX']
    box = manifest.assign(image='BoxROIs/' + manifest['id'] + '.png', mask='')
    
    for source, case in zip(manifest['image'], box.itertuples()):
        write_box_roi(data_root / source, bbox[case.id], data_root / case.image)

    box.to_csv(args.manifest_dir / 'busbra_box.csv', index=False)
    log(f"busbra_box.csv: {len(box)} box ROIs in {data_root / 'BoxROIs'}")
