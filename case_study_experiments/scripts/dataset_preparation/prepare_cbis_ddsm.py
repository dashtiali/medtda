"""
Prepare CBIS-DDSM (mammography): 128 x 128 ROIs, Abnormal vs Normal.

Abnormal ROIs are centred on the masses; Normal ROIs are random windows of
lesion-free breast tissue from the same mammograms. Writes the PNGs and the
manifest, with the official split. --data-root holds the four case description
CSVs and the DICOM files.

    python scripts/dataset_preparation/prepare_cbis_ddsm.py --data-root /path/to/CBIS-DDSM --out /path/to/CBIS-DDSM-ROI
"""

import argparse
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import EXPERIMENTS_DIR, log  # noqa: E402

CSV_FILES = {
    'mass': ('mass_case_description_train_set.csv', 'mass_case_description_test_set.csv'),
    'calc': ('calc_case_description_train_set.csv', 'calc_case_description_test_set.csv'),
}
SERIES_UID_TAG = '0020|000e'


# --- DICOM index -------------------------------------------------------------

def read_header(path: str) -> Dict[str, Any]:
    """Series UID and size of one DICOM file (pixel data is not read)."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(path)
    
    try:
        reader.ReadImageInformation()
        uid = reader.GetMetaData(SERIES_UID_TAG).strip() if reader.HasMetaDataKey(SERIES_UID_TAG) else ''
        cols, rows = reader.GetSize()[:2]
    except RuntimeError as err:
        return {'path': path, 'series_uid': '', 'rows': 0, 'cols': 0, 'error': str(err).strip()[:200]}

    return {'path': path, 'series_uid': uid, 'rows': rows, 'cols': cols, 'error': ''}


def index_dicoms(data_root: Path, cache: Path, workers: int) -> pd.DataFrame:
    """Header of every DICOM file under data_root (paths relative to it), cached."""
    files = sorted(str(p.relative_to(data_root).as_posix()) for p in data_root.rglob('*.dcm'))
    
    if not files:
        raise FileNotFoundError(f"No .dcm files under {data_root}")

    known = pd.DataFrame()
    
    if cache.exists():
        known = pd.read_csv(cache, dtype={'series_uid': str, 'error': str}, keep_default_na=False)
        known = known[known['path'].isin(files)]

    todo = sorted(set(files) - set(known['path'] if len(known) else []))
    log(f"{len(files)} DICOM files, {len(todo)} headers to read")
    
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(read_header, [str(data_root / f) for f in todo], chunksize=64))

        new = pd.DataFrame(rows)
        new['path'] = todo
        known = pd.concat([known, new], ignore_index=True)
        known.to_csv(cache, index=False)

    bad = known[known['error'] != '']
    
    if len(bad):
        log(f"{len(bad)} file(s) could not be read, e.g. {bad['path'].iloc[0]}: {bad['error'].iloc[0]}")

    return known[known['error'] == '']


# --- Cases -------------------------------------------------------------------

def series_of(csv_path: str) -> str:
    """Series UID in a CSV file path (the folder that holds the file)."""

    return PurePosixPath(csv_path.strip().replace('\\', '/')).parts[-2]


def load_cases(data_root: Path) -> pd.DataFrame:
    """All lesions of the four case description CSVs, one row per lesion."""
    tables = []
    
    for kind, names in CSV_FILES.items():
        for name, split in zip(names, ('train', 'test')):
            table = pd.read_csv(data_root / name, dtype=str)
            table = table.rename(columns={'left or right breast': 'side', 'image view': 'view',
                                          'abnormality id': 'abnormality_id'})
            table['kind'] = kind
            table['split'] = split
            table['image_uid'] = table['image file path'].map(series_of)
            table['roi_uids'] = [(series_of(m), series_of(c)) for m, c in
                                 zip(table['ROI mask file path'], table['cropped image file path'])]
            tables.append(table[['patient_id', 'side', 'view', 'abnormality_id', 'pathology', 'kind',
                                 'split', 'image_uid', 'roi_uids']])

    return pd.concat(tables, ignore_index=True)


def build_jobs(cases: pd.DataFrame, index: pd.DataFrame) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """
    One job per full mammogram of the mass sets: its masses and all lesion masks of that view.

    Returns the jobs and the lesions whose files are missing.
    """
    by_series = {uid: group for uid, group in index.groupby('series_uid')}
    issues = []

    def image_file(uid: str) -> Optional[str]:
        files = by_series.get(uid)

        return None if files is None else files['path'].iloc[0]

    def mask_file(roi_uids: Tuple[str, str]) -> Optional[str]:
        # The full-size mask is the largest file of the ROI series (the other is the cropped image)
        files = pd.concat([by_series[u] for u in set(roi_uids) if u in by_series])
        
        if files.empty:
            return None

        return files.loc[(files['rows'] * files['cols']).idxmax(), 'path']

    lesions = []
    for row in cases.itertuples(index=False):
        image = image_file(row.image_uid)
        mask = mask_file(row.roi_uids) if any(u in by_series for u in row.roi_uids) else None
        lesion_id = f"{row.patient_id}_{row.side}_{row.view}_{row.kind}{row.abnormality_id}"
        if image is None or mask is None:
            issues.append({'lesion': lesion_id, 'reason': 'image or mask file not found'})
            continue

        lesions.append({**row._asdict(), 'lesion': lesion_id, 'image': image, 'mask': mask})

    lesions = pd.DataFrame(lesions)

    jobs = []
    for (patient, side, view), group in lesions.groupby(['patient_id', 'side', 'view'], sort=True):
        masses = group[group['kind'] == 'mass']
        
        if masses.empty:
            continue

        if masses['image'].nunique() > 1:
            issues.append({'lesion': f"{patient}_{side}_{view}", 'reason': 'several mass images for one view'})
            continue

        jobs.append({
            'key': f"{patient}_{side}_{view}",
            'patient_id': patient, 'side': side, 'view': view,
            'split': masses['split'].iloc[0],
            'image': masses['image'].iloc[0],
            'series_uid': masses['image_uid'].iloc[0],
            'masses': masses[['lesion', 'abnormality_id', 'pathology', 'mask']].to_dict('records'),
            'lesion_masks': sorted(group['mask'].unique()),
        })

    return jobs, issues


# --- Image processing --------------------------------------------------------

def read_array(path: Path) -> np.ndarray:
    return np.squeeze(sitk.GetArrayFromImage(sitk.ReadImage(str(path))))


def block_reduce(array: np.ndarray, factor: int, func) -> np.ndarray:
    """Downsample by non-overlapping factor x factor blocks (edge rows/columns dropped)."""
    h, w = (array.shape[0] // factor) * factor, (array.shape[1] // factor) * factor

    return func(array[:h, :w].reshape(h // factor, factor, w // factor, factor), axis=(1, 3))


def background_threshold(values: np.ndarray, bins: int = 256) -> float:
    """
    Lower threshold of a three-class Otsu: background | breast | brightest tissue.

    A two-class Otsu often splits off the pectoral muscle or dense tissue
    instead of the background, losing fatty tissue (MLO views).
    """
    hist, edges = np.histogram(values, bins)
    centres = (edges[:-1] + edges[1:]) / 2
    w = np.concatenate([[0], np.cumsum(hist)]).astype(float)
    m = np.concatenate([[0], np.cumsum(hist * centres)])
    i, j = np.triu_indices(bins + 1, 1)  # classes [0, i), [i, j), [j, bins)
    w0, w1, w2 = w[i], w[j] - w[i], w[-1] - w[j]
    m0, m1, m2 = m[i], m[j] - m[i], m[-1] - m[j]
    
    with np.errstate(divide='ignore', invalid='ignore'):
        score = np.nan_to_num(m0 ** 2 / w0) + np.nan_to_num(m1 ** 2 / w1) + np.nan_to_num(m2 ** 2 / w2)

    score[(w0 == 0) | (w1 == 0) | (w2 == 0)] = -np.inf

    return float(edges[i[np.argmax(score)]])


def breast_mask(image: np.ndarray, border: int, max_hole: float = 0.01) -> np.ndarray:
    """
    Largest connected region above the background threshold.

    A frame of `border` pixels is left out (film edges and labels are often
    bright bands along the border). Only holes smaller than max_hole of the
    image are filled: a bright band can enclose the background, which must not
    count as breast.
    """
    above = image > background_threshold(image)
    
    if border:
        above[:border] = above[-border:] = False
        above[:, :border] = above[:, -border:] = False

    labels, n = ndi.label(above)
    
    if n == 0:
        return np.zeros(image.shape, bool)

    sizes = ndi.sum(np.ones_like(labels), labels, range(1, n + 1))
    breast = labels == np.argmax(sizes) + 1
    holes, n_holes = ndi.label(ndi.binary_fill_holes(breast) & ~breast)
    
    if n_holes:
        hole_sizes = ndi.sum(np.ones_like(holes), holes, range(1, n_holes + 1))
        small = np.flatnonzero(hole_sizes < max_hole * image.size) + 1
        breast |= np.isin(holes, small)

    return breast


def resize_mask(mask: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize of a mask (some CBIS-DDSM masks are stored at a smaller scale)."""
    rows = (np.arange(shape[0]) * mask.shape[0] // shape[0])
    cols = (np.arange(shape[1]) * mask.shape[1] // shape[1])

    return mask[np.ix_(rows, cols)]


def window_sums(integral: np.ndarray, size: int) -> np.ndarray:
    """Sum over every size x size window, indexed by the top-left corner."""

    return (integral[size:, size:] - integral[:-size, size:]
            - integral[size:, :-size] + integral[:-size, :-size])


def integral_image(mask: np.ndarray) -> np.ndarray:
    return np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def place_mass_window(bbox: Tuple[int, int, int, int], tissue: np.ndarray, size: int,
                      min_breast: float) -> Tuple[int, int, bool]:
    """
    Top-left corner of the window of one mass.

    Centred on the bounding box (y0, x0, y1, x1; end exclusive) and kept inside
    the image. If it has less than min_breast tissue, it moves to the position
    with the most tissue among those that keep the box inside (the nearest to
    the centre on ties). Returns (y, x, clipped), clipped meaning the box is
    larger than the window.
    """
    y_max, x_max = tissue.shape[0] - 1, tissue.shape[1] - 1  # tissue is indexed by the top-left corner
    y0, x0, y1, x1 = bbox
    cy = int(np.clip(round((y0 + y1) / 2 - size / 2), 0, y_max))
    cx = int(np.clip(round((x0 + x1) / 2 - size / 2), 0, x_max))
    
    if y1 - y0 > size or x1 - x0 > size:
        return cy, cx, True

    if tissue[cy, cx] >= min_breast * size * size:
        return cy, cx, False

    ys = np.arange(max(0, y1 - size), min(y0, y_max) + 1)
    xs = np.arange(max(0, x1 - size), min(x0, x_max) + 1)
    sub = tissue[np.ix_(ys, xs)]
    distance = (ys[:, None] - cy) ** 2 + (xs[None, :] - cx) ** 2
    best = np.lexsort((distance.ravel(), -sub.ravel()))[0]

    return int(ys[best // len(xs)]), int(xs[best % len(xs)]), False


def place_normal_windows(tissue: np.ndarray, lesions: np.ndarray, size: int, min_breast: float,
                         count: int, stride: int, rng: np.random.Generator) -> List[Tuple[int, int]]:
    """Random lesion-free windows with at least min_breast tissue, not overlapping each other."""
    ok = (tissue >= min_breast * size * size) & (lesions == 0)
    grid = np.zeros_like(ok)
    grid[::stride, ::stride] = True
    candidates = np.argwhere(ok & grid)
    chosen: List[Tuple[int, int]] = []
    
    for i in rng.permutation(len(candidates)):
        y, x = candidates[i]
        if all(abs(y - cy) >= size or abs(x - cx) >= size for cy, cx in chosen):
            chosen.append((int(y), int(x)))
            if len(chosen) == count:
                break

    return chosen


def normalize(image: np.ndarray, breast: np.ndarray, percentiles: Tuple[float, float]) -> Tuple[np.ndarray, float, float]:
    """
    Map the image linearly to [0, 1] between two percentiles of the breast, clipped.

    One mapping per mammogram, so all ROIs of an image share it (the films
    were scanned with different digitisers and bit depths).
    """
    low, high = np.percentile(image[breast] if breast.any() else image, percentiles)
    high = max(high, low + 1)

    return np.clip((image - low) / (high - low), 0, 1), float(low), float(high)


def process_image(job: Dict[str, Any], params: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Cut and save the ROIs of one mammogram. Returns manifest rows and issues."""
    root, out = Path(params['data_root']), Path(params['out'])
    factor, size = params['downsample'], params['size']
    rows: List[Dict[str, Any]] = []
    issues: List[Dict[str, str]] = []

    full = read_array(root / job['image']).astype(np.float32)
    image = block_reduce(full, factor, np.mean)
    breast = breast_mask(image, params['border'])
    tissue = window_sums(integral_image(breast), size)
    image, low, high = normalize(image, breast, params['percentiles'])

    masks = {}
    all_masks = True
    
    for path in job['lesion_masks']:
        mask = read_array(root / path)
        if mask.shape != full.shape:
            scale = np.array(full.shape) / np.array(mask.shape)
            if abs(scale[0] - scale[1]) > 0.01 * scale[0]:
                issues.append({'lesion': path, 'reason': f"mask size {mask.shape} differs from image {full.shape}"})
                all_masks = False
                continue

            issues.append({'lesion': path, 'reason': f"mask resized from {mask.shape} to {full.shape}"})
            mask = resize_mask(mask, full.shape)

        masks[path] = block_reduce(mask > 0, factor, np.max)

    if image.shape[0] < size or image.shape[1] < size:
        return rows, issues + [{'lesion': job['key'], 'reason': 'image smaller than the window'}]

    base = {'group': job['patient_id'], 'original_split': job['split'], 'patient_id': job['patient_id'],
            'side': job['side'], 'view': job['view'], 'series_uid': job['series_uid'],
            'downsample': factor, 'crop_size': size * factor, 'seed': params['seed'],
            'intensity_low': round(low, 2), 'intensity_high': round(high, 2)}

    def save(roi_id: str, y: int, x: int) -> Optional[Dict[str, Any]]:
        crop = image[y:y + size, x:x + size]
        
        if crop.max() <= crop.min():
            issues.append({'lesion': roi_id, 'reason': 'flat window'})

            return None

        name = f"images/{roi_id}.png"
        sitk.WriteImage(sitk.GetImageFromArray(np.round(crop * 255).astype(np.uint8)), str(out / name))
        
        if params['keep_16bit']:
            sitk.WriteImage(sitk.GetImageFromArray(np.round(crop * 65535).astype(np.uint16)),
                            str(out / f"images_16bit/{roi_id}.png"))

        return {'id': roi_id, 'image': name, 'mask': '', **base,
                'crop_y0': y * factor, 'crop_x0': x * factor,
                'background_fraction': round(1 - tissue[y, x] / size ** 2, 4)}

    for mass in job['masses']:
        mask = masks.get(mass['mask'])
        
        if mask is None:
            continue

        if not mask.any():
            issues.append({'lesion': mass['lesion'], 'reason': 'empty mask'})
            continue

        ys, xs = np.nonzero(mask)
        y, x, clipped = place_mass_window((ys.min(), xs.min(), ys.max() + 1, xs.max() + 1),
                                          tissue, size, params['min_breast'])
        row = save(mass['lesion'], y, x)
        
        if row:
            rows.append({**row, 'label': 'Abnormal', 'pathology': mass['pathology'],
                         'abnormality_id': mass['abnormality_id'], 'lesion_clipped': clipped})

    if not all_masks:  # a lesion of this view has no usable mask, so no window is known to be lesion-free
        issues.append({'lesion': job['key'], 'reason': 'no Normal ROI: a lesion mask is not usable'})

        return rows, issues

    lesions = np.zeros(image.shape, bool)
    
    for mask in masks.values():
        lesions |= mask

    rng = np.random.default_rng([params['seed'], zlib.crc32(job['key'].encode())])
    windows = place_normal_windows(tissue, window_sums(integral_image(lesions), size), size,
                                   params['min_breast'], params['normal_per_image'], params['stride'], rng)
    
    if len(windows) < params['normal_per_image']:
        issues.append({'lesion': job['key'], 'reason': f"{len(windows)} lesion-free window(s) found"})

    for k, (y, x) in enumerate(windows, 1):
        row = save(f"{job['key']}_normal{k}", y, x)
        if row:
            rows.append({**row, 'label': 'Normal', 'pathology': '', 'abnormality_id': '',
                         'lesion_clipped': False})

    return rows, issues


def run_job(args: Tuple[Dict[str, Any], Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    job, params = args
    
    try:
        return process_image(job, params)
    except Exception as err:  # keep going; the image is listed in issues.csv
        return [], [{'lesion': job['key'], 'reason': f"{type(err).__name__}: {err}"[:300]}]


# --- Main --------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data-root', required=True, type=Path, help='Folder with the CSVs and the DICOM files')
    parser.add_argument('--out', required=True, type=Path, help='Output folder for the ROIs')
    parser.add_argument('--workers', type=int, default=os.cpu_count(), help='Parallel processes')
    parser.add_argument('--downsample', type=int, default=4, help='Downsampling factor of the mammograms')
    parser.add_argument('--size', type=int, default=128, help='ROI size after downsampling (pixels)')
    parser.add_argument('--normal-per-image', type=int, default=1, help='Normal ROIs per mammogram')
    parser.add_argument('--min-breast', type=float, default=0.95,
                        help='Minimum breast fraction of a Normal window (and the target for mass windows)')
    parser.add_argument('--stride', type=int, default=4, help='Grid step of the Normal window positions')
    parser.add_argument('--border', type=int, default=16,
                        help='Frame (pixels after downsampling) left out of the breast mask: film edges and labels')
    parser.add_argument('--percentiles', type=float, nargs=2, default=(1, 99),
                        help='Breast intensity percentiles mapped to 0 and 255 (per mammogram)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--keep-16bit', action='store_true', help='Also save 16-bit copies (same mapping, 0-65535)')
    parser.add_argument('--manifest', type=Path, default=EXPERIMENTS_DIR / 'manifests' / 'cbis_ddsm_roi.csv')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    data_root, out = args.data_root.resolve(), args.out.resolve()
    (out / 'images').mkdir(parents=True, exist_ok=True)
    
    if args.keep_16bit:
        (out / 'images_16bit').mkdir(exist_ok=True)

    index = index_dicoms(data_root, out / 'dicom_index.csv', args.workers)
    cases = load_cases(data_root)
    jobs, issues = build_jobs(cases, index)
    n_masses = sum(len(j['masses']) for j in jobs)
    log(f"{len(cases)} lesions in the CSVs; {len(jobs)} mass mammograms with {n_masses} masses")

    params = {'data_root': str(data_root), 'out': str(out), 'downsample': args.downsample, 'size': args.size,
              'normal_per_image': args.normal_per_image, 'min_breast': args.min_breast,
              'stride': args.stride, 'border': args.border, 'percentiles': tuple(args.percentiles), 'seed': args.seed, 'keep_16bit': args.keep_16bit}
    rows = []
    
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (job_rows, job_issues) in enumerate(pool.map(run_job, [(j, params) for j in jobs]), 1):
            rows.extend(job_rows)
            issues.extend(job_issues)
            if i % 100 == 0 or i == len(jobs):
                log(f"{i}/{len(jobs)} mammograms, {len(rows)} ROIs")

    columns = ['id', 'image', 'mask', 'label', 'group', 'original_split', 'pathology', 'patient_id', 'side',
               'view', 'abnormality_id', 'series_uid', 'crop_y0', 'crop_x0', 'crop_size', 'downsample',
               'intensity_low', 'intensity_high', 'background_fraction', 'lesion_clipped', 'seed']
    manifest = pd.DataFrame(rows, columns=columns).sort_values('id')
    
    if manifest['id'].duplicated().any():
        raise ValueError(f"Duplicate ROI ids, e.g. {manifest.loc[manifest['id'].duplicated(), 'id'].iloc[0]}")

    args.manifest.parent.mkdir(exist_ok=True)
    manifest.to_csv(args.manifest, index=False)
    pd.DataFrame(issues, columns=['lesion', 'reason']).to_csv(out / 'issues.csv', index=False)

    log(f"Manifest: {args.manifest} ({len(manifest)} ROIs)")
    log(f"Labels: {manifest['label'].value_counts().to_dict()}; "
        f"splits: {manifest['original_split'].value_counts().to_dict()}")
    abnormal = manifest[manifest['label'] == 'Abnormal']
    log(f"Masses larger than the window: {int(abnormal['lesion_clipped'].sum())}; "
        f"mass ROIs with over 5% background: {int((abnormal['background_fraction'] > 0.05).sum())}")
    log(f"{len(issues)} issue(s) in {out / 'issues.csv'}")
