"""
Med-TDA features: cached barcodes per case, then one table per feature set.

Methods that need fitting are fitted on the training cases of each repeat.
"""

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from medtda import BarcodeVectorizer, FeatureExtractor
from medtda.featureextractor import _IM_RANGE_METHODS, _LEARNED_METHODS, _SAMPLE_RANGE_METHODS

from common import case_images, log, write_csv

_FITTED_METHODS = _SAMPLE_RANGE_METHODS | _IM_RANGE_METHODS | _LEARNED_METHODS


def _extractor(settings: Dict[str, Any]) -> FeatureExtractor:
    kwargs = dict(settings)

    for key in ('spacing', 'window', 'clip_percentiles'):
        if kwargs.get(key) is not None:
            kwargs[key] = tuple(kwargs[key])

    return FeatureExtractor(**kwargs)


def _barcodes_one(case_id: str, image: Union[str, Dict[str, str]], mask: str, settings: Dict[str, Any],
                  out_dir: Path) -> Tuple[str, str, float, str]:
    path = out_dir / f'{case_id}.npz'

    if path.exists():
        return case_id, 'cached', np.nan, ''

    start = time.perf_counter()

    try:
        barcodes = _extractor(settings).extract_barcodes(image, mask or None)
        tmp = out_dir / f'{case_id}.tmp.npz'
        np.savez_compressed(tmp, **barcodes)
        os.replace(tmp, path)

        return case_id, 'success', time.perf_counter() - start, ''
    except Exception as exc:  # recorded and reported; other cases continue
        return case_id, 'error', time.perf_counter() - start, repr(exc)


def compute_barcodes(cfg: Dict[str, Any], manifest: pd.DataFrame, out_dir: Path, n_jobs: int) -> None:
    """Compute and cache the barcodes of all cases, with timing per case."""
    bc_dir = out_dir / 'barcodes'
    bc_dir.mkdir(exist_ok=True)
    settings = cfg['tda']['extractor']
    todo = [r for r in manifest.to_dict('records') if not (bc_dir / f"{r['id']}.npz").exists()]
    log(f"Barcodes: {len(manifest) - len(todo)} cached, {len(todo)} to compute (n_jobs={n_jobs})")

    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_barcodes_one)(r['id'], case_images(cfg, r), r['mask'], settings, bc_dir) for r in todo
    )
    timing_path = out_dir / 'barcodes_timing.csv'
    new = pd.DataFrame(results, columns=['id', 'status', 'seconds', 'error'])

    if timing_path.exists():
        old = pd.read_csv(timing_path, dtype={'id': str}, keep_default_na=False)
        new = pd.concat([old[~old['id'].isin(new['id'])], new], ignore_index=True)

    if len(new):
        write_csv(new, timing_path)

    errors = new[new['status'] == 'error']

    for row in errors.itertuples():
        log(f"  barcode error {row.id}: {row.error}")

    done = new[new['status'] == 'success']

    if len(done):
        log(f"Barcodes done: {len(done)} computed, median {done['seconds'].median():.2f} s per case, "
            f"{len(errors)} error(s)")


def load_barcodes(manifest: pd.DataFrame, out_dir: Path) -> Dict[str, Dict[str, np.ndarray]]:
    """Cached barcodes of the cases that have them."""
    barcodes = {}

    for case_id in manifest['id']:
        path = out_dir / 'barcodes' / f'{case_id}.npz'

        if path.exists():
            with np.load(path) as data:
                barcodes[case_id] = {k: data[k] for k in data.files}

    return barcodes


def _vectorize(spec: Dict[str, Any], seed: int, fit_ids: List[str], ids: List[str],
               barcodes: Dict[str, Dict[str, np.ndarray]]) -> pd.DataFrame:
    vectorizer = BarcodeVectorizer(
        vectorization_method=list(spec['methods']),
        vectorization_params=spec.get('method_params') or None,
        random_state=seed,
    )
    vectorizer.fit([barcodes[i] for i in fit_ids])
    X = vectorizer.transform([barcodes[i] for i in ids])
    features = pd.DataFrame(X, columns=vectorizer.get_feature_names_out())
    features.insert(0, 'id', ids)

    return features


def compute_feature_sets(cfg: Dict[str, Any], manifest: pd.DataFrame, splits: pd.DataFrame,
                         out_dir: Path, n_jobs: int, force: bool = False) -> None:
    """Vectorize the cached barcodes for every feature set (and repeat, if fitted)."""
    barcodes = load_barcodes(manifest, out_dir)
    ids = [i for i in manifest['id'] if i in barcodes]

    if len(ids) < len(manifest):
        log(f"Feature sets: {len(manifest) - len(ids)} case(s) without barcodes are left out")

    seed = int(cfg['seed'])

    for name, spec in cfg['tda']['feature_sets'].items():
        set_dir = out_dir / 'features' / f'tda_{name}'
        needs_fit = any(m in _FITTED_METHODS for m in spec['methods'])
        start = time.perf_counter()

        if not needs_fit:
            path = set_dir / 'all.csv'

            if path.exists() and not force:
                log(f"tda_{name}: cached")
                continue

            features = _vectorize(spec, seed, ids, ids, barcodes)
            write_csv(features, path)
        else:
            repeats = sorted(splits['repeat'].unique())
            todo = [r for r in repeats if force or not (set_dir / f'repeat_{r:02d}.csv').exists()]

            if not todo:
                log(f"tda_{name}: cached")
                continue

            def run(r: int) -> None:
                train = splits[(splits['repeat'] == r) & (splits['split'] == 'train')]['id']
                fit_ids = [i for i in train if i in barcodes]
                write_csv(_vectorize(spec, seed, fit_ids, ids, barcodes), set_dir / f'repeat_{r:02d}.csv')

            Parallel(n_jobs=n_jobs)(delayed(run)(r) for r in todo)
            features = pd.read_csv(set_dir / f'repeat_{todo[0]:02d}.csv', nrows=1)

        log(f"tda_{name}: {features.shape[1] - 1} features, {len(ids)} cases"
            f"{' (fitted per repeat)' if needs_fit else ''}, {time.perf_counter() - start:.1f} s")
