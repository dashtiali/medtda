"""
PyRadiomics baseline features, computed once per case (and per channel).

Cases without a mask use the whole image as the ROI. Med-TDA is not needed.
"""

import logging
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import case_images, log, write_csv


def _read(path: str) -> Any:
    import SimpleITK as sitk

    return sitk.ReadImage(path)


def _radiomics_one(case_id: str, image_paths: Union[str, Dict[str, str]], mask_path: str,
                   rcfg: Dict[str, Any]) -> Tuple[str, str, float, str, Dict[str, Any]]:
    import SimpleITK as sitk
    from radiomics import featureextractor
    logging.getLogger('radiomics').setLevel(logging.ERROR)
    warnings.filterwarnings('ignore', message='.*GLCM is symmetrical.*')

    start = time.perf_counter()

    try:
        extractor = featureextractor.RadiomicsFeatureExtractor(**(rcfg.get('settings') or {}))

        if rcfg.get('image_types'):
            extractor.disableAllImageTypes()

            for image_type, params in rcfg['image_types'].items():
                extractor.enableImageTypeByName(image_type, customArgs=params or {})

        if rcfg.get('feature_classes'):
            extractor.disableAllFeatures()

            for feature_class in rcfg['feature_classes']:
                extractor.enableFeatureClassByName(feature_class)

        channels = image_paths if isinstance(image_paths, dict) else {'': image_paths}
        features = {}

        for channel, image_path in channels.items():
            image = _read(image_path)

            if mask_path:
                mask = _read(mask_path)
            else:
                mask = sitk.GetImageFromArray(np.ones(sitk.GetArrayFromImage(image).shape, dtype=np.uint8))
                mask.CopyInformation(image)

            result = extractor.execute(image, mask, label=int(rcfg.get('label', 1)))
            prefix = f'{channel}_' if channel else ''
            features.update({prefix + k: float(v) for k, v in result.items() if not k.startswith('diagnostics')})

        return case_id, 'success', time.perf_counter() - start, '', features
    except Exception as exc:
        return case_id, 'error', time.perf_counter() - start, repr(exc), {}


def compute_radiomics(cfg: Dict[str, Any], manifest: pd.DataFrame, out_dir: Path,
                      n_jobs: int, force: bool = False) -> None:
    """Compute the PyRadiomics features of all cases."""
    path = out_dir / 'features' / 'radiomics' / 'all.csv'

    if path.exists() and not force:
        log("radiomics: cached")

        return

    import radiomics
    log(f"Radiomics (PyRadiomics {radiomics.__version__}) for {len(manifest)} cases (n_jobs={n_jobs})")
    results: List[Tuple[str, str, float, str, Dict[str, Any]]] = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_radiomics_one)(r['id'], case_images(cfg, r), r[cfg['radiomics'].get('mask_column') or 'mask'],
                                cfg['radiomics'])
        for r in manifest.to_dict('records')
    )
    timing = pd.DataFrame([r[:4] for r in results], columns=['id', 'status', 'seconds', 'error'])
    write_csv(timing, out_dir / 'radiomics_timing.csv')

    for row in timing[timing['status'] == 'error'].itertuples():
        log(f"  radiomics error {row.id}: {row.error}")

    rows = [{'id': r[0], **r[4]} for r in results if r[1] == 'success']

    if not rows:  # nothing to cache; a rerun recomputes
        raise RuntimeError(f"PyRadiomics failed for all {len(results)} cases, e.g. {results[0][3]}")

    features = pd.DataFrame(rows)
    write_csv(features, path)
    ok = timing[timing['status'] == 'success']
    log(f"radiomics: {features.shape[1] - 1} features, {len(ok)} cases, "
        f"median {ok['seconds'].median():.2f} s per case, {len(timing) - len(ok)} error(s)")
