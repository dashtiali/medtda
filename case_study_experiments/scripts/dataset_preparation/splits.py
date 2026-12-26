"""Repeated stratified train/test splits, grouped by patient."""

from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from common import log, write_csv


def patient_folds(labels: np.ndarray, groups: np.ndarray, n_folds: int, seed: int,
                  by_patient: bool = False) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """
    (train, test) case indices of a shuffled n_folds split, with all cases of a
    group (patient) on the same side.

    By default a StratifiedGroupKFold over the cases. With by_patient, a
    StratifiedKFold over the groups (one label per group, each counted once),
    so that datasets with many cases per patient keep both classes in every fold.
    """
    if not by_patient:
        yield from StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(labels, labels, groups)

        return

    group_label = pd.Series(labels).groupby(groups).first()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for _, test_groups in skf.split(group_label.index, group_label.values):
        is_test = np.isin(groups, group_label.index[test_groups])
        yield np.flatnonzero(~is_test), np.flatnonzero(is_test)


def make_splits(cfg: Dict[str, Any], manifest: pd.DataFrame, out_dir: Path, force: bool = False) -> pd.DataFrame:
    """
    Create (or reuse) the splits of a dataset.

    Repeat r uses one fold of patient_folds (seed + r) as the test set, so all
    images of a patient ('group') are on the same side. An existing splits.csv
    is reused, so reruns use the same splits.

    Returns
    -------
    pandas.DataFrame
        Columns repeat, id, split ('train' or 'test').
    """
    path = out_dir / 'splits.csv'
    
    if path.exists() and not force:
        splits = pd.read_csv(path, dtype={'id': str})
        if set(splits['id']) != set(manifest['id']):
            raise ValueError(
                f"{path} does not match the manifest (cases were added or excluded). "
                "Rerun with --force to make new splits."
            )

        log(f"Reusing {path} ({splits['repeat'].nunique()} repeats)")

        return splits

    seed = int(cfg['seed'])
    n_repeats = int(cfg['splits']['n_repeats'])
    n_folds = int(cfg['splits']['n_folds'])
    rows = []
    
    for r in range(n_repeats):
        train_idx, test_idx = next(patient_folds(manifest['label'].to_numpy(), manifest['group'].to_numpy(), n_folds,
                                                 seed + r, bool(cfg['splits'].get('by_patient', False))))
        for idx, split in ((train_idx, 'train'), (test_idx, 'test')):
            rows.extend({'repeat': r, 'id': manifest['id'].iat[i], 'split': split} for i in idx)

    splits = pd.DataFrame(rows)

    test_sizes = splits[splits['split'] == 'test'].groupby('repeat').size()
    log(f"Made {n_repeats} splits, test size {test_sizes.min()}-{test_sizes.max()} of {len(manifest)}")
    write_csv(splits, path)

    return splits
