"""Helpers shared by the experiment scripts."""

import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import pandas as pd
import yaml

EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent


def log(message: str) -> None:
    """Print a time-stamped line (flushed, so the log file follows the run)."""
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def path_columns(cfg: Dict[str, Any]) -> List[str]:
    """
    Manifest columns holding file paths: image and mask, the channel images
    (config 'channels') and the PyRadiomics mask (radiomics.mask_column).
    """
    columns = ['image', 'mask'] + list(cfg.get('channels') or [])
    mask_column = (cfg.get('radiomics') or {}).get('mask_column')

    if mask_column:
        columns.append(mask_column)

    return list(dict.fromkeys(columns))


def case_images(cfg: Dict[str, Any], case: Dict[str, str]) -> Union[str, Dict[str, str]]:
    """The image of a case, or a mapping of channel name to image (config 'channels')."""
    channels = cfg.get('channels')

    return {c: case[c] for c in channels} if channels else case['image']


def load_dataset(name: str) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Load a dataset config and its manifest with absolute paths.

    Excluded cases (config 'exclude') are removed from the manifest.
    """
    config_path = EXPERIMENTS_DIR / 'datasets' / f'{name}.yaml'

    if not config_path.exists():
        raise FileNotFoundError(f"No dataset config {config_path}")

    cfg = yaml.safe_load(config_path.read_text())
    cfg['config_path'] = str(config_path)

    root = Path(os.path.expanduser(str(cfg['data_root'])))
    manifest = pd.read_csv(EXPERIMENTS_DIR / cfg['manifest'], dtype=str, keep_default_na=False)
    missing = [c for c in path_columns(cfg)[2:] if c not in manifest.columns]

    if missing:
        raise ValueError(f"Columns {missing} of the config are not in the manifest")

    for col in path_columns(cfg):
        if col in manifest.columns:
            manifest[col] = [str(root / p) if p else '' for p in manifest[col]]

    if 'mask' not in manifest.columns:
        manifest['mask'] = ''

    if 'group' not in manifest.columns:
        manifest['group'] = manifest['id']

    excluded = {e['id']: e.get('reason', '') for e in (cfg.get('exclude') or [])}
    unknown = set(excluded) - set(manifest['id'])

    if unknown:
        raise ValueError(f"Excluded ids not in the manifest: {sorted(unknown)}")

    if excluded:
        log(f"Excluding {len(excluded)} case(s): " + "; ".join(f"{k} ({v})" for k, v in excluded.items()))

    manifest = manifest[~manifest['id'].isin(excluded)].reset_index(drop=True)

    return cfg, manifest


def results_dir(cfg: Dict[str, Any]) -> Path:
    """Output folder of a dataset."""
    path = EXPERIMENTS_DIR / 'results' / cfg['name']
    path.mkdir(parents=True, exist_ok=True)

    return path


def check_files(cfg: Dict[str, Any], manifest: pd.DataFrame) -> None:
    """Fail early if images or masks are missing (e.g. a wrong data_root)."""
    missing = [p for col in path_columns(cfg) if col in manifest.columns
               for p in manifest[col] if p and not Path(p).exists()]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} file(s) not found, e.g. {missing[:3]}. Check data_root in the dataset config."
        )

    log(f"All {len(manifest)} cases found")


def record_environment(cfg: Dict[str, Any], out_dir: Path, stamp: str) -> None:
    """Save the package versions, the platform and a copy of the config."""
    env_dir = out_dir / 'run_info'
    env_dir.mkdir(exist_ok=True)

    try:
        import medtda
        medtda_version = medtda.__version__
    except ImportError:  # the PyRadiomics environment does not need medtda
        medtda_version = 'not installed'

    info = {
        'started': stamp,
        'medtda_version': medtda_version,
        'python': sys.version,
        'platform': platform.platform(),
        'host': platform.node(),
        'argv': sys.argv,
    }
    (env_dir / f'{stamp}_info.json').write_text(json.dumps(info, indent=2))
    (env_dir / f'{stamp}_config.yaml').write_text(Path(cfg['config_path']).read_text())
    freeze = subprocess.run(
        [sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, check=False
    ).stdout
    (env_dir / f'{stamp}_pip_freeze.txt').write_text(freeze)
    log(f"medtda {medtda_version}, Python {platform.python_version()}, host {platform.node()}")


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV atomically (a stopped run never leaves a half-written file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
