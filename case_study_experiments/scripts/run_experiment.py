"""
Run the experiments of one or more datasets (finished outputs are reused).

Steps: check, splits, tda, radiomics, evaluate, report (see README.md).

  python scripts/run_experiment.py --datasets mct_ltdiag --steps all
"""

import argparse
import time
import traceback
from datetime import datetime

from common import check_files, load_dataset, log, record_environment, results_dir
from dataset_preparation.splits import make_splits
from evaluate import evaluate
from radiomics_features import compute_radiomics

STEPS = ['check', 'splits', 'tda', 'radiomics', 'evaluate', 'report']


def run_dataset(name: str, steps: list, n_jobs: int, force: bool) -> None:
    stamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    log(f"===== {name}: steps {', '.join(steps)} =====")
    cfg, manifest = load_dataset(name)
    out_dir = results_dir(cfg)
    record_environment(cfg, out_dir, stamp)
    log(f"{len(manifest)} cases, labels {manifest['label'].value_counts().to_dict()}")

    if 'check' in steps or 'tda' in steps or 'radiomics' in steps:
        check_files(cfg, manifest)

    splits = make_splits(cfg, manifest, out_dir, force=force and 'splits' in steps)

    for step in steps:
        start = time.perf_counter()

        if step == 'tda':
            from tda import compute_barcodes, compute_feature_sets  # medtda is needed only here
            compute_barcodes(cfg, manifest, out_dir, n_jobs)
            compute_feature_sets(cfg, manifest, splits, out_dir, n_jobs, force=force)
        elif step == 'radiomics':
            compute_radiomics(cfg, manifest, out_dir, n_jobs, force=force)
        elif step == 'evaluate':
            evaluate(cfg, manifest, splits, out_dir, n_jobs)
        elif step == 'report':
            from report import report
            report(cfg, manifest, out_dir)
        else:
            continue

        log(f"{name}: step '{step}' finished in {(time.perf_counter() - start) / 60:.1f} min")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--datasets', nargs='+', required=True, help="Dataset config names (datasets/<name>.yaml)")
    parser.add_argument('--steps', default='all', help="Comma-separated steps, or 'all'")
    parser.add_argument('--n-jobs', type=int, default=8, help="Parallel workers")
    parser.add_argument('--force', action='store_true',
                        help="Recompute features (and splits, with the splits step) instead of reusing them")
    args = parser.parse_args()

    steps = STEPS if args.steps == 'all' else [s.strip() for s in args.steps.split(',')]
    unknown = set(steps) - set(STEPS)

    if unknown:
        parser.error(f"Unknown step(s) {sorted(unknown)}; choose from {STEPS}")

    steps = [s for s in STEPS if s in steps]

    failed = []

    for name in args.datasets:
        try:
            run_dataset(name, steps, args.n_jobs, args.force)
        except Exception:
            log(f"{name}: FAILED\n{traceback.format_exc()}")
            failed.append(name)

    log("All done" if not failed else f"Finished with failures: {failed}")

    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
