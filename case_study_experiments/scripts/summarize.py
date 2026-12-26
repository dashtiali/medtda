"""
Tables and figures of all datasets, from results/ to summary/.

    python scripts/summarize.py
"""

from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd

from common import EXPERIMENTS_DIR, log

SOURCES = {'radiomics': 'PyRadiomics', 'tda_stats': 'Med-TDA'}
COLOURS = {'radiomics': '#f47230', 'tda_stats': '#257de0'}  # validated categorical slots 2 and 1
MARKERS = {'radiomics': 's', 'tda_stats': 'o'}

# (results folder, manifest, label, modality, task, main or supplementary)
DATASETS = [
    ('mct_ltdiag', 'mct_ltdiag', 'MCT-LTDiag', 'CT (3D)', '5 liver lesion types', 'main'),
    ('cbis_ddsm_roi', 'cbis_ddsm_roi', 'CBIS-DDSM', 'Mammography (2D)', 'mass vs normal tissue', 'main'),
    ('brats', 'brats', 'BraTS 2020', 'MRI (3D, 4 sequences)', 'HGG vs LGG', 'main'),
    ('busbra', 'busbra', 'BUS-BRA', 'Ultrasound (2D)', 'malignant vs benign', 'main'),
    ('bracs', 'bracs', 'BRACS', 'Histopathology (2D)', 'benign / atypical / malignant', 'main'),
    ('nct_crc', 'nct_crc', 'NCT-CRC-HE', 'Histopathology (2D)', '9 tissue classes', 'main'),
    ('busbra_box', 'busbra_box', 'BUS-BRA, box ROI', 'Ultrasound (2D)', 'malignant vs benign', 'supplementary'),
    ('bracs_7class', 'bracs_7class', 'BRACS, 7 classes', 'Histopathology (2D)', '7 lesion types', 'supplementary'),
    ('brats_t1ce', 'brats', 'BraTS 2020, T1ce only', 'MRI (3D)', 'HGG vs LGG', 'supplementary'),
    ('brats_imagenorm', 'brats', 'BraTS 2020, image z-score', 'MRI (3D, 4 sequences)', 'HGG vs LGG', 'supplementary'),
]


def _p(p: float) -> str:
    return '<0.001' if p < 0.001 else f"{p:.3f}"


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def summarize_dataset(folder: str, manifest_name: str, label: str, modality: str, task: str,
                      role: str) -> Dict[str, Any]:
    out = EXPERIMENTS_DIR / 'results' / folder
    manifest = pd.read_csv(EXPERIMENTS_DIR / 'manifests' / f'{manifest_name}.csv', dtype=str)
    row: Dict[str, Any] = {
        'dataset': label, 'role': role, 'modality': modality, 'task': task,
        'classes': manifest['label'].nunique(), 'cases': len(manifest), 'patients': manifest['group'].nunique(),
        'train': int((manifest['original_split'] == 'train').sum()),
        'test': int((manifest['original_split'] == 'test').sum()),
    }

    if folder == 'nct_crc':
        row['patients'] = 'n/a (86 slides and 50 patients; no IDs)'

    fixed = _read(out / 'report' / 'metrics.csv')
    tests = _read(out / 'report' / 'auc_tests.csv')

    for source, name in SOURCES.items():
        f = fixed[fixed['source'] == source].set_index('metric')
        row[f'fixed_auc_{source}'] = f.loc['auc', 'value']
        row[f'fixed_ci_{source}'] = f"{f.loc['auc', 'ci_low']:.3f}-{f.loc['auc', 'ci_high']:.3f}"

        for metric in ('accuracy', 'balanced_accuracy', 'f1_macro'):
            row[f'fixed_{metric}_{source}'] = f.loc[metric, 'value']

        row[f'fixed_features_{source}'] = int(f.loc['auc', 'n_features_used'])

    main_test = tests[~tests['comparison'].str.contains('vs rest')].iloc[0]
    row['fixed_test'] = main_test['comparison'].split(', ')[-1]
    row['fixed_p'] = main_test['p_value']

    summary = _read(out / 'evaluation' / 'summary.csv')

    if len(summary):
        comparisons = _read(out / 'evaluation' / 'comparisons.csv')

        for source in SOURCES:
            s = summary[summary['source'] == source].set_index('metric')

            for metric in ('auc', 'accuracy', 'balanced_accuracy', 'f1_macro', 'n_features_used'):
                row[f'rep_{metric}_{source}'] = s.loc[metric, 'mean']
                row[f'rep_{metric}_sd_{source}'] = s.loc[metric, 'sd']

            row[f'rep_auc_lo_{source}'], row[f'rep_auc_hi_{source}'] = s.loc['auc', 'p2_5'], s.loc['auc', 'p97_5']

        c = comparisons[(comparisons['source'] == 'tda_stats') & (comparisons['metric'] == 'auc')].iloc[0]
        row['rep_diff'], row['rep_diff_sd'], row['rep_p'] = c['mean_diff'], c['sd_diff'], c['p_corrected_t']
        row['repeats'] = len(_read(out / 'evaluation' / 'metrics_per_repeat.csv').query("source == 'tda_stats'"))

    for source, timing in (('tda_stats', 'barcodes_timing.csv'), ('radiomics', 'radiomics_timing.csv')):
        t = _read(out / timing)
        row[f'seconds_{source}'] = t.loc[t['status'] == 'success', 'seconds'].median() if len(t) else float('nan')

    return row


def to_markdown(table: pd.DataFrame) -> str:
    """Markdown table (without the optional tabulate dependency)."""
    lines = ['| ' + ' | '.join(table.columns) + ' |', '|' + '---|' * len(table.columns)]
    lines += ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in table.itertuples(index=False)]

    return '\n'.join(lines) + '\n'


def auc_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for r in df.itertuples():
        d = r._asdict()
        rows.append({
            'Dataset': r.dataset, 'Modality': r.modality, 'Task': r.task, 'Role': r.role,
            'Fixed split: PyRadiomics': f"{d['fixed_auc_radiomics']:.3f} ({d['fixed_ci_radiomics']})",
            'Fixed split: Med-TDA': f"{d['fixed_auc_tda_stats']:.3f} ({d['fixed_ci_tda_stats']})",
            'Fixed split: p': f"{_p(r.fixed_p)} ({r.fixed_test})",
            'Repeated: PyRadiomics': (f"{d['rep_auc_radiomics']:.3f} ± {d['rep_auc_sd_radiomics']:.3f}"
                                      if pd.notna(d.get('rep_auc_radiomics')) else 'n/a'),
            'Repeated: Med-TDA': (f"{d['rep_auc_tda_stats']:.3f} ± {d['rep_auc_sd_tda_stats']:.3f}"
                                  if pd.notna(d.get('rep_auc_tda_stats')) else 'n/a'),
            'Repeated: difference': (f"{r.rep_diff:+.3f} ± {r.rep_diff_sd:.3f}" if pd.notna(r.rep_diff) else 'n/a'),
            'Repeated: p': _p(r.rep_p) if pd.notna(r.rep_p) else 'n/a',
        })

    return pd.DataFrame(rows)


def metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for r in df.itertuples():
        d = r._asdict()
        prefix, fmt = ('rep', '{:.3f} ± {:.3f}') if pd.notna(d.get('rep_auc_radiomics')) else ('fixed', '{:.3f}')
        row = {'Dataset': r.dataset, 'Split': 'repeated' if prefix == 'rep' else 'fixed'}

        for metric, name in (('accuracy', 'Accuracy'), ('balanced_accuracy', 'Balanced accuracy'), ('f1_macro', 'Macro F1')):
            for source, sname in SOURCES.items():
                values = [d[f'{prefix}_{metric}_{source}']]

                if prefix == 'rep':
                    values.append(d[f'rep_{metric}_sd_{source}'])

                row[f'{name}: {sname}'] = fmt.format(*values)

        rows.append(row)

    return pd.DataFrame(rows)


def cost_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for r in df.itertuples():
        d = r._asdict()
        prefix = 'rep' if pd.notna(d.get('rep_n_features_used_radiomics')) else 'fixed'
        key = 'rep_n_features_used' if prefix == 'rep' else 'fixed_features'
        rows.append({'Dataset': r.dataset,
                     'Seconds per case: PyRadiomics': round(d['seconds_radiomics'], 3),
                     'Seconds per case: Med-TDA': round(d['seconds_tda_stats'], 3),
                     'Features kept: PyRadiomics': round(d[f'{key}_radiomics'], 1),
                     'Features kept: Med-TDA': round(d[f'{key}_tda_stats'], 1)})

    return pd.DataFrame(rows)


def plot_auc(df: pd.DataFrame, path: Path) -> None:
    """AUC per dataset: mean and 2.5-97.5 percentiles over repeats (95% CI on the fixed split if none)."""
    df = df.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.5, 0.42 * len(df) + 1.2))

    for i, r in enumerate(df.to_dict('records')):
        for k, source in enumerate(SOURCES):
            y = i + (0.14 if k == 0 else -0.14)

            if pd.notna(r.get(f'rep_auc_{source}')):
                x, lo, hi, face = r[f'rep_auc_{source}'], r[f'rep_auc_lo_{source}'], r[f'rep_auc_hi_{source}'], COLOURS[source]
            else:  # fixed split only (hollow marker)
                lo, hi = (float(v) for v in r[f'fixed_ci_{source}'].split('-'))
                x, face = r[f'fixed_auc_{source}'], 'white'

            ax.plot([lo, hi], [y, y], color=COLOURS[source], lw=2, solid_capstyle='round')
            ax.plot(x, y, MARKERS[source], ms=7, mfc=face, mec=COLOURS[source], mew=1.5,
                    label=SOURCES[source] if i == 0 else None)

    labels = [r['dataset'] + (' *' if pd.isna(r.get('rep_auc_tda_stats')) else '') for r in df.to_dict('records')]
    ax.set_yticks(range(len(df)), labels, fontsize=9)
    ax.set_xlabel('AUC (macro one-vs-rest for more than two classes)', fontsize=9)
    ax.grid(axis='x', color='#e5e5e5', lw=0.8)
    ax.set_axisbelow(True)

    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)

    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', labelsize=8)
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], names[::-1], loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
    fig.text(0.01, 0.005, 'Mean and 2.5-97.5 percentiles over 20 patient-grouped splits; '
             '* fixed split only (AUC and 95% bootstrap CI).', fontsize=7, color='#555555')
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    for suffix in ('.png', '.pdf'):
        fig.savefig(path.with_suffix(suffix), dpi=300)

    plt.close(fig)


def plot_confusion(datasets: List[tuple], path: Path) -> None:
    """Confusion matrices (counts) on the fixed test set, shaded by recall per true class."""
    from sklearn.metrics import confusion_matrix

    n_cols = 2
    n_rows = -(-len(datasets) // n_cols)
    fig, axes = plt.subplots(n_rows, 2 * n_cols, figsize=(13, 3.4 * n_rows))

    for k, (folder, _, label, *_rest) in enumerate(datasets):
        pred = pd.read_csv(EXPERIMENTS_DIR / 'results' / folder / 'report' / 'predictions.csv', dtype={'label': str, 'pred': str})
        classes = sorted(pred['label'].unique())
        size = 11 if len(classes) <= 3 else 9 if len(classes) <= 5 else 5.5

        for m, (source, name) in enumerate(SOURCES.items()):
            ax = axes[k // n_cols, 2 * (k % n_cols) + m]
            p = pred[pred['source'] == source]
            cm = confusion_matrix(p['label'], p['pred'], labels=classes)
            rec = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(rec, cmap='Blues', vmin=0, vmax=1)

            for i in range(len(classes)):
                for j in range(len(classes)):
                    ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=size,
                            color='white' if rec[i, j] > 0.5 else 'black')

            ax.set_xticks(range(len(classes)), classes, rotation=45, ha='right', fontsize=8)
            ax.set_yticks(range(len(classes)), classes if m == 0 else [], fontsize=8)
            ax.set_xlabel('Predicted', fontsize=8)

            if m == 0:
                ax.set_ylabel('True', fontsize=8)

            ax.set_title(f"{label}: {name}", fontsize=9)

    for ax in axes.flat[2 * len(datasets):]:
        ax.axis('off')

    fig.tight_layout()

    for suffix in ('.png', '.pdf'):
        fig.savefig(path.with_suffix(suffix), dpi=300)

    plt.close(fig)


_UPPER = {'glcm', 'glrlm', 'glszm', 'gldm', 'ngtdm'}


def _short(name: str) -> str:
    """Short feature name, e.g. persistence_stats_H1_lifespans_std -> H1 lifespans std."""
    name = name.replace('persistence_stats_', '').replace('original_', '').replace('firstorder', 'first-order')

    return ' '.join(t.upper() if t in _UPPER else t for t in name.split('_'))


def _top_shap(path: Path, top: int) -> Dict[str, Any]:
    """SHAP values of the top - 1 features (by mean |SHAP|) and the sum of the others as the last row."""
    import numpy as np

    z = np.load(path)
    values, data, names = z['values'], z['data'], [_short(n) for n in z['names']]
    order = np.argsort(-np.abs(values).mean(axis=(0, 2)))
    keep, rest = order[:top - 1], order[top - 1:]

    if len(rest):
        values = np.concatenate([values[:, keep], values[:, rest].sum(axis=1, keepdims=True)], axis=1)
        data = np.concatenate([data[:, keep], np.full((len(data), 1), np.nan)], axis=1)
        names = [names[i] for i in keep] + [f"Sum of {len(rest)} other features"]

    return {'values': values, 'data': data, 'names': names, 'classes': list(z['classes'])}


def plot_shap(datasets: List[tuple], path: Path, kind: str = 'bar', top: int = 10) -> None:
    """SHAP on the fixed test set: top - 1 features and the sum of the others, for both methods.

    kind 'bar': mean |SHAP| (averaged over the one-vs-rest models for more than two classes).
    kind 'beeswarm': SHAP value per case coloured by the feature value (two classes); mean |SHAP|
    per class, stacked (more than two classes).
    """
    import numpy as np

    n_cols = 2
    n_rows = -(-len(datasets) // n_cols)
    fig, axes = plt.subplots(n_rows, 2 * n_cols, figsize=(16, 3.3 * n_rows))
    rng = np.random.default_rng(0)

    for k, (folder, _, label, *_rest) in enumerate(datasets):
        for m, (source, name) in enumerate(SOURCES.items()):
            ax = axes[k // n_cols, 2 * (k % n_cols) + m]
            s = _top_shap(EXPERIMENTS_DIR / 'results' / folder / 'report' / f'shap_{source}.npz', top)
            v, y = s['values'], np.arange(len(s['names']))[::-1]

            if kind == 'beeswarm' and v.shape[2] == 1:
                for i, yi in enumerate(y):
                    d = s['data'][:, i]
                    lo, hi = (np.nanpercentile(d, 5), np.nanpercentile(d, 95)) if np.isfinite(d).any() else (0, 1)
                    colour = plt.cm.coolwarm(np.clip((d - lo) / (hi - lo + 1e-12), 0, 1)) if np.isfinite(d).any() else '#999999'
                    ax.scatter(v[:, i, 0], yi + rng.uniform(-0.3, 0.3, len(v)), c=colour, s=3, lw=0)

                ax.axvline(0, color='#999999', lw=0.8)
                ax.set_xlabel('SHAP value (log-odds)', fontsize=8)
            elif kind == 'beeswarm':
                left = np.zeros(len(y))

                for c, cls in enumerate(s['classes']):
                    width = np.abs(v[:, :, c]).mean(axis=0)
                    ax.barh(y, width, left=left, color=plt.cm.tab10(c), label=str(cls))
                    left += width

                ax.legend(fontsize=6, frameon=False, loc='center right')
                ax.set_xlabel('Mean |SHAP value|, by class', fontsize=8)
            else:
                ax.barh(y, np.abs(v).mean(axis=(0, 2)), color=COLOURS[source])
                ax.set_xlabel('Mean |SHAP value|', fontsize=8)

            ax.set_yticks(y, s['names'], fontsize=7)
            ax.tick_params(axis='x', labelsize=7)

            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)

            ax.set_title(f"{label}: {name}", fontsize=9)

    for ax in axes.flat[2 * len(datasets):]:
        ax.axis('off')

    if kind == 'beeswarm':
        fig.text(0.01, 0.003, 'Dots: one test case each, red = high and blue = low feature value; '
                 'SHAP values are for the positive class (CBIS-DDSM: Abnormal, BraTS 2020: LGG, BUS-BRA: Malignant).',
                 fontsize=8, color='#555555')

    fig.tight_layout(rect=(0, 0.015, 1, 1))

    for suffix in ('.png', '.pdf'):
        fig.savefig(path.with_suffix(suffix), dpi=300)

    plt.close(fig)


if __name__ == '__main__':
    out_dir = EXPERIMENTS_DIR / 'summary'
    out_dir.mkdir(exist_ok=True)
    df = pd.DataFrame([summarize_dataset(*d) for d in DATASETS])
    df.to_csv(out_dir / 'all.csv', index=False)
    df[['dataset', 'role', 'modality', 'task', 'classes', 'cases', 'patients', 'train', 'test', 'repeats']].to_csv(
        out_dir / 'datasets.csv', index=False)
    tables: List[pd.DataFrame] = []

    for name, table in (('auc', auc_table(df)), ('metrics', metrics_table(df)), ('cost', cost_table(df))):
        table.to_csv(out_dir / f'{name}.csv', index=False)
        (out_dir / f'{name}.md').write_text(to_markdown(table), encoding='utf-8')
        tables.append(table)

    plot_auc(df[df['role'] == 'main'], out_dir / 'auc')
    plot_auc(df, out_dir / 'auc_all')
    plot_confusion([d for d in DATASETS if d[-1] == 'main'], out_dir / 'confusion')

    for kind in ('bar', 'beeswarm'):
        plot_shap([d for d in DATASETS if d[-1] == 'main'], out_dir / f'shap_{kind}', kind)

    log(f"Summary of {len(df)} datasets in {out_dir}")
    print(tables[0].to_string(index=False))
