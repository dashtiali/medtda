"""
Classification on the fixed train/test split: bootstrap CIs, AUC tests,
confusion matrices and SHAP values. Outputs are in report/.
"""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score,
)

from common import log, write_csv
from evaluate import _auc, _classifier, _preprocess, _select_c, delong_test

SOURCE_NAMES = {'radiomics': 'PyRadiomics', 'tda_stats': 'Med-TDA'}
_TABLE_METRICS = ['auc', 'accuracy', 'balanced_accuracy', 'sensitivity', 'specificity',
                  'precision_macro', 'recall_macro', 'f1_macro']


def _metrics(y: np.ndarray, prob: np.ndarray, classes: np.ndarray) -> Dict[str, float]:
    """Test metrics for class codes y (0..k-1) and class probabilities."""
    pred = np.argmax(prob, axis=1)
    out = {
        'auc': _auc(y, prob, len(classes)),
        'accuracy': accuracy_score(y, pred),
        'balanced_accuracy': balanced_accuracy_score(y, pred),
        'precision_macro': precision_score(y, pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y, pred, average='macro', zero_division=0),
        'f1_macro': f1_score(y, pred, average='macro', zero_division=0),
    }

    if len(classes) == 2:
        out['sensitivity'] = recall_score(y == 1, pred == 1, zero_division=0)
        out['specificity'] = recall_score(y == 0, pred == 0, zero_division=0)

    return out


def _fit_source(features: pd.DataFrame, labels: pd.Series, groups: pd.Series, train_ids: List[str],
                test_ids: List[str], classes: np.ndarray, mcfg: Dict[str, Any], seed: int,
                by_patient: bool) -> Dict[str, Any]:
    """Fit on the training cases, predict the test cases; keeps what SHAP needs."""
    X = features.set_index('id').apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    code = {label: k for k, label in enumerate(classes)}
    ytr, yte = labels.loc[train_ids].map(code).to_numpy(), labels.loc[test_ids].map(code).to_numpy()
    Xtr, Xte = X.loc[train_ids].to_numpy(), X.loc[test_ids].to_numpy()
    c = _select_c(Xtr, ytr, groups.loc[train_ids].to_numpy(), len(classes), mcfg, seed, by_patient)
    prep = _preprocess(mcfg).fit(Xtr, ytr)
    model = _classifier(c, len(classes)).fit(prep.transform(Xtr), ytr)

    return {'C': c, 'prep': prep, 'model': model, 'y': yte,
            'prob': model.predict_proba(prep.transform(Xte)),
            'Ztr': prep.transform(Xtr), 'Zte': prep.transform(Xte),
            'names': list(X.columns[prep.named_steps['filter'].support_])}


def _bootstrap_indices(groups: np.ndarray, n: int, seed: int) -> List[np.ndarray]:
    """Index sets of n bootstrap samples that resample whole groups (patients)."""
    rng = np.random.default_rng(seed)
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]

    return [np.concatenate([members[g] for g in rng.integers(0, len(unique), len(unique))]) for _ in range(n)]


def _stars(p: float) -> str:
    return '**' if p < 0.01 else '*' if p < 0.05 else ''


def _plot_confusion_matrices(fits: Dict[str, Dict[str, Any]], classes: np.ndarray, path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(fits), figsize=(4.2 * len(fits), 4.2), squeeze=False)

    for ax, (source, fit) in zip(axes[0], fits.items()):
        cm = confusion_matrix(fit['y'], np.argmax(fit['prob'], axis=1), labels=np.arange(len(classes)))
        ax.imshow(cm, cmap='Blues', vmin=0, vmax=cm.max())

        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=12,
                        color='white' if cm[i, j] > cm.max() / 2 else 'black')

        ax.set_xticks(range(len(classes)), labels=[str(c) for c in classes], rotation=45, ha='right')
        ax.set_yticks(range(len(classes)), labels=[str(c) for c in classes])
        ax.set_xlabel('Predicted label')
        ax.set_ylabel('True label')
        ax.set_title(SOURCE_NAMES.get(source, source))

    fig.tight_layout()

    for suffix in ('.png', '.pdf'):
        fig.savefig(path.with_suffix(suffix), dpi=300, bbox_inches='tight')

    plt.close(fig)


def _save_shap(fit: Dict[str, Any], classes: np.ndarray, max_samples: int, seed: int, path: Path) -> None:
    """Linear SHAP values of the test cases (two classes: positive class only; more: one per one-vs-rest model)."""
    import shap

    Zte = fit['Zte']

    if len(Zte) > max_samples:
        Zte = Zte[np.random.default_rng(seed).choice(len(Zte), max_samples, replace=False)]

    masker = shap.maskers.Independent(fit['Ztr'])
    models = [fit['model']] if len(classes) == 2 else fit['model'].estimators_
    values = np.stack([shap.LinearExplainer(m, masker).shap_values(Zte) for m in models], axis=-1)
    np.savez_compressed(path, values=values, data=Zte, names=np.array(fit['names']),
                        classes=classes[-1:] if len(classes) == 2 else classes)


def report(cfg: Dict[str, Any], manifest: pd.DataFrame, out_dir: Path) -> None:
    """Fit on the original training split, evaluate on the original test split, and plot."""
    rcfg = {'sources': ['radiomics', 'tda_stats'], 'n_bootstrap': 1000, 'shap_samples': 500,
            **(cfg.get('report') or {})}
    seed, mcfg = int(cfg['seed']), cfg['model']
    features_dir = out_dir / 'features'
    sources = [s for s in rcfg['sources'] if (features_dir / s / 'all.csv').exists()]

    if not sources:
        raise FileNotFoundError(f"No features/<source>/all.csv for {rcfg['sources']}; run tda/radiomics first.")

    tables = {s: pd.read_csv(features_dir / s / 'all.csv', dtype={'id': str}) for s in sources}

    labels = manifest.set_index('id')['label']
    classes = np.array(sorted(labels.unique()))

    if len(classes) == 2 and cfg.get('positive_label'):
        classes = np.array([c for c in classes if c != cfg['positive_label']] + [cfg['positive_label']])

    common = set(manifest['id']).intersection(*(set(t['id']) for t in tables.values()))
    cases = manifest[manifest['id'].isin(common)]
    train_ids = cases.loc[cases['original_split'] == 'train', 'id'].tolist()
    test_ids = cases.loc[cases['original_split'] == 'test', 'id'].tolist()
    shared = set(cases.loc[cases['id'].isin(train_ids), 'group']) & set(cases.loc[cases['id'].isin(test_ids), 'group'])

    if shared:
        log(f"Report: {len(shared)} group(s) in both the original train and test splits")

    log(f"Report: original split, {len(train_ids)} train / {len(test_ids)} test cases, sources {sources}")

    by_patient = bool(cfg['splits'].get('by_patient', False))
    fits = {s: _fit_source(tables[s], labels, manifest.set_index('id')['group'], train_ids, test_ids, classes,
                           mcfg, seed, by_patient) for s in sources}
    groups = cases.set_index('id').loc[test_ids, 'group'].to_numpy()
    boot = _bootstrap_indices(groups, int(rcfg['n_bootstrap']), seed)

    rows = []

    for source, fit in fits.items():
        point = _metrics(fit['y'], fit['prob'], classes)
        samples = pd.DataFrame([_metrics(fit['y'][idx], fit['prob'][idx], classes) for idx in boot
                                if len(np.unique(fit['y'][idx])) == len(classes)])

        for metric, value in point.items():
            rows.append({'source': source, 'metric': metric, 'value': value,
                         'ci_low': samples[metric].quantile(0.025), 'ci_high': samples[metric].quantile(0.975),
                         'C': fit['C'], 'n_features_used': len(fit['names'])})

    metrics = pd.DataFrame(rows)

    tests = []

    if 'radiomics' in fits:
        base = fits['radiomics']

        for source, fit in fits.items():
            if source == 'radiomics':
                continue

            if len(classes) == 2:
                a1, a2, p = delong_test(fit['y'] == 1, fit['prob'][:, 1], base['prob'][:, 1])
                tests.append({'source': source, 'baseline': 'radiomics', 'comparison': 'AUC, DeLong',
                              'auc_source': a1, 'auc_baseline': a2, 'p_value': p, 'significance': _stars(p)})
                continue

            for k, label in enumerate(classes):
                a1, a2, p = delong_test(fit['y'] == k, fit['prob'][:, k], base['prob'][:, k])
                tests.append({'source': source, 'baseline': 'radiomics', 'comparison': f'AUC {label} vs rest, DeLong',
                              'auc_source': a1, 'auc_baseline': a2, 'p_value': p, 'significance': _stars(p)})

            diffs = np.array([_auc(fit['y'][i], fit['prob'][i], len(classes)) - _auc(base['y'][i], base['prob'][i], len(classes))
                              for i in boot if len(np.unique(fit['y'][i])) == len(classes)])
            # Two-sided; +1 so that p is never 0 (at least 2 / (n + 1))
            p = min(1.0, 2 * (min((diffs <= 0).sum(), (diffs >= 0).sum()) + 1) / (len(diffs) + 1))
            tests.append({'source': source, 'baseline': 'radiomics', 'comparison': 'macro AUC, paired bootstrap',
                          'auc_source': _auc(fit['y'], fit['prob'], len(classes)),
                          'auc_baseline': _auc(base['y'], base['prob'], len(classes)),
                          'p_value': p, 'significance': _stars(p)})

    tests = pd.DataFrame(tests)

    # Table as in the manuscript: value [95% CI] per source; AUC p-value with stars
    table = metrics.assign(text=metrics.apply(lambda r: f"{r.value:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", axis=1))
    table = table.pivot(index='metric', columns='source', values='text')
    table = table.reindex([m for m in _TABLE_METRICS if m in table.index])
    table.columns = [SOURCE_NAMES.get(c, c) for c in table.columns]

    for row in tests.itertuples():
        if row.comparison.startswith(('AUC, DeLong', 'macro AUC')):
            table.loc['auc', f'p vs PyRadiomics ({SOURCE_NAMES.get(row.source, row.source)})'] = (
                f"{row.p_value:.3g}{row.significance}")

    report_dir = out_dir / 'report'
    write_csv(metrics, report_dir / 'metrics.csv')
    write_csv(table.reset_index().fillna(''), report_dir / 'metrics_table.csv')

    if len(tests):
        write_csv(tests, report_dir / 'auc_tests.csv')

    predictions = []

    for source, fit in fits.items():
        p = pd.DataFrame({'source': source, 'id': test_ids, 'label': classes[fit['y']],
                          'pred': classes[np.argmax(fit['prob'], axis=1)]})

        for k, label in enumerate(classes):
            p[f'prob_{label}'] = fit['prob'][:, k]

        predictions.append(p)

    write_csv(pd.concat(predictions, ignore_index=True), report_dir / 'predictions.csv')

    _plot_confusion_matrices(fits, classes, report_dir / 'confusion_matrices.png')

    for source, fit in fits.items():
        _save_shap(fit, classes, int(rcfg['shap_samples']), seed, report_dir / f'shap_{source}.npz')

    for source in sources:
        m = metrics[metrics['source'] == source].set_index('metric')
        log(f"  {source:>12}: " + ", ".join(f"{k} {m.loc[k, 'value']:.3f} [{m.loc[k, 'ci_low']:.3f}, {m.loc[k, 'ci_high']:.3f}]"
                                            for k in ('auc', 'accuracy', 'f1_macro')))

    for row in tests.itertuples():
        log(f"  {row.source} vs {row.baseline}, {row.comparison}: p = {row.p_value:.3g}{row.significance}")

    log(f"Report in {report_dir}")
