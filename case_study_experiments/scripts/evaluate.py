"""
Classification on the repeated splits and paired comparison with PyRadiomics.

All steps (imputation, feature filters, scaling, choice of C, logistic
regression) are fitted on the training cases only. Outputs are in evaluation/.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import log, write_csv
from dataset_preparation.splits import patient_folds

_METRICS = ['auc', 'accuracy', 'balanced_accuracy', 'f1_macro', 'precision_macro', 'recall_macro']


class FeatureFilter(BaseEstimator, TransformerMixin):
    """Low-variance and outcome-aware correlation filter, fitted on training data."""

    def __init__(self, variance_threshold: float = 0.01, correlation_threshold: float = 0.9):
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'FeatureFilter':
        X = np.asarray(X, dtype=float)
        keep = np.flatnonzero(X.var(axis=0) >= self.variance_threshold)
        Xk = X[:, keep]

        # Outcome score: max over classes of |corr(feature, 1[y == class])|
        Z = (Xk - Xk.mean(axis=0)) / Xk.std(axis=0)
        scores = np.zeros(len(keep))

        for label in np.unique(y):
            indicator = (y == label).astype(float)
            indicator = (indicator - indicator.mean()) / indicator.std()
            scores = np.maximum(scores, np.abs(Z.T @ indicator / len(y)))

        corr = np.abs(np.corrcoef(Xk, rowvar=False)) if len(keep) > 1 else np.zeros((len(keep),) * 2)
        corr = np.nan_to_num(np.atleast_2d(corr))
        dropped = np.zeros(len(keep), dtype=bool)

        for j in range(len(keep)):
            for i in np.flatnonzero(corr[:j, j] > self.correlation_threshold):
                if dropped[i] or dropped[j]:
                    continue

                dropped[j if scores[i] >= scores[j] else i] = True

        self.support_ = keep[~dropped]

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float)[:, self.support_]


def _preprocess(mcfg: Dict[str, Any]) -> Pipeline:
    return Pipeline([
        ('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('filter', FeatureFilter(mcfg['low_variance_threshold'], mcfg['correlation_threshold'])),
        ('scale', StandardScaler()),
    ])


def _classifier(c: float, n_classes: int) -> Any:
    model = LogisticRegression(penalty='l2', C=c, solver='lbfgs', max_iter=5000)

    return OneVsRestClassifier(model) if n_classes > 2 else model


def _auc(y: np.ndarray, prob: np.ndarray, n_classes: int) -> float:
    """AUC for class codes 0..n_classes-1 (macro one-vs-rest for more than two)."""
    if n_classes == 2:
        return float(roc_auc_score(y == 1, prob[:, 1]))

    return float(roc_auc_score(y, prob, multi_class='ovr', average='macro', labels=np.arange(n_classes)))


def _select_c(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_classes: int, mcfg: Dict[str, Any],
              seed: int, by_patient: bool) -> float:
    """C with the best mean inner-CV AUC (folds grouped by patient); preprocessing refitted in each fold."""
    grid = [float(c) for c in mcfg['c_grid']]
    aucs = np.zeros((len(grid), int(mcfg['inner_folds'])))

    for k, (tr, va) in enumerate(patient_folds(y, groups, int(mcfg['inner_folds']), seed, by_patient)):
        prep = _preprocess(mcfg).fit(X[tr], y[tr])
        Xtr, Xva = prep.transform(X[tr]), prep.transform(X[va])

        for g, c in enumerate(grid):
            model = _classifier(c, n_classes).fit(Xtr, y[tr])
            aucs[g, k] = _auc(y[va], model.predict_proba(Xva), n_classes)

    return grid[int(np.argmax(aucs.mean(axis=1)))]


def _run_repeat(source: str, r: int, features: pd.DataFrame, labels: pd.Series, groups: pd.Series,
                train_ids: List[str], test_ids: List[str], classes: np.ndarray, mcfg: Dict[str, Any],
                seed: int, by_patient: bool) -> Tuple[Dict[str, Any], pd.DataFrame]:
    X = features.set_index('id').apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    Xtr, Xte = X.loc[train_ids].to_numpy(), X.loc[test_ids].to_numpy()
    # Class codes 0..k-1 in the order of `classes` (the positive class last)
    code = {label: k for k, label in enumerate(classes)}
    ytr = labels.loc[train_ids].map(code).to_numpy()
    yte_code = labels.loc[test_ids].map(code).to_numpy()
    yte = classes[yte_code]

    c = _select_c(Xtr, ytr, groups.loc[train_ids].to_numpy(), len(classes), mcfg, seed + r, by_patient)
    prep = _preprocess(mcfg).fit(Xtr, ytr)
    model = _classifier(c, len(classes)).fit(prep.transform(Xtr), ytr)
    prob = model.predict_proba(prep.transform(Xte))
    pred = classes[np.argmax(prob, axis=1)]

    row: Dict[str, Any] = {
        'source': source, 'repeat': r, 'n_train': len(train_ids), 'n_test': len(test_ids),
        'n_features': X.shape[1], 'n_features_used': len(prep.named_steps['filter'].support_), 'C': c,
        'auc': _auc(yte_code, prob, len(classes)),
        'accuracy': accuracy_score(yte, pred),
        'balanced_accuracy': balanced_accuracy_score(yte, pred),
        'f1_macro': f1_score(yte, pred, average='macro'),
        'precision_macro': precision_score(yte, pred, average='macro', zero_division=0),
        'recall_macro': recall_score(yte, pred, average='macro'),
    }

    for k, label in enumerate(classes):
        row[f'recall_{label}'] = recall_score(yte == label, pred == label)

        if len(classes) > 2:
            row[f'auc_{label}'] = roc_auc_score(yte == label, prob[:, k])

    if len(classes) == 2:
        row['sensitivity'], row['specificity'] = row[f'recall_{classes[1]}'], row[f'recall_{classes[0]}']

    predictions = pd.DataFrame({'source': source, 'repeat': r, 'id': test_ids, 'label': yte, 'pred': pred})

    for k, label in enumerate(classes):
        predictions[f'prob_{label}'] = prob[:, k]

    return row, predictions


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind='mergesort')
    z = x[order]
    ranks = np.empty(len(x))
    i = 0

    while i < len(x):
        j = i

        while j < len(x) and z[j] == z[i]:
            j += 1

        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j

    out = np.empty(len(x))
    out[order] = ranks

    return out


def delong_test(positive: np.ndarray, score1: np.ndarray, score2: np.ndarray) -> Tuple[float, float, float]:
    """
    DeLong test of two correlated AUCs on the same cases (fast version of
    Sun and Xu, 2014). Returns (auc1, auc2, two-sided p-value).
    """
    positive = np.asarray(positive, dtype=bool)
    m, n = positive.sum(), (~positive).sum()
    aucs, v10, v01 = [], [], []

    for s in (np.asarray(score1, float), np.asarray(score2, float)):
        sx, sy = s[positive], s[~positive]
        tx, ty, tz = _midrank(sx), _midrank(sy), _midrank(np.concatenate([sx, sy]))
        aucs.append(tz[:m].sum() / (m * n) - (m + 1) / (2 * n))
        v10.append((tz[:m] - tx) / n)
        v01.append(1 - (tz[m:] - ty) / m)

    cov = np.cov(np.vstack(v10)) / m + np.cov(np.vstack(v01)) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]

    if var <= 0:
        return aucs[0], aucs[1], 1.0

    z = (aucs[0] - aucs[1]) / np.sqrt(var)

    return aucs[0], aucs[1], float(2 * stats.norm.sf(abs(z)))


def corrected_resampled_ttest(diffs: np.ndarray, n_train: float, n_test: float) -> Tuple[float, float]:
    """Nadeau and Bengio (2003) corrected t-test for repeated train/test splits; returns (t, p)."""
    diffs = np.asarray(diffs, dtype=float)
    k = len(diffs)
    var = diffs.var(ddof=1)

    if k < 2 or var == 0:
        return np.nan, np.nan

    t = diffs.mean() / np.sqrt((1 / k + n_test / n_train) * var)

    return float(t), float(2 * stats.t.sf(abs(t), df=k - 1))


def _load_features(source_dir: Path, r: int) -> pd.DataFrame:
    path = source_dir / 'all.csv'

    if not path.exists():
        path = source_dir / f'repeat_{r:02d}.csv'

    return pd.read_csv(path, dtype={'id': str})


def evaluate(cfg: Dict[str, Any], manifest: pd.DataFrame, splits: pd.DataFrame, out_dir: Path,
             n_jobs: int, sources: Optional[List[str]] = None) -> None:
    """Evaluate every feature source on every repeat and compare them."""
    features_dir = out_dir / 'features'
    available = sorted(p.name for p in features_dir.iterdir() if p.is_dir()) if features_dir.exists() else []
    sources = [s for s in (sources or available) if s in available]

    if not sources:
        raise FileNotFoundError(f"No features in {features_dir}; run the tda/radiomics steps first.")

    seed, mcfg = int(cfg['seed']), cfg['model']
    labels, groups = manifest.set_index('id')['label'], manifest.set_index('id')['group']
    by_patient = bool(cfg['splits'].get('by_patient', False))
    classes = np.array(sorted(labels.unique()))

    if len(classes) == 2 and cfg.get('positive_label'):
        positive = cfg['positive_label']
        classes = np.array([c for c in classes if c != positive] + [positive])

    repeats = sorted(splits['repeat'].unique())

    # Paired comparisons need the same cases in every source
    common = set(manifest['id'])

    for source in sources:
        common &= set(_load_features(features_dir / source, repeats[0])['id'])

    left_out = sorted(set(manifest['id']) - common)

    if left_out:
        log(f"Evaluation: {len(left_out)} case(s) missing in some source are left out: {left_out[:10]}")

    jobs = []

    for source in sources:
        for r in repeats:
            split = splits[(splits['repeat'] == r) & splits['id'].isin(common)]
            train_ids = split.loc[split['split'] == 'train', 'id'].tolist()
            test_ids = split.loc[split['split'] == 'test', 'id'].tolist()
            jobs.append((source, r, train_ids, test_ids))

    log(f"Evaluating {len(sources)} source(s) x {len(repeats)} repeats, classes {[str(c) for c in classes]} (n_jobs={n_jobs})")
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_run_repeat)(source, r, _load_features(features_dir / source, r), labels, groups, tr, te,
                             classes, mcfg, seed, by_patient)
        for source, r, tr, te in jobs
    )

    eval_dir = out_dir / 'evaluation'
    metrics = pd.DataFrame([row for row, _ in results])
    predictions = pd.concat([p for _, p in results], ignore_index=True)
    write_csv(metrics, eval_dir / 'metrics_per_repeat.csv')
    write_csv(predictions, eval_dir / 'predictions.csv')

    metric_cols = [c for c in metrics.columns if c in _METRICS or c.startswith(('recall_', 'auc_'))
                   or c in ('sensitivity', 'specificity', 'n_features_used')]
    summary = (metrics.melt(id_vars='source', value_vars=metric_cols, var_name='metric')
               .groupby(['source', 'metric'])['value']
               .agg(mean='mean', sd='std', p2_5=lambda v: v.quantile(0.025), p97_5=lambda v: v.quantile(0.975))
               .reset_index())
    write_csv(summary, eval_dir / 'summary.csv')

    if 'radiomics' in sources:
        rows = []
        base = metrics[metrics['source'] == 'radiomics'].set_index('repeat')

        for source in sources:
            if source == 'radiomics':
                continue

            other = metrics[metrics['source'] == source].set_index('repeat')

            for metric in _METRICS:
                diffs = (other[metric] - base[metric]).loc[repeats].to_numpy()
                t, p_t = corrected_resampled_ttest(diffs, other['n_train'].mean(), other['n_test'].mean())
                p_w = stats.wilcoxon(diffs).pvalue if np.any(diffs != 0) else 1.0
                rows.append({'source': source, 'baseline': 'radiomics', 'metric': metric,
                             'mean_source': other[metric].mean(), 'mean_baseline': base[metric].mean(),
                             'mean_diff': diffs.mean(), 'sd_diff': diffs.std(ddof=1),
                             'corrected_t': t, 'p_corrected_t': p_t, 'p_wilcoxon': float(p_w)})

        write_csv(pd.DataFrame(rows), eval_dir / 'comparisons.csv')

        if len(classes) == 2:
            rows = []
            prob_col = f'prob_{classes[1]}'
            base_pred = predictions[predictions['source'] == 'radiomics'].set_index(['repeat', 'id'])

            for source in sources:
                if source == 'radiomics':
                    continue

                pred = predictions[predictions['source'] == source].set_index(['repeat', 'id'])

                for r in repeats:
                    a, b = pred.loc[r], base_pred.loc[r].loc[pred.loc[r].index]
                    auc1, auc2, p = delong_test(a['label'] == classes[1], a[prob_col], b[prob_col])
                    rows.append({'source': source, 'baseline': 'radiomics', 'repeat': r,
                                 'auc_source': auc1, 'auc_baseline': auc2, 'p_delong': p})

            write_csv(pd.DataFrame(rows), eval_dir / 'delong_per_repeat.csv')

    for source in sources:
        s = summary[(summary['source'] == source) & summary['metric'].isin(['auc', 'accuracy', 'f1_macro'])]
        log(f"  {source:>20}: " + ", ".join(f"{m.metric} {m.mean:.3f} +/- {m.sd:.3f}" for m in s.itertuples()))

    log(f"Results in {eval_dir}")
