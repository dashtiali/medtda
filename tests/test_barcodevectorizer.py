"""
Tests for BarcodeVectorizer class.
"""

import pytest
import warnings
import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

from medtda import BarcodeVectorizer, FeatureExtractor


def _make_barcodes(seed, shift=0.0):
    """Create a barcode dictionary with H0 and H1 diagrams."""
    rng = np.random.default_rng(seed)
    out = {}
    for dim in ('H0', 'H1'):
        births = rng.uniform(0.0, 0.5, size=12) + shift
        out[dim] = np.column_stack((births, births + rng.uniform(0.05, 0.5, size=12)))
    return out


class TestBarcodeVectorizer:
    """Test BarcodeVectorizer fit/transform behaviour."""

    def test_fit_transform_shape_and_names(self):
        """Output shape matches feature names."""
        X = [_make_barcodes(s) for s in range(5)]
        vec = BarcodeVectorizer(vectorization_method=['PersStats', 'BettiCurve'])
        Xt = vec.fit_transform(X)
        assert Xt.shape == (5, vec.n_features_out_)
        names = vec.get_feature_names_out()
        assert len(names) == vec.n_features_out_
        assert any(n.startswith('PersStats_H0_') for n in names)
        assert any(n.startswith('BettiCurve_H1_') for n in names)

    def test_matches_feature_extractor(self):
        """Features match FeatureExtractor.fit_barcodes + vectorize_barcodes."""
        X = [_make_barcodes(s) for s in range(4)]
        vec = BarcodeVectorizer(vectorization_method='BettiCurve').fit(X)
        extractor = FeatureExtractor(vectorization_method='BettiCurve').fit_barcodes(X)
        expected = extractor.vectorize_barcodes(X[0])
        np.testing.assert_allclose(vec.transform(X[:1])[0], list(expected.values()))

    def test_fit_on_training_data_only(self):
        """Fitted ranges come from fit() data, not transform() data."""
        train = [_make_barcodes(s) for s in range(4)]
        test = [_make_barcodes(10, shift=5.0)]
        vec = BarcodeVectorizer(vectorization_method='BettiCurve').fit(train)
        sr_before = vec.extractor_.get_vectorization_params('BettiCurve')['sample_range']
        vec.transform(test)
        sr_after = vec.extractor_.get_vectorization_params('BettiCurve')['sample_range']
        assert sr_before == sr_after
        assert sr_before[1] < 5.0

    def test_no_warnings_after_fit(self):
        """Grid and learned methods do not warn once fitted."""
        X = [_make_barcodes(s) for s in range(4)]
        vec = BarcodeVectorizer(
            vectorization_method=['BettiCurve', 'PersImage', 'Atol', 'TemplateFunction']
        )
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            vec.fit_transform(X)
        assert not [w for w in recorded if 'is not set' in str(w.message)]

    def test_user_params_take_precedence(self):
        """A fixed sample_range given by the user is not replaced by fitting."""
        X = [_make_barcodes(s) for s in range(4)]
        vec = BarcodeVectorizer(
            vectorization_method='BettiCurve',
            vectorization_params={'BettiCurve': {'sample_range': [0.0, 2.0], 'resolution': 10}}
        ).fit(X)
        params = vec.extractor_.get_vectorization_params('BettiCurve')
        assert params['sample_range'] == [0.0, 2.0]
        assert vec.n_features_out_ == 2 * 10

    def test_random_state_reproducible(self):
        """Same random_state gives identical learned features."""
        X = [_make_barcodes(s) for s in range(6)]
        a = BarcodeVectorizer(vectorization_method='AdaptiveTemplate', random_state=4)
        b = BarcodeVectorizer(vectorization_method='AdaptiveTemplate', random_state=4)
        np.testing.assert_allclose(a.fit_transform(X), b.fit_transform(X))

    def test_not_fitted_raises(self):
        """transform() before fit() raises NotFittedError."""
        with pytest.raises(NotFittedError):
            BarcodeVectorizer().transform([_make_barcodes(0)])

    def test_empty_fit_raises(self):
        """fit() on an empty sequence raises ValueError."""
        with pytest.raises(ValueError, match="empty"):
            BarcodeVectorizer().fit([])

    def test_mismatched_dimensions_raises(self):
        """transform() raises if barcodes have different dimension keys."""
        vec = BarcodeVectorizer().fit([_make_barcodes(s) for s in range(3)])
        with pytest.raises(ValueError, match="homology dimensions"):
            vec.transform([{'H0': _make_barcodes(0)['H0']}])

    def test_sklearn_clone_and_pipeline(self):
        """Works with clone() and cross-validation in a Pipeline."""
        vec = BarcodeVectorizer(vectorization_method=['PersStats', 'BettiCurve'], random_state=2)
        cloned = clone(vec)
        assert cloned.get_params() == vec.get_params()

        X = [_make_barcodes(s) for s in range(10)] + \
            [_make_barcodes(100 + s, shift=0.3) for s in range(10)]
        y = np.array([0] * 10 + [1] * 10)
        model = make_pipeline(vec, LogisticRegression(max_iter=1000))
        scores = cross_val_score(model, X, y, cv=2)
        assert len(scores) == 2
        assert np.all(np.isfinite(scores))
