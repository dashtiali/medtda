"""Tests for diagram distances and kernels (medtda.distances)."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from medtda.distances import (
    DISTANCES,
    KERNELS,
    DiagramKernel,
    diagram_distance,
    diagram_kernel,
    pairwise_diagram_distances,
)


def _barcodes(n, seed=0):
    rng = np.random.default_rng(seed)
    return [{'H0': np.sort(rng.random((20, 2)), axis=1),
             'H1': np.sort(rng.random((8, 2)), axis=1)} for _ in range(n)]


class TestDistances:
    """Tests for diagram_distance() and pairwise_diagram_distances()."""

    D1 = np.array([[0.0, 1.0], [0.2, 0.5]])
    D2 = np.array([[0.0, 1.1]])

    def test_hand_computed_values(self):
        """Test bottleneck and Wasserstein on a small example."""
        # Match (0, 1) with (0, 1.1) at cost 0.1; send (0.2, 0.5) to the diagonal at 0.15
        assert diagram_distance(self.D1, self.D2, 'bottleneck') == pytest.approx(0.15)
        assert diagram_distance(self.D1, self.D2, 'wasserstein') == pytest.approx(0.25)
        assert diagram_distance(self.D1, self.D2, 'wasserstein', order=2) == pytest.approx(
            np.sqrt(0.1 ** 2 + 0.15 ** 2)
        )

    def test_sliced_wasserstein_matches_gudhi(self):
        """Test the sliced Wasserstein distance against GUDHI directly."""
        from gudhi.representations import SlicedWassersteinDistance
        expected = SlicedWassersteinDistance(num_directions=10).fit([self.D1]).transform([self.D2])[0, 0]
        assert diagram_distance(self.D1, self.D2, 'sliced_wasserstein') == pytest.approx(expected)

    @pytest.mark.parametrize("metric", DISTANCES)
    def test_identity_and_diagonal_points(self, metric):
        """Test zero distance to itself, also after adding diagonal points."""
        with_diag = np.vstack([self.D1, [[0.3, 0.3]]])
        assert diagram_distance(self.D1, with_diag, metric) == pytest.approx(0.0, abs=1e-12)

    def test_pairwise_matrix_and_key_sum(self):
        """Test symmetry, zero diagonal, X/Y shapes and the sum over keys."""
        X = _barcodes(4)
        D = pairwise_diagram_distances(X, metric='bottleneck')
        assert D.shape == (4, 4) and np.allclose(D, D.T) and np.all(np.diag(D) == 0)
        per_key = sum(pairwise_diagram_distances(X, metric='bottleneck', keys=[k]) for k in ('H0', 'H1'))
        np.testing.assert_allclose(D, per_key)
        assert pairwise_diagram_distances(X[:2], X, metric='wasserstein').shape == (2, 4)
        plain = pairwise_diagram_distances([x['H1'] for x in X], metric='bottleneck')
        np.testing.assert_allclose(plain, pairwise_diagram_distances(X, metric='bottleneck', keys=['H1']))

    def test_invalid_inputs_raise(self):
        """Test validation."""
        with pytest.raises(ValueError):
            diagram_distance(self.D1, self.D2, 'hausdorff')
        X = _barcodes(2)
        with pytest.raises(ValueError, match="missing key"):
            pairwise_diagram_distances(X, keys=['H2'])
        with pytest.raises(ValueError, match="Mix"):
            pairwise_diagram_distances([X[0], self.D1])


class TestKernels:
    """Tests for diagram_kernel() and DiagramKernel."""

    @pytest.mark.parametrize("kernel", KERNELS)
    def test_symmetric_positive_semidefinite(self, kernel):
        """Test the Gram matrix of every kernel."""
        K = diagram_kernel(_barcodes(6), kernel=kernel)
        assert K.shape == (6, 6)
        np.testing.assert_allclose(K, K.T, atol=1e-10)
        assert np.linalg.eigvalsh((K + K.T) / 2).min() > -1e-8

    def test_matches_gudhi_and_cross_shape(self):
        """Test agreement with GUDHI for one key and the X/Y shape."""
        from gudhi.representations import SlicedWassersteinKernel
        X, Y = _barcodes(3), _barcodes(5, seed=1)
        expected = SlicedWassersteinKernel(num_directions=10, bandwidth=0.5).fit(
            [y['H1'] for y in Y]).transform([x['H1'] for x in X])
        got = diagram_kernel(X, Y, kernel='sliced_wasserstein', keys=['H1'], bandwidth=0.5)
        np.testing.assert_allclose(got, expected)

    def test_empty_diagrams_and_invalid_params(self):
        """Test empty diagrams and parameter validation."""
        X = _barcodes(2)
        X.append({'H0': np.empty((0, 2)), 'H1': np.empty((0, 2))})
        assert np.all(np.isfinite(diagram_kernel(X, kernel='persistence_scale_space')))
        with pytest.raises(ValueError, match="Unknown parameter"):
            diagram_kernel(X, kernel='persistence_scale_space', n_directions=3)
        with pytest.raises(ValueError):
            diagram_kernel(X, kernel='rbf')

    def test_empty_diagrams_give_exact_values(self):
        """Test kernels with empty diagrams: no spurious terms from padding."""
        from gudhi.representations import PersistenceFisherKernel, SlicedWassersteinKernel
        D = np.array([[0.0, 1.0], [0.2, 0.5]])
        E = np.empty((0, 2))
        X = [{'H1': D}, {'H1': E}, {'H1': E}]
        for kernel in ('persistence_weighted_gaussian', 'persistence_scale_space'):
            K = diagram_kernel(X, kernel=kernel)
            assert K[0, 0] > 0
            assert np.all(K[1:, :] == 0) and np.all(K[:, 1:] == 0)
        K = diagram_kernel(X, kernel='persistence_fisher')
        assert K[0, 1] == pytest.approx(PersistenceFisherKernel().fit([E]).transform([D])[0, 0])
        np.testing.assert_allclose(K, K.T)
        np.testing.assert_allclose(K[1:, 1:], 1.0)
        K = diagram_kernel(X, kernel='sliced_wasserstein')
        assert K[0, 1] == pytest.approx(SlicedWassersteinKernel().fit([E]).transform([D])[0, 0])
        np.testing.assert_allclose(K[1:, 1:], 1.0)

    def test_sklearn_pipeline_with_precomputed_svm(self):
        """Test DiagramKernel + SVC(kernel='precomputed') in cross-validation."""
        rng = np.random.default_rng(2)
        X, y = [], []
        for i in range(24):
            label = i % 2
            n_loops = 2 if label else 8  # classes differ in their H1 diagrams
            births = rng.random(n_loops) * 0.3
            X.append({'H0': np.column_stack((rng.random(10) * 0.1, 0.2 + rng.random(10))),
                      'H1': np.column_stack((births, births + 0.2 + 0.3 * label + 0.05 * rng.random(n_loops)))})
            y.append(label)
        model = make_pipeline(
            DiagramKernel('sliced_wasserstein', keys=['H1'], kernel_params={'bandwidth': 0.5}),
            SVC(kernel='precomputed'),
        )
        scores = cross_val_score(model, X, np.array(y), cv=3)
        assert scores.mean() > 0.8
        clone(model)

    def test_transform_before_fit_raises(self):
        """Test the fitted check."""
        from sklearn.exceptions import NotFittedError
        with pytest.raises(NotFittedError):
            DiagramKernel().transform(_barcodes(1))
