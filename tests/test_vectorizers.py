"""
Tests for vectorization methods.
"""

import pytest
import numpy as np
from medtda import vectorizers


@pytest.fixture
def sample_barcode():
    """Create a sample persistence barcode."""
    return np.array([
        [0.0, 1.0],
        [0.5, 2.0],
        [1.0, 3.0],
        [1.5, 2.5],
    ])


@pytest.fixture
def empty_barcode():
    """Create an empty barcode."""
    return np.array([]).reshape(0, 2)


class TestBettiCurve:
    """Tests for Betti curve vectorization."""

    def test_with_valid_barcode(self, sample_barcode):
        """Test Betti curve with valid barcode."""
        result = vectorizers.betti_curve(sample_barcode, resolution=50)
        assert result.shape == (50,)
        assert np.all(np.isfinite(result))

    def test_with_empty_barcode(self, empty_barcode):
        """Test Betti curve with empty barcode."""
        result = vectorizers.betti_curve(empty_barcode, resolution=50)
        assert result.shape == (50,)
        assert np.all(result == 0)


class TestEntropySummary:
    """Tests for entropy summary vectorization."""

    def test_with_valid_barcode(self, sample_barcode):
        """Test entropy summary with valid barcode."""
        result = vectorizers.entropy_summary(sample_barcode, resolution=50)
        assert result.shape == (50,)
        assert np.all(np.isfinite(result))

    def test_with_empty_barcode(self, empty_barcode):
        """Test entropy summary with empty barcode."""
        result = vectorizers.entropy_summary(empty_barcode, resolution=50)
        assert result.shape == (50,)
        assert np.all(result == 0)


class TestPersistenceImage:
    """Tests for persistence image vectorization."""

    def test_with_valid_barcode(self, sample_barcode):
        """Test persistence image with valid barcode."""
        result = vectorizers.persistence_image(sample_barcode, bandwidth=0.2, resolution=10)
        assert result.shape == (100,)  # 10x10 flattened
        assert np.all(np.isfinite(result))

    def test_with_empty_barcode(self, empty_barcode):
        """Test persistence image with empty barcode."""
        result = vectorizers.persistence_image(empty_barcode, resolution=10)
        assert result.shape == (100,)
        assert np.all(result == 0)


class TestPersistenceLandscape:
    """Tests for persistence landscape vectorization."""

    def test_with_valid_barcode(self, sample_barcode):
        """Test persistence landscape with valid barcode."""
        result = vectorizers.persistence_landscape(sample_barcode, resolution=50, num_landscapes=3)
        assert result.shape == (150,)  # 50 * 3
        assert np.all(np.isfinite(result))

    def test_with_empty_barcode(self, empty_barcode):
        """Test persistence landscape with empty barcode."""
        result = vectorizers.persistence_landscape(empty_barcode, resolution=50, num_landscapes=3)
        assert result.shape == (150,)
        assert np.all(result == 0)


class TestPersistenceLifespan:
    """Tests for persistence lifespan vectorization."""

    def test_with_valid_barcode(self, sample_barcode):
        """Test persistence lifespan with valid barcode."""
        result = vectorizers.persistence_lifespan(sample_barcode, resolution=50)
        assert result.shape == (50,)
        assert np.all(np.isfinite(result))

    def test_with_empty_barcode(self, empty_barcode):
        """Test persistence lifespan with empty barcode."""
        result = vectorizers.persistence_lifespan(empty_barcode, resolution=50)
        assert result.shape == (50,)
        assert np.all(result == 0)


class TestPersistenceSilhouette:
    """Tests for persistence silhouette vectorization."""

    def test_with_valid_barcode(self, sample_barcode):
        """Test persistence silhouette with valid barcode."""
        result = vectorizers.persistence_silhouette(sample_barcode, resolution=50, weight=1)
        assert result.shape == (50,)
        assert np.all(np.isfinite(result))

    def test_with_empty_barcode(self, empty_barcode):
        """Test persistence silhouette with empty barcode."""
        result = vectorizers.persistence_silhouette(empty_barcode, resolution=50)
        assert result.shape == (50,)
        assert np.all(result == 0)


class TestPersistenceStats:
    """Tests for persistence statistics vectorization."""

    def test_with_valid_barcode(self, sample_barcode):
        """Test persistence stats with valid barcode."""
        result = vectorizers.persistence_stats(sample_barcode)
        assert isinstance(result, dict)
        assert len(result) == 38  # 38 statistical features
        assert all(np.isfinite(v) for v in result.values())

    def test_with_empty_barcode(self, empty_barcode):
        """Test persistence stats with empty barcode."""
        result = vectorizers.persistence_stats(empty_barcode)
        assert isinstance(result, dict)
        assert len(result) == 38
        assert all(v == 0 for v in result.values())

    def test_statistics_are_meaningful(self, sample_barcode):
        """Test that computed statistics make sense."""
        result = vectorizers.persistence_stats(sample_barcode)
        # Check that bar count is correct
        assert result['count'] == len(sample_barcode)


class TestPersistenceTropicalCoordinates:
    """Tests for persistence tropical coordinates vectorization."""

    def test_with_valid_barcode(self, sample_barcode):
        """Test tropical coordinates with valid barcode."""
        result = vectorizers.persistence_tropical_coordinates(sample_barcode, r=20)
        assert result.shape == (7,)
        assert np.all(np.isfinite(result))

    def test_with_empty_barcode(self, empty_barcode):
        """Test tropical coordinates with empty barcode."""
        result = vectorizers.persistence_tropical_coordinates(empty_barcode)
        assert result.shape == (7,)
        assert np.all(result == 0)


class TestCarlssonCoordinates:
    """Tests for Carlsson algebraic coordinates vectorization."""

    def test_with_valid_barcode(self, sample_barcode):
        """Test Carlsson coordinates with valid barcode."""
        result = vectorizers.carlsson_coordinates(sample_barcode)
        assert result.shape == (5,)
        assert np.all(np.isfinite(result))

        # Verify exact algebraic formulas against sample_barcode
        b = sample_barcode[:, 0]
        d = sample_barcode[:, 1]
        l = d - b
        d_diff = np.max(d) - d
        expected = np.array([
            np.sum(b * l),
            np.sum(d_diff * l),
            np.sum((b ** 2) * (l ** 4)),
            np.sum((d_diff ** 2) * (l ** 4)),
            np.max(l),
        ])
        np.testing.assert_allclose(result, expected)

    def test_with_empty_barcode(self, empty_barcode):
        """Test Carlsson coordinates with empty barcode."""
        result = vectorizers.carlsson_coordinates(empty_barcode)
        assert result.shape == (5,)
        assert np.all(result == 0)

    def test_diagonal_only_barcode(self):
        """Test Carlsson coordinates when all points lie on diagonal."""
        diag = np.array([[1.0, 1.0], [2.0, 2.0]])
        result = vectorizers.carlsson_coordinates(diag)
        assert result.shape == (5,)
        assert np.all(result == 0)

    def test_num_coordinates_subset_and_validation(self, sample_barcode):
        """Test num_coordinates parameter and validation."""
        result = vectorizers.carlsson_coordinates(sample_barcode, num_coordinates=3)
        assert result.shape == (3,)
        with pytest.raises(ValueError):
            vectorizers.carlsson_coordinates(sample_barcode, num_coordinates=6)
        with pytest.raises(ValueError):
            vectorizers.carlsson_coordinates(sample_barcode, num_coordinates=0)


class TestComplexPolynomial:
    """Tests for complex polynomial vectorization."""

    @pytest.mark.parametrize("pol_type", ["R", "S", "T"])
    def test_with_valid_barcode(self, sample_barcode, pol_type):
        """Test complex polynomial with valid barcode and all polynomial types."""
        result = vectorizers.complex_polynomial(
            sample_barcode, threshold=5, polynomial_type=pol_type
        )
        assert result.shape == (10,)
        assert np.issubdtype(result.dtype, np.floating)
        assert np.all(np.isfinite(result))

    def test_with_empty_barcode(self, empty_barcode):
        """Test complex polynomial with empty barcode."""
        result = vectorizers.complex_polynomial(empty_barcode, threshold=6)
        assert result.shape == (12,)
        assert np.all(result == 0)

    def test_diagonal_only_barcode(self):
        """Test complex polynomial when all points lie on diagonal."""
        diag = np.array([[0.5, 0.5], [1.0, 1.0]])
        result = vectorizers.complex_polynomial(diag, threshold=4)
        assert result.shape == (8,)
        assert np.all(result == 0)

    def test_invalid_params_raise(self, sample_barcode):
        """Test validation of threshold and polynomial_type."""
        with pytest.raises(ValueError):
            vectorizers.complex_polynomial(sample_barcode, threshold=0)
        with pytest.raises(ValueError):
            vectorizers.complex_polynomial(sample_barcode, polynomial_type="X")


class TestPersistenceCurve:
    """Tests for the persistence curve framework (Chung & Lawson)."""

    # Example 1 of Chung & Lawson (2022)
    PAPER_DIAGRAM = np.array([[1, 2], [2, 4], [2, 4], [3, 5], [1, 5]], dtype=float)

    def test_paper_example_values(self):
        """Test the lifespan and Betti curves at t=2 from the paper's Example 1."""
        life = vectorizers.persistence_curve(
            self.PAPER_DIAGRAM, curve='life', resolution=5, sample_range=[0, 4]
        )
        betti = vectorizers.persistence_curve(
            self.PAPER_DIAGRAM, curve='betti', resolution=5, sample_range=[0, 4]
        )
        assert life[2] == pytest.approx(8.0)
        assert betti[2] == pytest.approx(3.0)

    def test_betti_matches_gudhi(self):
        """Test that the Betti curve agrees with GUDHI's BettiCurve."""
        from gudhi.representations import BettiCurve
        rng = np.random.default_rng(0)
        births = rng.uniform(0, 1, 200)
        barcode = np.column_stack((births, births + rng.exponential(0.2, 200)))
        result = vectorizers.persistence_curve(
            barcode, curve='betti', resolution=50, sample_range=[0, 2]
        )
        expected = BettiCurve(resolution=50, sample_range=[0, 2]).fit_transform([barcode])[0]
        np.testing.assert_allclose(result, expected)

    def test_weight_formulas(self):
        """Test psi for each curve at a filtration value where all points are alive."""
        barcode = np.array([[1.0, 3.0], [2.0, 6.0]])
        n, life, mid = 2, np.array([2.0, 4.0]), np.array([4.0, 8.0])
        pl, pm = life / life.sum(), mid / mid.sum()
        expected = {
            'betti': 2.0,
            'normalized_betti': 1.0,
            'betti_entropy': np.log(n),
            'life': 6.0,
            'normalized_life': 1.0,
            'life_entropy': -np.sum(pl * np.log(pl)),
            'midlife': 6.0,
            'normalized_midlife': 1.0,
            'midlife_entropy': -np.sum(pm * np.log(pm)),
        }
        for curve, value in expected.items():
            # Samples at 0, 1, 2, 3, ...; both bars are alive at t=2
            result = vectorizers.persistence_curve(
                barcode, curve=curve, resolution=7, sample_range=[0, 6]
            )
            assert result[2] == pytest.approx(value), curve

    def test_half_open_window(self):
        """Test that a bar counts at its birth but not at its death."""
        barcode = np.array([[1.0, 3.0]])
        result = vectorizers.persistence_curve(barcode, resolution=5, sample_range=[0, 4])
        np.testing.assert_allclose(result, [0, 1, 1, 0, 0])

    def test_gaussian_smoothing(self):
        """Test the Gaussian curve: smooth, and close to the hard curve for small sigma."""
        from scipy.stats import norm
        barcode = np.array([[1.0, 3.0], [2.0, 5.0]])
        t = np.linspace(0, 6, 61)
        result = vectorizers.persistence_curve(
            barcode, resolution=61, sample_range=[0, 6], sigma=0.5
        )
        expected = sum(
            norm.cdf((t - b) / 0.5) * norm.cdf((d - t) / 0.5) for b, d in barcode
        )
        np.testing.assert_allclose(result, expected)
        sharp = vectorizers.persistence_curve(
            barcode, resolution=61, sample_range=[0.05, 6.05], sigma=1e-6
        )
        hard = vectorizers.persistence_curve(
            barcode, resolution=61, sample_range=[0.05, 6.05]
        )
        np.testing.assert_allclose(sharp, hard, atol=1e-9)

    def test_empty_and_diagonal_barcode(self, empty_barcode):
        """Test zero output for empty or diagonal-only barcodes."""
        assert np.all(vectorizers.persistence_curve(
            empty_barcode, resolution=8, sample_range=[0, 1]) == 0)
        diag = np.array([[0.5, 0.5]])
        assert np.all(vectorizers.persistence_curve(
            diag, curve='life_entropy', resolution=8, sample_range=[0, 1]) == 0)

    def test_negative_midlife_warns_and_returns_zeros(self):
        """Test normalized midlife curves on negative filtration values."""
        barcode = np.array([[-5.0, -1.0], [-3.0, 2.0]])
        with pytest.warns(UserWarning, match="b \\+ d > 0"):
            result = vectorizers.persistence_curve(
                barcode, curve='midlife_entropy', resolution=6, sample_range=[-5, 2]
            )
        assert np.all(result == 0)
        plain = vectorizers.persistence_curve(
            barcode, curve='midlife', resolution=6, sample_range=[-5, 2]
        )
        assert np.any(plain != 0)

    def test_invalid_params_raise(self, sample_barcode):
        """Test validation of curve, resolution and sigma."""
        with pytest.raises(ValueError):
            vectorizers.persistence_curve(sample_barcode, curve='unknown')
        with pytest.raises(ValueError):
            vectorizers.persistence_curve(sample_barcode, resolution=0)
        with pytest.raises(ValueError):
            vectorizers.persistence_curve(sample_barcode, sigma=0)


class TestEulerCharacteristicCurve:
    """Tests for the Euler characteristic curve."""

    @pytest.mark.parametrize("shape, n_levels, connectivity", [
        ((30, 30), 8, 2),
        ((12, 12, 12), 6, 3),
    ])
    def test_matches_direct_euler_number(self, shape, n_levels, connectivity):
        """Test that the curve equals the Euler number of each sublevel set."""
        from skimage.measure import euler_number
        from medtda.ph_computer import compute_ph

        rng = np.random.default_rng(0)
        image = rng.integers(0, n_levels, shape).astype(float)
        ph, _ = compute_ph(image, construction='T')
        barcodes = {f'H{k}': ph[ph[:, 0] == k][:, 1:] for k in range(image.ndim)}

        # Sample below the image maximum, where infinite bars are capped
        levels = np.arange(n_levels - 1, dtype=float)
        result = vectorizers.euler_characteristic_curve(
            barcodes, resolution=len(levels), sample_range=[levels[0], levels[-1]]
        )
        expected = [euler_number(image <= t, connectivity=connectivity) for t in levels]
        np.testing.assert_allclose(result, expected)

    def test_alternating_sum_of_betti_curves(self, sample_barcode):
        """Test chi = beta_0 - beta_1 + beta_2 on a fixed grid."""
        barcodes = {'H0': sample_barcode, 'H1': sample_barcode[:3], 'H2': sample_barcode[:1]}
        kwargs = dict(resolution=20, sample_range=[0.0, 3.0])
        betti = {k: vectorizers.persistence_curve(v, **kwargs) for k, v in barcodes.items()}
        result = vectorizers.euler_characteristic_curve(barcodes, **kwargs)
        np.testing.assert_allclose(result, betti['H0'] - betti['H1'] + betti['H2'])

    def test_empty_barcodes(self, empty_barcode):
        """Test zero output when every dimension is empty."""
        result = vectorizers.euler_characteristic_curve(
            {'H0': empty_barcode, 'H1': empty_barcode}, resolution=6, sample_range=[0, 1]
        )
        assert result.shape == (6,)
        assert np.all(result == 0)

    def test_invalid_input_raises(self, sample_barcode):
        """Test validation of the barcode dictionary and resolution."""
        with pytest.raises(ValueError, match="dictionary of barcodes"):
            vectorizers.euler_characteristic_curve(sample_barcode)
        with pytest.raises(ValueError, match="'H0', 'H1'"):
            vectorizers.euler_characteristic_curve({'dim0': sample_barcode})
        with pytest.raises(ValueError):
            vectorizers.euler_characteristic_curve({'H0': sample_barcode}, resolution=0)

    def test_unset_range_warns(self, sample_barcode):
        """Test the per-image scaling warning when sample_range is not set."""
        with pytest.warns(UserWarning, match="sample_range"):
            vectorizers.euler_characteristic_curve({'H0': sample_barcode}, resolution=5)


class TestPersistenceCodebooks:
    """Tests for PBoW, sPBoW, PVLAD and sPVLAD (Zielinski et al., 2021)."""

    @staticmethod
    def _diagrams(n_diagrams=5, n_points=80, seed=0):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n_diagrams):
            births = rng.uniform(0, 1, n_points)
            out.append(np.column_stack((births, births + rng.exponential(0.2, n_points))))
        return out

    @staticmethod
    def _birth_persistence(barcode):
        return np.column_stack((barcode[:, 0], barcode[:, 1] - barcode[:, 0]))

    def test_pbow_and_pvlad_match_equations(self):
        """Test Eq. 1 (with sqrt/L2 normalization), Eq. 3 and Eq. 5."""
        train = self._diagrams()
        codebook = vectorizers.fit_persistence_codebook(train, kind='kmeans', n_words=4)
        points = self._birth_persistence(train[0])
        centers = codebook['centers']
        nearest = np.argmin(((points[:, None] - centers[None]) ** 2).sum(axis=2), axis=1)

        counts = np.bincount(nearest, minlength=4).astype(float)
        np.testing.assert_allclose(
            vectorizers.persistence_bow(train[0], n_words=4, codebook=codebook, normalize=False),
            counts,
        )
        expected = np.sqrt(counts) / np.linalg.norm(np.sqrt(counts))
        np.testing.assert_allclose(
            vectorizers.persistence_bow(train[0], n_words=4, codebook=codebook), expected
        )

        a, b = codebook['weight_range']
        w = np.clip((points[:, 1] - a) / (b - a), 0, 1)
        np.testing.assert_allclose(
            vectorizers.persistence_bow(
                train[0], n_words=4, codebook=codebook,
                weighted_assignment=True, normalize=False,
            ),
            np.bincount(nearest, weights=w, minlength=4),
        )

        residuals = np.array([
            (points[nearest == i] - centers[i]).sum(axis=0) for i in range(4)
        ]).ravel()
        np.testing.assert_allclose(
            vectorizers.persistence_vlad(train[0], n_words=4, codebook=codebook), residuals
        )

    def test_stable_variants_match_equations(self):
        """Test Eq. 4 (sPBoW) and Eq. 6 (sPVLAD) against scipy densities."""
        from scipy.stats import multivariate_normal

        train = self._diagrams()
        codebook = vectorizers.fit_persistence_codebook(train, kind='gmm', n_words=4)
        points = self._birth_persistence(train[0])
        dens = np.column_stack([
            multivariate_normal(codebook['centers'][i], codebook['covariances'][i]).pdf(points)
            for i in range(4)
        ])
        np.testing.assert_allclose(
            vectorizers.stable_persistence_bow(train[0], n_words=4, codebook=codebook),
            codebook['weights'] * dens.sum(axis=0),
        )

        gamma = codebook['weights'] * dens
        gamma /= gamma.sum(axis=1, keepdims=True)
        expected = np.array([
            gamma[:, i] @ (points - codebook['centers'][i]) for i in range(4)
        ]).ravel()
        np.testing.assert_allclose(
            vectorizers.stable_persistence_vlad(train[0], n_words=4, codebook=codebook),
            expected,
        )

    def test_weighted_sampling_skips_low_persistence(self):
        """Test that weighted sub-sampling only uses points above the 5% quantile."""
        train = self._diagrams()
        points = np.vstack([self._birth_persistence(bc) for bc in train])
        low = np.quantile(points[:, 1], 0.05)
        codebook = vectorizers.fit_persistence_codebook(
            train, kind='kmeans', n_words=len(points), n_samples=len(points)
        )
        # With one codeword per sampled point, the codewords are the sample
        assert np.all(codebook['centers'][:, 1] > low)
        assert len(codebook['centers']) < len(points)

    def test_fit_is_reproducible(self):
        """Test that the same random_state gives the same codebook."""
        train = self._diagrams()
        c1 = vectorizers.fit_persistence_codebook(train, kind='gmm', n_words=3, n_samples=100)
        c2 = vectorizers.fit_persistence_codebook(train, kind='gmm', n_words=3, n_samples=100)
        np.testing.assert_allclose(c1['centers'], c2['centers'])

    @pytest.mark.parametrize("method, size", [
        ('persistence_bow', 6), ('stable_persistence_bow', 6),
        ('persistence_vlad', 12), ('stable_persistence_vlad', 12),
    ])
    def test_small_codebook_is_zero_padded(self, method, size):
        """Test fixed output length when training has fewer points than words."""
        func = vectorizers.VECTORIZATION_METHODS[method]
        kind = 'gmm' if method.startswith('stable') else 'kmeans'
        tiny = [np.array([[0.0, 1.0], [0.2, 0.5], [0.3, 0.9]])]
        codebook = vectorizers.fit_persistence_codebook(
            tiny, kind=kind, n_words=6, weighted_sampling=False
        )
        assert len(codebook['centers']) == 3
        result = func(tiny[0], n_words=6, codebook=codebook)
        assert result.shape == (size,)
        assert np.all(np.isfinite(result))

    @pytest.mark.parametrize("method", [
        'persistence_bow', 'stable_persistence_bow',
        'persistence_vlad', 'stable_persistence_vlad',
    ])
    def test_unfitted_warns_and_empty_returns_zeros(self, method, sample_barcode, empty_barcode):
        """Test the single-barcode fallback warning and empty input."""
        func = vectorizers.VECTORIZATION_METHODS[method]
        with pytest.warns(UserWarning, match="'codebook' is not set"):
            result = func(sample_barcode, n_words=2)
        assert np.all(np.isfinite(result))
        assert np.all(func(empty_barcode, n_words=2) == 0)

    def test_wrong_codebook_kind_raises(self, sample_barcode):
        """Test that k-means and GMM codebooks are not mixed up."""
        train = self._diagrams()
        kmeans = vectorizers.fit_persistence_codebook(train, kind='kmeans', n_words=3)
        with pytest.raises(ValueError, match="needs a 'gmm' codebook"):
            vectorizers.stable_persistence_bow(sample_barcode, n_words=3, codebook=kmeans)

    def test_invalid_params_raise(self, sample_barcode):
        """Test validation of fitting arguments."""
        with pytest.raises(ValueError):
            vectorizers.fit_persistence_codebook([sample_barcode], kind='dbscan')
        with pytest.raises(ValueError):
            vectorizers.persistence_bow(sample_barcode, n_words=0)
        with pytest.raises(ValueError):
            vectorizers.persistence_vlad(sample_barcode, n_samples=0)
        assert vectorizers.fit_persistence_codebook([np.empty((0, 2))]) is None


class TestTopologicalVector:
    """Tests for topological vector vectorization."""

    @staticmethod
    def _reference(barcode, threshold):
        # The extra_gudhi copy follows the paper definition (pair value bounded
        # by both points' persistence); GUDHI 3.11 bounds it by only one point.
        from medtda.extra_gudhi import TopologicalVector
        return TopologicalVector(threshold=threshold).fit_transform([barcode])[0]

    def test_with_valid_barcode(self, sample_barcode):
        """Test output shape, order and finiteness."""
        result = vectorizers.topological_vector(sample_barcode, threshold=5)
        assert result.shape == (5,)
        assert np.issubdtype(result.dtype, np.floating)
        assert np.all(np.isfinite(result))
        assert np.all(np.diff(result) <= 0)

    @pytest.mark.parametrize("threshold", [1, 3, 10, 50])
    def test_matches_gudhi(self, threshold):
        """Test agreement with GUDHI's TopologicalVector."""
        rng = np.random.default_rng(0)
        births = rng.uniform(0, 1, 40)
        barcode = np.column_stack((births, births + rng.exponential(0.2, 40)))
        result = vectorizers.topological_vector(barcode, threshold=threshold)
        expected = self._reference(barcode, threshold)
        np.testing.assert_allclose(result, expected)

    def test_large_diagram_matches_gudhi(self):
        """Test that pruning to the most persistent points stays exact."""
        rng = np.random.default_rng(1)
        births = rng.uniform(0, 1, 1500)
        barcode = np.column_stack((births, births + rng.exponential(0.05, 1500)))
        result = vectorizers.topological_vector(barcode, threshold=20)
        expected = self._reference(barcode, 20)
        np.testing.assert_allclose(result, expected)

    def test_repeated_points_match_reference(self):
        """Test exactness when bars repeat, as in integer-valued images."""
        rng = np.random.default_rng(2)
        births = rng.integers(0, 6, 300).astype(float)
        barcode = np.column_stack((births, births + rng.integers(1, 4, 300)))
        result = vectorizers.topological_vector(barcode, threshold=30)
        expected = self._reference(barcode, 30)
        np.testing.assert_allclose(result, expected)

    def test_identical_points_give_zeros(self):
        """Test that pairs of identical points contribute zero."""
        barcode = np.tile([[10.0, 11.0]], (5000, 1))
        result = vectorizers.topological_vector(barcode, threshold=5)
        assert np.all(result == 0)

    def test_with_empty_barcode(self, empty_barcode):
        """Test topological vector with empty barcode."""
        result = vectorizers.topological_vector(empty_barcode, threshold=6)
        assert result.shape == (6,)
        assert np.all(result == 0)

    def test_few_points_are_zero_padded(self):
        """Test zero padding when there are fewer pairs than threshold."""
        barcode = np.array([[0.0, 1.0], [0.2, 0.8], [0.5, 0.5]])
        result = vectorizers.topological_vector(barcode, threshold=4)
        # Diagonal point is dropped; one pair remains: min(0.2, 0.5, 0.3) = 0.2
        np.testing.assert_allclose(result, [0.2, 0.0, 0.0, 0.0])

    def test_invalid_threshold_raises(self, sample_barcode):
        """Test validation of threshold."""
        for bad in (0, -1, 2.5, True):
            with pytest.raises(ValueError):
                vectorizers.topological_vector(sample_barcode, threshold=bad)


class TestAtol:
    """Tests for ATOL vectorization."""

    def test_fit_and_transform(self, sample_barcode):
        """Test fit_atol and atol with pre-fitted model without warning."""
        import warnings
        model = vectorizers.fit_atol([sample_barcode], n_clusters=2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = vectorizers.atol(sample_barcode, n_clusters=2, fitted_model=model)
        assert len(caught) == 0
        assert result.shape == (2,)
        assert np.all(np.isfinite(result))

    def test_unfitted_warns_and_empty_barcode(self, sample_barcode, empty_barcode):
        """Test unfitted warning and empty barcode handling."""
        with pytest.warns(UserWarning, match="fitted_model"):
            res = vectorizers.atol(sample_barcode, n_clusters=2)
        assert res.shape == (2,)

        model = vectorizers.fit_atol([sample_barcode], n_clusters=2)
        empty_res = vectorizers.atol(empty_barcode, n_clusters=2, fitted_model=model)
        assert empty_res.shape == (2,)
        assert np.all(empty_res == 0)

    def test_small_barcode_pads_to_n_clusters(self):
        """Test n_clusters > total points pads output cleanly."""
        tiny = np.array([[0.0, 1.0]])
        model = vectorizers.fit_atol([tiny], n_clusters=4)
        res = vectorizers.atol(tiny, n_clusters=4, fitted_model=model)
        assert res.shape == (4,)


class TestTemplateFunction:
    """Tests for Template Function (tent-grid) vectorization."""

    def test_fit_and_transform(self, sample_barcode):
        """Test fit_template_function and template_function."""
        import warnings
        fitted = vectorizers.fit_template_function([sample_barcode], d=4, padding=0.05)
        assert fitted is not None
        centers, delta = fitted
        assert centers.shape == (9, 2)  # (4-1)^2

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = vectorizers.template_function(
                sample_barcode, d=4, centers=centers, delta=delta
            )
        assert len(caught) == 0
        assert result.shape == (9,)
        assert np.all(np.isfinite(result))
        assert np.all(result >= 0)

    def test_unfitted_warns_and_empty(self, sample_barcode, empty_barcode):
        """Test unfitted warning and empty barcode handling."""
        with pytest.warns(UserWarning, match="centers"):
            res = vectorizers.template_function(sample_barcode, d=3)
        assert res.shape == (4,)

        fitted = vectorizers.fit_template_function([sample_barcode], d=3)
        assert fitted is not None
        empty_res = vectorizers.template_function(
            empty_barcode, d=3, centers=fitted[0], delta=fitted[1]
        )
        assert empty_res.shape == (4,)
        assert np.all(empty_res == 0)


class TestAdaptiveTemplate:
    """Tests for Adaptive Template System (ATS) vectorization."""

    def test_fit_and_transform(self, sample_barcode):
        """Test fit_adaptive_template and adaptive_template."""
        import warnings
        ellipses = vectorizers.fit_adaptive_template([sample_barcode], n_components=4)
        assert len(ellipses) <= 4

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = vectorizers.adaptive_template(
                sample_barcode, n_components=4, fitted_ellipses=ellipses
            )
        assert len(caught) == 0
        assert result.shape == (4,)
        assert np.all(np.isfinite(result))
        assert np.all(result >= 0)

    def test_unfitted_warns_and_empty(self, sample_barcode, empty_barcode):
        """Test unfitted warning and empty barcode handling."""
        with pytest.warns(UserWarning, match="fitted_ellipses"):
            res = vectorizers.adaptive_template(sample_barcode, n_components=3)
        assert res.shape == (3,)

        ellipses = vectorizers.fit_adaptive_template([sample_barcode], n_components=3)
        empty_res = vectorizers.adaptive_template(
            empty_barcode, n_components=3, fitted_ellipses=ellipses
        )
        assert empty_res.shape == (3,)
        assert np.all(empty_res == 0)


class TestVectorizationMethodsDict:
    """Tests for VECTORIZATION_METHODS dictionary."""

    def test_all_methods_present(self):
        """Test that all methods are in the dictionary."""
        expected_methods = {
            # Snake_case names
            'adaptive_template',
            'atol',
            'betti_curve',
            'carlsson_coordinates',
            'complex_polynomial',
            'entropy_summary',
            'euler_characteristic_curve',
            'persistence_curve',
            'persistence_image',
            'persistence_landscape',
            'persistence_lifespan',
            'persistence_silhouette',
            'persistence_bow',
            'persistence_stats',
            'persistence_tropical_coordinates',
            'persistence_vlad',
            'stable_persistence_bow',
            'stable_persistence_vlad',
            'template_function',
            'topological_vector',
            # PascalCase aliases for backward compatibility
            'AdaptiveTemplate',
            'Atol',
            'BettiCurve',
            'CarlssonCoordinates',
            'ComplexPolynomial',
            'EntropySummary',
            'EulerCharacteristicCurve',
            'PersCurve',
            'PersImage',
            'PersLandscape',
            'PersLifespan',
            'PersSilhouette',
            'PersBoW',
            'PersStats',
            'PersTropicalCoordinates',
            'PersVLAD',
            'StablePersBoW',
            'StablePersVLAD',
            'TemplateFunction',
            'TopologicalVector',
        }
        assert set(vectorizers.VECTORIZATION_METHODS.keys()) == expected_methods

    def test_methods_are_callable(self):
        """Test that all methods in dictionary are callable."""
        for method_name, method_func in vectorizers.VECTORIZATION_METHODS.items():
            assert callable(method_func), f"{method_name} is not callable"

    def test_aliases_point_to_same_functions(self):
        """Test that PascalCase aliases point to the same functions as snake_case names."""
        assert vectorizers.VECTORIZATION_METHODS['betti_curve'] is vectorizers.VECTORIZATION_METHODS['BettiCurve']
        assert vectorizers.VECTORIZATION_METHODS['carlsson_coordinates'] is vectorizers.VECTORIZATION_METHODS['CarlssonCoordinates']
        assert vectorizers.VECTORIZATION_METHODS['complex_polynomial'] is vectorizers.VECTORIZATION_METHODS['ComplexPolynomial']
        assert vectorizers.VECTORIZATION_METHODS['persistence_stats'] is vectorizers.VECTORIZATION_METHODS['PersStats']
        assert vectorizers.VECTORIZATION_METHODS['persistence_image'] is vectorizers.VECTORIZATION_METHODS['PersImage']
        assert vectorizers.VECTORIZATION_METHODS['persistence_landscape'] is vectorizers.VECTORIZATION_METHODS['PersLandscape']


class TestFixedRangeSupport:
    """Tests for shared sample_range / im_range parameters and warnings."""

    @pytest.mark.parametrize("method_name", [
        "betti_curve",
        "entropy_summary",
        "persistence_curve",
        "persistence_landscape",
        "persistence_lifespan",
        "persistence_silhouette",
    ])
    def test_sample_range_suppresses_warning_and_aligns_grid(self, method_name):
        """Providing sample_range avoids per-image scaling warnings and aligns bins."""
        func = vectorizers.VECTORIZATION_METHODS[method_name]
        small_bar = np.array([[10.0, 50.0], [15.0, 40.0]])
        large_bar = np.array([[0.0, 200.0], [10.0, 50.0]])

        with pytest.warns(UserWarning, match="sample_range"):
            func(small_bar, resolution=10)

        import warnings
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            v1 = func(small_bar, resolution=10, sample_range=[0.0, 200.0])
            v2 = func(large_bar, resolution=10, sample_range=[0.0, 200.0])

        assert not recorded
        assert v1.shape == v2.shape
        assert not np.allclose(v1, v2)

    def test_persistence_image_im_range(self):
        """Providing im_range avoids per-image scaling warnings for persistence_image."""
        small_bar = np.array([[10.0, 50.0]])
        with pytest.warns(UserWarning, match="im_range"):
            vectorizers.persistence_image(small_bar, resolution=5)

        import warnings
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            vec = vectorizers.persistence_image(
                small_bar, resolution=5, im_range=[0.0, 200.0, 0.0, 200.0]
            )
        assert not recorded
        assert vec.shape == (25,)

    def test_unset_range_warns_once_until_reset(self):
        """The per-image scaling warning is shown once per method until reset."""
        import warnings
        bar = np.array([[0.1, 0.5], [0.2, 0.9]])

        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            for _ in range(5):
                vectorizers.betti_curve(bar, resolution=10)
                vectorizers.persistence_image(bar, resolution=5)
        messages = [str(w.message) for w in recorded]
        assert sum('betti_curve' in m for m in messages) == 1
        assert sum('persistence_image' in m for m in messages) == 1

        vectorizers.reset_warnings()
        with pytest.warns(UserWarning, match="betti_curve"):
            vectorizers.betti_curve(bar, resolution=10)

    def test_invalid_range_length_raises(self, sample_barcode):
        """Invalid sample_range or im_range lengths raise ValueError."""
        with pytest.raises(ValueError, match="sample_range"):
            vectorizers.betti_curve(sample_barcode, sample_range=[0.0])
        with pytest.raises(ValueError, match="im_range"):
            vectorizers.persistence_image(sample_barcode, im_range=[0.0, 1.0])

    def test_persistence_image_auto_bandwidth(self):
        """bandwidth='auto' scales smoothly on large HU-like ranges."""
        hu_bar = np.array([[-1000.0, 200.0], [-500.0, 100.0], [0.0, 150.0]])
        vec = vectorizers.persistence_image(
            hu_bar,
            bandwidth="auto",
            resolution=20,
            im_range=[-1000.0, 200.0, 0.0, 1200.0],
        )
        assert vec.shape == (400,)
        assert np.all(np.isfinite(vec))
        assert np.count_nonzero(vec) > 50

        with pytest.raises(ValueError, match="bandwidth"):
            vectorizers.persistence_image(hu_bar, bandwidth="invalid", im_range=[0, 1, 0, 1])
