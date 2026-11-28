"""Tests for BIG-Laplacian spectral features (medtda.spectral)."""

import numpy as np
import pytest

from medtda import FeatureExtractor
from medtda.ph_computer import compute_ph
from medtda.preprocessor import Preprocessor
from medtda.spectral import (
    _smallest_nonzero_eigenvalues,
    big_laplacians,
    spectral_features,
)


def _ph_betti(image, c):
    """Betti numbers of {image <= c} from Med-TDA's PH (T-construction)."""
    ph, _ = compute_ph(image, construction='T')
    return [int(np.sum((ph[:, 0] == d) & (ph[:, 1] <= c) & (ph[:, 2] > c)))
            for d in range(image.ndim)]


class TestBigLaplacians:
    """Tests for the Laplacian construction."""

    def test_square_matches_closed_form_spectra(self):
        """Test Dirichlet (L0) and Neumann (top) eigenvalues of a full square."""
        n = 10
        l0, l_top = big_laplacians(np.ones((n, n), dtype=bool))
        k = np.arange(1, 4)
        theta = np.pi / (2 * (n + 1))
        ev0, z0 = _smallest_nonzero_eigenvalues(l0, 3)
        ev_top, z_top = _smallest_nonzero_eigenvalues(l_top, 3)
        # Dirichlet: 4 sin^2(i theta) + 4 sin^2(j theta), i, j >= 1
        dirichlet = sorted(4 * np.sin(i * theta) ** 2 + 4 * np.sin(j * theta) ** 2
                           for i in range(1, n + 1) for j in range(1, n + 1))
        # Neumann on the (n+1) x (n+1) face grid: i, j >= 0, excluding (0, 0)
        neumann = sorted(4 * np.sin(i * theta) ** 2 + 4 * np.sin(j * theta) ** 2
                         for i in range(n + 1) for j in range(n + 1))[1:]
        np.testing.assert_allclose(ev0, dirichlet[:3])
        np.testing.assert_allclose(ev_top, neumann[:3])
        assert (z0, z_top) == (0, 1)
        assert len(k) == 3

    @pytest.mark.parametrize("ndim, size, n_trials", [(2, 12, 25), (3, 6, 10)])
    def test_zero_eigenvalues_match_ph_betti0(self, ndim, size, n_trials):
        """Test that the top Laplacian's zero count equals beta_0 from PH."""
        rng = np.random.default_rng(ndim)
        for _ in range(n_trials):
            image = rng.integers(0, 6, (size,) * ndim).astype(float)
            c = float(rng.integers(0, 5))
            l0, l_top = big_laplacians(image <= c)
            _, z0 = _smallest_nonzero_eigenvalues(l0, 1)
            _, z_top = _smallest_nonzero_eigenvalues(l_top, 1)
            assert z0 == 0
            assert z_top == _ph_betti(image, c)[0]

    def test_large_block_uses_sparse_solver(self):
        """Test that the sparse path agrees with the dense eigensolver."""
        rng = np.random.default_rng(0)
        region = rng.random((30, 30)) < 0.85
        l0, _ = big_laplacians(region)
        assert l0.shape[0] > 400
        ev, _ = _smallest_nonzero_eigenvalues(l0, 4)
        dense = np.sort(np.linalg.eigvalsh(l0.toarray()))
        np.testing.assert_allclose(ev, dense[:4], rtol=1e-8)

    def test_invalid_dimension_raises(self):
        """Test that only 2D and 3D regions are accepted."""
        with pytest.raises(ValueError):
            big_laplacians(np.ones(5, dtype=bool))


class TestSpectralFeatures:
    """Tests for spectral_features()."""

    def test_feature_names_and_count(self):
        """Test the naming scheme and number of features."""
        image = np.random.default_rng(0).random((12, 12))
        feats = spectral_features(image, n_isovalues=3, n_eigenvalues=2, value_range=[0, 1])
        assert len(feats) == 3 * (1 + 2 + 2)
        assert list(feats)[:5] == [
            'big_laplacian_c0_betti0', 'big_laplacian_c0_L0_e0', 'big_laplacian_c0_L0_e1',
            'big_laplacian_c0_Ltop_e0', 'big_laplacian_c0_Ltop_e1',
        ]

    def test_betti0_follows_isovalues(self):
        """Test beta_0 at each isovalue against PH."""
        rng = np.random.default_rng(1)
        image = rng.integers(0, 5, (14, 14)).astype(float)
        # Stay below the image maximum, where PH caps the essential class
        feats = spectral_features(image, n_isovalues=4, value_range=[0, 3])
        for i, c in enumerate(np.linspace(0, 3, 4)):
            assert feats[f'big_laplacian_c{i}_betti0'] == _ph_betti(image, c)[0]

    def test_mask_restricts_region(self):
        """Test that pixels outside the mask never join the region."""
        image = np.zeros((10, 10))
        mask = np.zeros((10, 10), dtype=bool)
        mask[2:5, 2:5] = True
        mask[6:9, 6:9] = True
        feats = spectral_features(image, mask=mask, n_isovalues=1, value_range=[0, 0])
        assert feats['big_laplacian_c0_betti0'] == 2

    def test_superlevel_uses_upper_sets(self):
        """Test that superlevel regions are {f >= c}."""
        image = np.zeros((9, 9))
        image[1:4, 1:4] = 1.0
        image[5:8, 5:8] = 1.0
        sub = spectral_features(image, n_isovalues=1, value_range=[0.5, 0.5])
        sup = spectral_features(image, n_isovalues=1, value_range=[0.5, 0.5],
                                filtration='superlevel')
        assert sub['big_laplacian_c0_betti0'] == 1
        assert sup['big_laplacian_c0_betti0'] == 2

    def test_empty_region_gives_zeros(self):
        """Test zero features below the image minimum."""
        image = np.ones((8, 8))
        feats = spectral_features(image, n_isovalues=2, value_range=[0, 0.5])
        assert all(v == 0 for v in feats.values())

    def test_unset_range_warns(self):
        """Test the per-image range warning."""
        with pytest.warns(UserWarning, match="value_range"):
            spectral_features(np.random.default_rng(0).random((8, 8)), n_isovalues=2)

    def test_max_cells_downsamples_with_warning(self):
        """Test downsampling of large ROIs."""
        image = np.random.default_rng(0).random((40, 40))
        with pytest.warns(UserWarning, match="max_cells"):
            feats = spectral_features(image, n_isovalues=2, value_range=[0, 1], max_cells=400)
        assert len(feats) == 2 * 11

    @pytest.mark.parametrize("kwargs", [
        {'n_isovalues': 0}, {'n_eigenvalues': 0}, {'filtration': 'other'},
        {'value_range': [0, 1, 2]}, {'mask': np.ones((3, 3))},
    ])
    def test_invalid_arguments_raise(self, kwargs):
        """Test argument validation."""
        with pytest.raises(ValueError):
            spectral_features(np.zeros((5, 5)), **{'value_range': [0, 1], **kwargs})


class TestFeatureExtractorSpectral:
    """Tests for the FeatureExtractor integration."""

    def test_off_by_default(self):
        """Test that no spectral features are added unless enabled."""
        features = FeatureExtractor().execute(np.random.default_rng(0).random((12, 12)))
        assert not any(k.startswith('big_laplacian_') for k in features)

    def test_fit_sets_value_range_and_execute_adds_features(self):
        """Test fitted value_range (ROI values only) and features from execute()."""
        rng = np.random.default_rng(0)
        images = [rng.random((16, 16)) for _ in range(3)]
        masks = [np.zeros((16, 16), dtype=np.uint8) for _ in range(3)]
        for m in masks:
            m[3:13, 3:13] = 1
        extractor = FeatureExtractor(spectral_features=True)
        extractor.set_spectral_params(n_isovalues=3, n_eigenvalues=2)
        extractor.fit(images, masks)

        lo, hi = extractor.get_spectral_params()['value_range']
        roi_values = np.concatenate([im[3:13, 3:13].ravel() for im in images])
        assert lo == pytest.approx(roi_values.min())
        assert hi == pytest.approx(roi_values.max())

        features = extractor.execute(images[0], masks[0])
        spectral_keys = [k for k in features if k.startswith('big_laplacian_')]
        assert len(spectral_keys) == 3 * 5
        assert any(k.startswith('PersStats_') for k in features)
        assert extractor.get_settings()['spectral_features'] is True

    def test_unknown_spectral_param_raises(self):
        """Test validation of set_spectral_params()."""
        with pytest.raises(ValueError, match="Unknown spectral parameter"):
            FeatureExtractor().set_spectral_params(n_eigen=3)

    def test_preprocessor_returns_roi_mask(self):
        """Test the cropped ROI mask in the preprocessing metadata."""
        image = np.random.default_rng(0).random((20, 20))
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[5:10, 6:12] = 2
        out, meta = Preprocessor(roi_padding=1).preprocess(image, mask)
        assert meta['roi_mask'].shape == out.shape
        assert meta['roi_mask'].sum() == 5 * 6
        _, meta_nomask = Preprocessor().preprocess(image)
        assert meta_nomask['roi_mask'] is None
