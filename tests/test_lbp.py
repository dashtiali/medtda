"""Tests for uniform-LBP landmark point clouds and Rips barcodes (medtda.lbp)."""

import numpy as np
import pytest

from medtda import BarcodeExtractor, FeatureExtractor
from medtda.lbp import lbp_landmarks, lbp_rips_barcodes, rips_barcodes, uniform_lbp


def _legacy_lbp8(img):
    """The original loop implementation (centre > neighbour, MSB = top-left)."""
    n, m = img.shape
    padded = np.pad(img, 1, mode='constant', constant_values=0)
    out = np.zeros_like(img, dtype=int)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            nbs = [padded[i - 1, j - 1], padded[i - 1, j], padded[i - 1, j + 1], padded[i, j + 1],
                   padded[i + 1, j + 1], padded[i + 1, j], padded[i + 1, j - 1], padded[i, j - 1]]
            out[i - 1, j - 1] = int(''.join('1' if padded[i, j] > v else '0' for v in nbs), 2)
    return out


def _run_codes(k):
    """All 8 rotations of a run of k ones (MSB = first clockwise neighbour)."""
    base = [1] * k + [0] * (8 - k)
    return {int(''.join(map(str, base[-s:] + base[:-s])), 2) for s in range(8)}


class TestUniformLBP:
    """Tests for uniform_lbp()."""

    def test_reproduces_legacy_landmarks(self):
        """Test 'center_greater' landmark sets against the original implementation."""
        rng = np.random.default_rng(0)
        image = rng.integers(0, 6, (30, 30)).astype(float)
        legacy = _legacy_lbp8(image)[1:-1, 1:-1]
        run_length, _ = uniform_lbp(image, rule='center_greater')
        for k in (4, 5):
            expected = np.isin(legacy, list(_run_codes(k)))
            assert np.array_equal(run_length[1:-1, 1:-1] == k, expected)

    def test_rules_are_complements(self):
        """Test that a run of k ones under one rule is 8 - k under the other."""
        image = np.random.default_rng(1).integers(0, 4, (25, 25)).astype(float)
        std, _ = uniform_lbp(image, 'standard')
        alt, _ = uniform_lbp(image, 'center_greater')
        uniform = std > 0
        assert np.array_equal(uniform, alt > 0)
        assert np.array_equal(std[uniform], 8 - alt[uniform])

    def test_run_start_position(self):
        """Test the start of the run on a hand-made 3 x 3 patch."""
        # Neighbours clockwise from top-left: 9, 9, 9, 0, 0, 0, 0, 0 (centre 5)
        patch = np.array([[9, 9, 9], [0, 5, 0], [0, 0, 0]], dtype=float)
        run_length, start = uniform_lbp(patch)
        assert run_length[1, 1] == 3
        assert start[1, 1] == 0
        # Rotate the bright run to start at the right neighbour (position 3)
        patch = np.array([[0, 0, 9], [0, 5, 9], [0, 0, 9]], dtype=float)
        run_length, start = uniform_lbp(patch)
        assert (run_length[1, 1], start[1, 1]) == (3, 2)

    def test_border_and_flat_pixels_are_not_landmarks(self):
        """Test that borders and constant regions get -1."""
        run_length, start = uniform_lbp(np.ones((6, 6)))
        assert np.all(run_length == -1) and np.all(start == -1)

    def test_invalid_inputs_raise(self):
        """Test validation."""
        with pytest.raises(ValueError):
            uniform_lbp(np.zeros((4, 4)), rule='other')
        with pytest.raises(ValueError):
            uniform_lbp(np.zeros((4, 4, 4)))


class TestLandmarks:
    """Tests for lbp_landmarks()."""

    def test_2d_keys_and_coordinates(self):
        """Test landmark set names and that coordinates match the LBP map."""
        image = np.random.default_rng(2).random((20, 20))
        clouds = lbp_landmarks(image, run_lengths=(3,), starts=(0, 5))
        assert set(clouds) == {'k3r0', 'k3r5'}
        run_length, start = uniform_lbp(image)
        for r in (0, 5):
            pts = clouds[f'k3r{r}'].astype(int)
            assert np.all(run_length[pts[:, 0], pts[:, 1]] == 3)
            assert np.all(start[pts[:, 0], pts[:, 1]] == r)

    def test_mask_keeps_full_neighbourhoods_only(self):
        """Test that landmarks need their whole 3 x 3 neighbourhood in the ROI."""
        image = np.random.default_rng(3).random((20, 20))
        mask = np.zeros((20, 20), dtype=bool)
        mask[5:15, 5:15] = True
        clouds = lbp_landmarks(image, mask=mask, run_lengths=range(1, 8))
        pts = np.vstack([p for p in clouds.values() if len(p)])
        assert pts.min() >= 6 and pts.max() <= 13

    def test_3d_xy_plane_matches_slicewise_2d(self):
        """Test that the XY landmarks are the 2D landmarks of every z-slice."""
        vol = np.random.default_rng(4).random((5, 12, 12))
        clouds = lbp_landmarks(vol, run_lengths=(4,), starts=(2,), planes=('xy',))
        expected = []
        for z in range(5):
            pts2d = lbp_landmarks(vol[z], run_lengths=(4,), starts=(2,))['k4r2']
            expected.extend([[z, y, x] for y, x in pts2d])
        got = clouds['xy_k4r2']
        assert sorted(map(tuple, got)) == sorted(map(tuple, np.array(expected, dtype=float)))
        assert got.shape[1] == 3

    def test_3d_three_planes(self):
        """Test that all three planes give landmark sets."""
        vol = np.random.default_rng(5).random((8, 8, 8))
        clouds = lbp_landmarks(vol, run_lengths=(4,), starts=(0,))
        assert set(clouds) == {'xy_k4r0', 'xz_k4r0', 'yz_k4r0'}

    @pytest.mark.parametrize("kwargs", [
        {'run_lengths': (0,)}, {'run_lengths': (8,)}, {'starts': (8,)}, {'planes': ('ab',)},
        {'mask': np.ones((3, 3))},
    ])
    def test_invalid_arguments_raise(self, kwargs):
        """Test argument validation."""
        with pytest.raises(ValueError):
            lbp_landmarks(np.zeros((6, 6)), **kwargs)


class TestRipsBarcodes:
    """Tests for rips_barcodes()."""

    @staticmethod
    def _circle(n=40, radius=10.0):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.column_stack((radius * np.cos(t), radius * np.sin(t)))

    def test_circle_has_one_long_loop(self):
        """Test a single dominant H1 bar for points on a circle."""
        bars = rips_barcodes(self._circle())
        lifespans = bars['H1'][:, 1] - bars['H1'][:, 0]
        assert lifespans.max() > 10 * np.sort(lifespans)[-2] if len(lifespans) > 1 else True
        assert len(bars['H0']) == 40

    def test_two_clusters(self):
        """Test H0: one bar dies at the gap between two clusters."""
        pts = np.array([[0, 0], [0, 1], [10, 0], [10, 1]], dtype=float)
        bars = rips_barcodes(pts, max_dimension=0)
        deaths = np.sort(bars['H0'][:, 1])
        # The never-dying component is capped at the longest edge (the diameter)
        np.testing.assert_allclose(deaths, [1, 1, 10, np.sqrt(101)])

    def test_threshold_is_exact_clipping(self):
        """Test that a large enough max_edge_length reproduces the full diagram."""
        pts = np.random.default_rng(6).random((80, 2)) * 20
        full = rips_barcodes(pts)
        h1_max = full['H1'][:, 1].max()
        capped = rips_barcodes(pts, max_edge_length=h1_max + 1)
        np.testing.assert_allclose(np.sort(capped['H1'], 0), np.sort(full['H1'], 0))

    def test_small_threshold_warns_and_caps(self):
        """Test the warning when H1 bars are still alive at max_edge_length."""
        with pytest.warns(UserWarning, match="still alive"):
            bars = rips_barcodes(self._circle(), max_edge_length=5.0)
        # The circle's loop must survive (capped), not be dropped
        assert len(bars['H1']) == 1
        assert bars['H1'][0, 1] == 5.0

    def test_integer_grid_collapse_matches_plain_complex(self):
        """Test the edge-collapse speed-up on tie-heavy integer coordinates."""
        import gudhi
        rng = np.random.default_rng(11)
        pts = np.unique(rng.integers(0, 20, (90, 2)).astype(float), axis=0)
        tree = gudhi.RipsComplex(points=pts).create_simplex_tree(max_dimension=2)
        tree.compute_persistence()
        plain = np.asarray(tree.persistence_intervals_in_dimension(1)).reshape(-1, 2)
        plain = plain[plain[:, 1] > plain[:, 0]]
        np.testing.assert_allclose(
            np.sort(rips_barcodes(pts)['H1'], 0), np.sort(plain, 0)
        )

    def test_max_points_subsamples_reproducibly(self):
        """Test the random subset and its seed."""
        pts = np.random.default_rng(7).random((300, 2))
        with pytest.warns(UserWarning, match="max_points"):
            a = rips_barcodes(pts, max_points=50, random_state=3)
        b = rips_barcodes(pts, max_points=50, random_state=3)
        assert len(a['H0']) == 50
        np.testing.assert_allclose(a['H1'], b['H1'])

    def test_too_few_points(self):
        """Test empty barcodes for fewer than two points."""
        bars = rips_barcodes(np.zeros((1, 2)))
        assert bars['H0'].shape == (0, 2) and bars['H1'].shape == (0, 2)

    def test_combined_keys(self):
        """Test the '{landmark set}_H{d}' keys of lbp_rips_barcodes()."""
        image = np.random.default_rng(8).random((24, 24))
        bars = lbp_rips_barcodes(image, run_lengths=(3,), starts=(0, 1))
        assert set(bars) == {'k3r0_H0', 'k3r0_H1', 'k3r1_H0', 'k3r1_H1'}


class TestExtractorIntegration:
    """Tests for complex_type='lbp_rips' in the extractors."""

    def test_barcode_extractor(self):
        """Test barcode keys and settings."""
        extractor = BarcodeExtractor(complex_type='lbp_rips')
        extractor.set_lbp_params(run_lengths=(4,), starts=(0, 1))
        bars = extractor.execute(np.random.default_rng(9).random((24, 24)))
        assert set(bars) == {'k4r0_H0', 'k4r0_H1', 'k4r1_H0', 'k4r1_H1'}
        assert extractor.get_settings()['complex_type'] == 'lbp_rips'

    def test_feature_extractor_names_and_ecc_per_set(self):
        """Test feature names and the per-set Euler characteristic curve."""
        extractor = FeatureExtractor(
            complex_type='lbp_rips',
            vectorization_method=['PersStats', 'euler_characteristic_curve'],
        )
        extractor.set_lbp_params(run_lengths=(3,), starts=(0, 1))
        extractor.set_vectorization_params(
            'euler_characteristic_curve', resolution=4, sample_range=[0.0, 5.0]
        )
        features = extractor.execute(np.random.default_rng(10).random((24, 24)))
        assert 'PersStats_k3r0_H1_count' in features
        ecc = sorted(k for k in features if k.startswith('euler_characteristic_curve_'))
        assert ecc[0] == 'euler_characteristic_curve_k3r0_f0'
        assert len(ecc) == 2 * 4

    def test_invalid_settings_raise(self):
        """Test complex_type and LBP parameter validation."""
        with pytest.raises(ValueError):
            BarcodeExtractor(complex_type='alpha')
        with pytest.raises(ValueError, match="Unknown LBP parameter"):
            FeatureExtractor().set_lbp_params(geometry=3)
