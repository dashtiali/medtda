"""Tests for direct Euler characteristic curves and the ECT (medtda.euler)."""

import numpy as np
import pytest
from skimage.measure import euler_number

from medtda import FeatureExtractor, vectorizers
from medtda.euler import (
    _directions,
    euler_characteristic_transform,
    euler_curve,
    image_euler_curve,
    roi_radius,
)
from medtda.ph_computer import compute_ph


def _disk(shape=(41, 41), center=(20, 20), r=9):
    yy, xx = np.indices(shape)
    return ((yy - center[0]) ** 2 + (xx - center[1]) ** 2) < r * r


class TestEulerCurve:
    """Tests for euler_curve() and image_euler_curve()."""

    @pytest.mark.parametrize("ndim", [2, 3])
    def test_matches_skimage_for_both_constructions(self, ndim):
        """Test T (8/26-connectivity) and V (4/6-connectivity) against skimage."""
        rng = np.random.default_rng(ndim)
        for _ in range(10):
            image = rng.integers(0, 6, (10,) * ndim).astype(float)
            t = np.arange(6)
            np.testing.assert_allclose(
                euler_curve(image, t, 'T'),
                [euler_number(image <= c, connectivity=ndim) for c in t],
            )
            np.testing.assert_allclose(
                euler_curve(image, t, 'V'),
                [euler_number(image <= c, connectivity=1) for c in t],
            )

    def test_matches_barcode_based_curve(self):
        """Test agreement with the ECC vectorizer computed from PH barcodes."""
        image = np.random.default_rng(0).random((20, 20))
        ph, _ = compute_ph(image)
        barcodes = {f'H{d}': ph[ph[:, 0] == d][:, 1:] for d in range(2)}
        # Stay below the image maximum, where PH caps the essential class
        kwargs = dict(resolution=15, value_range=[0.0, 0.95])
        np.testing.assert_allclose(
            image_euler_curve(image, **kwargs),
            vectorizers.euler_characteristic_curve(barcodes, **{
                'resolution': 15, 'sample_range': [0.0, 0.95]}),
        )

    def test_mask_and_superlevel(self):
        """Test that the ROI restricts the region and superlevel uses {f >= t}."""
        image = np.random.default_rng(1).random((15, 15))
        mask = np.zeros((15, 15), dtype=bool)
        mask[3:12, 3:12] = True
        t = np.linspace(0, 1, 7)
        np.testing.assert_allclose(
            image_euler_curve(image, mask, resolution=7, value_range=[0, 1]),
            [euler_number(mask & (image <= c), connectivity=2) for c in t],
        )
        np.testing.assert_allclose(
            image_euler_curve(image, resolution=7, value_range=[0, 1], filtration='superlevel'),
            [euler_number(image >= c, connectivity=2) for c in t],
        )

    def test_unset_range_warns_and_invalid_inputs(self):
        """Test the range warning and validation."""
        with pytest.warns(UserWarning, match="value_range"):
            image_euler_curve(np.random.default_rng(2).random((6, 6)), resolution=3)
        with pytest.raises(ValueError):
            euler_curve(np.zeros((4, 4)), [0], construction='X')
        with pytest.raises(ValueError):
            image_euler_curve(np.zeros((4, 4)), resolution=0)


class TestECT:
    """Tests for euler_characteristic_transform()."""

    def test_disk_steps_from_zero_to_one(self):
        """Test that a disk is empty, then a single component, in every direction."""
        feats = euler_characteristic_transform(_disk(), n_directions=6, resolution=9, radius=12)
        curves = np.array([[feats[f'ect_d{i}_f{j}'] for j in range(9)] for i in range(6)])
        assert np.all(curves[:, 0] == 0) and np.all(curves[:, -1] == 1)
        assert np.all(np.diff(curves, axis=1) >= 0)

    def test_annulus_shows_its_hole(self):
        """Test chi: 0 (empty), 1 (an arc while sweeping), 0 (the closed ring)."""
        yy, xx = np.indices((41, 41))
        r = np.hypot(yy - 20, xx - 20)
        annulus = (r > 6) & (r < 12)
        feats = euler_characteristic_transform(annulus, n_directions=1, resolution=41, radius=14)
        curve = np.array([feats[f'ect_d0_f{j}'] for j in range(41)])
        assert curve[0] == 0 and curve.max() == 1 and curve[-1] == 0
        assert np.all(curve[curve.argmax():] >= 0)

    def test_translation_invariance_and_rotation(self):
        """Test centring and that a 90-degree rotation permutes the directions."""
        shape = np.zeros((41, 41), dtype=bool)
        shape[12:28, 15:22] = True
        shape[12:16, 15:30] = True  # an L-shape
        moved = np.roll(shape, (5, -4), axis=(0, 1))
        kwargs = dict(n_directions=4, resolution=11, radius=15)
        assert euler_characteristic_transform(shape, **kwargs) == \
            euler_characteristic_transform(moved, **kwargs)
        a = euler_characteristic_transform(shape, **kwargs)
        b = euler_characteristic_transform(np.rot90(shape), **kwargs)
        curves_a = {tuple(a[f'ect_d{i}_f{j}'] for j in range(11)) for i in range(4)}
        curves_b = {tuple(b[f'ect_d{i}_f{j}'] for j in range(11)) for i in range(4)}
        assert curves_a == curves_b

    def test_smooth_ect(self):
        """Test the SECT: centred and integrated curves."""
        kwargs = dict(n_directions=2, resolution=9, radius=12)
        plain = euler_characteristic_transform(_disk(), **kwargs)
        smooth = euler_characteristic_transform(_disk(), smooth=True, **kwargs)
        curve = np.array([plain[f'ect_d0_f{j}'] for j in range(9)])
        step = 24 / 8
        expected = np.cumsum(curve - curve.mean()) * step
        np.testing.assert_allclose([smooth[f'ect_d0_f{j}'] for j in range(9)], expected)

    def test_3d_directions_and_radius(self):
        """Test unit 3D directions, the region radius and the unset-radius warning."""
        dirs = _directions(3, 20)
        np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1)
        ball = np.zeros((15, 15, 15), dtype=bool)
        ball[5:10, 5:10, 5:10] = True
        assert roi_radius(ball) == pytest.approx(np.sqrt(3) * 2)
        with pytest.warns(UserWarning, match="radius"):
            feats = euler_characteristic_transform(ball, n_directions=3, resolution=4)
        assert feats['ect_d2_f3'] == 1

    def test_empty_and_invalid(self):
        """Test the empty region and validation."""
        feats = euler_characteristic_transform(np.zeros((8, 8)), 2, 3, radius=4)
        assert all(v == 0 for v in feats.values())
        with pytest.raises(ValueError):
            euler_characteristic_transform(np.zeros(5), radius=1)
        with pytest.raises(ValueError):
            euler_characteristic_transform(np.zeros((5, 5)), n_directions=0, radius=1)


class TestFeatureExtractorECT:
    """Tests for ECT features in FeatureExtractor."""

    def test_fit_sets_radius_and_execute_adds_features(self):
        """Test the fitted radius and the feature names, also with channels."""
        rng = np.random.default_rng(3)
        images = [rng.random((41, 41)) for _ in range(2)]
        masks = [_disk(r=7).astype(np.uint8), _disk(r=11).astype(np.uint8)]
        extractor = FeatureExtractor(ect_features=True)
        extractor.set_ect_params(n_directions=3, resolution=5)
        extractor.fit(images, masks)
        # Radius of the larger training region (in the cropped grid)
        assert extractor.get_ect_params()['radius'] == pytest.approx(roi_radius(masks[1]))
        features = extractor.execute(images[0], masks[0])
        assert len([k for k in features if k.startswith('ect_')]) == 15

        rgb = (np.dstack([images[0]] * 3) * 255).astype(np.uint8)
        multi = FeatureExtractor(channel_mode='rgb', ect_features=True)
        multi.set_ect_params(n_directions=2, resolution=3, radius=12)
        features = multi.execute(rgb, masks[0])
        assert len([k for k in features if k.startswith('ect_')]) == 6

    def test_needs_mask_and_valid_params(self):
        """Test the mask requirement and parameter validation."""
        extractor = FeatureExtractor(ect_features=True)
        extractor.set_ect_params(radius=5)
        with pytest.raises(ValueError, match="mask"):
            extractor.execute(np.random.default_rng(4).random((10, 10)))
        with pytest.raises(ValueError, match="Unknown ECT parameter"):
            extractor.set_ect_params(directions=4)
