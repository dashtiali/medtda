"""Tests for filtration functions beyond intensity (medtda.filtrations)."""

import numpy as np
import pytest
from scipy import ndimage

from medtda import BarcodeExtractor, FeatureExtractor
from medtda.filtrations import filtration_image, filtration_label, validate_filtrations


def _disk_masks():
    yy, xx = np.indices((60, 60))
    dumbbell = (((yy - 30) ** 2 + (xx - 18) ** 2 < 100)
                | ((yy - 30) ** 2 + (xx - 42) ** 2 < 100)
                | ((abs(yy - 30) < 2) & (xx > 18) & (xx < 42)))
    annulus = (np.hypot(yy - 30, xx - 30) > 10) & (np.hypot(yy - 30, xx - 30) < 20)
    return dumbbell.astype(np.uint8), annulus.astype(np.uint8)


class TestSpecifications:
    """Tests for labels and validation."""

    def test_labels(self):
        """Test default labels and explicit labels."""
        assert filtration_label('distance') == 'distance'
        assert filtration_label({'name': 'gaussian', 'sigma': 2}) == 'gaussian2'
        assert filtration_label({'name': 'gradient', 'sigma': 1.5}) == 'gradient1.5'
        assert filtration_label({'name': 'height', 'direction': [1, 0], 'label': 'hx'}) == 'hx'

    @pytest.mark.parametrize("specs", [
        'curvature', {'name': 'height', 'sigma': 1}, [], ['distance', 'distance'],
    ])
    def test_invalid_specifications_raise(self, specs):
        """Test unknown names, unknown parameters, empty lists and duplicate labels."""
        with pytest.raises(ValueError):
            validate_filtrations(specs)


class TestFields:
    """Tests for filtration_image()."""

    def test_intensity_is_unchanged(self):
        """Test that the intensity filtration returns the image."""
        image = np.random.default_rng(0).random((10, 10))
        np.testing.assert_array_equal(filtration_image(image, 'intensity'), image)

    def test_gaussian_without_mask(self):
        """Test Gaussian smoothing against scipy."""
        image = np.random.default_rng(1).random((20, 20))
        field = filtration_image(image, {'name': 'gaussian', 'sigma': 2})
        np.testing.assert_allclose(field, ndimage.gaussian_filter(image, 2))

    def test_gradient_ignores_background_edge(self):
        """Test that a flat ROI on a different background has no edge inside."""
        image = np.zeros((30, 30))
        roi = np.zeros((30, 30), dtype=bool)
        roi[8:22, 8:22] = True
        image[roi] = 5.0
        field = filtration_image(image, {'name': 'gradient', 'sigma': 1.5}, roi)
        np.testing.assert_allclose(field[roi], 0, atol=1e-12)

    def test_outside_fill_depends_on_direction(self):
        """Test the outside-ROI value for sublevel and superlevel filtrations."""
        roi = np.zeros((12, 12), dtype=bool)
        roi[3:9, 3:9] = True
        sub = filtration_image(np.zeros((12, 12)), 'radial', roi)
        sup = filtration_image(np.zeros((12, 12)), 'radial', roi, filtration_type='superlevel')
        assert np.all(sub[~roi] == sub[roi].max())
        assert np.all(sup[~roi] == sup[roi].min())

    def test_radial_and_height(self):
        """Test the radial centre and the height direction."""
        roi = np.zeros((11, 11), dtype=bool)
        roi[2:9, 2:9] = True
        radial = filtration_image(np.zeros((11, 11)), 'radial', roi)
        # The ROI centroid is (5, 5), where the radial distance is zero
        assert radial[5, 5] == 0
        assert np.unravel_index(np.argmin(np.where(roi, radial, np.inf)), roi.shape) == (5, 5)
        height = filtration_image(np.zeros((5, 5)), {'name': 'height', 'direction': [0, 2]})
        np.testing.assert_allclose(height, np.indices((5, 5))[1])
        with pytest.raises(ValueError):
            filtration_image(np.zeros((5, 5)), {'name': 'height', 'direction': [0, 0]})
        with pytest.raises(ValueError):
            filtration_image(np.zeros((5, 5)), {'name': 'radial', 'center': [1, 2, 3]})

    def test_distance_needs_mask(self):
        """Test that the distance filtration needs a ROI."""
        with pytest.raises(ValueError, match="mask"):
            filtration_image(np.zeros((5, 5)), 'distance')


class TestExtractors:
    """Tests for filtrations in the extractors."""

    def test_default_is_unchanged(self):
        """Test that the explicit default equals the previous behaviour."""
        image = np.random.default_rng(2).random((20, 20))
        a = BarcodeExtractor().execute(image)
        b = BarcodeExtractor(filtrations=['intensity']).execute(image)
        assert set(a) == set(b) == {'H0', 'H1'}
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])

    def test_distance_describes_shape_and_ignores_cropping(self):
        """Test the dumbbell neck and the annulus hole, with two paddings."""
        dumbbell, annulus = _disk_masks()
        image = np.random.default_rng(3).random((60, 60))
        results = []
        for padding in (1, 6):
            bars = BarcodeExtractor(filtrations='distance', roi_padding=padding).execute(image, dumbbell)
            results.append(bars)
            # Two lobes born at depth -10 merge at the neck's half-width
            np.testing.assert_allclose(np.sort(bars['distance_H0'][:, 1]), [-2.0, -1.0])
        np.testing.assert_array_equal(results[0]['distance_H0'], results[1]['distance_H0'])
        bars = BarcodeExtractor(filtrations='distance').execute(image, annulus)
        assert len(bars['distance_H1']) == 1

    def test_several_filtrations_keys_and_feature_names(self):
        """Test prefixed keys, feature names and channels combined with filtrations."""
        dumbbell, _ = _disk_masks()
        image = np.random.default_rng(4).random((60, 60))
        specs = ['intensity', 'distance', {'name': 'gradient', 'sigma': 2}]
        bars = BarcodeExtractor(filtrations=specs).execute(image, dumbbell)
        assert set(bars) == {f'{p}_H{d}' for p in ('intensity', 'distance', 'gradient2') for d in (0, 1)}
        # The intensity part equals the default run
        default = BarcodeExtractor().execute(image, dumbbell)
        np.testing.assert_array_equal(bars['intensity_H0'], default['H0'])

        features = FeatureExtractor(filtrations=specs).execute(image, dumbbell)
        assert 'PersStats_distance_H0_count' in features
        rgb = np.dstack([image * 255] * 3).astype(np.uint8)
        features = FeatureExtractor(
            channel_mode='rgb', channel_names=['G'], filtrations=['distance', 'radial'],
        ).execute(rgb, dumbbell)
        assert 'PersStats_G_radial_H1_count' in features

    def test_locations_per_filtration_and_lbp_conflict(self):
        """Test the filtration column of located pairs and the LBP restriction."""
        dumbbell, _ = _disk_masks()
        image = np.random.default_rng(5).random((60, 60))
        pairs = BarcodeExtractor(filtrations=['intensity', 'distance']).extract_persistence_pairs(
            image, dumbbell
        )
        assert set(pairs['filtration']) == {'intensity', 'distance'}
        extractor = BarcodeExtractor(complex_type='lbp_rips', filtrations='distance')
        with pytest.raises(ValueError, match="cubical"):
            extractor.execute(image, dumbbell)
