"""Tests for persistence-pair locations (medtda.localization) and the overlay plot."""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

from medtda import BarcodeExtractor, FeatureExtractor, plot_feature_locations
from medtda.localization import persistence_pairs


def _sorted_bars(bars):
    return np.array(sorted(map(tuple, np.round(np.asarray(bars), 10))))


class TestPersistencePairs:
    """Tests for persistence_pairs()."""

    @pytest.mark.parametrize("shape", [(15, 17), (6, 7, 8)])
    @pytest.mark.parametrize("filtration", ['sublevel', 'superlevel'])
    @pytest.mark.parametrize("construction", ['T', 'V'])
    def test_pairs_match_barcodes(self, shape, filtration, construction):
        """Test that (birth, death) per dimension equal the extractor's barcodes."""
        image = np.random.default_rng(0).random(shape)
        bars = BarcodeExtractor(filtration_type=filtration, construction=construction).execute(image)
        pairs = persistence_pairs(image, filtration=filtration, construction=construction)
        for dim in range(len(shape)):
            got = pairs.loc[pairs['dimension'] == dim, ['birth', 'death']].to_numpy()
            np.testing.assert_allclose(_sorted_bars(got), _sorted_bars(bars[f'H{dim}']))

    @pytest.mark.parametrize("shape", [(15, 17), (6, 7, 8)])
    def test_locations_hold_birth_and_death_values(self, shape):
        """Test that the image value at each location equals the birth/death value."""
        image = np.random.default_rng(1).random(shape)
        pairs = persistence_pairs(image)
        axes = ['z', 'y', 'x'][-len(shape):]
        birth_idx = tuple(pairs[f'birth_{a}'].to_numpy() for a in axes)
        np.testing.assert_allclose(image[birth_idx], pairs['birth'])
        finite = ~pairs['essential'].to_numpy()
        death_idx = tuple(pairs.loc[finite, f'death_{a}'].to_numpy().astype(int) for a in axes)
        np.testing.assert_allclose(image[death_idx], pairs.loc[finite, 'death'])

    def test_superlevel_locations_use_negated_values(self):
        """Test superlevel pairs: values are of the negated image, locations unchanged."""
        image = np.random.default_rng(2).random((12, 12))
        pairs = persistence_pairs(image, filtration='superlevel')
        idx = (pairs['birth_y'].to_numpy(), pairs['birth_x'].to_numpy())
        np.testing.assert_allclose(-image[idx], pairs['birth'])

    def test_essential_and_sorting(self):
        """Test the essential flag, NaN death locations and the row order."""
        pairs = persistence_pairs(np.random.default_rng(3).random((10, 10)))
        essential = pairs[pairs['essential']]
        assert len(essential) == 1 and essential['dimension'].iloc[0] == 0
        assert essential[['death_y', 'death_x']].isna().all().all()
        for _, group in pairs.groupby('dimension'):
            assert np.all(np.diff(group['persistence'].to_numpy()) <= 0)

    def test_invalid_inputs_raise(self):
        """Test validation."""
        with pytest.raises(ValueError):
            persistence_pairs(np.zeros(5))
        with pytest.raises(ValueError):
            persistence_pairs(np.zeros((4, 4)), construction='X')
        with pytest.raises(ValueError):
            persistence_pairs(np.zeros((4, 4)), filtration='other')


class TestExtractorLocations:
    """Tests for extract_persistence_pairs() on the extractors."""

    def test_original_coordinates_undo_cropping(self):
        """Test the orig_* columns after ROI cropping."""
        image = np.zeros((40, 40))
        image[20:30, 22:32] = np.random.default_rng(4).random((10, 10)) + 1
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[20:30, 22:32] = 1
        pairs = BarcodeExtractor(roi_padding=1).extract_persistence_pairs(image, mask)
        np.testing.assert_array_equal(pairs['orig_birth_y'], pairs['birth_y'] + 19)
        np.testing.assert_array_equal(pairs['orig_birth_x'], pairs['birth_x'] + 21)
        inside = pairs[pairs['birth'] > 0]
        idx = (inside['orig_birth_y'].astype(int), inside['orig_birth_x'].astype(int))
        np.testing.assert_allclose(image[idx], inside['birth'])

    def test_resampling_gives_nan_original_coordinates(self, tmp_path):
        """Test the warning and NaN orig_* columns when the image is resampled."""
        import SimpleITK as sitk
        vol = sitk.GetImageFromArray(np.random.default_rng(5).random((6, 8, 8)))
        vol.SetSpacing((1.0, 1.0, 2.0))
        path = tmp_path / "vol.nii.gz"
        sitk.WriteImage(vol, str(path))
        with pytest.warns(UserWarning, match="resampled"):
            pairs = BarcodeExtractor(spacing=(1.0, 1.0, 1.0)).extract_persistence_pairs(str(path))
        assert pairs['orig_birth_z'].isna().all()

    def test_multichannel_and_lbp(self):
        """Test the channel column and the cubical-only restriction."""
        rgb = np.random.default_rng(6).integers(0, 256, (12, 12, 3), dtype=np.uint8)
        pairs = FeatureExtractor(channel_mode='rgb', channel_names=['R', 'B']).extract_persistence_pairs(rgb)
        assert set(pairs['channel']) == {'R', 'B'}
        with pytest.raises(ValueError, match="cubical"):
            BarcodeExtractor(complex_type='lbp_rips').extract_persistence_pairs(np.zeros((8, 8)))


class TestPlotFeatureLocations:
    """Tests for plot_feature_locations()."""

    def test_2d_and_3d(self):
        """Test that the plot runs for 2D and a 3D slice."""
        image = np.random.default_rng(7).random((16, 16))
        ax = plot_feature_locations(image, persistence_pairs(image), top_n=3)
        assert ax.get_title() == 'Persistent feature locations'
        vol = np.random.default_rng(8).random((5, 10, 10))
        plot_feature_locations(vol, persistence_pairs(vol), slice_index=2, dimensions=[0, 1])
        with pytest.raises(ValueError, match="slice_index"):
            plot_feature_locations(vol, persistence_pairs(vol))
