"""Tests for colour and multi-channel support (medtda.channels and FeatureExtractor)."""

import numpy as np
import pytest
from PIL import Image

from medtda import FeatureExtractor
from medtda.channels import channel_sources, split_channels
from medtda.loaders import load_image


@pytest.fixture
def rgb_image():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)


class TestLoader:
    """Tests for load_image(as_gray=...)."""

    def test_rgb_kept_or_averaged(self, tmp_path, rgb_image):
        """Test that as_gray=False keeps RGB and the default still averages."""
        path = tmp_path / "rgb.png"
        Image.fromarray(rgb_image).save(path)
        gray, _ = load_image(path)
        rgb, _ = load_image(path, as_gray=False)
        assert gray.shape == (24, 24)
        np.testing.assert_allclose(gray, rgb_image.mean(axis=2))
        assert rgb.shape == (24, 24, 3)
        np.testing.assert_array_equal(rgb, rgb_image)

    def test_alpha_is_dropped(self, tmp_path, rgb_image):
        """Test RGBA files: alpha never enters the channels or the grey value."""
        rgba = np.dstack([rgb_image, np.full((24, 24), 7, dtype=np.uint8)])
        path = tmp_path / "rgba.png"
        Image.fromarray(rgba).save(path)
        rgb, _ = load_image(path, as_gray=False)
        assert rgb.shape == (24, 24, 3)
        np.testing.assert_allclose(load_image(path)[0], rgb_image.mean(axis=2))


class TestSplitChannels:
    """Tests for split_channels() and channel_sources()."""

    def test_rgb(self, rgb_image):
        """Test the RGB split and channel order."""
        channels = split_channels(rgb_image, 'rgb')
        assert list(channels) == ['R', 'G', 'B']
        for i, name in enumerate('RGB'):
            np.testing.assert_array_equal(channels[name], rgb_image[:, :, i])

    def test_hed_matches_skimage(self, rgb_image):
        """Test colour deconvolution against skimage.color.rgb2hed."""
        from skimage.color import rgb2hed
        expected = rgb2hed(rgb_image / 255.0)
        channels = split_channels(rgb_image, 'hed', channel_names=['E', 'H'])
        assert list(channels) == ['E', 'H']
        np.testing.assert_allclose(channels['H'], expected[:, :, 0])
        np.testing.assert_allclose(channels['E'], expected[:, :, 1])

    def test_from_file(self, tmp_path, rgb_image):
        """Test that a colour file path is loaded in colour."""
        path = tmp_path / "rgb.png"
        Image.fromarray(rgb_image).save(path)
        np.testing.assert_array_equal(split_channels(path, 'rgb')['G'], rgb_image[:, :, 1])

    @pytest.mark.parametrize("image, mode, names", [
        (np.zeros((8, 8)), 'rgb', None),          # grey image
        (np.zeros((8, 8, 3)), 'lab', None),       # unknown mode
        (np.zeros((8, 8, 3)), 'hed', ['X']),      # unknown channel
    ])
    def test_invalid_inputs_raise(self, image, mode, names):
        """Test validation."""
        with pytest.raises(ValueError):
            split_channels(image, mode, names)

    def test_hed_uses_the_source_type_range(self, rgb_image, tmp_path):
        """Test HED scaling by the data type: 16-bit data equals the same 8-bit image."""
        expected = split_channels(rgb_image, 'hed')
        sixteen = rgb_image.astype(np.uint16) * 257  # the same intensities on 16 bits
        got = split_channels(sixteen, 'hed')
        for name in expected:
            np.testing.assert_allclose(got[name], expected[name], atol=1e-12)
        # Files: the loader keeps the original type for the scaling
        path = tmp_path / "rgb.png"
        Image.fromarray(rgb_image).save(path)
        assert load_image(path, as_gray=False)[1]['dtype'] == 'uint8'
        for name, channel in split_channels(path, 'hed').items():
            np.testing.assert_allclose(channel, expected[name], atol=1e-12)
        with pytest.raises(ValueError, match="intensity scale"):
            split_channels(rgb_image * 1000.0, 'hed')

    def test_channel_sources(self, rgb_image):
        """Test single, colour and mapping inputs."""
        assert list(channel_sources(rgb_image[:, :, 0])) == ['']
        assert list(channel_sources(rgb_image, 'hed', ['H'])) == ['H']
        mapping = {'T1': np.zeros((4, 4)), 'T2': np.ones((4, 4))}
        assert list(channel_sources(mapping)) == ['T1', 'T2']
        assert list(channel_sources(mapping, channel_names=['T2'])) == ['T2']
        with pytest.raises(ValueError):
            channel_sources(mapping, mode='rgb')
        with pytest.raises(ValueError):
            channel_sources(rgb_image[:, :, 0], channel_names=['H'])
        with pytest.raises(ValueError):
            channel_sources({})


class TestFeatureExtractorChannels:
    """Tests for channel processing in FeatureExtractor."""

    def test_single_channel_names_unchanged(self, rgb_image):
        """Test that the default keeps the original feature names."""
        features = FeatureExtractor().execute(rgb_image.mean(axis=2))
        assert 'PersStats_H0_count' in features

    def test_hed_features_per_channel_match_single_channel(self, rgb_image):
        """Test that each channel's features equal running that channel alone."""
        multi = FeatureExtractor(channel_mode='hed', channel_names=['H', 'E'])
        features = multi.execute(rgb_image)
        h_channel = split_channels(rgb_image, 'hed')['H']
        single = FeatureExtractor().execute(h_channel)
        for key, value in single.items():
            name = key.replace('PersStats_', 'PersStats_H_', 1)
            assert features[name] == pytest.approx(value)
        assert not any('_D_' in k for k in features)

    def test_mapping_with_mask_learned_methods_and_ecc(self):
        """Test multi-sequence input, per-channel learned models and ECC grouping."""
        rng = np.random.default_rng(1)
        cases = [{'T1': rng.random((16, 16)), 'T2': rng.random((16, 16))} for _ in range(3)]
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[2:14, 2:14] = 1
        extractor = FeatureExtractor(
            normalize=True,
            vectorization_method=['atol', 'euler_characteristic_curve'],
        )
        extractor.set_vectorization_params('atol', n_clusters=2)
        extractor.set_vectorization_params('euler_characteristic_curve', resolution=3)
        extractor.fit(cases, masks=[mask] * 3)
        assert set(extractor._fitted_models['atol']) == {'T1_H0', 'T1_H1', 'T2_H0', 'T2_H1'}

        features = extractor.execute(cases[0], mask)
        assert 'atol_T2_H1_f1' in features
        assert sorted(k for k in features if k.startswith('euler')) == sorted(
            f'euler_characteristic_curve_{c}_f{i}' for c in ('T1', 'T2') for i in range(3)
        )

    def test_mapping_of_paths(self, tmp_path):
        """Test channels given as file paths."""
        rng = np.random.default_rng(2)
        paths = {}
        for name in ('T1', 'FLAIR'):
            path = tmp_path / f"{name}.png"
            Image.fromarray(rng.integers(0, 255, (16, 16), dtype=np.uint8)).save(path)
            paths[name] = str(path)
        features = FeatureExtractor().execute(paths)
        assert 'PersStats_FLAIR_H1_count' in features

    def test_spectral_and_lbp_per_channel(self, rgb_image):
        """Test spectral names and LBP keys with channels."""
        extractor = FeatureExtractor(
            channel_mode='rgb', channel_names=['G'], spectral_features=True,
            complex_type='lbp_rips',
        )
        extractor.set_spectral_params(n_isovalues=1, n_eigenvalues=1, value_range=[0, 255])
        extractor.set_lbp_params(run_lengths=(3,), starts=(0,))
        features = extractor.execute(rgb_image)
        assert 'big_laplacian_G_c0_betti0' in features
        assert 'PersStats_G_k3r0_H1_count' in features
        assert extractor.get_settings()['channel_names'] == ['G']

    def test_invalid_channel_mode_raises(self):
        """Test validation of the channel mode."""
        with pytest.raises(ValueError):
            FeatureExtractor(channel_mode='lab')
