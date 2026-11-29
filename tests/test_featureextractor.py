"""
Tests for FeatureExtractor class.
"""

import pytest
import numpy as np
from medtda.featureextractor import FeatureExtractor


class TestFeatureExtractorInit:
    """Test FeatureExtractor initialization."""
    
    def test_default_init(self):
        """Test initialization with default parameters."""
        extractor = FeatureExtractor()
        
        assert extractor.barcode_extractor.preprocessor.normalize is False
        assert extractor.barcode_extractor.filtration_type == 'sublevel'
        assert extractor.return_barcodes is False
        assert 'PersStats' in extractor.get_enabled_vectorization_methods()
    
    def test_custom_init(self):
        """Test initialization with custom parameters."""
        extractor = FeatureExtractor(
            normalize=True,
            normalize_method='zscore',
            filtration_type='superlevel',
            construction='V',
            max_dimension=1,
            return_barcodes=True,
            vectorization_method=['PersStats', 'BettiCurve']
        )
        
        assert extractor.barcode_extractor.preprocessor.normalize is True
        assert extractor.barcode_extractor.preprocessor.normalize_method == 'zscore'
        assert extractor.barcode_extractor.filtration_type == 'superlevel'
        assert extractor.barcode_extractor.construction == 'V'
        assert extractor.return_barcodes is True
        methods = extractor.get_enabled_vectorization_methods()
        assert 'PersStats' in methods
        assert 'BettiCurve' in methods
    
    def test_invalid_vectorization_method(self):
        """Test that invalid vectorization method raises ValueError."""
        with pytest.raises(ValueError, match="Unknown vectorization method"):
            FeatureExtractor(vectorization_method='InvalidMethod')


class TestFeatureExtractorSetters:
    """Test FeatureExtractor setter methods."""
    
    def test_set_spacing(self):
        """Test set_spacing method."""
        extractor = FeatureExtractor()
        extractor.set_spacing((1.0, 1.0, 1.0))
        assert extractor.barcode_extractor.preprocessor.spacing == (1.0, 1.0, 1.0)
    
    def test_set_window(self):
        """Test set_window method."""
        extractor = FeatureExtractor()
        extractor.set_window(50, 100)
        assert extractor.barcode_extractor.preprocessor.window == (50, 100)
    
    def test_set_normalize(self):
        """Test set_normalize method."""
        extractor = FeatureExtractor()
        extractor.set_normalize(True, 'zscore')
        assert extractor.barcode_extractor.preprocessor.normalize is True
        assert extractor.barcode_extractor.preprocessor.normalize_method == 'zscore'
    
    def test_set_background_value(self):
        """Test set_background_value method."""
        extractor = FeatureExtractor()
        extractor.set_background_value(-1000)
        assert extractor.barcode_extractor.preprocessor.background_value == -1000
    
    def test_set_filtration_type(self):
        """Test set_filtration_type method."""
        extractor = FeatureExtractor()
        extractor.set_filtration_type('superlevel')
        assert extractor.barcode_extractor.filtration_type == 'superlevel'
    
    def test_set_construction(self):
        """Test set_construction method."""
        extractor = FeatureExtractor()
        extractor.set_construction('V')
        assert extractor.barcode_extractor.construction == 'V'
    
    def test_set_max_dimension(self):
        """Test set_max_dimension method."""
        extractor = FeatureExtractor()
        extractor.set_max_dimension(1)
        assert extractor.barcode_extractor.max_dimension == 1
    
    def test_set_return_barcodes(self):
        """Test set_return_barcodes method."""
        extractor = FeatureExtractor()
        extractor.set_return_barcodes(True)
        assert extractor.return_barcodes is True


class TestVectorizationMethodManagement:
    """Test vectorization method management."""
    
    def test_set_vectorization_method(self):
        """Test setting a single vectorization method."""
        extractor = FeatureExtractor(vectorization_method='PersStats')
        extractor.set_vectorization_method('BettiCurve', resolution=50)
        
        methods = extractor.get_enabled_vectorization_methods()
        assert len(methods) == 1
        assert 'BettiCurve' in methods
        params = extractor.get_vectorization_params('BettiCurve')
        assert params['resolution'] == 50
    
    def test_set_vectorization_params(self):
        """Test updating parameters for a method."""
        extractor = FeatureExtractor(vectorization_method='BettiCurve')
        extractor.set_vectorization_params('BettiCurve', resolution=200)
        
        params = extractor.get_vectorization_params('BettiCurve')
        assert params['resolution'] == 200
    
    def test_set_vectorization_params_not_enabled(self):
        """Test setting params for non-enabled method raises error."""
        extractor = FeatureExtractor(vectorization_method='PersStats')
        
        with pytest.raises(ValueError, match="is not enabled"):
            extractor.set_vectorization_params('BettiCurve', resolution=50)
    
    def test_enable_vectorization_methods(self):
        """Test enabling multiple methods."""
        extractor = FeatureExtractor(vectorization_method='PersStats')
        extractor.enable_vectorization_methods(['BettiCurve', 'EntropySummary'])
        
        methods = extractor.get_enabled_vectorization_methods()
        assert 'PersStats' in methods
        assert 'BettiCurve' in methods
        assert 'EntropySummary' in methods
    
    def test_enable_all_vectorization_methods(self):
        """Test enabling all methods."""
        extractor = FeatureExtractor(vectorization_method='PersStats')
        extractor.enable_all_vectorization_methods()
        
        methods = extractor.get_enabled_vectorization_methods()
        # Should have all 8 methods
        assert len(methods) >= 8
        assert 'PersStats' in methods
        assert 'BettiCurve' in methods
        assert 'PersImage' in methods
    
    def test_disable_vectorization_method(self):
        """Test disabling a method."""
        extractor = FeatureExtractor(
            vectorization_method=['PersStats', 'BettiCurve']
        )
        extractor.disable_vectorization_method('BettiCurve')
        
        methods = extractor.get_enabled_vectorization_methods()
        assert 'PersStats' in methods
        assert 'BettiCurve' not in methods
    
    def test_get_enabled_vectorization_methods(self):
        """Test getting enabled methods."""
        extractor = FeatureExtractor(
            vectorization_method=['PersStats', 'BettiCurve']
        )
        methods = extractor.get_enabled_vectorization_methods()
        
        assert isinstance(methods, list)
        assert len(methods) == 2
        assert 'PersStats' in methods
        assert 'BettiCurve' in methods
    
    def test_get_vectorization_params(self):
        """Test getting method parameters."""
        extractor = FeatureExtractor(vectorization_method='PersStats')
        params = extractor.get_vectorization_params('PersStats')
        
        assert isinstance(params, dict)
    
    def test_get_vectorization_params_not_enabled(self):
        """Test getting params for non-enabled method returns empty dict."""
        extractor = FeatureExtractor(vectorization_method='PersStats')
        params = extractor.get_vectorization_params('BettiCurve')
        
        assert params == {}


class TestFeatureExtractorGetSettings:
    """Test get_settings method."""
    
    def test_get_settings(self):
        """Test get_settings returns complete information."""
        extractor = FeatureExtractor(
            normalize=True,
            filtration_type='superlevel',
            return_barcodes=True,
            vectorization_method=['PersStats', 'BettiCurve']
        )
        
        settings = extractor.get_settings()
        
        assert 'preprocessing' in settings
        assert 'filtration_type' in settings
        assert 'return_barcodes' in settings
        assert 'vectorization_methods' in settings
        assert 'vectorization_params' in settings
        
        assert settings['return_barcodes'] is True
        assert len(settings['vectorization_methods']) == 2


class TestFeatureExtractorExecute:
    """Test execute method."""
    
    def test_execute_2d_array_single_method(self):
        """Test execute with 2D array and single method."""
        extractor = FeatureExtractor(
            normalize=False,
            vectorization_method='PersStats'
        )
        
        image = np.random.rand(20, 20)
        features = extractor.execute(image)
        
        assert isinstance(features, dict)
        assert len(features) > 0
        
        # Check feature naming convention
        for feat_name in features.keys():
            assert feat_name.startswith('PersStats_H')
            assert '_' in feat_name
    
    def test_execute_topological_vector(self):
        """Test execute with the topological vector method and its threshold."""
        extractor = FeatureExtractor(
            normalize=False,
            vectorization_method='topological_vector'
        )
        extractor.set_vectorization_params('topological_vector', threshold=4)

        image = np.random.default_rng(0).random((20, 20))
        features = extractor.execute(image)

        h0 = [k for k in features if k.startswith('topological_vector_H0_')]
        assert len(h0) == 4
        assert all(np.isfinite(features[k]) for k in features)

    def test_persistence_curve_uses_fitted_range(self):
        """Test that fit() sets a dataset-level sample_range for persistence_curve."""
        extractor = FeatureExtractor(
            normalize=False,
            vectorization_method='persistence_curve'
        )
        extractor.set_vectorization_params(
            'persistence_curve', curve='normalized_life', resolution=20, sigma=0.05
        )
        rng = np.random.default_rng(0)
        images = [rng.random((20, 20)) for _ in range(3)]
        extractor.fit(images)

        params = extractor.get_vectorization_params('persistence_curve')
        assert len(params['sample_range']) == 2
        assert params['curve'] == 'normalized_life'

        features = extractor.execute(images[0])
        h0 = [k for k in features if k.startswith('persistence_curve_H0_')]
        assert len(h0) == 20

    def test_euler_characteristic_curve_combines_dimensions(self):
        """Test that the Euler curve gives one vector without dimension keys."""
        extractor = FeatureExtractor(
            normalize=False,
            vectorization_method=['euler_characteristic_curve', 'PersStats']
        )
        extractor.set_vectorization_params(
            'euler_characteristic_curve', resolution=10, sample_range=[0.0, 1.0]
        )
        features = extractor.execute(np.random.default_rng(0).random((20, 20)))

        ecc_keys = [k for k in features if k.startswith('euler_characteristic_curve_')]
        assert ecc_keys == [f'euler_characteristic_curve_f{i}' for i in range(10)]
        assert any(k.startswith('PersStats_H1_') for k in features)

    def test_euler_characteristic_curve_warns_on_max_dimension(self):
        """Test the warning when max_dimension leaves out homology dimensions."""
        extractor = FeatureExtractor(
            normalize=False,
            vectorization_method='euler_characteristic_curve',
            max_dimension=0,
        )
        extractor.set_vectorization_params(
            'euler_characteristic_curve', sample_range=[0.0, 1.0]
        )
        with pytest.warns(UserWarning, match="max_dimension"):
            extractor.execute(np.random.default_rng(0).random((20, 20)))

    def test_codebook_methods_fit_save_and_reload(self, tmp_path):
        """Test dataset-level codebooks: fit per dimension, no warnings, IO roundtrip."""
        import warnings
        methods = ['persistence_bow', 'stable_persistence_bow',
                   'persistence_vlad', 'stable_persistence_vlad']
        extractor = FeatureExtractor(normalize=False, vectorization_method=methods)
        for m in methods:
            extractor.set_vectorization_params(m, n_words=3)
        rng = np.random.default_rng(0)
        images = [rng.random((20, 20)) for _ in range(3)]
        extractor.fit(images)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            features = extractor.execute(images[0])
        assert not [w for w in caught if 'codebook' in str(w.message)]
        assert len([k for k in features if k.startswith('persistence_bow_H0_')]) == 3
        assert len([k for k in features if k.startswith('persistence_vlad_H1_')]) == 6

        path = tmp_path / "codebooks.pkl"
        extractor.save_fitted_models(path)
        loaded = FeatureExtractor(normalize=False, vectorization_method=methods)
        for m in methods:
            loaded.set_vectorization_params(m, n_words=3)
        loaded.load_fitted_models(path)
        assert loaded.execute(images[1]) == extractor.execute(images[1])

    def test_execute_with_return_barcodes(self):
        """Test execute with return_barcodes=True."""
        extractor = FeatureExtractor(
            normalize=False,
            vectorization_method='PersStats',
            return_barcodes=True
        )
        
        image = np.random.rand(20, 20)
        result = extractor.execute(image)
        
        assert isinstance(result, tuple)
        assert len(result) == 2
        
        features, barcodes = result
        assert isinstance(features, dict)
        assert isinstance(barcodes, dict)
        assert 'H0' in barcodes
        assert 'H1' in barcodes
    
    def test_execute_with_multiple_methods(self):
        """Test execute with multiple vectorization methods."""
        extractor = FeatureExtractor(
            normalize=False,
            vectorization_method=['PersStats', 'BettiCurve']
        )
        
        image = np.random.rand(20, 20)
        features = extractor.execute(image)
        
        # Should have features from both methods
        persstats_features = [k for k in features.keys() if 'PersStats' in k]
        betticurve_features = [k for k in features.keys() if 'BettiCurve' in k]
        
        assert len(persstats_features) > 0
        assert len(betticurve_features) > 0
    
    def test_execute_with_mask(self):
        """Test execute with mask."""
        extractor = FeatureExtractor(
            normalize=True,
            vectorization_method='PersStats'
        )
        
        image = np.random.rand(20, 20)
        mask = np.ones((20, 20), dtype=bool)
        mask[:5, :5] = False
        
        features = extractor.execute(image, mask)
        
        assert isinstance(features, dict)
        assert len(features) > 0
    
    def test_execute_3d_array(self):
        """Test execute with 3D array."""
        extractor = FeatureExtractor(
            normalize=False,
            vectorization_method='PersStats'
        )
        
        image = np.random.rand(10, 10, 10)
        features = extractor.execute(image)
        
        # Should have features for H0, H1, H2
        h0_features = [k for k in features.keys() if '_H0_' in k]
        h1_features = [k for k in features.keys() if '_H1_' in k]
        h2_features = [k for k in features.keys() if '_H2_' in k]
        
        assert len(h0_features) > 0
        assert len(h1_features) > 0
        assert len(h2_features) > 0
    
    def test_feature_naming_convention(self):
        """Test that feature names follow convention."""
        extractor = FeatureExtractor(
            normalize=False,
            vectorization_method='PersStats'
        )
        
        image = np.random.rand(15, 15)
        features = extractor.execute(image)
        
        for feat_name in features.keys():
            # Check format: {method}_{dimension}_{feature}
            parts = feat_name.split('_')
            assert parts[0] == 'PersStats'
            assert parts[1] in ['H0', 'H1']  # For 2D
            # parts[2:] is the feature name
    
    def test_execute_with_specific_dimensions(self):
        """Test execute with specific max dimension."""
        extractor = FeatureExtractor(
            normalize=False,
            vectorization_method='PersStats',
            max_dimension=0  # Only H0
        )
        
        image = np.random.rand(20, 20)
        features = extractor.execute(image)
        
        # Should only have H0 features
        h0_features = [k for k in features.keys() if '_H0_' in k]
        h1_features = [k for k in features.keys() if '_H1_' in k]
        
        assert len(h0_features) > 0
        assert len(h1_features) == 0
    
    def test_execute_superlevel_filtration(self):
        """Test execute with superlevel filtration."""
        extractor = FeatureExtractor(
            normalize=False,
            filtration_type='superlevel',
            vectorization_method='PersStats'
        )
        
        image = np.random.rand(20, 20)
        features = extractor.execute(image)
        
        assert isinstance(features, dict)
        assert len(features) > 0
    
    def test_features_are_numeric(self):
        """Test that all feature values are numeric."""
        extractor = FeatureExtractor(
            normalize=False,
            vectorization_method='PersStats'
        )
        
        image = np.random.rand(20, 20)
        features = extractor.execute(image)
        
        for feat_value in features.values():
            assert isinstance(feat_value, (int, float, np.number))
            assert not np.isnan(feat_value)
            assert not np.isinf(feat_value)

    def test_execute_with_multilabel_mask(self, sample_2d_multilabel_mask):
        """Test execute with multi-label mask and specific label."""
        extractor = FeatureExtractor(
            normalize=True,
            background_value=-1,
            label=1,  # Extract only label 1
            vectorization_method='PersStats'
        )
        
        image = np.ones((50, 50)) * 100
        features = extractor.execute(image, sample_2d_multilabel_mask)
        
        assert isinstance(features, dict)
        assert len(features) > 0
        # Check feature naming
        assert any('PersStats' in key for key in features.keys())
    
    def test_execute_override_label(self, sample_2d_multilabel_mask):
        """Test execute with label parameter override."""
        extractor = FeatureExtractor(label=1, vectorization_method='PersStats')
        
        image = np.ones((50, 50)) * 100
        # Override instance label with label=2
        features = extractor.execute(image, sample_2d_multilabel_mask, label=2)
        
        assert isinstance(features, dict)
        assert len(features) > 0
    
    def test_set_label(self):
        """Test set_label method."""
        extractor = FeatureExtractor()
        extractor.set_label(5)
        assert extractor.barcode_extractor.preprocessor.label == 5


class TestFeatureExtractorFit:
    """Tests for dataset-level fit and fit_barcodes on grid vectorizers."""

    def test_fit_sets_global_ranges(self):
        """fit() sets shared sample_range and im_range across images."""
        import warnings

        img1 = np.random.default_rng(0).uniform(0.0, 10.0, size=(16, 16))
        img2 = np.random.default_rng(1).uniform(50.0, 100.0, size=(16, 16))

        extractor = FeatureExtractor(
            normalize=False,
            vectorization_method=['BettiCurve', 'PersImage']
        )
        extractor.fit([img1, img2])

        bc_params = extractor.get_vectorization_params('BettiCurve')
        pi_params = extractor.get_vectorization_params('PersImage')
        assert len(bc_params['sample_range']) == 2
        assert len(pi_params['im_range']) == 4
        assert bc_params['sample_range'][0] <= 10.0
        assert bc_params['sample_range'][1] >= 50.0

        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            f1 = extractor.execute(img1)
            f2 = extractor.execute(img2)

        assert not recorded
        assert set(f1.keys()) == set(f2.keys())

    def test_fit_barcodes_empty_raises(self):
        """fit_barcodes() raises ValueError when all barcodes are empty."""
        extractor = FeatureExtractor(vectorization_method='BettiCurve')
        with pytest.raises(ValueError, match="empty"):
            extractor.fit_barcodes([{'H0': np.empty((0, 2))}])

    def test_fit_with_auto_bandwidth(self):
        """PersImage with bandwidth='auto' works seamlessly after fit()."""
        img1 = np.random.default_rng(0).uniform(-1000.0, 200.0, size=(16, 16))
        img2 = np.random.default_rng(1).uniform(-800.0, 300.0, size=(16, 16))

        extractor = FeatureExtractor(normalize=False, vectorization_method='PersImage')
        extractor.set_vectorization_params('PersImage', bandwidth='auto', resolution=10)
        extractor.fit([img1, img2])

        feats = extractor.execute(img1)
        assert len(feats) > 0
        assert all(np.isfinite(v) for v in feats.values())

class TestFeatureExtractorRandomState:
    """Tests for the random_state parameter used by stochastic vectorizers."""

    def _barcodes(self, seed):
        rng = np.random.default_rng(seed)
        births = rng.uniform(0.0, 0.5, size=30)
        return {'H0': np.column_stack((births, births + rng.uniform(0.05, 0.5, size=30)))}

    def test_default_and_setter(self):
        """random_state defaults to 1, can be set, and appears in settings."""
        extractor = FeatureExtractor()
        assert extractor.random_state == 1
        extractor.set_random_state(5)
        assert extractor.random_state == 5
        assert extractor.get_settings()['random_state'] == 5

    def test_fit_uses_random_state(self):
        """Same random_state gives identical fitted features."""
        train = [self._barcodes(s) for s in range(4)]
        test = self._barcodes(10)

        f1 = FeatureExtractor(vectorization_method=['Atol', 'AdaptiveTemplate'], random_state=3)
        f2 = FeatureExtractor(vectorization_method=['Atol', 'AdaptiveTemplate'], random_state=3)
        f1.fit_barcodes(train)
        f2.fit_barcodes(train)
        assert f1.vectorize_barcodes(test) == f2.vectorize_barcodes(test)

    def test_method_param_overrides_random_state(self):
        """A method-level random_state takes precedence over the extractor's."""
        train = [self._barcodes(s) for s in range(4)]
        extractor = FeatureExtractor(vectorization_method='Atol', random_state=3)
        extractor.set_vectorization_params('Atol', random_state=11)
        extractor.fit_barcodes(train)
        model = extractor._fitted_models['Atol']['H0']
        assert model.quantiser.random_state == 11


class TestFeatureExtractorFittedModelsIO:
    """Tests for saving and loading fitted vectorization models."""

    def _barcodes(self, seed):
        rng = np.random.default_rng(seed)
        births = rng.uniform(0.0, 0.5, size=20)
        return {'H0': np.column_stack((births, births + rng.uniform(0.05, 0.5, size=20)))}

    def test_save_load_roundtrip(self, tmp_path):
        """Loaded models give the same features as the fitted ones."""
        train = [self._barcodes(s) for s in range(4)]
        fitted = FeatureExtractor(vectorization_method='Atol').fit_barcodes(train)
        path = tmp_path / "models.pkl"
        fitted.save_fitted_models(path)

        loaded = FeatureExtractor(vectorization_method='Atol').load_fitted_models(path)
        test = self._barcodes(10)
        assert loaded.vectorize_barcodes(test) == fitted.vectorize_barcodes(test)

    def test_load_rejects_unrelated_pickle(self, tmp_path):
        """Loading a pickle that is not a fitted-models dict raises ValueError."""
        import pickle
        path = tmp_path / "other.pkl"
        with open(path, 'wb') as f:
            pickle.dump([1, 2, 3], f)
        with pytest.raises(ValueError, match="does not contain fitted"):
            FeatureExtractor(vectorization_method='Atol').load_fitted_models(path)


class TestFitKeepsUserValues:
    """Tests that fit() keeps user values and loaded models, and drops stale models."""

    @staticmethod
    def _barcodes(scale, seed=0, n=3):
        rng = np.random.default_rng(seed)
        return [{'H0': np.sort(rng.random((10, 2)) * scale, axis=1),
                 'H1': np.sort(rng.random((5, 2)) * scale, axis=1)} for _ in range(n)]

    def test_user_ranges_kept_and_fitted_ranges_refit(self):
        """Test a fixed sample_range survives fit(); fitted ranges follow new data."""
        fe = FeatureExtractor(vectorization_method=['BettiCurve', 'PersImage'])
        fe.set_vectorization_params('BettiCurve', sample_range=[0, 1])
        fe.fit_barcodes(self._barcodes(1.0))
        first = fe.get_vectorization_params('PersImage')['im_range']
        fe.fit_barcodes(self._barcodes(5.0))
        assert fe.get_vectorization_params('BettiCurve')['sample_range'] == [0, 1]
        assert fe.get_vectorization_params('PersImage')['im_range'] != first
        # Setting the value by hand after a fit makes it fixed
        fe.set_vectorization_params('PersImage', im_range=[0, 1, 0, 1])
        fe.fit_barcodes(self._barcodes(1.0))
        assert fe.get_vectorization_params('PersImage')['im_range'] == [0, 1, 0, 1]

    def test_spectral_range_and_ect_radius_kept(self):
        """Test fixed spectral value_range and ECT radius survive fit()."""
        rng = np.random.default_rng(1)
        images = [rng.random((20, 20)) for _ in range(2)]
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[4:16, 4:16] = 1
        fe = FeatureExtractor(spectral_features=True, ect_features=True)
        fe.set_spectral_params(value_range=[0.0, 2.0])
        fe.set_ect_params(radius=50.0)
        fe.fit(images, [mask, mask])
        assert fe.get_spectral_params()['value_range'] == [0.0, 2.0]
        assert fe.get_ect_params()['radius'] == 50.0

    def test_loaded_models_kept_by_fit(self, tmp_path):
        """Test models from load_fitted_models() are not refitted on new data."""
        train = self._barcodes(1.0)
        fe = FeatureExtractor(vectorization_method=['Atol'])
        fe.fit_barcodes(train)
        fe.save_fitted_models(tmp_path / 'models.pkl')
        expected = fe.vectorize_barcodes(train[0])

        other = FeatureExtractor(vectorization_method=['Atol', 'BettiCurve'])
        other.load_fitted_models(tmp_path / 'models.pkl')
        other.fit_barcodes(self._barcodes(5.0, seed=3))
        got = other.vectorize_barcodes(train[0])
        for key, value in expected.items():
            assert got[key] == pytest.approx(value)

    def test_changed_params_drop_fitted_model(self):
        """Test a learned model is dropped when its parameters change."""
        fe = FeatureExtractor(vectorization_method=['Atol'])
        fe.fit_barcodes(self._barcodes(1.0))
        fe.set_vectorization_params('Atol', n_clusters=2)  # the default: model kept
        assert 'Atol' in fe._fitted_models
        fe.set_vectorization_params('Atol', n_clusters=4)
        assert 'Atol' not in fe._fitted_models
        fe.fit_barcodes(self._barcodes(1.0))
        features = fe.vectorize_barcodes(self._barcodes(1.0)[0])
        h1 = [v for k, v in features.items() if k.startswith('Atol_H1_')]
        assert len(h1) == 4 and np.count_nonzero(h1) > 2

    @pytest.mark.parametrize("method, params, length", [
        ('Atol', {'n_clusters': 3}, 3),
        ('TemplateFunction', {'d': 4}, 9),
        ('PersBoW', {'n_words': 4}, 4),
        ('PersVLAD', {'n_words': 4}, 8),
    ])
    def test_dimension_without_training_points_gives_zeros(self, method, params, length):
        """Test zeros, not a per-barcode fit, for a dimension empty in training."""
        import warnings
        train = [{'H0': bc['H0'], 'H1': np.empty((0, 2))} for bc in self._barcodes(1.0)]
        fe = FeatureExtractor(vectorization_method=[method])
        fe.set_vectorization_params(method, **params)
        fe.fit_barcodes(train)
        test = {'H0': train[0]['H0'], 'H1': np.array([[0.1, 0.5], [0.2, 0.9], [0.3, 0.4]])}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            features = fe.vectorize_barcodes(test)
        assert not [w for w in caught if 'single barcode' in str(w.message)]
        h1 = [v for k, v in features.items() if f'{method}_H1_' in k]
        assert len(h1) == length and not any(h1)
