"""
Tests for CLI functionality.
"""

import pytest
import tempfile
import shutil
import yaml
from pathlib import Path
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np

from medtda.cli import (
    create_parser,
    load_config,
    merge_config_with_args,
    validate_args,
    detect_mode,
    save_config,
    main
)


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    tmp = tempfile.mkdtemp()
    yield Path(tmp)
    shutil.rmtree(tmp)


@pytest.fixture
def sample_config_dict():
    """Sample configuration dictionary."""
    return {
        'preprocessing': {
            'normalize': True,
            'normalize_method': 'zscore',
            'spacing': [1.0, 1.0, 2.0],
            'window': [50, 100],
            'crop_roi': True,
            'roi_padding': 2,
            'background_value': 0,
            'label': 2,
        },
        'persistent_homology': {
            'filtration': 'superlevel',
            'construction': 'V',
            'max_dimension': 1,
        },
        'vectorization': {
            'methods': ['persistence_stats', 'betti_curve'],
            'save_barcodes': True,
        },
        'parallel': {
            'workers': 4,
        },
        'output': {
            'output_dir': './test_output',
            'verbose': True,
            'quiet': False,
        }
    }


@pytest.fixture
def sample_config_file(temp_dir, sample_config_dict):
    """Create a sample config YAML file."""
    config_path = temp_dir / "config.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(sample_config_dict, f)
    return config_path


@pytest.fixture
def sample_csv_file(temp_dir):
    """Create a sample CSV file for batch processing."""
    csv_path = temp_dir / "cases.csv"
    df = pd.DataFrame({
        'id': ['case001', 'case002', 'case003'],
        'image_path': ['img1.nii.gz', 'img2.nii.gz', 'img3.nii.gz'],
        'mask_path': ['mask1.nii.gz', '', 'mask3.nii.gz']
    })
    df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def sample_image_file(temp_dir):
    """Create a dummy image file."""
    img_path = temp_dir / "test_image.nii.gz"
    img_path.touch()
    return img_path


class TestArgumentParser:
    """Test argument parser creation and functionality."""
    
    def test_parser_creation(self):
        """Test that parser is created successfully."""
        parser = create_parser()
        assert parser is not None
        assert parser.prog == 'medtda'
    
    def test_parser_required_args(self, sample_image_file):
        """Test required arguments."""
        parser = create_parser()
        args = parser.parse_args([
            str(sample_image_file),
            '--output-dir', './output'
        ])
        assert args.input == str(sample_image_file)
        assert args.output_dir == './output'
    
    def test_parser_optional_args(self, sample_image_file):
        """Test optional arguments."""
        parser = create_parser()
        args = parser.parse_args([
            str(sample_image_file),
            '--output-dir', './output',
            '--mask', 'mask.nii.gz',
            '--normalize',
            '--normalize-method', 'zscore',
            '--spacing', '1.0', '1.0', '2.0',
            '--window', '50', '100',
            '--filtration', 'superlevel',
            '--construction', 'V',
            '--methods', 'persistence_stats', 'betti_curve',
            '--workers', '4',
            '--save-barcodes',
            '--verbose'
        ])
        
        assert args.mask == 'mask.nii.gz'
        assert args.normalize is True
        assert args.normalize_method == 'zscore'
        assert args.spacing == [1.0, 1.0, 2.0]
        assert args.window == [50.0, 100.0]
        assert args.filtration == 'superlevel'
        assert args.construction == 'V'
        assert args.methods == ['persistence_stats', 'betti_curve']
        assert args.workers == 4
        assert args.save_barcodes is True
        assert args.verbose is True


class TestConfigLoading:
    """Test configuration loading and merging."""
    
    def test_load_valid_config(self, sample_config_file):
        """Test loading a valid config file."""
        config = load_config(str(sample_config_file))
        assert config is not None
        assert 'preprocessing' in config
        assert 'persistent_homology' in config
        assert config['preprocessing']['normalize'] is True
    
    def test_load_nonexistent_config(self):
        """Test loading a non-existent config file."""
        with pytest.raises(ValueError, match="does not exist"):
            load_config('nonexistent_config.yaml')
    
    def test_load_invalid_yaml(self, temp_dir):
        """Test loading an invalid YAML file."""
        invalid_yaml = temp_dir / "invalid.yaml"
        with open(invalid_yaml, 'w') as f:
            f.write("invalid: yaml: content: [")
        
        with pytest.raises(ValueError, match="Invalid YAML"):
            load_config(str(invalid_yaml))
    
    def test_merge_config_with_args(self, sample_config_dict):
        """Test merging config with CLI arguments."""
        parser = create_parser()
        args = parser.parse_args(['image.nii.gz', '--output-dir', './output'])
        
        merged = merge_config_with_args(sample_config_dict, args)
        
        # Config values should be applied
        assert merged.normalize is True
        assert merged.normalize_method == 'zscore'
        assert merged.spacing == [1.0, 1.0, 2.0]
        assert merged.workers == 4
    
    def test_merge_config_crop_roi(self, sample_config_dict):
        """crop_roi from the config file is applied; --no-crop-roi takes precedence."""
        parser = create_parser()
        sample_config_dict['preprocessing']['crop_roi'] = False
        args = parser.parse_args(['image.nii.gz', '--output-dir', './output'])
        assert merge_config_with_args(sample_config_dict, args).crop_roi is False

        sample_config_dict['preprocessing']['crop_roi'] = True
        args = parser.parse_args(['image.nii.gz', '--output-dir', './output', '--no-crop-roi'])
        assert merge_config_with_args(sample_config_dict, args).crop_roi is False

        del sample_config_dict['preprocessing']['crop_roi']
        args = parser.parse_args(['image.nii.gz', '--output-dir', './output'])
        assert merge_config_with_args(sample_config_dict, args).crop_roi is True

    def test_saved_config_keeps_crop_roi(self, temp_dir):
        """A saved configuration with cropping disabled keeps it disabled when reused."""
        parser = create_parser()
        args = parser.parse_args(['image.nii.gz', '--output-dir', str(temp_dir), '--no-crop-roi'])
        config_path = temp_dir / 'config.yaml'
        save_config(args, config_path)

        reused = parser.parse_args(['image.nii.gz', '--output-dir', str(temp_dir)])
        reused = merge_config_with_args(load_config(str(config_path)), reused)
        assert reused.crop_roi is False

    def test_cli_overrides_config(self, sample_config_dict):
        """Test that CLI args override config values."""
        parser = create_parser()
        args = parser.parse_args([
            'image.nii.gz',
            '--output-dir', './cli_output',
            '--workers', '8',
            '--normalize-method', 'minmax'
        ])
        
        merged = merge_config_with_args(sample_config_dict, args)
        
        # CLI values should override config
        assert merged.workers == 8
        assert merged.output_dir == './cli_output'


class TestValidation:
    """Test argument validation."""
    
    def test_validate_missing_output_dir(self, sample_image_file):
        """Test validation fails when output_dir is missing."""
        parser = create_parser()
        args = parser.parse_args([str(sample_image_file)])
        
        with pytest.raises(ValueError, match="--output-dir is required"):
            validate_args(args)
    
    def test_validate_nonexistent_input(self, temp_dir):
        """Test validation fails for non-existent input file."""
        parser = create_parser()
        args = parser.parse_args([
            'nonexistent.nii.gz',
            '--output-dir', str(temp_dir)
        ])
        
        with pytest.raises(ValueError, match="does not exist"):
            validate_args(args)
    
    def test_validate_nonexistent_mask(self, sample_image_file, temp_dir):
        """Test validation fails for non-existent mask file."""
        parser = create_parser()
        args = parser.parse_args([
            str(sample_image_file),
            '--mask', 'nonexistent_mask.nii.gz',
            '--output-dir', str(temp_dir)
        ])
        
        with pytest.raises(ValueError, match="Mask file does not exist"):
            validate_args(args)
    
    def test_validate_invalid_workers(self, sample_image_file, temp_dir):
        """Test validation fails for invalid workers value."""
        parser = create_parser()
        args = parser.parse_args([
            str(sample_image_file),
            '--output-dir', str(temp_dir),
            '--workers', '0'
        ])
        
        with pytest.raises(ValueError, match="--workers must be positive"):
            validate_args(args)
    
    def test_validate_invalid_spacing(self, sample_image_file, temp_dir):
        """Test validation fails for invalid spacing values."""
        parser = create_parser()
        args = parser.parse_args([
            str(sample_image_file),
            '--output-dir', str(temp_dir),
            '--spacing', '1.0'  # Only 1 value
        ])
        
        with pytest.raises(ValueError, match="--spacing must have 2, 3, or 4 values"):
            validate_args(args)
    
    def test_validate_conflicting_verbose_quiet(self, sample_image_file, temp_dir):
        """Test validation fails when both verbose and quiet are set."""
        parser = create_parser()
        args = parser.parse_args([
            str(sample_image_file),
            '--output-dir', str(temp_dir),
            '--verbose',
            '--quiet'
        ])
        
        with pytest.raises(ValueError, match="Cannot use both --verbose and --quiet"):
            validate_args(args)
    
    def test_validate_mask_in_batch_mode(self, sample_csv_file, temp_dir):
        """Test validation fails when --mask is used with CSV input."""
        parser = create_parser()
        args = parser.parse_args([
            str(sample_csv_file),
            '--mask', 'mask.nii.gz',
            '--output-dir', str(temp_dir)
        ])
        
        with pytest.raises(ValueError, match="only valid for single file mode"):
            validate_args(args)
    
    def test_validate_creates_output_dir(self, sample_image_file, temp_dir):
        """Test that validation creates output directory if it doesn't exist."""
        output_dir = temp_dir / "new_output"
        assert not output_dir.exists()
        
        parser = create_parser()
        args = parser.parse_args([
            str(sample_image_file),
            '--output-dir', str(output_dir)
        ])
        
        validate_args(args)
        assert output_dir.exists()


class TestModeDetection:
    """Test mode detection logic."""
    
    def test_detect_single_mode(self):
        """Test detection of single file mode."""
        assert detect_mode('image.nii.gz') == 'single'
        assert detect_mode('image.nii') == 'single'
        assert detect_mode('image.png') == 'single'
    
    def test_detect_batch_mode(self):
        """Test detection of batch mode."""
        assert detect_mode('cases.csv') == 'batch'
        assert detect_mode('data.CSV') == 'batch'


class TestConfigSaving:
    """Test configuration saving."""
    
    def test_save_config(self, temp_dir):
        """Test saving configuration to YAML file."""
        parser = create_parser()
        args = parser.parse_args([
            'image.nii.gz',
            '--output-dir', str(temp_dir),
            '--normalize',
            '--spacing', '1.0', '1.0', '2.0',
            '--methods', 'persistence_stats', 'betti_curve'
        ])
        
        config_path = temp_dir / "saved_config.yaml"
        save_config(args, config_path)
        
        assert config_path.exists()
        
        # Load and verify
        with open(config_path, 'r') as f:
            saved_config = yaml.safe_load(f)
        
        assert saved_config['preprocessing']['normalize'] is True
        assert saved_config['preprocessing']['spacing'] == [1.0, 1.0, 2.0]
        assert saved_config['vectorization']['methods'] == ['persistence_stats', 'betti_curve']


class TestMainFunction:
    """Test main CLI entry point with mocked execution."""
    
    def test_main_help(self):
        """Test that --help works."""
        with patch('sys.argv', ['medtda', '--help']):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 0
    
    def test_main_version(self):
        """Test that --version works."""
        with patch('sys.argv', ['medtda', '--version']):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 0
    
    def test_main_missing_args(self):
        """Test main function with missing required arguments."""
        with patch('sys.argv', ['medtda']):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code != 0
    
    @patch('medtda.cli.process_single_file')
    def test_main_single_file_mode(self, mock_process, sample_image_file, temp_dir):
        """Test main routes to single file processing."""
        mock_process.return_value = 0
        
        with patch('sys.argv', [
            'medtda',
            str(sample_image_file),
            '--output-dir', str(temp_dir)
        ]):
            exit_code = main()
            assert exit_code == 0
            mock_process.assert_called_once()
    
    @patch('medtda.cli.process_batch')
    def test_main_batch_mode(self, mock_process, sample_csv_file, temp_dir):
        """Test main routes to batch processing."""
        mock_process.return_value = 0
        
        with patch('sys.argv', [
            'medtda',
            str(sample_csv_file),
            '--output-dir', str(temp_dir)
        ]):
            exit_code = main()
            assert exit_code == 0
            mock_process.assert_called_once()
    
    def test_main_keyboard_interrupt(self, sample_image_file, temp_dir):
        """Test main handles keyboard interrupt."""
        with patch('medtda.cli.validate_args', side_effect=KeyboardInterrupt()):
            with patch('sys.argv', [
                'medtda',
                str(sample_image_file),
                '--output-dir', str(temp_dir)
            ]):
                exit_code = main()
                assert exit_code == 130


class TestIntegration:
    """Integration tests with actual execution (mocked FeatureExtractor)."""
    
    @patch('medtda.cli.FeatureExtractor')
    def test_single_file_execution(self, mock_extractor, sample_image_file, temp_dir):
        """Test complete single file processing flow."""
        # Mock the extractor
        mock_instance = MagicMock()
        mock_instance.execute.return_value = {
            'feature1': 1.0,
            'feature2': 2.0
        }
        mock_extractor.return_value = mock_instance
        
        with patch('sys.argv', [
            'medtda',
            str(sample_image_file),
            '--output-dir', str(temp_dir),
            '--verbose'
        ]):
            exit_code = main()
            assert exit_code == 0
        
        # Check output files
        features_csv = temp_dir / "test_image_features.csv"
        config_yaml = temp_dir / "test_image_config.yaml"
        
        assert features_csv.exists()
        assert config_yaml.exists()
        
        # Verify CSV content
        df = pd.read_csv(features_csv)
        assert len(df) == 1
        assert 'feature1' in df.columns
        assert 'feature2' in df.columns
    
    @patch('medtda.cli.FeatureExtractor')
    def test_batch_execution(self, mock_extractor, sample_csv_file, temp_dir):
        """Test complete batch processing flow."""
        # Create dummy image files
        for i in range(1, 4):
            img_file = temp_dir / f"img{i}.nii.gz"
            img_file.touch()
        
        # Update CSV with correct paths
        df = pd.DataFrame({
            'id': ['case001', 'case002', 'case003'],
            'image_path': [
                str(temp_dir / 'img1.nii.gz'),
                str(temp_dir / 'img2.nii.gz'),
                str(temp_dir / 'img3.nii.gz')
            ],
            'mask_path': ['', '', '']
        })
        csv_path = temp_dir / "cases.csv"
        df.to_csv(csv_path, index=False)
        
        # Mock the extractor
        mock_instance = MagicMock()
        mock_instance.execute.return_value = {
            'feature1': 1.0,
            'feature2': 2.0
        }
        mock_extractor.return_value = mock_instance
        
        with patch('sys.argv', [
            'medtda',
            str(csv_path),
            '--output-dir', str(temp_dir),
            '--workers', '1'
        ]):
            exit_code = main()
            assert exit_code == 0
        
        # Check output files
        batch_features = temp_dir / "batch_features.csv"
        batch_config = temp_dir / "batch_config.yaml"
        
        assert batch_features.exists()
        assert batch_config.exists()
        
        # Verify CSV content
        result_df = pd.read_csv(batch_features)
        assert len(result_df) == 3
        assert 'id' in result_df.columns
        assert list(result_df['id']) == ['case001', 'case002', 'case003']

    def test_parser_range_options(self, sample_image_file):
        """Test --sample-range and --im-range argument parsing."""
        parser = create_parser()
        args = parser.parse_args([
            str(sample_image_file),
            '--output-dir', './output',
            '--methods', 'betti_curve', 'persistence_image',
            '--sample-range', '0.0', '1.0',
            '--im-range', '0.0', '1.0', '0.0', '0.5',
        ])
        assert args.sample_range == [0.0, 1.0]
        assert args.im_range == [0.0, 1.0, 0.0, 0.5]

    def test_merge_config_with_ranges(self, sample_image_file, temp_dir):
        """Test loading sample_range and im_range from YAML config."""
        cfg = {
            'vectorization': {
                'methods': ['betti_curve', 'persistence_image'],
                'sample_range': [0.1, 0.9],
                'im_range': [0.1, 0.8, 0.0, 0.7],
            }
        }
        parser = create_parser()
        args = parser.parse_args([str(sample_image_file), '--output-dir', str(temp_dir)])
        merged = merge_config_with_args(cfg, args)
        assert merged.sample_range == [0.1, 0.9]
        assert merged.im_range == [0.1, 0.8, 0.0, 0.7]

    def test_batch_fits_ranges_and_reuses_for_test(self, temp_dir):
        """Test batch auto-fitting saves ranges to batch_config.yaml and test reuses them."""
        from PIL import Image
        import warnings

        train_dir = temp_dir / "train_out"
        test_dir = temp_dir / "test_out"
        train_dir.mkdir()
        test_dir.mkdir()

        rng = np.random.default_rng(42)
        train_rows = []
        for idx in range(3):
            img_path = temp_dir / f"train_{idx}.png"
            arr = rng.integers(10 * idx, 200 + 10 * idx, size=(24, 24), dtype=np.uint8)
            Image.fromarray(arr).save(img_path)
            train_rows.append({'id': f'tr_{idx}', 'image_path': str(img_path)})

        test_img = temp_dir / "test_0.png"
        arr_test = rng.integers(20, 220, size=(24, 24), dtype=np.uint8)
        Image.fromarray(arr_test).save(test_img)

        train_csv = temp_dir / "train.csv"
        test_csv = temp_dir / "test.csv"
        pd.DataFrame(train_rows).to_csv(train_csv, index=False)
        pd.DataFrame([{'id': 'te_0', 'image_path': str(test_img)}]).to_csv(test_csv, index=False)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with patch('sys.argv', [
                'medtda', str(train_csv),
                '--output-dir', str(train_dir),
                '--methods', 'betti_curve', 'persistence_image',
                '--quiet',
            ]):
                assert main() == 0

        range_warnings = [w for w in caught if 'is not set' in str(w.message)]
        assert len(range_warnings) == 0

        saved_cfg = load_config(str(train_dir / "batch_config.yaml"))
        assert saved_cfg['vectorization']['sample_range'] is not None
        assert len(saved_cfg['vectorization']['sample_range']) == 2
        assert saved_cfg['vectorization']['im_range'] is not None
        assert len(saved_cfg['vectorization']['im_range']) == 4

        with warnings.catch_warnings(record=True) as caught_test:
            warnings.simplefilter("always")
            with patch('sys.argv', [
                'medtda', str(test_csv),
                '--config', str(train_dir / "batch_config.yaml"),
                '--output-dir', str(test_dir),
                '--quiet',
            ]):
                assert main() == 0

        test_warnings = [w for w in caught_test if 'is not set' in str(w.message)]
        assert len(test_warnings) == 0
        test_df = pd.read_csv(test_dir / "batch_features.csv")
        assert len(test_df) == 1
        assert test_df.loc[0, 'status'] == 'success'

    def test_batch_fits_learned_methods_and_reuses_for_test(self, temp_dir):
        """Test batch auto-fitting saves fitted_vectorizers.pkl and test reuses it."""
        from PIL import Image
        import warnings

        train_dir = temp_dir / "train_learned"
        test_dir = temp_dir / "test_learned"
        train_dir.mkdir()
        test_dir.mkdir()

        rng = np.random.default_rng(7)
        train_rows = []
        for idx in range(3):
            img_path = temp_dir / f"l_train_{idx}.png"
            arr = rng.integers(0, 255, size=(24, 24), dtype=np.uint8)
            Image.fromarray(arr).save(img_path)
            train_rows.append({'id': f'tr_{idx}', 'image_path': str(img_path)})

        test_img = temp_dir / "l_test_0.png"
        Image.fromarray(rng.integers(0, 255, size=(24, 24), dtype=np.uint8)).save(test_img)

        train_csv = temp_dir / "l_train.csv"
        test_csv = temp_dir / "l_test.csv"
        pd.DataFrame(train_rows).to_csv(train_csv, index=False)
        pd.DataFrame([{'id': 'te_0', 'image_path': str(test_img)}]).to_csv(test_csv, index=False)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with patch('sys.argv', [
                'medtda', str(train_csv),
                '--output-dir', str(train_dir),
                '--methods', 'atol', 'template_function', 'adaptive_template',
                '--quiet',
            ]):
                assert main() == 0

        fit_warnings = [w for w in caught if 'is not set' in str(w.message)]
        assert len(fit_warnings) == 0

        fitted_pkl = train_dir / "fitted_vectorizers.pkl"
        assert fitted_pkl.exists()
        saved_cfg = load_config(str(train_dir / "batch_config.yaml"))
        assert saved_cfg['vectorization']['fitted_model'] == str(fitted_pkl)

        with warnings.catch_warnings(record=True) as caught_test:
            warnings.simplefilter("always")
            with patch('sys.argv', [
                'medtda', str(test_csv),
                '--config', str(train_dir / "batch_config.yaml"),
                '--output-dir', str(test_dir),
                '--quiet',
            ]):
                assert main() == 0

        test_warnings = [w for w in caught_test if 'is not set' in str(w.message)]
        assert len(test_warnings) == 0
        test_df = pd.read_csv(test_dir / "batch_features.csv")
        assert len(test_df) == 1
        assert test_df.loc[0, 'status'] == 'success'

    def _make_split_csv(self, temp_dir):
        """Create a batch CSV with a 'split' column; test image has a wider range."""
        from PIL import Image

        rows = []
        for idx in range(3):
            img_path = temp_dir / f"s_train_{idx}.png"
            arr = np.full((24, 24), 100, dtype=np.uint8)
            arr[4:20, 4:20] = 100 + 10 * idx
            arr[8:16, 8:16] = 120
            Image.fromarray(arr).save(img_path)
            rows.append({'id': f'tr_{idx}', 'image_path': str(img_path), 'split': 'train'})

        test_img = temp_dir / "s_test_0.png"
        arr_test = np.full((24, 24), 0, dtype=np.uint8)
        arr_test[4:20, 4:20] = 255
        arr_test[8:16, 8:16] = 30
        Image.fromarray(arr_test).save(test_img)
        rows.append({'id': 'te_0', 'image_path': str(test_img), 'split': 'test'})

        csv_path = temp_dir / "split_cases.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        return csv_path

    def test_batch_fit_split_uses_training_rows_only(self, temp_dir):
        """Test --fit-split fits ranges on training rows and vectorizes all rows."""
        csv_path = self._make_split_csv(temp_dir)
        out_split = temp_dir / "out_split"
        out_all = temp_dir / "out_all"

        with patch('sys.argv', [
            'medtda', str(csv_path),
            '--output-dir', str(out_split),
            '--methods', 'betti_curve',
            '--fit-split', 'train',
            '--quiet',
        ]):
            assert main() == 0

        with patch('sys.argv', [
            'medtda', str(csv_path),
            '--output-dir', str(out_all),
            '--methods', 'betti_curve',
            '--quiet',
        ]):
            assert main() == 0

        cfg_split = load_config(str(out_split / "batch_config.yaml"))
        cfg_all = load_config(str(out_all / "batch_config.yaml"))
        assert cfg_split['vectorization']['fit_split'] == 'train'
        # The test image (wider intensity range) must not affect the fitted range
        sr_split = cfg_split['vectorization']['sample_range']
        sr_all = cfg_all['vectorization']['sample_range']
        assert sr_split[0] >= 100
        assert sr_all[0] < sr_split[0]

        df = pd.read_csv(out_split / "batch_features.csv")
        assert len(df) == 4
        assert (df['status'] == 'success').all()

    def test_batch_fit_split_reused_config_without_split_column(self, temp_dir):
        """Test a config saved with fit_split works on a test CSV without 'split'."""
        from PIL import Image

        csv_path = self._make_split_csv(temp_dir)
        train_dir = temp_dir / "split_train"
        test_dir = temp_dir / "split_test"
        with patch('sys.argv', [
            'medtda', str(csv_path),
            '--output-dir', str(train_dir),
            '--methods', 'betti_curve',
            '--fit-split', 'train',
            '--quiet',
        ]):
            assert main() == 0

        test_img = temp_dir / "plain_test.png"
        Image.fromarray(np.full((24, 24), 50, dtype=np.uint8)).save(test_img)
        test_csv = temp_dir / "plain_test.csv"
        pd.DataFrame([{'id': 'te_1', 'image_path': str(test_img)}]).to_csv(test_csv, index=False)

        with patch('sys.argv', [
            'medtda', str(test_csv),
            '--config', str(train_dir / "batch_config.yaml"),
            '--output-dir', str(test_dir),
            '--quiet',
        ]):
            assert main() == 0

    def test_batch_fit_split_errors(self, temp_dir, capsys):
        """Test --fit-split fails clearly without a split column or matching rows."""
        csv_path = self._make_split_csv(temp_dir)

        with patch('sys.argv', [
            'medtda', str(csv_path),
            '--output-dir', str(temp_dir / "err1"),
            '--methods', 'betti_curve',
            '--fit-split', 'validation',
            '--quiet',
        ]):
            assert main() == 1
        assert "split == 'validation'" in capsys.readouterr().err

        no_split_csv = temp_dir / "no_split.csv"
        pd.read_csv(csv_path).drop(columns=['split']).to_csv(no_split_csv, index=False)
        with patch('sys.argv', [
            'medtda', str(no_split_csv),
            '--output-dir', str(temp_dir / "err2"),
            '--methods', 'betti_curve',
            '--fit-split', 'train',
            '--quiet',
        ]):
            assert main() == 1
        assert "requires a 'split' column" in capsys.readouterr().err

    def test_batch_fit_all_rows_prints_leakage_warning(self, temp_dir, capsys):
        """Test fitting on all rows warns about possible test leakage."""
        csv_path = self._make_split_csv(temp_dir)
        with patch('sys.argv', [
            'medtda', str(csv_path),
            '--output-dir', str(temp_dir / "out_warn"),
            '--methods', 'betti_curve',
        ]):
            assert main() == 0
        assert "--fit-split" in capsys.readouterr().err

    def test_random_state_parsing_and_config(self, sample_image_file, temp_dir):
        """Test --random-state parsing, config merge, and saving."""
        parser = create_parser()
        args = parser.parse_args([str(sample_image_file), '--output-dir', str(temp_dir)])
        assert args.random_state == 1

        merged = merge_config_with_args({'vectorization': {'random_state': 7}}, args)
        assert merged.random_state == 7

        args_cli = parser.parse_args([
            str(sample_image_file), '--output-dir', str(temp_dir), '--random-state', '3'
        ])
        assert args_cli.random_state == 3

        save_config(args_cli, temp_dir / "rs_config.yaml")
        assert load_config(str(temp_dir / "rs_config.yaml"))['vectorization']['random_state'] == 3

    def test_batch_method_params_applied_saved_and_reused(self, temp_dir):
        """Test per-method params from the config reach vectorizers and the saved config."""
        from PIL import Image

        rng = np.random.default_rng(3)
        rows = []
        for idx in range(3):
            img_path = temp_dir / f"mp_{idx}.png"
            Image.fromarray(rng.integers(0, 255, size=(24, 24), dtype=np.uint8)).save(img_path)
            rows.append({'id': f'c_{idx}', 'image_path': str(img_path)})
        csv_path = temp_dir / "mp_cases.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        method_params = {
            'persistence_curve': {'curve': 'normalized_life', 'resolution': 7, 'sigma': 2.0},
            'topological_vector': {'threshold': 3},
        }
        cfg_path = temp_dir / "mp_config.yaml"
        with open(cfg_path, 'w') as f:
            yaml.dump({'vectorization': {
                'methods': ['persistence_curve', 'topological_vector'],
                'method_params': method_params,
            }}, f)

        train_dir = temp_dir / "mp_train"
        with patch('sys.argv', [
            'medtda', str(csv_path), '--config', str(cfg_path),
            '--output-dir', str(train_dir), '--quiet',
        ]):
            assert main() == 0

        df = pd.read_csv(train_dir / "batch_features.csv")
        assert (df['status'] == 'success').all()
        assert len([c for c in df.columns if c.startswith('persistence_curve_H0_')]) == 7
        assert len([c for c in df.columns if c.startswith('topological_vector_H0_')]) == 3

        saved_cfg = load_config(str(train_dir / "batch_config.yaml"))
        assert saved_cfg['vectorization']['method_params'] == method_params

        reuse_dir = temp_dir / "mp_reuse"
        with patch('sys.argv', [
            'medtda', str(csv_path), '--config', str(train_dir / "batch_config.yaml"),
            '--output-dir', str(reuse_dir), '--quiet',
        ]):
            assert main() == 0
        df_reuse = pd.read_csv(reuse_dir / "batch_features.csv")
        pd.testing.assert_frame_equal(df, df_reuse)

    def test_batch_spectral_fits_range_on_train_and_reuses(self, temp_dir):
        """Test --spectral: value_range from training rows, saved, reused on test data."""
        import warnings

        csv_path = self._make_split_csv(temp_dir)
        cfg_path = temp_dir / "spectral_cfg.yaml"
        with open(cfg_path, 'w') as f:
            yaml.dump({'spectral': {'n_isovalues': 3, 'n_eigenvalues': 2}}, f)

        train_dir = temp_dir / "spec_train"
        with patch('sys.argv', [
            'medtda', str(csv_path), '--config', str(cfg_path),
            '--output-dir', str(train_dir), '--spectral',
            '--fit-split', 'train', '--quiet',
        ]):
            assert main() == 0

        saved = load_config(str(train_dir / "batch_config.yaml"))
        assert saved['spectral']['enabled'] is True
        lo, hi = saved['spectral']['value_range']
        # Training images have values 100-120; the wider test image must not count
        assert lo >= 100 and hi <= 120

        df = pd.read_csv(train_dir / "batch_features.csv")
        assert (df['status'] == 'success').all()
        spectral_cols = [c for c in df.columns if c.startswith('big_laplacian_')]
        assert len(spectral_cols) == 3 * (1 + 2 + 2)
        assert any(c.startswith('persistence_stats_') for c in df.columns)

        test_dir = temp_dir / "spec_test"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with patch('sys.argv', [
                'medtda', str(csv_path), '--config', str(train_dir / "batch_config.yaml"),
                '--output-dir', str(test_dir), '--quiet',
            ]):
                assert main() == 0
        assert not [w for w in caught if 'value_range' in str(w.message)]
        df_test = pd.read_csv(test_dir / "batch_features.csv")
        assert sorted(c for c in df_test.columns if c.startswith('big_laplacian_')) == sorted(spectral_cols)

    def test_batch_lbp_rips_config_applied_and_saved(self, temp_dir):
        """Test --complex lbp_rips with an 'lbp' config section."""
        csv_path = self._make_split_csv(temp_dir)
        cfg_path = temp_dir / "lbp_cfg.yaml"
        with open(cfg_path, 'w') as f:
            yaml.dump({'lbp': {'run_lengths': [4], 'starts': [0, 1], 'max_edge_length': 10}}, f)

        out_dir = temp_dir / "lbp_out"
        with patch('sys.argv', [
            'medtda', str(csv_path), '--config', str(cfg_path),
            '--output-dir', str(out_dir), '--complex', 'lbp_rips', '--quiet',
        ]):
            assert main() == 0

        saved = load_config(str(out_dir / "batch_config.yaml"))
        assert saved['persistent_homology']['complex_type'] == 'lbp_rips'
        assert saved['lbp'] == {'run_lengths': [4], 'starts': [0, 1], 'max_edge_length': 10}
        df = pd.read_csv(out_dir / "batch_features.csv")
        assert (df['status'] == 'success').all()
        assert 'persistence_stats_k4r0_H1_count' in df.columns
        assert 'persistence_stats_k4r1_H0_count' in df.columns

    def test_batch_channel_mode_hed(self, temp_dir):
        """Test --channel-mode hed on RGB images with a fitted range."""
        from PIL import Image

        rng = np.random.default_rng(12)
        rows = []
        for idx in range(3):
            path = temp_dir / f"he_{idx}.png"
            Image.fromarray(rng.integers(0, 256, (20, 20, 3), dtype=np.uint8)).save(path)
            rows.append({'id': f'c{idx}', 'image_path': str(path)})
        csv_path = temp_dir / "he.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        out_dir = temp_dir / "he_out"
        with patch('sys.argv', [
            'medtda', str(csv_path), '--output-dir', str(out_dir),
            '--channel-mode', 'hed', '--channel-names', 'H', 'E',
            '--methods', 'persistence_stats', 'betti_curve', '--normalize', '--quiet',
        ]):
            assert main() == 0

        df = pd.read_csv(out_dir / "batch_features.csv")
        assert (df['status'] == 'success').all()
        assert 'persistence_stats_H_H0_count' in df.columns
        assert 'betti_curve_E_H1_f0' in df.columns
        assert not any(c.startswith('persistence_stats_D_') for c in df.columns)
        saved = load_config(str(out_dir / "batch_config.yaml"))
        assert saved['channels'] == {'mode': 'hed', 'names': ['H', 'E'], 'columns': None}

    def test_batch_channel_columns_multi_sequence(self, temp_dir):
        """Test --channel-columns with one image path column per sequence."""
        from PIL import Image

        rng = np.random.default_rng(13)
        rows = []
        for idx in range(2):
            row = {'id': f'p{idx}'}
            for seq in ('T1', 'T2'):
                path = temp_dir / f"{seq}_{idx}.png"
                Image.fromarray(rng.integers(0, 255, (16, 16), dtype=np.uint8)).save(path)
                row[seq] = str(path)
            rows.append(row)
        csv_path = temp_dir / "mri.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        out_dir = temp_dir / "mri_out"
        with patch('sys.argv', [
            'medtda', str(csv_path), '--output-dir', str(out_dir),
            '--channel-columns', 'T1', 'T2', '--spectral', '--quiet',
        ]):
            assert main() == 0
        df = pd.read_csv(out_dir / "batch_features.csv")
        assert (df['status'] == 'success').all()
        assert 'persistence_stats_T2_H1_count' in df.columns
        assert 'big_laplacian_T1_c0_betti0' in df.columns

    def test_channel_options_validation(self, sample_image_file, sample_csv_file, temp_dir):
        """Test invalid channel option combinations."""
        parser = create_parser()
        args = parser.parse_args([
            str(sample_image_file), '--output-dir', str(temp_dir), '--channel-columns', 'T1',
        ])
        with pytest.raises(ValueError, match="only valid in batch mode"):
            validate_args(args)
        args = parser.parse_args([
            str(sample_csv_file), '--output-dir', str(temp_dir),
            '--channel-columns', 'T1', '--channel-mode', 'rgb',
        ])
        with pytest.raises(ValueError, match="cannot be combined"):
            validate_args(args)

    def test_batch_filtrations_cli_and_config(self, temp_dir):
        """Test --filtrations and filtration mappings from the config file."""
        csv_path = self._make_split_csv(temp_dir)
        cfg_path = temp_dir / "filt_cfg.yaml"
        with open(cfg_path, 'w') as f:
            yaml.dump({'persistent_homology': {
                'filtrations': ['intensity', {'name': 'gradient', 'sigma': 2}],
            }}, f)
        out_dir = temp_dir / "filt_out"
        with patch('sys.argv', [
            'medtda', str(csv_path), '--config', str(cfg_path),
            '--output-dir', str(out_dir), '--quiet',
        ]):
            assert main() == 0
        df = pd.read_csv(out_dir / "batch_features.csv")
        assert (df['status'] == 'success').all()
        assert 'persistence_stats_gradient2_H0_count' in df.columns
        assert 'persistence_stats_intensity_H1_count' in df.columns
        saved = load_config(str(out_dir / "batch_config.yaml"))
        assert saved['persistent_homology']['filtrations'] == [
            'intensity', {'name': 'gradient', 'sigma': 2},
        ]

        parser = create_parser()
        args = parser.parse_args([
            str(csv_path), '--output-dir', str(temp_dir), '--filtrations', 'curvature',
        ])
        with pytest.raises(ValueError, match="Unknown filtration"):
            validate_args(args)

    def test_batch_fit_keeps_given_fitted_model_and_ranges(self, temp_dir, monkeypatch):
        """Test fitting other ranges does not refit a given model or replace given ranges."""
        from PIL import Image
        import pickle

        monkeypatch.chdir(temp_dir)
        rng = np.random.default_rng(11)

        def make_csv(name, n, low):
            rows = []
            for idx in range(n):
                path = temp_dir / f"{name}_{idx}.png"
                arr = rng.integers(low, low + 120, size=(24, 24), dtype=np.uint8)
                Image.fromarray(arr).save(path)
                rows.append({'id': f'{name}_{idx}', 'image_path': str(path)})
            csv = temp_dir / f"{name}.csv"
            pd.DataFrame(rows).to_csv(csv, index=False)
            return csv

        train_csv, test_csv = make_csv('train', 3, 0), make_csv('test', 3, 120)

        def run(csv, out, *extra):
            with patch('sys.argv', ['medtda', str(csv), '--output-dir', out, '--quiet', *extra]):
                assert main() == 0
            return pd.read_csv(temp_dir / out / "batch_features.csv")

        # A relative output directory still gives an absolute model path
        run(train_csv, 'train_out', '--methods', 'atol')
        saved = load_config(str(temp_dir / 'train_out' / 'batch_config.yaml'))
        fitted = Path(saved['vectorization']['fitted_model'])
        assert fitted.is_absolute() and fitted.exists()
        models = pickle.loads(fitted.read_bytes())

        # Reference runs that need no fitting
        atol_only = run(test_csv, 'ref_atol', '--methods', 'atol', '--fitted-model', str(fitted))
        betti_only = run(test_csv, 'ref_betti', '--methods', 'betti_curve', '--sample-range', '0', '1')

        # betti_curve needs a fitted sample_range: atol must keep the given model
        both = run(test_csv, 'both', '--methods', 'betti_curve', 'atol', '--fitted-model', str(fitted))
        atol_cols = [c for c in atol_only.columns if c.startswith('atol_')]
        assert atol_cols
        pd.testing.assert_frame_equal(both[atol_cols], atol_only[atol_cols])
        assert pickle.loads(fitted.read_bytes()).keys() == models.keys()

        # persistence_image needs a fitted im_range: the given sample_range is kept
        both = run(test_csv, 'ranges', '--methods', 'betti_curve', 'persistence_image',
                   '--sample-range', '0', '1')
        betti_cols = [c for c in betti_only.columns if c.startswith('betti_curve_')]
        assert betti_cols
        pd.testing.assert_frame_equal(both[betti_cols], betti_only[betti_cols])
        saved = load_config(str(temp_dir / 'ranges' / 'batch_config.yaml'))
        assert saved['vectorization']['sample_range'] == [0.0, 1.0]

    def test_batch_ect_fits_radius_on_train_rows(self, temp_dir):
        """Test --ect: radius from training masks, saved, features in the output."""
        from PIL import Image

        rows = []
        for idx, (radius, split) in enumerate([(5, 'train'), (8, 'train'), (11, 'test')]):
            img_path = temp_dir / f"ect_img_{idx}.png"
            mask_path = temp_dir / f"ect_mask_{idx}.png"
            yy, xx = np.indices((30, 30))
            disk = ((yy - 15) ** 2 + (xx - 15) ** 2 < radius ** 2).astype(np.uint8) * 255
            Image.fromarray(np.random.default_rng(idx).integers(0, 255, (30, 30), dtype=np.uint8)).save(img_path)
            Image.fromarray(disk).save(mask_path)
            rows.append({'id': f'e{idx}', 'image_path': str(img_path),
                         'mask_path': str(mask_path), 'split': split})
        csv_path = temp_dir / "ect.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        cfg_path = temp_dir / "ect_cfg.yaml"
        with open(cfg_path, 'w') as f:
            yaml.dump({'ect': {'n_directions': 4, 'resolution': 6}}, f)

        out_dir = temp_dir / "ect_out"
        with patch('sys.argv', [
            'medtda', str(csv_path), '--config', str(cfg_path), '--output-dir', str(out_dir),
            '--ect', '--fit-split', 'train', '--quiet',
        ]):
            assert main() == 0
        saved = load_config(str(out_dir / "batch_config.yaml"))
        assert saved['ect']['enabled'] is True
        # The largest training disk has radius 8; the test disk (11) must not count
        assert 7 < saved['ect']['radius'] < 8
        df = pd.read_csv(out_dir / "batch_features.csv")
        assert (df['status'] == 'success').all()
        assert len([c for c in df.columns if c.startswith('ect_')]) == 4 * 6

    def test_lbp_config_validation(self, sample_image_file, temp_dir):
        """Test unknown keys in the lbp config section."""
        parser = create_parser()
        args = parser.parse_args([str(sample_image_file), '--output-dir', str(temp_dir)])
        args = merge_config_with_args({'lbp': {'geometry': 3}}, args)
        with pytest.raises(ValueError, match="Unknown key"):
            validate_args(args)

    def test_spectral_config_validation(self, sample_image_file, temp_dir):
        """Test unknown keys in the spectral config section."""
        parser = create_parser()
        args = parser.parse_args([str(sample_image_file), '--output-dir', str(temp_dir)])
        args = merge_config_with_args({'spectral': {'enabled': True, 'n_eigen': 3}}, args)
        assert args.spectral is True
        with pytest.raises(ValueError, match="Unknown key"):
            validate_args(args)

    @pytest.mark.parametrize("method_params, message", [
        (['threshold'], "must be a mapping of method name"),
        ({'betti_curve': {'resolution': 5}}, "not in the enabled methods"),
        ({'topological_vector': 5}, "must be a mapping of parameter"),
        ({'topological_vector': {'treshold': 5}}, "unknown parameter 'treshold'"),
        ({'persistence_curve': {'sample_range': [0, 1]}}, "cannot set 'sample_range'"),
        ({'atol': {'fitted_model': 'x.pkl'}}, "cannot set 'fitted_model'"),
    ])
    def test_method_params_validation(self, sample_image_file, temp_dir, method_params, message):
        """Test that malformed method_params fail before processing starts."""
        parser = create_parser()
        args = parser.parse_args([
            str(sample_image_file), '--output-dir', str(temp_dir),
            '--methods', 'topological_vector', 'persistence_curve', 'atol',
        ])
        args = merge_config_with_args(
            {'vectorization': {'method_params': method_params}}, args
        )
        with pytest.raises(ValueError, match=message):
            validate_args(args)

    def test_method_params_default_saved_as_none(self, sample_image_file, temp_dir):
        """Test that configs without method_params save and validate cleanly."""
        parser = create_parser()
        args = parser.parse_args([str(sample_image_file), '--output-dir', str(temp_dir)])
        args = merge_config_with_args({}, args)
        validate_args(args)
        save_config(args, temp_dir / "plain_config.yaml")
        saved = load_config(str(temp_dir / "plain_config.yaml"))
        assert saved['vectorization']['method_params'] is None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
