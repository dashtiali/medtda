# Med-TDA experiments

Code, settings, case lists and splits of the experiments in the Med-TDA paper. The images are not included; download each dataset from its source.

- **Splits:** 20 repeated stratified 80/20 train/test splits, grouped by patient.
- **Fitting:** the feature filters, the scaler and `C` are fitted on the training cases only.
- **Baseline:** PyRadiomics, with paired comparisons.

## Layout

| Path | Contents |
|---|---|
| `datasets/<name>.yaml` | Dataset config: data root, Med-TDA and PyRadiomics settings, feature sets, model settings, exclusions |
| `manifests/<name>.csv` | Cases: `id, image, mask, label, group, original_split` (paths relative to `data_root`) |
| `scripts/dataset_preparation/` | Dataset preparation, run once per dataset: `prepare_<dataset>.py` (images, ROIs, manifest, fixed split) and `splits.py` (repeated splits) |
| `scripts/` | Experiment pipeline (`run_experiment.py` runs the steps; `summarize.py` makes the tables and figures in `summary/`) |
| `run.sh` | Starts a run in the background with a dated log in `logs/` |
| `environment/` | Exact package versions used for the paper (Python 3.10, Linux) |
| `results/<name>/` | `splits.csv`: the repeated splits used in the paper. The other outputs are created by the runs |

## Setup

```bash
python3 -m venv ~/envs/medtda-exp && source ~/envs/medtda-exp/bin/activate
pip install -r requirements.txt    # medtda 0.2.0 from PyPI, PyRadiomics from GitHub (needs git)
```

For the paper, the `radiomics` step ran in its own environment. To use the same package versions, make two Python 3.10 environments, one from `environment/medtda.txt` and one from `environment/pyradiomics.txt`, and choose the interpreter for each step:

```bash
PYTHON=~/envs/medtda/bin/python ./run.sh mct_ltdiag check,splits,tda 16
PYTHON=~/envs/pyradiomics/bin/python ./run.sh mct_ltdiag radiomics 16
PYTHON=~/envs/medtda/bin/python ./run.sh mct_ltdiag evaluate,report 16
```

`run.sh` runs in the background, so wait for each command to finish before starting the next.

## Dataset preparation

This step only builds the input cases and is separate from the Med-TDA preprocessing (resampling, normalization, cropping), which is set in `datasets/<name>.yaml` and runs in the `tda` step.

| Script | Datasets | What it writes |
|---|---|---|
| `prepare_mct_ltdiag.py` | `mct_ltdiag` | Binary lesion masks |
| `prepare_cbis_ddsm.py` | `cbis_ddsm_roi` | 128 x 128 ROIs |
| `prepare_brats.py` | `brats`, `brats_t1ce`, `brats_imagenorm` | Whole-tumour masks |
| `prepare_busbra.py` | `busbra`, `busbra_box` | Box ROIs |
| `prepare_bracs.py` | `bracs`, `bracs_7class` | Greyscale, downsampled ROIs |
| `prepare_nct_crc.py` | `nct_crc` | Greyscale patches |

```bash
python scripts/dataset_preparation/prepare_mct_ltdiag.py --data-root /path/to/MCT-LTDiag
```

Each script also writes the manifest, with the fixed train/test split in `original_split`. The manifests used in the paper are in `manifests/`. The expected folder layout is described at the top of each script.

Then set `data_root` in `datasets/<name>.yaml` to the prepared folder. The repeated splits used in the paper are in `results/<name>/splits.csv`, and the `splits` step below reuses them.

## Running

```bash
chmod +x run.sh                                   # once
./run.sh mct_ltdiag all 16                        # dataset(s), steps, parallel workers
./run.sh "cbis_ddsm_roi mct_ltdiag" all 16        # several datasets, one after the other
./run.sh cbis_ddsm_roi evaluate                   # one step
tail -f logs/<log file>                           # follow
kill -- -<PID>                                    # stop (PID printed at start)
```

The steps are `check`, `splits`, `tda`, `radiomics`, `evaluate` and `report`. For `nct_crc`, run all steps except `evaluate` (its patches cannot be grouped by patient). Every step reuses finished outputs, so a stopped run can be started again. Use `--force` with `run_experiment.py` to recompute.

Start with `./run.sh <dataset> check` to confirm all files are found.

## Outputs (`results/<name>/`)

| Output | Contents |
|---|---|
| `splits.csv` | The repeated splits (kept and reused) |
| `barcodes/`, `barcodes_timing.csv` | Cached barcodes and time per case |
| `features/tda_<set>/` | TDA features: `all.csv`, or `repeat_XX.csv` when fitted per repeat |
| `features/radiomics/all.csv`, `radiomics_timing.csv` | PyRadiomics features and time per case |
| `evaluation/metrics_per_repeat.csv`, `predictions.csv` | Test metrics and predictions |
| `evaluation/summary.csv` | Mean, SD and 2.5/97.5 percentiles across repeats |
| `evaluation/comparisons.csv` | TDA vs PyRadiomics: corrected resampled t-test and Wilcoxon test |
| `evaluation/delong_per_repeat.csv` | DeLong tests per repeat (two classes) |
| `report/` | Fixed split: metrics with bootstrap CIs, AUC tests, confusion matrices and SHAP plots |
| `run_info/` | Config copy, versions and `pip freeze` of every run |
