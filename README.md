# EchinoMIL

**Patient-level gated-attention multiple instance learning for differentiating alveolar and cystic echinococcosis across heterogeneous ultrasound archives.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8.0-ee4c2c.svg)](https://pytorch.org/)

Official source code accompanying the manuscript:
> *Patient-level deep learning differentiates alveolar and cystic echinococcosis across heterogeneous ultrasound archives* (*Nature Communications*, 2026).

---

## 1. Overview & Architecture

Routine hepatic echinococcosis ultrasound archives vary dramatically across care settings, ranging from a single static screenshot to dozens of views or dynamic lesion-sweep videos. Single-image classifiers depend heavily on manual frame selection and exhibit substantial prediction instability across archived views of the same patient.

**EchinoMIL** formulates alveolar echinococcosis (`AE = 0`) versus cystic echinococcosis (`CE = 1`) differentiation directly at the **patient level**, natively aggregating any number (`N >= 1`) of uncurated static ultrasound images or deterministically sampled lesion-sweep video frames without manual image selection or lesion delineation.

### Two-Stage Framework

1. **Deterministic Preprocessing & Label-Free Sampling**:
   - Deterministic ultrasound region-of-interest (ROI) cropping (`black_threshold = 18`, fixed border margins, `224 x 224` resize for Swin-T, ImageNet normalization) with SHA-256 exact deduplication and dHash/pHash cross-patient near-duplicate screening.
   - Sequential video decoding and deterministic, label-/model-free frame sampling across equally spaced clip intervals (primary budget `<= 8` frames from 32 candidates in 8 groups with `[1, 2, 0, 3]` centre-out selection, rejecting low-information frames with ROI grey-level SD `< 5` and near-duplicates with `dHash <= 2` and `pHash <= 4`; sensitivity budgets `1, 2, 4, 16` frames).
2. **Stage 1 — Shared Image Encoder (`Swin-T`)**:
   - ImageNet-pretrained Swin-T (`torchvision`) trained with inverse-frequency class-weighted cross-entropy (`label_smoothing = 0.1`), 5 frozen-backbone warm-up epochs followed by cosine annealing, and Mixup (`alpha = 0.15`, first 80% of epochs).
   - Each image/frame is represented as a **769-dimensional vector**: the 768-d global pooled Swin-T embedding concatenated with the 1-d uncalibrated image-level CE softmax probability.
3. **Stage 2 — Gated-Attention MIL Aggregator & Calibration**:
   - With the Stage-1 encoder frozen, each patient bag `{x_i}_{i=1..N}` (`x_i in R^769`) is projected via `Linear(769 -> 256) + ReLU + Dropout(0.25)` and pooled by 128-d gated attention `a_i = softmax(w^T [tanh(V h_i) * sigmoid(U h_i)])`, followed by `Dropout(0.25) -> Linear(256 -> 2)`.
   - Fold-wise scalar temperature scaling is fitted solely on inner-validation patient logits by minimizing negative log-likelihood (NLL) and applied only to patient logits (never to input image probabilities).
   - External inference averages the five frozen, temperature-scaled fold CE probabilities at a fixed `0.5` decision threshold.

### Included Self-Contained Ablations & Analysis Modules

- **Internal design ablations** (pure PyTorch, zero external package forks):
  - Alternative encoder: `EfficientNet-B2` (`384 x 384`, `1,409`-d representation).
  - Alternative aggregators on identical 769-d Swin-T features: uncalibrated `probability_mean`, trained `feature_mean`, `set_transformer` (1 ISAB + PMA), and `mamba_style` causal selective state-space aggregator (ordered by image CE probability).
  - Partial encoder fine-tuning during Stage 2 (`last_block` and `last_stage`).
- **Statistical, calibration, and interpretability suite** (pure NumPy/SciPy/PyTorch, no `scikit-learn` required):
  - Single-image instability analysis (Q1: 100 random draws, Wilson CI, probability range, archive-size strata, exact pairwise disagreement `2 k_1 k_0 / [N (N - 1)]`).
  - Multi-image budget & exact-`k` analyses (Q2) and external static/video/paired analyses (Q3).
  - Class-/fold-stratified bootstrap 95% CIs, two-sided paired permutation tests `P = (k + 1) / (n + 1)`, and exact scale-invariant fast DeLong tests.
  - Calibration-in-the-large (CITL), joint logistic calibration intercept/slope, 10-bin reliability diagrams, exploratory post-hoc logistic recalibration, AE-prioritized threshold-referral sweeps, and matched-specificity sensitivity checks.
  - Gated-attention entropy (`H / ln N`), attention deletion sensitivity, and exploratory end-to-end patient-level Swin-T Grad-CAM (differentiating through both 768-d embedding and 1-d frame-probability pathways) with active-sector spatial concentration analysis.

*Note: External published comparator models and foundation-model baselines evaluated in the manuscript are maintained separately in their respective upstream repositories and are not redistributed in this codebase.*

### Manuscript Performance Summary (Reference)

| Cohort & Modality | Patients (`n`) | AUROC | Notes |
| --- | --- | --- | --- |
| Development (Xining, static, 5-fold CV) | 540 | `0.865 +/- 0.032` | Five-fold mean +/- SD (`+0.133` vs random single image) |
| External 1 (Chengduo, static all views) | 168 | `0.819` (0.740--0.887) | Median 2 static views/patient |
| External 1 (Chengduo, 8-frame video) | 161 | `0.839` (0.764--0.906) | Median desktop CPU latency `1.40 s`/patient |
| External 2 (Guoluo, static all views) | 565 | `0.828` (0.787--0.865) | Single-image (`n=407`): `0.802`; multi-image (`n=158`): `0.892` |
| External 2 (Guoluo, 8-frame video) | 532 | `0.833` (0.788--0.872) | Median desktop CPU latency `1.36 s`/patient |

---

## 2. Repository Structure

```text
EchinoMIL/
├── CITATION.cff                         # Machine-readable citation metadata (CFF 1.2.0)
├── LICENSE                              # MIT License
├── README.md                            # Project documentation & usage instructions
├── pyproject.toml                       # Installable Python package specification (src layout)
├── requirements.txt                     # Minimal runtime and test dependencies
├── configs/
│   ├── echinomil_swin_t.yaml            # Primary two-stage Swin-T + Gated Attention MIL config
│   ├── ablation_efficientnet_b2.yaml    # EfficientNet-B2 (384x384) encoder ablation config
│   ├── ablation_aggregators.yaml        # Aggregator & partial fine-tuning ablation configs
│   └── temperatures_template.json       # Schema template for 5-fold inner-val temperatures
├── docs/
│   ├── DATA_SCHEMA.md                   # Exact de-identified CSV/JSON manifest & output schemas
│   └── CODE_AVAILABILITY_DRAFT.tex      # Ready-to-paste LaTeX Code availability snippet
├── src/echinomil/
│   ├── utils.py                         # Deterministic seeding, strict FP32 config, JSON I/O
│   ├── data/
│   │   ├── roi.py                       # Deterministic ultrasound ROI cropping & transforms
│   │   ├── dedup.py                     # SHA-256 exact dedup & dHash/pHash near-dup screening
│   │   ├── splits.py                    # Leakage-free patient-grouped 5-fold outer/inner splits
│   │   ├── video.py                     # Sequential video decoding & 1/2/4/8/16-frame sampling
│   │   ├── datasets.py                  # Image-level and patient-bag PyTorch datasets
│   │   └── synthetic.py                 # Synthetic ultrasound image & video generator for demos
│   ├── models/
│   │   ├── encoders.py                  # Swin-T (769-d + spatial tokens) & EfficientNet-B2 (1,409-d)
│   │   ├── aggregators.py               # GatedAttentionMIL, FeatureMeanMIL, ProbabilityMeanAggregator
│   │   ├── set_transformer.py           # Pure-PyTorch Set Transformer (ISAB + PMA)
│   │   ├── mamba.py                     # Pure-PyTorch causal selective SSM aggregator
│   │   ├── partial_mil.py               # End-to-end partial fine-tuning (last_block / last_stage)
│   │   └── checkpoint.py                # Strict checkpoint loading & clean inference export
│   ├── calibration/
│   │   └── temperature.py               # L-BFGS inner-validation scalar temperature scaling
│   ├── training/
│   │   ├── stage1_encoder.py            # Stage-1 encoder training & 769-d feature export
│   │   ├── stage2_aggregator.py         # Stage-2 MIL aggregator training & inner-val calibration
│   │   └── partial_finetune.py          # Partial fine-tuning ablation training loop
│   ├── inference/
│   │   └── predictor.py                 # Single-fold & 5-fold static/video/cohort predictor
│   ├── evaluation/
│   │   ├── metrics.py                   # Pure-NumPy AUROC, AUPRC, Brier, NLL, ECE, Wilson CI, per-fold summary
│   │   ├── statistics.py                # Stratified bootstrap, paired permutation, fast DeLong test
│   │   ├── calibration_analysis.py      # CITL, joint logistic calibration, recalibration, triage sweeps
│   │   └── analyses.py                  # Q1 instability, Q2 budget/exact-k, Q3 external, attention deletion
│   └── interpretability/
│       ├── gradcam.py                   # End-to-end patient-level Swin-T Grad-CAM & active-sector ratio
│       └── attention.py                 # Normalized attention entropy & contact sheet visualization
├── scripts/
│   ├── prepare_roi.py                   # CLI: deterministic ROI cropping & deduplication
│   ├── prepare_splits.py                # CLI: patient-grouped 5-fold outer/inner CV splitting
│   ├── sample_video_frames.py           # CLI: deterministic video frame sampling (1/2/4/8/16)
│   ├── train_encoder.py                 # CLI: Stage-1 5-fold encoder training & feature export
│   ├── train_aggregator.py              # CLI: Stage-2 5-fold MIL training & calibration
│   ├── train_partial_mil.py             # CLI: partial encoder fine-tuning ablation
│   ├── calibrate_ensemble.py            # CLI: fit/apply fold temperatures & ensemble predictions
│   ├── infer_patient.py                 # CLI: calibrated patient inference (static or video)
│   ├── run_evaluation.py                # CLI: Q1/Q2/Q3, DeLong, bootstrap & calibration analyses
│   ├── run_gradcam.py                   # CLI: end-to-end Swin-T Grad-CAM & attention summaries
│   └── run_smoke_demo.py                # CLI: end-to-end synthetic-data demo (no downloads required)
└── tests/
    ├── conftest.py
    ├── test_data_and_video.py
    ├── test_models_and_training.py
    ├── test_eval_and_gradcam.py
    └── test_cli_smoke.py
```

---

## 3. System Requirements

### Tested Software Environment

The reference development, external validation, and timing benchmarks in the manuscript were executed with:

| Dependency | Tested Version |
| --- | --- |
| Python | `3.13.7` (compatible with Python `>= 3.10`) |
| PyTorch | `2.8.0` (CUDA `12.9` build, or CPU-only build) |
| torchvision | `0.23.0` |
| NumPy | `2.1.2` |
| SciPy | `1.17.1` |
| OpenCV (`opencv-python-headless`) | `4.12.0.88` |
| timm | `1.0.27` |
| pandas | `2.3.2` |
| Pillow | `11.0.0` |
| matplotlib | `3.11.0` |
| PyYAML | `6.0+` |
| tqdm | `4.66+` |
| pytest (testing) | `8.0+` |

`scikit-learn` is **not** required; all metrics, statistical tests, and calibration models are implemented directly in NumPy and SciPy.

### Operating Systems & Hardware

- **Operating systems**: Compatible with Windows and Linux (and macOS on CPU/MPS). Reference experiments were tested on Windows 11.
- **Tested hardware**: Intel Core i5-14600KF CPU (8 threads) and NVIDIA GeForce RTX 5070 Ti GPU.
- **Hardware requirements**: **No non-standard hardware is required** to install `echinomil`, run the unit test suite, execute the synthetic-data quickstart demo, run statistical/calibration analyses, or perform patient-level CPU inference (~0.3--1.4 s per patient on a desktop CPU). A CUDA-capable GPU (`>= 8 GB` VRAM) is recommended only when training five-fold encoders from scratch on full clinical cohorts.

---

## 4. Installation Guide

1. Clone the repository:

```bash
git clone https://github.com/StveHok/EchinoMIL.git
cd EchinoMIL
```

2. Create and activate an isolated Python environment (`>= 3.10`, tested with `3.13.7`):

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1
```

3. Install PyTorch (`>= 2.2`, tested `2.8.0`) matching your CPU or CUDA platform (see [pytorch.org](https://pytorch.org/get-started/locally/)), then install dependencies and the `echinomil` package in editable mode:

```bash
pip install -r requirements.txt
pip install -e .
```

- **Typical installation time**: Approximately **2--5 minutes** on a standard desktop computer with broadband internet access (excluding optional CUDA driver setup).
- **Verify installation**:

```bash
pytest -q
```

---

## 5. Quickstart Demo on Synthetic Data

To verify the complete pipeline end to end without clinical data, pretrained downloads, or a GPU, run the offline synthetic-data smoke demo:

```bash
python scripts/run_smoke_demo.py --output-dir smoke_output --pretrained false
```

Optional arguments: `--device auto|cpu|cuda`, `--seed 44`, `--n-patients 20`, `--n-video-patients 6`.

### What the Demo Executes (10 Pipeline Stages)

1. `01_synthetic_data`: Generates a reproducible synthetic ultrasound cohort (de-identified static sector-masked images, a shared-accession patient pair, and synthetic lesion-sweep `.mp4` videos).
2. `02_roi_dedup`: Runs deterministic ultrasound ROI cropping, SHA-256 exact deduplication, and dHash/pHash cross-patient near-duplicate screening.
3. `03_splits`: Builds leakage-free patient-grouped 5-fold outer CV + 15% inner-validation splits preserving indivisible shared-accession units.
4. `04_video_sampling`: Decodes sweep videos sequentially and samples deterministic `1, 2, 4, 8, 16`-frame budgets with sequential-vs-seek verification.
5. `05_stage1_swin_t`: Trains lightweight 1-epoch 5-fold Stage-1 `Swin-T` encoders (`--pretrained false`) and exports 769-d instance feature `.npz` archives and OOF image predictions.
6. `06_stage2_gated_attention`: Trains 5-fold Stage-2 `GatedAttentionMIL` aggregators, fits fold-local inner-validation scalar temperatures (`temperatures.json`), and writes OOF predictions.
7. `07_ablations`: Runs all internal ablations (`probability_mean`, `feature_mean`, `set_transformer`, `mamba_style`, and audited `last_block` partial fine-tuning with frozen-parameter SHA-256 verification).
8. `08_inference`: Runs strict FP32 calibrated 5-fold static and multi-budget video inference via `EchinoMILPredictor`.
9. `09_evaluation`: Computes per-fold `mean +/- SD`, Q1 single-image flip instability, Q2 multi-vs-single & exact-`k` budget curves, Q3 external static/video & paired DeLong tests, calibration/triage sweeps, and attention deletion.
10. `10_gradcam`: Generates end-to-end patient-level Swin-T Grad-CAM heatmap overlays, active-sector spatial concentration ratios, attention entropy (`H / ln N`), and a ranked attention contact sheet PNG.

### Expected Output & Runtime

- **Summary report**: `smoke_output/smoke_demo_report.json` (`"status": "passed"`), plus stage subdirectories `01_synthetic_data/` through `10_gradcam/` (containing ROI manifests, CV splits, sampled video frames, Stage-1/Stage-2 checkpoints, fitted `temperatures.json`, ablation summaries, ensemble predictions, Q1/Q2/Q3/DeLong/calibration JSONs, and Swin-T Grad-CAM overlays + attention contact sheet PNGs).
- **Verified runtime** (`--pretrained false`, default 20 synthetic patients / 6 sweep videos): Approximately **29 seconds** script elapsed (~**32 seconds** total wall-clock) on the reference desktop GPU (`NVIDIA GeForce RTX 5070 Ti`), and **under 2 minutes** on CPU.

---

## 6. Instructions for Use on Your Own De-identified Cohort

All input and output CSV/JSON formats are specified in [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md). Ensure all patient identifiers are strictly de-identified before preprocessing.

### Step 1: Deterministic ROI Cropping & Deduplication

```bash
python scripts/prepare_roi.py \
  --manifest-csv data/raw_manifest.csv \
  --output-dir data/roi \
  --input-size 224
```

### Step 2: Patient-Grouped 5-Fold Cross-Validation Splits

```bash
python scripts/prepare_splits.py \
  --manifest-csv data/roi/roi_manifest.csv \
  --output-csv data/splits/cv_splits.csv \
  --num-folds 5 \
  --inner-val-ratio 0.15 \
  --seed 44
```

### Step 3: Deterministic Lesion-Sweep Video Frame Sampling

```bash
python scripts/sample_video_frames.py \
  --video-manifest data/video_manifest.csv \
  --output-dir data/video_frames \
  --budgets 1,2,4,8,16 \
  --input-size 224 \
  --verify-sequential
```

### Step 4: Stage-1 Encoder Training & 769-d Feature Extraction

```bash
# Primary Swin-T encoder (224x224, 769-d features)
python scripts/train_encoder.py \
  --config configs/echinomil_swin_t.yaml \
  --manifest-csv data/roi/roi_manifest.csv \
  --splits-csv data/splits/cv_splits.csv \
  --output-dir runs/stage1_swin_t

# Optional EfficientNet-B2 encoder ablation (384x384, 1409-d features)
python scripts/train_encoder.py \
  --config configs/ablation_efficientnet_b2.yaml \
  --manifest-csv data/roi_384/roi_manifest.csv \
  --splits-csv data/splits/cv_splits.csv \
  --output-dir runs/stage1_efficientnet_b2
```

### Step 5: Stage-2 MIL Aggregator Training & Inner-Validation Calibration

```bash
# Primary Gated Attention MIL + fold-wise L-BFGS temperature scaling
python scripts/train_aggregator.py \
  --config configs/echinomil_swin_t.yaml \
  --feature-dir runs/stage1_swin_t \
  --output-dir runs/stage2_gated_attention

# Internal aggregator ablations: probability_mean, feature_mean, set_transformer, mamba_style
python scripts/train_aggregator.py \
  --config configs/ablation_aggregators.yaml \
  --aggregator set_transformer \
  --feature-dir runs/stage1_swin_t \
  --output-dir runs/ablation_set_transformer

# Partial Swin-T fine-tuning ablation (last_block or last_stage)
python scripts/train_partial_mil.py \
  --config configs/ablation_aggregators.yaml \
  --variant last_block \
  --stage1-dir runs/stage1_swin_t \
  --stage2-dir runs/stage2_gated_attention \
  --output-dir runs/ablation_partial_last_block
```

### Step 6: Temperature Calibration & 5-Fold Ensemble Aggregation

```bash
# Refit inner-val scalar temperatures and calibrate OOF logits
python scripts/calibrate_ensemble.py \
  --mode cv \
  --logits-csv runs/stage2_gated_attention/all_split_logits.csv \
  --output-dir runs/calibrated

# Apply locked 5-fold temperatures to external fold logits
python scripts/calibrate_ensemble.py \
  --mode ensemble \
  --logits-csv outputs/external_fold_logits.csv \
  --temperatures-json runs/stage2_gated_attention/temperatures.json \
  --output-dir outputs/external_calibrated
```

### Step 7: Calibrated Patient-Level Inference (Static Images, Video Sweeps, or Cohort Manifest)

```bash
# Single patient from a directory of static ultrasound views
python scripts/infer_patient.py \
  --static-dir path/to/patient_views \
  --checkpoint-dir checkpoints/echinomil \
  --temperatures-json checkpoints/echinomil/temperatures.json \
  --output-dir outputs/patient_static

# Single patient from lesion-sweep video(s) (primary 8-frame budget)
python scripts/infer_patient.py \
  --videos path/to/sweep_clip.avi \
  --budget 8 \
  --checkpoint-dir checkpoints/echinomil \
  --temperatures-json checkpoints/echinomil/temperatures.json \
  --output-dir outputs/patient_video

# Batch cohort inference from a de-identified CSV manifest
python scripts/infer_patient.py \
  --manifest-csv data/external_manifest.csv \
  --modality static \
  --checkpoint-dir checkpoints/echinomil \
  --temperatures-json checkpoints/echinomil/temperatures.json \
  --output-dir outputs/external_static
```

*(You can alternatively pass `--encoder-dir` and `--aggregator-dir` separately instead of `--checkpoint-dir`, and add `--no-roi` if images are already ROI-cropped.)*

### Step 8: Statistical Evaluation, Calibration & Triage Analyses

```bash
# Cohort metrics, per-fold mean +/- SD, CITL/logistic calibration, recalibration & triage sweeps
python scripts/run_evaluation.py \
  --task summary \
  --predictions-csv runs/stage2_gated_attention/oof_predictions.csv \
  --output-json outputs/eval_summary.json

# Paired model comparison (stratified bootstrap + paired permutation + fast DeLong)
python scripts/run_evaluation.py \
  --task compare \
  --predictions-a-csv runs/stage2_gated_attention/oof_predictions.csv \
  --predictions-b-csv runs/ablation_feature_mean/oof_predictions.csv \
  --output-json outputs/eval_compare.json

# Q1 single-image flip instability & exact pairwise disagreement
python scripts/run_evaluation.py \
  --task q1 \
  --image-predictions-csv runs/stage1_swin_t/oof_image_predictions.csv \
  --output-json outputs/eval_q1.json

# Q2 fixed-weight multi-vs-single & exact-k image budget curves
python scripts/run_evaluation.py \
  --task q2 \
  --feature-dir runs/stage1_swin_t \
  --aggregator-dir runs/stage2_gated_attention \
  --temperatures-json runs/stage2_gated_attention/temperatures.json \
  --output-json outputs/eval_q2.json

# Q3 external static, subgroup, video-budget & paired static-vs-video evaluation
python scripts/run_evaluation.py \
  --task q3 \
  --predictions-csv outputs/external_static/predictions.csv \
  --video-predictions-csv outputs/external_video/predictions.csv \
  --output-json outputs/eval_q3.json

# Top-attention vs random image deletion sensitivity
python scripts/run_evaluation.py \
  --task attention_deletion \
  --feature-dir runs/stage1_swin_t \
  --aggregator-dir runs/stage2_gated_attention \
  --temperatures-json runs/stage2_gated_attention/temperatures.json \
  --output-json outputs/eval_attention_deletion.json
```

### Step 9: Exploratory End-to-End Swin-T Grad-CAM & Attention Analysis

```bash
python scripts/run_gradcam.py \
  --static-dir path/to/patient_views \
  --checkpoint-dir checkpoints/echinomil \
  --temperatures-json checkpoints/echinomil/temperatures.json \
  --output-dir outputs/gradcam
```

---

## 7. Data & Pretrained Weights Availability

This repository is a **pure source-code release**: neither clinical ultrasound archives nor trained model checkpoints are bundled in this repository.

- **Clinical ultrasound data**: The raw and de-identified clinical ultrasound images, lesion-sweep videos, and clinical records from Qinghai Provincial People's Hospital, Chengduo County, and Guoluo Prefecture are not publicly available because they contain patient-derived medical imaging subject to institutional ethics approvals, participant privacy protections, and local healthcare data-governance regulations.
- **Trained model weights**: Trained five-fold `EchinoMIL` checkpoints were derived from these clinical cohorts and are therefore governed under the same restricted-access policy.
- **Academic access**: Both de-identified verification data and trained model weights are available for non-commercial academic research upon reasonable request to the corresponding author (see the *Data availability* statement in the manuscript), subject to institutional/ethics review and execution of a formal data-use agreement.

### Local Checkpoint Layout for `infer_patient.py` and `run_gradcam.py`

Once five-fold checkpoints are trained locally or obtained under an approved data-use agreement, organize them under a unified `--checkpoint-dir` (or supply `--encoder-dir` and `--aggregator-dir` separately):

```text
checkpoints/echinomil/
├── temperatures.json
├── encoders/
│   ├── fold_0/best_model.pth
│   ├── fold_1/best_model.pth
│   ├── fold_2/best_model.pth
│   ├── fold_3/best_model.pth
│   └── fold_4/best_model.pth
└── aggregators/
    ├── fold_0/fold_0_best_aggregator.pth
    ├── fold_1/fold_1_best_aggregator.pth
    ├── fold_2/fold_2_best_aggregator.pth
    ├── fold_3/fold_3_best_aggregator.pth
    └── fold_4/fold_4_best_aggregator.pth
```

*(Flat `fold_{k}/encoder.pth` and `fold_{k}/aggregator.pth` layouts are also automatically discovered by `echinomil.models.checkpoint.load_fold_models`.)* See [configs/temperatures_template.json](configs/temperatures_template.json) and [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md) for the exact `temperatures.json` format.

---

## 8. Reproducibility & Statistical Reporting Notes

- **Class encoding & threshold**: `AE = 0`, `CE = 1` (CE is the positive class for sensitivity, PPV, and F1; specificity denotes true-AE recall and NPV denotes true AE among predicted-AE patients). Primary classification uses a fixed `0.5` probability threshold (`prob_ce >= 0.5`).
- **Internal summary metric**: Internal development performance is summarized across the five outer test folds as **per-fold `mean +/- SD`** with descriptive 95% *t*-intervals (not pooled OOF metrics as the primary summary).
- **Deterministic inference & precision**: Default reproducibility seed is `44` (`seed_everything`). Inference and latency benchmarks enforce strict FP32 execution with TF32 disabled (`configure_strict_fp32`) and batch size 1 per patient.
- **Video decoding determinism**: All frame extraction uses sequential decoding from frame 0 to prevent codec-dependent random-seek drift across AVI/MP4 containers.
- **Statistical tests**: External 95% CIs use class-stratified patient bootstrap percentiles (`n = 2,000`). Paired tests use two-sided patient-level permutation tests `P = (k + 1) / (n_perm + 1)` and scale-invariant two-sided fast DeLong tests for correlated AUROCs. No multiple-comparison correction is applied; *P* values near `0.05` should be interpreted cautiously.
- **Clinical translation caveat**: As demonstrated in the manuscript, transferring an unadjusted hospital-trained threshold (`0.5`) to AE-predominant endemic populations introduces calibration-in-the-large shifts and probability compression. Prospective site- and modality-specific recalibration and risk-asymmetric operating-point selection are required before clinical deployment.

---

## 9. License & Citation

This software is released under the [MIT License](LICENSE).

If you use `EchinoMIL` in your research, please cite [CITATION.cff](CITATION.cff) and the associated manuscript:

```bibtex
@article{echinomil2026,
  title   = {Patient-level deep learning differentiates alveolar and cystic echinococcosis across heterogeneous ultrasound archives},
  author  = {Author, First and Author, Second and Author, Corresponding},
  journal = {Nature Communications},
  year    = {2026},
  url     = {https://github.com/StveHok/EchinoMIL}
}
```
