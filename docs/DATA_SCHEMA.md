# EchinoMIL Data & Artifact Schemas

All data manifests, cross-validation splits, exported features, predictions, and calibration files in `EchinoMIL` use strictly **de-identified** identifiers and relative or user-configured file paths. Never include patient names, dates of birth, medical record numbers, raw hospital PACS paths, or free-text clinical reports in any manifest.

---

## Label & Decision Conventions

| Convention | Specification |
| --- | --- |
| Binary class encoding | `0` / `"AE"` = Alveolar echinococcosis (`AE`); `1` / `"CE"` = Cystic echinococcosis (`CE`) |
| Positive class | `CE` (`1`) for sensitivity, PPV, and F1; `AE` (`0`) for specificity (true-AE recall) and NPV |
| Fixed decision threshold | `0.5` (`pred_class = "CE"` if `prob_ce >= 0.5`, else `"AE"`) |
| Analytical unit | Patient (`patient_id`) is the sole independent analytical unit |

---

## 1. Static Ultrasound Image Manifest (`static_manifest.csv`)

Input CSV describing de-identified static ultrasound images (raw or ROI-cropped). Both integer (`0`/`1`) and string (`AE`/`CE`) labels are accepted by `echinomil.utils.parse_label`.

| Column | Type | Required | Description |
| --- | --- | --- | --- |
| `patient_id` | string | Yes | De-identified unique patient identifier (e.g., `PAT_0001`). |
| `label` | `0`/`1` or `AE`/`CE` | Yes (training/eval) | Ground-truth diagnosis (`0`/`AE` or `1`/`CE`). Omit or leave blank for unlabeled inference. |
| `image_path` | string | Yes | Path to the static ultrasound image (PNG/JPG/BMP/TIF), relative to manifest directory or absolute. |
| `accession_id` | string | No | De-identified examination accession ID. Distinct patient records sharing an `accession_id` are locked into one indivisible leakage unit during splitting. |
| `acquisition_batch` | string | No | Archive/export batch label (e.g., `legacy_raster`, `pacs_dicom`) used for joint stratification during 5-fold cross-validation. Defaults to `"default"`. |
| `image_key` | string | No | Label-blind deterministic sort key used for the fixed single-image selector (`index = (N - 1) // 2`). Defaults to `image_path` basename. |
| `subgroup` | string | No | Optional site or county subgroup column for stratified external evaluation (`--subgroup-col`). |

---

## 2. Patient-Grouped 5-Fold Cross-Validation Splits (`cv_splits.csv`)

Long-format UTF-8 CSV (no BOM) written by `echinomil.data.splits.write_splits_csv` and `scripts/prepare_splits.py`. Every patient appears once per outer fold (`5 * N_patients` rows total) and strictly once in `"test"` across all 5 folds; within each outer training pool, ~15% of patients are assigned to `"val"` (inner validation) and the remainder to `"train"`. Shared-accession components share identical `leakage_component_id` and never cross `train`/`val`/`test`.

| Column | Type | Description |
| --- | --- | --- |
| `outer_fold` | int (`0..4`) | Zero-based outer cross-validation fold index. |
| `patient_id` | string | De-identified unique patient identifier. |
| `split` | string | One of `"train"`, `"val"`, or `"test"` within `outer_fold`. |
| `label` | string | Canonical class name (`"AE"` or `"CE"`). |
| `acquisition_batch` | string | Patient archive batch stratum (`"mixed"` if spanning multiple batches, `"default"` if omitted). |
| `n_frames` | int | Total static images belonging to the patient. |
| `n_accessions` | int | Number of distinct accession IDs recorded for the patient. |
| `leakage_component_id` | string | Connected-component ID (e.g., `LC0001`) locking shared-accession records into an indivisible split unit. |

---

## 3. Lesion-Sweep Video Manifests

### Raw Video Manifest (`video_manifest.csv`)

| Column | Type | Required | Description |
| --- | --- | --- | --- |
| `patient_id` | string | Yes | De-identified unique patient identifier. |
| `label` | `0`/`1` or `AE`/`CE` | No | Ground-truth diagnosis when available for evaluation. |
| `video_path` | string | Yes | Path to an AVI/MP4 lesion-sweep clip. Multi-clip patients may use multiple rows ordered by `clip_order` or semicolon-separated paths. |
| `clip_order` | int | No | Zero-based deterministic concatenation order for multi-clip patients (default `0`). |

### Sampled Video Frame Manifest (`video_frames_manifest.csv`)

Output CSV written by `scripts/sample_video_frames.py` across requested frame budgets (`1, 2, 4, 8, 16`), where budgets `1, 2, 4` are deterministic subsets of the primary `8`-frame set and `16` is sampled independently from 64 candidates in 16 groups:

| Column | Type | Description |
| --- | --- | --- |
| `patient_id` | string | De-identified patient identifier. |
| `label` | int (`0`/`1`) or blank | Ground-truth binary label when provided. |
| `budget` | int | Requested frame budget (`1`, `2`, `4`, `8`, or `16`). |
| `frame_rank` | int | Zero-based chronological rank of the selected frame within the patient bag. |
| `global_frame_index` | int | Concatenated sequential frame index across all clips of the patient. |
| `image_path` | string | Relative path to the extracted ROI-cropped RGB PNG frame. |
| `roi_gray_std` | float | ROI grayscale intensity standard deviation (`>= 5.0` required). |

---

## 4. Stage-1 Feature Archives (`.npz`)

Per-fold Stage-1 exports saved by `train_encoder.py` and consumed by `train_aggregator.py` / `FeatureBagDataset.from_npz`:

| Array Key | Shape & Dtype | Description |
| --- | --- | --- |
| `embeddings` | `(M, D)` `float32` | Global pooled backbone embeddings (`D = 768` for Swin-T; `D = 1,408` for EfficientNet-B2). |
| `ce_probs` | `(M,)` `float32` | Uncalibrated image-level CE softmax probabilities concatenated onto `embeddings` to form `(M, D + 1)` MIL inputs. |
| `labels` | `(M,)` `int64` | Binary patient diagnosis (`0` = AE, `1` = CE). |
| `patient_ids` | `(M,)` `str` | De-identified patient ID per image. |
| `splits` | `(M,)` `str` | Fold split membership (`"train"`, `"val"`, or `"test"`). |
| `image_paths` | `(M,)` `str` | Image paths corresponding to each instance row. |
| `image_keys` | `(M,)` `str` | Deterministic label-blind image sort keys. |

---

## 5. Patient-Level Predictions & Attention Exports

### Cohort Predictions CSV (`predictions.csv`)

| Column | Type | Description |
| --- | --- | --- |
| `patient_id` | string | De-identified patient identifier. |
| `label` | int (`0`/`1` or blank) | Ground-truth binary label, when available. |
| `fold` | int or `"ensemble"` | Outer test fold index (`0..4`) for internal OOF predictions, or `"ensemble"` for 5-fold external predictions. |
| `n_images` | int | Number of static images or sampled video frames aggregated in the patient bag. |
| `prob_ce_raw` | float | Uncalibrated patient-level CE probability in `[0, 1]`. |
| `prob_ce` | float | Temperature-scaled patient-level CE probability in `[0, 1]` (five-fold mean externally). |
| `fold_prob_sd` | float | Standard deviation across fold calibrated CE probabilities (`0.0` for single-fold). |
| `pred_label` | int (`0`/`1`) | Binary decision at fixed threshold `0.5` (`1` if `prob_ce >= 0.5` else `0`). |
| `pred_class` | string | `"CE"` or `"AE"`. |
| `fold_{k}_prob_ce` | float | Per-fold temperature-scaled CE probability (`k = 0..4`) for ensemble exports. |

### Single-Patient Inference JSON (`infer_patient.py`)

Returns `patient_id`, `modality` (`"static"` or `"video"`), `n_images`, `prob_ce_raw`, `prob_ce`, `prob_ae`, `pred_label`, `pred_class`, `threshold` (`0.5`), `fold_ids`, `fold_probs_raw`, `fold_probs_calibrated`, `fold_logits`, `fold_temperatures`, `fold_prob_sd`, `attention_weights`, `per_fold_attention_weights`, `frame_probs_raw`, `frame_ids`, and `elapsed_ms`.

---

## 6. Fold Temperature Scaling JSON (`temperatures.json`)

Scalar temperatures are fitted exclusively on each fold's inner-validation patient logits via L-BFGS minimizing binary negative log-likelihood, and applied only to patient logits (never to Stage-1 image probabilities). See [`configs/temperatures_template.json`](../configs/temperatures_template.json):

```json
{
  "schema_version": 1,
  "calibration_method": "temperature_scaling_lbfgs_nll",
  "fit_split": "inner_val",
  "threshold": 0.5,
  "folds": {
    "0": 2.887203,
    "1": 2.042267,
    "2": 2.102240,
    "3": 2.036165,
    "4": 25.811550
  },
  "temperatures": [2.887203, 2.042267, 2.102240, 2.036165, 25.811550]
}
```

*(Numeric values shown above are the manuscript five-fold inner-validation reference temperatures; replace with locally fitted values when training on a new cohort.)*
